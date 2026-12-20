#include "hcdt/common.hpp"
#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/codec_frontend.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/flip_graph_search.hpp"
#include "hcdt/transcoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
}

namespace hcdt {
bool run_all_selftests(const MultiGpuManager& gpu_mgr);
} // namespace hcdt

namespace {

double compute_plane_psnr(const uint8_t* ref, int ref_stride,
                          const uint8_t* dec, int dec_stride,
                          int w, int h) {
    if (w <= 0 || h <= 0) return 99.0;
    uint64_t sse = 0;
    for (int r = 0; r < h; ++r) {
        const uint8_t* rrow = ref + static_cast<size_t>(r) * ref_stride;
        const uint8_t* drow = dec + static_cast<size_t>(r) * dec_stride;
        for (int c = 0; c < w; ++c) {
            const int diff = static_cast<int>(rrow[c]) - static_cast<int>(drow[c]);
            sse += static_cast<uint64_t>(diff * diff);
        }
    }
    if (sse == 0) return 99.0;
    const double mse = static_cast<double>(sse) / (static_cast<double>(w) * static_cast<double>(h));
    return std::min(99.0, 10.0 * std::log10((255.0 * 255.0) / mse));
}

bool decode_and_eval_vp9_psnr(
    const std::string& vp9_path,
    const std::vector<hcdt::FrameCompressedIR>& src_frames,
    double& out_psnr_y,
    double& out_psnr_all) {

    out_psnr_y = 0.0;
    out_psnr_all = 0.0;

    AVFormatContext* fmt_ctx = nullptr;
    if (avformat_open_input(&fmt_ctx, vp9_path.c_str(), nullptr, nullptr) < 0) {
        return false;
    }
    if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }

    int vstream = -1;
    for (unsigned int i = 0; i < fmt_ctx->nb_streams; ++i) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            vstream = static_cast<int>(i);
            break;
        }
    }
    if (vstream < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }

    const AVCodec* dec = avcodec_find_decoder(AV_CODEC_ID_VP9);
    if (!dec) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    AVCodecContext* dec_ctx = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(dec_ctx, fmt_ctx->streams[vstream]->codecpar);
    dec_ctx->thread_count = 1;
    if (avcodec_open2(dec_ctx, dec, nullptr) < 0) {
        avcodec_free_context(&dec_ctx);
        avformat_close_input(&fmt_ctx);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* frm = av_frame_alloc();
    int dec_idx = 0;
    bool ok = true;
    double sum_y = 0.0;
    double sum_all = 0.0;

    auto proc_frame = [&](const AVFrame* f) {
        if (dec_idx < static_cast<int>(src_frames.size())) {
            const auto& s = src_frames[static_cast<size_t>(dec_idx)];
            if (f->width != s.width || f->height != s.height) {
                ok = false;
            } else {
                const int uv_w = (s.width + 1) >> 1;
                const int uv_h = (s.height + 1) >> 1;
                const double py = compute_plane_psnr(
                    s.y_plane.data(), s.y_stride, f->data[0], f->linesize[0], s.width, s.height);
                const double pu = compute_plane_psnr(
                    s.u_plane.data(), s.uv_stride, f->data[1], f->linesize[1], uv_w, uv_h);
                const double pv = compute_plane_psnr(
                    s.v_plane.data(), s.uv_stride, f->data[2], f->linesize[2], uv_w, uv_h);
                sum_y += py;
                sum_all += (6.0 * py + pu + pv) / 8.0;
            }
        }
        ++dec_idx;
    };

    while (av_read_frame(fmt_ctx, pkt) >= 0) {
        if (pkt->stream_index == vstream) {
            if (avcodec_send_packet(dec_ctx, pkt) < 0) ok = false;
            while (avcodec_receive_frame(dec_ctx, frm) == 0) {
                proc_frame(frm);
                av_frame_unref(frm);
            }
        }
        av_packet_unref(pkt);
    }
    if (avcodec_send_packet(dec_ctx, nullptr) == 0) {
        while (avcodec_receive_frame(dec_ctx, frm) == 0) {
            proc_frame(frm);
            av_frame_unref(frm);
        }
    }

    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dec_ctx);
    avformat_close_input(&fmt_ctx);

    if (!ok || dec_idx != static_cast<int>(src_frames.size()) || dec_idx == 0) {
        return false;
    }
    out_psnr_y = sum_y / dec_idx;
    out_psnr_all = sum_all / dec_idx;
    return true;
}

std::string codec_model_stem(hcdt::SourceCodecKind kind) {
    switch (kind) {
        case hcdt::SourceCodecKind::H265: return "h265";
        case hcdt::SourceCodecKind::AV1:  return "av1";
        case hcdt::SourceCodecKind::VP9:  return "vp9";
        case hcdt::SourceCodecKind::VP8:  return "vp8";
        case hcdt::SourceCodecKind::H264:
        default:                          return "h264";
    }
}

bool parse_codec_arg(const std::string& raw, hcdt::SourceCodecKind& out_kind) {
    std::string s = raw;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (s == "h264" || s == "avc" || s == "264" || s == "openh264") {
        out_kind = hcdt::SourceCodecKind::H264;
        return true;
    }
    if (s == "h265" || s == "hevc" || s == "265" || s == "kvazaar" || s == "openhevc") {
        out_kind = hcdt::SourceCodecKind::H265;
        return true;
    }
    if (s == "av1") {
        out_kind = hcdt::SourceCodecKind::AV1;
        return true;
    }
    if (s == "vp9" || s == "vpx") {
        out_kind = hcdt::SourceCodecKind::VP9;
        return true;
    }
    if (s == "vp8") {
        out_kind = hcdt::SourceCodecKind::VP8;
        return true;
    }
    return false;
}

std::string detect_default_model_for_input(const std::string& input_path,
                                           hcdt::SourceCodecKind* out_codec = nullptr) {
    if (!input_path.empty()) {
        auto fe = hcdt::create_source_frontend(input_path);
        if (fe) {
            const hcdt::SourceCodecKind kind = fe->stream_info().codec;
            if (out_codec) *out_codec = kind;
            const std::string stem = codec_model_stem(kind);
            fe->close();
            return "models/" + stem + "_to_vp9_discovered.bin";
        }
    }
    if (out_codec) *out_codec = hcdt::SourceCodecKind::H264;
    return "models/h264_to_vp9_discovered.bin";
}

bool parse_backend_arg(const std::string& raw, hcdt::TranscodeBackend& out_backend) {
    std::string s = raw;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (s == "cuda-fast" || s == "cuda_fast" || s == "gpu" || s == "cuda") {
        out_backend = hcdt::TranscodeBackend::CudaFast;
        return true;
    }
    if (s == "libvpx-stock" || s == "stock" || s == "libvpx") {
        out_backend = hcdt::TranscodeBackend::LibvpxStock;
        return true;
    }
    if (s == "libvpx-guided" || s == "guided" || s == "default") {
        out_backend = hcdt::TranscodeBackend::LibvpxGuided;
        return true;
    }
    return false;
}

bool parse_ablation_arg(const std::string& raw, hcdt::GuidanceAblationMask& out_ablation) {
    std::string s = raw;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (s == "all" || s == "all-no-aq" || s == "default") {
        out_ablation = hcdt::GuidanceAblationMask::AllNoAq;
        return true;
    }
    if (s == "part-only" || s == "partition-only" || s == "part") {
        out_ablation = hcdt::GuidanceAblationMask::PartitionOnly;
        return true;
    }
    if (s == "part+mv" || s == "part-mv") {
        out_ablation = hcdt::GuidanceAblationMask::PartPlusMv;
        return true;
    }
    if (s == "part+mv+filter" || s == "part-mv-filter") {
        out_ablation = hcdt::GuidanceAblationMask::PartMvFilter;
        return true;
    }
    if (s == "with-aq" || s == "aq") {
        out_ablation = hcdt::GuidanceAblationMask::WithAq;
        return true;
    }
    if (s == "mv-only" || s == "mv") {
        out_ablation = hcdt::GuidanceAblationMask::MvOnly;
        return true;
    }
    if (s == "filter-only" || s == "filter") {
        out_ablation = hcdt::GuidanceAblationMask::FilterOnly;
        return true;
    }
    if (s == "tx-only" || s == "tx") {
        out_ablation = hcdt::GuidanceAblationMask::TxOnly;
        return true;
    }
    return false;
}

const char* ablation_to_string(hcdt::GuidanceAblationMask m) {
    switch (m) {
        case hcdt::GuidanceAblationMask::PartitionOnly: return "part-only";
        case hcdt::GuidanceAblationMask::PartPlusMv:    return "part+mv";
        case hcdt::GuidanceAblationMask::PartMvFilter:  return "part+mv+filter";
        case hcdt::GuidanceAblationMask::WithAq:        return "with-aq";
        case hcdt::GuidanceAblationMask::MvOnly:        return "mv-only";
        case hcdt::GuidanceAblationMask::FilterOnly:    return "filter-only";
        case hcdt::GuidanceAblationMask::TxOnly:        return "tx-only";
        case hcdt::GuidanceAblationMask::AllNoAq:
        default:                                        return "all";
    }
}

void print_usage(const char* prog) {
    std::cout
        << "HCDT-VP9: Homomorphic Compressed-Domain Multi-Codec (H.264/H.265/AV1/VP9/VP8) -> VP9 Transcoder & Transrater\n"
        << "Usage:\n"
        << "  " << prog << " selftest\n"
        << "  " << prog << " discover [--codec <h264|h265|av1|vp9|vp8>] [--video-paths <videopaths.txt>]\n"
        << "            [--input <f.mp4>...] [--out <path.bin>] [--json <path.json>]\n"
        << "            [--iters N] [--replicas R] [--budget-sec S] [--gpus 1]\n"
        << "            [--oracle-sec S] [--flip-sec S] [--calib-sec S] [--ckpt <path.bin>] [--no-cache]\n"
        << "  " << prog << " transcode -i <in.mp4|.webm|.mkv> -o <out.ivf|.webm|.mkv> [--model <path.bin>]\n"
        << "            [--backend <libvpx-guided|cuda-fast|libvpx-stock>] [--cpu-used <0..8>] [--cq <0..63>]\n"
        << "            [--bitrate <kbps>] [--bitrate-ratio <ratio> | --transrate <ratio>] [--mux-audio]\n"
        << "            [--ablation <all|part-only|part+mv|part+mv+filter|with-aq|mv-only|filter-only|tx-only>]\n"
        << "            [--threads <N>] [--qoffset N] [--keyint N] [--frames N] [--gpus 1]\n"
        << "            [--no-altref] [--no-segments] [--verify] [--verbose|-v|--quiet]\n"
        << "  " << prog << " benchmark [-i <in.mp4|.webm>] [--model <path.bin>] [--frames N]\n"
        << "            [--backend <all|libvpx|cuda-fast|libvpx-stock|libvpx-guided>] [--cpu-used <0..8>]\n"
        << "            [--cq <0..63>] [--ablation <all|part-only|part+mv|part+mv+filter|with-aq|mv-only|filter-only|tx-only>]\n"
        << "            [--ablation-sweep] [--threads <N>] [--keyint N] [--qoffset N]\n"
        << "  " << prog << " inspect-model <path.bin>\n";
}

int cmd_selftest() {
    hcdt::MultiGpuManager gpu_mgr(2);
    gpu_mgr.print_summary();
    return hcdt::run_all_selftests(gpu_mgr) ? 0 : 1;
}

int cmd_inspect_model(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "[inspect-model] Missing <path.bin> argument.\n";
        return 1;
    }
    const std::string path = argv[2];
    hcdt::DiscoveredTranscodeModel model{};
    if (!hcdt::load_discovered_model_binary(model, path)) {
        std::cerr << "[inspect-model] Failed to load model binary: " << path << "\n";
        return 1;
    }
    hcdt::print_discovered_model_report(model);
    return 0;
}

int cmd_discover(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string out_bin;
    std::string out_json;
    bool custom_out_bin = false;
    bool custom_out_json = false;
    bool custom_oracle_sec = false;
    bool custom_flip_sec = false;
    bool custom_calib_sec = false;
    bool custom_ckpt = false;
    hcdt::DiscoveryConfig cfg{};

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--input" || arg == "-i") && i + 1 < argc) {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                inputs.emplace_back(argv[++i]);
            }
        } else if (arg == "--codec" && i + 1 < argc) {
            const std::string cstr = argv[++i];
            if (!parse_codec_arg(cstr, cfg.target_codec)) {
                std::cerr << "[discover] Unsupported --codec '" << cstr
                          << "' (expected h264, h265, av1, vp9, or vp8).\n";
                return 1;
            }
        } else if ((arg == "--out" || arg == "-o") && i + 1 < argc) {
            out_bin = argv[++i];
            custom_out_bin = true;
        } else if (arg == "--json" && i + 1 < argc) {
            out_json = argv[++i];
            custom_out_json = true;
        } else if (arg == "--iters" && i + 1 < argc) {
            cfg.search_iterations = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--replicas" && i + 1 < argc) {
            cfg.num_Replicas = std::max(4, std::atoi(argv[++i]));
        } else if (arg == "--budget-sec" && i + 1 < argc) {
            cfg.search_time_budget_sec = std::max(0.0, std::atof(argv[++i]));
        } else if (arg == "--oracle-sec" && i + 1 < argc) {
            cfg.oracle_budget_sec = std::max(0.0, std::atof(argv[++i]));
            custom_oracle_sec = true;
        } else if (arg == "--flip-sec" && i + 1 < argc) {
            cfg.flip_budget_sec = std::max(0.0, std::atof(argv[++i]));
            custom_flip_sec = true;
        } else if (arg == "--calib-sec" && i + 1 < argc) {
            cfg.calib_budget_sec = std::max(0.0, std::atof(argv[++i]));
            custom_calib_sec = true;
        } else if (arg == "--ckpt" && i + 1 < argc) {
            cfg.checkpoint_path = argv[++i];
            custom_ckpt = true;
        } else if ((arg == "--video-paths" || arg == "--videopaths") && i + 1 < argc) {
            cfg.video_paths_file = argv[++i];
        } else if (arg == "--no-cache") {
            cfg.use_disk_cache = false;
        } else if (arg == "--gpus" && i + 1 < argc) {
            const int gval = std::atoi(argv[++i]);
            if (gval != 1) {
                std::cerr << "[discover] Unsupported --gpus '" << gval
                          << "': up to 2 GPUs are used automatically when detected; pass '--gpus 1' only to restrict to 1 GPU.\n";
                return 1;
            }
            cfg.max_gpus = 1;
        } else if (arg == "--quiet") {
            cfg.verbose = false;
        } else {
            std::cerr << "[discover] Unknown or incomplete option: " << arg << "\n";
            return 1;
        }
    }

    const std::string stem = codec_model_stem(cfg.target_codec);
    if (!custom_out_bin) {
        out_bin = "models/" + stem + "_to_vp9_discovered.bin";
    }
    if (!custom_out_json) {
        out_json = "models/" + stem + "_to_vp9_discovered.json";
    }
    if (!custom_ckpt && cfg.checkpoint_path.empty()) {
        cfg.checkpoint_path = "build/discovery_cache_v3/" + stem + ".ckpt.bin";
    }

    const hcdt::Stopwatch total_discover_sw;
    if (!custom_oracle_sec && cfg.search_time_budget_sec > 0.0) {
        cfg.oracle_budget_sec = (cfg.search_time_budget_sec >= 120.0)
            ? (0.35 * cfg.search_time_budget_sec)
            : (0.32 * cfg.search_time_budget_sec);
    }

    hcdt::MultiGpuManager gpu_mgr(cfg.max_gpus);
    gpu_mgr.print_summary();

    const std::filesystem::path scratch_dir =
        std::filesystem::temp_directory_path() / ("hcdt_vp9_discover_" + stem);
    std::error_code ec;
    std::filesystem::create_directories(scratch_dir, ec);

    std::vector<hcdt::FrameCompressedIR> corpus_frames;
    std::vector<hcdt::SuperblockOracleSample> oracle_samples;
    if (!hcdt::build_discovery_corpus(
            gpu_mgr, inputs, scratch_dir.string(),
            /*synthetic_clips_if_empty=*/4,
            corpus_frames, oracle_samples,
            cfg.target_codec, &cfg, &cfg.validation_clip_paths)) {
        std::cerr << "[discover] Failed to construct " << stem << " -> VP9 Oracle corpus.\n";
        std::filesystem::remove_all(scratch_dir, ec);
        return 1;
    }

    if (cfg.search_time_budget_sec > 0.0) {
        const double rem_sec = std::max(2.0, cfg.search_time_budget_sec - total_discover_sw.elapsed_sec());
        if (!custom_flip_sec && !custom_calib_sec) {
            cfg.flip_budget_sec = 0.72 * rem_sec;
            cfg.calib_budget_sec = 0.25 * rem_sec;
        } else if (custom_flip_sec && !custom_calib_sec) {
            cfg.calib_budget_sec = std::max(0.0, 0.97 * rem_sec - cfg.flip_budget_sec);
        } else if (!custom_flip_sec && custom_calib_sec) {
            cfg.flip_budget_sec = std::max(1.0, 0.97 * rem_sec - cfg.calib_budget_sec);
        }
    }

    const hcdt::DiscoveredTranscodeModel discovered =
        hcdt::run_full_transcode_discovery(gpu_mgr, oracle_samples, corpus_frames, cfg);

    if (std::filesystem::path(out_bin).has_parent_path()) {
        std::filesystem::create_directories(std::filesystem::path(out_bin).parent_path(), ec);
    }
    if (std::filesystem::path(out_json).has_parent_path()) {
        std::filesystem::create_directories(std::filesystem::path(out_json).parent_path(), ec);
    }

    if (!hcdt::save_discovered_model_binary(discovered, out_bin)) {
        std::cerr << "[discover] Failed to write binary model to: " << out_bin << "\n";
        std::filesystem::remove_all(scratch_dir, ec);
        return 1;
    }
    if (!hcdt::save_discovered_model_json(discovered, out_json)) {
        std::cerr << "[discover] Failed to write JSON model to: " << out_json << "\n";
        std::filesystem::remove_all(scratch_dir, ec);
        return 1;
    }

    hcdt::print_discovered_model_report(discovered);
    std::cout << "[discover] Saved binary model : " << out_bin << "\n"
              << "[discover] Saved JSON report  : " << out_json << "\n";

    std::filesystem::remove_all(scratch_dir, ec);
    return 0;
}

int cmd_transcode(int argc, char** argv) {
    hcdt::TranscodeOptions opts{};
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            opts.input_path = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            opts.output_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            const std::string bstr = argv[++i];
            if (!parse_backend_arg(bstr, opts.backend)) {
                std::cerr << "[transcode] Unsupported --backend '" << bstr
                          << "' (expected libvpx-guided, cuda-fast, or libvpx-stock).\n";
                return 1;
            }
        } else if (arg == "--cpu-used" && i + 1 < argc) {
            opts.cpu_used = std::clamp(std::atoi(argv[++i]), 0, 8);
        } else if (arg == "--cq" && i + 1 < argc) {
            opts.cq_level = std::clamp(std::atoi(argv[++i]), 0, 63);
        } else if ((arg == "--bitrate" || arg == "-b") && i + 1 < argc) {
            opts.target_bitrate_kbps = std::max(0, std::atoi(argv[++i]));
        } else if ((arg == "--bitrate-ratio" || arg == "--transrate") && i + 1 < argc) {
            const char* rstr = argv[++i];
            char* endp = nullptr;
            const double raw_ratio = std::strtod(rstr, &endp);
            if (endp == rstr || *endp != '\0' || raw_ratio < 0.0) {
                std::cerr << "[transcode] Invalid " << arg << " value '" << rstr << "'.\n";
                return 1;
            }
            opts.target_bitrate_ratio = (raw_ratio > 0.0) ? std::clamp(raw_ratio, 0.02, 2.0) : 0.0;
        } else if (arg == "--mux-audio" || arg == "--audio") {
            opts.mux_audio = true;
        } else if (arg == "--no-audio") {
            opts.mux_audio = false;
        } else if (arg == "--ablation" && i + 1 < argc) {
            const std::string astr = argv[++i];
            if (!parse_ablation_arg(astr, opts.ablation)) {
                std::cerr << "[transcode] Unsupported --ablation '" << astr
                          << "' (expected all, part-only, part+mv, part+mv+filter, with-aq, mv-only, filter-only, or tx-only).\n";
                return 1;
            }
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.libvpx_threads = std::clamp(std::atoi(argv[++i]), 1, 64);
        } else if (arg == "--qoffset" && i + 1 < argc) {
            opts.qindex_offset = std::atoi(argv[++i]);
        } else if (arg == "--keyint" && i + 1 < argc) {
            opts.keyint = std::max(1, std::atoi(argv[++i]));
        } else if ((arg == "--frames" || arg == "--max-frames") && i + 1 < argc) {
            opts.max_frames = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--gpus" && i + 1 < argc) {
            const int gval = std::atoi(argv[++i]);
            if (gval != 1) {
                std::cerr << "[transcode] Unsupported --gpus '" << gval
                          << "': up to 2 GPUs are used automatically when detected; pass '--gpus 1' only to restrict to 1 GPU.\n";
                return 1;
            }
            opts.num_gpus = 1;
        } else if (arg == "--no-altref") {
            opts.enable_altref = false;
        } else if (arg == "--no-segments") {
            opts.enable_segments = false;
        } else if (arg == "--verify") {
            opts.verify_decode = true;
        } else if (arg == "--verbose" || arg == "-v") {
            opts.verbose = true;
        } else if (arg == "--quiet") {
            opts.verbose = false;
        } else {
            std::cerr << "[transcode] Unknown or incomplete option: " << arg << "\n";
            return 1;
        }
    }

    if (opts.input_path.empty() || opts.output_path.empty()) {
        std::cerr << "[transcode] Required: -i <in.mp4|.webm|.mkv> -o <out.ivf|.webm|.mkv>\n";
        return 1;
    }

    const int effective_gpus =
        (opts.backend == hcdt::TranscodeBackend::CudaFast)
            ? ((opts.num_gpus > 0) ? std::clamp(opts.num_gpus, 1, 2) : 2)
            : 1;
    opts.num_gpus = effective_gpus;

    hcdt::MultiGpuManager gpu_mgr(effective_gpus);
    if (opts.verbose) {
        gpu_mgr.print_summary();
    }

    hcdt::DiscoveredTranscodeModel model{};
    if (!opts.model_path.empty()) {
        if (!hcdt::load_discovered_model_binary(model, opts.model_path)) {
            std::cerr << "[transcode] Failed to load model binary: " << opts.model_path << "\n";
            return 1;
        }
        if (opts.verbose) {
            std::cout << "[Model] Loaded discovered model: " << opts.model_path << "\n";
        }
    } else {
        hcdt::SourceCodecKind detected_codec = hcdt::SourceCodecKind::H264;
        const std::string default_model = detect_default_model_for_input(opts.input_path, &detected_codec);
        const std::string fallback_av1 = "models/av1_to_vp9_discovered.bin";
        const std::string fallback_h264 = "models/h264_to_vp9_discovered.bin";
        std::error_code ec;
        if (std::filesystem::exists(default_model, ec) &&
            hcdt::load_discovered_model_binary(model, default_model)) {
            if (opts.verbose) {
                std::cout << "[Model] Auto-loaded discovered model: " << default_model << "\n";
            }
        } else if (default_model == "models/vp9_to_vp9_discovered.bin" &&
                   std::filesystem::exists(fallback_av1, ec) &&
                   hcdt::load_discovered_model_binary(model, fallback_av1)) {
            model.source_codec = static_cast<uint32_t>(detected_codec);
            if (opts.verbose) {
                std::cout << "[Model] Codec-specific model '" << default_model
                          << "' not found; loaded '" << fallback_av1 << "'.\n";
            }
        } else if (default_model != fallback_h264 &&
                   std::filesystem::exists(fallback_h264, ec) &&
                   hcdt::load_discovered_model_binary(model, fallback_h264)) {
            model.source_codec = static_cast<uint32_t>(detected_codec);
            if (opts.verbose) {
                std::cout << "[Model] Codec-specific model '" << default_model
                          << "' not found; loaded '" << fallback_h264 << "'.\n";
            }
        } else {
            model = hcdt::make_handcrafted_heuristic_baseline_model();
            model.source_codec = static_cast<uint32_t>(detected_codec);
            if (opts.verbose) {
                std::cout << "[Model] Discovered model not found at '" << default_model
                          << "'; using handcrafted heuristic baseline.\n";
            }
        }
    }

    hcdt::TranscodeStats stats{};
    if (!hcdt::run_h264_to_vp9_transcode(gpu_mgr, model, opts, stats)) {
        return 1;
    }
    return 0;
}

struct BenchRow {
    std::string name;
    std::string gpus_label;
    double fps = 0.0;
    double core_fps = 0.0;
    int keyframes = 0;
    double kbps = 0.0;
    double size_kb = 0.0;
    double psnr_y = 0.0;
    double psnr_yuv = 0.0;
    std::string verify_status;
    bool ok = false;
    bool is_libvpx_stock = false;
    bool has_guidance_telemetry = false;
    hcdt::LibvpxTranscodeStatsExtras extras{};
};

int cmd_benchmark(int argc, char** argv) {
    std::string input_path;
    std::string model_path;
    std::string backend_filter = "all";
    int max_frames = 0;
    int qoffset = 0;
    int cpu_used = 2;
    int cq_level = 0;
    int libvpx_threads = 8;
    int custom_keyint = 0;
    hcdt::GuidanceAblationMask ablation = hcdt::GuidanceAblationMask::AllNoAq;
    bool ablation_sweep = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "--frames" || arg == "--max-frames") && i + 1 < argc) {
            max_frames = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--qoffset" && i + 1 < argc) {
            qoffset = std::atoi(argv[++i]);
        } else if (arg == "--keyint" && i + 1 < argc) {
            custom_keyint = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--backend" && i + 1 < argc) {
            backend_filter = argv[++i];
            std::transform(backend_filter.begin(), backend_filter.end(), backend_filter.begin(),
                           [](unsigned char c) { return char(std::tolower(c)); });
            hcdt::TranscodeBackend dummy{};
            if (backend_filter != "all" && backend_filter != "libvpx" &&
                !parse_backend_arg(backend_filter, dummy)) {
                std::cerr << "[benchmark] Unsupported --backend '" << backend_filter
                          << "' (expected all, libvpx, cuda-fast, libvpx-stock, or libvpx-guided).\n";
                return 1;
            }
        } else if (arg == "--cpu-used" && i + 1 < argc) {
            cpu_used = std::clamp(std::atoi(argv[++i]), 0, 8);
        } else if (arg == "--cq" && i + 1 < argc) {
            cq_level = std::clamp(std::atoi(argv[++i]), 0, 63);
        } else if (arg == "--ablation" && i + 1 < argc) {
            const std::string astr = argv[++i];
            if (!parse_ablation_arg(astr, ablation)) {
                std::cerr << "[benchmark] Unsupported --ablation '" << astr
                          << "' (expected all, part-only, part+mv, part+mv+filter, with-aq, mv-only, filter-only, or tx-only).\n";
                return 1;
            }
        } else if (arg == "--ablation-sweep") {
            ablation_sweep = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            libvpx_threads = std::clamp(std::atoi(argv[++i]), 1, 64);
        } else {
            std::cerr << "[benchmark] Unknown or incomplete option: " << arg << "\n";
            return 1;
        }
    }

    const bool run_stock =
        (backend_filter == "all" || backend_filter == "libvpx" ||
         backend_filter == "libvpx-stock" || backend_filter == "stock" || ablation_sweep);
    const bool run_guided =
        (backend_filter == "all" || backend_filter == "libvpx" ||
         backend_filter == "libvpx-guided" || backend_filter == "guided" || ablation_sweep);
    const bool run_gpu =
        (backend_filter == "all" || backend_filter == "cuda-fast" || backend_filter == "cuda_fast" || backend_filter == "gpu" || backend_filter == "cuda");

    hcdt::MultiGpuManager gpu_mgr(2);
    gpu_mgr.print_summary();

    const std::filesystem::path bench_dir =
        std::filesystem::temp_directory_path() / "hcdt_vp9_benchmark_tmp";
    std::error_code ec;
    std::filesystem::create_directories(bench_dir, ec);

    bool synthesized_input = false;
    if (input_path.empty()) {
        const int synth_frames = (max_frames > 0) ? max_frames : 120;
        input_path = (bench_dir / "bench_source_1280x720.mp4").string();
        std::cout << "[Benchmark] Synthesizing " << synth_frames
                  << "-frame 1280x720@30fps H.264 test clip (OpenH264 in-process)...\n";
        if (!hcdt::synthesize_h264_clip_inproc(input_path, 1280, 720, synth_frames, 30, 1, 22, 30) ||
            !std::filesystem::exists(input_path, ec)) {
            std::cerr << "[Benchmark] Failed to synthesize benchmark H.264 clip.\n";
            return 1;
        }
        synthesized_input = true;
    }

    if (model_path.empty()) {
        model_path = detect_default_model_for_input(input_path);
    }

    // Decode source frames once for uniform ground-truth PSNR reference across all encoders
    std::vector<hcdt::FrameCompressedIR> src_frames;
    double stream_fps = 30.0;
    int width = 0, height = 0;
    hcdt::SourceCodecKind src_codec = hcdt::SourceCodecKind::H264;
    {
        auto fe = hcdt::create_source_frontend(input_path);
        if (!fe) return 1;
        const auto sinfo = fe->stream_info();
        width = sinfo.width;
        height = sinfo.height;
        src_codec = sinfo.codec;
        stream_fps = (sinfo.fps_den > 0 && sinfo.fps_num > 0)
                         ? (static_cast<double>(sinfo.fps_num) / sinfo.fps_den)
                         : 30.0;
        hcdt::FrameCompressedIR f;
        while (fe->read_next_frame(f)) {
            src_frames.push_back(std::move(f));
            if (max_frames > 0 && static_cast<int>(src_frames.size()) >= max_frames) break;
        }
        fe->close();
    }
    const int num_frames = static_cast<int>(src_frames.size());
    if (num_frames <= 0) {
        std::cerr << "[Benchmark] Input video contains 0 frames.\n";
        return 1;
    }

    // Load or auto-discover model
    hcdt::DiscoveredTranscodeModel discovered_model{};
    if (std::filesystem::exists(model_path, ec) &&
        hcdt::load_discovered_model_binary(discovered_model, model_path)) {
        std::cout << "[Benchmark] Loaded Discovered Model: " << model_path << "\n";
    } else if (std::filesystem::exists("models/h264_to_vp9_discovered.bin", ec) &&
               hcdt::load_discovered_model_binary(discovered_model, "models/h264_to_vp9_discovered.bin")) {
        discovered_model.source_codec = static_cast<uint32_t>(src_codec);
        std::cout << "[Benchmark] Fallback Loaded Model: models/h264_to_vp9_discovered.bin"
                  << " (source_codec=" << codec_model_stem(src_codec) << ")\n";
    } else {
        std::cout << "[Benchmark] Model not found at '" << model_path
                  << "'; running quick Flip-Graph Discovery...\n";
        const std::filesystem::path disc_scratch = bench_dir / "disc_corpus";
        std::filesystem::create_directories(disc_scratch, ec);
        std::vector<hcdt::FrameCompressedIR> cframes;
        std::vector<hcdt::SuperblockOracleSample> osamples;
        std::vector<std::string> disc_inputs = {input_path};
        if (!hcdt::build_discovery_corpus(gpu_mgr, disc_inputs, disc_scratch.string(), 2, cframes, osamples, src_codec)) {
            std::cerr << "[Benchmark] Auto-discovery corpus generation failed.\n";
            return 1;
        }
        hcdt::DiscoveryConfig dcfg{};
        dcfg.target_codec = src_codec;
        dcfg.search_iterations = 250;
        dcfg.search_time_budget_sec = 8.0;
        dcfg.max_gpus = gpu_mgr.num_gpus();
        dcfg.verbose = true;
        discovered_model = hcdt::run_full_transcode_discovery(gpu_mgr, osamples, cframes, dcfg);
        if (std::filesystem::path(model_path).has_parent_path()) {
            std::filesystem::create_directories(std::filesystem::path(model_path).parent_path(), ec);
        }
        hcdt::save_discovered_model_binary(discovered_model, model_path);
    }

    const int bench_keyint = (custom_keyint > 0) ? custom_keyint : std::clamp(num_frames / 2, 15, 60);

    // Untimed 2-frame warmup so WDDM CUDA contexts & persistent pools are warm
    if (run_gpu || run_guided) {
        hcdt::TranscodeOptions warm{};
        warm.input_path = input_path;
        warm.output_path = (bench_dir / "warmup.ivf").string();
        warm.backend = hcdt::TranscodeBackend::CudaFast;
        warm.keyint = 1;
        warm.max_frames = std::min(num_frames, std::max(2, gpu_mgr.num_gpus()));
        warm.num_gpus = gpu_mgr.num_gpus();
        warm.verify_decode = false;
        warm.verbose = false;
        hcdt::TranscodeStats wstats{};
        hcdt::run_h264_to_vp9_transcode(gpu_mgr, discovered_model, warm, wstats);
    }

    std::vector<BenchRow> rows;

    auto run_libvpx_bench_row = [&](const std::string& label,
                                    const std::string& out_tag,
                                    hcdt::TranscodeBackend backend_mode,
                                    hcdt::GuidanceAblationMask abl_mode) {
        BenchRow row{};
        row.name = label;
        row.gpus_label = (backend_mode == hcdt::TranscodeBackend::LibvpxGuided)
                             ? ("CPU " + std::to_string(libvpx_threads) + "T + GPU0")
                             : ("CPU " + std::to_string(libvpx_threads) + "T");
        row.is_libvpx_stock = (backend_mode == hcdt::TranscodeBackend::LibvpxStock);

        const std::string out_ivf = (bench_dir / (out_tag + ".ivf")).string();
        hcdt::TranscodeOptions topts{};
        topts.input_path = input_path;
        topts.output_path = out_ivf;
        topts.backend = backend_mode;
        topts.ablation = abl_mode;
        topts.cpu_used = cpu_used;
        topts.cq_level = cq_level;
        topts.libvpx_threads = libvpx_threads;
        topts.qindex_offset = qoffset;
        topts.keyint = bench_keyint;
        topts.max_frames = max_frames;
        topts.num_gpus = 1;
        topts.verify_decode = false;
        topts.verbose = false;

        hcdt::TranscodeStats stats{};
        std::cout << "  -> Running " << label << " (" << row.gpus_label << ")...\n";
        if (!hcdt::run_h264_to_vp9_transcode(gpu_mgr, discovered_model, topts, stats)) {
            row.verify_status = "FAIL (encode)";
            rows.push_back(row);
            return;
        }

        row.fps = stats.fps;
        row.core_fps = (stats.encode_wall_sec > 1e-9)
                           ? (static_cast<double>(stats.frames_transcoded) / stats.encode_wall_sec)
                           : stats.fps;
        row.keyframes = stats.keyframes_count;
        row.size_kb = static_cast<double>(stats.output_bytes) / 1024.0;
        row.kbps = (static_cast<double>(stats.output_bytes) * 8.0 * stream_fps) /
                   (static_cast<double>(std::max(1, stats.frames_transcoded)) * 1000.0);
        row.extras = stats.libvpx_extras;
        row.has_guidance_telemetry = (backend_mode == hcdt::TranscodeBackend::LibvpxGuided);

        double py = 0.0, pall = 0.0;
        if (decode_and_eval_vp9_psnr(out_ivf, src_frames, py, pall)) {
            row.psnr_y = py;
            row.psnr_yuv = pall;
            row.verify_status = "PASS";
            row.ok = true;
        } else {
            row.verify_status = "FAIL (decode)";
        }
        rows.push_back(row);
    };

    auto run_hcdt_bench_row = [&](const std::string& label,
                                  const std::string& out_tag,
                                  const hcdt::DiscoveredTranscodeModel& mdl,
                                  int gpus,
                                  bool altref,
                                  bool segments) {
        BenchRow row{};
        row.name = label;
        row.gpus_label = std::to_string(std::min(gpus, gpu_mgr.num_gpus())) + "x GPU";

        const std::string out_ivf = (bench_dir / (out_tag + ".ivf")).string();
        hcdt::TranscodeOptions topts{};
        topts.input_path = input_path;
        topts.output_path = out_ivf;
        topts.backend = hcdt::TranscodeBackend::CudaFast;
        topts.cq_level = cq_level;
        topts.qindex_offset = qoffset;
        topts.keyint = bench_keyint;
        topts.max_frames = max_frames;
        topts.num_gpus = gpus;
        topts.enable_altref = altref;
        topts.enable_segments = segments;
        topts.verify_decode = false;
        topts.verbose = false;

        hcdt::TranscodeStats stats{};
        std::cout << "  -> Running " << label << " (" << row.gpus_label << ")...\n";
        if (!hcdt::run_h264_to_vp9_transcode(gpu_mgr, mdl, topts, stats)) {
            row.verify_status = "FAIL (encode)";
            rows.push_back(row);
            return;
        }

        row.fps = stats.fps;
        row.core_fps = (stats.encode_wall_sec > 1e-9)
                           ? (static_cast<double>(stats.frames_transcoded) / stats.encode_wall_sec)
                           : stats.fps;
        row.keyframes = stats.keyframes_count;
        row.size_kb = static_cast<double>(stats.output_bytes) / 1024.0;
        row.kbps = (static_cast<double>(stats.output_bytes) * 8.0 * stream_fps) /
                   (static_cast<double>(std::max(1, stats.frames_transcoded)) * 1000.0);

        double py = 0.0, pall = 0.0;
        if (!decode_and_eval_vp9_psnr(out_ivf, src_frames, py, pall)) {
            row.verify_status = "FAIL (decode)";
            rows.push_back(row);
            return;
        }
        row.psnr_y = py;
        row.psnr_yuv = pall;

        hcdt::TranscodeOptions vopts = topts;
        vopts.output_path = (bench_dir / (out_tag + "_verify.ivf")).string();
        vopts.max_frames = std::min(num_frames, bench_keyint * 2);
        vopts.verify_decode = true;
        hcdt::TranscodeStats vstats{};
        if (hcdt::run_h264_to_vp9_transcode(gpu_mgr, mdl, vopts, vstats) &&
            vstats.max_recon_drift_lsb == 0) {
            row.verify_status = "PASS (0-LSB)";
            row.ok = true;
        } else {
            row.verify_status = "FAIL (drift=" + std::to_string(vstats.max_recon_drift_lsb) + ")";
        }
        rows.push_back(row);
    };

    if (run_stock) {
        run_libvpx_bench_row("libvpx-stock (-cpu-used " + std::to_string(cpu_used) + ")",
                             "libvpx_stock_c" + std::to_string(cpu_used),
                             hcdt::TranscodeBackend::LibvpxStock,
                             hcdt::GuidanceAblationMask::AllNoAq);
    }

    if (run_guided) {
        if (ablation_sweep) {
            static const hcdt::GuidanceAblationMask kSweep[] = {
                hcdt::GuidanceAblationMask::AllNoAq,
                hcdt::GuidanceAblationMask::PartitionOnly,
                hcdt::GuidanceAblationMask::PartPlusMv,
                hcdt::GuidanceAblationMask::PartMvFilter,
                hcdt::GuidanceAblationMask::WithAq
            };
            for (int k = 0; k < 5; ++k) {
                const std::string aname = ablation_to_string(kSweep[k]);
                run_libvpx_bench_row(
                    "libvpx-guided (-cpu-used " + std::to_string(cpu_used) + ", " + aname + ")",
                    "libvpx_guided_" + std::to_string(k),
                    hcdt::TranscodeBackend::LibvpxGuided,
                    kSweep[k]);
            }
        } else {
            const std::string aname = ablation_to_string(ablation);
            run_libvpx_bench_row(
                "libvpx-guided (-cpu-used " + std::to_string(cpu_used) + ", " + aname + ")",
                "libvpx_guided_main",
                hcdt::TranscodeBackend::LibvpxGuided,
                ablation);
        }
    }

    if (run_gpu) {
        if (gpu_mgr.num_gpus() >= 2) {
            run_hcdt_bench_row("cuda-fast (2x GPU)", "gpu_2x",
                               discovered_model, 2, true, true);
        }
        run_hcdt_bench_row("cuda-fast (1x GPU)", "gpu_1x",
                           discovered_model, 1, true, true);
    }

    double ref_fps = 0.0;
    double ref_core_fps = 0.0;
    double ref_kbps = 0.0;
    double ref_psnr_y = 0.0;
    for (const auto& r : rows) {
        if (r.is_libvpx_stock && r.fps > 0.0) {
            ref_fps = r.fps;
            ref_core_fps = r.core_fps;
            ref_kbps = r.kbps;
            ref_psnr_y = r.psnr_y;
            break;
        }
    }
    if (ref_fps <= 0.0 && !rows.empty() && rows[0].fps > 0.0) {
        ref_fps = rows[0].fps;
        ref_core_fps = rows[0].core_fps;
        ref_kbps = rows[0].kbps;
        ref_psnr_y = rows[0].psnr_y;
    }

    std::cout << "\n### HCDT-VP9 Head-to-Head Benchmark (" << width << "x" << height
              << ", " << codec_model_stem(src_codec) << " source, " << num_frames
              << " frames @ " << std::fixed << std::setprecision(1) << stream_fps
              << " fps, keyint=" << bench_keyint << ", cpu-used=" << cpu_used << ")\n\n";
    std::cout << "| Encoder Backend | Compute | E2E FPS | Core FPS | Speedup (E2E / Core) | Bitrate (kbps) | dRate (%) | Y-PSNR (dB) | dPSNR (dB) | YUV-PSNR (dB) | Verify |\n";
    std::cout << "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |\n";

    bool any_guided = false;
    for (const auto& r : rows) {
        if (r.has_guidance_telemetry) any_guided = true;
        const double speedup_e2e = (ref_fps > 1e-9) ? (r.fps / ref_fps) : 0.0;
        const double speedup_core = (ref_core_fps > 1e-9) ? (r.core_fps / ref_core_fps) : 0.0;
        const double drate_pct = (ref_kbps > 1e-9) ? (100.0 * (r.kbps - ref_kbps) / ref_kbps) : 0.0;
        const double dpsnr_y = (ref_psnr_y > 0.0) ? (r.psnr_y - ref_psnr_y) : 0.0;
        std::cout << "| " << r.name
                  << " | " << r.gpus_label
                  << " | " << std::fixed << std::setprecision(2) << r.fps
                  << " | " << std::fixed << std::setprecision(2) << r.core_fps
                  << " | " << std::fixed << std::setprecision(2) << speedup_e2e << "x / "
                  << std::fixed << std::setprecision(2) << speedup_core << "x"
                  << " | " << std::fixed << std::setprecision(1) << r.kbps
                  << " | " << std::showpos << std::fixed << std::setprecision(2) << drate_pct << "%" << std::noshowpos
                  << " | " << std::fixed << std::setprecision(2) << r.psnr_y
                  << " | " << std::showpos << std::fixed << std::setprecision(2) << dpsnr_y << std::noshowpos
                  << " | " << std::fixed << std::setprecision(2) << r.psnr_yuv
                  << " | " << r.verify_status << " |\n";
    }
    std::cout << "\n";

    if (any_guided) {
        std::cout << "#### Guided `libvpx` Pruning Telemetry\n\n";
        std::cout << "| Guided Variant | Part Hard-Lock (%) | Part Soft-2 (%) | MV Local-Refine (%) | Filter Pruned (%) | TX Pruned (%) | Intra Pruned (%) | Skip Early | Avg QP |\n";
        std::cout << "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
        for (const auto& r : rows) {
            if (!r.has_guidance_telemetry) continue;
            std::cout << "| " << r.name
                      << " | " << std::fixed << std::setprecision(1) << r.extras.part_hard_lock_pct << "%"
                      << " | " << std::fixed << std::setprecision(1) << r.extras.part_soft_shortlist_pct << "%"
                      << " | " << std::fixed << std::setprecision(1) << r.extras.mv_local_refine_pct << "%"
                      << " | " << std::fixed << std::setprecision(1) << r.extras.filter_pruned_pct << "%"
                      << " | " << std::fixed << std::setprecision(1) << r.extras.tx_pruned_pct << "%"
                      << " | " << std::fixed << std::setprecision(1) << r.extras.intra_pruned_pct << "%"
                      << " | " << r.extras.skip_early_exits
                      << " | " << std::fixed << std::setprecision(1) << r.extras.avg_qp_used << " |\n";
        }
        std::cout << "\n";
    }

    std::filesystem::remove_all(bench_dir, ec);
    (void)synthesized_input;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string subcmd = argv[1];
    try {
        if (subcmd == "selftest") {
            return cmd_selftest();
        }
        if (subcmd == "discover") {
            return cmd_discover(argc, argv);
        }
        if (subcmd == "transcode") {
            return cmd_transcode(argc, argv);
        }
        if (subcmd == "benchmark") {
            return cmd_benchmark(argc, argv);
        }
        if (subcmd == "inspect-model") {
            return cmd_inspect_model(argc, argv);
        }
        if (subcmd == "-h" || subcmd == "--help" || subcmd == "help") {
            print_usage(argv[0]);
            return 0;
        }

        std::cerr << "Unknown subcommand: '" << subcmd << "'\n\n";
        print_usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] Unhandled exception: " << ex.what() << "\n";
        return 1;
    }
}
