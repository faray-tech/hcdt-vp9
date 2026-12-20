#include "hcdt/common.hpp"
#include "hcdt/transcoder.hpp"

#include "hcdt/codec_frontend.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/gop_altref_scheduler.hpp"
#include "hcdt/quant_segment_dp.hpp"
#include "hcdt/vp9_spec_wrapper.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern "C" int vp9_quantizer_to_qindex(int quantizer);

extern "C" {
#include "vp9/common/vp9_quant_common.h"
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
}

namespace hcdt {

namespace {

constexpr int kMaxCachedGpuDevices = 16;

struct PersistentGpuEncoderSlot {
    std::mutex mtx;
    int width = 0;
    int height = 0;
    std::unique_ptr<GpuVp9EncoderEngine> engine;
    std::unique_ptr<Vp9BitstreamPacker> packer;
};

PersistentGpuEncoderSlot& get_persistent_gpu_slot(int device_id) {
    static PersistentGpuEncoderSlot pool[kMaxCachedGpuDevices];
    const int idx = std::clamp(device_id, 0, kMaxCachedGpuDevices - 1);
    return pool[idx];
}

std::string to_lower_ext(const std::string& path) {
    std::filesystem::path p(path);
    std::string ext = p.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext;
}

bool remux_ivf_to_container_inproc(const std::string& ivf_path, const std::string& out_path) {
    AVFormatContext* in_ctx = nullptr;
    if (avformat_open_input(&in_ctx, ivf_path.c_str(), nullptr, nullptr) < 0 || !in_ctx) {
        return false;
    }
    if (avformat_find_stream_info(in_ctx, nullptr) < 0 || in_ctx->nb_streams == 0) {
        avformat_close_input(&in_ctx);
        return false;
    }
    const std::string ext = to_lower_ext(out_path);
    const char* fmt_name = (ext == ".webm") ? "webm" : ((ext == ".mkv") ? "matroska" : nullptr);
    AVFormatContext* out_ctx = nullptr;
    if (avformat_alloc_output_context2(&out_ctx, nullptr, fmt_name, out_path.c_str()) < 0 || !out_ctx) {
        avformat_close_input(&in_ctx);
        return false;
    }
    AVStream* in_st = in_ctx->streams[0];
    AVStream* out_st = avformat_new_stream(out_ctx, nullptr);
    if (!out_st || avcodec_parameters_copy(out_st->codecpar, in_st->codecpar) < 0) {
        avformat_free_context(out_ctx);
        avformat_close_input(&in_ctx);
        return false;
    }
    out_st->codecpar->codec_tag = 0;
    out_st->time_base = in_st->time_base;
    out_st->avg_frame_rate = in_st->avg_frame_rate;
    out_st->r_frame_rate = in_st->r_frame_rate;

    if (!(out_ctx->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&out_ctx->pb, out_path.c_str(), AVIO_FLAG_WRITE) < 0) {
            avformat_free_context(out_ctx);
            avformat_close_input(&in_ctx);
            return false;
        }
    }
    bool ok = (avformat_write_header(out_ctx, nullptr) >= 0);
    AVPacket* pkt = av_packet_alloc();
    while (ok && pkt && av_read_frame(in_ctx, pkt) >= 0) {
        if (pkt->stream_index == 0) {
            pkt->stream_index = out_st->index;
            if (pkt->duration <= 0) pkt->duration = 1;
            av_packet_rescale_ts(pkt, in_st->time_base, out_st->time_base);
            pkt->pos = -1;
            if (av_interleaved_write_frame(out_ctx, pkt) < 0) ok = false;
        }
        av_packet_unref(pkt);
    }
    if (ok && av_write_trailer(out_ctx) < 0) ok = false;
    if (pkt) av_packet_free(&pkt);
    if (!(out_ctx->oformat->flags & AVFMT_NOFILE)) avio_closep(&out_ctx->pb);
    avformat_free_context(out_ctx);
    avformat_close_input(&in_ctx);
    return ok;
}

int run_shell_command(const std::string& inner_cmd) {
#ifdef _WIN32
    const std::string wrapped = "\"" + inner_cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(inner_cmd.c_str());
#endif
}

// Ensures every active segment q_index >= 1 so VP9 lossy DCT/ADST is always active
// (q_index == 0 with zero deltas triggers VP9 lossless 4x4 WHT mode).
void sanitize_lossy_segmentation(FrameQuantSegmentation& seg) {
    seg.base_qindex = std::clamp(seg.base_qindex, 1, 255);
    const int active = std::clamp(seg.num_active_segments, 1, 8);
    seg.num_active_segments = active;
    for (int s = 0; s < 8; ++s) {
        if (s < active && seg.enabled) {
            const int q = std::clamp<int>(seg.seg_abs_qindex[s], 1, 255);
            seg.seg_abs_qindex[s] = static_cast<uint8_t>(q);
            seg.seg_qindex_delta[s] = static_cast<int16_t>(q - seg.base_qindex);
        } else {
            seg.seg_abs_qindex[s] = static_cast<uint8_t>(seg.base_qindex);
            seg.seg_qindex_delta[s] = 0;
        }
    }
}

int map_qstep_ratio_to_qoffset(int mean_base_q, double cur_qoffset, double rate_ratio, double exponent) {
    const int q_eff = std::clamp(static_cast<int>(std::lround(mean_base_q + cur_qoffset)), 1, 255);
    const double qstep_cur = static_cast<double>(vp9_ac_quant(q_eff, 0, VPX_BITS_8));
    const double clamped_ratio = std::clamp(rate_ratio, 0.10, 16.0);
    const double qstep_target = qstep_cur * std::pow(clamped_ratio, exponent);
    int best_q = q_eff;
    double best_diff = 1e30;
    for (int q = 1; q <= 255; ++q) {
        const double d = std::abs(static_cast<double>(vp9_ac_quant(q, 0, VPX_BITS_8)) - qstep_target);
        if (d < best_diff) {
            best_diff = d;
            best_q = q;
        }
    }
    return best_q - mean_base_q;
}

double cmd_bit_share_weight(Vp9FrameRole role) {
    switch (role) {
        case Vp9FrameRole::KeyFrame:           return 2.0;
        case Vp9FrameRole::InvisibleAltRef:    return 2.2;
        case Vp9FrameRole::ShowExistingAltRef: return 0.002;
        case Vp9FrameRole::GoldenRefresh:      return 1.3;
        default:                               return 1.0;
    }
}

// Hierarchical quantizer step scaling across GOP roles:
// KF = 0.74x (~ -13 qindex), ARF = 0.72x, GF = 0.84x, pre-SEF = 1.12x, ARF-leaf = 1.03x, seq P = 1.00x.
int compute_hierarchical_role_qdelta(
    const std::vector<ScheduledVp9Cmd>& cmds,
    size_t ci,
    int gop_n,
    int ambient_q) {
    (void)gop_n;
    const ScheduledVp9Cmd& cmd = cmds[ci];
    double qstep_scale = 1.0;

    if (cmd.role == Vp9FrameRole::KeyFrame) {
        qstep_scale = 0.74;
    } else if (cmd.role == Vp9FrameRole::InvisibleAltRef) {
        qstep_scale = 0.72;
    } else if (cmd.role == Vp9FrameRole::GoldenRefresh) {
        qstep_scale = 0.84;
    } else {
        if (ci + 1 < cmds.size() && cmds[ci + 1].role == Vp9FrameRole::ShowExistingAltRef) {
            // Immediately overwritten by ShowExistingAltRef -> unreferenced leaf
            qstep_scale = 1.12;
        } else {
            bool in_arf_group = false;
            for (int b = static_cast<int>(ci) - 1; b >= 0; --b) {
                const Vp9FrameRole r = cmds[static_cast<size_t>(b)].role;
                if (r == Vp9FrameRole::ShowExistingAltRef || r == Vp9FrameRole::KeyFrame) break;
                if (r == Vp9FrameRole::InvisibleAltRef) {
                    in_arf_group = true;
                    break;
                }
            }
            qstep_scale = in_arf_group ? 1.03 : 1.00;
        }
    }

    return map_qstep_ratio_to_qoffset(ambient_q, 0.0, qstep_scale, 1.0);
}

struct CapturedReconPlanes {
    std::vector<uint8_t> y;
    std::vector<uint8_t> u;
    std::vector<uint8_t> v;
    bool valid = false;
};

struct EncodedPacketEntry {
    int global_pts_idx = 0;
    std::vector<uint8_t> bytes;
};

struct GopWorkItem {
    int gop_idx = 0;
    int g_start = 0;
    std::vector<FrameCompressedIR> frames;
};

struct GopEncodedResult {
    int gop_idx = 0;
    int kf_count = 0;
    int arf_count = 0;
    std::vector<EncodedPacketEntry> packets;
    std::vector<CapturedReconPlanes> recons; // Indexed [0 .. gop_frames.size()-1] when capture_recon
    std::vector<FrameCompressedIR> retained_src_frames; // Retained only when verify_decode is true
};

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

int compute_plane_max_abs_diff(const uint8_t* exp_plane, int exp_stride,
                               const uint8_t* dec_plane, int dec_stride,
                               int w, int h) {
    int max_diff = 0;
    for (int r = 0; r < h; ++r) {
        const uint8_t* erow = exp_plane + static_cast<size_t>(r) * exp_stride;
        const uint8_t* drow = dec_plane + static_cast<size_t>(r) * dec_stride;
        for (int c = 0; c < w; ++c) {
            const int d = std::abs(static_cast<int>(erow[c]) - static_cast<int>(drow[c]));
            if (d > max_diff) max_diff = d;
        }
    }
    return max_diff;
}

bool verify_decoded_vp9_stream(
    const std::string& vp9_path,
    const std::vector<FrameCompressedIR>& src_frames,
    const std::vector<CapturedReconPlanes>* expected_recons,
    double& out_avg_psnr_y,
    double& out_avg_psnr_all,
    int& out_max_drift_lsb) {

    out_avg_psnr_y = 0.0;
    out_avg_psnr_all = 0.0;
    out_max_drift_lsb = 0;

    AVFormatContext* fmt_ctx = nullptr;
    if (avformat_open_input(&fmt_ctx, vp9_path.c_str(), nullptr, nullptr) < 0) {
        std::cerr << "[Verify] Failed to open output VP9 file: " << vp9_path << "\n";
        return false;
    }
    if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        std::cerr << "[Verify] Failed to read VP9 stream info: " << vp9_path << "\n";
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
        std::cerr << "[Verify] No video stream found in output container.\n";
        avformat_close_input(&fmt_ctx);
        return false;
    }

    const AVCodec* dec = avcodec_find_decoder(AV_CODEC_ID_VP9);
    if (!dec) {
        std::cerr << "[Verify] FFmpeg AV_CODEC_ID_VP9 decoder not available.\n";
        avformat_close_input(&fmt_ctx);
        return false;
    }

    AVCodecContext* dec_ctx = avcodec_alloc_context3(dec);
    if (!dec_ctx) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    if (avcodec_parameters_to_context(dec_ctx, fmt_ctx->streams[vstream]->codecpar) < 0) {
        avcodec_free_context(&dec_ctx);
        avformat_close_input(&fmt_ctx);
        return false;
    }
    dec_ctx->thread_count = 1;
    if (avcodec_open2(dec_ctx, dec, nullptr) < 0) {
        std::cerr << "[Verify] Failed to open FFmpeg VP9 decoder.\n";
        avcodec_free_context(&dec_ctx);
        avformat_close_input(&fmt_ctx);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* frm = av_frame_alloc();
    int decoded_idx = 0;
    int decode_errors = 0;
    double sum_psnr_y = 0.0;
    double sum_psnr_all = 0.0;
    int max_drift = 0;

    auto handle_decoded_frame = [&](const AVFrame* f) {
        if (decoded_idx < static_cast<int>(src_frames.size())) {
            const FrameCompressedIR& src = src_frames[static_cast<size_t>(decoded_idx)];
            const int w = src.width;
            const int h = src.height;
            const int uv_w = (w + 1) >> 1;
            const int uv_h = (h + 1) >> 1;

            if (f->width != w || f->height != h) {
                std::cerr << "[Verify] Frame " << decoded_idx << " dimension mismatch: got "
                          << f->width << "x" << f->height << ", expected " << w << "x" << h << "\n";
                ++decode_errors;
            } else {
                const double py = compute_plane_psnr(
                    src.y_plane.data(), src.y_stride, f->data[0], f->linesize[0], w, h);
                const double pu = compute_plane_psnr(
                    src.u_plane.data(), src.uv_stride, f->data[1], f->linesize[1], uv_w, uv_h);
                const double pv = compute_plane_psnr(
                    src.v_plane.data(), src.uv_stride, f->data[2], f->linesize[2], uv_w, uv_h);
                sum_psnr_y += py;
                sum_psnr_all += (6.0 * py + pu + pv) / 8.0;

                if (expected_recons && decoded_idx < static_cast<int>(expected_recons->size())) {
                    const CapturedReconPlanes& exp = (*expected_recons)[static_cast<size_t>(decoded_idx)];
                    if (exp.valid) {
                        const int exp_y_stride =
                            (exp.y.size() == static_cast<size_t>(w) * h) ? w : ((w + 7) & ~7);
                        const int exp_uv_stride =
                            (exp.u.size() == static_cast<size_t>(uv_w) * uv_h) ? uv_w : (((w + 7) >> 3) * 4);
                        const int dy = compute_plane_max_abs_diff(
                            exp.y.data(), exp_y_stride, f->data[0], f->linesize[0], w, h);
                        const int du = compute_plane_max_abs_diff(
                            exp.u.data(), exp_uv_stride, f->data[1], f->linesize[1], uv_w, uv_h);
                        const int dv = compute_plane_max_abs_diff(
                            exp.v.data(), exp_uv_stride, f->data[2], f->linesize[2], uv_w, uv_h);
                        max_drift = std::max({max_drift, dy, du, dv});
                    }
                }
            }
        }
        ++decoded_idx;
    };

    while (av_read_frame(fmt_ctx, pkt) >= 0) {
        if (pkt->stream_index == vstream) {
            const int sret = avcodec_send_packet(dec_ctx, pkt);
            if (sret < 0) {
                std::cerr << "[Verify] avcodec_send_packet error (" << sret
                          << ") near frame " << decoded_idx << "\n";
                ++decode_errors;
            }
            while (true) {
                const int rret = avcodec_receive_frame(dec_ctx, frm);
                if (rret == 0) {
                    handle_decoded_frame(frm);
                    av_frame_unref(frm);
                } else if (rret == AVERROR(EAGAIN) || rret == AVERROR_EOF) {
                    break;
                } else {
                    std::cerr << "[Verify] avcodec_receive_frame error (" << rret << ")\n";
                    ++decode_errors;
                    break;
                }
            }
        }
        av_packet_unref(pkt);
    }

    if (avcodec_send_packet(dec_ctx, nullptr) == 0) {
        while (avcodec_receive_frame(dec_ctx, frm) == 0) {
            handle_decoded_frame(frm);
            av_frame_unref(frm);
        }
    }

    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dec_ctx);
    avformat_close_input(&fmt_ctx);

    if (decoded_idx != static_cast<int>(src_frames.size())) {
        std::cerr << "[Verify] Decoded frame count mismatch: got " << decoded_idx
                  << ", expected " << src_frames.size() << "\n";
        return false;
    }
    if (decode_errors > 0) {
        return false;
    }

    const double denom = std::max(1, decoded_idx);
    out_avg_psnr_y = sum_psnr_y / denom;
    out_avg_psnr_all = sum_psnr_all / denom;
    out_max_drift_lsb = max_drift;
    return true;
}

} // namespace

int probe_input_video_bitrate_kbps(const std::string& input_path, int max_frames) {
    if (input_path.empty()) {
        return 0;
    }

    AVFormatContext* fmt_ctx = nullptr;
    if (avformat_open_input(&fmt_ctx, input_path.c_str(), nullptr, nullptr) < 0) {
        return 0;
    }
    if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        avformat_close_input(&fmt_ctx);
        return 0;
    }

    int vidx = av_find_best_stream(fmt_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vidx < 0) {
        for (unsigned int i = 0; i < fmt_ctx->nb_streams; ++i) {
            if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                vidx = static_cast<int>(i);
                break;
            }
        }
    }
    if (vidx < 0) {
        avformat_close_input(&fmt_ctx);
        return 0;
    }

    AVStream* st = fmt_ctx->streams[vidx];
    double fps = 0.0;
    if (st->avg_frame_rate.num > 0 && st->avg_frame_rate.den > 0) {
        const double afps = av_q2d(st->avg_frame_rate);
        if (afps >= 1.0 && afps <= 240.0) {
            fps = afps;
        }
    }
    if (fps <= 0.0) {
        const AVRational fr = av_guess_frame_rate(fmt_ctx, st, nullptr);
        if (fr.num > 0 && fr.den > 0) {
            const double gfps = av_q2d(fr);
            if (gfps >= 1.0 && gfps <= 240.0) {
                fps = gfps;
            }
        }
    }

    AVPacket* pkt = av_packet_alloc();
    uint64_t total_bytes = 0;
    int pkt_count = 0;
    int64_t min_ts = std::numeric_limits<int64_t>::max();
    int64_t max_ts = std::numeric_limits<int64_t>::min();

    if (pkt) {
        while (av_read_frame(fmt_ctx, pkt) >= 0) {
            if (pkt->stream_index == vidx) {
                if (pkt->size > 0) {
                    total_bytes += static_cast<uint64_t>(pkt->size);
                }
                const int64_t ts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
                if (ts != AV_NOPTS_VALUE) {
                    min_ts = std::min(min_ts, ts);
                    max_ts = std::max(max_ts, ts);
                }
                ++pkt_count;
                if (max_frames > 0 && pkt_count >= max_frames) {
                    av_packet_unref(pkt);
                    break;
                }
            }
            av_packet_unref(pkt);
        }
        av_packet_free(&pkt);
    }

    double dur_sec = 0.0;
    if (pkt_count > 0 && fps > 0.0) {
        dur_sec = static_cast<double>(pkt_count) / fps;
    } else if (pkt_count >= 2 && min_ts < max_ts && st->time_base.num > 0 && st->time_base.den > 0) {
        const double span_sec = static_cast<double>(max_ts - min_ts) * av_q2d(st->time_base);
        if (span_sec > 1e-4) {
            dur_sec = span_sec * (static_cast<double>(pkt_count) / static_cast<double>(pkt_count - 1));
        }
    } else if (pkt_count > 0) {
        dur_sec = static_cast<double>(pkt_count) / 30.0;
    }

    int kbps = 0;
    if (total_bytes > 0 && dur_sec > 1e-6) {
        kbps = static_cast<int>(std::lround(static_cast<double>(total_bytes) * 8.0 / dur_sec / 1000.0));
    }
    if (kbps <= 0 && st->codecpar && st->codecpar->bit_rate > 0) {
        kbps = static_cast<int>(std::lround(static_cast<double>(st->codecpar->bit_rate) / 1000.0));
    }
    if (kbps <= 0 && fmt_ctx->bit_rate > 0) {
        kbps = static_cast<int>(std::lround(static_cast<double>(fmt_ctx->bit_rate) / 1000.0));
    }

    avformat_close_input(&fmt_ctx);
    return std::max(0, kbps);
}

bool run_h264_to_vp9_transcode(
    const MultiGpuManager& gpu_mgr,
    const DiscoveredTranscodeModel& model,
    const TranscodeOptions& opts,
    TranscodeStats& out_stats) {

    out_stats = TranscodeStats{};
    if (opts.input_path.empty() || opts.output_path.empty()) {
        std::cerr << "[Transcode] Both input_path and output_path must be specified.\n";
        return false;
    }

    if (opts.backend == TranscodeBackend::LibvpxStock ||
        opts.backend == TranscodeBackend::LibvpxGuided) {
        if (!run_libvpx_transcode(gpu_mgr, model, opts, out_stats, &out_stats.libvpx_extras)) {
            return false;
        }
        if (opts.verify_decode && out_stats.avg_psnr_y <= 0.0) {
            std::unique_ptr<ISourceCodecFrontend> vfe = create_source_frontend(opts.input_path);
            if (!vfe) {
                return false;
            }
            std::vector<FrameCompressedIR> vframes;
            FrameCompressedIR vf;
            while (vfe->read_next_frame(vf)) {
                vframes.push_back(std::move(vf));
                if (opts.max_frames > 0 && static_cast<int>(vframes.size()) >= opts.max_frames) {
                    break;
                }
            }
            vfe->close();
            double psnr_y = 0.0;
            double psnr_all = 0.0;
            int max_drift = 0;
            if (!verify_decoded_vp9_stream(opts.output_path, vframes, nullptr, psnr_y, psnr_all, max_drift)) {
                return false;
            }
            out_stats.avg_psnr_y = psnr_y;
            out_stats.avg_psnr_all = psnr_all;
            out_stats.max_recon_drift_lsb = 0;
            if (opts.verbose) {
                std::cout << "  Verify Decode: PASS | Y-PSNR: " << out_stats.avg_psnr_y
                          << " dB | YUV-PSNR: " << out_stats.avg_psnr_all << " dB\n";
            }
        }
        return true;
    }

    if (gpu_mgr.num_gpus() <= 0) {
        std::cerr << "[Transcode] No CUDA GPUs available in MultiGpuManager.\n";
        return false;
    }

    Stopwatch wall_timer;

    // 1. Open H.264 compressed-domain frontend
    Stopwatch open_timer;
    std::unique_ptr<ISourceCodecFrontend> frontend = create_source_frontend(opts.input_path);
    if (!frontend) {
        return false;
    }
    const VideoStreamInfo sinfo = frontend->stream_info();
    const int width = sinfo.width;
    const int height = sinfo.height;
    if (width <= 0 || height <= 0) {
        std::cerr << "[Transcode] Invalid stream dimensions: " << width << "x" << height << "\n";
        return false;
    }
    double frontend_ms_acc = open_timer.elapsed_ms();

    const int gop_len = std::max(1, opts.keyint);
    const int requested_gpus = (opts.num_gpus > 0) ? std::clamp(opts.num_gpus, 1, 2) : 2;
    const int num_workers = std::min(requested_gpus, gpu_mgr.num_gpus());

    const uint64_t frame_yuv_bytes =
        static_cast<uint64_t>(width) * height +
        2ULL * static_cast<uint64_t>((width + 1) >> 1) * ((height + 1) >> 1);
    const int est_frames = (opts.max_frames > 0)
                               ? ((sinfo.total_frames_est > 0)
                                      ? std::min(opts.max_frames, static_cast<int>(sinfo.total_frames_est))
                                      : opts.max_frames)
                               : (sinfo.total_frames_est > 0 ? static_cast<int>(sinfo.total_frames_est) : 600);
    const bool capture_recon =
        opts.verify_decode &&
        (frame_yuv_bytes * static_cast<uint64_t>(std::max(1, est_frames)) <= (1536ULL * 1024ULL * 1024ULL));

    int input_kbps = 0;
    int effective_target_kbps = opts.target_bitrate_kbps;
    if (effective_target_kbps > 0 || opts.target_bitrate_ratio > 0.0) {
        input_kbps = probe_input_video_bitrate_kbps(opts.input_path, opts.max_frames);
    }
    if (effective_target_kbps <= 0 && opts.target_bitrate_ratio > 0.0) {
        effective_target_kbps = std::max(
            32, static_cast<int>(std::lround(input_kbps * opts.target_bitrate_ratio)));
        if (opts.verbose) {
            std::cout << "[Transrate] Input video ~" << input_kbps
                      << " kbps -> target " << effective_target_kbps
                      << " kbps (ratio=" << opts.target_bitrate_ratio << ")\n";
        }
    }

    const bool use_rc = (effective_target_kbps > 0);
    const double fps_val = (sinfo.fps_num > 0 && sinfo.fps_den > 0)
        ? (static_cast<double>(sinfo.fps_num) / static_cast<double>(sinfo.fps_den))
        : 30.0;
    const double target_bpf = use_rc
        ? (static_cast<double>(effective_target_kbps) * 1000.0 / std::max(1.0, fps_val))
        : 0.0;
    const double total_target_bits = target_bpf * static_cast<double>(std::max(1, est_frames));
    const double codec_rc_factor =
        (sinfo.codec == SourceCodecKind::H264 || sinfo.codec == SourceCodecKind::VP8) ? 1.25 : 1.45;

    std::mutex rc_mtx;
    std::condition_variable rc_cv;
    bool rc_calibrated = !use_rc;
    double running_qoffset = (opts.qindex_offset != 0)
        ? static_cast<double>(opts.qindex_offset)
        : ((use_rc && input_kbps > 0)
            ? static_cast<double>(std::clamp(
                map_qstep_ratio_to_qoffset(
                    96, 0.0,
                    codec_rc_factor * (static_cast<double>(input_kbps) / static_cast<double>(effective_target_kbps)),
                    0.72),
                -128, 180))
            : 44.0);
    double global_actual_bits = 0.0;
    double global_weighted_frames = 0.0;

    // 2. Overlapped Producer-Consumer Queue:
    //    Main thread decodes H.264 GOPs and pushes immediately while 1 or 2 persistent GPU
    //    worker threads pop and encode GOPs concurrently.
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::condition_variable space_cv;
    std::deque<GopWorkItem> work_queue;
    bool producer_done = false;
    const size_t max_queued_gops = static_cast<size_t>(num_workers * 3);

    std::mutex results_mtx;
    std::vector<GopEncodedResult> completed_gops;

    std::vector<double> worker_gpu_ms(static_cast<size_t>(num_workers), 0.0);
    std::vector<double> worker_cpu_ms(static_cast<size_t>(num_workers), 0.0);
    std::vector<double> worker_encode_sec(static_cast<size_t>(num_workers), 0.0);
    std::vector<uint8_t> worker_ok(static_cast<size_t>(num_workers), 1);

    auto worker_fn = [&](int tid) {
        const int dev_id = gpu_mgr.device(tid).device_id;
        PersistentGpuEncoderSlot& slot = get_persistent_gpu_slot(dev_id);
        std::unique_lock<std::mutex> slot_lock(slot.mtx);

        try {
            if (!slot.engine || slot.width != width || slot.height != height) {
                slot.engine.reset();
                slot.packer.reset();
                slot.engine = std::make_unique<GpuVp9EncoderEngine>(dev_id, width, height, model);
                slot.packer = std::make_unique<Vp9BitstreamPacker>(width, height);
                slot.width = width;
                slot.height = height;
            } else {
                slot.engine->update_model(model);
            }
        } catch (const std::exception& ex) {
            {
                std::lock_guard<std::mutex> lk(results_mtx);
                std::cerr << "[Transcode] Worker " << tid << " (GPU " << dev_id
                          << ") init failed: " << ex.what() << "\n";
                worker_ok[static_cast<size_t>(tid)] = 0;
            }
            {
                std::lock_guard<std::mutex> rclk(rc_mtx);
                rc_calibrated = true;
            }
            rc_cv.notify_all();
            q_cv.notify_all();
            return;
        }

        GpuVp9EncoderEngine& engine = *slot.engine;
        Vp9BitstreamPacker& packer = *slot.packer;
        EncodedVp9FrameData enc_frame;
        std::vector<uint8_t> rec_y, rec_u, rec_v;
        std::vector<FrameCompressedIR> gop_meta;

        while (true) {
            GopWorkItem item;
            {
                std::unique_lock<std::mutex> qlk(q_mtx);
                q_cv.wait(qlk, [&]() {
                    return !work_queue.empty() || producer_done || !worker_ok[static_cast<size_t>(tid)];
                });
                if (!worker_ok[static_cast<size_t>(tid)]) {
                    break;
                }
                if (work_queue.empty()) {
                    if (producer_done) break;
                    continue;
                }
                item = std::move(work_queue.front());
                work_queue.pop_front();
            }
            space_cv.notify_one();

            Stopwatch gop_encode_sw;
            try {
                if (use_rc && item.gop_idx > 0) {
                    std::unique_lock<std::mutex> rclk(rc_mtx);
                    rc_cv.wait(rclk, [&]() {
                        return rc_calibrated || !worker_ok[static_cast<size_t>(tid)];
                    });
                    if (!worker_ok[static_cast<size_t>(tid)]) break;
                }

                const int gop_n = static_cast<int>(item.frames.size());
                // Build lightweight scalar metadata array (zero plane/block copies!)
                gop_meta.assign(static_cast<size_t>(gop_n), FrameCompressedIR{});
                double sum_base_q = 0.0;
                for (int i = 0; i < gop_n; ++i) {
                    const FrameCompressedIR& sf = item.frames[static_cast<size_t>(i)];
                    FrameCompressedIR& mf = gop_meta[static_cast<size_t>(i)];
                    mf.decode_idx = sf.decode_idx;
                    mf.pts_idx = sf.pts_idx;
                    mf.is_keyframe = sf.is_keyframe;
                    mf.intra_fraction = sf.intra_fraction;
                    mf.skip_fraction = sf.skip_fraction;
                    mf.mv_temporal_accel = sf.mv_temporal_accel;
                    sum_base_q += static_cast<double>(
                        model.h264_qp_to_vp9_qindex[std::clamp<int>(sf.base_qp, 0, 51)]);
                }
                const int mean_base_q = (gop_n > 0)
                    ? std::clamp(static_cast<int>(std::lround(sum_base_q / gop_n)), 1, 255)
                    : 128;

                const std::vector<ScheduledVp9Cmd> cmds = schedule_gop_compressed_domain(
                    gop_meta, model.gop, /*force_first_keyframe=*/true, opts.enable_altref);

                std::vector<double> cmd_weights(cmds.size(), 1.0);
                double raw_w_sum = 0.0;
                for (size_t ci = 0; ci < cmds.size(); ++ci) {
                    cmd_weights[ci] = cmd_bit_share_weight(cmds[ci].role);
                    raw_w_sum += cmd_weights[ci];
                }
                const double w_norm = (raw_w_sum > 1e-9) ? (static_cast<double>(gop_n) / raw_w_sum) : 1.0;
                for (double& w : cmd_weights) w *= w_norm;

                double local_gpu_ms = 0.0;
                double local_cpu_ms = 0.0;

                auto run_gop_pass = [&](double start_qoffset, bool dynamic_mini_rc,
                                        GopEncodedResult& out_res, double& out_gop_bits,
                                        double& end_qoffset) {
                    engine.reset_dpb();
                    packer.reset_stream();

                    out_res = GopEncodedResult{};
                    out_res.gop_idx = item.gop_idx;
                    out_res.packets.reserve(static_cast<size_t>(gop_n));
                    if (capture_recon) {
                        out_res.recons.resize(static_cast<size_t>(gop_n));
                    }

                    CapturedReconPlanes dpb_recon[8];
                    std::vector<uint8_t> pending_arf_pkt;
                    bool has_pending_arf = false;

                    double cur_qoff = start_qoffset;
                    double mini_bits = 0.0;
                    double mini_weight = 0.0;
                    int mini_cmds = 0;
                    out_gop_bits = 0.0;

                    for (size_t ci = 0; ci < cmds.size(); ++ci) {
                        const ScheduledVp9Cmd& cmd = cmds[ci];
                        const int local_pts = cmd.output_pts_idx;
                        const int global_pts = item.g_start + local_pts;

                        if (dynamic_mini_rc && mini_cmds == 0) {
                            std::lock_guard<std::mutex> rclk(rc_mtx);
                            cur_qoff = running_qoffset;
                        }

                        if (cmd.role == Vp9FrameRole::ShowExistingAltRef) {
                            Stopwatch cpu_sw;
                            std::vector<uint8_t> pkt = packer.pack_show_existing_frame(cmd.show_existing_idx);
                            local_cpu_ms += cpu_sw.elapsed_ms();

                            if (has_pending_arf) {
                                pkt = build_vp9_superframe(pending_arf_pkt, pkt);
                                pending_arf_pkt.clear();
                                has_pending_arf = false;
                            }

                            if (capture_recon && local_pts >= 0 && local_pts < gop_n) {
                                out_res.recons[static_cast<size_t>(local_pts)] =
                                    dpb_recon[cmd.show_existing_idx & 7];
                            }

                            const double pbits = static_cast<double>(pkt.size()) * 8.0;
                            out_gop_bits += pbits;
                            mini_bits += pbits;
                            mini_weight += cmd_weights[ci];
                            ++mini_cmds;
                            out_res.packets.push_back(EncodedPacketEntry{global_pts, std::move(pkt)});
                        } else {
                            if (cmd.role == Vp9FrameRole::KeyFrame) {
                                ++out_res.kf_count;
                            } else if (cmd.role == Vp9FrameRole::InvisibleAltRef) {
                                ++out_res.arf_count;
                            }

                            const FrameCompressedIR& src_f = item.frames[static_cast<size_t>(cmd.source_frame_idx)];
                            const int base_harmonic_q = static_cast<int>(
                                model.h264_qp_to_vp9_qindex[std::clamp<int>(src_f.base_qp, 0, 51)]);
                            const int cq_shift = (opts.cq_level > 0 && !use_rc)
                                ? (vp9_quantizer_to_qindex(std::clamp(opts.cq_level, 1, 63)) - base_harmonic_q)
                                : 0;
                            const int active_qoff = use_rc
                                ? static_cast<int>(std::lround(cur_qoff))
                                : opts.qindex_offset;
                            const int ambient_q = std::clamp(base_harmonic_q + cq_shift + active_qoff, 1, 255);
                            const int role_q_delta = compute_hierarchical_role_qdelta(cmds, ci, gop_n, ambient_q);
                            const int total_q_offset = (ambient_q - base_harmonic_q) + role_q_delta;

                            Stopwatch dp_sw;
                            FrameQuantSegmentation seg =
                                solve_optimal_vp9_segments_dp(src_f, model, total_q_offset);
                            if (!opts.enable_segments) {
                                const int bq = std::clamp(base_harmonic_q + total_q_offset, 1, 255);
                                seg.enabled = false;
                                seg.num_active_segments = 1;
                                seg.base_qindex = bq;
                                std::fill(seg.mi_segment_ids.begin(), seg.mi_segment_ids.end(), static_cast<uint8_t>(0));
                            }
                            sanitize_lossy_segmentation(seg);
                            local_cpu_ms += dp_sw.elapsed_ms();

                            Stopwatch gpu_sw;
                            engine.encode_frame_on_gpu(
                                src_f, cmd, seg, enc_frame,
                                capture_recon ? &rec_y : nullptr,
                                capture_recon ? &rec_u : nullptr,
                                capture_recon ? &rec_v : nullptr);
                            local_gpu_ms += gpu_sw.elapsed_ms();

                            if (capture_recon) {
                                const uint8_t refresh_mask =
                                    (cmd.role == Vp9FrameRole::KeyFrame) ? 0xFFu : cmd.refresh_frame_flags;
                                for (int s = 0; s < 8; ++s) {
                                    if ((refresh_mask >> s) & 1u) {
                                        dpb_recon[s].y = rec_y;
                                        dpb_recon[s].u = rec_u;
                                        dpb_recon[s].v = rec_v;
                                        dpb_recon[s].valid = true;
                                    }
                                }
                                if (cmd.role != Vp9FrameRole::InvisibleAltRef &&
                                    local_pts >= 0 && local_pts < gop_n) {
                                    out_res.recons[static_cast<size_t>(local_pts)] =
                                        CapturedReconPlanes{rec_y, rec_u, rec_v, true};
                                }
                            }

                            Stopwatch pack_sw;
                            std::vector<uint8_t> pkt = packer.pack_frame(enc_frame);
                            local_cpu_ms += pack_sw.elapsed_ms();

                            if (cmd.pack_with_next) {
                                pending_arf_pkt = std::move(pkt);
                                has_pending_arf = true;
                                mini_weight += cmd_weights[ci];
                                ++mini_cmds;
                            } else {
                                if (has_pending_arf) {
                                    pkt = build_vp9_superframe(pending_arf_pkt, pkt);
                                    pending_arf_pkt.clear();
                                    has_pending_arf = false;
                                }
                                const double pbits = static_cast<double>(pkt.size()) * 8.0;
                                out_gop_bits += pbits;
                                mini_bits += pbits;
                                mini_weight += cmd_weights[ci];
                                ++mini_cmds;
                                out_res.packets.push_back(EncodedPacketEntry{global_pts, std::move(pkt)});
                            }
                        }

                        const bool is_end = (ci + 1 == cmds.size());
                        if (dynamic_mini_rc && !has_pending_arf && (mini_cmds >= 8 || is_end) && mini_weight > 0.1) {
                            std::lock_guard<std::mutex> rclk(rc_mtx);
                            global_actual_bits += mini_bits;
                            global_weighted_frames += mini_weight;
                            const double rem_frames =
                                std::max(12.0, static_cast<double>(est_frames) - global_weighted_frames);
                            const double rem_bits = total_target_bits - global_actual_bits;
                            const double needed_bpf =
                                std::clamp(rem_bits / rem_frames, 0.25 * target_bpf, 3.50 * target_bpf);
                            const double local_bpf = mini_bits / mini_weight;
                            const double ratio = std::clamp(local_bpf / std::max(1.0, needed_bpf), 0.25, 4.0);
                            const int tgt_qoff = map_qstep_ratio_to_qoffset(
                                mean_base_q, running_qoffset, ratio, 0.72 * 0.55);
                            running_qoffset = 0.55 * running_qoffset + 0.45 * static_cast<double>(tgt_qoff);
                            cur_qoff = running_qoffset;
                            mini_bits = 0.0;
                            mini_weight = 0.0;
                            mini_cmds = 0;
                        }
                    }
                    end_qoffset = cur_qoff;
                };

                GopEncodedResult res{};
                if (use_rc && item.gop_idx == 0) {
                    double cur_try_qoff = running_qoffset;
                    if (opts.qindex_offset == 0 && input_kbps > 0 && effective_target_kbps > 0) {
                        const double init_rate_ratio = codec_rc_factor *
                            (static_cast<double>(input_kbps) / static_cast<double>(effective_target_kbps));
                        cur_try_qoff = static_cast<double>(std::clamp(
                            map_qstep_ratio_to_qoffset(mean_base_q, 0.0, init_rate_ratio, 0.72),
                            -128, 180));
                    }
                    double gop0_bits = 0.0;
                    double end_qoff = cur_try_qoff;
                    const double target_gop0_bits = std::max(1.0, target_bpf * static_cast<double>(gop_n));
                    const int max_calib_tries = (opts.qindex_offset != 0) ? 1 : 3;
                    for (int attempt = 0; attempt < max_calib_tries; ++attempt) {
                        run_gop_pass(cur_try_qoff, /*dynamic_mini_rc=*/false, res, gop0_bits, end_qoff);
                        const double ratio = gop0_bits / target_gop0_bits;
                        const int q_eff = std::clamp(
                            static_cast<int>(std::lround(mean_base_q + cur_try_qoff)), 1, 255);
                        const bool saturated = (q_eff <= 1 && ratio < 1.0) || (q_eff >= 255 && ratio > 1.0);
                        if ((ratio >= 0.88 && ratio <= 1.12) || saturated || attempt + 1 >= max_calib_tries) {
                            cur_try_qoff = static_cast<double>(
                                map_qstep_ratio_to_qoffset(mean_base_q, cur_try_qoff, ratio, 0.72));
                            break;
                        }
                        cur_try_qoff = static_cast<double>(
                            map_qstep_ratio_to_qoffset(mean_base_q, cur_try_qoff, ratio, 0.72));
                    }
                    {
                        std::lock_guard<std::mutex> rclk(rc_mtx);
                        running_qoffset = cur_try_qoff;
                        global_actual_bits += gop0_bits;
                        global_weighted_frames += static_cast<double>(gop_n);
                        rc_calibrated = true;
                    }
                    rc_cv.notify_all();
                } else {
                    double start_qoff = static_cast<double>(opts.qindex_offset);
                    if (use_rc) {
                        std::lock_guard<std::mutex> rclk(rc_mtx);
                        start_qoff = running_qoffset;
                    }
                    double gop_bits = 0.0;
                    double end_qoff = start_qoff;
                    run_gop_pass(start_qoff, /*dynamic_mini_rc=*/use_rc, res, gop_bits, end_qoff);
                }

                worker_encode_sec[static_cast<size_t>(tid)] += gop_encode_sw.elapsed_sec();
                worker_gpu_ms[static_cast<size_t>(tid)] += local_gpu_ms;
                worker_cpu_ms[static_cast<size_t>(tid)] += local_cpu_ms;

                if (opts.verify_decode) {
                    res.retained_src_frames = std::move(item.frames);
                }

                {
                    std::lock_guard<std::mutex> rlk(results_mtx);
                    completed_gops.push_back(std::move(res));
                }
            } catch (const std::exception& ex) {
                {
                    std::lock_guard<std::mutex> rlk(results_mtx);
                    std::cerr << "[Transcode] Worker " << tid << " (GPU " << dev_id
                              << ") GOP " << item.gop_idx << " failed: " << ex.what() << "\n";
                    worker_ok[static_cast<size_t>(tid)] = 0;
                }
                {
                    std::lock_guard<std::mutex> rclk(rc_mtx);
                    rc_calibrated = true;
                }
                rc_cv.notify_all();
                q_cv.notify_all();
                break;
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_workers));
    for (int w = 0; w < num_workers; ++w) {
        workers.emplace_back(worker_fn, w);
    }

    // Producer loop: decode source H.264 frames and stream GOP chunks to GPU workers
    uint64_t packet_bytes_sum = 0;
    int total_frames = 0;
    int next_gop_idx = 0;
    std::vector<FrameCompressedIR> cur_batch;
    cur_batch.reserve(static_cast<size_t>(gop_len));

    auto dispatch_batch = [&]() {
        if (cur_batch.empty()) return;
        const int batch_sz = static_cast<int>(cur_batch.size());
        GopWorkItem item{};
        item.gop_idx = next_gop_idx++;
        item.g_start = total_frames;
        item.frames = std::move(cur_batch);
        total_frames += batch_sz;

        cur_batch.clear();
        cur_batch.reserve(static_cast<size_t>(gop_len));

        {
            std::unique_lock<std::mutex> qlk(q_mtx);
            space_cv.wait(qlk, [&]() { return work_queue.size() < max_queued_gops; });
            work_queue.push_back(std::move(item));
        }
        q_cv.notify_one();
    };

    while (true) {
        FrameCompressedIR cur_ir;
        Stopwatch fe_sw;
        const bool got = frontend->read_next_frame(cur_ir);
        frontend_ms_acc += fe_sw.elapsed_ms();
        if (!got) {
            break;
        }
        normalize_ir_frame_to_geometry(cur_ir, width, height);

        const int cur_pts_order = total_frames + static_cast<int>(cur_batch.size());
        if (cur_ir.codec == SourceCodecKind::VP9 ||
            cur_ir.codec == SourceCodecKind::VP8 ||
            cur_ir.codec == SourceCodecKind::AV1 ||
            (cur_ir.pts_idx == 0 && cur_pts_order > 0)) {
            cur_ir.pts_idx = cur_pts_order;
        }
        packet_bytes_sum += cur_ir.packet_bytes;
        cur_batch.push_back(std::move(cur_ir));

        const int read_so_far = total_frames + static_cast<int>(cur_batch.size());
        if (static_cast<int>(cur_batch.size()) >= gop_len) {
            dispatch_batch();
        }
        if (opts.max_frames > 0 && read_so_far >= opts.max_frames) {
            break;
        }
    }
    dispatch_batch();

    {
        Stopwatch fe_close_sw;
        frontend->close();
        frontend_ms_acc += fe_close_sw.elapsed_ms();
    }
    out_stats.frontend_decode_ms = frontend_ms_acc;

    {
        std::lock_guard<std::mutex> qlk(q_mtx);
        producer_done = true;
    }
    q_cv.notify_all();

    for (std::thread& th : workers) {
        if (th.joinable()) {
            th.join();
        }
    }

    for (int w = 0; w < num_workers; ++w) {
        if (!worker_ok[static_cast<size_t>(w)]) {
            return false;
        }
        out_stats.gpu_encode_ms += worker_gpu_ms[static_cast<size_t>(w)];
        out_stats.cpu_entropy_ms += worker_cpu_ms[static_cast<size_t>(w)];
        out_stats.encode_wall_sec =
            std::max(out_stats.encode_wall_sec, worker_encode_sec[static_cast<size_t>(w)]);
    }

    if (total_frames == 0) {
        std::cerr << "[Transcode] Zero decodable frames in: " << opts.input_path << "\n";
        return false;
    }

    if (packet_bytes_sum > 0) {
        out_stats.input_bytes = packet_bytes_sum;
    } else {
        std::error_code ec;
        out_stats.input_bytes = std::filesystem::file_size(opts.input_path, ec);
    }

    // Sort completed GOPs into strict GOP index order [0 .. num_gops - 1]
    std::sort(completed_gops.begin(), completed_gops.end(),
              [](const GopEncodedResult& a, const GopEncodedResult& b) {
                  return a.gop_idx < b.gop_idx;
              });

    for (const GopEncodedResult& gres : completed_gops) {
        out_stats.keyframes_count += gres.kf_count;
        out_stats.altref_frames_promoted += gres.arf_count;
    }

    // 3. Write packets in strict presentation order into IVF (and mux to .webm/.mkv if requested)
    std::filesystem::path out_fs_path(opts.output_path);
    if (out_fs_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_fs_path.parent_path(), ec);
    }

    const std::string ext = to_lower_ext(opts.output_path);
    const bool direct_ivf = (ext == ".ivf" || ext.empty());
    const std::string ivf_target_path = direct_ivf ? opts.output_path : (opts.output_path + ".tmp.ivf");

    {
        IvfFileWriter ivf;
        const int fps_num = sinfo.fps_num > 0 ? sinfo.fps_num : 30;
        const int fps_den = sinfo.fps_den > 0 ? sinfo.fps_den : 1;
        if (!ivf.open(ivf_target_path, width, height, fps_num, fps_den)) {
            std::cerr << "[Transcode] Failed to open IVF output: " << ivf_target_path << "\n";
            return false;
        }

        uint64_t expected_pts = 0;
        for (GopEncodedResult& gres : completed_gops) {
            std::sort(gres.packets.begin(), gres.packets.end(),
                      [](const EncodedPacketEntry& a, const EncodedPacketEntry& b) {
                          return a.global_pts_idx < b.global_pts_idx;
                      });
            for (const EncodedPacketEntry& entry : gres.packets) {
                out_stats.video_stream_bytes += static_cast<uint64_t>(entry.bytes.size());
                if (!ivf.write_packet(entry.bytes.data(), entry.bytes.size(), static_cast<int64_t>(expected_pts))) {
                    std::cerr << "[Transcode] Failed writing IVF frame at PTS " << expected_pts << "\n";
                    ivf.close();
                    return false;
                }
                ++expected_pts;
            }
        }
        ivf.close();
        out_stats.frames_transcoded = static_cast<int>(expected_pts);
    }

    const double encoded_dur_sec = (fps_val > 0.0)
        ? (static_cast<double>(out_stats.frames_transcoded) / fps_val)
        : 0.0;
    out_stats.video_kbps = (encoded_dur_sec > 0.0)
        ? (static_cast<double>(out_stats.video_stream_bytes) * 8.0 / encoded_dur_sec / 1000.0)
        : 0.0;

    if (!direct_ivf) {
        const std::string ffmpeg_bin = hcdt::find_ffmpeg_executable();
        int rc = -1;
        if (opts.mux_audio) {
            std::ostringstream dur_ss;
            dur_ss << std::fixed << std::setprecision(6) << encoded_dur_sec;
            const std::string acodec_args = (ext == ".webm") ? "-c:a libopus -b:a 128k" : "-c:a copy";
            std::string audio_mux_cmd =
                "\"" + ffmpeg_bin + "\" -y -v error -f ivf -i \"" + ivf_target_path + "\"";
            if (opts.max_frames > 0 && encoded_dur_sec > 0.0) {
                audio_mux_cmd += " -t " + dur_ss.str();
            }
            audio_mux_cmd += " -i \"" + opts.input_path +
                             "\" -map 0:v:0 -map 1:a:0? -c:v copy " + acodec_args +
                             " \"" + opts.output_path + "\"";
            rc = run_shell_command(audio_mux_cmd);
        }
        if (rc != 0) {
            if (remux_ivf_to_container_inproc(ivf_target_path, opts.output_path)) {
                rc = 0;
            } else {
                const std::string mux_cmd =
                    "\"" + ffmpeg_bin + "\" -y -v error -f ivf -i \"" + ivf_target_path +
                    "\" -c:v copy \"" + opts.output_path + "\"";
                rc = run_shell_command(mux_cmd);
            }
        }
        std::error_code rm_ec;
        std::filesystem::remove(ivf_target_path, rm_ec);
        if (rc != 0) {
            std::cerr << "[Transcode] FFmpeg container muxing failed (exit code " << rc
                      << ") for: " << opts.output_path << "\n";
            return false;
        }
    }

    std::error_code sz_ec;
    out_stats.output_bytes = std::filesystem::file_size(opts.output_path, sz_ec);
    out_stats.wall_time_sec = wall_timer.elapsed_sec();
    out_stats.fps = (out_stats.wall_time_sec > 1e-9)
                        ? (static_cast<double>(out_stats.frames_transcoded) / out_stats.wall_time_sec)
                        : 0.0;

    // 4. Optional normative VP9 decode verification, PSNR, and 0-LSB GPU/CPU recon drift check
    if (opts.verify_decode) {
        std::vector<FrameCompressedIR> all_frames;
        all_frames.reserve(static_cast<size_t>(total_frames));
        std::vector<CapturedReconPlanes> expected_recons;
        if (capture_recon) {
            expected_recons.reserve(static_cast<size_t>(total_frames));
        }

        for (GopEncodedResult& gres : completed_gops) {
            for (FrameCompressedIR& f : gres.retained_src_frames) {
                all_frames.push_back(std::move(f));
            }
            if (capture_recon) {
                for (CapturedReconPlanes& rp : gres.recons) {
                    expected_recons.push_back(std::move(rp));
                }
            }
        }

        double psnr_y = 0.0;
        double psnr_all = 0.0;
        int max_drift = 0;
        if (!verify_decoded_vp9_stream(
                opts.output_path,
                all_frames,
                capture_recon ? &expected_recons : nullptr,
                psnr_y,
                psnr_all,
                max_drift)) {
            return false;
        }
        out_stats.avg_psnr_y = psnr_y;
        out_stats.avg_psnr_all = psnr_all;
        out_stats.max_recon_drift_lsb = max_drift;
    }

    if (opts.verbose) {
        const double core_fps = (out_stats.encode_wall_sec > 1e-9)
                                    ? (static_cast<double>(out_stats.frames_transcoded) / out_stats.encode_wall_sec)
                                    : out_stats.fps;
        std::cout << "[Transcode] Completed " << out_stats.frames_transcoded << " frames ("
                  << width << "x" << height << ") on " << num_workers << " GPU(s) in "
                  << out_stats.wall_time_sec << " s (" << out_stats.fps
                  << " E2E fps | " << core_fps << " Core GPU+Entropy fps)\n"
                  << "  KeyFrames: " << out_stats.keyframes_count
                  << " | AltRefs Promoted: " << out_stats.altref_frames_promoted
                  << " | Video Bitrate: " << out_stats.video_kbps << " kbps"
                  << " | Output: " << (out_stats.output_bytes / 1024.0) << " KB\n";
        if (opts.verify_decode) {
            std::cout << "  Verify Decode: PASS | Y-PSNR: " << out_stats.avg_psnr_y
                      << " dB | YUV-PSNR: " << out_stats.avg_psnr_all
                      << " dB | Max Recon Drift: " << out_stats.max_recon_drift_lsb << " LSB\n";
        }
    }

    return true;
}

} // namespace hcdt
