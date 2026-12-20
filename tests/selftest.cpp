#include "hcdt/common.hpp"
#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/codec_frontend.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/flip_graph_search.hpp"
#include "hcdt/gop_altref_scheduler.hpp"
#include "hcdt/quant_segment_dp.hpp"
#include "hcdt/transcoder.hpp"
#include "hcdt/vp9_spec_wrapper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
}

namespace hcdt {

namespace {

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

struct ReconSnapshot {
    std::vector<uint8_t> y;
    std::vector<uint8_t> u;
    std::vector<uint8_t> v;
    Vp9FrameRole role = Vp9FrameRole::KeyFrame;
    bool valid = false;
};

bool synthesize_h264_test_clip(const std::string& out_mp4, int width, int height, int num_frames) {
    return synthesize_h264_clip_inproc(out_mp4, width, height, num_frames, 30, 1, 22, 20);
}

bool test_segment_dp_and_gop_scheduler() {
    std::cout << "[SelfTest 2/6] Testing Optimal 8-Segment Quantization DP & AltRef GOP Scheduler...\n";

    // 2A. Test solve_optimal_vp9_segments_dp on a multi-QP / multi-variance synthetic frame
    FrameCompressedIR ir{};
    ir.width = 256;
    ir.height = 192;
    ir.sb_cols = 4;
    ir.sb_rows = 3;
    ir.b4_cols = ir.sb_cols * 16;
    ir.b4_rows = ir.sb_rows * 16;
    ir.mb16_cols = ir.sb_cols * 4;
    ir.mb16_rows = ir.sb_rows * 4;
    ir.y_stride = ir.sb_cols * 64;
    ir.uv_stride = ir.sb_cols * 32;
    ir.base_qp = 24;
    ir.chroma_qp_delta = -2;
    ir.y_plane.assign(static_cast<size_t>(ir.y_stride) * (ir.sb_rows * 64), 128);

    const int num_mbs = ir.mb16_cols * ir.mb16_rows;
    ir.mb_qps.resize(static_cast<size_t>(num_mbs), 24);
    for (int mr = 0; mr < ir.mb16_rows; ++mr) {
        for (int mc = 0; mc < ir.mb16_cols; ++mc) {
            const int idx = mr * ir.mb16_cols + mc;
            const int bucket = ((mr / 3) * 2 + (mc / 8)) & 3;
            const uint8_t qps[4] = {16, 22, 29, 37};
            ir.mb_qps[static_cast<size_t>(idx)] = qps[bucket];

            for (int dy = 0; dy < 16; ++dy) {
                uint8_t* row = ir.y_plane.data() + static_cast<size_t>(mr * 16 + dy) * ir.y_stride + mc * 16;
                for (int dx = 0; dx < 16; ++dx) {
                    if (bucket == 0) {
                        row[dx] = 120; // flat region
                    } else if (bucket == 1) {
                        row[dx] = static_cast<uint8_t>(96 + dx * 2 + dy);
                    } else if (bucket == 2) {
                        row[dx] = static_cast<uint8_t>(((dx ^ dy) & 1) ? 200 : 60);
                    } else {
                        row[dx] = static_cast<uint8_t>((dx * 37 + dy * 53) & 0xFF);
                    }
                }
            }
        }
    }

    const DiscoveredTranscodeModel model = make_handcrafted_heuristic_baseline_model();
    const FrameQuantSegmentation seg = solve_optimal_vp9_segments_dp(ir, model, 0);

    if (!seg.enabled || seg.num_active_segments < 2 || seg.num_active_segments > 8) {
        std::cerr << "  [FAIL] Expected multi-segment DP activation (2..8), got enabled="
                  << seg.enabled << ", active=" << seg.num_active_segments << "\n";
        return false;
    }
    const size_t expected_mi_count = static_cast<size_t>(ir.sb_rows * 8) * (ir.sb_cols * 8);
    if (seg.mi_segment_ids.size() != expected_mi_count) {
        std::cerr << "  [FAIL] Segment MI grid size mismatch.\n";
        return false;
    }
    for (uint8_t sid : seg.mi_segment_ids) {
        if (sid >= seg.num_active_segments) {
            std::cerr << "  [FAIL] Out-of-range segment_id=" << int(sid) << "\n";
            return false;
        }
    }
    for (int s = 0; s < seg.num_active_segments; ++s) {
        const int recon_q = seg.base_qindex + seg.seg_qindex_delta[s];
        if (recon_q < 0 || recon_q > 255 || recon_q != seg.seg_abs_qindex[s]) {
            std::cerr << "  [FAIL] Segment " << s << " qindex delta mismatch.\n";
            return false;
        }
    }
    for (int i = 0; i < 7; ++i) {
        if (seg.seg_tree_probs[i] == 0) {
            std::cerr << "  [FAIL] Segment tree prob[" << i << "] is 0 (must be in [1..255]).\n";
            return false;
        }
    }

    // 2B. Test schedule_gop_compressed_domain + build_vp9_superframe
    std::vector<FrameCompressedIR> gop(12);
    for (int i = 0; i < 12; ++i) {
        gop[i].decode_idx = i;
        gop[i].pts_idx = i;
        gop[i].is_keyframe = (i == 0) ? 1 : 0;
        gop[i].intra_fraction = (i == 0) ? 1.0f : 0.04f;
        gop[i].skip_fraction = 0.40f;
        gop[i].mv_temporal_accel = 1.2f;
    }

    const std::vector<ScheduledVp9Cmd> cmds = schedule_gop_compressed_domain(
        gop, model.gop, /*force_first_keyframe=*/true, /*allow_altref_superframes=*/true);

    if (cmds.empty() || cmds[0].role != Vp9FrameRole::KeyFrame || cmds[0].refresh_frame_flags != 0xFF) {
        std::cerr << "  [FAIL] GOP schedule missing initial KeyFrame with 0xFF refresh.\n";
        return false;
    }

    int arf_cnt = 0;
    int show_existing_cnt = 0;
    int visible_cnt = 0;
    for (size_t c = 0; c < cmds.size(); ++c) {
        if (cmds[c].role == Vp9FrameRole::InvisibleAltRef) {
            ++arf_cnt;
            if (!cmds[c].pack_with_next || c + 1 >= cmds.size() || cmds[c + 1].pack_with_next) {
                std::cerr << "  [FAIL] InvisibleAltRef must pair with an immediately following visible frame.\n";
                return false;
            }
        } else {
            if (cmds[c].role == Vp9FrameRole::ShowExistingAltRef) {
                ++show_existing_cnt;
            }
            if (cmds[c].output_pts_idx != visible_cnt) {
                std::cerr << "  [FAIL] Non-monotonic visible output_pts_idx at cmd " << c << "\n";
                return false;
            }
            ++visible_cnt;
        }
    }
    if (visible_cnt != 12 || arf_cnt < 1 || show_existing_cnt != arf_cnt) {
        std::cerr << "  [FAIL] Unexpected GOP schedule counts: visible=" << visible_cnt
                  << ", arf=" << arf_cnt << ", show_existing=" << show_existing_cnt << "\n";
        return false;
    }

    // Verify VP9 Annex B Superframe index structure
    const std::vector<uint8_t> dummy_arf(310, 0xAA);
    const std::vector<uint8_t> dummy_vis(520, 0x55);
    const std::vector<uint8_t> sf = build_vp9_superframe(dummy_arf, dummy_vis);
    const size_t expected_sf_len = dummy_arf.size() + dummy_vis.size() + 2 + 2 * 2; // mag=2
    if (sf.size() != expected_sf_len) {
        std::cerr << "  [FAIL] Superframe length mismatch: got " << sf.size()
                  << ", expected " << expected_sf_len << "\n";
        return false;
    }
    const uint8_t expected_marker = static_cast<uint8_t>(0xC0u | (1u << 3) | 1u); // mag=2, frames=2 -> 0xC9
    const uint8_t tail_marker = sf.back();
    const uint8_t head_marker = sf[dummy_arf.size() + dummy_vis.size()];
    if (tail_marker != expected_marker || head_marker != expected_marker) {
        std::cerr << "  [FAIL] Superframe marker mismatch.\n";
        return false;
    }

    std::cout << "  [PASS] Segment DP (active_segments=" << seg.num_active_segments
              << ") & AltRef Superframe Scheduler (arf_groups=" << arf_cnt << ") verified.\n";
    return true;
}

bool verify_zero_lsb_clip_direct(
    int device_id,
    const std::string& label,
    const std::string& h264_path,
    const std::string& ivf_path) {

    std::unique_ptr<ISourceCodecFrontend> fe = create_source_frontend(h264_path);
    if (!fe) {
        std::cerr << "  [FAIL] Failed to open synthesized H.264 clip: " << h264_path << "\n";
        return false;
    }
    const VideoStreamInfo sinfo = fe->stream_info();
    const int width = sinfo.width;
    const int height = sinfo.height;
    const int uv_w = (width + 1) >> 1;
    const int uv_h = (height + 1) >> 1;

    std::vector<FrameCompressedIR> frames;
    FrameCompressedIR f;
    while (fe->read_next_frame(f)) {
        frames.push_back(std::move(f));
    }
    fe->close();

    if (frames.empty()) {
        std::cerr << "  [FAIL] Synthesized H.264 clip produced 0 frames.\n";
        return false;
    }

    // Configure baseline model with active multi-segment AQ + guaranteed AltRef Superframes
    DiscoveredTranscodeModel model = make_handcrafted_heuristic_baseline_model();
    model.gop.arf_interval = 6;
    model.gop.max_mv_accel_for_arf = 1000.0f;
    model.gop.max_intra_ratio_for_arf = 0.92f;

    const std::vector<ScheduledVp9Cmd> cmds = schedule_gop_compressed_domain(
        frames, model.gop, /*force_first_keyframe=*/true, /*allow_altref_superframes=*/true);

    GpuVp9EncoderEngine engine(device_id, width, height, model);
    Vp9BitstreamPacker packer(width, height);
    engine.reset_dpb();
    packer.reset_stream();

    IvfFileWriter ivf;
    if (!ivf.open(ivf_path, width, height, sinfo.fps_num, sinfo.fps_den)) {
        std::cerr << "  [FAIL] Failed to open selftest IVF output: " << ivf_path << "\n";
        return false;
    }

    ReconSnapshot dpb_recon[8];
    std::vector<ReconSnapshot> expected_visible(frames.size());
    std::vector<uint8_t> pending_arf_pkt;
    bool has_pending_arf = false;
    uint64_t pts_counter = 0;

    int kf_tested = 0;
    int arf_tested = 0;
    int show_exist_tested = 0;
    int seg_frames_tested = 0;

    for (const ScheduledVp9Cmd& cmd : cmds) {
        if (cmd.role == Vp9FrameRole::ShowExistingAltRef) {
            ++show_exist_tested;
            std::vector<uint8_t> pkt = packer.pack_show_existing_frame(cmd.show_existing_idx);
            if (has_pending_arf) {
                pkt = build_vp9_superframe(pending_arf_pkt, pkt);
                pending_arf_pkt.clear();
                has_pending_arf = false;
            }
            expected_visible[static_cast<size_t>(cmd.output_pts_idx)] =
                dpb_recon[cmd.show_existing_idx & 7];
            expected_visible[static_cast<size_t>(cmd.output_pts_idx)].role = cmd.role;
            ivf.write_packet(pkt.data(), pkt.size(), static_cast<int64_t>(pts_counter++));
            continue;
        }

        if (cmd.role == Vp9FrameRole::KeyFrame) ++kf_tested;
        if (cmd.role == Vp9FrameRole::InvisibleAltRef) ++arf_tested;

        const FrameCompressedIR& src = frames[static_cast<size_t>(cmd.source_frame_idx)];
        FrameQuantSegmentation seg = solve_optimal_vp9_segments_dp(src, model, cmd.qindex_delta);
        sanitize_lossy_segmentation(seg);
        if (seg.enabled && seg.num_active_segments > 1) {
            ++seg_frames_tested;
        }

        EncodedVp9FrameData enc;
        std::vector<uint8_t> ry, ru, rv;
        engine.encode_frame_on_gpu(src, cmd, seg, enc, &ry, &ru, &rv);

        const uint8_t rmask = (cmd.role == Vp9FrameRole::KeyFrame) ? 0xFFu : cmd.refresh_frame_flags;
        for (int slot = 0; slot < 8; ++slot) {
            if ((rmask >> slot) & 1u) {
                dpb_recon[slot] = ReconSnapshot{ry, ru, rv, cmd.role, true};
            }
        }
        if (cmd.role != Vp9FrameRole::InvisibleAltRef) {
            expected_visible[static_cast<size_t>(cmd.output_pts_idx)] =
                ReconSnapshot{ry, ru, rv, cmd.role, true};
        }

        std::vector<uint8_t> pkt = packer.pack_frame(enc);
        if (cmd.pack_with_next) {
            pending_arf_pkt = std::move(pkt);
            has_pending_arf = true;
        } else {
            if (has_pending_arf) {
                pkt = build_vp9_superframe(pending_arf_pkt, pkt);
                pending_arf_pkt.clear();
                has_pending_arf = false;
            }
            ivf.write_packet(pkt.data(), pkt.size(), static_cast<int64_t>(pts_counter++));
        }
    }
    ivf.close();

    // Decode IVF via FFmpeg AV_CODEC_ID_VP9 and compare every Y, U, V pixel for 0-LSB drift
    AVFormatContext* fmt_ctx = nullptr;
    if (avformat_open_input(&fmt_ctx, ivf_path.c_str(), nullptr, nullptr) < 0) {
        std::cerr << "  [FAIL] FFmpeg could not open generated IVF: " << ivf_path << "\n";
        return false;
    }
    if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }

    const AVCodec* dec = avcodec_find_decoder(AV_CODEC_ID_VP9);
    AVCodecContext* dec_ctx = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(dec_ctx, fmt_ctx->streams[0]->codecpar);
    dec_ctx->thread_count = 1;
    if (avcodec_open2(dec_ctx, dec, nullptr) < 0) {
        avcodec_free_context(&dec_ctx);
        avformat_close_input(&fmt_ctx);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* frm = av_frame_alloc();
    int dec_idx = 0;
    int max_drift_lsb = 0;
    bool ok = true;

    auto check_frame = [&](const AVFrame* df) {
        if (dec_idx >= static_cast<int>(expected_visible.size())) {
            std::cerr << "  [FAIL] Extra decoded frame beyond expected count!\n";
            ok = false;
            ++dec_idx;
            return;
        }
        const ReconSnapshot& exp = expected_visible[static_cast<size_t>(dec_idx)];
        if (!exp.valid || df->width != width || df->height != height) {
            std::cerr << "  [FAIL] Invalid decoded frame " << dec_idx << " dimensions.\n";
            ok = false;
            ++dec_idx;
            return;
        }

        const int exp_y_stride =
            (exp.y.size() == static_cast<size_t>(width) * height) ? width : ((width + 7) & ~7);
        const int exp_uv_stride =
            (exp.u.size() == static_cast<size_t>(uv_w) * uv_h) ? uv_w : (((width + 7) >> 3) * 4);

        auto check_plane = [&](const char* pname,
                               const uint8_t* ep, int estride,
                               const uint8_t* dp, int dstride,
                               int pw, int ph) {
            for (int r = 0; r < ph; ++r) {
                for (int c = 0; c < pw; ++c) {
                    const int ev = ep[static_cast<size_t>(r) * estride + c];
                    const int dv = dp[static_cast<size_t>(r) * dstride + c];
                    const int diff = std::abs(ev - dv);
                    if (diff > max_drift_lsb) {
                        max_drift_lsb = diff;
                    }
                    if (diff != 0 && ok) {
                        std::cerr << "  [FAIL] " << label << " Recon Drift at frame=" << dec_idx
                                  << " (role=" << static_cast<int>(exp.role) << ") plane=" << pname
                                  << " (" << c << "," << r << "): GPU=" << ev
                                  << " vs FFmpeg_VP9=" << dv << " (diff=" << diff << " LSB)\n";
                        ok = false;
                    }
                }
            }
        };

        check_plane("Y", exp.y.data(), exp_y_stride, df->data[0], df->linesize[0], width, height);
        check_plane("U", exp.u.data(), exp_uv_stride, df->data[1], df->linesize[1], uv_w, uv_h);
        check_plane("V", exp.v.data(), exp_uv_stride, df->data[2], df->linesize[2], uv_w, uv_h);
        ++dec_idx;
    };

    while (av_read_frame(fmt_ctx, pkt) >= 0) {
        if (pkt->stream_index == 0) {
            if (avcodec_send_packet(dec_ctx, pkt) < 0) {
                std::cerr << "  [FAIL] FFmpeg VP9 decode packet error at frame " << dec_idx << "\n";
                ok = false;
            }
            while (avcodec_receive_frame(dec_ctx, frm) == 0) {
                check_frame(frm);
                av_frame_unref(frm);
            }
        }
        av_packet_unref(pkt);
    }
    if (avcodec_send_packet(dec_ctx, nullptr) == 0) {
        while (avcodec_receive_frame(dec_ctx, frm) == 0) {
            check_frame(frm);
            av_frame_unref(frm);
        }
    }

    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dec_ctx);
    avformat_close_input(&fmt_ctx);

    if (dec_idx != static_cast<int>(frames.size())) {
        std::cerr << "  [FAIL] " << label << " decoded " << dec_idx
                  << " frames, expected " << frames.size() << "\n";
        return false;
    }
    if (!ok || max_drift_lsb != 0) {
        std::cerr << "  [FAIL] " << label << " max_recon_drift_lsb = " << max_drift_lsb << " (must be 0)\n";
        return false;
    }

    std::cout << "  [PASS] " << label << " (" << width << "x" << height << ", " << dec_idx
              << " frames | KF=" << kf_tested << ", ARF=" << arf_tested
              << ", ShowExist=" << show_exist_tested << ", SegFrames=" << seg_frames_tested
              << ") -> max_recon_drift_lsb = 0 LSB!\n";
    return true;
}

bool test_multicodec_native_frontends(
    const std::filesystem::path& tmp_dir,
    const MultiGpuManager& gpu_mgr,
    const DiscoveredTranscodeModel& baseline_model) {

    std::cout << "[SelfTest 4/6] Native Multi-Codec Compressed-Domain Frontends (OpenH264 / Kvazaar->OpenHEVC / dav1d)...\n";

    constexpr int kTestW = 160;
    constexpr int kTestH = 120;
    constexpr int kTestFrames = 16;

    struct CaseSpec {
        const char* label;
        SourceCodecKind expected_codec;
        std::string clip_path;
    };

    const std::vector<CaseSpec> cases = {
        {"H.264 (OpenH264 SVC -> OpenH264)", SourceCodecKind::H264,
         (tmp_dir / "mc_h264_160x120.mp4").string()},
        {"H.265/HEVC (Kvazaar GOP-8 B-frames -> OpenHEVC)", SourceCodecKind::H265,
         (tmp_dir / "mc_h265_160x120.mp4").string()},
        {"AV1 (SVT-AV1 -> dav1d + hcdt_b4 hook)", SourceCodecKind::AV1,
         (tmp_dir / "mc_av1_160x120.ivf").string()}
    };

    for (const auto& tc : cases) {
        bool synth_ok = false;
        if (tc.expected_codec == SourceCodecKind::H264) {
            synth_ok = synthesize_h264_clip_inproc(tc.clip_path, kTestW, kTestH, kTestFrames, 30, 1, 24, 16);
        } else if (tc.expected_codec == SourceCodecKind::H265) {
            synth_ok = synthesize_hevc_clip_inproc(tc.clip_path, kTestW, kTestH, kTestFrames, 30, 1, 24, 16, /*bframes=*/3);
        } else {
            synth_ok = synthesize_av1_clip_inproc(tc.clip_path, kTestW, kTestH, kTestFrames, 30, 1, 30, 16);
        }
        std::error_code ec;
        if (!synth_ok || !std::filesystem::exists(tc.clip_path, ec) ||
            std::filesystem::file_size(tc.clip_path, ec) == 0) {
            std::cerr << "  [FAIL] Failed to synthesize clip in-process for " << tc.label << "\n";
            return false;
        }

        auto fe = create_source_frontend(tc.clip_path);
        if (!fe) {
            std::cerr << "  [FAIL] create_source_frontend failed on " << tc.label << "\n";
            return false;
        }
        const VideoStreamInfo sinfo = fe->stream_info();
        if (sinfo.codec != tc.expected_codec || sinfo.width != kTestW || sinfo.height != kTestH) {
            std::cerr << "  [FAIL] Stream info mismatch on " << tc.label << ": w="
                      << sinfo.width << " h=" << sinfo.height << "\n";
            return false;
        }

        std::vector<FrameCompressedIR> frames;
        FrameCompressedIR f;
        while (fe->read_next_frame(f)) {
            frames.push_back(std::move(f));
        }
        fe->close();

        if (static_cast<int>(frames.size()) != kTestFrames) {
            std::cerr << "  [FAIL] Expected " << kTestFrames << " display-ordered frames for " << tc.label
                      << ", got " << frames.size() << "\n";
            return false;
        }

        int total_inter_b4 = 0, nonzero_mv_b4 = 0, valid_refdist_b4 = 0;
        for (size_t fi = 0; fi < frames.size(); ++fi) {
            const auto& ir = frames[fi];
            if (ir.pts_idx != static_cast<int>(fi) || ir.b4_ref_dist_l0.size() != ir.blocks_4x4.size() ||
                ir.blocks_4x4.empty()) {
                std::cerr << "  [FAIL] IR structural invariant failed on " << tc.label << "\n";
                return false;
            }
            for (size_t bi = 0; bi < ir.blocks_4x4.size(); ++bi) {
                const auto& sb = ir.blocks_4x4[bi];
                if (sb.part_w_px < 4 || sb.part_h_px < 4 || sb.qp_y > 51) {
                    std::cerr << "  [FAIL] Invalid block partition/QP on " << tc.label << "\n";
                    return false;
                }
                if (!(sb.flags & SB4_FLAG_IS_INTRA)) {
                    ++total_inter_b4;
                    if (sb.mv_x_q8 != 0 || sb.mv_y_q8 != 0) ++nonzero_mv_b4;
                    if ((sb.flags & SB4_FLAG_HAS_L0) && ir.b4_ref_dist_l0[bi] != 0) ++valid_refdist_b4;
                }
            }
        }
        if (total_inter_b4 <= 0 || nonzero_mv_b4 <= 0 || valid_refdist_b4 <= 0) {
            std::cerr << "  [FAIL] Missing compressed-domain Inter/MV/RefDist metadata on " << tc.label
                      << " (inter=" << total_inter_b4 << ", nz_mv=" << nonzero_mv_b4
                      << ", ref_dist=" << valid_refdist_b4 << ")\n";
            return false;
        }

        if (tc.expected_codec != SourceCodecKind::H264) {
            TranscodeOptions topts{};
            topts.input_path = tc.clip_path;
            topts.output_path = tc.clip_path + ".vp9.ivf";
            topts.backend = TranscodeBackend::CudaFast;
            topts.keyint = 8;
            topts.num_gpus = 1;
            topts.enable_altref = true;
            topts.enable_segments = true;
            topts.verify_decode = true;
            topts.verbose = false;
            TranscodeStats tstats{};
            if (!run_h264_to_vp9_transcode(gpu_mgr, baseline_model, topts, tstats) ||
                tstats.frames_transcoded != kTestFrames || tstats.max_recon_drift_lsb != 0) {
                std::cerr << "  [FAIL] End-to-end 0-LSB VP9 transcode failed on " << tc.label << "\n";
                return false;
            }
        }
        std::cout << "  [PASS] " << tc.label << " -> " << kTestFrames << " frames, inter_b4=" << total_inter_b4
                  << ", nz_mv=" << nonzero_mv_b4 << ", 0-LSB verified.\n";
    }
    return true;
}

bool test_vp9_to_vp9_transrating(
    const std::filesystem::path& tmp_dir,
    const MultiGpuManager& gpu_mgr,
    const DiscoveredTranscodeModel& baseline_model) {

    std::cout << "[SelfTest 5/6] VP9 -> VP9 Compressed-Domain Transrating (libvpx Frontend + --bitrate-ratio 0.5)...\n";

    const std::string seed_mp4 = (tmp_dir / "selftest_vp9_seed_352x240.mp4").string();
    const std::string vp9_src_webm = (tmp_dir / "selftest_vp9_src_352x240.webm").string();
    if (!synthesize_h264_test_clip(seed_mp4, 352, 240, 30)) {
        std::cerr << "  [FAIL] Could not synthesize 352x240 seed clip for VP9 transrating selftest.\n";
        return false;
    }

    // Encode high-bitrate VP9 .webm source (CQ 16 + AltRef superframes) using stock libvpx
    {
        TranscodeOptions sopts{};
        sopts.input_path = seed_mp4;
        sopts.output_path = vp9_src_webm;
        sopts.backend = TranscodeBackend::LibvpxStock;
        sopts.cpu_used = 3;
        sopts.cq_level = 16;
        sopts.keyint = 15;
        sopts.verify_decode = false;
        sopts.verbose = false;
        TranscodeStats sstats{};
        if (!run_h264_to_vp9_transcode(gpu_mgr, baseline_model, sopts, sstats) ||
            sstats.frames_transcoded != 30) {
            std::cerr << "  [FAIL] Failed to encode VP9 source .webm clip for transrating selftest.\n";
            return false;
        }
    }

    const int src_kbps = probe_input_video_bitrate_kbps(vp9_src_webm);
    if (src_kbps <= 0) {
        std::cerr << "  [FAIL] probe_input_video_bitrate_kbps returned " << src_kbps
                  << " on " << vp9_src_webm << "\n";
        return false;
    }

    // Verify native VP9 compressed-domain frontend extraction
    auto fe = create_source_frontend(vp9_src_webm);
    if (!fe) {
        std::cerr << "  [FAIL] create_source_frontend failed on VP9 source: " << vp9_src_webm << "\n";
        return false;
    }
    const VideoStreamInfo sinfo = fe->stream_info();
    if (sinfo.codec != SourceCodecKind::VP9 || sinfo.width != 352 || sinfo.height != 240) {
        std::cerr << "  [FAIL] VP9 stream_info mismatch: codec=" << static_cast<int>(sinfo.codec)
                  << " w=" << sinfo.width << " h=" << sinfo.height << "\n";
        return false;
    }

    std::vector<FrameCompressedIR> frames;
    FrameCompressedIR f;
    while (fe->read_next_frame(f)) {
        frames.push_back(std::move(f));
    }
    fe->close();

    if (frames.size() != 30) {
        std::cerr << "  [FAIL] Expected 30 display-ordered VP9 frames, got " << frames.size() << "\n";
        return false;
    }

    int total_inter_b4 = 0, nonzero_mv_b4 = 0, valid_refdist_b4 = 0;
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& ir = frames[fi];
        if (ir.codec != SourceCodecKind::VP9 ||
            ir.pts_idx != static_cast<int>(fi) ||
            ir.b4_ref_dist_l0.size() != ir.blocks_4x4.size()) {
            std::cerr << "  [FAIL] VP9 FrameCompressedIR invariant failed at frame " << fi << "\n";
            return false;
        }
        for (size_t bi = 0; bi < ir.blocks_4x4.size(); ++bi) {
            const auto& sb = ir.blocks_4x4[bi];
            if (sb.part_w_px < 4 || sb.part_h_px < 4 || sb.qp_y > 51) {
                std::cerr << "  [FAIL] Invalid VP9 block partition/QP metadata at frame " << fi << "\n";
                return false;
            }
            if (!(sb.flags & SB4_FLAG_IS_INTRA)) {
                ++total_inter_b4;
                if (sb.mv_x_q8 != 0 || sb.mv_y_q8 != 0) ++nonzero_mv_b4;
                if ((sb.flags & SB4_FLAG_HAS_L0) && ir.b4_ref_dist_l0[bi] != 0) ++valid_refdist_b4;
            }
        }
    }
    if (total_inter_b4 <= 0 || nonzero_mv_b4 <= 0 || valid_refdist_b4 <= 0) {
        std::cerr << "  [FAIL] Missing VP9 compressed-domain Inter/MV/RefDist metadata (inter="
                  << total_inter_b4 << ", nz_mv=" << nonzero_mv_b4
                  << ", ref_dist=" << valid_refdist_b4 << ")\n";
        return false;
    }

    DiscoveredTranscodeModel vp9_model = baseline_model;
    vp9_model.source_codec = static_cast<uint32_t>(SourceCodecKind::VP9);
    std::error_code ec;
    if (std::filesystem::exists("models/vp9_to_vp9_discovered.bin", ec)) {
        DiscoveredTranscodeModel loaded{};
        if (load_discovered_model_binary(loaded, "models/vp9_to_vp9_discovered.bin")) {
            vp9_model = loaded;
        }
    }

    // 5A. Transrate VP9 -> VP9 at --bitrate-ratio 0.5 via libvpx-guided
    TranscodeOptions gopts{};
    gopts.input_path = vp9_src_webm;
    gopts.output_path = (tmp_dir / "selftest_vp9_guided_transrate.webm").string();
    gopts.backend = TranscodeBackend::LibvpxGuided;
    gopts.cpu_used = 3;
    gopts.target_bitrate_ratio = 0.5;
    gopts.keyint = 15;
    gopts.verify_decode = true;
    gopts.verbose = false;
    TranscodeStats gstats{};
    if (!run_h264_to_vp9_transcode(gpu_mgr, vp9_model, gopts, gstats) ||
        gstats.frames_transcoded != 30 ||
        gstats.max_recon_drift_lsb != 0 ||
        gstats.avg_psnr_y <= 20.0 ||
        gstats.video_kbps <= 0.0 ||
        gstats.video_kbps >= static_cast<double>(src_kbps)) {
        std::cerr << "  [FAIL] VP9 -> VP9 libvpx-guided transrating (--bitrate-ratio 0.5) failed "
                  << "(frames=" << gstats.frames_transcoded
                  << ", src_kbps=" << src_kbps
                  << ", out_kbps=" << gstats.video_kbps
                  << ", psnr_y=" << gstats.avg_psnr_y << ")\n";
        return false;
    }

    // 5B. Transrate VP9 -> VP9 at --bitrate-ratio 0.5 via Multi-GPU custom encoder (0-LSB verified)
    TranscodeOptions uopts{};
    uopts.input_path = vp9_src_webm;
    uopts.output_path = (tmp_dir / "selftest_vp9_gpu_transrate.webm").string();
    uopts.backend = TranscodeBackend::CudaFast;
    uopts.target_bitrate_ratio = 0.5;
    uopts.keyint = 15;
    uopts.num_gpus = gpu_mgr.num_gpus();
    uopts.enable_altref = true;
    uopts.enable_segments = true;
    uopts.verify_decode = true;
    uopts.verbose = false;
    TranscodeStats ustats{};
    if (!run_h264_to_vp9_transcode(gpu_mgr, vp9_model, uopts, ustats) ||
        ustats.frames_transcoded != 30 ||
        ustats.max_recon_drift_lsb != 0 ||
        ustats.avg_psnr_y <= 20.0 ||
        ustats.video_kbps <= 0.0 ||
        ustats.video_kbps >= static_cast<double>(src_kbps)) {
        std::cerr << "  [FAIL] VP9 -> VP9 GPU transrating (--bitrate-ratio 0.5) failed "
                  << "(frames=" << ustats.frames_transcoded
                  << ", drift=" << ustats.max_recon_drift_lsb
                  << ", src_kbps=" << src_kbps
                  << ", out_kbps=" << ustats.video_kbps << ")\n";
        return false;
    }

    std::cout << "  [PASS] VP9 -> VP9 Transrating (352x240, 30 frames | inter_b4=" << total_inter_b4
              << ", nz_mv=" << nonzero_mv_b4
              << " | src=" << src_kbps << " kbps -> guided=" << gstats.video_kbps
              << " kbps, gpu=" << ustats.video_kbps
              << " kbps, max_recon_drift_lsb=0 LSB)!\n";
    return true;
}

bool test_vp8_to_vp9_transcode(
    const std::filesystem::path& tmp_dir,
    const MultiGpuManager& gpu_mgr,
    const DiscoveredTranscodeModel& baseline_model) {

    std::cout << "[SelfTest 6/6] VP8 -> VP9 Compressed-Domain Transcoding (B_PRED/EOB/AltRef + 0-LSB GPU)...\n";

    const std::string vp8_src_webm = (tmp_dir / "selftest_vp8_src_352x240.webm").string();
    if (!synthesize_vp8_clip_inproc(vp8_src_webm, 352, 240, 30, 30, 1, 22, 15)) {
        std::cerr << "  [FAIL] Could not synthesize 352x240 VP8 test clip via in-process libvpx-vp8.\n";
        return false;
    }

    auto fe = create_source_frontend(vp8_src_webm);
    if (!fe) {
        std::cerr << "  [FAIL] create_source_frontend failed on VP8 source: " << vp8_src_webm << "\n";
        return false;
    }
    const VideoStreamInfo sinfo = fe->stream_info();
    if (sinfo.codec != SourceCodecKind::VP8 || sinfo.width != 352 || sinfo.height != 240) {
        std::cerr << "  [FAIL] VP8 stream_info mismatch: codec=" << static_cast<int>(sinfo.codec)
                  << " w=" << sinfo.width << " h=" << sinfo.height << "\n";
        return false;
    }

    std::vector<FrameCompressedIR> frames;
    FrameCompressedIR f;
    while (fe->read_next_frame(f)) {
        frames.push_back(std::move(f));
    }
    fe->close();

    if (frames.size() != 30) {
        std::cerr << "  [FAIL] Expected 30 display-ordered VP8 frames, got " << frames.size() << "\n";
        return false;
    }

    int total_inter_b4 = 0, nonzero_mv_b4 = 0, zero_eob_b4 = 0, directional_kf_b4 = 0;
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& ir = frames[fi];
        if (ir.codec != SourceCodecKind::VP8 ||
            ir.b4_luma_eob.size() != ir.blocks_4x4.size() ||
            ir.mb_aux_eob_max.size() != static_cast<size_t>(ir.mb16_rows) * ir.mb16_cols ||
            ir.mb_uv_intra_hint.size() != static_cast<size_t>(ir.mb16_rows) * ir.mb16_cols) {
            std::cerr << "  [FAIL] VP8 FrameCompressedIR EOB/UV layout invariant failed at frame " << fi << "\n";
            return false;
        }
        for (size_t bi = 0; bi < ir.blocks_4x4.size(); ++bi) {
            const auto& sb = ir.blocks_4x4[bi];
            if (ir.b4_luma_eob[bi] > 16 || sb.qp_y > 51) {
                std::cerr << "  [FAIL] Invalid VP8 EOB/QP metadata at frame " << fi << "\n";
                return false;
            }
            if (ir.b4_luma_eob[bi] == 0) ++zero_eob_b4;
            if ((sb.flags & SB4_FLAG_IS_INTRA) && sb.intra_mode_hint != 0 && sb.intra_mode_hint <= 9) {
                ++directional_kf_b4;
            }
            if (!(sb.flags & SB4_FLAG_IS_INTRA)) {
                ++total_inter_b4;
                if (sb.mv_x_q8 != 0 || sb.mv_y_q8 != 0) ++nonzero_mv_b4;
            }
        }
    }
    if (total_inter_b4 <= 0 || nonzero_mv_b4 <= 0 || zero_eob_b4 <= 0) {
        std::cerr << "  [FAIL] Missing VP8 compressed-domain metadata (inter="
                  << total_inter_b4 << ", nz_mv=" << nonzero_mv_b4
                  << ", zero_eob=" << zero_eob_b4 << ")\n";
        return false;
    }

    DiscoveredTranscodeModel vp8_model = baseline_model;
    vp8_model.source_codec = static_cast<uint32_t>(SourceCodecKind::VP8);

    TranscodeOptions gopts{};
    gopts.input_path = vp8_src_webm;
    gopts.output_path = (tmp_dir / "selftest_vp8_guided.webm").string();
    gopts.backend = TranscodeBackend::LibvpxGuided;
    gopts.cpu_used = 3;
    gopts.cq_level = 24;
    gopts.keyint = 15;
    gopts.verify_decode = true;
    gopts.verbose = false;
    TranscodeStats gstats{};
    if (!run_h264_to_vp9_transcode(gpu_mgr, vp8_model, gopts, gstats) ||
        gstats.frames_transcoded != 30 ||
        gstats.max_recon_drift_lsb != 0 ||
        gstats.avg_psnr_y <= 22.0) {
        std::cerr << "  [FAIL] VP8 -> VP9 libvpx-guided transcode failed "
                  << "(frames=" << gstats.frames_transcoded
                  << ", psnr_y=" << gstats.avg_psnr_y << ")\n";
        return false;
    }

    TranscodeOptions uopts{};
    uopts.input_path = vp8_src_webm;
    uopts.output_path = (tmp_dir / "selftest_vp8_gpu.webm").string();
    uopts.backend = TranscodeBackend::CudaFast;
    uopts.cq_level = 24;
    uopts.keyint = 15;
    uopts.num_gpus = gpu_mgr.num_gpus();
    uopts.enable_altref = true;
    uopts.enable_segments = true;
    uopts.verify_decode = true;
    uopts.verbose = false;
    TranscodeStats ustats{};
    if (!run_h264_to_vp9_transcode(gpu_mgr, vp8_model, uopts, ustats) ||
        ustats.frames_transcoded != 30 ||
        ustats.max_recon_drift_lsb != 0 ||
        ustats.avg_psnr_y <= 22.0) {
        std::cerr << "  [FAIL] VP8 -> VP9 GPU E2E transcode failed "
                  << "(frames=" << ustats.frames_transcoded
                  << ", drift=" << ustats.max_recon_drift_lsb
                  << ", psnr_y=" << ustats.avg_psnr_y << ")\n";
        return false;
    }

    std::cout << "  [PASS] VP8 -> VP9 Transcode (352x240, 30 frames | inter_b4=" << total_inter_b4
              << ", zero_eob=" << zero_eob_b4 << ", dir_intra=" << directional_kf_b4
              << " | guided_Y=" << gstats.avg_psnr_y << " dB, gpu_Y=" << ustats.avg_psnr_y
              << " dB, max_recon_drift_lsb=0 LSB)!\n";
    return true;
}

} // namespace

bool run_all_selftests(const MultiGpuManager& gpu_mgr) {
    std::cout << "====================================================================\n";
    std::cout << "  HCDT-VP9 Normative Bit-Exactness & Zero-Drift Self-Test Suite\n";
    std::cout << "====================================================================\n";

    if (gpu_mgr.num_gpus() <= 0) {
        std::cerr << "[SelfTest] FAIL: No CUDA GPUs detected.\n";
        return false;
    }

    // 1. CUDA VP9 DSP Bit-Exactness Selftest on EVERY GPU
    std::cout << "[SelfTest 1/6] Running CUDA VP9 DSP Bit-Exactness Verification across "
              << gpu_mgr.num_gpus() << " GPU(s)...\n";
    for (int g = 0; g < gpu_mgr.num_gpus(); ++g) {
        const int dev_id = gpu_mgr.device(g).device_id;
        std::cout << "  -> Testing GPU " << g << " (CUDA device " << dev_id
                  << ": " << gpu_mgr.device(g).name << ")...\n";
        if (!run_cuda_vp9_dsp_bitexact_selftest(dev_id)) {
            std::cerr << "[SelfTest] FAIL: CUDA VP9 DSP bit-exactness test failed on GPU " << dev_id << "\n";
            return false;
        }
    }
    std::cout << "  [PASS] All GPU DSP kernels match libvpx reference with 0 LSB error.\n";

    // 2. Quantization 8-Segment DP & Compressed-Domain AltRef Superframe Scheduler
    if (!test_segment_dp_and_gop_scheduler()) {
        return false;
    }

    // 3. End-to-End Synthesized H.264 -> GPU VP9 -> FFmpeg VP9 Decoder 0-LSB Drift Tests
    std::cout << "[SelfTest 3/6] End-to-End H.264 -> VP9 Bitstream & 0-LSB Recon Drift Tests...\n";
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "hcdt_vp9_selftest_tmp";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);

    const std::string h264_aligned = (tmp_dir / "selftest_384x256.mp4").string();
    const std::string ivf_aligned  = (tmp_dir / "selftest_384x256.ivf").string();
    const std::string h264_boundary = (tmp_dir / "selftest_352x240.mp4").string();
    const std::string ivf_boundary  = (tmp_dir / "selftest_352x240.ivf").string();
    const std::string ivf_dualgpu   = (tmp_dir / "selftest_dualgpu_352x240.ivf").string();

    if (!synthesize_h264_test_clip(h264_aligned, 384, 256, 20)) {
        std::cerr << "  [FAIL] Could not synthesize 384x256 H.264 test clip via in-process OpenH264.\n";
        return false;
    }
    if (!synthesize_h264_test_clip(h264_boundary, 352, 240, 20)) {
        std::cerr << "  [FAIL] Could not synthesize 352x240 H.264 test clip via in-process OpenH264.\n";
        return false;
    }

    const int primary_dev = gpu_mgr.device(0).device_id;
    if (!verify_zero_lsb_clip_direct(primary_dev, "Aligned-SB Clip", h264_aligned, ivf_aligned)) {
        return false;
    }
    if (!verify_zero_lsb_clip_direct(primary_dev, "Boundary-Straddling Clip", h264_boundary, ivf_boundary)) {
        return false;
    }

    // Also verify full Multi-GPU GOP-Parallel run_h264_to_vp9_transcode pipeline across 2 GOPs
    TranscodeOptions topts{};
    topts.input_path = h264_boundary;
    topts.output_path = ivf_dualgpu;
    topts.backend = TranscodeBackend::CudaFast;
    topts.keyint = 10; // 20 frames -> 2 independent GOPs across GPU 0 & GPU 1
    topts.num_gpus = gpu_mgr.num_gpus();
    topts.enable_altref = true;
    topts.enable_segments = true;
    topts.verify_decode = true;
    topts.verbose = false;

    TranscodeStats tstats{};
    const DiscoveredTranscodeModel baseline_model = make_handcrafted_heuristic_baseline_model();
    if (!run_h264_to_vp9_transcode(gpu_mgr, baseline_model, topts, tstats)) {
        std::cerr << "  [FAIL] Multi-GPU run_h264_to_vp9_transcode failed on boundary clip.\n";
        return false;
    }
    if (tstats.frames_transcoded != 20 || tstats.max_recon_drift_lsb != 0) {
        std::cerr << "  [FAIL] Multi-GPU transcode verification mismatch: frames="
                  << tstats.frames_transcoded << ", max_drift=" << tstats.max_recon_drift_lsb << "\n";
        return false;
    }
    std::cout << "  [PASS] Multi-GPU GOP-Parallel Transcoder (" << gpu_mgr.num_gpus()
              << " GPU(s), 2 GOPs, Y-PSNR=" << tstats.avg_psnr_y
              << " dB, max_recon_drift_lsb=" << tstats.max_recon_drift_lsb << " LSB)!\n";

    // 4. Native Multi-Codec Compressed-Domain Frontends (OpenH264, OpenHEVC, dav1d) + 0-LSB VP9 Transcode
    if (!test_multicodec_native_frontends(tmp_dir, gpu_mgr, baseline_model)) {
        return false;
    }

    // 5. VP9 -> VP9 Compressed-Domain Transrating (libvpx Frontend + --bitrate-ratio 0.5 on Guided & GPU)
    if (!test_vp9_to_vp9_transrating(tmp_dir, gpu_mgr, baseline_model)) {
        return false;
    }

    // 6. VP8 -> VP9 Compressed-Domain Transcoding (libvpx VP8 Frontend + Intra Bijection + EOB Early Exit)
    if (!test_vp8_to_vp9_transcode(tmp_dir, gpu_mgr, baseline_model)) {
        return false;
    }

    // Clean up temporary selftest directory on pass
    std::filesystem::remove_all(tmp_dir, ec);

    std::cout << "====================================================================\n";
    std::cout << "  ALL HCDT-VP9 SELF-TESTS PASSED (0 LSB DRIFT VERIFIED)!\n";
    std::cout << "====================================================================\n";
    return true;
}

} // namespace hcdt
