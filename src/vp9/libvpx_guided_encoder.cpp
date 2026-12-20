#include "hcdt/common.hpp"
#include "hcdt/libvpx_guided_encoder.hpp"
#include "hcdt/codec_frontend.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/transcoder.hpp"
#include "hcdt/vp9_spec_wrapper.hpp"

#include "vpx/vpx_encoder.h"
#include "vpx/vp8cx.h"
#include "vp9/common/vp9_quant_common.h"
#include "vp9/encoder/vp9_hcdt_guidance.h"
extern "C" int vp9_qindex_to_quantizer(int qindex);
extern "C" int vp9_quantizer_to_qindex(int quantizer);

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
}

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hcdt {
namespace {

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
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
    const char* fmt_name = ends_with_ci(out_path, ".webm")
        ? "webm"
        : (ends_with_ci(out_path, ".mkv") ? "matroska" : nullptr);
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

struct CompactYuvFrame {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> y;
    std::vector<uint8_t> u;
    std::vector<uint8_t> v;
};

CompactYuvFrame capture_compact_yuv(const FrameCompressedIR& f) {
    CompactYuvFrame out;
    out.width = f.width;
    out.height = f.height;
    const int w2 = (f.width + 1) / 2;
    const int h2 = (f.height + 1) / 2;
    out.y.resize(static_cast<size_t>(f.width) * f.height);
    out.u.resize(static_cast<size_t>(w2) * h2);
    out.v.resize(static_cast<size_t>(w2) * h2);
    for (int r = 0; r < f.height; ++r) {
        std::copy_n(f.y_plane.data() + static_cast<size_t>(r) * f.y_stride,
                    f.width, out.y.data() + static_cast<size_t>(r) * f.width);
    }
    for (int r = 0; r < h2; ++r) {
        std::copy_n(f.u_plane.data() + static_cast<size_t>(r) * f.uv_stride,
                    w2, out.u.data() + static_cast<size_t>(r) * w2);
        std::copy_n(f.v_plane.data() + static_cast<size_t>(r) * f.uv_stride,
                    w2, out.v.data() + static_cast<size_t>(r) * w2);
    }
    return out;
}

bool verify_decoded_vp9_file(const std::string& path,
                             const std::vector<CompactYuvFrame>& refs,
                             double& out_avg_psnr_y,
                             double& out_avg_psnr_all) {
    out_avg_psnr_y = 0.0;
    out_avg_psnr_all = 0.0;
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) < 0) return false;
    if (avformat_find_stream_info(fmt, nullptr) < 0) {
        avformat_close_input(&fmt);
        return false;
    }
    int vidx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vidx < 0) {
        avformat_close_input(&fmt);
        return false;
    }
    const AVCodec* dec = avcodec_find_decoder(AV_CODEC_ID_VP9);
    if (!dec) dec = avcodec_find_decoder(fmt->streams[vidx]->codecpar->codec_id);
    if (!dec) {
        avformat_close_input(&fmt);
        return false;
    }
    AVCodecContext* ctx = avcodec_alloc_context3(dec);
    if (!ctx || avcodec_parameters_to_context(ctx, fmt->streams[vidx]->codecpar) < 0 ||
        avcodec_open2(ctx, dec, nullptr) < 0) {
        if (ctx) avcodec_free_context(&ctx);
        avformat_close_input(&fmt);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* frm = av_frame_alloc();
    int decoded = 0;
    double sum_psnr_y = 0.0;
    double sum_psnr_all = 0.0;

    auto process_frame = [&](AVFrame* f) {
        if (decoded >= static_cast<int>(refs.size())) {
            ++decoded;
            return;
        }
        const CompactYuvFrame& ref = refs[decoded];
        const int w = ref.width;
        const int h = ref.height;
        const int w2 = (w + 1) / 2;
        const int h2 = (h + 1) / 2;
        double sse_y = 0.0, sse_uv = 0.0;
        for (int r = 0; r < h; ++r) {
            const uint8_t* a = f->data[0] + static_cast<size_t>(r) * f->linesize[0];
            const uint8_t* b = ref.y.data() + static_cast<size_t>(r) * w;
            for (int c = 0; c < w; ++c) {
                double d = static_cast<double>(a[c]) - static_cast<double>(b[c]);
                sse_y += d * d;
            }
        }
        for (int r = 0; r < h2; ++r) {
            const uint8_t* au = f->data[1] + static_cast<size_t>(r) * f->linesize[1];
            const uint8_t* av = f->data[2] + static_cast<size_t>(r) * f->linesize[2];
            const uint8_t* bu = ref.u.data() + static_cast<size_t>(r) * w2;
            const uint8_t* bv = ref.v.data() + static_cast<size_t>(r) * w2;
            for (int c = 0; c < w2; ++c) {
                double du = static_cast<double>(au[c]) - static_cast<double>(bu[c]);
                double dv = static_cast<double>(av[c]) - static_cast<double>(bv[c]);
                sse_uv += du * du + dv * dv;
            }
        }
        double mse_y = sse_y / std::max<double>(1.0, static_cast<double>(w) * h);
        double mse_all = (sse_y + sse_uv) /
                         std::max<double>(1.0, static_cast<double>(w) * h + 2.0 * w2 * h2);
        auto to_psnr = [](double mse) -> double {
            if (mse <= 1e-12) return 99.0;
            return 10.0 * std::log10((255.0 * 255.0) / mse);
        };
        sum_psnr_y += to_psnr(mse_y);
        sum_psnr_all += to_psnr(mse_all);
        ++decoded;
    };

    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == vidx && avcodec_send_packet(ctx, pkt) >= 0) {
            while (avcodec_receive_frame(ctx, frm) >= 0) process_frame(frm);
        }
        av_packet_unref(pkt);
    }
    avcodec_send_packet(ctx, nullptr);
    while (avcodec_receive_frame(ctx, frm) >= 0) process_frame(frm);

    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&ctx);
    avformat_close_input(&fmt);

    if (decoded > 0) {
        const int cnt = std::min(decoded, static_cast<int>(refs.size()));
        if (cnt > 0) {
            out_avg_psnr_y = sum_psnr_y / cnt;
            out_avg_psnr_all = sum_psnr_all / cnt;
        }
    }
    return decoded == static_cast<int>(refs.size());
}

struct RingSlotStorage {
    std::vector<HcdtSbGuidance> sbs;
    std::vector<HcdtSrcBlock4x4> src_blocks_4x4;
};

uint16_t vp9_intra_neighbor_mask(int mode) {
    // 10-mode VP9 directional clock:
    //   D207(7) <-> H(2) <-> D153(6) <-> D135(4) <-> D117(5) <-> V(1) <-> D63(8) <-> D45(3)
    switch (mode) {
        case 1: return (1u << 1) | (1u << 5) | (1u << 8); // V -> {V, D117, D63}
        case 2: return (1u << 2) | (1u << 7) | (1u << 6); // H -> {H, D207, D153}
        case 3: return (1u << 3) | (1u << 8) | (1u << 7); // D45 -> {D45, D63, D207}
        case 4: return (1u << 4) | (1u << 6) | (1u << 5); // D135 -> {D135, D153, D117}
        case 5: return (1u << 5) | (1u << 4) | (1u << 1); // D117 -> {D117, D135, V}
        case 6: return (1u << 6) | (1u << 2) | (1u << 4); // D153 -> {D153, H, D135}
        case 7: return (1u << 7) | (1u << 2) | (1u << 3); // D207 -> {D207, H, D45}
        case 8: return (1u << 8) | (1u << 1) | (1u << 3); // D63 -> {D63, V, D45}
        case 0: return (1u << 0) | (1u << 1) | (1u << 2); // DC -> {DC, V, H}
        case 9: return (1u << 9) | (1u << 1) | (1u << 2); // TM -> {TM, V, H}
        default: return 0x03FFu;
    }
}

void populate_guidance_slot(int gpu_id,
                          cudaStream_t stream,
                          const DiscoveredTranscodeModel& model,
                          const FrameCompressedIR& cur_frame,
                          const FrameCompressedIR* prev_frame,
                          int base_vp9_qindex,
                          int show_idx,
                          bool eval_partition,
                          bool eval_filter,
                          bool eval_mv,
                          bool eval_tx,
                          bool eval_intra,
                          bool eval_skip,
                          int poc_per_pts,
                          HcdtFrameGuidance& dst_fg,
                          RingSlotStorage& storage,
                          std::vector<SuperblockExtractedFeatures>& sb_feats_scratch,
                          double* out_gpu_ms = nullptr,
                          double* out_cpu_ms = nullptr) {
    static_assert(sizeof(HcdtSrcBlock4x4) == 16, "HcdtSrcBlock4x4 must be 16 bytes");
    Stopwatch gpu_sw;
    gpu_extract_frame_sb_features(
        gpu_id, stream, cur_frame, prev_frame, base_vp9_qindex, sb_feats_scratch);
    if (out_gpu_ms) *out_gpu_ms += gpu_sw.elapsed_ms();
    Stopwatch cpu_sw;

    const int sb_cols = cur_frame.sb_cols;
    const int sb_rows = cur_frame.sb_rows;
    const size_t sb_count = static_cast<size_t>(sb_cols) * sb_rows;
    const int b4_cols = cur_frame.b4_cols;
    const int b4_rows = cur_frame.b4_rows;
    const size_t b4_count = static_cast<size_t>(b4_cols) * b4_rows;

    storage.sbs.resize(sb_count);
    const size_t l0_sz = cur_frame.b4_ref_dist_l0.size();
    const size_t l1_sz = cur_frame.b4_ref_dist_l1.size();
    const bool has_exact_eob = (cur_frame.b4_luma_eob.size() == b4_count);
    const bool has_uv_hint = !cur_frame.mb_uv_intra_hint.empty();
    const bool need_b4 = (eval_mv || eval_intra || eval_skip);
    if (need_b4) {
        storage.src_blocks_4x4.resize(b4_count);
        const int b4_count_int = static_cast<int>(b4_count);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(b4_count_int >= 4096)
#endif
        for (int idx = 0; idx < b4_count_int; ++idx) {
            const size_t i = static_cast<size_t>(idx);
            const SubBlock4x4Meta& src = cur_frame.blocks_4x4[i];
            HcdtSrcBlock4x4& dst = storage.src_blocks_4x4[i];
            const int r4 = idx / b4_cols;
            const int c4 = idx % b4_cols;
            const size_t mb_idx =
                static_cast<size_t>(r4 >> 2) * cur_frame.mb16_cols + static_cast<size_t>(c4 >> 2);
            dst.mv_x_q8 = src.mv_x_q8;
            dst.mv_y_q8 = src.mv_y_q8;
            dst.bwd_mv_x_q8 = src.bwd_mv_x_q8;
            dst.bwd_mv_y_q8 = src.bwd_mv_y_q8;
            dst.ref_dist_l0 = (i < l0_sz) ? cur_frame.b4_ref_dist_l0[i] : 0;
            dst.ref_dist_l1 = (i < l1_sz) ? cur_frame.b4_ref_dist_l1[i] : 0;
            dst.flags = (src.flags & 0x0Fu) |
                        (has_exact_eob ? static_cast<uint8_t>(HCDT_SB4_EXACT_EOB) : 0u) |
                        ((src.flags & SB4_FLAG_DC_ONLY_EOB) ? static_cast<uint8_t>(HCDT_SB4_DC_ONLY_EOB) : 0u);
            dst.intra_mode_hint = (src.intra_mode_hint <= 9) ? src.intra_mode_hint : 0u;
            dst.luma_eob = has_exact_eob
                ? cur_frame.b4_luma_eob[i]
                : ((src.flags & SB4_FLAG_IS_SKIP) ? 0u : 16u);
            dst.uv_intra_hint = (has_uv_hint && mb_idx < cur_frame.mb_uv_intra_hint.size())
                ? cur_frame.mb_uv_intra_hint[mb_idx]
                : 0xFFu;
            dst.src_qp_y = src.qp_y;
            dst.pad = 0;
        }
    } else {
        storage.src_blocks_4x4.clear();
    }

    const bool use_boosted = (model.version >= 3 && model.has_boosted_circuits != 0);
    const int sb_count_int = sb_cols * sb_rows;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(sb_count_int >= 64)
#endif
    for (int sb_idx_i = 0; sb_idx_i < sb_count_int; ++sb_idx_i) {
        const int sb_r = sb_idx_i / sb_cols;
        const int sb_c = sb_idx_i % sb_cols;
        const size_t sb_idx = static_cast<size_t>(sb_idx_i);
        const SuperblockExtractedFeatures& sf = sb_feats_scratch[sb_idx];
        HcdtSbGuidance& out_sb = storage.sbs[sb_idx];

        for (int n = 0; n < kNumTreeInternalNodes; ++n) {
            out_sb.node_mv_var[n] = sf.node_feats[n][0];
            out_sb.node_part_dens[n] = sf.node_feats[n][9];
            out_sb.node_intra_frac[n] = sf.node_feats[n][11];
            out_sb.node_skip_frac[n] = sf.node_feats[n][12];
            out_sb.node_res_log[n] = sf.node_feats[n][14];
        }

        if (eval_partition) {
            int t1 = 0, t2 = 1;
            float margin = 0.0f;
            model.part_64x64.evaluate_normalized(
                sf.node_feats[0], out_sb.part_logits[0][0], t1, t2, margin);
            for (int n = 1; n <= 4; ++n) {
                model.part_32x32.evaluate_normalized(
                    sf.node_feats[n], out_sb.part_logits[0][n], t1, t2, margin);
            }
            for (int n = 5; n < kNumTreeInternalNodes; ++n) {
                model.part_16x16.evaluate_normalized(
                    sf.node_feats[n], out_sb.part_logits[0][n], t1, t2, margin);
            }

            if (use_boosted) {
                model.boosted_part_64x64.evaluate_normalized(
                    sf.node_feats[0], out_sb.part_logits[1][0], t1, t2, margin);
                for (int n = 1; n <= 4; ++n) {
                    model.boosted_part_32x32.evaluate_normalized(
                        sf.node_feats[n], out_sb.part_logits[1][n], t1, t2, margin);
                }
                for (int n = 5; n < kNumTreeInternalNodes; ++n) {
                    model.boosted_part_16x16.evaluate_normalized(
                        sf.node_feats[n], out_sb.part_logits[1][n], t1, t2, margin);
                }
            } else {
                for (int n = 0; n < kNumTreeInternalNodes; ++n) {
                    std::copy_n(out_sb.part_logits[0][n], 4, out_sb.part_logits[1][n]);
                }
            }
        } else {
            for (int role = 0; role < 2; ++role) {
                for (int n = 0; n < kNumTreeInternalNodes; ++n) {
                    std::fill_n(out_sb.part_logits[role][n], 4, 0.0f);
                }
            }
        }

        for (int mb = 0; mb < 16; ++mb) {
            int f1 = 0, f2 = 1, r1 = 0, r2 = 1, x1 = 0, x2 = 1;
            float fm = 0.0f, rm = 0.0f, xm = 0.0f;
            if (eval_filter) {
                model.interp_filter.evaluate_normalized(
                    sf.mb_aux_feats[mb], out_sb.interp_logits[0][mb], f1, f2, fm);
            } else {
                std::fill_n(out_sb.interp_logits[0][mb], 3, 0.0f);
            }
            if (eval_mv) {
                model.subpel_radius.evaluate_normalized(
                    sf.mb_aux_feats[mb], out_sb.subpel_logit[0][mb], r1, r2, rm);
            } else {
                std::fill_n(out_sb.subpel_logit[0][mb], 3, 0.0f);
            }
            if (eval_tx) {
                model.tx_size.evaluate_normalized(
                    sf.mb_aux_feats[mb], out_sb.tx_logits[0][mb], x1, x2, xm);
            } else {
                std::fill_n(out_sb.tx_logits[0][mb], 4, 0.0f);
            }

            out_sb.filter_top1[0][mb] = static_cast<uint8_t>(f1);
            out_sb.filter_top2[0][mb] = static_cast<uint8_t>(f2);
            out_sb.filter_margin[0][mb] = fm;
            out_sb.radius_top1[0][mb] = static_cast<uint8_t>(r1);
            out_sb.radius_margin[0][mb] = rm;
            out_sb.tx_top1[0][mb] = static_cast<uint8_t>(x1);
            out_sb.tx_top2[0][mb] = static_cast<uint8_t>(x2);
            out_sb.tx_margin[0][mb] = xm;

            if (use_boosted) {
                int bf1 = 0, bf2 = 1, br1 = 0, br2 = 1, bx1 = 0, bx2 = 1;
                float bfm = 0.0f, brm = 0.0f, bxm = 0.0f;
                if (eval_filter) {
                    model.boosted_interp_filter.evaluate_normalized(
                        sf.mb_aux_feats[mb], out_sb.interp_logits[1][mb], bf1, bf2, bfm);
                } else {
                    std::fill_n(out_sb.interp_logits[1][mb], 3, 0.0f);
                }
                if (eval_mv) {
                    model.boosted_subpel_radius.evaluate_normalized(
                        sf.mb_aux_feats[mb], out_sb.subpel_logit[1][mb], br1, br2, brm);
                } else {
                    std::fill_n(out_sb.subpel_logit[1][mb], 3, 0.0f);
                }
                if (eval_tx) {
                    model.boosted_tx_size.evaluate_normalized(
                        sf.mb_aux_feats[mb], out_sb.tx_logits[1][mb], bx1, bx2, bxm);
                } else {
                    std::fill_n(out_sb.tx_logits[1][mb], 4, 0.0f);
                }
                out_sb.filter_top1[1][mb] = static_cast<uint8_t>(bf1);
                out_sb.filter_top2[1][mb] = static_cast<uint8_t>(bf2);
                out_sb.filter_margin[1][mb] = bfm;
                out_sb.radius_top1[1][mb] = static_cast<uint8_t>(br1);
                out_sb.radius_margin[1][mb] = brm;
                out_sb.tx_top1[1][mb] = static_cast<uint8_t>(bx1);
                out_sb.tx_top2[1][mb] = static_cast<uint8_t>(bx2);
                out_sb.tx_margin[1][mb] = bxm;
            } else {
                std::copy_n(out_sb.interp_logits[0][mb], 3, out_sb.interp_logits[1][mb]);
                std::copy_n(out_sb.subpel_logit[0][mb], 3, out_sb.subpel_logit[1][mb]);
                std::copy_n(out_sb.tx_logits[0][mb], 4, out_sb.tx_logits[1][mb]);
                out_sb.filter_top1[1][mb] = out_sb.filter_top1[0][mb];
                out_sb.filter_top2[1][mb] = out_sb.filter_top2[0][mb];
                out_sb.filter_margin[1][mb] = out_sb.filter_margin[0][mb];
                out_sb.radius_top1[1][mb] = out_sb.radius_top1[0][mb];
                out_sb.radius_margin[1][mb] = out_sb.radius_margin[0][mb];
                out_sb.tx_top1[1][mb] = out_sb.tx_top1[0][mb];
                out_sb.tx_top2[1][mb] = out_sb.tx_top2[0][mb];
                out_sb.tx_margin[1][mb] = out_sb.tx_margin[0][mb];
            }

            out_sb.mb_mv_mag[mb] = sf.mb_aux_feats[mb][4];
            out_sb.mb_wiener_res[mb] = sf.mb_aux_feats[mb][6];
            out_sb.mb_high_freq[mb] = std::max(sf.mb_aux_feats[mb][7], 0.55f * sf.mb_aux_feats[mb][8]);

            const int q = mb >> 2;
            const int sub = mb & 3;
            const int b4_r0 = sb_r * 16 + ((q >> 1) * 8) + ((sub >> 1) * 4);
            const int b4_c0 = sb_c * 16 + ((q & 1) * 8) + ((sub & 1) * 4);
            double sum_x = 0.0, sum_y = 0.0, sum_sq = 0.0;
            int inter_cnt = 0;
            int skip_cnt = 0;
            bool any_intra = false;
            int intra_cnt = 0;
            int intra_hist[10] = {0};
            int zero_eob_cnt = 0;
            uint8_t max_luma_eob = 0;
            int sum_qp_y = 0;
            int qp_cnt = 0;
            for (int dr = 0; dr < 4; ++dr) {
                const int r = b4_r0 + dr;
                if (r >= b4_rows) continue;
                for (int dc = 0; dc < 4; ++dc) {
                    const int c = b4_c0 + dc;
                    if (c >= b4_cols) continue;
                    const size_t b_idx = static_cast<size_t>(r) * b4_cols + c;
                    const SubBlock4x4Meta& b = cur_frame.blocks_4x4[b_idx];
                    sum_qp_y += static_cast<int>(b.qp_y);
                    ++qp_cnt;
                    if ((b.flags & SB4_FLAG_IS_SKIP) != 0) {
                        ++skip_cnt;
                    }
                    if (has_exact_eob && b_idx < cur_frame.b4_luma_eob.size()) {
                        const uint8_t e = cur_frame.b4_luma_eob[b_idx];
                        if (e == 0) ++zero_eob_cnt;
                        if (e > max_luma_eob) max_luma_eob = e;
                    }
                    if ((b.flags & SB4_FLAG_IS_INTRA) != 0) {
                        any_intra = true;
                        ++intra_cnt;
                        if (b.intra_mode_hint <= 9) {
                            ++intra_hist[b.intra_mode_hint];
                        } else {
                            ++intra_hist[0];
                        }
                    } else if ((b.flags & (SB4_FLAG_HAS_L0 | SB4_FLAG_HAS_L1)) != 0) {
                        const bool use_l0 = (b.flags & SB4_FLAG_HAS_L0) != 0;
                        double vx = static_cast<double>(use_l0 ? b.mv_x_q8 : b.bwd_mv_x_q8) * 0.125;
                        double vy = static_cast<double>(use_l0 ? b.mv_y_q8 : b.bwd_mv_y_q8) * 0.125;
                        const int d_ref = use_l0
                            ? ((b_idx < l0_sz) ? static_cast<int>(cur_frame.b4_ref_dist_l0[b_idx]) : 0)
                            : ((b_idx < l1_sz) ? static_cast<int>(cur_frame.b4_ref_dist_l1[b_idx]) : 0);
                        if (d_ref != 0 && poc_per_pts > 0 && d_ref != poc_per_pts) {
                            const double scale = static_cast<double>(poc_per_pts) / static_cast<double>(d_ref);
                            vx *= scale;
                            vy *= scale;
                        }
                        sum_x += vx;
                        sum_y += vy;
                        sum_sq += vx * vx + vy * vy;
                        ++inter_cnt;
                    }
                }
            }
            const int mb_r = sb_r * 4 + ((q >> 1) * 2) + (sub >> 1);
            const int mb_c = sb_c * 4 + ((q & 1) * 2) + (sub & 1);
            const size_t mb_idx = static_cast<size_t>(mb_r) * cur_frame.mb16_cols + mb_c;

            out_sb.mb_src_skip_cnt[mb] = static_cast<uint8_t>(skip_cnt);
            out_sb.mb_zero_eob_cnt[mb] = has_exact_eob
                ? static_cast<uint8_t>(zero_eob_cnt)
                : static_cast<uint8_t>(skip_cnt);
            out_sb.mb_max_luma_eob[mb] = has_exact_eob ? max_luma_eob : 255u;
            out_sb.mb_aux_eob_max[mb] =
                (!cur_frame.mb_aux_eob_max.empty() && mb_idx < cur_frame.mb_aux_eob_max.size())
                    ? cur_frame.mb_aux_eob_max[mb_idx] : 255u;
            out_sb.mb_uv_intra_hint[mb] =
                (has_uv_hint && mb_idx < cur_frame.mb_uv_intra_hint.size())
                    ? cur_frame.mb_uv_intra_hint[mb_idx] : 0xFFu;
            out_sb.mb_intra_cnt[mb] = static_cast<uint8_t>(intra_cnt);

            int top_mode = 0, top_cnt = -1, sec_mode = 0, sec_cnt = -1;
            for (int m_i = 0; m_i < 10; ++m_i) {
                if (intra_hist[m_i] > top_cnt) {
                    sec_mode = top_mode; sec_cnt = top_cnt;
                    top_mode = m_i; top_cnt = intra_hist[m_i];
                } else if (intra_hist[m_i] > sec_cnt) {
                    sec_mode = m_i; sec_cnt = intra_hist[m_i];
                }
            }
            uint16_t mode_mask = 0x03FFu;
            if (intra_cnt >= 8) {
                mode_mask = static_cast<uint16_t>((1u << 0) | (1u << 9) | vp9_intra_neighbor_mask(top_mode));
                if (sec_cnt >= 2) {
                    mode_mask |= static_cast<uint16_t>(1u << sec_mode);
                }
                if (intra_cnt < 12) {
                    mode_mask |= static_cast<uint16_t>((1u << 1) | (1u << 2));
                }
            }
            out_sb.mb_intra_top_mode[mb] = static_cast<uint8_t>(top_mode);
            out_sb.mb_intra_mode_mask[mb] = mode_mask;

            if (qp_cnt > 0) {
                const double avg_qp = static_cast<double>(sum_qp_y) / qp_cnt;
                const int eq_deq = std::clamp(
                    static_cast<int>(std::lround(2.5 * std::pow(2.0, (avg_qp - 4.0) / 6.0))),
                    4, 1828);
                out_sb.mb_src_dequant_ac[mb] = static_cast<uint16_t>(eq_deq);
            } else {
                out_sb.mb_src_dequant_ac[mb] = 0;
            }

            if (any_intra || inter_cnt == 0) {
                out_sb.mb_mv_var[mb] = any_intra ? 9999.0f : 0.0f;
            } else {
                const double mx = sum_x / inter_cnt;
                const double my = sum_y / inter_cnt;
                const double var = std::max(0.0, (sum_sq / inter_cnt) - (mx * mx + my * my));
                out_sb.mb_mv_var[mb] = static_cast<float>(var);
            }
            out_sb.node_mv_mag[5 + mb] = out_sb.mb_mv_mag[mb];
        }
        float root_max_mv_mag = 0.0f;
        for (int q = 0; q < 4; ++q) {
            float q_max = 0.0f;
            for (int sub = 0; sub < 4; ++sub) {
                q_max = std::max(q_max, out_sb.mb_mv_mag[q * 4 + sub]);
            }
            out_sb.node_mv_mag[1 + q] = q_max;
            root_max_mv_mag = std::max(root_max_mv_mag, q_max);
        }
        out_sb.node_mv_mag[0] = root_max_mv_mag;
    }

    dst_fg.valid = 1;
    dst_fg.pts_idx = show_idx;
    dst_fg.src_poc = cur_frame.poc;
    dst_fg.width = cur_frame.width;
    dst_fg.height = cur_frame.height;
    dst_fg.sb_cols = sb_cols;
    dst_fg.sb_rows = sb_rows;
    dst_fg.b4_cols = b4_cols;
    dst_fg.b4_rows = b4_rows;
    dst_fg.sbs = storage.sbs.data();
    dst_fg.sbs_cap = storage.sbs.size();
    dst_fg.src_blocks_4x4 = (!storage.src_blocks_4x4.empty()) ? storage.src_blocks_4x4.data() : nullptr;
    dst_fg.b4_cap = storage.src_blocks_4x4.size();
    if (out_cpu_ms) *out_cpu_ms += cpu_sw.elapsed_ms();
}

int drain_vpx_packets(vpx_codec_ctx_t* codec,
                      IvfFileWriter& ivf,
                      TranscodeStats& out_stats,
                      double& sum_qp,
                      int& qp_samples,
                      std::atomic<int>* live_qindex = nullptr) {
    int count = 0;
    vpx_codec_iter_t iter = nullptr;
    const vpx_codec_cx_pkt_t* pkt = nullptr;
    while ((pkt = vpx_codec_get_cx_data(codec, &iter)) != nullptr) {
        if (pkt->kind == VPX_CODEC_CX_FRAME_PKT) {
            if ((pkt->data.frame.flags & VPX_FRAME_IS_KEY) != 0) {
                ++out_stats.keyframes_count;
            }
            out_stats.video_stream_bytes += static_cast<uint64_t>(pkt->data.frame.sz);
            ivf.write_packet(
                static_cast<const uint8_t*>(pkt->data.frame.buf),
                pkt->data.frame.sz,
                static_cast<uint64_t>(pkt->data.frame.pts));
            int last_q = 0;
            if (vpx_codec_control(codec, VP8E_GET_LAST_QUANTIZER, &last_q) == VPX_CODEC_OK) {
                sum_qp += static_cast<double>(last_q);
                ++qp_samples;
                if (live_qindex != nullptr) {
                    const int prev_q = live_qindex->load(std::memory_order_relaxed);
                    const int next_q = std::clamp(
                        static_cast<int>(std::lround(0.70 * prev_q + 0.30 * last_q)), 1, 255);
                    live_qindex->store(next_q, std::memory_order_relaxed);
                }
            }
            ++count;
        }
    }
    return count;
}

} // namespace

bool run_libvpx_transcode(const MultiGpuManager& gpu_mgr,
                          const DiscoveredTranscodeModel& model,
                          const TranscodeOptions& opts,
                          TranscodeStats& out_stats,
                          LibvpxTranscodeStatsExtras* out_extras) {
    out_stats = TranscodeStats{};
    Stopwatch total_sw;

    auto frontend = create_source_frontend(opts.input_path);
    if (!frontend) {
        std::cerr << "[libvpx] Failed to open source frontend: " << opts.input_path << "\n";
        return false;
    }
    const VideoStreamInfo info = frontend->stream_info();
    if (info.width <= 0 || info.height <= 0) {
        std::cerr << "[libvpx] Invalid video dimensions\n";
        return false;
    }

    namespace fs = std::filesystem;
    if (fs::exists(opts.input_path)) {
        out_stats.input_bytes = fs::file_size(opts.input_path);
    }

    FrameCompressedIR cur_frame;
    Stopwatch dec_sw;
    if (!frontend->read_next_frame(cur_frame)) {
        std::cerr << "[libvpx] Failed to decode first frame\n";
        return false;
    }
    normalize_ir_frame_to_geometry(cur_frame, info.width, info.height);
    out_stats.frontend_decode_ms += dec_sw.elapsed_ms();

    const int first_qp = std::clamp<int>(cur_frame.base_qp, 0, 51);
    const int base_vp9_qindex = std::clamp<int>(
        static_cast<int>(model.h264_qp_to_vp9_qindex[first_qp]) + opts.qindex_offset,
        0, 255);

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

    const bool use_vbr = (effective_target_kbps > 0);
    const int cq_level = (opts.cq_level > 0)
        ? std::clamp(opts.cq_level, 1, 63)
        : std::clamp(vp9_qindex_to_quantizer(base_vp9_qindex), 1, 63);
    int vbr_seed_qindex = std::clamp(base_vp9_qindex + 24, 1, 255);
    if (use_vbr && input_kbps > 0) {
        const int q_src = std::clamp(base_vp9_qindex, 1, 255);
        const double qstep_src = static_cast<double>(vp9_ac_quant(q_src, 0, VPX_BITS_8));
        const double ratio = std::clamp(
            static_cast<double>(input_kbps) / static_cast<double>(effective_target_kbps),
            0.12, 16.0);
        const double qstep_target = qstep_src * std::pow(ratio, 0.72);
        int best_q = q_src;
        double best_diff = 1e30;
        for (int q = 1; q <= 255; ++q) {
            const double d = std::abs(static_cast<double>(vp9_ac_quant(q, 0, VPX_BITS_8)) - qstep_target);
            if (d < best_diff) {
                best_diff = d;
                best_q = q;
            }
        }
        vbr_seed_qindex = best_q;
    }
    const int init_feature_vp9_qindex = use_vbr
        ? vbr_seed_qindex
        : ((opts.cq_level > 0)
            ? std::clamp(vp9_quantizer_to_qindex(cq_level), 0, 255)
            : base_vp9_qindex);
    std::atomic<int> live_feature_qindex{init_feature_vp9_qindex};

    vpx_codec_enc_cfg_t cfg{};
    if (vpx_codec_enc_config_default(vpx_codec_vp9_cx(), &cfg, 0) != VPX_CODEC_OK) {
        std::cerr << "[libvpx] vpx_codec_enc_config_default failed\n";
        return false;
    }
    cfg.g_w = static_cast<unsigned int>(info.width);
    cfg.g_h = static_cast<unsigned int>(info.height);
    cfg.g_timebase.num = (info.fps_den > 0) ? info.fps_den : 1;
    cfg.g_timebase.den = (info.fps_num > 0) ? info.fps_num : 30;
    cfg.g_pass = VPX_RC_ONE_PASS;
    cfg.g_profile = 0;
    cfg.g_threads = static_cast<unsigned int>(std::clamp(opts.libvpx_threads, 1, 32));
    cfg.g_lag_in_frames = 16;
    if (use_vbr) {
        cfg.rc_end_usage = VPX_VBR;
        cfg.rc_target_bitrate = static_cast<unsigned int>(effective_target_kbps);
        cfg.rc_min_quantizer = 2;
        cfg.rc_max_quantizer = 63;
        cfg.rc_undershoot_pct = 25;
        cfg.rc_overshoot_pct = 25;
        cfg.rc_buf_sz = 1000;
        cfg.rc_buf_initial_sz = 500;
        cfg.rc_buf_optimal_sz = 600;
    } else {
        cfg.rc_end_usage = VPX_Q;
    }
    cfg.kf_mode = VPX_KF_AUTO;
    cfg.kf_min_dist = 0;
    cfg.kf_max_dist = (opts.keyint > 0) ? static_cast<unsigned int>(opts.keyint) : 60u;

    vpx_codec_ctx_t codec{};
    if (vpx_codec_enc_init(&codec, vpx_codec_vp9_cx(), &cfg, 0) != VPX_CODEC_OK) {
        std::cerr << "[libvpx] vpx_codec_enc_init failed: " << vpx_codec_error(&codec) << "\n";
        return false;
    }

    const int cpu_used = std::clamp(opts.cpu_used, 0, 8);
    const int aq_mode = (opts.backend == TranscodeBackend::LibvpxGuided &&
                         opts.ablation == GuidanceAblationMask::WithAq) ? 1 : 0;
    const int tile_cols = (info.width >= 4096) ? 4 : ((info.width >= 1920) ? 3 : 2);
    vpx_codec_control(&codec, VP8E_SET_CPUUSED, cpu_used);
    vpx_codec_control(&codec, VP8E_SET_ENABLEAUTOALTREF, 1);
    vpx_codec_control(&codec, VP8E_SET_ARNR_MAXFRAMES, 7);
    vpx_codec_control(&codec, VP8E_SET_ARNR_STRENGTH, 5);
    if (!use_vbr) {
        vpx_codec_control(&codec, VP8E_SET_CQ_LEVEL, cq_level);
    }
    vpx_codec_control(&codec, VP9E_SET_ROW_MT, 1);
    vpx_codec_control(&codec, VP9E_SET_TILE_COLUMNS, tile_cols);
    vpx_codec_control(&codec, VP9E_SET_AQ_MODE, aq_mode);

    const bool use_guidance = (opts.backend == TranscodeBackend::LibvpxGuided);
    auto hcdt_ctx = std::make_unique<HcdtGuidanceContext>();
    std::vector<RingSlotStorage> ring_storage(HCDT_RING_SLOTS);
    std::vector<SuperblockExtractedFeatures> sb_feats_scratch;

    if (use_guidance) {
        const auto m = opts.ablation;
        hcdt_ctx->enable_partition = (m == GuidanceAblationMask::AllNoAq ||
                                      m == GuidanceAblationMask::PartitionOnly ||
                                      m == GuidanceAblationMask::PartPlusMv ||
                                      m == GuidanceAblationMask::PartMvFilter ||
                                      m == GuidanceAblationMask::WithAq) ? 1 : 0;
        hcdt_ctx->enable_mv = (m == GuidanceAblationMask::AllNoAq ||
                               m == GuidanceAblationMask::PartPlusMv ||
                               m == GuidanceAblationMask::PartMvFilter ||
                               m == GuidanceAblationMask::WithAq ||
                               m == GuidanceAblationMask::MvOnly) ? 1 : 0;
        hcdt_ctx->enable_filter = (m == GuidanceAblationMask::AllNoAq ||
                                   m == GuidanceAblationMask::PartMvFilter ||
                                   m == GuidanceAblationMask::WithAq ||
                                   m == GuidanceAblationMask::FilterOnly) ? 1 : 0;
        hcdt_ctx->enable_tx = (m == GuidanceAblationMask::AllNoAq ||
                               m == GuidanceAblationMask::WithAq ||
                               m == GuidanceAblationMask::TxOnly) ? 1 : 0;
        hcdt_ctx->enable_intra = (m == GuidanceAblationMask::AllNoAq ||
                                  m == GuidanceAblationMask::WithAq) ? 1 : 0;
        hcdt_ctx->enable_skip = (m == GuidanceAblationMask::AllNoAq ||
                                 m == GuidanceAblationMask::WithAq) ? 1 : 0;
        hcdt_ctx->has_boosted_circuits =
            (model.version >= 3 && model.has_boosted_circuits != 0) ? 1 : 0;
        hcdt_ctx->poc_per_pts = (info.codec == SourceCodecKind::H264) ? 2 : 1;

        for (int i = 0; i < 3; ++i) {
            hcdt_ctx->part_tau_hard[i] = model.thresholds.part_tau_hard[i];
            hcdt_ctx->part_tau_soft[i] = model.thresholds.part_tau_soft[i];
        }
        if (model.version >= 3) {
            static constexpr float kMaxMvVarCap[3] = {0.80f, 0.70f, 0.60f};
            for (int i = 0; i < 3; ++i) {
                hcdt_ctx->none_max_mv_var[i] =
                    std::min(model.thresholds.none_max_mv_var[i], kMaxMvVarCap[i]);
            }
            if (model.source_codec == static_cast<uint32_t>(SourceCodecKind::H264)) {
                static constexpr float kHardNoneFloor[3] = {1.05f, 1.14f, 1.16f};
                static constexpr float kHardSplitFloor[3] = {0.90f, 0.82f, 0.80f};
                static constexpr float kSoftFloor[3] = {0.65f, 0.60f, 0.45f};
                for (int role = 0; role < 2; ++role) {
                    for (int i = 0; i < 3; ++i) {
                        hcdt_ctx->part_tau_hard_none[role][i] = std::max(
                            model.thresholds.part_tau_hard_none[role][i], kHardNoneFloor[i]);
                        hcdt_ctx->part_tau_hard_split[role][i] = std::max(
                            model.thresholds.part_tau_hard_split[role][i], kHardSplitFloor[i]);
                        hcdt_ctx->part_tau_soft_role[role][i] = std::max(
                            model.thresholds.part_tau_soft_role[role][i], kSoftFloor[i]);
                    }
                }
            } else if (model.source_codec == static_cast<uint32_t>(SourceCodecKind::H265)) {
                static constexpr float kHardNoneFloor[3] = {1.40f, 1.16f, 1.50f};
                static constexpr float kHardSplitFloor[3] = {1.02f, 0.95f, 0.90f};
                static constexpr float kSoftFloor[3] = {0.58f, 0.48f, 0.42f};
                for (int role = 0; role < 2; ++role) {
                    for (int i = 0; i < 3; ++i) {
                        hcdt_ctx->part_tau_hard_none[role][i] = std::max(
                            model.thresholds.part_tau_hard_none[role][i], kHardNoneFloor[i]);
                        hcdt_ctx->part_tau_hard_split[role][i] = std::max(
                            model.thresholds.part_tau_hard_split[role][i], kHardSplitFloor[i]);
                        hcdt_ctx->part_tau_soft_role[role][i] = std::max(
                            model.thresholds.part_tau_soft_role[role][i], kSoftFloor[i]);
                    }
                }
            } else if (model.source_codec == static_cast<uint32_t>(SourceCodecKind::VP9)) {
                static constexpr float kVp9NoneFloor[3] = {1.02f, 0.90f, 0.80f};
                static constexpr float kVp9SplitFloor[3] = {1.00f, 0.96f, 0.95f};
                static constexpr float kVp9SoftFloor[3] = {0.50f, 0.42f, 0.35f};
                for (int role = 0; role < 2; ++role) {
                    for (int i = 0; i < 3; ++i) {
                        hcdt_ctx->part_tau_hard_none[role][i] = std::max(
                            model.thresholds.part_tau_hard_none[role][i] * 0.90f, kVp9NoneFloor[i]);
                        hcdt_ctx->part_tau_hard_split[role][i] = std::max(
                            model.thresholds.part_tau_hard_split[role][i] * 0.75f, kVp9SplitFloor[i]);
                        hcdt_ctx->part_tau_soft_role[role][i] = std::max(
                            model.thresholds.part_tau_soft_role[role][i], kVp9SoftFloor[i]);
                    }
                }
            } else if (model.source_codec == static_cast<uint32_t>(SourceCodecKind::VP8)) {
                static constexpr float kVp8NoneFloor[3] = {1.06f, 1.12f, 1.15f};
                static constexpr float kVp8SplitFloor[3] = {0.90f, 0.82f, 0.80f};
                static constexpr float kVp8SoftFloor[3] = {0.62f, 0.56f, 0.44f};
                for (int role = 0; role < 2; ++role) {
                    for (int i = 0; i < 3; ++i) {
                        hcdt_ctx->part_tau_hard_none[role][i] = std::max(
                            model.thresholds.part_tau_hard_none[role][i], kVp8NoneFloor[i]);
                        hcdt_ctx->part_tau_hard_split[role][i] = std::max(
                            model.thresholds.part_tau_hard_split[role][i], kVp8SplitFloor[i]);
                        hcdt_ctx->part_tau_soft_role[role][i] = std::max(
                            model.thresholds.part_tau_soft_role[role][i], kVp8SoftFloor[i]);
                    }
                }
            } else {
                static constexpr float kAv1NoneFloor[3] = {1.50f, 1.05f, 1.52f};
                static constexpr float kAv1SplitFloor[3] = {0.92f, 0.75f, 0.95f};
                static constexpr float kAv1SoftFloor[3] = {0.48f, 0.40f, 0.35f};
                for (int role = 0; role < 2; ++role) {
                    for (int i = 0; i < 3; ++i) {
                        hcdt_ctx->part_tau_hard_none[role][i] = std::max(
                            model.thresholds.part_tau_hard_none[role][i] * 0.94f, kAv1NoneFloor[i]);
                        hcdt_ctx->part_tau_hard_split[role][i] = std::max(
                            model.thresholds.part_tau_hard_split[role][i] * 0.72f, kAv1SplitFloor[i]);
                        hcdt_ctx->part_tau_soft_role[role][i] = std::max(
                            model.thresholds.part_tau_soft_role[role][i], kAv1SoftFloor[i]);
                    }
                }
            }
            for (int b = 0; b < 4; ++b) {
                hcdt_ctx->qp_band_tau_scale[b] = model.thresholds.qp_band_tau_scale[b];
            }
        } else {
            static constexpr float kDefaultMvVar[3] = {1.2f, 1.8f, 3.2f};
            for (int role = 0; role < 2; ++role) {
                for (int i = 0; i < 3; ++i) {
                    hcdt_ctx->part_tau_hard_none[role][i] = model.thresholds.part_tau_hard[i];
                    hcdt_ctx->part_tau_hard_split[role][i] = model.thresholds.part_tau_hard[i];
                    hcdt_ctx->part_tau_soft_role[role][i] = model.thresholds.part_tau_soft[i];
                }
            }
            for (int i = 0; i < 3; ++i) hcdt_ctx->none_max_mv_var[i] = kDefaultMvVar[i];
            for (int b = 0; b < 4; ++b) hcdt_ctx->qp_band_tau_scale[b] = 1.0f;
        }
        const bool is_uhd = (info.width >= 3840 || info.height >= 2160);
        const bool is_8k  = (info.width >= 7000 || info.height >= 3800);
        const float hard_none_cap[2][3] = {
            {
                is_8k ? 1.54f : (is_uhd ? 1.56f : 1.59f),
                is_8k ? 1.44f : (is_uhd ? 1.46f : 1.50f),
                is_8k ? 1.50f : (is_uhd ? 1.53f : 1.58f)
            },
            {
                is_uhd ? 1.66f : 1.70f,
                is_uhd ? 1.56f : 1.60f,
                is_uhd ? 1.60f : 1.66f
            }
        };
        for (int role = 0; role < 2; ++role) {
            for (int d = 0; d < 3; ++d) {
                hcdt_ctx->part_tau_hard_none[role][d] =
                    std::min(hcdt_ctx->part_tau_hard_none[role][d], hard_none_cap[role][d]);
            }
        }
        hcdt_ctx->mv_radius_tau_hard = model.thresholds.mv_radius_tau_hard;
        hcdt_ctx->filter_tau_hard[0] = 99.0f;
        hcdt_ctx->filter_tau_hard[1] = 99.0f;
        hcdt_ctx->filter_tau_soft_role[0] = std::clamp(model.thresholds.filter_tau_soft, 0.48f, 0.85f);
        hcdt_ctx->filter_tau_soft_role[1] = 99.0f;
        hcdt_ctx->filter_tau_soft = hcdt_ctx->filter_tau_soft_role[0];
        hcdt_ctx->tx_tau_hard = std::clamp(model.thresholds.tx_tau_hard, 0.85f, 1.22f);
        hcdt_ctx->tx_tau_soft = 0.58f;
        vpx_codec_control(&codec, VP9E_SET_HCDT_CONTEXT, static_cast<void*>(hcdt_ctx.get()));
    } else {
        vpx_codec_control(&codec, VP9E_SET_HCDT_CONTEXT, static_cast<void*>(nullptr));
    }

    if (fs::path(opts.output_path).has_parent_path()) {
        std::error_code mk_ec;
        fs::create_directories(fs::path(opts.output_path).parent_path(), mk_ec);
    }
    const bool direct_ivf = ends_with_ci(opts.output_path, ".ivf");
    const std::string ivf_path = direct_ivf ? opts.output_path : (opts.output_path + ".tmp.ivf");
    IvfFileWriter ivf;
    if (!ivf.open(ivf_path, info.width, info.height,
                  info.fps_num > 0 ? info.fps_num : 30,
                  info.fps_den > 0 ? info.fps_den : 1)) {
        std::cerr << "[libvpx] Failed to open IVF output: " << ivf_path << "\n";
        vpx_codec_destroy(&codec);
        return false;
    }

    vpx_image_t raw_img{};
    if (!vpx_img_alloc(&raw_img, VPX_IMG_FMT_I420,
                       static_cast<unsigned int>(info.width),
                       static_cast<unsigned int>(info.height), 16)) {
        ivf.close();
        vpx_codec_destroy(&codec);
        return false;
    }

    std::vector<CompactYuvFrame> verify_refs;
    FrameCompressedIR prev_frame;
    bool has_prev = false;
    double sum_qp = 0.0;
    int qp_samples = 0;
    int frames_fed = 0;
    double guidance_gpu_ms = 0.0;
    double guidance_cpu_ms = 0.0;
    double vpx_enc_call_ms = 0.0;

    const int gpu_id = (gpu_mgr.num_gpus() > 0) ? gpu_mgr.device(0).device_id : 0;
    cudaStream_t cuda_strm = (gpu_mgr.num_gpus() > 0) ? gpu_mgr.stream(0) : nullptr;

    Stopwatch enc_sw;
    if (use_guidance) {
        populate_guidance_slot(
            gpu_id, cuda_strm, model, cur_frame, nullptr,
            live_feature_qindex.load(std::memory_order_relaxed), 0,
            hcdt_ctx->enable_partition != 0,
            hcdt_ctx->enable_filter != 0,
            hcdt_ctx->enable_mv != 0,
            hcdt_ctx->enable_tx != 0,
            hcdt_ctx->enable_intra != 0,
            hcdt_ctx->enable_skip != 0,
            hcdt_ctx->poc_per_pts,
            hcdt_ctx->ring[0], ring_storage[0], sb_feats_scratch,
            &guidance_gpu_ms, &guidance_cpu_ms);
    }

    // Persistent 1-frame async prefetch worker for guided mode so decode + CUDA/CPU
    // guidance extraction overlap concurrently with libvpx_encode on frame t.
    std::mutex pf_mtx;
    std::condition_variable pf_cv_req, pf_cv_done;
    bool pf_req = false;
    bool pf_done = false;
    bool pf_stop = false;
    int pf_target_idx = 0;
    bool pf_ok = false;
    double pf_dec_ms = 0.0;
    FrameCompressedIR pf_next_frame;
    std::thread pf_thread;
    if (use_guidance) {
        pf_thread = std::thread([&]() {
            while (true) {
                int target_idx = 0;
                {
                    std::unique_lock<std::mutex> lk(pf_mtx);
                    pf_cv_req.wait(lk, [&]() { return pf_req || pf_stop; });
                    if (pf_stop) break;
                    pf_req = false;
                    target_idx = pf_target_idx;
                }
                pf_next_frame = FrameCompressedIR{};
                Stopwatch pf_dec_sw;
                bool ok = frontend->read_next_frame(pf_next_frame);
                double dec_ms = pf_dec_sw.elapsed_ms();
                if (ok) {
                    normalize_ir_frame_to_geometry(pf_next_frame, info.width, info.height);
                    const int slot = target_idx & (HCDT_RING_SLOTS - 1);
                    populate_guidance_slot(
                        gpu_id, cuda_strm, model, pf_next_frame,
                        has_prev ? &prev_frame : nullptr,
                        live_feature_qindex.load(std::memory_order_relaxed),
                        target_idx,
                        hcdt_ctx->enable_partition != 0,
                        hcdt_ctx->enable_filter != 0,
                        hcdt_ctx->enable_mv != 0,
                        hcdt_ctx->enable_tx != 0,
                        hcdt_ctx->enable_intra != 0,
                        hcdt_ctx->enable_skip != 0,
                        hcdt_ctx->poc_per_pts,
                        hcdt_ctx->ring[slot], ring_storage[slot], sb_feats_scratch,
                        &guidance_gpu_ms, &guidance_cpu_ms);
                }
                {
                    std::lock_guard<std::mutex> lk(pf_mtx);
                    pf_ok = ok;
                    pf_dec_ms = dec_ms;
                    pf_done = true;
                }
                pf_cv_done.notify_one();
            }
        });
    }
    auto stop_prefetch = [&]() {
        if (pf_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mtx);
                pf_stop = true;
            }
            pf_cv_req.notify_one();
            pf_thread.join();
        }
    };

    while (true) {
        if (opts.max_frames > 0 && frames_fed >= opts.max_frames) break;

        if (opts.verify_decode) {
            verify_refs.push_back(capture_compact_yuv(cur_frame));
        }

        const int cur_h = cur_frame.height;
        const int cur_w = cur_frame.width;
        const int w2 = (cur_w + 1) / 2;
        const int h2 = (cur_h + 1) / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(cur_h >= 1080)
#endif
        for (int r = 0; r < cur_h; ++r) {
            std::copy_n(cur_frame.y_plane.data() + static_cast<size_t>(r) * cur_frame.y_stride,
                        cur_w,
                        raw_img.planes[VPX_PLANE_Y] + static_cast<size_t>(r) * raw_img.stride[VPX_PLANE_Y]);
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(h2 >= 540)
#endif
        for (int r = 0; r < h2; ++r) {
            std::copy_n(cur_frame.u_plane.data() + static_cast<size_t>(r) * cur_frame.uv_stride,
                        w2,
                        raw_img.planes[VPX_PLANE_U] + static_cast<size_t>(r) * raw_img.stride[VPX_PLANE_U]);
            std::copy_n(cur_frame.v_plane.data() + static_cast<size_t>(r) * cur_frame.uv_stride,
                        w2,
                        raw_img.planes[VPX_PLANE_V] + static_cast<size_t>(r) * raw_img.stride[VPX_PLANE_V]);
        }

        const bool want_next = (opts.max_frames <= 0 || (frames_fed + 1) < opts.max_frames);
        bool dispatched_pf = false;
        if (use_guidance && want_next) {
            prev_frame = std::move(cur_frame);
            has_prev = true;
            {
                std::lock_guard<std::mutex> lk(pf_mtx);
                pf_target_idx = frames_fed + 1;
                pf_done = false;
                pf_req = true;
            }
            pf_cv_req.notify_one();
            dispatched_pf = true;
        }

        Stopwatch vpx_call_sw;
        const vpx_codec_err_t enc_err = vpx_codec_encode(
            &codec, &raw_img, static_cast<vpx_codec_pts_t>(frames_fed),
            1, 0, VPX_DL_GOOD_QUALITY);
        vpx_enc_call_ms += vpx_call_sw.elapsed_ms();
        if (enc_err != VPX_CODEC_OK) {
            std::cerr << "[libvpx] vpx_codec_encode failed at frame " << frames_fed
                      << ": " << vpx_codec_error_detail(&codec) << "\n";
            if (dispatched_pf) {
                std::unique_lock<std::mutex> lk(pf_mtx);
                pf_cv_done.wait(lk, [&]() { return pf_done; });
            }
            stop_prefetch();
            vpx_img_free(&raw_img);
            ivf.close();
            vpx_codec_destroy(&codec);
            return false;
        }
        drain_vpx_packets(&codec, ivf, out_stats, sum_qp, qp_samples,
                          use_vbr ? &live_feature_qindex : nullptr);
        ++frames_fed;

        if (!want_next) break;

        if (dispatched_pf) {
            {
                std::unique_lock<std::mutex> lk(pf_mtx);
                pf_cv_done.wait(lk, [&]() { return pf_done; });
            }
            out_stats.frontend_decode_ms += pf_dec_ms;
            if (!pf_ok) break;
            cur_frame = std::move(pf_next_frame);
        } else {
            prev_frame = std::move(cur_frame);
            has_prev = true;
            cur_frame = FrameCompressedIR{};
            Stopwatch next_dec_sw;
            if (!frontend->read_next_frame(cur_frame)) {
                out_stats.frontend_decode_ms += next_dec_sw.elapsed_ms();
                break;
            }
            normalize_ir_frame_to_geometry(cur_frame, info.width, info.height);
            out_stats.frontend_decode_ms += next_dec_sw.elapsed_ms();
        }
    }
    stop_prefetch();

    // Flush delayed lookahead frames
    Stopwatch flush_sw;
    while (vpx_codec_encode(&codec, nullptr, -1, 1, 0, VPX_DL_GOOD_QUALITY) == VPX_CODEC_OK) {
        if (drain_vpx_packets(&codec, ivf, out_stats, sum_qp, qp_samples,
                              use_vbr ? &live_feature_qindex : nullptr) == 0) break;
    }
    vpx_enc_call_ms += flush_sw.elapsed_ms();

    out_stats.encode_wall_sec = enc_sw.elapsed_sec();
    vpx_img_free(&raw_img);
    ivf.close();
    vpx_codec_destroy(&codec);
    frontend->close();

    const double fps_val = (info.fps_num > 0 && info.fps_den > 0)
        ? (static_cast<double>(info.fps_num) / static_cast<double>(info.fps_den))
        : 30.0;
    const double encoded_dur_sec = (fps_val > 0.0)
        ? (static_cast<double>(frames_fed) / fps_val)
        : 0.0;
    out_stats.video_kbps = (encoded_dur_sec > 0.0)
        ? (static_cast<double>(out_stats.video_stream_bytes) * 8.0 / encoded_dur_sec / 1000.0)
        : 0.0;

    if (!direct_ivf) {
        const std::string ffmpeg = hcdt::find_ffmpeg_executable();
        auto exec_ffmpeg = [](const std::string& c) -> int {
#ifdef _WIN32
            std::string sys_cmd = "\"" + c + "\"";
            return std::system(sys_cmd.c_str());
#else
            return std::system(c.c_str());
#endif
        };
        bool mux_ok = false;
        if (opts.mux_audio && !ffmpeg.empty()) {
            std::ostringstream dur_ss;
            dur_ss << std::fixed << std::setprecision(6) << encoded_dur_sec;
            const bool is_webm = ends_with_ci(opts.output_path, ".webm");
            const std::string acodec_args = is_webm ? "-c:a libopus -b:a 128k" : "-c:a copy";
            std::string acmd = "\"" + ffmpeg + "\" -y -loglevel error -f ivf -i \"" + ivf_path + "\"";
            if (opts.max_frames > 0 && encoded_dur_sec > 0.0) {
                acmd += " -t " + dur_ss.str();
            }
            acmd += " -i \"" + opts.input_path +
                    "\" -map 0:v:0 -map 1:a:0? -c:v copy " + acodec_args +
                    " \"" + opts.output_path + "\"";
            mux_ok = (exec_ffmpeg(acmd) == 0);
        }
        if (!mux_ok) {
            mux_ok = remux_ivf_to_container_inproc(ivf_path, opts.output_path);
        }
        if (!mux_ok && !ffmpeg.empty()) {
            std::string cmd = "\"" + ffmpeg + "\" -y -loglevel error -f ivf -i \"" + ivf_path +
                              "\" -c:v copy \"" + opts.output_path + "\"";
            mux_ok = (exec_ffmpeg(cmd) == 0);
        }
        if (!mux_ok) {
            std::cerr << "[libvpx] Container mux failed for " << opts.output_path << "\n";
            return false;
        }
        std::error_code ec;
        fs::remove(ivf_path, ec);
    }

    out_stats.frames_transcoded = frames_fed;
    out_stats.wall_time_sec = total_sw.elapsed_sec();
    out_stats.fps = (out_stats.encode_wall_sec > 0.0)
        ? (static_cast<double>(frames_fed) / out_stats.encode_wall_sec) : 0.0;
    if (fs::exists(opts.output_path)) {
        out_stats.output_bytes = fs::file_size(opts.output_path);
    }

    LibvpxTranscodeStatsExtras extras{};
    extras.avg_qp_used = (qp_samples > 0) ? (sum_qp / qp_samples) : 0.0;
    if (use_guidance) {
        extras.total_partition_nodes = static_cast<uint64_t>(hcdt_ctx->total_partition_nodes);
        extras.part_hard_locked_nodes = static_cast<uint64_t>(hcdt_ctx->part_hard_locked_nodes);
        extras.part_soft_shortlist_nodes = static_cast<uint64_t>(hcdt_ctx->part_soft_shortlist_nodes);
        extras.total_mv_searches = static_cast<uint64_t>(hcdt_ctx->total_mv_searches);
        extras.mv_local_refined = static_cast<uint64_t>(hcdt_ctx->mv_local_refined);
        extras.mv_cand_injected = static_cast<uint64_t>(hcdt_ctx->mv_cand_injected);
        extras.total_filter_evals = static_cast<uint64_t>(hcdt_ctx->total_filter_evals);
        extras.filter_pruned_evals = static_cast<uint64_t>(hcdt_ctx->filter_pruned_evals);
        extras.total_tx_evals = static_cast<uint64_t>(hcdt_ctx->total_tx_evals);
        extras.tx_pruned_evals = static_cast<uint64_t>(hcdt_ctx->tx_pruned_evals);
        extras.total_intra_evals = static_cast<uint64_t>(hcdt_ctx->total_intra_evals);
        extras.intra_pruned_evals = static_cast<uint64_t>(hcdt_ctx->intra_pruned_evals);
        extras.total_skip_checks = static_cast<uint64_t>(hcdt_ctx->total_skip_checks);
        extras.skip_early_exits = static_cast<uint64_t>(hcdt_ctx->skip_early_exits);

        if (extras.total_partition_nodes > 0) {
            extras.part_hard_lock_pct =
                100.0 * static_cast<double>(extras.part_hard_locked_nodes) / extras.total_partition_nodes;
            extras.part_soft_shortlist_pct =
                100.0 * static_cast<double>(extras.part_soft_shortlist_nodes) / extras.total_partition_nodes;
        }
        if (extras.total_mv_searches > 0) {
            extras.mv_local_refine_pct =
                100.0 * static_cast<double>(extras.mv_local_refined) / extras.total_mv_searches;
        }
        if (extras.total_filter_evals > 0) {
            extras.filter_pruned_pct =
                100.0 * static_cast<double>(extras.filter_pruned_evals) / extras.total_filter_evals;
        }
        if (extras.total_tx_evals > 0) {
            extras.tx_pruned_pct =
                100.0 * static_cast<double>(extras.tx_pruned_evals) / extras.total_tx_evals;
        }
        if (extras.total_intra_evals > 0) {
            extras.intra_pruned_pct =
                100.0 * static_cast<double>(extras.intra_pruned_evals) / extras.total_intra_evals;
        }
        if (extras.total_skip_checks > 0) {
            extras.skip_early_exit_pct =
                100.0 * static_cast<double>(extras.skip_early_exits) / extras.total_skip_checks;
        }
    }
    out_stats.libvpx_extras = extras;
    if (out_extras) *out_extras = extras;

    if (opts.verify_decode && !verify_refs.empty()) {
        if (!verify_decoded_vp9_file(opts.output_path, verify_refs,
                                     out_stats.avg_psnr_y, out_stats.avg_psnr_all)) {
            std::cerr << "[libvpx] Decode verification failed for " << opts.output_path << "\n";
            return false;
        }
    }

    if (opts.verbose) {
        std::cout << "[libvpx] Backend=" << (use_guidance ? "libvpx-guided" : "libvpx-stock")
                  << " frames=" << out_stats.frames_transcoded
                  << " kf=" << out_stats.keyframes_count
                  << " cq=" << cq_level
                  << " avg_qp=" << extras.avg_qp_used
                  << " video_kbps=" << out_stats.video_kbps
                  << " bytes=" << out_stats.output_bytes
                  << " enc_fps=" << out_stats.fps << "\n";
        if (use_guidance) {
            std::cout << "  [guidance] part_hard=" << extras.part_hard_lock_pct << "%"
                      << " part_soft=" << extras.part_soft_shortlist_pct << "%"
                      << " mv_local=" << extras.mv_local_refine_pct << "%"
                      << " filter_pruned=" << extras.filter_pruned_pct << "%"
                      << " tx_pruned=" << extras.tx_pruned_pct << "%"
                      << " intra_pruned=" << extras.intra_pruned_pct << "%"
                      << " skip_early=" << extras.skip_early_exits << "\n"
                      << "  [timing] gpu_feat_ms=" << guidance_gpu_ms
                      << " cpu_eval_ms=" << guidance_cpu_ms
                      << " vpx_enc_ms=" << vpx_enc_call_ms << "\n";
        } else {
            std::cout << "  [timing] vpx_enc_ms=" << vpx_enc_call_ms << "\n";
        }
    }

    return true;
}

} // namespace hcdt
