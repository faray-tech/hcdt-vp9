#include "hcdt/codec_frontend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <stddef.h>
#include <windows.h>
#ifdef ERROR
#undef ERROR
#endif
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
}

#include "./vpx_config.h"
#include "vpx/internal/vpx_codec_internal.h"
#include "vpx/vp8dx.h"
#include "vpx/vpx_decoder.h"
#include "vp8/common/blockd.h"
#include "vp8/common/onyxc_int.h"
#include "vp8/common/quant_common.h"
#include "vp8/decoder/onyxd_int.h"

namespace hcdt {
namespace {

// Matches struct vpx_codec_alg_priv in libvpx-src/vp8/vp8_dx_iface.c (lines 44-64)
// so we can inspect VP8D_COMP* pbi = alg_priv->yv12_frame_buffers.pbi[0] in-process
// immediately after vpx_codec_decode() without modifying libvpx-src.
struct Vp8CodecAlgPrivLayout {
    vpx_codec_priv_t base;
    vpx_codec_dec_cfg_t cfg;
    vpx_codec_stream_info_t si;
    int decoder_init;
#if CONFIG_MULTITHREAD
    int restart_threads;
#endif
    int postproc_cfg_set;
    vp8_postproc_cfg_t postproc_cfg;
    vpx_decrypt_cb decrypt_cb;
    void* decrypt_state;
    vpx_image_t img;
    int img_setup;
    struct frame_buffers yv12_frame_buffers;
    void* user_priv;
    FRAGMENT_DATA fragments;
};

// Maps VP8 AC dequant step (pc->Y1dequant[qindex][1], which stores 4 * Qstep in [4..284],
// identical fixed-point scaling to vp9_ac_quant in av1_qindex_to_h264_qp) onto H.264 QP [0..51]:
//   Qstep = dequant * 0.25, H.264 Qstep(QP) = 0.625 * 2^((QP - 4) / 6)
//   => QP = round(6.0 * log2((dequant * 0.25) / 0.625) + 4.0) = round(6.0 * log2(dequant / 2.5) + 4.0)
uint8_t vp8_dequant_ac_to_h264_qp(int dequant_ac_x4) {
    const double dq = std::max(4.0, static_cast<double>(dequant_ac_x4));
    const double qstep = dq * 0.25;
    const int qp = static_cast<int>(std::lround(6.0 * std::log2(qstep / 0.625) + 4.0));
    return static_cast<uint8_t>(std::clamp(qp, 0, 51));
}

// Exact bijection from VP8 4x4 intra B_PREDICTION_MODE (reconintra4x4.c) to VP9 PREDICTION_MODE [0..9]
uint8_t map_vp8_bmode_to_vp9_intra(B_PREDICTION_MODE bmode) {
    switch (bmode) {
        case B_DC_PRED: return 0; // DC_PRED
        case B_VE_PRED: return 1; // V_PRED
        case B_HE_PRED: return 2; // H_PRED
        case B_LD_PRED: return 3; // D45_PRED
        case B_RD_PRED: return 4; // D135_PRED
        case B_VR_PRED: return 5; // D117_PRED
        case B_HD_PRED: return 6; // D153_PRED
        case B_HU_PRED: return 7; // D207_PRED
        case B_VL_PRED: return 8; // D63_PRED
        case B_TM_PRED: return 9; // TM_PRED
        default:        return 0;
    }
}

// Maps VP8 16x16 luma intra MB_PREDICTION_MODE to VP9 PREDICTION_MODE [0..9]
uint8_t map_vp8_ymode_to_vp9_intra(uint8_t ymode) {
    switch (ymode) {
        case DC_PRED: return 0; // DC_PRED
        case V_PRED:  return 1; // V_PRED
        case H_PRED:  return 2; // H_PRED
        case TM_PRED: return 9; // TM_PRED (VP8 TM_PRED=3 -> VP9 TM_PRED=9)
        default:      return 0;
    }
}

// Matches clamp_mv_to_umv_border in libvpx-src/vp8/common/reconinter.c (1/8-pel units)
void clamp_vp8_mv_q8(int16_t& mv_col_q8, int16_t& mv_row_q8,
                     int mb_col, int mb_row, int mb_cols, int mb_rows) {
    const int mb_to_left_edge   = -((mb_col * 16) << 3);
    const int mb_to_right_edge  = ((mb_cols - 1 - mb_col) * 16) << 3;
    const int mb_to_top_edge    = -((mb_row * 16) << 3);
    const int mb_to_bottom_edge = ((mb_rows - 1 - mb_row) * 16) << 3;

    if (mv_col_q8 < (mb_to_left_edge - (19 << 3))) {
        mv_col_q8 = static_cast<int16_t>(mb_to_left_edge - (16 << 3));
    } else if (mv_col_q8 > (mb_to_right_edge + (18 << 3))) {
        mv_col_q8 = static_cast<int16_t>(mb_to_right_edge + (16 << 3));
    }

    if (mv_row_q8 < (mb_to_top_edge - (19 << 3))) {
        mv_row_q8 = static_cast<int16_t>(mb_to_top_edge - (16 << 3));
    } else if (mv_row_q8 > (mb_to_bottom_edge + (18 << 3))) {
        mv_row_q8 = static_cast<int16_t>(mb_to_bottom_edge + (16 << 3));
    }
}

class LibvpxVp8Frontend final : public ISourceCodecFrontend {
public:
    LibvpxVp8Frontend() = default;
    ~LibvpxVp8Frontend() override { close(); }

    bool open(const std::string& input_path) override {
        close();

        if (avformat_open_input(&fmt_ctx_, input_path.c_str(), nullptr, nullptr) < 0) {
            std::cerr << "[LibvpxVp8Frontend] Failed to open input: " << input_path << "\n";
            return false;
        }
        if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
            std::cerr << "[LibvpxVp8Frontend] Failed to find stream info: " << input_path << "\n";
            close();
            return false;
        }

        video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (video_stream_idx_ < 0) {
            std::cerr << "[LibvpxVp8Frontend] No video stream in: " << input_path << "\n";
            close();
            return false;
        }

        AVStream* st = fmt_ctx_->streams[video_stream_idx_];
        if (st->codecpar->codec_id != AV_CODEC_ID_VP8) {
            std::cerr << "[LibvpxVp8Frontend] Expected VP8 stream, got codec_id="
                      << int(st->codecpar->codec_id) << "\n";
            close();
            return false;
        }

        vpx_codec_dec_cfg_t dec_cfg{};
        dec_cfg.threads = 1; // Deterministic single-instance pbi state inspection
        dec_cfg.w = 0;
        dec_cfg.h = 0;

        if (vpx_codec_dec_init(&codec_ctx_, vpx_codec_vp8_dx(), &dec_cfg, 0) != VPX_CODEC_OK) {
            std::cerr << "[LibvpxVp8Frontend] vpx_codec_dec_init(vpx_codec_vp8_dx) failed.\n";
            close();
            return false;
        }
        codec_initialized_ = true;

        pkt_ = av_packet_alloc();
        if (!pkt_) {
            close();
            return false;
        }

        info_.codec = SourceCodecKind::VP8;
        info_.codec_name = "vp8(libvpx)";
        info_.width = st->codecpar->width;
        info_.height = st->codecpar->height;

        AVRational fr = av_guess_frame_rate(fmt_ctx_, st, nullptr);
        if (fr.num <= 0 || fr.den <= 0) {
            fr = st->avg_frame_rate;
        }
        if (fr.num > 0 && fr.den > 0) {
            info_.fps_num = fr.num;
            info_.fps_den = fr.den;
        } else if (st->time_base.num > 0 && st->time_base.den > 0) {
            const double tb_fps = double(st->time_base.den) / double(st->time_base.num);
            if (tb_fps >= 1.0 && tb_fps <= 240.0) {
                info_.fps_num = st->time_base.den;
                info_.fps_den = st->time_base.num;
            } else {
                info_.fps_num = 30;
                info_.fps_den = 1;
            }
        } else {
            info_.fps_num = 30;
            info_.fps_den = 1;
        }

        if (st->nb_frames > 0) {
            info_.total_frames_est = st->nb_frames;
        } else {
            const double fps = double(info_.fps_num) / double(std::max(1, info_.fps_den));
            double dur_sec = 0.0;
            if (st->duration > 0 && st->time_base.num > 0 && st->time_base.den > 0) {
                dur_sec = double(st->duration) * double(st->time_base.num) / double(st->time_base.den);
            } else if (fmt_ctx_->duration > 0) {
                dur_sec = double(fmt_ctx_->duration) / double(AV_TIME_BASE);
            }
            info_.total_frames_est = (dur_sec > 0.0 && fps > 0.0)
                ? std::max<int64_t>(0, static_cast<int64_t>(std::llround(dur_sec * fps)))
                : 0;
        }

        reset_ref_slots(0);
        last_w_ = info_.width;
        last_h_ = info_.height;

        if (info_.width <= 0 || info_.height <= 0) {
            pump_until_ready_or_eof(1);
            if (!ready_queue_.empty()) {
                info_.width = ready_queue_.front().width;
                info_.height = ready_queue_.front().height;
                last_w_ = info_.width;
                last_h_ = info_.height;
            }
        }

        return (info_.width > 0 && info_.height > 0);
    }

    const VideoStreamInfo& stream_info() const override { return info_; }

    bool read_next_frame(FrameCompressedIR& out_frame) override {
        pump_until_ready_or_eof(1);
        if (ready_queue_.empty()) return false;

        out_frame = std::move(ready_queue_.front());
        ready_queue_.pop_front();
        normalize_ir_frame_to_geometry(out_frame, info_.width, info_.height);
        out_frame.pts_idx = static_cast<int>(output_pts_counter_++);
        out_frame.poc = static_cast<int32_t>(out_frame.pts_idx);
        finalize_frame_ir_metadata(out_frame, prev_mvx_, prev_mvy_);
        recompute_normalized_temporal_motion_stats(out_frame);
        return true;
    }

    void close() override {
        if (codec_initialized_) {
            vpx_codec_destroy(&codec_ctx_);
            std::memset(&codec_ctx_, 0, sizeof(codec_ctx_));
            codec_initialized_ = false;
        }
        if (pkt_) av_packet_free(&pkt_);
        if (fmt_ctx_) avformat_close_input(&fmt_ctx_);
        video_stream_idx_ = -1;
        eof_reached_ = false;
        decode_counter_ = 0;
        queued_pts_counter_ = 0;
        output_pts_counter_ = 0;
        visible_order_ = 0;
        pending_pkt_bytes_ = 0;
        next_gen_id_ = 1;
        staged_queue_.clear();
        ready_queue_.clear();
        prev_mvx_.clear();
        prev_mvy_.clear();
        prev_velx_q8_.clear();
        prev_vely_q8_.clear();
        last_w_ = 0;
        last_h_ = 0;
        reset_ref_slots(0);
        info_ = VideoStreamInfo{};
    }

private:
    static constexpr size_t kMaxStagedFrames = 20;

    struct RefSlotState {
        uint64_t gen_id = 0;
        int32_t order = 0;
        bool resolved = true;
        bool saw_sign_bias_1 = false;
    };

    struct DeferredSubBlockRef {
        size_t b4_idx = 0;
        uint64_t ref_gen_id = 0;
        int16_t raw_col_q8 = 0;
        int16_t raw_row_q8 = 0;
        uint8_t ref_frame = LAST_FRAME;
        uint8_t sign_bias = 0;
    };

    struct StagedFrame {
        FrameCompressedIR ir;
        int32_t order = 0;
        bool any_bwd = false;
        std::vector<DeferredSubBlockRef> deferred_refs;
    };

    void reset_ref_slots(int32_t order) {
        const uint64_t g = next_gen_id_++;
        for (int i = 0; i < MAX_REF_FRAMES; ++i) {
            ref_slots_[i] = RefSlotState{g, order, true, false};
        }
    }

    static void apply_resolved_inter_ref(
        FrameCompressedIR& ir,
        size_t b4_idx,
        int32_t cur_order,
        int32_t ref_order,
        int16_t raw_col_q8,
        int16_t raw_row_q8,
        uint8_t ref_frame,
        uint8_t sign_bias,
        bool& io_any_bwd) {

        SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];
        int dist = std::clamp<int>(cur_order - ref_order, -127, 127);
        if (dist == 0) {
            dist = (ref_frame == ALTREF_FRAME && sign_bias != 0) ? -1 : 1;
        }

        if (dist < 0) {
            io_any_bwd = true;
            sb.flags |= (SB4_FLAG_HAS_L0 | SB4_FLAG_HAS_L1);
            sb.bwd_mv_x_q8 = raw_col_q8;
            sb.bwd_mv_y_q8 = raw_row_q8;
            ir.b4_ref_dist_l1[b4_idx] = static_cast<int8_t>(dist);

            sb.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(-int(raw_col_q8), -32767, 32767));
            sb.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(-int(raw_row_q8), -32767, 32767));
            ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(std::clamp(-dist, 1, 127));
        } else {
            sb.flags |= SB4_FLAG_HAS_L0;
            sb.mv_x_q8 = raw_col_q8;
            sb.mv_y_q8 = raw_row_q8;
            ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(dist);
        }
    }

    void resolve_gen_order(uint64_t gen_id, int32_t resolved_order) {
        if (gen_id == 0) return;
        for (int s = 0; s < MAX_REF_FRAMES; ++s) {
            if (ref_slots_[s].gen_id == gen_id && !ref_slots_[s].resolved) {
                ref_slots_[s].order = resolved_order;
                ref_slots_[s].resolved = true;
            }
        }
        for (StagedFrame& sf : staged_queue_) {
            if (sf.deferred_refs.empty()) continue;
            size_t write_idx = 0;
            for (size_t i = 0; i < sf.deferred_refs.size(); ++i) {
                const DeferredSubBlockRef& dr = sf.deferred_refs[i];
                if (dr.ref_gen_id == gen_id) {
                    apply_resolved_inter_ref(
                        sf.ir, dr.b4_idx, sf.order, resolved_order,
                        dr.raw_col_q8, dr.raw_row_q8, dr.ref_frame, dr.sign_bias,
                        sf.any_bwd);
                } else {
                    sf.deferred_refs[write_idx++] = dr;
                }
            }
            sf.deferred_refs.resize(write_idx);
        }
    }

    void force_resolve_all_unresolved(int32_t fallback_order) {
        for (int s = 1; s < MAX_REF_FRAMES; ++s) {
            if (!ref_slots_[s].resolved) {
                resolve_gen_order(ref_slots_[s].gen_id, fallback_order);
            }
        }
        for (StagedFrame& sf : staged_queue_) {
            for (const DeferredSubBlockRef& dr : sf.deferred_refs) {
                apply_resolved_inter_ref(
                    sf.ir, dr.b4_idx, sf.order, fallback_order,
                    dr.raw_col_q8, dr.raw_row_q8, dr.ref_frame, dr.sign_bias,
                    sf.any_bwd);
            }
            sf.deferred_refs.clear();
        }
    }

    void flush_resolved_staged_frames(bool force_front) {
        while (!staged_queue_.empty()) {
            StagedFrame& front = staged_queue_.front();
            if (!front.deferred_refs.empty()) {
                if (!force_front && staged_queue_.size() < kMaxStagedFrames && !eof_reached_) {
                    break;
                }
                const int32_t fallback_order = std::max<int32_t>(front.order + 1, visible_order_);
                for (const DeferredSubBlockRef& dr : front.deferred_refs) {
                    resolve_gen_order(dr.ref_gen_id, fallback_order);
                }
                for (const DeferredSubBlockRef& dr : front.deferred_refs) {
                    apply_resolved_inter_ref(
                        front.ir, dr.b4_idx, front.order, fallback_order,
                        dr.raw_col_q8, dr.raw_row_q8, dr.ref_frame, dr.sign_bias,
                        front.any_bwd);
                }
                front.deferred_refs.clear();
            }

            if (!front.ir.is_keyframe && front.ir.slice_type != 0) {
                front.ir.slice_type = front.any_bwd ? 2 : 1;
            }
            ready_queue_.push_back(std::move(front.ir));
            staged_queue_.pop_front();
            force_front = false;
        }
    }

    // Mirrors swap_frame_buffers() in libvpx-src/vp8/decoder/onyxd_if.c (lines 213-268)
    void update_vp8_ref_timeline(const VP8_COMMON* pc, const RefSlotState& new_slot) {
        if (pc->frame_type == KEY_FRAME) {
            ref_slots_[LAST_FRAME]   = new_slot;
            ref_slots_[GOLDEN_FRAME] = new_slot;
            ref_slots_[ALTREF_FRAME] = new_slot;
            return;
        }

        if (pc->copy_buffer_to_arf == 1) {
            ref_slots_[ALTREF_FRAME] = ref_slots_[LAST_FRAME];
        } else if (pc->copy_buffer_to_arf == 2) {
            ref_slots_[ALTREF_FRAME] = ref_slots_[GOLDEN_FRAME];
        }

        if (pc->copy_buffer_to_gf == 1) {
            ref_slots_[GOLDEN_FRAME] = ref_slots_[LAST_FRAME];
        } else if (pc->copy_buffer_to_gf == 2) {
            ref_slots_[GOLDEN_FRAME] = ref_slots_[ALTREF_FRAME];
        }

        if (pc->refresh_golden_frame) {
            ref_slots_[GOLDEN_FRAME] = new_slot;
        }
        if (pc->refresh_alt_ref_frame) {
            ref_slots_[ALTREF_FRAME] = new_slot;
        }
        if (pc->refresh_last_frame) {
            ref_slots_[LAST_FRAME] = new_slot;
        }
    }

    void pump_until_ready_or_eof(size_t min_ready) {
        flush_resolved_staged_frames(/*force_front=*/false);
        while (ready_queue_.size() < min_ready) {
            if (eof_reached_) {
                force_resolve_all_unresolved(visible_order_);
                flush_resolved_staged_frames(/*force_front=*/true);
                break;
            }

            const int ret = av_read_frame(fmt_ctx_, pkt_);
            if (ret < 0) {
                eof_reached_ = true;
                force_resolve_all_unresolved(visible_order_);
                flush_resolved_staged_frames(/*force_front=*/true);
                break;
            }

            if (pkt_->stream_index != video_stream_idx_ || !pkt_->data || pkt_->size <= 0) {
                av_packet_unref(pkt_);
                continue;
            }

            const int64_t pkt_pts = (pkt_->pts != AV_NOPTS_VALUE) ? pkt_->pts : pkt_->dts;
            pending_pkt_bytes_ += static_cast<uint32_t>(pkt_->size);
            decode_one_packet(pkt_->data, static_cast<size_t>(pkt_->size), pkt_pts);
            av_packet_unref(pkt_);

            flush_resolved_staged_frames(/*force_front=*/false);
        }
    }

    void decode_one_packet(const uint8_t* data, size_t size, int64_t pkt_pts) {
        if (!data || size == 0) return;

        const vpx_codec_err_t dret = vpx_codec_decode(
            &codec_ctx_, data, static_cast<unsigned int>(size), nullptr, 0);
        if (dret != VPX_CODEC_OK) {
            return;
        }

        auto* alg_priv = reinterpret_cast<Vp8CodecAlgPrivLayout*>(codec_ctx_.priv);
        if (!alg_priv || !alg_priv->decoder_init || !alg_priv->yv12_frame_buffers.pbi[0]) {
            return;
        }
        VP8D_COMP* pbi = alg_priv->yv12_frame_buffers.pbi[0];
        VP8_COMMON* pc = &pbi->common;

        if (pc->show_frame != 0) {
            vpx_codec_iter_t iter = nullptr;
            (void)vpx_codec_get_frame(&codec_ctx_, &iter);
        }

        const bool is_keyframe = (pc->frame_type == KEY_FRAME);

        // Handle invisible altref/golden frames (!pc->show_frame): update reference slot timeline
        // without emitting a display frame.
        if (pc->show_frame == 0) {
            if (pc->refresh_alt_ref_frame && !ref_slots_[ALTREF_FRAME].resolved) {
                resolve_gen_order(ref_slots_[ALTREF_FRAME].gen_id, visible_order_);
            }
            if (pc->refresh_golden_frame && !ref_slots_[GOLDEN_FRAME].resolved) {
                resolve_gen_order(ref_slots_[GOLDEN_FRAME].gen_id, visible_order_);
            }
            const RefSlotState invis_slot{next_gen_id_++, visible_order_ + 1, /*resolved=*/false, false};
            update_vp8_ref_timeline(pc, invis_slot);
            return;
        }

        // Visible frame: resolve any pending invisible AltRef/Golden overlay before slot updates!
        if (is_keyframe) {
            force_resolve_all_unresolved(visible_order_);
            flush_resolved_staged_frames(/*force_front=*/true);
            visible_order_ = 0;
        } else {
            const int32_t cur_vis = visible_order_;
            if (!ref_slots_[ALTREF_FRAME].resolved) {
                if (pc->ref_frame_sign_bias[ALTREF_FRAME] != 0) {
                    ref_slots_[ALTREF_FRAME].saw_sign_bias_1 = true;
                }
                if (pc->copy_buffer_to_gf == 2 ||
                    pc->refresh_alt_ref_frame != 0 ||
                    pc->copy_buffer_to_arf != 0 ||
                    (ref_slots_[ALTREF_FRAME].saw_sign_bias_1 &&
                     pc->ref_frame_sign_bias[ALTREF_FRAME] == 0)) {
                    resolve_gen_order(ref_slots_[ALTREF_FRAME].gen_id, cur_vis);
                }
            }
            if (!ref_slots_[GOLDEN_FRAME].resolved) {
                if (pc->refresh_golden_frame != 0 || pc->copy_buffer_to_gf != 0) {
                    resolve_gen_order(ref_slots_[GOLDEN_FRAME].gen_id, cur_vis);
                }
            }
        }

        const YV12_BUFFER_CONFIG* show_fb = pc->frame_to_show;
        const int w = pc->Width;
        const int h = pc->Height;
        if (w <= 0 || h <= 0 || !show_fb ||
            !show_fb->y_buffer || !show_fb->u_buffer || !show_fb->v_buffer) {
            const RefSlotState vis_slot{next_gen_id_++, visible_order_++, /*resolved=*/true, false};
            update_vp8_ref_timeline(pc, vis_slot);
            return;
        }

        if (last_w_ != w || last_h_ != h) {
            last_w_ = w;
            last_h_ = h;
            if (info_.width <= 0 || info_.height <= 0) {
                info_.width = w;
                info_.height = h;
            }
        }

        const int32_t cur_order = visible_order_;
        const std::array<RefSlotState, MAX_REF_FRAMES> pre_slots = ref_slots_;

        StagedFrame sf{};
        sf.order = cur_order;
        FrameCompressedIR& ir = sf.ir;
        init_frame_ir_geometry(ir, SourceCodecKind::VP8, w, h);
        ir.b4_luma_eob.assign(static_cast<size_t>(ir.b4_rows) * ir.b4_cols, 0);
        ir.mb_aux_eob_max.assign(static_cast<size_t>(ir.mb16_rows) * ir.mb16_cols, 0);
        ir.mb_uv_intra_hint.assign(static_cast<size_t>(ir.mb16_rows) * ir.mb16_cols, 0xFF);

        ir.decode_idx = static_cast<int>(decode_counter_++);
        ir.pts_idx = static_cast<int>(queued_pts_counter_++);
        ir.poc = static_cast<int32_t>(ir.pts_idx);
        ir.pts = (pkt_pts != AV_NOPTS_VALUE) ? pkt_pts : static_cast<int64_t>(ir.pts_idx);
        ir.packet_bytes = pending_pkt_bytes_;
        pending_pkt_bytes_ = 0;
        ir.is_keyframe = (is_keyframe || ir.decode_idx == 0) ? 1 : 0;

        // Frame-level base QP and UV chroma delta from VP8 dequant tables
        const int base_qindex = std::clamp(pc->base_qindex, 0, MAXQ);
        const uint8_t base_qp = vp8_dequant_ac_to_h264_qp(pc->Y1dequant[base_qindex][1]);
        const uint8_t uv_qp   = vp8_dequant_ac_to_h264_qp(pc->UVdequant[base_qindex][1]);
        ir.base_qp = base_qp;
        ir.chroma_qp_delta = static_cast<int8_t>(std::clamp(int(uv_qp) - int(base_qp), -12, 12));

        // Precompute per-segment H.264-equivalent QP [0..51] (matching vp8_mb_init_dequantizer)
        const MACROBLOCKD& xd = pbi->mb;
        std::array<uint8_t, MAX_MB_SEGMENTS> seg_h264_qp{};
        for (int seg = 0; seg < MAX_MB_SEGMENTS; ++seg) {
            int seg_qindex = base_qindex;
            if (xd.segmentation_enabled) {
                if (xd.mb_segment_abs_delta == SEGMENT_ABSDATA) {
                    seg_qindex = xd.segment_feature_data[MB_LVL_ALT_Q][seg];
                } else {
                    seg_qindex = base_qindex + xd.segment_feature_data[MB_LVL_ALT_Q][seg];
                }
                seg_qindex = std::clamp(seg_qindex, 0, MAXQ);
            }
            seg_h264_qp[seg] = vp8_dequant_ac_to_h264_qp(pc->Y1dequant[seg_qindex][1]);
        }

        // Select current frame's visible MODE_INFO grid (handling EC swap if ever active)
        const MODE_INFO* mi_base = pc->mi;
#if CONFIG_ERROR_CONCEALMENT
        if (pbi->ec_enabled && pc->prev_mi) {
            mi_base = pc->prev_mi;
        }
#endif
        const int mi_stride = pc->mode_info_stride; // pc->mb_cols + 1
        const int valid_mb_r = std::min(pc->mb_rows, ir.mb16_rows);
        const int valid_mb_c = std::min(pc->mb_cols, ir.mb16_cols);
        const bool use_sixtap = (pc->use_bilinear_mc_filter == 0);
        const bool has_hcdt_eobs =
            (pbi->hcdt_luma_eobs != nullptr &&
             pbi->hcdt_mb_aux_eobs != nullptr &&
             pc->mb_rows > 0 && pc->mb_cols > 0 &&
             static_cast<unsigned int>(pc->mb_rows * pc->mb_cols) <= pbi->hcdt_eobs_mb_cap);

        if (valid_mb_r > 0 && valid_mb_c > 0) {
          for (int mr = 0; mr < ir.mb16_rows; ++mr) {
            const int src_mr = std::min(mr, valid_mb_r - 1);
            const MODE_INFO* mi_row = mi_base ? (mi_base + src_mr * mi_stride) : nullptr;
            for (int mc = 0; mc < ir.mb16_cols; ++mc) {
                const int src_mc = std::min(mc, valid_mb_c - 1);
                const size_t mb_dst_idx = static_cast<size_t>(mr) * ir.mb16_cols + mc;
                if (!mi_row) {
                    ir.mb_qps[mb_dst_idx] = base_qp;
                    ir.mb_aux_eob_max[mb_dst_idx] = 16;
                    ir.mb_uv_intra_hint[mb_dst_idx] = 0;
                    for (int sr = 0; sr < 4; ++sr) {
                        const int r4 = mr * 4 + sr;
                        if (r4 >= ir.b4_rows) continue;
                        for (int sc = 0; sc < 4; ++sc) {
                            const int c4 = mc * 4 + sc;
                            if (c4 >= ir.b4_cols) continue;
                            const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                            SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];
                            sb.part_w_px = 16;
                            sb.part_h_px = 16;
                            sb.qp_y = base_qp;
                            sb.flags = SB4_FLAG_IS_INTRA;
                            sb.intra_mode_hint = 0;
                            ir.b4_luma_eob[b4_idx] = 16;
                        }
                    }
                    continue;
                }

                const MODE_INFO& mi = mi_row[src_mc];
                const MB_MODE_INFO& mbmi = mi.mbmi;
                const int seg_id = std::clamp<int>(mbmi.segment_id, 0, MAX_MB_SEGMENTS - 1);
                const uint8_t mb_qp = seg_h264_qp[seg_id];
                ir.mb_qps[mb_dst_idx] = mb_qp;

                const unsigned int src_mb_idx =
                    static_cast<unsigned int>(src_mr * pc->mb_cols + src_mc);
                const uint8_t aux_eob = has_hcdt_eobs
                    ? pbi->hcdt_mb_aux_eobs[src_mb_idx]
                    : static_cast<uint8_t>(mbmi.mb_skip_coeff ? 0 : 16);
                ir.mb_aux_eob_max[mb_dst_idx] = aux_eob;

                const bool is_intra_mb = is_keyframe || (mbmi.ref_frame == INTRA_FRAME);
                ir.mb_uv_intra_hint[mb_dst_idx] = is_intra_mb
                    ? map_vp8_ymode_to_vp9_intra(mbmi.uv_mode)
                    : uint8_t(0xFF);
                const uint8_t base_skip_flag = (mbmi.mb_skip_coeff != 0) ? SB4_FLAG_IS_SKIP : 0;

                if (is_intra_mb) {
                    const bool is_bpred = (mbmi.mode == B_PRED);
                    const uint8_t pw = is_bpred ? 4 : 16;
                    const uint8_t ph = is_bpred ? 4 : 16;
                    const uint8_t mb_hint = is_bpred ? 0 : map_vp8_ymode_to_vp9_intra(mbmi.mode);

                    for (int sr = 0; sr < 4; ++sr) {
                        const int r4 = mr * 4 + sr;
                        if (r4 >= ir.b4_rows) continue;
                        for (int sc = 0; sc < 4; ++sc) {
                            const int c4 = mc * 4 + sc;
                            if (c4 >= ir.b4_cols) continue;
                            const int b = sr * 4 + sc;
                            const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                            SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];
                            const uint8_t luma_eob = has_hcdt_eobs
                                ? pbi->hcdt_luma_eobs[static_cast<size_t>(src_mb_idx) * 16u + b]
                                : static_cast<uint8_t>(mbmi.mb_skip_coeff ? 0 : 16);
                            ir.b4_luma_eob[b4_idx] = luma_eob;

                            uint8_t flags = SB4_FLAG_IS_INTRA | base_skip_flag;
                            if (luma_eob == 0 && aux_eob == 0) {
                                flags |= SB4_FLAG_IS_SKIP;
                            }
                            if (luma_eob <= 1 && aux_eob <= 1) {
                                flags |= SB4_FLAG_DC_ONLY_EOB;
                            }

                            sb.part_w_px = pw;
                            sb.part_h_px = ph;
                            sb.qp_y = mb_qp;
                            sb.flags = flags;
                            sb.intra_mode_hint = is_bpred
                                ? map_vp8_bmode_to_vp9_intra(mi.bmi[b].as_mode)
                                : mb_hint;
                        }
                    }
                } else {
                    // Inter MB (LAST_FRAME, GOLDEN_FRAME, or ALTREF_FRAME)
                    uint8_t pw = 16;
                    uint8_t ph = 16;
                    const bool is_splitmv = (mbmi.mode == SPLITMV);
                    if (is_splitmv) {
                        switch (mbmi.partitioning) {
                            case 0:  pw = 16; ph = 8;  break; // 16x8
                            case 1:  pw = 8;  ph = 16; break; // 8x16
                            case 2:  pw = 8;  ph = 8;  break; // 8x8
                            default: pw = 4;  ph = 4;  break; // 4x4 (partitioning == 3)
                        }
                    }

                    const uint8_t ref_f = (mbmi.ref_frame >= LAST_FRAME && mbmi.ref_frame <= ALTREF_FRAME)
                        ? mbmi.ref_frame
                        : uint8_t(LAST_FRAME);
                    const RefSlotState& slot_st = pre_slots[ref_f];
                    const uint8_t sign_bias = static_cast<uint8_t>(pc->ref_frame_sign_bias[ref_f] != 0);

                    for (int sr = 0; sr < 4; ++sr) {
                        const int r4 = mr * 4 + sr;
                        if (r4 >= ir.b4_rows) continue;
                        for (int sc = 0; sc < 4; ++sc) {
                            const int c4 = mc * 4 + sc;
                            if (c4 >= ir.b4_cols) continue;
                            const int b = sr * 4 + sc;
                            const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                            SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];
                            const uint8_t luma_eob = has_hcdt_eobs
                                ? pbi->hcdt_luma_eobs[static_cast<size_t>(src_mb_idx) * 16u + b]
                                : static_cast<uint8_t>(mbmi.mb_skip_coeff ? 0 : 16);
                            ir.b4_luma_eob[b4_idx] = luma_eob;

                            // Note: libvpx's VP8 decoder (decodemv.c::read_mv / decode_split_mv)
                            // already multiplies 1/4-pel bitstream MV components by 2, storing
                            // MV::col and MV::row directly in 1/8-pel (q8) luma units (reconinter.c >> 3).
                            const MV raw_mv = is_splitmv ? mi.bmi[b].mv.as_mv : mbmi.mv.as_mv;
                            int16_t mv_x_q8 = raw_mv.col;
                            int16_t mv_y_q8 = raw_mv.row;
                            if (mbmi.need_to_clamp_mvs) {
                                clamp_vp8_mv_q8(mv_x_q8, mv_y_q8, src_mc, src_mr, pc->mb_cols, pc->mb_rows);
                            }

                            sb.part_w_px = pw;
                            sb.part_h_px = ph;
                            sb.qp_y = mb_qp;
                            uint8_t flags = base_skip_flag;
                            if (luma_eob == 0 && aux_eob == 0) {
                                flags |= SB4_FLAG_IS_SKIP;
                            }
                            if (luma_eob <= 1 && aux_eob <= 1) {
                                flags |= SB4_FLAG_DC_ONLY_EOB;
                            }
                            const bool has_subpel = (((mv_x_q8 & 7) != 0) || ((mv_y_q8 & 7) != 0));
                            if (has_subpel) {
                                flags |= use_sixtap ? SB4_FLAG_WIENER6_SUBPEL : SB4_FLAG_VP8_BILINEAR;
                            }
                            sb.flags = flags;

                            if (slot_st.resolved) {
                                apply_resolved_inter_ref(
                                    ir, b4_idx, cur_order, slot_st.order,
                                    mv_x_q8, mv_y_q8, ref_f, sign_bias, sf.any_bwd);
                            } else {
                                sf.deferred_refs.push_back(DeferredSubBlockRef{
                                    b4_idx, slot_st.gen_id, mv_x_q8, mv_y_q8, ref_f, sign_bias});
                            }
                        }
                    }
                }
            }
          }
        }

        ir.slice_type = ir.is_keyframe ? 0 : (sf.any_bwd ? 2 : 1);

        copy_yuv420_to_frame_ir(
            ir,
            show_fb->y_buffer, show_fb->y_stride,
            show_fb->u_buffer, show_fb->uv_stride,
            show_fb->v_buffer, show_fb->uv_stride,
            8);

        const RefSlotState vis_slot{next_gen_id_++, cur_order, /*resolved=*/true, false};
        update_vp8_ref_timeline(pc, vis_slot);
        ++visible_order_;

        staged_queue_.push_back(std::move(sf));
    }

    // Normalizes frame-level mean_mv_mag_q8 and mv_temporal_accel by per-block b4_ref_dist_l0
    // so multi-frame GOLDEN_FRAME / ALTREF_FRAME references are measured as 1-frame velocities.
    void recompute_normalized_temporal_motion_stats(FrameCompressedIR& out) {
        const int valid_b4_c = std::clamp((out.width + 3) / 4, 1, out.b4_cols);
        const int valid_b4_r = std::clamp((out.height + 3) / 4, 1, out.b4_rows);
        const size_t total_b4 = static_cast<size_t>(out.b4_rows) * out.b4_cols;
        const bool have_prev = (prev_velx_q8_.size() == total_b4 &&
                                prev_vely_q8_.size() == total_b4 &&
                                !out.is_keyframe);
        prev_velx_q8_.resize(total_b4, 0.0f);
        prev_vely_q8_.resize(total_b4, 0.0f);

        int inter_cnt = 0;
        double sum_vel_mag = 0.0;
        double sum_vel_accel = 0.0;

        for (int r = 0; r < valid_b4_r; ++r) {
            for (int c = 0; c < valid_b4_c; ++c) {
                const size_t idx = static_cast<size_t>(r) * out.b4_cols + c;
                const SubBlock4x4Meta& sb = out.blocks_4x4[idx];
                if (sb.flags & SB4_FLAG_IS_INTRA) {
                    prev_velx_q8_[idx] = 0.0f;
                    prev_vely_q8_[idx] = 0.0f;
                    continue;
                }
                ++inter_cnt;
                double vx = static_cast<double>(sb.mv_x_q8);
                double vy = static_cast<double>(sb.mv_y_q8);
                if (idx < out.b4_ref_dist_l0.size()) {
                    const int d0 = static_cast<int>(out.b4_ref_dist_l0[idx]);
                    if (d0 != 0 && d0 != 1) {
                        const double inv_d0 = 1.0 / static_cast<double>(d0);
                        vx *= inv_d0;
                        vy *= inv_d0;
                    }
                }
                sum_vel_mag += std::sqrt(vx * vx + vy * vy);
                if (have_prev) {
                    const double dx = vx - static_cast<double>(prev_velx_q8_[idx]);
                    const double dy = vy - static_cast<double>(prev_vely_q8_[idx]);
                    sum_vel_accel += std::sqrt(dx * dx + dy * dy);
                }
                prev_velx_q8_[idx] = static_cast<float>(vx);
                prev_vely_q8_[idx] = static_cast<float>(vy);
            }
        }

        out.mean_mv_mag_q8 = (inter_cnt > 0)
            ? static_cast<float>(sum_vel_mag / inter_cnt) : 0.0f;
        out.mv_temporal_accel = (inter_cnt > 0 && have_prev)
            ? static_cast<float>(sum_vel_accel / inter_cnt) : 0.0f;
    }

    AVFormatContext* fmt_ctx_ = nullptr;
    AVPacket* pkt_ = nullptr;
    vpx_codec_ctx_t codec_ctx_{};
    bool codec_initialized_ = false;
    int video_stream_idx_ = -1;
    bool eof_reached_ = false;
    uint32_t decode_counter_ = 0;
    uint32_t queued_pts_counter_ = 0;
    uint32_t output_pts_counter_ = 0;
    int32_t visible_order_ = 0;
    uint32_t pending_pkt_bytes_ = 0;
    uint64_t next_gen_id_ = 1;
    int last_w_ = 0;
    int last_h_ = 0;

    std::array<RefSlotState, MAX_REF_FRAMES> ref_slots_{};

    VideoStreamInfo info_{};
    std::deque<StagedFrame> staged_queue_;
    std::deque<FrameCompressedIR> ready_queue_;
    std::vector<int16_t> prev_mvx_;
    std::vector<int16_t> prev_mvy_;
    std::vector<float> prev_velx_q8_;
    std::vector<float> prev_vely_q8_;
};

} // namespace

std::unique_ptr<ISourceCodecFrontend> create_vp8_frontend() {
    return std::make_unique<LibvpxVp8Frontend>();
}

} // namespace hcdt
