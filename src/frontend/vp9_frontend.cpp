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
#include "vpx_dsp/bitreader_buffer.h"
#include "vp9/common/vp9_common_data.h"
#include "vp9/common/vp9_quant_common.h"
#include "vp9/common/vp9_seg_common.h"
#include "vp9/decoder/vp9_decodeframe.h"
#include "vp9/vp9_dx_iface.h"

namespace hcdt {
namespace {

struct SubFrameSlice {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

struct Vp9SubframeHeaderInfo {
    bool valid = false;
    bool show_existing_frame = false;
    int existing_slot = 0;               // [0..7] when show_existing_frame == true
    bool is_keyframe = false;
    bool is_intra_only = false;
    bool show_frame = true;
    uint8_t refresh_mask = 0;            // 8-bit DPB reference slot refresh mask
    int active_ref_slot[3] = {0, 0, 0};  // [0..7] for LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME
};

struct CachedVp9SlotMeta {
    bool valid = false;
    int b4_cols = 0;
    int b4_rows = 0;
    int mb16_cols = 0;
    int mb16_rows = 0;
    uint8_t base_qp = 26;
    int8_t chroma_qp_delta = 0;
    uint8_t slice_type = 1;
    std::vector<SubBlock4x4Meta> blocks_4x4;
    std::vector<int8_t> b4_ref_dist_l0;
    std::vector<int8_t> b4_ref_dist_l1;
    std::vector<uint8_t> mb_qps;
};

// Normative VP9 superframe splitter (matching vp9_dx_iface.c::decoder_decode +
// vp9_decoder.c::vp9_parse_superframe_index) so each raw sub-frame (including
// packed invisible AltRef + visible frames) is decoded and inspected individually.
int split_vp9_superframe(const uint8_t* data, size_t data_sz, SubFrameSlice out_slices[8]) {
    if (!data || data_sz == 0) return 0;

    uint32_t frame_sizes[8] = {};
    int frame_count = 0;
    const vpx_codec_err_t res = vp9_parse_superframe_index(
        data, data_sz, frame_sizes, &frame_count, nullptr, nullptr);
    if (res != VPX_CODEC_OK) {
        return 0;
    }

    if (frame_count > 0) {
        size_t offset = 0;
        int valid_cnt = 0;
        for (int i = 0; i < frame_count && i < 8; ++i) {
            const size_t fsz = static_cast<size_t>(frame_sizes[i]);
            if (fsz == 0 || offset + fsz > data_sz) {
                return 0;
            }
            out_slices[valid_cnt++] = SubFrameSlice{data + offset, fsz};
            offset += fsz;
        }
        return valid_cnt;
    }

    out_slices[0] = SubFrameSlice{data, data_sz};
    return 1;
}

bool skip_vp9_colorspace_sampling(BITSTREAM_PROFILE profile, vpx_read_bit_buffer* rb) {
    if (profile >= PROFILE_2) {
        (void)vpx_rb_read_bit(rb);
    }
    const int color_space = vpx_rb_read_literal(rb, 3);
    if (color_space != VPX_CS_SRGB) {
        (void)vpx_rb_read_bit(rb);
        if (profile == PROFILE_1 || profile == PROFILE_3) {
            (void)vpx_rb_read_literal(rb, 3);
        }
    } else {
        if (profile == PROFILE_1 || profile == PROFILE_3) {
            (void)vpx_rb_read_bit(rb);
        } else {
            return false;
        }
    }
    return true;
}

// Peeks the normative VP9 uncompressed header before vpx_codec_decode() runs
// swap_frame_buffers() (which resets cm->frame_refs[0..2].idx and overwrites
// cm->ref_frame_map), capturing the exact show_existing_frame slot [0..7],
// refresh_frame_flags mask, and active reference slots [0..7] for LAST/GOLDEN/ALTREF.
bool peek_vp9_uncompressed_header(const uint8_t* data, size_t data_sz, Vp9SubframeHeaderInfo& out) {
    out = Vp9SubframeHeaderInfo{};
    if (!data || data_sz < 1) return false;

    vpx_read_bit_buffer rb{data, data + data_sz, 0, nullptr, nullptr};
    const int frame_marker = vpx_rb_read_literal(&rb, 2);
    if (frame_marker != VP9_FRAME_MARKER) return false;

    const BITSTREAM_PROFILE profile = vp9_read_profile(&rb);
    if (profile >= MAX_PROFILES) return false;

    if (vpx_rb_read_bit(&rb) != 0) {
        out.valid = true;
        out.show_existing_frame = true;
        out.existing_slot = vpx_rb_read_literal(&rb, 3) & 7;
        out.show_frame = true;
        out.refresh_mask = 0;
        return true;
    }

    if (data_sz < 3) return false;

    const int frame_type = vpx_rb_read_bit(&rb);
    out.show_frame = (vpx_rb_read_bit(&rb) != 0);
    const int error_resilient = vpx_rb_read_bit(&rb);

    if (frame_type == KEY_FRAME) {
        if (!vp9_read_sync_code(&rb)) return false;
        out.valid = true;
        out.is_keyframe = true;
        out.refresh_mask = 0xFFu;
        return true;
    }

    out.is_intra_only = out.show_frame ? false : (vpx_rb_read_bit(&rb) != 0);
    if (!error_resilient) {
        (void)vpx_rb_read_literal(&rb, 2); // reset_frame_context
    }

    if (out.is_intra_only) {
        if (!vp9_read_sync_code(&rb)) return false;
        if (profile > PROFILE_0) {
            if (!skip_vp9_colorspace_sampling(profile, &rb)) return false;
        }
        out.refresh_mask = static_cast<uint8_t>(vpx_rb_read_literal(&rb, 8) & 0xFF);
        out.valid = true;
        return true;
    }

    out.refresh_mask = static_cast<uint8_t>(vpx_rb_read_literal(&rb, 8) & 0xFF);
    for (int i = 0; i < 3; ++i) {
        out.active_ref_slot[i] = vpx_rb_read_literal(&rb, 3) & 7;
        (void)vpx_rb_read_bit(&rb); // ref_frame_sign_bias
    }
    out.valid = true;
    return true;
}

class LibvpxVp9Frontend final : public ISourceCodecFrontend {
public:
    LibvpxVp9Frontend() = default;
    ~LibvpxVp9Frontend() override { close(); }

    bool open(const std::string& input_path) override {
        close();

        if (avformat_open_input(&fmt_ctx_, input_path.c_str(), nullptr, nullptr) < 0) {
            std::cerr << "[LibvpxVp9Frontend] Failed to open input: " << input_path << "\n";
            return false;
        }
        if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
            std::cerr << "[LibvpxVp9Frontend] Failed to find stream info: " << input_path << "\n";
            close();
            return false;
        }

        video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (video_stream_idx_ < 0) {
            std::cerr << "[LibvpxVp9Frontend] No video stream in: " << input_path << "\n";
            close();
            return false;
        }

        AVStream* st = fmt_ctx_->streams[video_stream_idx_];
        if (st->codecpar->codec_id != AV_CODEC_ID_VP9) {
            std::cerr << "[LibvpxVp9Frontend] Expected VP9 stream, got codec_id="
                      << int(st->codecpar->codec_id) << "\n";
            close();
            return false;
        }

        vpx_codec_dec_cfg_t dec_cfg{};
        dec_cfg.threads = 1; // Deterministic single-instance pbi state inspection
        dec_cfg.w = 0;
        dec_cfg.h = 0;

        if (vpx_codec_dec_init(&codec_ctx_, vpx_codec_vp9_dx(), &dec_cfg, 0) != VPX_CODEC_OK) {
            std::cerr << "[LibvpxVp9Frontend] vpx_codec_dec_init(vpx_codec_vp9_dx) failed.\n";
            close();
            return false;
        }
        codec_initialized_ = true;

        pkt_ = av_packet_alloc();
        if (!pkt_) {
            close();
            return false;
        }

        info_.codec = SourceCodecKind::VP9;
        info_.codec_name = "vp9(libvpx)";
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

        ref_slot_order_.fill(0);
        slot_meta_.fill(nullptr);

        if (info_.width <= 0 || info_.height <= 0) {
            pump_until_ready_or_eof(1);
            if (!ready_queue_.empty()) {
                info_.width = ready_queue_.front().width;
                info_.height = ready_queue_.front().height;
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
        out_frame.pts_idx = static_cast<int>(output_pts_counter_++);
        out_frame.poc = static_cast<int32_t>(out_frame.pts_idx);
        finalize_frame_ir_metadata(out_frame, prev_mvx_, prev_mvy_);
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
        pkt_queue_.clear();
        ready_queue_.clear();
        prev_mvx_.clear();
        prev_mvy_.clear();
        ref_slot_order_.fill(0);
        slot_meta_.fill(nullptr);
        info_ = VideoStreamInfo{};
    }

private:
    static constexpr size_t kLookaheadPackets = 24;

    struct QueuedPacket {
        std::vector<uint8_t> data;
        int64_t pts = AV_NOPTS_VALUE;
    };

    void fill_packet_lookahead() {
        while (!eof_reached_ && pkt_queue_.size() < kLookaheadPackets) {
            const int ret = av_read_frame(fmt_ctx_, pkt_);
            if (ret < 0) {
                eof_reached_ = true;
                break;
            }
            if (pkt_->stream_index != video_stream_idx_ || !pkt_->data || pkt_->size <= 0) {
                av_packet_unref(pkt_);
                continue;
            }

            QueuedPacket qp;
            qp.data.assign(pkt_->data, pkt_->data + pkt_->size);
            qp.pts = (pkt_->pts != AV_NOPTS_VALUE) ? pkt_->pts : pkt_->dts;
            pkt_queue_.push_back(std::move(qp));
            av_packet_unref(pkt_);
        }
    }

    // Resolves the exact future presentation order of an invisible AltRef sub-frame
    // by scanning ahead for the matching show_existing_frame(slot) or overlay refresh.
    int32_t estimate_invisible_target_order(
        uint8_t refresh_mask,
        const SubFrameSlice* cur_slices,
        int cur_slice_idx,
        int cur_slice_count) const {

        if (refresh_mask == 0) {
            return visible_order_ + 1;
        }

        int32_t future_vis = 0;
        auto inspect_slice = [&](const SubFrameSlice& sl, int32_t& out_order) -> int {
            Vp9SubframeHeaderInfo fh{};
            if (!peek_vp9_uncompressed_header(sl.data, sl.size, fh) || !fh.valid) {
                return -1;
            }
            if (fh.is_keyframe) {
                return -1;
            }
            if (fh.show_existing_frame && ((refresh_mask & (1u << fh.existing_slot)) != 0)) {
                out_order = visible_order_ + future_vis;
                return 1;
            }
            if (!fh.show_existing_frame && fh.show_frame && ((fh.refresh_mask & refresh_mask) != 0)) {
                out_order = visible_order_ + future_vis;
                return 1;
            }
            if (fh.show_frame) {
                ++future_vis;
            }
            return 0;
        };

        int32_t resolved_order = 0;
        for (int i = cur_slice_idx + 1; i < cur_slice_count; ++i) {
            const int st = inspect_slice(cur_slices[i], resolved_order);
            if (st == 1) return resolved_order;
            if (st < 0) return visible_order_ + std::max<int32_t>(1, future_vis);
        }

        for (const QueuedPacket& qp : pkt_queue_) {
            SubFrameSlice slices[8];
            const int n = split_vp9_superframe(qp.data.data(), qp.data.size(), slices);
            for (int i = 0; i < n; ++i) {
                const int st = inspect_slice(slices[i], resolved_order);
                if (st == 1) return resolved_order;
                if (st < 0) return visible_order_ + std::max<int32_t>(1, future_vis);
            }
        }

        return visible_order_ + std::max<int32_t>(1, future_vis);
    }

    void pump_until_ready_or_eof(size_t min_ready) {
        while (ready_queue_.size() < min_ready) {
            fill_packet_lookahead();
            if (pkt_queue_.empty()) {
                break;
            }

            QueuedPacket cur_pkt = std::move(pkt_queue_.front());
            pkt_queue_.pop_front();
            fill_packet_lookahead();

            pending_pkt_bytes_ += static_cast<uint32_t>(cur_pkt.data.size());

            SubFrameSlice slices[8];
            const int slice_count = split_vp9_superframe(cur_pkt.data.data(), cur_pkt.data.size(), slices);
            if (slice_count <= 0) {
                continue;
            }

            for (int i = 0; i < slice_count; ++i) {
                decode_one_subframe(slices, i, slice_count, cur_pkt.pts);
            }
        }
    }

    void decode_one_subframe(
        const SubFrameSlice* slices,
        int slice_idx,
        int slice_count,
        int64_t pkt_pts) {

        const SubFrameSlice& sf = slices[slice_idx];
        if (!sf.data || sf.size == 0) return;

        Vp9SubframeHeaderInfo hdr{};
        peek_vp9_uncompressed_header(sf.data, sf.size, hdr);
        const std::array<int32_t, 8> pre_ref_order = ref_slot_order_;

        const vpx_codec_err_t dret = vpx_codec_decode(
            &codec_ctx_, sf.data, static_cast<unsigned int>(sf.size), nullptr, 0);
        if (dret != VPX_CODEC_OK) {
            return;
        }

        auto* alg_priv = reinterpret_cast<vpx_codec_alg_priv_t*>(codec_ctx_.priv);
        if (!alg_priv || !alg_priv->pbi) {
            return;
        }
        VP9Decoder* pbi = alg_priv->pbi;
        VP9_COMMON* cm = &pbi->common;

        vpx_codec_iter_t iter = nullptr;
        vpx_image_t* img = (cm->show_frame != 0) ? vpx_codec_get_frame(&codec_ctx_, &iter) : nullptr;

        if (cm->show_existing_frame != 0) {
            if (!img) return;
            const int w = static_cast<int>(img->d_w);
            const int h = static_cast<int>(img->d_h);
            if (w <= 0 || h <= 0 || !img->planes[0] || !img->planes[1] || !img->planes[2]) {
                return;
            }

            FrameCompressedIR ir{};
            init_frame_ir_geometry(ir, SourceCodecKind::VP9, w, h);
            ir.decode_idx = static_cast<int>(decode_counter_++);
            ir.pts_idx = static_cast<int>(queued_pts_counter_++);
            ir.poc = static_cast<int32_t>(ir.pts_idx);
            ir.pts = (pkt_pts != AV_NOPTS_VALUE) ? pkt_pts : static_cast<int64_t>(ir.pts_idx);
            ir.packet_bytes = pending_pkt_bytes_;
            pending_pkt_bytes_ = 0;
            ir.is_keyframe = (ir.decode_idx == 0) ? 1 : 0;

            const int bit_depth = (img->fmt & VPX_IMG_FMT_HIGHBITDEPTH)
                ? static_cast<int>(img->bit_depth)
                : 8;
            copy_yuv420_to_frame_ir(
                ir,
                img->planes[0], img->stride[0],
                img->planes[1], img->stride[1],
                img->planes[2], img->stride[2],
                bit_depth);

            const int slot = std::clamp(hdr.existing_slot, 0, 7);
            const auto& cached_ptr = slot_meta_[slot];
            if (cached_ptr && cached_ptr->valid &&
                cached_ptr->b4_cols == ir.b4_cols &&
                cached_ptr->b4_rows == ir.b4_rows &&
                cached_ptr->mb16_cols == ir.mb16_cols &&
                cached_ptr->mb16_rows == ir.mb16_rows &&
                cached_ptr->blocks_4x4.size() == ir.blocks_4x4.size() &&
                cached_ptr->b4_ref_dist_l0.size() == ir.b4_ref_dist_l0.size() &&
                cached_ptr->b4_ref_dist_l1.size() == ir.b4_ref_dist_l1.size() &&
                cached_ptr->mb_qps.size() == ir.mb_qps.size()) {
                ir.blocks_4x4 = cached_ptr->blocks_4x4;
                ir.b4_ref_dist_l0 = cached_ptr->b4_ref_dist_l0;
                ir.b4_ref_dist_l1 = cached_ptr->b4_ref_dist_l1;
                ir.mb_qps = cached_ptr->mb_qps;
                ir.base_qp = cached_ptr->base_qp;
                ir.chroma_qp_delta = cached_ptr->chroma_qp_delta;
                ir.slice_type = ir.is_keyframe ? 0 : ((cached_ptr->slice_type == 0) ? 1 : cached_ptr->slice_type);
            } else {
                const uint8_t fallback_qp = av1_qindex_to_h264_qp(
                    static_cast<uint8_t>(std::clamp(cm->base_qindex, 0, 255)));
                ir.base_qp = fallback_qp;
                ir.slice_type = ir.is_keyframe ? 0 : 1;
                std::fill(ir.mb_qps.begin(), ir.mb_qps.end(), fallback_qp);
                for (SubBlock4x4Meta& sb : ir.blocks_4x4) {
                    sb.part_w_px = 16;
                    sb.part_h_px = 16;
                    sb.qp_y = fallback_qp;
                    sb.flags = SB4_FLAG_IS_SKIP | SB4_FLAG_HAS_L0;
                }
                std::fill(ir.b4_ref_dist_l0.begin(), ir.b4_ref_dist_l0.end(), int8_t(1));
            }

            ++visible_order_;
            ready_queue_.push_back(std::move(ir));
            return;
        }

        // Actual decoded VP9 frame (visible intra/inter OR invisible AltRef)
        const int w = (img != nullptr) ? static_cast<int>(img->d_w) : cm->width;
        const int h = (img != nullptr) ? static_cast<int>(img->d_h) : cm->height;
        if (w <= 0 || h <= 0) return;

        const bool is_intra_frame = (cm->frame_type == KEY_FRAME) || (cm->intra_only != 0);
        const uint8_t refresh_mask = (cm->frame_type == KEY_FRAME)
            ? uint8_t(0xFFu)
            : static_cast<uint8_t>(pbi->refresh_frame_flags & 0xFF);

        int32_t cur_order = visible_order_;
        if (cm->show_frame == 0) {
            cur_order = estimate_invisible_target_order(refresh_mask, slices, slice_idx, slice_count);
        } else if (cm->frame_type == KEY_FRAME) {
            visible_order_ = 0;
            cur_order = 0;
        }

        FrameCompressedIR ir{};
        init_frame_ir_geometry(ir, SourceCodecKind::VP9, w, h);

        const int base_qindex = std::clamp(cm->base_qindex, 0, 255);
        const uint8_t base_qp = av1_qindex_to_h264_qp(static_cast<uint8_t>(base_qindex));
        ir.base_qp = base_qp;

        const int uv_delta_q = (cm->uv_dc_delta_q + cm->uv_ac_delta_q) / 2;
        const int uv_qindex = std::clamp(base_qindex + uv_delta_q, 0, 255);
        const int uv_qp = av1_qindex_to_h264_qp(static_cast<uint8_t>(uv_qindex));
        ir.chroma_qp_delta = static_cast<int8_t>(std::clamp(uv_qp - int(base_qp), -12, 12));

        const int valid_b4_r = std::clamp((h + 3) / 4, 1, ir.b4_rows);
        const int valid_b4_c = std::clamp((w + 3) / 4, 1, ir.b4_cols);

        int any_comp_bwd_int = (cm->reference_mode != SINGLE_REFERENCE) ? 1 : 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_comp_bwd_int) if(valid_b4_r >= 128)
#endif
        for (int r4 = 0; r4 < valid_b4_r; ++r4) {
            const int mi_r = r4 >> 1;
            const int sub_r = r4 & 1;
            for (int c4 = 0; c4 < valid_b4_c; ++c4) {
                const int mi_c = c4 >> 1;
                const int sub_c = c4 & 1;
                const int sub_idx = (sub_r << 1) | sub_c;
                const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];

                const MODE_INFO* mi =
                    (cm->mi_grid_visible && mi_r < cm->mi_rows && mi_c < cm->mi_cols)
                        ? cm->mi_grid_visible[mi_r * cm->mi_stride + mi_c]
                        : nullptr;

                if (!mi) {
                    sb.part_w_px = 16;
                    sb.part_h_px = 16;
                    sb.qp_y = base_qp;
                    sb.flags = SB4_FLAG_IS_INTRA;
                    sb.intra_mode_hint = 0;
                    continue;
                }

                const BLOCK_SIZE sb_type = static_cast<BLOCK_SIZE>(
                    std::clamp<int>(int(mi->sb_type), int(BLOCK_4X4), int(BLOCK_64X64)));
                sb.part_w_px = static_cast<uint8_t>(num_4x4_blocks_wide_lookup[sb_type] * 4);
                sb.part_h_px = static_cast<uint8_t>(num_4x4_blocks_high_lookup[sb_type] * 4);

                const int seg_qindex = std::clamp(
                    vp9_get_qindex(&cm->seg, mi->segment_id, base_qindex), 0, 255);
                sb.qp_y = av1_qindex_to_h264_qp(static_cast<uint8_t>(seg_qindex));

                const bool blk_intra = is_intra_frame || !is_inter_block(mi);
                uint8_t flags = 0;
                if (mi->skip != 0) {
                    flags |= SB4_FLAG_IS_SKIP;
                }

                if (blk_intra) {
                    flags |= SB4_FLAG_IS_INTRA;
                    const PREDICTION_MODE y_mode =
                        (sb_type < BLOCK_8X8) ? mi->bmi[sub_idx].as_mode : mi->mode;
                    sb.intra_mode_hint = (y_mode >= DC_PRED && y_mode <= TM_PRED)
                        ? static_cast<uint8_t>(y_mode)
                        : 0;
                    sb.flags = flags;
                } else {
                    if (mi->interp_filter == EIGHTTAP || mi->interp_filter == EIGHTTAP_SHARP) {
                        flags |= SB4_FLAG_WIENER6_SUBPEL;
                    }

                    const int_mv mv0 = (sb_type < BLOCK_8X8) ? mi->bmi[sub_idx].as_mv[0] : mi->mv[0];
                    const int_mv mv1 = (sb_type < BLOCK_8X8) ? mi->bmi[sub_idx].as_mv[1] : mi->mv[1];

                    if (mi->ref_frame[0] > INTRA_FRAME && mi->ref_frame[0] <= ALTREF_FRAME) {
                        flags |= SB4_FLAG_HAS_L0;
                        sb.mv_x_q8 = mv0.as_mv.col;
                        sb.mv_y_q8 = mv0.as_mv.row;

                        const int ref_idx0 = int(mi->ref_frame[0]) - int(LAST_FRAME);
                        const int slot0 = hdr.valid ? hdr.active_ref_slot[ref_idx0] : 0;
                        int dist0 = std::clamp<int>(cur_order - pre_ref_order[slot0], -127, 127);
                        if (dist0 == 0) {
                            dist0 = (mi->ref_frame[0] == ALTREF_FRAME) ? -1 : 1;
                        }
                        if (dist0 < 0) any_comp_bwd_int |= 1;
                        ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(dist0);
                    }

                    if (mi->ref_frame[1] > INTRA_FRAME && mi->ref_frame[1] <= ALTREF_FRAME) {
                        flags |= SB4_FLAG_HAS_L1;
                        any_comp_bwd_int |= 1;
                        sb.bwd_mv_x_q8 = mv1.as_mv.col;
                        sb.bwd_mv_y_q8 = mv1.as_mv.row;

                        const int ref_idx1 = int(mi->ref_frame[1]) - int(LAST_FRAME);
                        const int slot1 = hdr.valid ? hdr.active_ref_slot[ref_idx1] : 0;
                        int dist1 = std::clamp<int>(cur_order - pre_ref_order[slot1], -127, 127);
                        if (dist1 == 0) {
                            dist1 = (mi->ref_frame[1] == ALTREF_FRAME) ? -1 : 1;
                        }
                        ir.b4_ref_dist_l1[b4_idx] = static_cast<int8_t>(dist1);

                        if (!(flags & SB4_FLAG_HAS_L0)) {
                            const int sgn = (dist1 < 0) ? -1 : 1;
                            sb.mv_x_q8 = static_cast<int16_t>(
                                std::clamp<int>(sgn * int(mv1.as_mv.col), -32767, 32767));
                            sb.mv_y_q8 = static_cast<int16_t>(
                                std::clamp<int>(sgn * int(mv1.as_mv.row), -32767, 32767));
                            ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(
                                std::clamp(std::abs(dist1), 1, 127));
                        }
                    }

                    sb.flags = flags;
                }
            }
        }

        const bool any_compound_or_bwd = (any_comp_bwd_int != 0);

        const int valid_mb_r = std::clamp((h + 15) / 16, 1, ir.mb16_rows);
        const int valid_mb_c = std::clamp((w + 15) / 16, 1, ir.mb16_cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(valid_mb_r >= 64)
#endif
        for (int mr = 0; mr < valid_mb_r; ++mr) {
            for (int mc = 0; mc < valid_mb_c; ++mc) {
                int sum_q = 0;
                int cnt_q = 0;
                for (int dy = 0; dy < 4 && (mr * 4 + dy) < valid_b4_r; ++dy) {
                    for (int dx = 0; dx < 4 && (mc * 4 + dx) < valid_b4_c; ++dx) {
                        sum_q += ir.blocks_4x4[static_cast<size_t>(mr * 4 + dy) * ir.b4_cols + (mc * 4 + dx)].qp_y;
                        ++cnt_q;
                    }
                }
                ir.mb_qps[static_cast<size_t>(mr) * ir.mb16_cols + mc] =
                    static_cast<uint8_t>(std::clamp((sum_q + (cnt_q >> 1)) / std::max(1, cnt_q), 0, 51));
            }
        }

        const uint8_t frame_slice_type = is_intra_frame ? 0 : (any_compound_or_bwd ? 2 : 1);
        ir.slice_type = frame_slice_type;

        const bool will_emit_visible =
            (cm->show_frame != 0 && img != nullptr &&
             img->planes[0] && img->planes[1] && img->planes[2]);

        // Cache compressed-domain metadata & reference order into every refreshed DPB slot [0..7]
        // Share a single immutable CachedVp9SlotMeta across all refreshed slots (zero multi-slot copies!)
        if (refresh_mask != 0) {
            auto shared_meta = std::make_shared<CachedVp9SlotMeta>();
            shared_meta->valid = true;
            shared_meta->b4_cols = ir.b4_cols;
            shared_meta->b4_rows = ir.b4_rows;
            shared_meta->mb16_cols = ir.mb16_cols;
            shared_meta->mb16_rows = ir.mb16_rows;
            shared_meta->base_qp = ir.base_qp;
            shared_meta->chroma_qp_delta = ir.chroma_qp_delta;
            shared_meta->slice_type = frame_slice_type;
            if (!will_emit_visible) {
                shared_meta->blocks_4x4 = std::move(ir.blocks_4x4);
                shared_meta->b4_ref_dist_l0 = std::move(ir.b4_ref_dist_l0);
                shared_meta->b4_ref_dist_l1 = std::move(ir.b4_ref_dist_l1);
                shared_meta->mb_qps = std::move(ir.mb_qps);
            } else {
                shared_meta->blocks_4x4 = ir.blocks_4x4;
                shared_meta->b4_ref_dist_l0 = ir.b4_ref_dist_l0;
                shared_meta->b4_ref_dist_l1 = ir.b4_ref_dist_l1;
                shared_meta->mb_qps = ir.mb_qps;
            }
            std::shared_ptr<const CachedVp9SlotMeta> const_meta = std::move(shared_meta);
            for (int s = 0; s < 8; ++s) {
                if ((refresh_mask & (1u << s)) != 0) {
                    ref_slot_order_[s] = cur_order;
                    slot_meta_[s] = const_meta;
                }
            }
        }

        if (will_emit_visible) {
            ir.decode_idx = static_cast<int>(decode_counter_++);
            ir.pts_idx = static_cast<int>(queued_pts_counter_++);
            ir.poc = static_cast<int32_t>(ir.pts_idx);
            ir.pts = (pkt_pts != AV_NOPTS_VALUE) ? pkt_pts : static_cast<int64_t>(ir.pts_idx);
            ir.packet_bytes = pending_pkt_bytes_;
            pending_pkt_bytes_ = 0;
            ir.is_keyframe = (is_intra_frame || ir.decode_idx == 0) ? 1 : 0;
            if (ir.is_keyframe) {
                ir.slice_type = 0;
            }

            const int bit_depth = (img->fmt & VPX_IMG_FMT_HIGHBITDEPTH)
                ? static_cast<int>(img->bit_depth)
                : 8;
            copy_yuv420_to_frame_ir(
                ir,
                img->planes[0], img->stride[0],
                img->planes[1], img->stride[1],
                img->planes[2], img->stride[2],
                bit_depth);

            ++visible_order_;
            ready_queue_.push_back(std::move(ir));
        }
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

    std::array<int32_t, 8> ref_slot_order_{};
    std::array<std::shared_ptr<const CachedVp9SlotMeta>, 8> slot_meta_{};

    VideoStreamInfo info_{};
    std::deque<QueuedPacket> pkt_queue_;
    std::deque<FrameCompressedIR> ready_queue_;
    std::vector<int16_t> prev_mvx_;
    std::vector<int16_t> prev_mvy_;
};

} // namespace

std::unique_ptr<ISourceCodecFrontend> create_vp9_frontend() {
    return std::make_unique<LibvpxVp9Frontend>();
}

} // namespace hcdt
