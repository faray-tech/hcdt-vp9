#include "hcdt/codec_frontend.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <deque>
#include <iostream>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include "vp9/common/vp9_quant_common.h"
}

#include "codec_api.h"
#include "codec_app_def.h"
#include "dec_frame.h"
#include "decoder.h"
#include "decoder_context.h"
#include "decoder_core.h"
#include "ls_defines.h"
#include "memory_align.h"
#include "picture.h"
#include "wels_common_basis.h"
#include "wels_common_defs.h"

namespace hcdt {

uint8_t av1_qindex_to_h264_qp(uint8_t qindex) {
    static const std::array<uint8_t, 256> kLut = []() {
        std::array<uint8_t, 256> lut{};
        for (int q = 0; q < 256; ++q) {
            const double vp9_q = static_cast<double>(vp9_ac_quant(q, 0, VPX_BITS_8));
            int best_qp = 0;
            double best_diff = 1e30;
            for (int qp = 0; qp <= 51; ++qp) {
                const double h264_qstep_x4 = 2.5 * std::pow(2.0, (qp - 4.0) / 6.0);
                const double diff = std::abs(vp9_q - h264_qstep_x4);
                if (diff < best_diff) {
                    best_diff = diff;
                    best_qp = qp;
                }
            }
            lut[static_cast<size_t>(q)] = static_cast<uint8_t>(best_qp);
        }
        return lut;
    }();
    return kLut[qindex];
}

void init_frame_ir_geometry(FrameCompressedIR& out, SourceCodecKind codec, int valid_w, int valid_h) {
    out.codec = codec;
    out.width = valid_w;
    out.height = valid_h;
    out.sb_cols = (valid_w + 63) / 64;
    out.sb_rows = (valid_h + 63) / 64;
    out.b4_cols = out.sb_cols * 16;
    out.b4_rows = out.sb_rows * 16;
    out.mb16_cols = out.sb_cols * 4;
    out.mb16_rows = out.sb_rows * 4;
    out.y_stride = out.sb_cols * 64;
    out.uv_stride = out.sb_cols * 32;

    const int pad_y_h = out.sb_rows * 64;
    const int pad_uv_h = out.sb_rows * 32;
    out.y_plane.resize(static_cast<size_t>(out.y_stride) * pad_y_h);
    out.u_plane.resize(static_cast<size_t>(out.uv_stride) * pad_uv_h);
    out.v_plane.resize(static_cast<size_t>(out.uv_stride) * pad_uv_h);

    const size_t total_b4 = static_cast<size_t>(out.b4_rows) * out.b4_cols;
    out.blocks_4x4.assign(total_b4, SubBlock4x4Meta{});
    out.b4_ref_dist_l0.assign(total_b4, 0);
    out.b4_ref_dist_l1.assign(total_b4, 0);
    out.mb_qps.assign(static_cast<size_t>(out.mb16_rows) * out.mb16_cols, 26);
    out.b4_luma_eob.clear();
    out.mb_aux_eob_max.clear();
    out.mb_uv_intra_hint.clear();
}

namespace {

void copy_plane_edge_pad_impl(
    const uint8_t* src, int src_stride_bytes,
    int valid_w, int valid_h,
    uint8_t* dst, int dst_stride, int pad_w, int pad_h,
    int bit_depth) {

    const int clamp_w = std::min(valid_w, pad_w);
    const int clamp_h = std::min(valid_h, pad_h);
    if (clamp_w <= 0 || clamp_h <= 0) return;

    if (bit_depth <= 8) {
        for (int y = 0; y < clamp_h; ++y) {
            const uint8_t* srow = src + static_cast<ptrdiff_t>(y) * src_stride_bytes;
            uint8_t* drow = dst + static_cast<size_t>(y) * dst_stride;
            std::memcpy(drow, srow, static_cast<size_t>(clamp_w));
            if (pad_w > clamp_w) {
                std::memset(drow + clamp_w, drow[clamp_w - 1], static_cast<size_t>(pad_w - clamp_w));
            }
        }
    } else {
        const int shift = bit_depth - 8;
        const int round = 1 << (shift - 1);
        for (int y = 0; y < clamp_h; ++y) {
            const auto* srow = reinterpret_cast<const uint16_t*>(
                src + static_cast<ptrdiff_t>(y) * src_stride_bytes);
            uint8_t* drow = dst + static_cast<size_t>(y) * dst_stride;
            for (int x = 0; x < clamp_w; ++x) {
                drow[x] = static_cast<uint8_t>(std::clamp((int(srow[x]) + round) >> shift, 0, 255));
            }
            if (pad_w > clamp_w) {
                std::memset(drow + clamp_w, drow[clamp_w - 1], static_cast<size_t>(pad_w - clamp_w));
            }
        }
    }

    const uint8_t* last_row = dst + static_cast<size_t>(clamp_h - 1) * dst_stride;
    for (int y = clamp_h; y < pad_h; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * dst_stride, last_row, static_cast<size_t>(pad_w));
    }
}

void wels_silent_log(void*, const int32_t, const char*, va_list) {}

uint8_t map_h264_i4_to_vp9_intra(int mode) {
    switch (mode) {
        case I4_PRED_V: return 1;
        case I4_PRED_H: return 2;
        case I4_PRED_DDL:
        case I4_PRED_DDL_TOP: return 3;
        case I4_PRED_DDR: return 4;
        case I4_PRED_VR: return 5;
        case I4_PRED_HD: return 6;
        case I4_PRED_HU: return 7;
        case I4_PRED_VL:
        case I4_PRED_VL_TOP: return 8;
        default: return 0; // DC_PRED
    }
}

uint8_t map_h264_i16_to_vp9_intra(int mode) {
    switch (mode) {
        case I16_PRED_V: return 1;
        case I16_PRED_H: return 2;
        case I16_PRED_P: return 9; // TM_PRED
        default: return 0;         // DC_PRED
    }
}

} // namespace

void copy_yuv420_to_frame_ir(
    FrameCompressedIR& out,
    const uint8_t* src_y, int stride_y,
    const uint8_t* src_u, int stride_u,
    const uint8_t* src_v, int stride_v,
    int bit_depth) {

    const int pad_y_w = out.sb_cols * 64;
    const int pad_y_h = out.sb_rows * 64;
    const int pad_uv_w = out.sb_cols * 32;
    const int pad_uv_h = out.sb_rows * 32;
    const int valid_uv_w = (out.width + 1) >> 1;
    const int valid_uv_h = (out.height + 1) >> 1;

    copy_plane_edge_pad_impl(src_y, stride_y, out.width, out.height,
                             out.y_plane.data(), out.y_stride, pad_y_w, pad_y_h, bit_depth);
    copy_plane_edge_pad_impl(src_u, stride_u, valid_uv_w, valid_uv_h,
                             out.u_plane.data(), out.uv_stride, pad_uv_w, pad_uv_h, bit_depth);
    copy_plane_edge_pad_impl(src_v, stride_v, valid_uv_w, valid_uv_h,
                             out.v_plane.data(), out.uv_stride, pad_uv_w, pad_uv_h, bit_depth);
}

void normalize_ir_frame_to_geometry(FrameCompressedIR& io, int target_w, int target_h) {
    if (target_w <= 0 || target_h <= 0 || io.width <= 0 || io.height <= 0) return;
    if (io.width == target_w && io.height == target_h) return;

    FrameCompressedIR dst;
    init_frame_ir_geometry(dst, io.codec, target_w, target_h);
    dst.decode_idx = io.decode_idx;
    dst.pts_idx = io.pts_idx;
    dst.pts = io.pts;
    dst.slice_type = io.slice_type;
    dst.is_keyframe = io.is_keyframe;
    dst.base_qp = io.base_qp;
    dst.chroma_qp_delta = io.chroma_qp_delta;
    dst.poc = io.poc;
    dst.packet_bytes = io.packet_bytes;
    dst.mean_mv_mag_q8 = io.mean_mv_mag_q8;
    dst.mv_temporal_accel = io.mv_temporal_accel;
    dst.intra_fraction = io.intra_fraction;
    dst.skip_fraction = io.skip_fraction;
    dst.qp_mean = io.qp_mean;
    dst.qp_std = io.qp_std;

    auto resample_plane = [](const uint8_t* src, int sw, int sh, int sstride,
                             uint8_t* out_buf, int dw, int dh) {
        for (int y = 0; y < dh; ++y) {
            const double fy = (dh > 1 && sh > 1)
                ? std::clamp((static_cast<double>(y) + 0.5) * sh / dh - 0.5, 0.0, static_cast<double>(sh - 1))
                : 0.0;
            const int y0 = static_cast<int>(std::floor(fy));
            const int y1 = std::min(y0 + 1, sh - 1);
            const double wy = fy - y0;
            const uint8_t* r0 = src + static_cast<size_t>(y0) * sstride;
            const uint8_t* r1 = src + static_cast<size_t>(y1) * sstride;
            uint8_t* drow = out_buf + static_cast<size_t>(y) * dw;
            for (int x = 0; x < dw; ++x) {
                const double fx = (dw > 1 && sw > 1)
                    ? std::clamp((static_cast<double>(x) + 0.5) * sw / dw - 0.5, 0.0, static_cast<double>(sw - 1))
                    : 0.0;
                const int x0 = static_cast<int>(std::floor(fx));
                const int x1 = std::min(x0 + 1, sw - 1);
                const double wx = fx - x0;
                const double top = (1.0 - wx) * r0[x0] + wx * r0[x1];
                const double bot = (1.0 - wx) * r1[x0] + wx * r1[x1];
                drow[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((1.0 - wy) * top + wy * bot)), 0, 255));
            }
        }
    };

    const int src_uvw = (io.width + 1) >> 1;
    const int src_uvh = (io.height + 1) >> 1;
    const int dst_uvw = (target_w + 1) >> 1;
    const int dst_uvh = (target_h + 1) >> 1;
    std::vector<uint8_t> tmp_y(static_cast<size_t>(target_w) * target_h);
    std::vector<uint8_t> tmp_u(static_cast<size_t>(dst_uvw) * dst_uvh);
    std::vector<uint8_t> tmp_v(static_cast<size_t>(dst_uvw) * dst_uvh);
    resample_plane(io.y_plane.data(), io.width, io.height, io.y_stride, tmp_y.data(), target_w, target_h);
    resample_plane(io.u_plane.data(), src_uvw, src_uvh, io.uv_stride, tmp_u.data(), dst_uvw, dst_uvh);
    resample_plane(io.v_plane.data(), src_uvw, src_uvh, io.uv_stride, tmp_v.data(), dst_uvw, dst_uvh);
    copy_yuv420_to_frame_ir(dst, tmp_y.data(), target_w, tmp_u.data(), dst_uvw, tmp_v.data(), dst_uvw, 8);

    const double sx = static_cast<double>(target_w) / static_cast<double>(io.width);
    const double sy = static_cast<double>(target_h) / static_cast<double>(io.height);
    const int valid_src_b4_r = std::clamp((io.height + 3) / 4, 1, std::max(1, io.b4_rows));
    const int valid_src_b4_c = std::clamp((io.width + 3) / 4, 1, std::max(1, io.b4_cols));
    const int valid_dst_b4_r = std::clamp((target_h + 3) / 4, 1, std::max(1, dst.b4_rows));
    const int valid_dst_b4_c = std::clamp((target_w + 3) / 4, 1, std::max(1, dst.b4_cols));

    const bool has_eob = (io.b4_luma_eob.size() == io.blocks_4x4.size() && !io.b4_luma_eob.empty());
    if (has_eob) dst.b4_luma_eob.resize(dst.blocks_4x4.size(), 0);

    for (int r4 = 0; r4 < dst.b4_rows; ++r4) {
        const int er4 = std::min(r4, valid_dst_b4_r - 1);
        const int sr4 = std::clamp((er4 * valid_src_b4_r) / valid_dst_b4_r, 0, std::max(0, io.b4_rows - 1));
        for (int c4 = 0; c4 < dst.b4_cols; ++c4) {
            const int ec4 = std::min(c4, valid_dst_b4_c - 1);
            const int sc4 = std::clamp((ec4 * valid_src_b4_c) / valid_dst_b4_c, 0, std::max(0, io.b4_cols - 1));
            const size_t didx = static_cast<size_t>(r4) * dst.b4_cols + c4;
            const size_t sidx = static_cast<size_t>(sr4) * io.b4_cols + sc4;
            if (sidx < io.blocks_4x4.size()) {
                SubBlock4x4Meta m = io.blocks_4x4[sidx];
                m.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::lround(m.mv_x_q8 * sx)), -32767, 32767));
                m.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::lround(m.mv_y_q8 * sy)), -32767, 32767));
                m.bwd_mv_x_q8 = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::lround(m.bwd_mv_x_q8 * sx)), -32767, 32767));
                m.bwd_mv_y_q8 = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::lround(m.bwd_mv_y_q8 * sy)), -32767, 32767));
                m.part_w_px = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(m.part_w_px * sx)), 4, 128));
                m.part_h_px = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(m.part_h_px * sy)), 4, 128));
                dst.blocks_4x4[didx] = m;
            }
            if (sidx < io.b4_ref_dist_l0.size()) dst.b4_ref_dist_l0[didx] = io.b4_ref_dist_l0[sidx];
            if (sidx < io.b4_ref_dist_l1.size()) dst.b4_ref_dist_l1[didx] = io.b4_ref_dist_l1[sidx];
            if (has_eob && sidx < io.b4_luma_eob.size()) dst.b4_luma_eob[didx] = io.b4_luma_eob[sidx];
        }
    }

    const int valid_src_mb_r = std::clamp((io.height + 15) / 16, 1, std::max(1, io.mb16_rows));
    const int valid_src_mb_c = std::clamp((io.width + 15) / 16, 1, std::max(1, io.mb16_cols));
    const int valid_dst_mb_r = std::clamp((target_h + 15) / 16, 1, std::max(1, dst.mb16_rows));
    const int valid_dst_mb_c = std::clamp((target_w + 15) / 16, 1, std::max(1, dst.mb16_cols));
    const bool has_aux_eob = (io.mb_aux_eob_max.size() == static_cast<size_t>(io.mb16_rows) * io.mb16_cols && !io.mb_aux_eob_max.empty());
    const bool has_uv_intra = (io.mb_uv_intra_hint.size() == static_cast<size_t>(io.mb16_rows) * io.mb16_cols && !io.mb_uv_intra_hint.empty());
    if (has_aux_eob) dst.mb_aux_eob_max.resize(static_cast<size_t>(dst.mb16_rows) * dst.mb16_cols, 0);
    if (has_uv_intra) dst.mb_uv_intra_hint.resize(static_cast<size_t>(dst.mb16_rows) * dst.mb16_cols, 0xFFu);

    for (int mr = 0; mr < dst.mb16_rows; ++mr) {
        const int emr = std::min(mr, valid_dst_mb_r - 1);
        const int smr = std::clamp((emr * valid_src_mb_r) / valid_dst_mb_r, 0, std::max(0, io.mb16_rows - 1));
        for (int mc = 0; mc < dst.mb16_cols; ++mc) {
            const int emc = std::min(mc, valid_dst_mb_c - 1);
            const int smc = std::clamp((emc * valid_src_mb_c) / valid_dst_mb_c, 0, std::max(0, io.mb16_cols - 1));
            const size_t dmb = static_cast<size_t>(mr) * dst.mb16_cols + mc;
            const size_t smb = static_cast<size_t>(smr) * io.mb16_cols + smc;
            if (smb < io.mb_qps.size()) dst.mb_qps[dmb] = io.mb_qps[smb];
            if (has_aux_eob && smb < io.mb_aux_eob_max.size()) dst.mb_aux_eob_max[dmb] = io.mb_aux_eob_max[smb];
            if (has_uv_intra && smb < io.mb_uv_intra_hint.size()) dst.mb_uv_intra_hint[dmb] = io.mb_uv_intra_hint[smb];
        }
    }

    io = std::move(dst);
}

void finalize_frame_ir_metadata(
    FrameCompressedIR& out,
    std::vector<int16_t>& prev_mvx,
    std::vector<int16_t>& prev_mvy) {

    const int valid_b4_c = std::clamp((out.width + 3) / 4, 1, out.b4_cols);
    const int valid_b4_r = std::clamp((out.height + 3) / 4, 1, out.b4_rows);
    const int valid_mb_c = std::clamp((out.width + 15) / 16, 1, out.mb16_cols);
    const int valid_mb_r = std::clamp((out.height + 15) / 16, 1, out.mb16_rows);

    for (int r = 0; r < valid_b4_r; ++r) {
        const size_t row_off = static_cast<size_t>(r) * out.b4_cols;
        for (int c = valid_b4_c; c < out.b4_cols; ++c) {
            out.blocks_4x4[row_off + c] = out.blocks_4x4[row_off + valid_b4_c - 1];
            out.b4_ref_dist_l0[row_off + c] = out.b4_ref_dist_l0[row_off + valid_b4_c - 1];
            out.b4_ref_dist_l1[row_off + c] = out.b4_ref_dist_l1[row_off + valid_b4_c - 1];
        }
    }
    for (int r = valid_b4_r; r < out.b4_rows; ++r) {
        const size_t dst_off = static_cast<size_t>(r) * out.b4_cols;
        const size_t src_off = static_cast<size_t>(valid_b4_r - 1) * out.b4_cols;
        std::copy_n(&out.blocks_4x4[src_off], out.b4_cols, &out.blocks_4x4[dst_off]);
        std::copy_n(&out.b4_ref_dist_l0[src_off], out.b4_cols, &out.b4_ref_dist_l0[dst_off]);
        std::copy_n(&out.b4_ref_dist_l1[src_off], out.b4_cols, &out.b4_ref_dist_l1[dst_off]);
    }

    double sum_qp = 0.0, sum_qp2 = 0.0;
    int cnt_mb = 0;
    for (int mr = 0; mr < out.mb16_rows; ++mr) {
        const int smr = std::min(mr, valid_mb_r - 1);
        for (int mc = 0; mc < out.mb16_cols; ++mc) {
            const int smc = std::min(mc, valid_mb_c - 1);
            const uint8_t qp = out.mb_qps[static_cast<size_t>(smr) * out.mb16_cols + smc];
            out.mb_qps[static_cast<size_t>(mr) * out.mb16_cols + mc] = qp;
            if (mr < valid_mb_r && mc < valid_mb_c) {
                sum_qp += qp;
                sum_qp2 += double(qp) * double(qp);
                ++cnt_mb;
            }
        }
    }
    if (cnt_mb > 0) {
        out.qp_mean = static_cast<float>(sum_qp / cnt_mb);
        const double var = std::max(0.0, (sum_qp2 / cnt_mb) - double(out.qp_mean) * double(out.qp_mean));
        out.qp_std = static_cast<float>(std::sqrt(var));
        out.base_qp = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(out.qp_mean)), 0, 51));
    }

    const size_t total_b4 = static_cast<size_t>(out.b4_rows) * out.b4_cols;
    const bool have_prev = (prev_mvx.size() == total_b4 && prev_mvy.size() == total_b4 && !out.is_keyframe);
    prev_mvx.resize(total_b4, 0);
    prev_mvy.resize(total_b4, 0);

    int intra_cnt = 0, skip_cnt = 0, inter_cnt = 0, valid_cnt = 0;
    double sum_mv_mag = 0.0, sum_mv_accel = 0.0;
    for (int r = 0; r < valid_b4_r; ++r) {
        for (int c = 0; c < valid_b4_c; ++c) {
            const size_t idx = static_cast<size_t>(r) * out.b4_cols + c;
            const SubBlock4x4Meta& sb = out.blocks_4x4[idx];
            ++valid_cnt;
            if (sb.flags & SB4_FLAG_IS_INTRA) {
                ++intra_cnt;
                prev_mvx[idx] = 0;
                prev_mvy[idx] = 0;
            } else {
                ++inter_cnt;
                if (sb.flags & SB4_FLAG_IS_SKIP) ++skip_cnt;
                const double mx = sb.mv_x_q8;
                const double my = sb.mv_y_q8;
                sum_mv_mag += std::sqrt(mx * mx + my * my);
                if (have_prev) {
                    const double dx = mx - prev_mvx[idx];
                    const double dy = my - prev_mvy[idx];
                    sum_mv_accel += std::sqrt(dx * dx + dy * dy);
                }
                prev_mvx[idx] = sb.mv_x_q8;
                prev_mvy[idx] = sb.mv_y_q8;
            }
        }
    }
    const double inv_valid = 1.0 / std::max(1, valid_cnt);
    out.intra_fraction = static_cast<float>(intra_cnt * inv_valid);
    out.skip_fraction = static_cast<float>(skip_cnt * inv_valid);
    out.mean_mv_mag_q8 = (inter_cnt > 0) ? static_cast<float>(sum_mv_mag / inter_cnt) : 0.0f;
    out.mv_temporal_accel = (inter_cnt > 0 && have_prev)
        ? static_cast<float>(sum_mv_accel / inter_cnt) : 0.0f;
}

namespace {

class OpenH264Frontend final : public ISourceCodecFrontend {
public:
    OpenH264Frontend() = default;
    ~OpenH264Frontend() override { close(); }

    bool open(const std::string& input_path) override {
        close();

        if (avformat_open_input(&fmt_ctx_, input_path.c_str(), nullptr, nullptr) < 0) {
            std::cerr << "[OpenH264Frontend] Failed to open input: " << input_path << "\n";
            return false;
        }
        if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
            std::cerr << "[OpenH264Frontend] Failed to find stream info: " << input_path << "\n";
            close();
            return false;
        }

        video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (video_stream_idx_ < 0) {
            std::cerr << "[OpenH264Frontend] No video stream in: " << input_path << "\n";
            close();
            return false;
        }

        AVStream* st = fmt_ctx_->streams[video_stream_idx_];
        if (st->codecpar->codec_id != AV_CODEC_ID_H264) {
            std::cerr << "[OpenH264Frontend] Expected H.264 stream, got codec_id="
                      << int(st->codecpar->codec_id) << "\n";
            close();
            return false;
        }

        const AVBitStreamFilter* bsf = av_bsf_get_by_name("h264_mp4toannexb");
        if (bsf) {
            if (av_bsf_alloc(bsf, &bsf_ctx_) == 0) {
                avcodec_parameters_copy(bsf_ctx_->par_in, st->codecpar);
                bsf_ctx_->time_base_in = st->time_base;
                if (av_bsf_init(bsf_ctx_) < 0) {
                    av_bsf_free(&bsf_ctx_);
                }
            }
        }

        if (!init_wels_context()) {
            std::cerr << "[OpenH264Frontend] Failed to initialize OpenH264 decoder.\n";
            close();
            return false;
        }

        pkt_ = av_packet_alloc();
        bsf_pkt_ = av_packet_alloc();
        if (!pkt_ || !bsf_pkt_) {
            close();
            return false;
        }

        info_.codec = SourceCodecKind::H264;
        info_.codec_name = "h264(openh264)";
        info_.width = st->codecpar->width;
        info_.height = st->codecpar->height;
        AVRational fr = av_guess_frame_rate(fmt_ctx_, st, nullptr);
        if (fr.num > 0 && fr.den > 0) {
            info_.fps_num = fr.num;
            info_.fps_den = fr.den;
        } else {
            info_.fps_num = 30;
            info_.fps_den = 1;
        }
        info_.total_frames_est = (st->nb_frames > 0) ? st->nb_frames : 0;

        if (!bsf_ctx_ && st->codecpar->extradata && st->codecpar->extradata_size >= 4) {
            const uint8_t* ed = st->codecpar->extradata;
            if (ed[0] == 0 && ed[1] == 0 && (ed[2] == 1 || (ed[2] == 0 && ed[3] == 1))) {
                feed_annexb_au(ed, st->codecpar->extradata_size);
            }
        }

        // Prime at least 1 frame if container headers had 0x0 dimensions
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
        out_frame.pts_idx = output_pts_counter_++;
        finalize_frame_ir_metadata(out_frame, prev_mvx_, prev_mvy_);
        return true;
    }

    void close() override {
        destroy_wels_context();
        if (bsf_pkt_) av_packet_free(&bsf_pkt_);
        if (pkt_) av_packet_free(&pkt_);
        if (bsf_ctx_) av_bsf_free(&bsf_ctx_);
        if (fmt_ctx_) avformat_close_input(&fmt_ctx_);
        video_stream_idx_ = -1;
        eof_reached_ = false;
        decode_counter_ = 0;
        output_pts_counter_ = 0;
        reorder_buf_.clear();
        ready_queue_.clear();
        prev_mvx_.clear();
        prev_mvy_.clear();
    }

private:
    bool init_wels_context() {
        ctx_ = static_cast<WelsDec::PWelsDecoderContext>(
            WelsCommon::WelsMallocz(sizeof(WelsDec::SWelsDecoderContext), "hcdt_wels_ctx"));
        if (!ctx_) return false;

        mem_align_ = new WelsCommon::CMemoryAlign(16);
        ctx_->pMemAlign = mem_align_;

        std::memset(&last_dec_pic_info_, 0, sizeof(last_dec_pic_info_));
        std::memset(&dec_stats_, 0, sizeof(dec_stats_));
        std::memset(&vlc_table_, 0, sizeof(vlc_table_));
        std::memset(&reorder_status_, 0, sizeof(reorder_status_));
        for (int i = 0; i < 16; ++i) {
            std::memset(&pict_info_list_[i], 0, sizeof(pict_info_list_[i]));
            pict_info_list_[i].iPOC = IMinInt32;
        }
        ::WelsMutexInit(&cs_decoder_);
        mutex_inited_ = true;

        WelsDec::WelsDecoderLastDecPicInfoDefaults(last_dec_pic_info_);
        ctx_->pLastDecPicInfo = &last_dec_pic_info_;
        ctx_->pDecoderStatistics = &dec_stats_;
        ctx_->pVlcTable = &vlc_table_;
        ctx_->pPictInfoList = pict_info_list_;
        ctx_->pPictReoderingStatus = &reorder_status_;
        ctx_->pCsDecoder = &cs_decoder_;
        ctx_->pStreamSeqNum = &stream_seq_num_;

        SLogContext log_ctx{};
        log_ctx.pLogCtx = nullptr;
        log_ctx.pfLog = wels_silent_log;

        WelsDec::WelsDecoderDefaults(ctx_, &log_ctx);
        WelsDec::WelsDecoderSpsPpsDefaults(ctx_->sSpsPpsCtx);

        ctx_->pParam = static_cast<SDecodingParam*>(
            mem_align_->WelsMallocz(sizeof(SDecodingParam), "SDecodingParam"));
        if (!ctx_->pParam) return false;

        SDecodingParam param{};
        param.eEcActiveIdc = ERROR_CON_SLICE_COPY;
        param.bParseOnly = false;
        param.sVideoProperty.size = sizeof(param.sVideoProperty);
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;

        if (WelsDec::DecoderConfigParam(ctx_, &param) != 0) return false;
        if (WelsDec::WelsInitDecoder(ctx_, &log_ctx) != 0) return false;
        ctx_->pPicBuff = nullptr;
        return true;
    }

    void destroy_wels_context() {
        if (ctx_) {
            WelsDec::WelsEndDecoder(ctx_);
            delete mem_align_;
            mem_align_ = nullptr;
            ctx_->pMemAlign = nullptr;
            WelsCommon::WelsFree(ctx_, "hcdt_wels_ctx");
            ctx_ = nullptr;
        }
        if (mutex_inited_) {
            ::WelsMutexDestroy(&cs_decoder_);
            mutex_inited_ = false;
        }
    }

    void pump_until_ready_or_eof(size_t min_ready) {
        while (ready_queue_.size() < min_ready && !eof_reached_) {
            const int ret = av_read_frame(fmt_ctx_, pkt_);
            if (ret < 0) {
                eof_reached_ = true;
                if (bsf_ctx_) {
                    av_bsf_send_packet(bsf_ctx_, nullptr);
                    while (av_bsf_receive_packet(bsf_ctx_, bsf_pkt_) == 0) {
                        feed_annexb_au(bsf_pkt_->data, bsf_pkt_->size);
                        av_packet_unref(bsf_pkt_);
                    }
                }
                flush_reorder_epoch(/*drain_all=*/true);
                break;
            }
            if (pkt_->stream_index != video_stream_idx_) {
                av_packet_unref(pkt_);
                continue;
            }
            if (bsf_ctx_) {
                if (av_bsf_send_packet(bsf_ctx_, pkt_) == 0) {
                    while (av_bsf_receive_packet(bsf_ctx_, bsf_pkt_) == 0) {
                        feed_annexb_au(bsf_pkt_->data, bsf_pkt_->size);
                        av_packet_unref(bsf_pkt_);
                    }
                }
            } else {
                feed_annexb_au(pkt_->data, pkt_->size);
            }
            av_packet_unref(pkt_);
        }
    }

    void feed_annexb_au(const uint8_t* data, int size) {
        if (!ctx_ || !data || size <= 0) return;
        if (WelsDec::CheckBsBuffer(ctx_, size) != 0) return;

        uint8_t* dst[3] = {nullptr, nullptr, nullptr};
        SBufferInfo dst_info{};
        ctx_->bEndOfStreamFlag = false;
        ctx_->bInstantDecFlag = false;
        ctx_->iErrorCode = dsErrorFree;
        WelsDec::WelsDecodeBs(ctx_, data, size, dst, &dst_info, nullptr);
        if (dst_info.iBufferStatus == 1 && dst[0] != nullptr) {
            capture_decoded_picture(dst, dst_info);
        }

        if (ctx_->pAccessUnitList && ctx_->pAccessUnitList->uiAvailUnitsNum > 0) {
            dst[0] = dst[1] = dst[2] = nullptr;
            std::memset(&dst_info, 0, sizeof(dst_info));
            ctx_->bEndOfStreamFlag = true;
            ctx_->bInstantDecFlag = true;
            ctx_->iErrorCode = dsErrorFree;
            WelsDec::WelsDecodeBs(ctx_, nullptr, 0, dst, &dst_info, nullptr);
            ctx_->bInstantDecFlag = false;
            ctx_->bEndOfStreamFlag = false;
            if (dst_info.iBufferStatus == 1 && dst[0] != nullptr) {
                capture_decoded_picture(dst, dst_info);
            }
        }
    }

    void flush_reorder_epoch(bool drain_all) {
        const size_t max_buf = drain_all ? 0 : ((ctx_ && ctx_->pSps && ctx_->pSps->uiProfileIdc == 66) ? 0 : 8);
        while (reorder_buf_.size() > max_buf) {
            auto best_it = std::min_element(
                reorder_buf_.begin(), reorder_buf_.end(),
                [](const FrameCompressedIR& a, const FrameCompressedIR& b) {
                    if (a.poc != b.poc) return a.poc < b.poc;
                    return a.decode_idx < b.decode_idx;
                });
            ready_queue_.push_back(std::move(*best_it));
            reorder_buf_.erase(best_it);
        }
    }

    void capture_decoded_picture(uint8_t* dst[3], const SBufferInfo& dst_info) {
        const int w = dst_info.UsrData.sSystemBuffer.iWidth;
        const int h = dst_info.UsrData.sSystemBuffer.iHeight;
        if (w <= 0 || h <= 0) return;

        WelsDec::PPicture pic = last_dec_pic_info_.pPreviousDecodedPictureInDpb;
        if ((!pic || pic->pData[0] != dst[0]) && ctx_->pPicBuff) {
            for (int i = 0; i < ctx_->pPicBuff->iCapacity; ++i) {
                if (ctx_->pPicBuff->ppPic[i] && ctx_->pPicBuff->ppPic[i]->pData[0] == dst[0]) {
                    pic = ctx_->pPicBuff->ppPic[i];
                    break;
                }
            }
        }
        WelsDec::PDqLayer dq = ctx_->pCurDqLayer;

        const bool is_idr = (pic && pic->bIdrFlag) ||
                            (dq && dq->sLayerInfo.sNalHeaderExt.bIdrFlag);
        if (is_idr && !reorder_buf_.empty()) {
            flush_reorder_epoch(/*drain_all=*/true);
        }

        FrameCompressedIR ir{};
        init_frame_ir_geometry(ir, SourceCodecKind::H264, w, h);
        ir.decode_idx = decode_counter_++;
        ir.poc = pic ? pic->iFramePoc : static_cast<int32_t>(ir.decode_idx * 2);

        const int slice_type = pic ? pic->eSliceType
            : (ctx_->pSliceHeader ? ctx_->pSliceHeader->eSliceType : WelsCommon::P_SLICE);
        ir.is_keyframe = (is_idr || slice_type == WelsCommon::I_SLICE ||
                          slice_type == WelsCommon::SI_SLICE || ir.decode_idx == 0) ? 1 : 0;
        ir.chroma_qp_delta = ctx_->pPps
            ? static_cast<int8_t>(std::clamp<int>(
                  (ctx_->pPps->iChromaQpIndexOffset[0] + ctx_->pPps->iChromaQpIndexOffset[1]) / 2,
                  -12, 12))
            : 0;

        copy_yuv420_to_frame_ir(
            ir,
            dst[0], dst_info.UsrData.sSystemBuffer.iStride[0],
            dst[1], dst_info.UsrData.sSystemBuffer.iStride[1],
            dst[2], dst_info.UsrData.sSystemBuffer.iStride[1],
            8);

        const int dq_mb_w = (dq && dq->iMbWidth > 0) ? dq->iMbWidth : ((w + 15) / 16);
        const int dq_mb_h = (dq && dq->iMbHeight > 0) ? dq->iMbHeight : ((h + 15) / 16);
        const int lim_mb_r = std::min(dq_mb_h, ir.mb16_rows);
        const int lim_mb_c = std::min(dq_mb_w, ir.mb16_cols);

        for (int mr = 0; mr < lim_mb_r; ++mr) {
            for (int mc = 0; mc < lim_mb_c; ++mc) {
                const int mb_idx = mr * dq_mb_w + mc;
                const uint32_t mb_type = (pic && pic->pMbType) ? pic->pMbType[mb_idx]
                    : ((dq && dq->pMbType) ? dq->pMbType[mb_idx] : MB_TYPE_INTRA16x16);
                const uint8_t mb_qp = (dq && dq->pLumaQp)
                    ? static_cast<uint8_t>(std::clamp<int>(dq->pLumaQp[mb_idx], 0, 51)) : 26;
                ir.mb_qps[static_cast<size_t>(mr) * ir.mb16_cols + mc] = mb_qp;

                const bool tx8x8 = (dq && dq->pTransformSize8x8Flag) ? dq->pTransformSize8x8Flag[mb_idx] : false;
                const bool is_intra = ir.is_keyframe || IS_INTRA(mb_type) || IS_I_BL(mb_type);
                const bool mb_no_res = IS_SKIP(mb_type) || (!is_intra && dq && dq->pCbp && dq->pCbp[mb_idx] == 0);

                for (int sr = 0; sr < 4; ++sr) {
                    const int r4 = mr * 4 + sr;
                    if (r4 >= ir.b4_rows) continue;
                    for (int sc = 0; sc < 4; ++sc) {
                        const int c4 = mc * 4 + sc;
                        if (c4 >= ir.b4_cols) continue;
                        const int sub4 = sr * 4 + sc;
                        const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                        SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];
                        sb.qp_y = mb_qp;
                        sb.flags = SB4_FLAG_WIENER6_SUBPEL;

                        if (is_intra) {
                            sb.flags |= SB4_FLAG_IS_INTRA;
                            if (IS_INTRA4x4(mb_type)) {
                                sb.part_w_px = 4; sb.part_h_px = 4;
                                sb.intra_mode_hint = (dq && dq->pIntra4x4FinalMode)
                                    ? map_h264_i4_to_vp9_intra(dq->pIntra4x4FinalMode[mb_idx][sub4]) : 0;
                            } else if (IS_INTRA8x8(mb_type)) {
                                sb.part_w_px = 8; sb.part_h_px = 8;
                                sb.intra_mode_hint = (dq && dq->pIntra4x4FinalMode)
                                    ? map_h264_i4_to_vp9_intra(dq->pIntra4x4FinalMode[mb_idx][sub4]) : 0;
                            } else {
                                sb.part_w_px = 16; sb.part_h_px = 16;
                                sb.intra_mode_hint = (dq && dq->pIntraPredMode)
                                    ? map_h264_i16_to_vp9_intra(dq->pIntraPredMode[mb_idx][7]) : 0;
                            }
                            continue;
                        }

                        if (IS_INTER_16x8(mb_type)) {
                            sb.part_w_px = 16; sb.part_h_px = 8;
                        } else if (IS_INTER_8x16(mb_type)) {
                            sb.part_w_px = 8; sb.part_h_px = 16;
                        } else if (IS_Inter_8x8(mb_type) || (mb_type & MB_TYPE_8x8_REF0)) {
                            const int b8 = (sr >> 1) * 2 + (sc >> 1);
                            const uint32_t stype = (dq && dq->pSubMbType) ? dq->pSubMbType[mb_idx][b8] : SUB_MB_TYPE_8x8;
                            if (IS_SUB_4x4(stype))      { sb.part_w_px = 4; sb.part_h_px = 4; }
                            else if (IS_SUB_8x4(stype)) { sb.part_w_px = 8; sb.part_h_px = 4; }
                            else if (IS_SUB_4x8(stype)) { sb.part_w_px = 4; sb.part_h_px = 8; }
                            else                        { sb.part_w_px = 8; sb.part_h_px = 8; }
                        } else {
                            sb.part_w_px = 16; sb.part_h_px = 16;
                        }

                        const int8_t ref0 = (pic && pic->pRefIndex[0]) ? pic->pRefIndex[0][mb_idx][sub4] : -1;
                        const int8_t ref1 = (pic && pic->pRefIndex[1]) ? pic->pRefIndex[1][mb_idx][sub4] : -1;
                        if (ref0 >= 0 && pic && pic->pMv[0]) {
                            sb.flags |= SB4_FLAG_HAS_L0;
                            sb.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(pic->pMv[0][mb_idx][sub4][0] * 2, -32767, 32767));
                            sb.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(pic->pMv[0][mb_idx][sub4][1] * 2, -32767, 32767));
                            const WelsDec::PPicture rp0 = (ref0 < 17) ? pic->pRefPic[0][ref0] : nullptr;
                            int dist0 = rp0 ? (ir.poc - rp0->iFramePoc) : ((ref0 + 1) * 2);
                            if (dist0 == 0) dist0 = 1;
                            ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(std::clamp(dist0, -127, 127));
                        }
                        if (ref1 >= 0 && pic && pic->pMv[1]) {
                            sb.flags |= SB4_FLAG_HAS_L1;
                            sb.bwd_mv_x_q8 = static_cast<int16_t>(std::clamp<int>(pic->pMv[1][mb_idx][sub4][0] * 2, -32767, 32767));
                            sb.bwd_mv_y_q8 = static_cast<int16_t>(std::clamp<int>(pic->pMv[1][mb_idx][sub4][1] * 2, -32767, 32767));
                            const WelsDec::PPicture rp1 = (ref1 < 17) ? pic->pRefPic[1][ref1] : nullptr;
                            int dist1 = rp1 ? (ir.poc - rp1->iFramePoc) : -2;
                            if (dist1 == 0) dist1 = -1;
                            ir.b4_ref_dist_l1[b4_idx] = static_cast<int8_t>(std::clamp(dist1, -127, 127));
                            if (!(sb.flags & SB4_FLAG_HAS_L0)) {
                                const int sgn = (dist1 < 0) ? -1 : 1;
                                sb.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(sgn * int(sb.bwd_mv_x_q8), -32767, 32767));
                                sb.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(sgn * int(sb.bwd_mv_y_q8), -32767, 32767));
                                ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(std::clamp(std::abs(dist1), 1, 127));
                            }
                        }
                        const bool sub_zero = mb_no_res ||
                            (!tx8x8 && pic && pic->pNzc && pic->pNzc[mb_idx][sub4] == 0 &&
                             pic->pNzc[mb_idx][16 + ((sr >> 1) * 2 + (sc >> 1))] == 0 &&
                             pic->pNzc[mb_idx][20 + ((sr >> 1) * 2 + (sc >> 1))] == 0);
                        if (sub_zero) {
                            sb.flags |= SB4_FLAG_IS_SKIP;
                        }
                    }
                }
            }
        }

        reorder_buf_.push_back(std::move(ir));
        flush_reorder_epoch(/*drain_all=*/false);
    }

    AVFormatContext* fmt_ctx_ = nullptr;
    AVBSFContext* bsf_ctx_ = nullptr;
    AVPacket* pkt_ = nullptr;
    AVPacket* bsf_pkt_ = nullptr;
    int video_stream_idx_ = -1;
    bool eof_reached_ = false;
    uint32_t decode_counter_ = 0;
    uint32_t output_pts_counter_ = 0;

    WelsCommon::CMemoryAlign* mem_align_ = nullptr;
    WelsDec::PWelsDecoderContext ctx_ = nullptr;
    WelsDec::SWelsLastDecPicInfo last_dec_pic_info_{};
    SDecoderStatistics dec_stats_{};
    WelsDec::SVlcTable vlc_table_{};
    WelsDec::SPictInfo pict_info_list_[16]{};
    WelsDec::SPictReoderingStatus reorder_status_{};
    WELS_MUTEX cs_decoder_{};
    bool mutex_inited_ = false;
    int32_t stream_seq_num_ = 0;

    VideoStreamInfo info_{};
    std::vector<FrameCompressedIR> reorder_buf_;
    std::deque<FrameCompressedIR> ready_queue_;
    std::vector<int16_t> prev_mvx_;
    std::vector<int16_t> prev_mvy_;
};

} // namespace

std::unique_ptr<ISourceCodecFrontend> create_h264_frontend() {
    return std::make_unique<OpenH264Frontend>();
}

std::unique_ptr<ISourceCodecFrontend> create_source_frontend(const std::string& input_path) {
    AVFormatContext* probe_ctx = nullptr;
    if (avformat_open_input(&probe_ctx, input_path.c_str(), nullptr, nullptr) < 0) {
        std::cerr << "[CodecFrontend] Failed to probe input container: " << input_path << "\n";
        return nullptr;
    }
    if (avformat_find_stream_info(probe_ctx, nullptr) < 0) {
        avformat_close_input(&probe_ctx);
        std::cerr << "[CodecFrontend] Failed to probe stream info: " << input_path << "\n";
        return nullptr;
    }

    const int vstream = av_find_best_stream(probe_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vstream < 0) {
        avformat_close_input(&probe_ctx);
        std::cerr << "[CodecFrontend] No video stream found in: " << input_path << "\n";
        return nullptr;
    }

    const AVCodecID codec_id = probe_ctx->streams[vstream]->codecpar->codec_id;
    avformat_close_input(&probe_ctx);

    std::unique_ptr<ISourceCodecFrontend> fe;
    if (codec_id == AV_CODEC_ID_H264) {
        fe = create_h264_frontend();
    } else if (codec_id == AV_CODEC_ID_HEVC) {
        fe = create_hevc_frontend();
    } else if (codec_id == AV_CODEC_ID_AV1) {
        fe = create_av1_frontend();
    } else if (codec_id == AV_CODEC_ID_VP9) {
        fe = create_vp9_frontend();
    } else if (codec_id == AV_CODEC_ID_VP8) {
        fe = create_vp8_frontend();
    } else {
        std::cerr << "[CodecFrontend] Unsupported video codec_id=" << int(codec_id)
                  << " in: " << input_path << " (expected H.264, H.265/HEVC, AV1, VP9, or VP8)\n";
        return nullptr;
    }

    if (!fe || !fe->open(input_path)) {
        return nullptr;
    }
    return fe;
}

} // namespace hcdt
