#include "hcdt/codec_frontend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <iostream>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
}

#include "openHevcWrapper.h"

namespace hcdt {
namespace {

bool has_annexb_start_code(const uint8_t* data, int size) {
    if (!data || size < 4) return false;
    return (data[0] == 0 && data[1] == 0 &&
            (data[2] == 1 || (data[2] == 0 && data[3] == 1)));
}

void downsample_planar_chroma_to_420_u8(
    const uint8_t* src, int src_stride_bytes,
    int valid_y_w, int valid_y_h,
    int chroma_format_idc, int bit_depth,
    std::vector<uint8_t>& out_u8, int& out_stride) {

    const int dst_w = (valid_y_w + 1) >> 1;
    const int dst_h = (valid_y_h + 1) >> 1;
    out_stride = std::max(1, dst_w);
    out_u8.assign(static_cast<size_t>(out_stride) * std::max(1, dst_h), 128);
    if (!src || dst_w <= 0 || dst_h <= 0) return;

    const int h_step = (chroma_format_idc == 3) ? 2 : 1; // 444 -> 2x horiz, 422 -> 1x horiz
    const int v_step = 2;                                // both 422 and 444 -> 2x vert
    const int src_w = (chroma_format_idc == 3) ? valid_y_w : dst_w;
    const int src_h = valid_y_h;
    const int shift = (bit_depth > 8) ? (bit_depth - 8) : 0;

    auto sample_u8 = [&](int sx, int sy) -> int {
        const int cx = std::clamp(sx, 0, std::max(0, src_w - 1));
        const int cy = std::clamp(sy, 0, std::max(0, src_h - 1));
        const uint8_t* row = src + static_cast<ptrdiff_t>(cy) * src_stride_bytes;
        if (bit_depth <= 8) {
            return static_cast<int>(row[cx]);
        }
        const auto* row16 = reinterpret_cast<const uint16_t*>(row);
        const int round = 1 << (shift - 1);
        return std::clamp((static_cast<int>(row16[cx]) + round) >> shift, 0, 255);
    };

    for (int dy = 0; dy < dst_h; ++dy) {
        uint8_t* drow = out_u8.data() + static_cast<size_t>(dy) * out_stride;
        for (int dx = 0; dx < dst_w; ++dx) {
            if (h_step == 2) {
                const int sum = sample_u8(dx * 2, dy * v_step) +
                                sample_u8(dx * 2 + 1, dy * v_step) +
                                sample_u8(dx * 2, dy * v_step + 1) +
                                sample_u8(dx * 2 + 1, dy * v_step + 1);
                drow[dx] = static_cast<uint8_t>((sum + 2) >> 2);
            } else {
                const int sum = sample_u8(dx, dy * v_step) +
                                sample_u8(dx, dy * v_step + 1);
                drow[dx] = static_cast<uint8_t>((sum + 1) >> 1);
            }
        }
    }
}

class OpenHevcFrontend final : public ISourceCodecFrontend {
public:
    OpenHevcFrontend() = default;
    ~OpenHevcFrontend() override { close(); }

    bool open(const std::string& input_path) override {
        close();

        if (avformat_open_input(&fmt_ctx_, input_path.c_str(), nullptr, nullptr) < 0) {
            std::cerr << "[OpenHevcFrontend] Failed to open input: " << input_path << "\n";
            return false;
        }
        if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
            std::cerr << "[OpenHevcFrontend] Failed to find stream info: " << input_path << "\n";
            close();
            return false;
        }

        video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (video_stream_idx_ < 0) {
            std::cerr << "[OpenHevcFrontend] No video stream in: " << input_path << "\n";
            close();
            return false;
        }

        AVStream* st = fmt_ctx_->streams[video_stream_idx_];
        if (st->codecpar->codec_id != AV_CODEC_ID_HEVC) {
            std::cerr << "[OpenHevcFrontend] Expected HEVC stream, got codec_id="
                      << static_cast<int>(st->codecpar->codec_id) << "\n";
            close();
            return false;
        }

        const AVBitStreamFilter* bsf = av_bsf_get_by_name("hevc_mp4toannexb");
        if (bsf && av_bsf_alloc(bsf, &bsf_ctx_) == 0) {
            if (avcodec_parameters_copy(bsf_ctx_->par_in, st->codecpar) < 0 ||
                (bsf_ctx_->time_base_in = st->time_base, av_bsf_init(bsf_ctx_) < 0)) {
                av_bsf_free(&bsf_ctx_);
            }
        }

        dec_handle_ = libOpenHevcInit(/*nb_pthreads=*/1, /*thread_type=*/2);
        if (!dec_handle_) {
            std::cerr << "[OpenHevcFrontend] libOpenHevcInit() failed.\n";
            close();
            return false;
        }
        libOpenHevcSetActiveDecoders(dec_handle_, 0);
        libOpenHevcSetViewLayers(dec_handle_, 0);
        libOpenHevcSetCheckMD5(dec_handle_, 0);

        if (!bsf_ctx_ && st->codecpar->extradata && st->codecpar->extradata_size > 0 &&
            !has_annexb_start_code(st->codecpar->extradata, st->codecpar->extradata_size)) {
            const int alloc_sz = st->codecpar->extradata_size + AV_INPUT_BUFFER_PADDING_SIZE;
            std::vector<uint8_t> ed_buf(static_cast<size_t>(alloc_sz), 0);
            std::memcpy(ed_buf.data(), st->codecpar->extradata,
                        static_cast<size_t>(st->codecpar->extradata_size));
            libOpenHevcCopyExtraData(dec_handle_, ed_buf.data(), alloc_sz);
        }

        if (libOpenHevcStartDecoder(dec_handle_) < 0) {
            std::cerr << "[OpenHevcFrontend] libOpenHevcStartDecoder() failed.\n";
            close();
            return false;
        }

        pkt_ = av_packet_alloc();
        bsf_pkt_ = av_packet_alloc();
        if (!pkt_ || !bsf_pkt_) {
            close();
            return false;
        }

        info_.codec = SourceCodecKind::H265;
        info_.codec_name = "hevc(openhevc)";
        info_.width = st->codecpar->width;
        info_.height = st->codecpar->height;

        AVRational fr = av_guess_frame_rate(fmt_ctx_, st, nullptr);
        if (fr.num <= 0 || fr.den <= 0) {
            fr = st->avg_frame_rate;
        }
        if (fr.num > 0 && fr.den > 0) {
            info_.fps_num = fr.num;
            info_.fps_den = fr.den;
        } else {
            info_.fps_num = 30;
            info_.fps_den = 1;
        }

        if (st->nb_frames > 0) {
            info_.total_frames_est = st->nb_frames;
        } else {
            const double fps = static_cast<double>(info_.fps_num) /
                               static_cast<double>(std::max(1, info_.fps_den));
            double dur_sec = 0.0;
            if (st->duration > 0 && st->time_base.num > 0 && st->time_base.den > 0) {
                dur_sec = static_cast<double>(st->duration) *
                          static_cast<double>(st->time_base.num) /
                          static_cast<double>(st->time_base.den);
            } else if (fmt_ctx_->duration > 0) {
                dur_sec = static_cast<double>(fmt_ctx_->duration) / static_cast<double>(AV_TIME_BASE);
            }
            info_.total_frames_est = (dur_sec > 0.0 && fps > 0.0)
                ? std::max<int64_t>(0, static_cast<int64_t>(std::llround(dur_sec * fps)))
                : 0;
        }

        if (!bsf_ctx_ && st->codecpar->extradata &&
            has_annexb_start_code(st->codecpar->extradata, st->codecpar->extradata_size)) {
            feed_annexb_packet(st->codecpar->extradata, st->codecpar->extradata_size, AV_NOPTS_VALUE);
        }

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
        finalize_frame_ir_metadata(out_frame, prev_mvx_, prev_mvy_);
        recompute_normalized_temporal_motion_stats(out_frame);
        return true;
    }

    void close() override {
        if (dec_handle_) {
            libOpenHevcClose(dec_handle_);
            dec_handle_ = nullptr;
        }
        if (bsf_pkt_) av_packet_free(&bsf_pkt_);
        if (pkt_) av_packet_free(&pkt_);
        if (bsf_ctx_) av_bsf_free(&bsf_ctx_);
        if (fmt_ctx_) avformat_close_input(&fmt_ctx_);

        video_stream_idx_ = -1;
        eof_reached_ = false;
        flushed_ = false;
        decode_counter_ = 0;
        output_pts_counter_ = 0;
        ready_queue_.clear();
        annexb_buf_.clear();
        prev_mvx_.clear();
        prev_mvy_.clear();
        prev_velx_q8_.clear();
        prev_vely_q8_.clear();
    }

private:
    void pump_until_ready_or_eof(size_t min_ready) {
        while (ready_queue_.size() < min_ready && !eof_reached_) {
            const int ret = av_read_frame(fmt_ctx_, pkt_);
            if (ret < 0) {
                eof_reached_ = true;
                if (bsf_ctx_) {
                    av_bsf_send_packet(bsf_ctx_, nullptr);
                    while (av_bsf_receive_packet(bsf_ctx_, bsf_pkt_) == 0) {
                        feed_annexb_packet(bsf_pkt_->data, bsf_pkt_->size, bsf_pkt_->pts);
                        av_packet_unref(bsf_pkt_);
                    }
                }
                if (!flushed_ && dec_handle_) {
                    flushed_ = true;
                    for (int guard = 0; guard < 64; ++guard) {
                        const int got = libOpenHevcDecode(dec_handle_, nullptr, 0, AV_NOPTS_VALUE);
                        if (got <= 0) break;
                        capture_current_output();
                    }
                }
                break;
            }

            if (pkt_->stream_index != video_stream_idx_) {
                av_packet_unref(pkt_);
                continue;
            }

            if (bsf_ctx_) {
                if (av_bsf_send_packet(bsf_ctx_, pkt_) == 0) {
                    while (av_bsf_receive_packet(bsf_ctx_, bsf_pkt_) == 0) {
                        feed_annexb_packet(bsf_pkt_->data, bsf_pkt_->size, bsf_pkt_->pts);
                        av_packet_unref(bsf_pkt_);
                    }
                }
            } else {
                feed_annexb_packet(pkt_->data, pkt_->size, pkt_->pts);
            }
            av_packet_unref(pkt_);
        }
    }

    void feed_annexb_packet(const uint8_t* data, int size, int64_t pts) {
        if (!dec_handle_ || !data || size <= 0) return;

        constexpr size_t kPadBytes = 64;
        annexb_buf_.assign(static_cast<size_t>(size) + kPadBytes, 0);
        std::memcpy(annexb_buf_.data(), data, static_cast<size_t>(size));

        const int got = libOpenHevcDecode(dec_handle_, annexb_buf_.data(), size, pts);
        if (got > 0) {
            capture_current_output();
        }
    }

    void capture_current_output() {
        if (!dec_handle_) return;

        OpenHevc_Frame raw_frame{};
        libOpenHevcGetOutput(dec_handle_, 1, &raw_frame);

        OpenHevc_HcdtFrameMeta meta{};
        const bool have_meta = (libOpenHevcGetHcdtMeta(dec_handle_, &meta) > 0);

        const int w = (have_meta && meta.width > 0) ? meta.width : raw_frame.frameInfo.nWidth;
        const int h = (have_meta && meta.height > 0) ? meta.height : raw_frame.frameInfo.nHeight;
        if (w <= 0 || h <= 0) return;

        const uint8_t* py = (have_meta && meta.plane_y)
            ? meta.plane_y : reinterpret_cast<const uint8_t*>(raw_frame.pvY);
        const uint8_t* pu = (have_meta && meta.plane_u)
            ? meta.plane_u : reinterpret_cast<const uint8_t*>(raw_frame.pvU);
        const uint8_t* pv = (have_meta && meta.plane_v)
            ? meta.plane_v : reinterpret_cast<const uint8_t*>(raw_frame.pvV);
        const int stride_y = (have_meta && meta.stride_y > 0)
            ? meta.stride_y : raw_frame.frameInfo.nYPitch;
        const int stride_u = (have_meta && meta.stride_u > 0)
            ? meta.stride_u : raw_frame.frameInfo.nUPitch;
        const int stride_v = (have_meta && meta.stride_v > 0)
            ? meta.stride_v : raw_frame.frameInfo.nVPitch;
        const int bit_depth = (have_meta && meta.bit_depth > 0)
            ? meta.bit_depth : std::max(8, raw_frame.frameInfo.nBitDepth);
        const int chroma_idc = have_meta ? meta.chroma_format_idc : 1;

        if (!py) return;

        FrameCompressedIR ir{};
        init_frame_ir_geometry(ir, SourceCodecKind::H265, w, h);
        ir.decode_idx = static_cast<int>(decode_counter_++);
        ir.poc = have_meta ? meta.poc : static_cast<int32_t>(raw_frame.frameInfo.display_picture_number);
        ir.pts = (have_meta && meta.pts != AV_NOPTS_VALUE)
            ? meta.pts
            : ((raw_frame.frameInfo.nTimeStamp != AV_NOPTS_VALUE)
               ? raw_frame.frameInfo.nTimeStamp : static_cast<int64_t>(ir.decode_idx));
        ir.packet_bytes = have_meta ? meta.packet_bytes : 0;
        ir.is_keyframe = ((have_meta && meta.is_keyframe) || ir.decode_idx == 0) ? 1 : 0;
        ir.slice_type = ir.is_keyframe ? 0 : (have_meta ? meta.slice_type : 1);
        ir.base_qp = have_meta ? meta.base_qp : 26;
        ir.chroma_qp_delta = have_meta ? meta.chroma_qp_delta : 0;

        if (chroma_idc == 0 || !pu || !pv) {
            const int uv_w = (w + 1) >> 1;
            const int uv_h = (h + 1) >> 1;
            std::vector<uint8_t> neutral_uv(static_cast<size_t>(std::max(1, uv_w)) * std::max(1, uv_h), 128);
            std::vector<uint8_t> y_u8;
            if (bit_depth > 8) {
                y_u8.resize(static_cast<size_t>(w) * h);
                const int shift = bit_depth - 8;
                const int round = 1 << (shift - 1);
                for (int r = 0; r < h; ++r) {
                    const auto* srow = reinterpret_cast<const uint16_t*>(
                        py + static_cast<ptrdiff_t>(r) * stride_y);
                    uint8_t* drow = y_u8.data() + static_cast<size_t>(r) * w;
                    for (int c = 0; c < w; ++c) {
                        drow[c] = static_cast<uint8_t>(std::clamp((static_cast<int>(srow[c]) + round) >> shift, 0, 255));
                    }
                }
                copy_yuv420_to_frame_ir(ir, y_u8.data(), w, neutral_uv.data(), uv_w, neutral_uv.data(), uv_w, 8);
            } else {
                copy_yuv420_to_frame_ir(ir, py, stride_y, neutral_uv.data(), uv_w, neutral_uv.data(), uv_w, 8);
            }
        } else if (chroma_idc == 1) {
            copy_yuv420_to_frame_ir(ir, py, stride_y, pu, stride_u, pv, stride_v, bit_depth);
        } else {
            std::vector<uint8_t> y_u8, u_420, v_420;
            int u_stride420 = 0, v_stride420 = 0;
            downsample_planar_chroma_to_420_u8(pu, stride_u, w, h, chroma_idc, bit_depth, u_420, u_stride420);
            downsample_planar_chroma_to_420_u8(pv, stride_v, w, h, chroma_idc, bit_depth, v_420, v_stride420);
            if (bit_depth > 8) {
                y_u8.resize(static_cast<size_t>(w) * h);
                const int shift = bit_depth - 8;
                const int round = 1 << (shift - 1);
                for (int r = 0; r < h; ++r) {
                    const auto* srow = reinterpret_cast<const uint16_t*>(
                        py + static_cast<ptrdiff_t>(r) * stride_y);
                    uint8_t* drow = y_u8.data() + static_cast<size_t>(r) * w;
                    for (int c = 0; c < w; ++c) {
                        drow[c] = static_cast<uint8_t>(std::clamp((static_cast<int>(srow[c]) + round) >> shift, 0, 255));
                    }
                }
                copy_yuv420_to_frame_ir(ir, y_u8.data(), w, u_420.data(), u_stride420, v_420.data(), v_stride420, 8);
            } else {
                copy_yuv420_to_frame_ir(ir, py, stride_y, u_420.data(), u_stride420, v_420.data(), v_stride420, 8);
            }
        }

        const int valid_b4_r = std::clamp((h + 3) / 4, 1, ir.b4_rows);
        const int valid_b4_c = std::clamp((w + 3) / 4, 1, ir.b4_cols);

        for (int r4 = 0; r4 < valid_b4_r; ++r4) {
            for (int c4 = 0; c4 < valid_b4_c; ++c4) {
                const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];

                if (have_meta && meta.blocks_4x4 && r4 < meta.b4_rows && c4 < meta.b4_cols) {
                    const OpenHevc_HcdtBlock4x4& src =
                        meta.blocks_4x4[static_cast<size_t>(r4) * meta.b4_cols + c4];

                    sb.part_w_px = static_cast<uint8_t>(std::clamp<int>(src.w_px, 4, 64));
                    sb.part_h_px = static_cast<uint8_t>(std::clamp<int>(src.h_px, 4, 64));
                    sb.qp_y = static_cast<uint8_t>(std::clamp<int>(src.qp_y, 0, 51));
                    sb.residual_sad = src.coeff_energy;
                    sb.flags = 0;

                    if (ir.is_keyframe || src.is_intra) {
                        sb.flags |= SB4_FLAG_IS_INTRA;
                        sb.intra_mode_hint = (src.intra_mode <= 9) ? src.intra_mode : 0;
                        continue;
                    }

                    if (src.is_skip) {
                        sb.flags |= SB4_FLAG_IS_SKIP;
                    }
                    if (src.ref_idx_l0 >= 0) {
                        sb.flags |= SB4_FLAG_HAS_L0;
                        sb.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(int(src.mv_l0_x_q2) * 2, -32767, 32767));
                        sb.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(int(src.mv_l0_y_q2) * 2, -32767, 32767));
                        ir.b4_ref_dist_l0[b4_idx] = (src.ref_dist_l0 != 0) ? src.ref_dist_l0 : 1;
                    }
                    if (src.ref_idx_l1 >= 0) {
                        sb.flags |= SB4_FLAG_HAS_L1;
                        sb.bwd_mv_x_q8 = static_cast<int16_t>(std::clamp<int>(int(src.mv_l1_x_q2) * 2, -32767, 32767));
                        sb.bwd_mv_y_q8 = static_cast<int16_t>(std::clamp<int>(int(src.mv_l1_y_q2) * 2, -32767, 32767));
                        ir.b4_ref_dist_l1[b4_idx] = (src.ref_dist_l1 != 0) ? src.ref_dist_l1 : -1;
                        if (!(sb.flags & SB4_FLAG_HAS_L0)) {
                            const int dist1 = static_cast<int>(ir.b4_ref_dist_l1[b4_idx]);
                            const int sgn = (dist1 < 0) ? -1 : 1;
                            sb.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(sgn * int(sb.bwd_mv_x_q8), -32767, 32767));
                            sb.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(sgn * int(sb.bwd_mv_y_q8), -32767, 32767));
                            ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(std::clamp(std::abs(dist1), 1, 127));
                        }
                    }
                } else {
                    sb.part_w_px = 16;
                    sb.part_h_px = 16;
                    sb.qp_y = ir.base_qp;
                    sb.flags = SB4_FLAG_IS_INTRA;
                }
            }
        }

        const int valid_mb_r = std::clamp((h + 15) / 16, 1, ir.mb16_rows);
        const int valid_mb_c = std::clamp((w + 15) / 16, 1, ir.mb16_cols);
        if (have_meta && meta.mb_qps && meta.mb16_rows == ir.mb16_rows && meta.mb16_cols == ir.mb16_cols) {
            std::copy_n(meta.mb_qps, static_cast<size_t>(ir.mb16_rows) * ir.mb16_cols, ir.mb_qps.data());
        } else {
            for (int mr = 0; mr < valid_mb_r; ++mr) {
                for (int mc = 0; mc < valid_mb_c; ++mc) {
                    int sum_q = 0, cnt_q = 0;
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
        }

        ready_queue_.push_back(std::move(ir));
    }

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
    AVBSFContext* bsf_ctx_ = nullptr;
    OpenHevc_Handle dec_handle_ = nullptr;
    AVPacket* pkt_ = nullptr;
    AVPacket* bsf_pkt_ = nullptr;
    int video_stream_idx_ = -1;
    bool eof_reached_ = false;
    bool flushed_ = false;
    uint32_t decode_counter_ = 0;
    uint32_t output_pts_counter_ = 0;

    VideoStreamInfo info_{};
    std::deque<FrameCompressedIR> ready_queue_;
    std::vector<uint8_t> annexb_buf_;
    std::vector<int16_t> prev_mvx_;
    std::vector<int16_t> prev_mvy_;
    std::vector<float> prev_velx_q8_;
    std::vector<float> prev_vely_q8_;
};

} // namespace

std::unique_ptr<ISourceCodecFrontend> create_hevc_frontend() {
    return std::make_unique<OpenHevcFrontend>();
}

} // namespace hcdt
