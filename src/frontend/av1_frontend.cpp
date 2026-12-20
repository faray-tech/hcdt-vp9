#include "hcdt/codec_frontend.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <iostream>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include "dav1d/dav1d.h"
}

namespace hcdt {
namespace {

uint8_t map_av1_intra_to_vp9(uint8_t av1_mode) {
    if (av1_mode <= 8) return av1_mode; // 0..8 match VP9 DC..D63 1-to-1
    if (av1_mode == 10) return 1;       // SMOOTH_V_PRED -> V_PRED
    if (av1_mode == 11) return 2;       // SMOOTH_H_PRED -> H_PRED
    return 9;                           // SMOOTH_PRED / PAETH_PRED / CFL -> TM_PRED
}

class Dav1dAv1Frontend final : public ISourceCodecFrontend {
public:
    Dav1dAv1Frontend() = default;
    ~Dav1dAv1Frontend() override { close(); }

    bool open(const std::string& input_path) override {
        close();

        if (avformat_open_input(&fmt_ctx_, input_path.c_str(), nullptr, nullptr) < 0) {
            std::cerr << "[Dav1dAv1Frontend] Failed to open input: " << input_path << "\n";
            return false;
        }
        if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
            std::cerr << "[Dav1dAv1Frontend] Failed to find stream info: " << input_path << "\n";
            close();
            return false;
        }

        video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (video_stream_idx_ < 0) {
            std::cerr << "[Dav1dAv1Frontend] No video stream in: " << input_path << "\n";
            close();
            return false;
        }

        AVStream* st = fmt_ctx_->streams[video_stream_idx_];
        if (st->codecpar->codec_id != AV_CODEC_ID_AV1) {
            std::cerr << "[Dav1dAv1Frontend] Expected AV1 stream, got codec_id="
                      << int(st->codecpar->codec_id) << "\n";
            close();
            return false;
        }

        Dav1dSettings settings{};
        dav1d_default_settings(&settings);
        settings.n_threads = 1;
        settings.max_frame_delay = 1;
        settings.apply_grain = 1;
        settings.output_invisible_frames = 0;
        settings.logger.callback = nullptr;

        if (dav1d_open(&dav1d_ctx_, &settings) < 0 || !dav1d_ctx_) {
            std::cerr << "[Dav1dAv1Frontend] dav1d_open() failed.\n";
            close();
            return false;
        }

        pkt_ = av_packet_alloc();
        if (!pkt_) {
            close();
            return false;
        }

        info_.codec = SourceCodecKind::AV1;
        info_.codec_name = "av1(dav1d)";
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

        if (st->codecpar->extradata && st->codecpar->extradata_size > 0) {
            const uint8_t* ed = st->codecpar->extradata;
            int ed_sz = st->codecpar->extradata_size;
            if ((ed[0] & 0x80) != 0 && ed_sz > 4) {
                ed += 4;
                ed_sz -= 4;
            }
            if (ed_sz > 0) {
                send_obu_bytes(ed, static_cast<size_t>(ed_sz));
            }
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
        out_frame.pts_idx = output_pts_counter_++;
        finalize_frame_ir_metadata(out_frame, prev_mvx_, prev_mvy_);
        return true;
    }

    void close() override {
        if (has_pending_data_) {
            dav1d_data_unref(&pending_data_);
            has_pending_data_ = false;
        }
        if (dav1d_ctx_) {
            dav1d_close(&dav1d_ctx_);
            dav1d_ctx_ = nullptr;
        }
        if (pkt_) av_packet_free(&pkt_);
        if (fmt_ctx_) avformat_close_input(&fmt_ctx_);
        video_stream_idx_ = -1;
        eof_reached_ = false;
        decode_counter_ = 0;
        output_pts_counter_ = 0;
        ready_queue_.clear();
        prev_mvx_.clear();
        prev_mvy_.clear();
    }

private:
    void pump_until_ready_or_eof(size_t min_ready) {
        drain_dav1d_pictures();
        while (ready_queue_.size() < min_ready) {
            if (has_pending_data_) {
                const int sret = dav1d_send_data(dav1d_ctx_, &pending_data_);
                if (sret == 0) {
                    has_pending_data_ = false;
                } else if (sret != DAV1D_ERR(EAGAIN)) {
                    dav1d_data_unref(&pending_data_);
                    has_pending_data_ = false;
                }
                drain_dav1d_pictures();
                if (has_pending_data_) continue;
            }
            if (eof_reached_) {
                drain_dav1d_pictures(/*flushing=*/true);
                break;
            }
            const int ret = av_read_frame(fmt_ctx_, pkt_);
            if (ret < 0) {
                eof_reached_ = true;
                drain_dav1d_pictures(/*flushing=*/true);
                break;
            }
            if (pkt_->stream_index != video_stream_idx_) {
                av_packet_unref(pkt_);
                continue;
            }
            send_obu_bytes(pkt_->data, static_cast<size_t>(pkt_->size));
            av_packet_unref(pkt_);
            drain_dav1d_pictures();
        }
    }

    void send_obu_bytes(const uint8_t* bytes, size_t sz) {
        if (!dav1d_ctx_ || !bytes || sz == 0) return;
        if (has_pending_data_) {
            dav1d_data_unref(&pending_data_);
            has_pending_data_ = false;
        }
        uint8_t* dst = dav1d_data_create(&pending_data_, sz);
        if (!dst) return;
        std::memcpy(dst, bytes, sz);
        has_pending_data_ = true;

        const int sret = dav1d_send_data(dav1d_ctx_, &pending_data_);
        if (sret == 0) {
            has_pending_data_ = false;
        } else if (sret != DAV1D_ERR(EAGAIN)) {
            dav1d_data_unref(&pending_data_);
            has_pending_data_ = false;
        }
    }

    void drain_dav1d_pictures(bool flushing = false) {
        if (!dav1d_ctx_) return;
        for (;;) {
            Dav1dPicture pic{};
            const int gret = dav1d_get_picture(dav1d_ctx_, &pic);
            if (gret == 0) {
                capture_av1_picture(pic);
                dav1d_picture_unref(&pic);
                continue;
            }
            if (flushing && gret == DAV1D_ERR(EAGAIN)) {
                // At EOF with single-threaded dav1d, EAGAIN means internal pipeline is empty
                break;
            }
            break;
        }
    }

    void capture_av1_picture(const Dav1dPicture& pic) {
        const int w = pic.p.w;
        const int h = pic.p.h;
        if (w <= 0 || h <= 0 || !pic.data[0] || !pic.data[1] || !pic.data[2]) return;

        FrameCompressedIR ir{};
        init_frame_ir_geometry(ir, SourceCodecKind::AV1, w, h);
        ir.decode_idx = decode_counter_++;
        ir.poc = static_cast<int32_t>(ir.decode_idx); // dav1d outputs visible frames in display order

        const bool is_kf = (pic.frame_hdr &&
            (pic.frame_hdr->frame_type == DAV1D_FRAME_TYPE_KEY ||
             pic.frame_hdr->frame_type == DAV1D_FRAME_TYPE_INTRA)) ||
            (ir.decode_idx == 0);
        ir.is_keyframe = is_kf ? 1 : 0;

        uint8_t fallback_qp = 26;
        if (pic.frame_hdr) {
            const int yac = pic.frame_hdr->quant.yac;
            fallback_qp = av1_qindex_to_h264_qp(static_cast<uint8_t>(yac));
            const int c_yac = std::clamp(
                yac + (int(pic.frame_hdr->quant.uac_delta) + int(pic.frame_hdr->quant.vac_delta)) / 2,
                0, 255);
            const int c_qp = av1_qindex_to_h264_qp(static_cast<uint8_t>(c_yac));
            ir.chroma_qp_delta = static_cast<int8_t>(std::clamp(c_qp - int(fallback_qp), -12, 12));
        }

        copy_yuv420_to_frame_ir(
            ir,
            static_cast<const uint8_t*>(pic.data[0]), static_cast<int>(pic.stride[0]),
            static_cast<const uint8_t*>(pic.data[1]), static_cast<int>(pic.stride[1]),
            static_cast<const uint8_t*>(pic.data[2]), static_cast<int>(pic.stride[1]),
            pic.p.bpc);

        const int valid_b4_r = std::clamp((h + 3) / 4, 1, ir.b4_rows);
        const int valid_b4_c = std::clamp((w + 3) / 4, 1, ir.b4_cols);

        for (int r4 = 0; r4 < valid_b4_r; ++r4) {
            for (int c4 = 0; c4 < valid_b4_c; ++c4) {
                const size_t b4_idx = static_cast<size_t>(r4) * ir.b4_cols + c4;
                SubBlock4x4Meta& sb = ir.blocks_4x4[b4_idx];

                if (pic.hcdt_b4 && r4 < pic.hcdt_b4_rows && c4 < pic.hcdt_b4_cols) {
                    const Dav1dHcdtBlock4x4& src =
                        pic.hcdt_b4[static_cast<size_t>(r4) * pic.hcdt_b4_cols + c4];
                    sb.part_w_px = std::max<uint8_t>(uint8_t(4), src.bw_px);
                    sb.part_h_px = std::max<uint8_t>(uint8_t(4), src.bh_px);
                    sb.qp_y = av1_qindex_to_h264_qp(src.qindex);
                    sb.flags = 0;

                    const bool blk_intra = is_kf || ((src.flags & 0x01u) != 0);
                    if (blk_intra) {
                        sb.flags |= SB4_FLAG_IS_INTRA;
                        sb.intra_mode_hint = map_av1_intra_to_vp9(static_cast<uint8_t>((src.flags >> 4) & 0x0Fu));
                    } else {
                        if (src.flags & 0x02u) sb.flags |= SB4_FLAG_IS_SKIP;
                        if (src.flags & 0x04u) {
                            sb.flags |= SB4_FLAG_HAS_L0;
                            sb.mv_x_q8 = src.mv0_x;
                            sb.mv_y_q8 = src.mv0_y;
                            ir.b4_ref_dist_l0[b4_idx] = (src.ref0_dist != 0) ? src.ref0_dist : 1;
                        }
                        if (src.flags & 0x08u) {
                            sb.flags |= SB4_FLAG_HAS_L1;
                            sb.bwd_mv_x_q8 = src.mv1_x;
                            sb.bwd_mv_y_q8 = src.mv1_y;
                            ir.b4_ref_dist_l1[b4_idx] = (src.ref1_dist != 0) ? src.ref1_dist : -1;
                            if (!(sb.flags & SB4_FLAG_HAS_L0)) {
                                const int dist1 = int(ir.b4_ref_dist_l1[b4_idx]);
                                const int sgn = (dist1 < 0) ? -1 : 1;
                                sb.mv_x_q8 = static_cast<int16_t>(std::clamp<int>(sgn * int(src.mv1_x), -32767, 32767));
                                sb.mv_y_q8 = static_cast<int16_t>(std::clamp<int>(sgn * int(src.mv1_y), -32767, 32767));
                                ir.b4_ref_dist_l0[b4_idx] = static_cast<int8_t>(std::clamp(std::abs(dist1), 1, 127));
                            }
                        }
                    }
                } else {
                    sb.part_w_px = 16;
                    sb.part_h_px = 16;
                    sb.qp_y = fallback_qp;
                    sb.flags = SB4_FLAG_IS_INTRA;
                }
            }
        }

        const int valid_mb_r = std::clamp((h + 15) / 16, 1, ir.mb16_rows);
        const int valid_mb_c = std::clamp((w + 15) / 16, 1, ir.mb16_cols);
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

        ready_queue_.push_back(std::move(ir));
    }

    AVFormatContext* fmt_ctx_ = nullptr;
    Dav1dContext* dav1d_ctx_ = nullptr;
    AVPacket* pkt_ = nullptr;
    Dav1dData pending_data_{};
    bool has_pending_data_ = false;
    int video_stream_idx_ = -1;
    bool eof_reached_ = false;
    uint32_t decode_counter_ = 0;
    uint32_t output_pts_counter_ = 0;

    VideoStreamInfo info_{};
    std::deque<FrameCompressedIR> ready_queue_;
    std::vector<int16_t> prev_mvx_;
    std::vector<int16_t> prev_mvy_;
};

} // namespace

std::unique_ptr<ISourceCodecFrontend> create_av1_frontend() {
    return std::make_unique<Dav1dAv1Frontend>();
}

} // namespace hcdt
