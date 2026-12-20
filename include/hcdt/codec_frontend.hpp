#pragma once

#include "hcdt/ir_compressed.hpp"
#include <memory>
#include <string>

namespace hcdt {

struct VideoStreamInfo {
    SourceCodecKind codec = SourceCodecKind::H264;
    int width = 0;
    int height = 0;
    int fps_num = 30;
    int fps_den = 1;
    int64_t total_frames_est = 0;
    std::string codec_name;
};

class ISourceCodecFrontend {
public:
    virtual ~ISourceCodecFrontend() = default;

    virtual bool open(const std::string& input_path) = 0;
    virtual const VideoStreamInfo& stream_info() const = 0;
    virtual bool read_next_frame(FrameCompressedIR& out_frame) = 0;
    virtual void close() = 0;
};

// Auto-detecting factory supporting H.264 (openh264), H.265/HEVC (openhevc), AV1 (dav1d), VP9 (libvpx), and VP8 (libvpx)
std::unique_ptr<ISourceCodecFrontend> create_source_frontend(const std::string& input_path);

// Explicit native compressed-domain decoder frontends
std::unique_ptr<ISourceCodecFrontend> create_h264_frontend();
std::unique_ptr<ISourceCodecFrontend> create_hevc_frontend();
std::unique_ptr<ISourceCodecFrontend> create_av1_frontend();
std::unique_ptr<ISourceCodecFrontend> create_vp9_frontend();
std::unique_ptr<ISourceCodecFrontend> create_vp8_frontend();

// Maps AV1/VP9 qindex [0..255] onto H.264-equivalent QP [0..51] via AC quant step matching
uint8_t av1_qindex_to_h264_qp(uint8_t qindex);

// Shared compressed-domain IR buffer allocation, plane padding, and summary statistics helpers
void init_frame_ir_geometry(FrameCompressedIR& out, SourceCodecKind codec, int valid_w, int valid_h);

void normalize_ir_frame_to_geometry(FrameCompressedIR& io, int target_w, int target_h);

void copy_yuv420_to_frame_ir(
    FrameCompressedIR& out,
    const uint8_t* src_y, int stride_y,
    const uint8_t* src_u, int stride_u,
    const uint8_t* src_v, int stride_v,
    int bit_depth = 8);

void finalize_frame_ir_metadata(
    FrameCompressedIR& out,
    std::vector<int16_t>& prev_mvx,
    std::vector<int16_t>& prev_mvy);

} // namespace hcdt
