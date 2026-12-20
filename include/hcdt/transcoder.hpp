#pragma once

#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/common.hpp"
#include "hcdt/libvpx_guided_encoder.hpp"
#include <string>

namespace hcdt {

struct TranscodeOptions {
    std::string input_path;
    std::string output_path;
    std::string model_path;
    TranscodeBackend backend = TranscodeBackend::LibvpxGuided;
    GuidanceAblationMask ablation = GuidanceAblationMask::AllNoAq;
    int cpu_used = 2;               // libvpx speed preset (0..8)
    int cq_level = 0;               // 0 = auto harmonic QP match, 1..63 = explicit CQ level
    int target_bitrate_kbps = 0;    // 0 = CQ/harmonic mode, >0 = target video bitrate in kbps
    double target_bitrate_ratio = 0.0; // 0.0 = disabled, (0.0, 2.0] = target bitrate fraction of input video
    int libvpx_threads = 8;         // Worker thread count for libvpx row-mt encoder
    int qindex_offset = 0;          // Global quality offset (-255..+255) relative to harmonic QP match
    int keyint = 60;                // Maximum keyframe interval
    int max_frames = 0;             // 0 = all frames
    int num_gpus = 0;               // 0 = auto (2 GPUs if >=2 present on GPU backend, 1 if 1 present), 1 = force 1 GPU
    bool enable_altref = true;      // Enable compressed-domain invisible AltRef + show_existing_frame
    bool enable_segments = true;    // Enable 8-segment optimal DP quantization
    bool mux_audio = false;         // Mux source audio into output container (.webm -> Opus, .mkv -> copy)
    bool verify_decode = false;     // Verify output bitstream decodes cleanly & measure PSNR
    bool verbose = true;
};

struct TranscodeStats {
    int frames_transcoded = 0;
    int keyframes_count = 0;
    int altref_frames_promoted = 0;
    double wall_time_sec = 0.0;
    double encode_wall_sec = 0.0;
    double gpu_encode_ms = 0.0;
    double cpu_entropy_ms = 0.0;
    double frontend_decode_ms = 0.0;
    double fps = 0.0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t video_stream_bytes = 0;
    double video_kbps = 0.0;
    double avg_psnr_y = 0.0;
    double avg_psnr_all = 0.0;
    int max_recon_drift_lsb = 0;
    LibvpxTranscodeStatsExtras libvpx_extras{};
};

int probe_input_video_bitrate_kbps(const std::string& input_path, int max_frames = 0);

bool run_h264_to_vp9_transcode(
    const MultiGpuManager& gpu_mgr,
    const DiscoveredTranscodeModel& model,
    const TranscodeOptions& opts,
    TranscodeStats& out_stats);

} // namespace hcdt
