#pragma once

#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/ir_compressed.hpp"
#include <string>
#include <vector>

namespace hcdt {

struct DiscoveryConfig {
    SourceCodecKind target_codec = SourceCodecKind::H264;
    int num_Replicas = 256;            // Parallel Tempering replicas evaluated per GPU batch
    int search_iterations = 600;       // Tempering + Flip-Graph macro-epochs
    int initial_rank_part = 20;        // Starting rank before Flip-Graph + Rank-Reduction
    int target_min_rank_part = 5;      // Minimum rank floor to test rank reduction down to
    double rank_penalty_lambda = 0.35; // Sparsity / rank parsimony pressure (SSE+lambda*R units)
    double search_time_budget_sec = 0.0; // Optional wall-clock budget (0 = use search_iterations)
    double oracle_budget_sec = 0.0;    // Optional budget for counterfactual/oracle phase
    double flip_budget_sec = 0.0;      // Optional budget for Flip-Graph + Tempering search
    double calib_budget_sec = 0.0;     // Optional budget for HIL BD-rate threshold calibration
    bool use_disk_cache = true;        // Reuse cached corpus/oracle artifacts on disk
    std::string checkpoint_path;       // Optional periodic best-model checkpoint path
    std::string video_paths_file;      // Optional path to videopaths.txt (--video-paths)
    std::vector<std::string> validation_clip_paths; // Non-holdout validation clips for HIL/GPU rollout
    int max_gpus = 2;                  // Use up to 2 GPUs by default
    bool verbose = true;
};

struct VideoPathsConfig {
    std::string resolved_file_path;
    std::vector<std::string> videos;   // VIDEO1..VIDEON
    std::vector<std::string> holdouts; // HOLDOUT1..HOLDOUTN
};

// Loads VIDEO<N>=<path> and optional HOLDOUT<N>=<path> from explicit_path (if non-empty)
// or ./videopaths.txt -> ../videopaths.txt -> ../../videopaths.txt.
VideoPathsConfig load_video_paths_config(const std::string& explicit_path = "");

// Checks whether candidate_path matches any entry in holdouts (normalized weakly_canonical
// path comparison and case-insensitive filename comparison).
bool is_holdout_video_path(const std::string& candidate_path,
                           const std::vector<std::string>& holdouts);

// Self-contained GPL-free synthetic YUV420p generator & in-process OpenH264 / Kvazaar / AV1 encoders.
void generate_synthetic_moving_yuv420p(
    int width,
    int height,
    int num_frames,
    std::vector<std::vector<uint8_t>>& out_y,
    std::vector<std::vector<uint8_t>>& out_u,
    std::vector<std::vector<uint8_t>>& out_v,
    int pattern_seed = 0);

bool encode_yuv420p_openh264_mp4(
    const std::string& out_mp4,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf_or_qp = 24,
    int keyint = 32,
    int temporal_layers = 3,
    int threads = 2);

bool encode_yuv420p_kvazaar_mp4(
    const std::string& out_mp4,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf_or_qp = 24,
    int keyint = 32,
    int bframes = 3,
    int rdo_level = 2,
    int threads = 2);

bool encode_yuv420p_av1_container(
    const std::string& out_path,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf = 30,
    int keyint = 32,
    int bframes = 3);

bool synthesize_h264_clip_inproc(
    const std::string& out_mp4,
    int width,
    int height,
    int num_frames,
    int fps_num = 30,
    int fps_den = 1,
    int crf_or_qp = 22,
    int keyint = 20);

bool synthesize_hevc_clip_inproc(
    const std::string& out_mp4,
    int width,
    int height,
    int num_frames,
    int fps_num = 30,
    int fps_den = 1,
    int crf_or_qp = 24,
    int keyint = 16,
    int bframes = 3);

bool synthesize_av1_clip_inproc(
    const std::string& out_path,
    int width,
    int height,
    int num_frames,
    int fps_num = 30,
    int fps_den = 1,
    int crf = 30,
    int keyint = 16);

bool encode_yuv420p_vp8_webm_inproc(
    const std::string& out_webm,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int cq_level = 24,
    int keyint = 60,
    int threads = 2);

bool synthesize_vp8_clip_inproc(
    const std::string& out_webm,
    int width,
    int height,
    int num_frames,
    int fps_num = 30,
    int fps_den = 1,
    int cq_level = 24,
    int keyint = 16);

// Runs the complete Multi-GPU + 16-Thread Flip-Graph, Plus-Transition & Rank-Reduction
// Discovery Engine to synthesize the optimal SourceCodec -> VP9 Compressed-Domain Model.
DiscoveredTranscodeModel run_full_transcode_discovery(
    const MultiGpuManager& gpu_mgr,
    const std::vector<SuperblockOracleSample>& corpus,
    const std::vector<FrameCompressedIR>& raw_corpus_frames,
    const DiscoveryConfig& cfg);

// Generates a rich, multi-motion, multi-texture, multi-QP H.264/H.265/AV1 training corpus
// from allowed real clips + diverse synthetic clips and builds the GPU Oracle corpus.
bool build_discovery_corpus(
    const MultiGpuManager& gpu_mgr,
    const std::vector<std::string>& input_h264_files,
    const std::string& scratch_dir,
    int synthetic_clips_if_empty,
    std::vector<FrameCompressedIR>& out_frames,
    std::vector<SuperblockOracleSample>& out_oracle_samples,
    SourceCodecKind codec = SourceCodecKind::H264,
    DiscoveryConfig* io_cfg = nullptr,
    std::vector<std::string>* out_val_clips = nullptr);

} // namespace hcdt
