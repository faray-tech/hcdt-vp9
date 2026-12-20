#pragma once

#include "hcdt/common.hpp"
#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/ir_compressed.hpp"
#include "hcdt/vp9_spec_wrapper.hpp"
#include <cstdint>
#include <vector>

namespace hcdt {

// Precomputed Exact Ground-Truth VP9 Superblock Counterfactual RDO Entry
// Used by the Flip-Graph + Parallel-Tempering Discovery Engine!
struct alignas(16) SuperblockOracleSample {
    SuperblockExtractedFeatures feats;

    // Exact closed-loop VP9 RD cost J = SSE + lambda * R_bits for ALL 169 geometric blocks
    // inside this 64x64 Superblock (evaluated at best filter/tx/mv)!
    float geom_best_rd_cost[kNumSbGeomBlocks];

    // Exact partition signaling bit cost scaled by lambda at 64x64, 32x32, 16x16
    float part_signal_rd_cost[3][4]; // [level 0..2][NONE, HORZ, VERT, SPLIT]

    // Provably globally optimal Superblock RD cost J* from Exact Bottom-Up Tree DP!
    float oracle_optimal_tree_rd_cost;
    uint8_t oracle_part_64;
    uint8_t oracle_part_32[4];
    uint8_t oracle_part_16[16];

    // Counterfactual filter RD costs on the 16 16x16 macroblocks: [mb 0..15][filter 0..2]
    float mb_filter_rd_cost[16][3];

    // Counterfactual subpel search radius RD costs (including search compute penalty or pure RD):
    // [mb 0..15][radius 0=0pt, 1=qpel_5pt, 2=epel_9pt]
    float mb_radius_rd_cost[16][3];

    // Counterfactual transform size RD costs on 16x16/32x32 blocks: [mb 0..15][tx 0..3]
    float mb_tx_rd_cost[16][4];

    // H.264 quarter-pel phases on the 16 macroblocks for Wiener-to-VP9 LUT verification
    uint8_t mb_qpel_phase_x[16];
    uint8_t mb_qpel_phase_y[16];
    uint8_t mb_freq_band[16];
    uint8_t mb_is_inter[16];

    // v3 frame-role, libvpx counterfactual & QP-band tags
    uint8_t is_boosted_frame = 0;
    uint8_t has_libvpx_cf = 0;
    uint8_t qp_band = 1;
    uint8_t reserved_pad = 0;
};

// Stage 1b: Extracts H.264 6-tap Wiener residuals + 24 multiscale Superblock features on GPU
void gpu_extract_frame_sb_features(
    int device_id,
    cudaStream_t stream,
    const FrameCompressedIR& cur_frame,
    const FrameCompressedIR* ref_frame,
    int base_vp9_qindex,
    std::vector<SuperblockExtractedFeatures>& out_sb_feats);

// Zero-allocation device-to-device Stage 1b feature extraction on caller stream
void gpu_extract_frame_sb_features_device(
    int device_id,
    cudaStream_t stream,
    const uint8_t* d_cur_y,
    int cur_y_stride,
    const uint8_t* d_ref_y,
    int ref_y_stride,
    int valid_w,
    int valid_h,
    int b4_cols,
    int b4_rows,
    int sb_cols,
    int sb_rows,
    int base_vp9_qindex,
    SubBlock4x4Meta* d_blocks_4x4,
    SuperblockExtractedFeatures* d_out_sb_feats,
    const int8_t* d_b4_ref_dist_l0 = nullptr,
    int target_dist_last = 0,
    int poc_per_pts = 1,
    int source_codec = 0);

// Per-8x8 MI cell counterfactual ground-truth anchor from libvpx reference encode
struct LibvpxMiCounterfactual {
    uint8_t bsize = 6;          // VP9 BLOCK_SIZE enum (BLOCK_4X4=0 .. BLOCK_64X64=12)
    uint8_t interp_filter = 0;  // EIGHTTAP=0, EIGHTTAP_SMOOTH=1, EIGHTTAP_SHARP=2, BILINEAR=3
    uint8_t tx_size = 1;        // TX_4X4=0, TX_8X8=1, TX_16X16=2, TX_32X32=3
    uint8_t is_compound = 0;    // 1 if compound bidirectional (LAST + ALTREF/GOLDEN), 0 otherwise
    int16_t mv0_row_q3 = 0;     // Reference 0 (LAST) motion vector row (Y) in 1/8-pel luma units
    int16_t mv0_col_q3 = 0;     // Reference 0 (LAST) motion vector col (X) in 1/8-pel luma units
    int16_t mv1_row_q3 = 0;     // Reference 1 (ALTREF/GOLDEN) MV row (Y) in 1/8-pel luma units
    int16_t mv1_col_q3 = 0;     // Reference 1 (ALTREF/GOLDEN) MV col (X) in 1/8-pel luma units
};
static_assert(sizeof(LibvpxMiCounterfactual) == 12, "LibvpxMiCounterfactual must be 12 bytes");

// Extended per-frame task specification for Dual-Reference + POC-scaled + Counterfactual Oracle RDO
struct OracleFrameTaskSpec {
    int frame_idx = -1;
    int last_ref_idx = -1;
    int alt_ref_idx = -1;
    int cur_pts_idx = 0;
    int last_pts_idx = 0;
    int alt_pts_idx = 0;
    int qindex = 128;
    uint8_t is_boosted_frame = 0;
    uint8_t has_libvpx_cf = 0;
    uint8_t qp_band = 1;
    uint8_t reserved_pad = 0;

    // Optional ARNR-filtered / reconstructed ALTREF luma override (if non-empty, overrides frames[alt_ref_idx].y_plane)
    std::vector<uint8_t> alt_ref_y_override;
    int alt_ref_y_stride = 0;

    // Optional per-8x8 MI counterfactual grid (mi_rows * mi_cols)
    std::vector<LibvpxMiCounterfactual> mi_cf;
};

// Discovery Phase 1: Dual-GPU sharded computation of Exact Ground-Truth VP9 Oracle RDO Tensors
void gpu_compute_oracle_corpus_dual_gpu(
    const MultiGpuManager& gpu_mgr,
    const std::vector<FrameCompressedIR>& frames,
    const std::vector<int>& ref_indices,
    const std::vector<int>& qindices,
    std::vector<SuperblockOracleSample>& out_samples);

void gpu_compute_oracle_corpus_dual_gpu(
    const MultiGpuManager& gpu_mgr,
    const std::vector<FrameCompressedIR>& frames,
    const std::vector<OracleFrameTaskSpec>& tasks,
    std::vector<SuperblockOracleSample>& out_samples);

// Discovery Phase 2: Dual-GPU massive-parallel population evaluation for Flip-Graph Search
class GpuOracleEvaluator {
public:
    GpuOracleEvaluator(const MultiGpuManager& gpu_mgr,
                       const std::vector<SuperblockOracleSample>& corpus);
    ~GpuOracleEvaluator();

    GpuOracleEvaluator(const GpuOracleEvaluator&) = delete;
    GpuOracleEvaluator& operator=(const GpuOracleEvaluator&) = delete;

    // Evaluates a batch of full candidate models across the entire Superblock corpus on 2x GPUs
    void evaluate_partition_batch(
        const BilinearCircuit<24, 4, 20>* c64_batch,
        const BilinearCircuit<24, 4, 20>* c32_batch,
        const BilinearCircuit<24, 4, 20>* c16_batch,
        int batch_size,
        double* out_mean_rd_costs);

    void evaluate_aux_circuits(
        const BilinearCircuit<12, 3, 14>* filter_batch,
        const BilinearCircuit<12, 3, 12>* radius_batch,
        const BilinearCircuit<12, 4, 14>* tx_batch,
        int batch_size,
        double* out_filter_costs,
        double* out_radius_costs,
        double* out_tx_costs);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Production GPU VP9 Encoder Context (one instance per RTX 2080 Ti for single or dual-GPU GOP encoding!)
class GpuVp9EncoderEngine {
public:
    GpuVp9EncoderEngine(int device_id, int width, int height, const DiscoveredTranscodeModel& model);
    ~GpuVp9EncoderEngine();

    GpuVp9EncoderEngine(const GpuVp9EncoderEngine&) = delete;
    GpuVp9EncoderEngine& operator=(const GpuVp9EncoderEngine&) = delete;

    void update_model(const DiscoveredTranscodeModel& model);
    void reset_dpb();

    // Executes Stages 2 & 3 on GPU:
    //   - Uploads source YUV + H.264 compressed-domain metadata
    //   - Evaluates discovered branchless circuits in __constant__ memory
    //   - Runs lockstep Inter Micro-Search + Bit-Exact 8-Tap MC + FDCT + Harmonic RDOQ + IDCT Recon
    //   - Runs Wavefront Bit-Exact Intra Prediction + Hybrid ADST/DCT + Recon
    //   - Runs Normative VP9 Deblocking Loop Filter & updates 8-slot VRAM DPB
    //   - Downloads compact ModeInfo + Morton-ordered quantized tokens to host
    void encode_frame_on_gpu(
        const FrameCompressedIR& src_frame,
        const ScheduledVp9Cmd& sched,
        const FrameQuantSegmentation& seg,
        EncodedVp9FrameData& out_encoded,
        std::vector<uint8_t>* debug_recon_y = nullptr,
        std::vector<uint8_t>* debug_recon_u = nullptr,
        std::vector<uint8_t>* debug_recon_v = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Bit-exactness verification entry point testing CUDA DSP kernels vs libvpx C reference
bool run_cuda_vp9_dsp_bitexact_selftest(int device_id);

} // namespace hcdt
