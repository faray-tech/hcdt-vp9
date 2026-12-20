#pragma once

#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/ir_compressed.hpp"
#include <cstdint>
#include <vector>

namespace hcdt {

struct FrameQuantSegmentation {
    bool enabled = false;
    int num_active_segments = 1;       // 1..8
    int base_qindex = 128;             // [0..255]
    int y_dc_delta_q = 0;
    int uv_dc_delta_q = 0;
    int uv_ac_delta_q = 0;

    int16_t seg_qindex_delta[8] = {0}; // Signed delta from base_qindex per segment
    uint8_t seg_abs_qindex[8] = {0};   // Effective clamped q_index [0..255]
    uint8_t seg_tree_probs[7] = {128, 128, 128, 128, 128, 128, 128};

    // Per-8x8 ModeInfo cell segment assignment (mi_rows * mi_cols)
    std::vector<uint8_t> mi_segment_ids;
};

// Solves exact 1D K-Medoids / K-Means Weighted Dynamic Programming (K <= 8)
// over per-MB H.264 QP + spatial variance activity to map arbitrary per-MB dQPs
// into VP9's 8-segment quantization architecture with Harmonic Step Alignment.
FrameQuantSegmentation solve_optimal_vp9_segments_dp(
    const FrameCompressedIR& frame,
    const DiscoveredTranscodeModel& model,
    int target_qindex_offset = 0);

// Computes the VP9 Lagrangian RD multiplier lambda (in SSE per 256-th bit units
// or floating-point bits) matching VP9's quantizer lookup tables.
double compute_vp9_rd_lambda_bits(int qindex);
int h264_qp_to_nominal_vp9_qindex(int qp_h264);

} // namespace hcdt
