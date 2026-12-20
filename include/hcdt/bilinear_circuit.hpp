#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>

#ifdef __CUDACC__
#define HCDT_HD __host__ __device__
#else
#define HCDT_HD
#endif

#if defined(_MSC_VER) && !defined(__CUDACC__) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

namespace hcdt {

// Quantized Low-Rank Bilinear Tensor Circuit:
//   y_k(x) = bias[k] + sum_i linear[k][i]*x[i]
//            + sum_{r=0}^{active_rank-1} C[r][k] * (sum_i U[r][i]*x[i]) * (sum_j V[r][j]*x[j])
//
// Properties:
// - 100% branchless in GPU SIMT warps (zero warp divergence!)
// - Discrete small-integer factor matrices U, V in {-4..+4} admit exact algebraic
//   Flip-Graph transformations, Plus-Transitions, and Rank-Reduction (analogous to
//   flip-graph tensor rank reduction for fast matrix multiplication).
template <int NumIn, int NumOut, int MaxRank>
struct BilinearCircuit {
    int32_t active_rank;
    float bias[NumOut];
    float linear[NumOut][NumIn];
    int8_t U[MaxRank][NumIn];
    int8_t V[MaxRank][NumIn];
    float C[MaxRank][NumOut];

    HCDT_HD void clear() {
        active_rank = 0;
        for (int k = 0; k < NumOut; ++k) {
            bias[k] = 0.0f;
            for (int i = 0; i < NumIn; ++i) linear[k][i] = 0.0f;
        }
        for (int r = 0; r < MaxRank; ++r) {
            for (int i = 0; i < NumIn; ++i) {
                U[r][i] = 0;
                V[r][i] = 0;
            }
            for (int k = 0; k < NumOut; ++k) C[r][k] = 0.0f;
        }
    }

    HCDT_HD void evaluate(const float* __restrict__ x, float* __restrict__ out) const {
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int k = 0; k < NumOut; ++k) {
            float acc = bias[k];
#ifdef __CUDA_ARCH__
            #pragma unroll
#endif
            for (int i = 0; i < NumIn; ++i) {
                acc += linear[k][i] * x[i];
            }
            out[k] = acc;
        }

        const int R = (active_rank <= MaxRank) ? active_rank : MaxRank;
        for (int r = 0; r < R; ++r) {
            float u_dot = 0.0f;
            float v_dot = 0.0f;
#ifdef __CUDA_ARCH__
            #pragma unroll
#endif
            for (int i = 0; i < NumIn; ++i) {
                u_dot += static_cast<float>(U[r][i]) * x[i];
                v_dot += static_cast<float>(V[r][i]) * x[i];
            }
            const float prod = u_dot * v_dot;
#ifdef __CUDA_ARCH__
            #pragma unroll
#endif
            for (int k = 0; k < NumOut; ++k) {
                out[k] += C[r][k] * prod;
            }
        }
    }

    HCDT_HD void evaluate_normalized(const float* __restrict__ x,
                                     float* __restrict__ out,
                                     int& top1,
                                     int& top2,
                                     float& norm_margin) const {
        evaluate(x, out);
        int b1 = 0;
        int b2 = (NumOut > 1) ? 1 : 0;
        if (NumOut > 1 && out[1] > out[0]) {
            b1 = 1;
            b2 = 0;
        }
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int k = 2; k < NumOut; ++k) {
            const float v = out[k];
            if (v > out[b1]) {
                b2 = b1;
                b1 = k;
            } else if (v > out[b2]) {
                b2 = k;
            }
        }
        top1 = b1;
        top2 = b2;

        float sum_sq = 0.0f;
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int k = 0; k < NumOut; ++k) {
            sum_sq += out[k] * out[k];
        }
        const float mean_sq_out = sum_sq * (1.0f / static_cast<float>(NumOut));
        norm_margin = (out[b1] - out[b2]) / sqrtf(mean_sq_out + 1e-4f);
    }

    HCDT_HD int argmax(const float* __restrict__ x) const {
        float logits[NumOut];
        evaluate(x, logits);
        int best = 0;
        float best_val = logits[0];
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int k = 1; k < NumOut; ++k) {
            if (logits[k] > best_val) {
                best_val = logits[k];
                best = k;
            }
        }
        return best;
    }

    int count_nonzero_factors() const {
        int nnz = 0;
        for (int r = 0; r < active_rank; ++r) {
            for (int i = 0; i < NumIn; ++i) {
                nnz += (U[r][i] != 0) ? 1 : 0;
                nnz += (V[r][i] != 0) ? 1 : 0;
            }
        }
        return nnz;
    }
};

struct GopAltRefParams {
    int32_t arf_interval;             // Optimal lookahead GOP length (e.g. 6..12)
    int32_t arf_qindex_boost;         // Negative q_index delta for promoted AltRef frame
    int32_t golden_qindex_boost;      // Negative q_index delta for Golden keyframes/refresh
    float max_intra_ratio_for_arf;    // Suppresses ARF across scene cuts / high-intra bursts
    float max_mv_accel_for_arf;       // Prefers steady motion anchor frames
    float steady_bonus_weight;        // Scoring weight for low MV acceleration + high skip
};

struct DiscoveryTelemetry {
    uint64_t total_superblocks_evaluated = 0;
    uint64_t total_circuit_evaluations = 0;
    uint64_t accepted_flips = 0;
    uint64_t accepted_plus_moves = 0;
    uint64_t successful_rank_reductions = 0;
    int32_t initial_total_rank = 0;
    int32_t final_reduced_rank = 0;
    double oracle_mean_rd_cost = 0.0;
    double naive_1to1_mean_rd_cost = 0.0;
    double heuristic_var_mean_rd_cost = 0.0;
    double discovered_mean_rd_cost = 0.0;
    double regret_reduction_vs_naive_pct = 0.0;
    double regret_reduction_vs_heuristic_pct = 0.0;
    double search_wall_time_sec = 0.0;
    uint64_t libvpx_counterfactual_sbs = 0;
    uint64_t boosted_role_sbs = 0;
    int32_t boosted_initial_rank = 0;
    int32_t boosted_final_rank = 0;
    double boosted_oracle_mean_rd = 0.0;
    double boosted_discovered_mean_rd = 0.0;
    double hil_calibrated_speedup = 0.0;
    double hil_calibrated_bdrate_pct = 0.0;
    double closed_loop_gpu_bdrate_gain_pct = 0.0;
};

struct GuidanceThresholds {
    // Level 0 = 64x64, Level 1 = 32x32, Level 2 = 16x16
    // norm_margin >= tau_hard -> lock Top-1; norm_margin >= tau_soft -> Top-2 shortlist
    float part_tau_hard[3] = {1.35f, 1.25f, 1.15f};
    float part_tau_soft[3] = {0.55f, 0.50f, 0.45f};
    float mv_radius_tau_hard = 1.10f;
    float filter_tau_hard = 1.15f;
    float filter_tau_soft = 0.45f;
    float tx_tau_hard = 1.15f;

    // v3 role-aware ([0=Normal, 1=Boosted][0=64, 1=32, 2=16]), action-asymmetric & QP-band thresholds
    float part_tau_hard_none[2][3] = {{1.55f, 1.45f, 1.35f}, {1.85f, 1.70f, 1.55f}};
    float part_tau_hard_split[2][3] = {{1.60f, 1.50f, 1.45f}, {1.90f, 1.75f, 1.65f}};
    float part_tau_soft_role[2][3] = {{0.55f, 0.45f, 0.35f}, {0.65f, 0.55f, 0.45f}};
    float none_max_mv_var[3] = {1.2f, 1.8f, 3.2f};
    float qp_band_tau_scale[4] = {1.10f, 1.00f, 0.92f, 0.85f};
};

// Complete GPU-resident constant-memory model (~14.6 KB < 64 KB CUDA __constant__ limit!)
struct DiscoveredTranscodeModel {
    uint32_t magic = 0x48435639; // "HCV9"
    uint32_t version = 3;
    uint32_t source_codec = 0;   // 0=H264, 1=H265, 2=AV1 (SourceCodecKind)

    // 1. Hierarchical 3-level Superblock partition circuits (24 -> 4: NONE, HORZ, VERT, SPLIT)
    BilinearCircuit<24, 4, 20> part_64x64;
    BilinearCircuit<24, 4, 20> part_32x32;
    BilinearCircuit<24, 4, 20> part_16x16;

    // 2. Switchable 8-tap filter selection circuit (12 -> 3: EIGHTTAP, SMOOTH, SHARP)
    BilinearCircuit<12, 3, 14> interp_filter;

    // 3. Sub-pixel diamond micro-refinement radius circuit (12 -> 3: 0=none, 1=qpel, 2=hpel+epel)
    BilinearCircuit<12, 3, 12> subpel_radius;

    // 4. Transform size circuit (12 -> 4: TX_4X4, TX_8X8, TX_16X16, TX_32X32)
    BilinearCircuit<12, 4, 14> tx_size;

    // 4b. Boosted ARF/GF role-specialized circuits (v3)
    uint32_t has_boosted_circuits = 0;
    BilinearCircuit<24, 4, 20> boosted_part_64x64;
    BilinearCircuit<24, 4, 20> boosted_part_32x32;
    BilinearCircuit<24, 4, 20> boosted_part_16x16;
    BilinearCircuit<12, 3, 14> boosted_interp_filter;
    BilinearCircuit<12, 3, 12> boosted_subpel_radius;
    BilinearCircuit<12, 4, 14> boosted_tx_size;

    // 5. Discovered 16-phase Wiener-6tap -> VP9 8-tap spectral transfer prior
    //    Indexed by [qpel_phase_y 0..3][qpel_phase_x 0..3][freq_band 0..3] -> filter {0,1,2}
    uint8_t wiener_phase_filter_lut[4][4][4];

    // 6. Discovered Double-Quantization Harmonic Alignment LUT:
    //    H.264 QP [0..51] -> optimal VP9 q_index [0..255] + DC/AC rounding bias permille
    uint8_t h264_qp_to_vp9_qindex[52];
    uint16_t deadzone_round_dc_permille[4]; // per TX_SIZE (e.g. 460 = 0.460 * qstep)
    uint16_t deadzone_round_ac_permille[4]; // per TX_SIZE (e.g. 385 = 0.385 * qstep)

    // 7. Segment quantization activity weight (balances H.264 MB dQP vs spatial log-variance)
    float seg_spatial_var_weight;

    // 8. Compressed-domain GOP & AltRef promotion parameters
    GopAltRefParams gop;

    // 9. Calibrated scale-invariant norm_margin confidence & shortlist thresholds
    GuidanceThresholds thresholds;

    // Discovery provenance & exact RD verification telemetry
    DiscoveryTelemetry telemetry;
};

static_assert(sizeof(DiscoveredTranscodeModel) < 20000, "Fits CUDA __constant__ memory");

bool save_discovered_model_binary(const DiscoveredTranscodeModel& model, const std::string& path);
bool load_discovered_model_binary(DiscoveredTranscodeModel& model, const std::string& path);
bool save_discovered_model_json(const DiscoveredTranscodeModel& model, const std::string& path);
void print_discovered_model_report(const DiscoveredTranscodeModel& model);

// Baseline models for rigorous head-to-head scientific comparison
DiscoveredTranscodeModel make_naive_1to1_baseline_model();
DiscoveredTranscodeModel make_handcrafted_heuristic_baseline_model();

} // namespace hcdt
