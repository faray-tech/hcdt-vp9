#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4068)
#endif
#include "hcdt/common.hpp"
#include "hcdt/flip_graph_search.hpp"
#include "hcdt/quant_segment_dp.hpp"
#include "hcdt/gop_altref_scheduler.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/libvpx_guided_encoder.hpp"
#include "hcdt/transcoder.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
#include "vp9/common/vp9_quant_common.h"
}

namespace hcdt {

namespace {

enum class MoveKind : uint8_t {
    ContinuousPolish = 0,
    SparseFactor     = 1,
    AlgebraicFlip    = 2,
    PlusTransition   = 3
};

inline int8_t clamp_i8_factor(int v) {
    return static_cast<int8_t>(v < -8 ? -8 : (v > 8 ? 8 : v));
}

void save_checkpoint_atomic(const DiscoveredTranscodeModel& model, const std::string& ckpt_path) {
    if (ckpt_path.empty()) return;
    std::error_code ec;
    const std::filesystem::path dst(ckpt_path);
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::string tmp = ckpt_path + ".tmp";
    if (save_discovered_model_binary(model, tmp)) {
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::copy_file(tmp, dst, std::filesystem::copy_options::overwrite_existing, ec);
            std::filesystem::remove(tmp, ec);
        }
    }
}

// 4-point Bjontegaard Delta-Rate (%) of tst vs ref (negative = bitrate savings at equal PSNR)
double compute_bjontegaard_bd_rate_4pt(
    const double ref_rate[4], const double ref_psnr[4],
    const double tst_rate[4], const double tst_psnr[4]) {
    struct Pt { double p; double lr; };
    Pt r[4], t[4];
    for (int i = 0; i < 4; ++i) {
        if (ref_rate[i] <= 0.0 || tst_rate[i] <= 0.0) return 999.0;
        r[i] = {ref_psnr[i], std::log10(ref_rate[i])};
        t[i] = {tst_psnr[i], std::log10(tst_rate[i])};
    }
    std::sort(r, r + 4, [](const Pt& a, const Pt& b) { return a.p < b.p; });
    std::sort(t, t + 4, [](const Pt& a, const Pt& b) { return a.p < b.p; });
    for (int i = 1; i < 4; ++i) {
        if (r[i].p <= r[i - 1].p + 1e-4) r[i].p = r[i - 1].p + 1e-3;
        if (t[i].p <= t[i - 1].p + 1e-4) t[i].p = t[i - 1].p + 1e-3;
    }

    const double p_lo = std::max(r[0].p, t[0].p);
    const double p_hi = std::min(r[3].p, t[3].p);
    if (p_hi <= p_lo + 0.05) {
        const double mr = 0.25 * (r[0].lr + r[1].lr + r[2].lr + r[3].lr);
        const double mt = 0.25 * (t[0].lr + t[1].lr + t[2].lr + t[3].lr);
        const double mp_r = 0.25 * (r[0].p + r[1].p + r[2].p + r[3].p);
        const double mp_t = 0.25 * (t[0].p + t[1].p + t[2].p + t[3].p);
        const double slope = (r[3].lr - r[0].lr) / std::max(0.5, r[3].p - r[0].p);
        const double diff = (mt - mr) - slope * (mp_t - mp_r);
        return (std::pow(10.0, std::clamp(diff, -1.0, 1.0)) - 1.0) * 100.0;
    }

    auto eval_pchip = [](const Pt pts[4], double x) -> double {
        int seg = 0;
        if (x >= pts[2].p) seg = 2;
        else if (x >= pts[1].p) seg = 1;
        double h[3], d[3], m[4];
        for (int i = 0; i < 3; ++i) {
            h[i] = pts[i + 1].p - pts[i].p;
            d[i] = (pts[i + 1].lr - pts[i].lr) / h[i];
        }
        m[0] = d[0];
        m[3] = d[2];
        for (int i = 1; i <= 2; ++i) {
            m[i] = (d[i - 1] * d[i] > 0.0)
                ? (2.0 * d[i - 1] * d[i] / (d[i - 1] + d[i]))
                : 0.0;
        }
        const double s = (x - pts[seg].p) / h[seg];
        const double s2 = s * s, s3 = s2 * s;
        return (2.0 * s3 - 3.0 * s2 + 1.0) * pts[seg].lr +
               (s3 - 2.0 * s2 + s) * h[seg] * m[seg] +
               (-2.0 * s3 + 3.0 * s2) * pts[seg + 1].lr +
               (s3 - s2) * h[seg] * m[seg + 1];
    };

    constexpr int kQuadN = 64;
    const double dx = (p_hi - p_lo) / kQuadN;
    double acc = 0.0;
    for (int i = 0; i <= kQuadN; ++i) {
        const double x = p_lo + i * dx;
        const double w = (i == 0 || i == kQuadN) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
        acc += w * (eval_pchip(t, x) - eval_pchip(r, x));
    }
    const double avg_log_diff = (acc * dx / 3.0) / (p_hi - p_lo);
    return (std::pow(10.0, std::clamp(avg_log_diff, -1.0, 1.0)) - 1.0) * 100.0;
}

template <int N>
int count_vec_nnz(const int8_t (&v)[N]) {
    int c = 0;
    for (int i = 0; i < N; ++i) {
        c += (v[i] != 0) ? 1 : 0;
    }
    return c;
}

template <int N>
bool is_vec_zero(const int8_t (&v)[N]) {
    for (int i = 0; i < N; ++i) {
        if (v[i] != 0) return false;
    }
    return true;
}

// Seed a single sparse integer factor vector with 1..3 interpretable nonzero entries in {-3..+3}
template <int NumIn>
void seed_sparse_vec(int8_t (&vec)[NumIn], std::mt19937_64& rng, int max_nnz = 3) {
    for (int i = 0; i < NumIn; ++i) vec[i] = 0;
    std::uniform_int_distribution<int> nnz_dist(1, std::max(1, max_nnz));
    std::uniform_int_distribution<int> idx_dist(0, NumIn - 1);
    static constexpr int kVals[6] = {-2, -1, -1, 1, 1, 2};
    std::uniform_int_distribution<int> val_dist(0, 5);
    const int k = nnz_dist(rng);
    for (int t = 0; t < k; ++t) {
        vec[idx_dist(rng)] = static_cast<int8_t>(kVals[val_dist(rng)]);
    }
    if (is_vec_zero(vec)) {
        vec[idx_dist(rng)] = 1;
    }
}

// Domain-structured sparse bilinear seeds for Partition circuits (24 features)
void set_structured_part_term(
    BilinearCircuit<24, 4, 20>& c,
    int r,
    int pattern_id,
    SourceCodecKind codec = SourceCodecKind::H264) {
    for (int i = 0; i < 24; ++i) {
        c.U[r][i] = 0;
        c.V[r][i] = 0;
    }
    for (int k = 0; k < 4; ++k) c.C[r][k] = 0.0f;

    const int mod_n = (codec == SourceCodecKind::VP9) ? 20 : 16;
    switch (pattern_id % mod_n) {
        case 0: // (horz_bisect_mv_jump - horz_half_internal_v) * horz_bisect_mv_jump -> HORZ vs SPLIT
            c.U[r][1] = 2; c.U[r][4] = -2; c.V[r][1] = 1; break;
        case 1: // (vert_bisect_mv_jump - vert_half_internal_v) * vert_bisect_mv_jump -> VERT vs SPLIT
            c.U[r][2] = 2; c.U[r][5] = -2; c.V[r][2] = 1; break;
        case 2: // res_horz_asym^2 -> symmetric magnitude of top/bottom residual imbalance
            c.U[r][15] = 2; c.V[r][15] = 2; break;
        case 3: // res_vert_asym^2 -> symmetric magnitude of left/right residual imbalance
            c.U[r][16] = 2; c.V[r][16] = 2; break;
        case 4: // src_aspect_aniso * (horz_jump - vert_jump)
            c.U[r][10] = 2; c.V[r][1] = 1; c.V[r][2] = -1; break;
        case 5: // quad_diag_saddle * mv_var_log -> pure 4-quadrant SPLIT signature
            c.U[r][3] = 2; c.V[r][0] = 1; break;
        case 6: // mv_var_log * vp9_lambda_log -> rate-adaptive split threshold scaling
            c.U[r][0] = 1; c.U[r][9] = 1; c.V[r][22] = 1; break;
        case 7: // wiener_res_log * (1 + res_high_freq_ratio)
            c.U[r][14] = 1; c.V[r][17] = 2; break;
        case 8: // skip_fraction * (skip_fraction - mv_var_log) -> strong 64x64/32x32 NONE lock
            c.U[r][12] = 2; c.V[r][12] = 2; c.V[r][0] = -1; break;
        case 9: // horz_edge_contrast * horz_bisect_mv_jump -> aligned luma edge + motion jump
            c.U[r][19] = 1; c.V[r][1] = 2; break;
        case 10: // vert_edge_contrast * vert_bisect_mv_jump
            c.U[r][20] = 1; c.V[r][2] = 2; break;
        case 11: // max_cross_mv_shear * src_part_density
            c.U[r][8] = 1; c.V[r][9] = 1; break;
        case 12: // (affine_div_zoom + affine_curl_rot) * spatial_tex_var_log
            c.U[r][6] = 1; c.U[r][7] = 1; c.V[r][18] = 1; break;
        case 13: // intra_fraction * spatial_tex_var_log
            c.U[r][11] = 2; c.V[r][18] = 1; break;
        case 14: // mvjump_over_lambda * (horz_jump + vert_jump - saddle)
            c.U[r][23] = 1; c.V[r][1] = 1; c.V[r][2] = 1; c.V[r][3] = -1; break;
        case 16: // VP9 transrate coarsening: (vp9_lambda_log - h264_qp_norm) * src_part_density
            c.U[r][22] = 2; c.U[r][21] = -2; c.V[r][9] = 2; break;
        case 17: // VP9 1-level rectangular lock: src_aspect_aniso * src_part_density
            c.U[r][10] = 2; c.V[r][9] = 2; break;
        case 18: // VP9 skip-quadtree homomorphism: (src_part_density - skip_fraction) * (mv_var_log + src_part_density)
            c.U[r][9] = 2; c.U[r][12] = -2; c.V[r][0] = 1; c.V[r][9] = 1; break;
        case 19: // VP9 bitrate-reduction merge gate: (vp9_lambda_log - h264_qp_norm) * (skip_fraction - wiener_res_log)
            c.U[r][22] = 2; c.U[r][21] = -2; c.V[r][12] = 2; c.V[r][14] = -1; break;
        default: // h264_qp_norm * src_part_density
            c.U[r][21] = 1; c.V[r][9] = 2; break;
    }
}

// Codec-aware warm-start seed exploiting 1:1 VP9 64x64 quadtree homomorphism + downward transrating coarsening
DiscoveredTranscodeModel make_vp9_transrate_warm_seed_model() {
    DiscoveredTranscodeModel m = make_handcrafted_heuristic_baseline_model();
    m.version = 3;
    m.source_codec = static_cast<uint32_t>(SourceCodecKind::VP9);

    auto setup_vp9_part = [](BilinearCircuit<24, 4, 20>& c, float none_bias, float split_thresh) {
        c.clear();
        // NONE (0): native VP9 NONE has src_part_density==0; downward transrating (lambda > src_qp) coarsens further
        c.bias[0]        = none_bias;
        c.linear[0][0]   = -1.15f; // mv_var_log
        c.linear[0][9]   = -1.85f; // src_part_density (0 for VP9 NONE, 0.75 HORZ/VERT, >=1.5 SPLIT)
        c.linear[0][12]  =  0.90f; // skip_fraction
        c.linear[0][14]  = -0.35f; // wiener_res_log
        c.linear[0][21]  = -0.45f; // -h264_qp_norm
        c.linear[0][22]  =  0.55f; // +vp9_lambda_log (coarsen when q_dst > q_src)

        // HORZ (1): VP9 64x32 / 32x16 / 16x8 has src_aspect_aniso == +1.0, src_part_density == 0.75
        c.bias[1]        =  0.15f;
        c.linear[1][1]   =  1.05f; // horz_bisect_mv_jump
        c.linear[1][4]   = -0.85f; // horz_half_internal_v
        c.linear[1][10]  =  1.75f; // +src_aspect_aniso

        // VERT (2): VP9 32x64 / 16x32 / 8x16 has src_aspect_aniso == -1.0, src_part_density == 0.75
        c.bias[2]        =  0.15f;
        c.linear[2][2]   =  1.05f; // vert_bisect_mv_jump
        c.linear[2][5]   = -0.85f; // vert_half_internal_v
        c.linear[2][10]  = -1.75f; // -src_aspect_aniso

        // SPLIT (3): VP9 split has src_part_density >= 1.50; suppress redundant splits when q_dst >> q_src
        c.bias[3]        = -split_thresh;
        c.linear[3][0]   =  0.95f; // mv_var_log
        c.linear[3][3]   =  0.85f; // quad_diag_saddle
        c.linear[3][9]   =  1.65f; // src_part_density
        c.linear[3][21]  =  0.45f; // +h264_qp_norm
        c.linear[3][22]  = -0.50f; // -vp9_lambda_log
    };

    setup_vp9_part(m.part_64x64, 2.55f, 1.75f);
    setup_vp9_part(m.part_32x32, 2.30f, 1.90f);
    setup_vp9_part(m.part_16x16, 2.70f, 2.35f);
    m.boosted_part_64x64 = m.part_64x64;
    m.boosted_part_32x32 = m.part_32x32;
    m.boosted_part_16x16 = m.part_16x16;
    return m;
}

DiscoveredTranscodeModel make_vp8_warm_seed_model() {
    DiscoveredTranscodeModel m = make_handcrafted_heuristic_baseline_model();
    m.version = 3;
    m.source_codec = static_cast<uint32_t>(SourceCodecKind::VP8);

    auto setup_vp8_part = [](BilinearCircuit<24, 4, 20>& c, float none_bias, float split_thresh) {
        c.clear();
        c.bias[0] = none_bias;
        c.linear[0][0]  = -1.20f; // -mv_var_log
        c.linear[0][9]  = -0.95f; // -src_part_density (SPLITMV / 4x4 MBs resist merging)
        c.linear[0][12] =  1.05f; // +skip_fraction
        c.linear[0][14] = -0.35f; // -wiener_res_log
        c.linear[0][22] =  0.40f; // +vp9_lambda_log

        c.bias[1] = 0.15f;
        c.linear[1][1]  =  1.10f; // horz_bisect_mv_jump
        c.linear[1][4]  = -0.90f; // horz_half_internal_v

        c.bias[2] = 0.15f;
        c.linear[2][2]  =  1.10f; // vert_bisect_mv_jump
        c.linear[2][5]  = -0.90f; // vert_half_internal_v

        c.bias[3] = -split_thresh;
        c.linear[3][0]  =  1.00f; // mv_var_log
        c.linear[3][3]  =  0.90f; // quad_diag_saddle
        c.linear[3][9]  =  0.85f; // src_part_density
    };

    setup_vp8_part(m.part_64x64, 2.30f, 1.45f);
    setup_vp8_part(m.part_32x32, 2.05f, 1.65f);
    setup_vp8_part(m.part_16x16, 2.55f, 2.20f);
    m.boosted_part_64x64 = m.part_64x64;
    m.boosted_part_32x32 = m.part_32x32;
    m.boosted_part_16x16 = m.part_16x16;
    return m;
}

// Domain-structured sparse bilinear seeds for Auxiliary 12-feature MB circuits
template <int NumOut, int MaxRank>
void set_structured_aux_term(BilinearCircuit<12, NumOut, MaxRank>& c, int r, int pattern_id) {
    for (int i = 0; i < 12; ++i) {
        c.U[r][i] = 0;
        c.V[r][i] = 0;
    }
    for (int k = 0; k < NumOut; ++k) c.C[r][k] = 0.0f;

    switch (pattern_id % 10) {
        case 0: // (qpel_is_half_x + qpel_is_half_y) * high_freq_ratio -> Wiener 6-tap vs SHARP/SMOOTH
            c.U[r][0] = 2; c.U[r][2] = 2; c.V[r][7] = 2; break;
        case 1: // (qpel_is_quarter_x + qpel_is_quarter_y) * high_freq_ratio -> bilinear qpel attenuation
            c.U[r][1] = 2; c.U[r][3] = 2; c.V[r][7] = 2; break;
        case 2: // (qpel_is_quarter_x + qpel_is_quarter_y) * wiener_res_log -> subpel diamond gain
            c.U[r][1] = 1; c.U[r][3] = 1; c.V[r][6] = 2; break;
        case 3: // local_mv_var_log * mv_mag_log -> search radius need
            c.U[r][5] = 2; c.V[r][4] = 1; break;
        case 4: // spatial_grad_log * high_freq_ratio -> TX_4X4 vs TX_16X16/TX_32X32
            c.U[r][8] = 2; c.V[r][7] = 2; break;
        case 5: // src_block_size_log * (1 - local_mv_var_log) -> large TX affinity
            c.U[r][9] = 2; c.V[r][5] = -1; c.V[r][10] = 1; break;
        case 6: // wiener_res_log * vp9_lambda_log -> lambda-scaled RDO tradeoff
            c.U[r][6] = 1; c.V[r][11] = 1; break;
        case 7: // h264_qp_norm * spatial_grad_log
            c.U[r][10] = 2; c.V[r][8] = 1; break;
        case 8: // half-pel x * half-pel y (center (2,2) 2D 6-tap Wiener phase!)
            c.U[r][0] = 2; c.V[r][2] = 2; break;
        default: // mv_mag_log * vp9_lambda_log
            c.U[r][4] = 1; c.V[r][11] = 2; break;
    }
}

// Exact Algebraic Bilinear Flip & Shared-Factor Kauers-Moosbauer Move on two rank-1 components r1 != r2:
//   1. Exact Shared-Factor Flip (Delta Q(x) === 0 for arbitrary C1, C2 in R^K!):
//      Using symmetry (u.x)(v.x) === (v.x)(u.x), if U[r2] == sigma * U[r1] (sigma in {-1, +1}), then
//        (u1.x)((v1 + s*v2).x)*C1 + (sigma*u1.x)(v2.x)*(C2 - sigma*s*C1) === (u1.x)(v1.x)*C1 + (u2.x)(v2.x)*C2
//      identically across all K logits!
//   2. Symmetric Bilinear Pivot:
//        (u1.x)(v1.x) + (u2.x)(v2.x) = ((u1 + s*u2).x)(v1.x) + (u2.x)((v2 - s*v1).x)
//      with overflow-free s in {-3,-2,-1,+1,+2,+3} and channel-aligned C projection.
template <int NumIn, int NumOut, int MaxRank>
bool apply_algebraic_bilinear_flip(
    BilinearCircuit<NumIn, NumOut, MaxRank>& c,
    std::mt19937_64& rng) {

    if (c.active_rank < 2) return false;
    const int R = c.active_rank;

    auto match_collinear_sign = [](const int8_t (&a)[NumIn], const int8_t (&b)[NumIn]) -> int {
        bool eq_pos = true, eq_neg = true, any_nz = false;
        for (int i = 0; i < NumIn; ++i) {
            if (a[i] != 0 || b[i] != 0) any_nz = true;
            if (a[i] != b[i]) eq_pos = false;
            if (a[i] != -b[i]) eq_neg = false;
        }
        if (!any_nz) return 0;
        return eq_pos ? 1 : (eq_neg ? -1 : 0);
    };

    // 1. Prefer exact Delta Q(x) === 0 shared-factor flip when a shared factor pair exists
    if ((rng() % 100ULL) < 65ULL) {
        const int start = static_cast<int>(rng() % static_cast<uint64_t>(R));
        for (int dr1 = 0; dr1 < R; ++dr1) {
            const int r1 = (start + dr1) % R;
            for (int dr2 = 1; dr2 < R; ++dr2) {
                const int r2 = (r1 + dr2) % R;
                int sigma = 0;
                bool share_u = true;
                bool swap_r2 = false;
                if ((sigma = match_collinear_sign(c.U[r1], c.U[r2])) != 0) {
                    share_u = true; swap_r2 = false;
                } else if ((sigma = match_collinear_sign(c.V[r1], c.V[r2])) != 0) {
                    share_u = false; swap_r2 = false;
                } else if ((sigma = match_collinear_sign(c.U[r1], c.V[r2])) != 0) {
                    share_u = true; swap_r2 = true;
                } else if ((sigma = match_collinear_sign(c.V[r1], c.U[r2])) != 0) {
                    share_u = false; swap_r2 = true;
                }
                if (sigma == 0) continue;

                if (swap_r2) {
                    for (int i = 0; i < NumIn; ++i) std::swap(c.U[r2][i], c.V[r2][i]);
                }
                int8_t (&free1)[NumIn] = *(share_u ? &c.V[r1] : &c.U[r1]);
                const int8_t (&free2)[NumIn] = *(share_u ? &c.V[r2] : &c.U[r2]);

                int best_s = 0;
                int best_gain = -1000;
                const int s_rot = static_cast<int>(rng() % 6ULL);
                static constexpr int kStepVals[6] = {-3, -2, -1, 1, 2, 3};
                for (int si = 0; si < 6; ++si) {
                    const int s = kStepVals[(si + s_rot) % 6];
                    bool ok = true;
                    int gain = 0;
                    for (int i = 0; i < NumIn; ++i) {
                        const int v_new = static_cast<int>(free1[i]) + s * static_cast<int>(free2[i]);
                        if (v_new < -8 || v_new > 8) { ok = false; break; }
                        gain += ((free1[i] != 0 ? 1 : 0) - (v_new != 0 ? 1 : 0)) * 4;
                    }
                    if (!ok) continue;
                    if (std::abs(s) > 2) gain -= 1;
                    if (gain > best_gain) { best_gain = gain; best_s = s; }
                }
                if (best_s == 0) continue;

                for (int i = 0; i < NumIn; ++i) {
                    free1[i] = static_cast<int8_t>(static_cast<int>(free1[i]) + best_s * static_cast<int>(free2[i]));
                }
                const float c_scale = static_cast<float>(sigma * best_s);
                for (int k = 0; k < NumOut; ++k) {
                    c.C[r2][k] -= c_scale * c.C[r1][k];
                }
                if (is_vec_zero(c.U[r1]) || is_vec_zero(c.V[r1])) {
                    for (int k = 0; k < NumOut; ++k) c.C[r1][k] = 0.0f;
                }
                if (is_vec_zero(c.U[r2]) || is_vec_zero(c.V[r2])) {
                    for (int k = 0; k < NumOut; ++k) c.C[r2][k] = 0.0f;
                }
                return true;
            }
        }
    }

    // 2. General symmetric bilinear flip with strict [-8..+8] non-clamping step selection
    std::uniform_int_distribution<int> r_dist(0, R - 1);
    const int r1 = r_dist(rng);
    int r2 = r_dist(rng);
    if (r2 == r1) r2 = (r1 + 1) % R;

    if ((rng() & 4ULL) != 0ULL) {
        // Exact rank-1 factor transpose symmetry: (u2.x)(v2.x) === (v2.x)(u2.x)
        for (int i = 0; i < NumIn; ++i) std::swap(c.U[r2][i], c.V[r2][i]);
    }

    const bool transpose_dir = ((rng() & 1ULL) != 0ULL);
    float dot = 0.0f, n1 = 0.0f, n2 = 0.0f;
    for (int k = 0; k < NumOut; ++k) {
        dot += c.C[r1][k] * c.C[r2][k];
        n1 += c.C[r1][k] * c.C[r1][k];
        n2 += c.C[r2][k] * c.C[r2][k];
    }
    if (dot < 0.0f && n1 > 1e-8f && n2 > 1e-8f) {
        for (int i = 0; i < NumIn; ++i) c.V[r2][i] = static_cast<int8_t>(-c.V[r2][i]);
        for (int k = 0; k < NumOut; ++k) c.C[r2][k] = -c.C[r2][k];
    }

    int best_s = 0;
    int best_sparsity_gain = -1000;
    for (int s : {-3, -2, -1, 1, 2, 3}) {
        int gain = 0;
        bool overflow = false;
        for (int i = 0; i < NumIn; ++i) {
            const int a_new = transpose_dir
                ? (static_cast<int>(c.V[r1][i]) + s * static_cast<int>(c.V[r2][i]))
                : (static_cast<int>(c.U[r1][i]) + s * static_cast<int>(c.U[r2][i]));
            const int b_new = transpose_dir
                ? (static_cast<int>(c.U[r2][i]) - s * static_cast<int>(c.U[r1][i]))
                : (static_cast<int>(c.V[r2][i]) - s * static_cast<int>(c.V[r1][i]));
            if (a_new < -8 || a_new > 8 || b_new < -8 || b_new > 8) {
                overflow = true;
                break;
            }
            const int old_nz = (transpose_dir ? (c.V[r1][i] != 0) : (c.U[r1][i] != 0)) +
                               (transpose_dir ? (c.U[r2][i] != 0) : (c.V[r2][i] != 0));
            const int new_nz = (a_new != 0 ? 1 : 0) + (b_new != 0 ? 1 : 0);
            gain += (old_nz - new_nz) * 3;
        }
        if (overflow) continue;
        if (std::abs(s) == 3) gain -= 1;
        if (gain > best_sparsity_gain) {
            best_sparsity_gain = gain;
            best_s = s;
        }
    }
    if (best_s == 0) return false;

    bool changed = false;
    if (!transpose_dir) {
        for (int i = 0; i < NumIn; ++i) {
            const int8_t u1_new = clamp_i8_factor(static_cast<int>(c.U[r1][i]) + best_s * static_cast<int>(c.U[r2][i]));
            const int8_t v2_new = clamp_i8_factor(static_cast<int>(c.V[r2][i]) - best_s * static_cast<int>(c.V[r1][i]));
            if (u1_new != c.U[r1][i] || v2_new != c.V[r2][i]) changed = true;
            c.U[r1][i] = u1_new;
            c.V[r2][i] = v2_new;
        }
    } else {
        for (int i = 0; i < NumIn; ++i) {
            const int8_t v1_new = clamp_i8_factor(static_cast<int>(c.V[r1][i]) + best_s * static_cast<int>(c.V[r2][i]));
            const int8_t u2_new = clamp_i8_factor(static_cast<int>(c.U[r2][i]) - best_s * static_cast<int>(c.U[r1][i]));
            if (v1_new != c.V[r1][i] || u2_new != c.U[r2][i]) changed = true;
            c.V[r1][i] = v1_new;
            c.U[r2][i] = u2_new;
        }
    }

    // Align C along shared average C_bar where +-s*(u2.x)(v1.x)*C_bar cancels identically
    const float blend = 0.35f;
    for (int k = 0; k < NumOut; ++k) {
        const float avg = 0.5f * (c.C[r1][k] + c.C[r2][k]);
        c.C[r1][k] = (1.0f - blend) * c.C[r1][k] + blend * avg;
        c.C[r2][k] = (1.0f - blend) * c.C[r2][k] + blend * avg;
    }

    if (is_vec_zero(c.U[r1]) || is_vec_zero(c.V[r1])) {
        for (int k = 0; k < NumOut; ++k) c.C[r1][k] = 0.0f;
    }
    if (is_vec_zero(c.U[r2]) || is_vec_zero(c.V[r2])) {
        for (int k = 0; k < NumOut; ++k) c.C[r2][k] = 0.0f;
    }

    return changed;
}

// Sparse integer mutation on U[r] or V[r], keeping 1..5 nonzeros per factor in [-8..+8]
template <int NumIn, int NumOut, int MaxRank>
void mutate_sparse_factor(BilinearCircuit<NumIn, NumOut, MaxRank>& c, std::mt19937_64& rng) {
    if (c.active_rank <= 0) return;
    std::uniform_int_distribution<int> r_dist(0, c.active_rank - 1);
    std::uniform_int_distribution<int> idx_dist(0, NumIn - 1);
    const int r = r_dist(rng);
    int8_t (&vec)[NumIn] = *((rng() & 1ULL) == 0ULL ? &c.U[r] : &c.V[r]);

    const int nnz = count_vec_nnz(vec);
    if (nnz >= 5 && (rng() % 100ULL) < 72ULL) {
        // Sparsify: zero out one existing nonzero coordinate
        int pick = static_cast<int>(rng() % static_cast<uint64_t>(nnz));
        for (int i = 0; i < NumIn; ++i) {
            if (vec[i] != 0) {
                if (pick == 0) {
                    if (nnz > 1) vec[i] = 0;
                    break;
                }
                --pick;
            }
        }
    } else {
        const int idx = idx_dist(rng);
        static constexpr int kDeltas[6] = {-3, -2, -1, 1, 2, 3};
        const int delta = kDeltas[rng() % 6ULL];
        vec[idx] = clamp_i8_factor(static_cast<int>(vec[idx]) + delta);
        if (is_vec_zero(vec)) {
            vec[idx] = (delta > 0) ? 1 : -1;
        }
    }
}

// Continuous perturbation on C, linear, and bias scaled by step_sigma
template <int NumIn, int NumOut, int MaxRank>
void mutate_continuous_weights(
    BilinearCircuit<NumIn, NumOut, MaxRank>& c,
    std::mt19937_64& rng,
    float step_sigma) {

    std::normal_distribution<float> norm(0.0f, step_sigma);
    const uint64_t mode = rng() % 3ULL;
    if (mode == 0ULL && c.active_rank > 0) {
        const int r = static_cast<int>(rng() % static_cast<uint64_t>(c.active_rank));
        for (int k = 0; k < NumOut; ++k) {
            c.C[r][k] += norm(rng);
        }
    } else if (mode == 1ULL) {
        const int k = static_cast<int>(rng() % static_cast<uint64_t>(NumOut));
        const int i = static_cast<int>(rng() % static_cast<uint64_t>(NumIn));
        c.linear[k][i] += norm(rng);
        if ((rng() & 3ULL) == 0ULL) {
            c.bias[k] += 0.5f * norm(rng);
        }
    } else {
        for (int k = 0; k < NumOut; ++k) {
            c.bias[k] += 0.6f * norm(rng);
        }
        if (c.active_rank > 0) {
            const int r = static_cast<int>(rng() % static_cast<uint64_t>(c.active_rank));
            const int k = static_cast<int>(rng() % static_cast<uint64_t>(NumOut));
            c.C[r][k] += norm(rng);
        }
    }
}

// Exact Kauers-Moosbauer Plus-Transition (R -> R + 1):
// Splits an active rank-1 term (u, v, C) into (u, v - w, C) + (u, w, C) (or along U)
// with w in [-8..+8]^n and v - w in [-8..+8]^n so Delta Q(x) === 0 identically across all K logits!
template <int NumIn, int NumOut, int MaxRank>
bool apply_plus_transition(
    BilinearCircuit<NumIn, NumOut, MaxRank>& c,
    std::mt19937_64& rng,
    float eps_scale = 0.0f) {

    if (c.active_rank >= MaxRank) return false;
    const int r_new = c.active_rank;
    std::uniform_int_distribution<int> idx_dist(0, NumIn - 1);

    if (c.active_rank > 0) {
        const int r_src = static_cast<int>(rng() % static_cast<uint64_t>(c.active_rank));
        const bool split_v = ((rng() & 1ULL) != 0ULL);
        for (int i = 0; i < NumIn; ++i) {
            c.U[r_new][i] = c.U[r_src][i];
            c.V[r_new][i] = c.V[r_src][i];
        }

        int8_t (&src_fac)[NumIn] = *(split_v ? &c.V[r_src] : &c.U[r_src]);
        int8_t (&new_fac)[NumIn] = *(split_v ? &c.V[r_new] : &c.U[r_new]);
        for (int i = 0; i < NumIn; ++i) new_fac[i] = 0;

        const int nnz = count_vec_nnz(src_fac);
        bool split_done = false;
        if (nnz >= 2 && (rng() & 1ULL) != 0ULL) {
            // Peel one existing nonzero coordinate p: src_fac' = src_fac - w, new_fac = w (exact sum!)
            int pick = static_cast<int>(rng() % static_cast<uint64_t>(nnz));
            for (int i = 0; i < NumIn; ++i) {
                if (src_fac[i] != 0) {
                    if (pick == 0) {
                        new_fac[i] = src_fac[i];
                        src_fac[i] = 0;
                        split_done = true;
                        break;
                    }
                    --pick;
                }
            }
        }
        if (!split_done) {
            const int p_idx = idx_dist(rng);
            int delta = ((rng() & 1ULL) != 0ULL) ? 1 : -1;
            if (static_cast<int>(src_fac[p_idx]) - delta < -8 ||
                static_cast<int>(src_fac[p_idx]) - delta > 8) {
                delta = -delta;
            }
            // Ensure src_fac - w != 0
            if (nnz == 1 && src_fac[p_idx] == delta) {
                delta = -delta;
                if (static_cast<int>(src_fac[p_idx]) - delta < -8 ||
                    static_cast<int>(src_fac[p_idx]) - delta > 8) {
                    const int alt_idx = (p_idx + 1) % NumIn;
                    new_fac[alt_idx] = 1;
                    src_fac[alt_idx] = -1;
                    split_done = true;
                }
            }
            if (!split_done) {
                new_fac[p_idx] = static_cast<int8_t>(delta);
                src_fac[p_idx] = clamp_i8_factor(static_cast<int>(src_fac[p_idx]) - delta);
            }
        }

        std::normal_distribution<float> eps_dist(0.0f, std::max(1e-6f, eps_scale));
        for (int k = 0; k < NumOut; ++k) {
            const float base_c = c.C[r_src][k];
            const float eps = (eps_scale > 1e-5f) ? (0.15f * eps_dist(rng)) : 0.0f;
            c.C[r_src][k] = base_c + eps;
            c.C[r_new][k] = base_c - eps;
        }
    } else {
        seed_sparse_vec(c.U[r_new], rng, 2);
        seed_sparse_vec(c.V[r_new], rng, 2);
        std::normal_distribution<float> eps_dist(0.0f, std::max(0.02f, eps_scale));
        for (int k = 0; k < NumOut; ++k) {
            c.C[r_new][k] = eps_dist(rng);
        }
    }
    c.active_rank = r_new + 1;
    return true;
}

template <int NumIn, int NumOut, int MaxRank>
void remove_rank1_component(BilinearCircuit<NumIn, NumOut, MaxRank>& c, int rem_r) {
    if (rem_r < 0 || rem_r >= c.active_rank || c.active_rank <= 0) return;
    for (int r = rem_r; r + 1 < c.active_rank; ++r) {
        for (int i = 0; i < NumIn; ++i) {
            c.U[r][i] = c.U[r + 1][i];
            c.V[r][i] = c.V[r + 1][i];
        }
        for (int k = 0; k < NumOut; ++k) {
            c.C[r][k] = c.C[r + 1][k];
        }
    }
    const int last = c.active_rank - 1;
    for (int i = 0; i < NumIn; ++i) {
        c.U[last][i] = 0;
        c.V[last][i] = 0;
    }
    for (int k = 0; k < NumOut; ++k) {
        c.C[last][k] = 0.0f;
    }
    c.active_rank = last;
}

// Finds the most collinear pair (r1, r2) of rank-1 terms and merges them into a single rank-1 term (R -> R - 1)
template <int NumIn, int NumOut, int MaxRank>
bool merge_most_collinear_pair(BilinearCircuit<NumIn, NumOut, MaxRank>& c) {
    if (c.active_rank < 2) return false;
    int best_r1 = 0, best_r2 = 1;
    int best_su = 1, best_sv = 1;
    float best_sim = -1.0f;

    for (int r1 = 0; r1 < c.active_rank; ++r1) {
        float nu1 = 0.0f, nv1 = 0.0f;
        for (int i = 0; i < NumIn; ++i) {
            nu1 += static_cast<float>(c.U[r1][i] * c.U[r1][i]);
            nv1 += static_cast<float>(c.V[r1][i] * c.V[r1][i]);
        }
        if (nu1 <= 0.0f || nv1 <= 0.0f) continue;

        for (int r2 = r1 + 1; r2 < c.active_rank; ++r2) {
            float nu2 = 0.0f, nv2 = 0.0f, du = 0.0f, dv = 0.0f;
            for (int i = 0; i < NumIn; ++i) {
                nu2 += static_cast<float>(c.U[r2][i] * c.U[r2][i]);
                nv2 += static_cast<float>(c.V[r2][i] * c.V[r2][i]);
                du  += static_cast<float>(c.U[r1][i] * c.U[r2][i]);
                dv  += static_cast<float>(c.V[r1][i] * c.V[r2][i]);
            }
            if (nu2 <= 0.0f || nv2 <= 0.0f) continue;
            const float cu = du / std::sqrt(nu1 * nu2);
            const float cv = dv / std::sqrt(nv1 * nv2);
            const float sim = std::abs(cu * cv);
            if (sim > best_sim) {
                best_sim = sim;
                best_r1 = r1;
                best_r2 = r2;
                best_su = (cu >= 0.0f) ? 1 : -1;
                best_sv = (cv >= 0.0f) ? 1 : -1;
            }
        }
    }

    for (int i = 0; i < NumIn; ++i) {
        const int u_sum = static_cast<int>(c.U[best_r1][i]) + best_su * static_cast<int>(c.U[best_r2][i]);
        const int v_sum = static_cast<int>(c.V[best_r1][i]) + best_sv * static_cast<int>(c.V[best_r2][i]);
        c.U[best_r1][i] = clamp_i8_factor((u_sum >= 0 ? (u_sum + 1) : (u_sum - 1)) / 2);
        c.V[best_r1][i] = clamp_i8_factor((v_sum >= 0 ? (v_sum + 1) : (v_sum - 1)) / 2);
    }
    const float prod_sign = static_cast<float>(best_su * best_sv);
    for (int k = 0; k < NumOut; ++k) {
        c.C[best_r1][k] += prod_sign * c.C[best_r2][k];
    }
    remove_rank1_component(c, best_r2);
    return true;
}

// Generates up to max_pairs rank-(R-1) pairwise algebraic factor contractions & collinear merges
// across all O(R^2) pairs (r1, r2), prioritizing exact shared-factor rank-2->1 factorizations
// (u1 == +-u2 => u1*(v1 +- alpha*v2) or v1 == +-v2 => (u1 +- alpha*u2)*v1) followed by cosine similarity.
template <int NumIn, int NumOut, int MaxRank>
void generate_pairwise_merge_candidates(
    const BilinearCircuit<NumIn, NumOut, MaxRank>& src,
    int max_pairs,
    std::vector<BilinearCircuit<NumIn, NumOut, MaxRank>>& out) {

    if (src.active_rank < 2 || max_pairs <= 0) return;

    struct PairCand {
        float score;
        int r1;
        int r2;
        int su;
        int sv;
        float rho_u;
        float rho_v;
        bool swap_r2;
        int exact_mode; // 0=general collinear, 1=shared U, 2=shared V
    };
    std::vector<PairCand> pairs;
    pairs.reserve(static_cast<size_t>(src.active_rank * (src.active_rank - 1) / 2));

    for (int r1 = 0; r1 < src.active_rank; ++r1) {
        float nu1 = 0.0f, nv1 = 0.0f;
        for (int i = 0; i < NumIn; ++i) {
            nu1 += static_cast<float>(src.U[r1][i] * src.U[r1][i]);
            nv1 += static_cast<float>(src.V[r1][i] * src.V[r1][i]);
        }
        if (nu1 <= 0.0f || nv1 <= 0.0f) continue;

        for (int r2 = r1 + 1; r2 < src.active_rank; ++r2) {
            float nu2 = 0.0f, nv2 = 0.0f;
            float du_dir = 0.0f, dv_dir = 0.0f, du_swp = 0.0f, dv_swp = 0.0f;
            for (int i = 0; i < NumIn; ++i) {
                nu2    += static_cast<float>(src.U[r2][i] * src.U[r2][i]);
                nv2    += static_cast<float>(src.V[r2][i] * src.V[r2][i]);
                du_dir += static_cast<float>(src.U[r1][i] * src.U[r2][i]);
                dv_dir += static_cast<float>(src.V[r1][i] * src.V[r2][i]);
                du_swp += static_cast<float>(src.U[r1][i] * src.V[r2][i]);
                dv_swp += static_cast<float>(src.V[r1][i] * src.U[r2][i]);
            }
            if (nu2 <= 0.0f || nv2 <= 0.0f) continue;

            PairCand best_pc{-1.0f, r1, r2, 1, 1, 1.0f, 1.0f, false, 0};
            for (int swp = 0; swp < 2; ++swp) {
                const float a_n2 = (swp == 0) ? nu2 : nv2;
                const float b_n2 = (swp == 0) ? nv2 : nu2;
                const float du = (swp == 0) ? du_dir : du_swp;
                const float dv = (swp == 0) ? dv_dir : dv_swp;
                const float cu = du / std::sqrt(nu1 * a_n2);
                const float cv = dv / std::sqrt(nv1 * b_n2);
                const int su = (cu >= 0.0f) ? 1 : -1;
                const int sv = (cv >= 0.0f) ? 1 : -1;
                const float rho_u = std::sqrt(a_n2 / nu1);
                const float rho_v = std::sqrt(b_n2 / nv1);

                int exact_mode = 0;
                if (std::abs(cu) > 0.995f && std::abs(cv) > 0.995f) exact_mode = 0;
                else if (std::abs(cu) > 0.995f) exact_mode = 1;
                else if (std::abs(cv) > 0.995f) exact_mode = 2;

                const float both_col = (std::abs(cu) > 0.995f && std::abs(cv) > 0.995f) ? 2.5f : 0.0f;
                const float score = std::abs(cu * cv) + both_col + (exact_mode != 0 ? 1.5f : 0.0f)
                                  + 0.25f * std::max(std::abs(cu), std::abs(cv));
                if (score > best_pc.score) {
                    best_pc = {score, r1, r2, su, sv, rho_u, rho_v, (swp != 0), exact_mode};
                }
            }
            pairs.push_back(best_pc);
        }
    }

    std::sort(pairs.begin(), pairs.end(), [](const PairCand& a, const PairCand& b) {
        return a.score > b.score;
    });

    const int take = std::min(max_pairs, static_cast<int>(pairs.size()));
    for (int p = 0; p < take; ++p) {
        const auto& pc = pairs[static_cast<size_t>(p)];
        BilinearCircuit<NumIn, NumOut, MaxRank> c = src;
        if (pc.swap_r2) {
            for (int i = 0; i < NumIn; ++i) std::swap(c.U[pc.r2][i], c.V[pc.r2][i]);
        }

        auto solve_ls_merge = [&](int8_t (&fac1)[NumIn], const int8_t (&fac2)[NumIn], float scale_c2, int fallback_w) {
            int best_w = fallback_w;
            float best_err = 1e30f;
            for (int w = -4; w <= 4; ++w) {
                if (w == 0) continue;
                bool fits = true;
                bool non_zero = false;
                for (int i = 0; i < NumIn; ++i) {
                    const int v = static_cast<int>(fac1[i]) + w * static_cast<int>(fac2[i]);
                    if (v < -8 || v > 8) { fits = false; break; }
                    if (v != 0) non_zero = true;
                }
                if (!fits || !non_zero) continue;
                float err2 = 0.0f;
                for (int k = 0; k < NumOut; ++k) {
                    const float diff = static_cast<float>(w) * c.C[pc.r1][k] - scale_c2 * c.C[pc.r2][k];
                    err2 += diff * diff;
                }
                err2 /= static_cast<float>(1 + w * w);
                if (err2 < best_err) {
                    best_err = err2;
                    best_w = w;
                }
            }
            for (int i = 0; i < NumIn; ++i) {
                fac1[i] = clamp_i8_factor(static_cast<int>(fac1[i]) + best_w * static_cast<int>(fac2[i]));
            }
            const float inv_den = 1.0f / static_cast<float>(1 + best_w * best_w);
            for (int k = 0; k < NumOut; ++k) {
                c.C[pc.r1][k] = (c.C[pc.r1][k] + static_cast<float>(best_w) * scale_c2 * c.C[pc.r2][k]) * inv_den;
            }
        };

        if (pc.exact_mode == 1) {
            // Shared U direction: exact least-squares rank-1 contraction C1' = (C1 + w * su * rho_u * C2) / (1 + w^2)
            solve_ls_merge(c.V[pc.r1], c.V[pc.r2], static_cast<float>(pc.su) * pc.rho_u, pc.sv);
        } else if (pc.exact_mode == 2) {
            // Shared V direction: exact least-squares rank-1 contraction C1' = (C1 + w * sv * rho_v * C2) / (1 + w^2)
            solve_ls_merge(c.U[pc.r1], c.U[pc.r2], static_cast<float>(pc.sv) * pc.rho_v, pc.su);
        } else {
            // Collinear rank-1 contraction preserving (U1, V1) integer scale:
            // (u1.x)(v1.x)C1 + (su*rho_u*u1.x)(sv*rho_v*v1.x)C2 ~= (u1.x)(v1.x)(C1 + su*sv*rho_u*rho_v*C2)
            const float scale_prod = static_cast<float>(pc.su * pc.sv) * pc.rho_u * pc.rho_v;
            for (int k = 0; k < NumOut; ++k) {
                c.C[pc.r1][k] += scale_prod * c.C[pc.r2][k];
            }
        }
        remove_rank1_component(c, pc.r2);
        out.push_back(c);
    }
}

// Fast 16-thread OpenMP Cost-Sensitive Expected-Regret Annealed Refit of (bias, linear, C)
// for a fixed discrete integer bilinear basis (U, V).
// Minimizes smooth expected counterfactual regret sum_k softmax(logits / tau)_k * regret_k + L2.
template <int NumIn, int NumOut, int MaxRank>
void refit_circuit_continuous_head_regret(
    BilinearCircuit<NumIn, NumOut, MaxRank>& c,
    const float* feat_rows,     // [N * NumIn]
    const float* action_costs,  // [N * NumOut]
    int num_samples,
    int adam_steps = 28,
    float final_tau = 0.22f,
    float l2_reg = 1e-4f) {

    if (num_samples <= 0) return;
    const int R = std::clamp(c.active_rank, 0, MaxRank);
    const int D = 1 + NumIn + R; // [1, x_0..x_{NumIn-1}, prod_0..prod_{R-1}]
    constexpr int kMaxD = 1 + 24 + 20;

    // Normalize counterfactual regrets per sample by global mean positive regret
    std::vector<float> regrets(static_cast<size_t>(num_samples) * NumOut, 0.0f);
    double regret_sum = 0.0;
    #pragma omp parallel for reduction(+:regret_sum) schedule(static)
    for (int n = 0; n < num_samples; ++n) {
        const float* jc = action_costs + static_cast<size_t>(n) * NumOut;
        float min_j = jc[0];
        for (int k = 1; k < NumOut; ++k) min_j = std::min(min_j, jc[k]);
        float* rg = regrets.data() + static_cast<size_t>(n) * NumOut;
        float max_rg = 0.0f;
        for (int k = 0; k < NumOut; ++k) {
            rg[k] = std::max(0.0f, jc[k] - min_j);
            max_rg = std::max(max_rg, rg[k]);
        }
        regret_sum += static_cast<double>(max_rg);
    }
    const float inv_scale = static_cast<float>(
        1.0 / std::max(1e-3, regret_sum / static_cast<double>(num_samples)));
    for (size_t idx = 0; idx < regrets.size(); ++idx) {
        regrets[idx] *= inv_scale;
    }

    // Precompute expanded bilinear basis z_n in [N * D]
    std::vector<float> Z(static_cast<size_t>(num_samples) * D, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < num_samples; ++n) {
        const float* x = feat_rows + static_cast<size_t>(n) * NumIn;
        float* z = Z.data() + static_cast<size_t>(n) * D;
        z[0] = 1.0f;
        for (int i = 0; i < NumIn; ++i) z[1 + i] = x[i];
        for (int r = 0; r < R; ++r) {
            float u = 0.0f, v = 0.0f;
            for (int i = 0; i < NumIn; ++i) {
                u += static_cast<float>(c.U[r][i]) * x[i];
                v += static_cast<float>(c.V[r][i]) * x[i];
            }
            z[1 + NumIn + r] = u * v;
        }
    }

    float W[NumOut][kMaxD] = {};
    float m_adam[NumOut][kMaxD] = {};
    float v_adam[NumOut][kMaxD] = {};
    for (int k = 0; k < NumOut; ++k) {
        W[k][0] = c.bias[k];
        for (int i = 0; i < NumIn; ++i) W[k][1 + i] = c.linear[k][i];
        for (int r = 0; r < R; ++r) W[k][1 + NumIn + r] = c.C[r][k];
    }

    const int max_threads =
#ifdef _OPENMP
        std::max(1, omp_get_max_threads());
#else
        1;
#endif
    std::vector<double> tls_grad(static_cast<size_t>(max_threads) * NumOut * kMaxD, 0.0);

    const float start_tau = std::max(final_tau * 3.5f, 1.0f);
    const float inv_N = 1.0f / static_cast<float>(num_samples);

    for (int step = 0; step < adam_steps; ++step) {
        const float frac = (adam_steps > 1)
            ? (static_cast<float>(step) / static_cast<float>(adam_steps - 1))
            : 1.0f;
        const float tau = start_tau * std::pow(final_tau / start_tau, frac);
        const float inv_tau = 1.0f / tau;

        std::fill(tls_grad.begin(), tls_grad.end(), 0.0);

        #pragma omp parallel
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            double* g_loc = tls_grad.data() + static_cast<size_t>(tid) * NumOut * kMaxD;

            #pragma omp for schedule(static)
            for (int n = 0; n < num_samples; ++n) {
                const float* z = Z.data() + static_cast<size_t>(n) * D;
                const float* rg = regrets.data() + static_cast<size_t>(n) * NumOut;

                float s[NumOut];
                float max_s = -1e30f;
                for (int k = 0; k < NumOut; ++k) {
                    float acc = 0.0f;
                    for (int d = 0; d < D; ++d) acc += W[k][d] * z[d];
                    s[k] = acc * inv_tau;
                    if (s[k] > max_s) max_s = s[k];
                }

                float p[NumOut];
                float sum_p = 0.0f;
                for (int k = 0; k < NumOut; ++k) {
                    p[k] = std::exp(std::max(-25.0f, s[k] - max_s));
                    sum_p += p[k];
                }
                const float inv_sum_p = 1.0f / std::max(1e-20f, sum_p);
                float exp_rg = 0.0f;
                for (int k = 0; k < NumOut; ++k) {
                    p[k] *= inv_sum_p;
                    exp_rg += p[k] * rg[k];
                }

                for (int k = 0; k < NumOut; ++k) {
                    const double dl_ds = static_cast<double>(p[k] * (rg[k] - exp_rg) * inv_tau);
                    double* gk = g_loc + static_cast<size_t>(k) * kMaxD;
                    for (int d = 0; d < D; ++d) {
                        gk[d] += dl_ds * static_cast<double>(z[d]);
                    }
                }
            }
        }

        const float lr = 0.08f * (1.0f - 0.55f * frac);
        const float b1_corr = 1.0f - std::pow(0.9f, static_cast<float>(step + 1));
        const float b2_corr = 1.0f - std::pow(0.99f, static_cast<float>(step + 1));

        for (int k = 0; k < NumOut; ++k) {
            for (int d = 0; d < D; ++d) {
                double g_sum = 0.0;
                for (int t = 0; t < max_threads; ++t) {
                    g_sum += tls_grad[(static_cast<size_t>(t) * NumOut + k) * kMaxD + d];
                }
                float g = static_cast<float>(g_sum) * inv_N;
                if (d > 0) g += l2_reg * W[k][d];

                m_adam[k][d] = 0.9f * m_adam[k][d] + 0.1f * g;
                v_adam[k][d] = 0.99f * v_adam[k][d] + 0.01f * g * g;
                const float m_hat = m_adam[k][d] / b1_corr;
                const float v_hat = v_adam[k][d] / b2_corr;
                W[k][d] -= lr * m_hat / (std::sqrt(v_hat) + 1e-6f);
            }
        }
    }

    for (int k = 0; k < NumOut; ++k) {
        c.bias[k] = W[k][0];
        for (int i = 0; i < NumIn; ++i) c.linear[k][i] = W[k][1 + i];
        for (int r = 0; r < R; ++r) c.C[r][k] = W[k][1 + NumIn + r];
    }
}

// Precomputed flat counterfactual tables extracted from SuperblockOracleSample corpus
struct HostCounterfactualDataset {
    int num_sb = 0;
    std::vector<int> sample_indices; // Maps [0..num_sb-1] -> corpus index
    std::vector<float> feats_64;   // [num_sb * 24]
    std::vector<float> feats_32;   // [num_sb * 4 * 24]
    std::vector<float> feats_16;   // [num_sb * 16 * 24]
    std::vector<float> costs_16;   // [num_sb * 16 * 4]

    int num_inter_mb = 0;
    std::vector<float> feats_aux;  // [num_inter_mb * 12]
    std::vector<float> costs_filt; // [num_inter_mb * 3]
    std::vector<float> costs_rad;  // [num_inter_mb * 3]
    std::vector<float> costs_tx;   // [num_inter_mb * 4]
};

HostCounterfactualDataset build_host_counterfactual_dataset(
    const std::vector<SuperblockOracleSample>& corpus,
    int max_refit_sbs = 8192) {

    HostCounterfactualDataset ds;
    const int total_n = static_cast<int>(corpus.size());
    if (total_n <= 0) return ds;

    const int target_n = std::min(total_n, std::max(512, max_refit_sbs));
    ds.sample_indices.resize(static_cast<size_t>(target_n));
    for (int i = 0; i < target_n; ++i) {
        ds.sample_indices[static_cast<size_t>(i)] = static_cast<int>(
            (static_cast<int64_t>(i) * total_n) / target_n);
    }

    ds.num_sb = target_n;
    ds.feats_64.resize(static_cast<size_t>(ds.num_sb) * 24);
    ds.feats_32.resize(static_cast<size_t>(ds.num_sb) * 4 * 24);
    ds.feats_16.resize(static_cast<size_t>(ds.num_sb) * 16 * 24);
    ds.costs_16.resize(static_cast<size_t>(ds.num_sb) * 16 * 4);

    #pragma omp parallel for schedule(static)
    for (int s_idx = 0; s_idx < ds.num_sb; ++s_idx) {
        const SuperblockOracleSample& s = corpus[static_cast<size_t>(ds.sample_indices[static_cast<size_t>(s_idx)])];
        std::copy_n(s.feats.node_feats[0], 24, ds.feats_64.data() + static_cast<size_t>(s_idx) * 24);

        for (int q = 0; q < 4; ++q) {
            std::copy_n(s.feats.node_feats[1 + q], 24,
                        ds.feats_32.data() + (static_cast<size_t>(s_idx) * 4 + q) * 24);
        }

        for (int idx16 = 0; idx16 < 16; ++idx16) {
            std::copy_n(s.feats.node_feats[5 + idx16], 24,
                        ds.feats_16.data() + (static_cast<size_t>(s_idx) * 16 + idx16) * 24);

            float* c16 = ds.costs_16.data() + (static_cast<size_t>(s_idx) * 16 + idx16) * 4;
            c16[0] = s.part_signal_rd_cost[2][0] + s.geom_best_rd_cost[25 + idx16];
            c16[1] = s.part_signal_rd_cost[2][1] +
                     s.geom_best_rd_cost[41 + idx16 * 2 + 0] +
                     s.geom_best_rd_cost[41 + idx16 * 2 + 1];
            c16[2] = s.part_signal_rd_cost[2][2] +
                     s.geom_best_rd_cost[73 + idx16 * 2 + 0] +
                     s.geom_best_rd_cost[73 + idx16 * 2 + 1];
            c16[3] = s.part_signal_rd_cost[2][3] +
                     s.geom_best_rd_cost[105 + idx16 * 4 + 0] +
                     s.geom_best_rd_cost[105 + idx16 * 4 + 1] +
                     s.geom_best_rd_cost[105 + idx16 * 4 + 2] +
                     s.geom_best_rd_cost[105 + idx16 * 4 + 3];
        }
    }

    for (int s_idx = 0; s_idx < ds.num_sb; ++s_idx) {
        const SuperblockOracleSample& s = corpus[static_cast<size_t>(ds.sample_indices[static_cast<size_t>(s_idx)])];
        for (int m = 0; m < 16; ++m) {
            if (s.mb_is_inter[m] != 0) {
                ds.feats_aux.insert(ds.feats_aux.end(), s.feats.mb_aux_feats[m], s.feats.mb_aux_feats[m] + 12);
                ds.costs_filt.insert(ds.costs_filt.end(), s.mb_filter_rd_cost[m], s.mb_filter_rd_cost[m] + 3);
                ds.costs_rad.insert(ds.costs_rad.end(), s.mb_radius_rd_cost[m], s.mb_radius_rd_cost[m] + 3);
                ds.costs_tx.insert(ds.costs_tx.end(), s.mb_tx_rd_cost[m], s.mb_tx_rd_cost[m] + 4);
                ++ds.num_inter_mb;
            }
        }
    }
    return ds;
}

// Coupled bottom-up Tree-DP head refit (16x16 -> 32x32 -> 64x64) where parent SPLIT actions
// use the EXACT realized rollout RD costs of the current child circuits!
void refit_partition_hierarchy_coupled(
    BilinearCircuit<24, 4, 20>& c64,
    BilinearCircuit<24, 4, 20>& c32,
    BilinearCircuit<24, 4, 20>& c16,
    const std::vector<SuperblockOracleSample>& corpus,
    const HostCounterfactualDataset& ds,
    int adam_steps,
    float final_tau) {

    if (ds.num_sb <= 0) return;

    // 1. Refit 16x16 leaf-split circuit against exact 16x16 counterfactual RD costs
    refit_circuit_continuous_head_regret(
        c16, ds.feats_16.data(), ds.costs_16.data(), ds.num_sb * 16, adam_steps, final_tau);

    // 2. Compute realized 16x16 rollout cost per idx16 and build exact 32x32 action costs
    std::vector<float> costs_32(static_cast<size_t>(ds.num_sb) * 4 * 4);
    #pragma omp parallel for schedule(static)
    for (int s_idx = 0; s_idx < ds.num_sb; ++s_idx) {
        const SuperblockOracleSample& s = corpus[static_cast<size_t>(ds.sample_indices[static_cast<size_t>(s_idx)])];
        for (int q = 0; q < 4; ++q) {
            float split_16_sum = 0.0f;
            for (int sub = 0; sub < 4; ++sub) {
                const int idx16 = q * 4 + sub;
                const int act16 = c16.argmax(s.feats.node_feats[5 + idx16]);
                split_16_sum += ds.costs_16[(static_cast<size_t>(s_idx) * 16 + idx16) * 4 + act16];
            }
            float* c32_row = costs_32.data() + (static_cast<size_t>(s_idx) * 4 + q) * 4;
            c32_row[0] = s.part_signal_rd_cost[1][0] + s.geom_best_rd_cost[5 + q];
            c32_row[1] = s.part_signal_rd_cost[1][1] +
                         s.geom_best_rd_cost[9 + q * 2 + 0] +
                         s.geom_best_rd_cost[9 + q * 2 + 1];
            c32_row[2] = s.part_signal_rd_cost[1][2] +
                         s.geom_best_rd_cost[17 + q * 2 + 0] +
                         s.geom_best_rd_cost[17 + q * 2 + 1];
            c32_row[3] = s.part_signal_rd_cost[1][3] + split_16_sum;
        }
    }

    refit_circuit_continuous_head_regret(
        c32, ds.feats_32.data(), costs_32.data(), ds.num_sb * 4, adam_steps, final_tau);

    // 3. Compute realized 32x32 rollout cost per quadrant and build exact 64x64 root action costs
    std::vector<float> costs_64(static_cast<size_t>(ds.num_sb) * 4);
    #pragma omp parallel for schedule(static)
    for (int s_idx = 0; s_idx < ds.num_sb; ++s_idx) {
        const SuperblockOracleSample& s = corpus[static_cast<size_t>(ds.sample_indices[static_cast<size_t>(s_idx)])];
        float split_32_sum = 0.0f;
        for (int q = 0; q < 4; ++q) {
            const int act32 = c32.argmax(s.feats.node_feats[1 + q]);
            split_32_sum += costs_32[(static_cast<size_t>(s_idx) * 4 + q) * 4 + act32];
        }
        float* c64_row = costs_64.data() + static_cast<size_t>(s_idx) * 4;
        c64_row[0] = s.part_signal_rd_cost[0][0] + s.geom_best_rd_cost[0];
        c64_row[1] = s.part_signal_rd_cost[0][1] + s.geom_best_rd_cost[1] + s.geom_best_rd_cost[2];
        c64_row[2] = s.part_signal_rd_cost[0][2] + s.geom_best_rd_cost[3] + s.geom_best_rd_cost[4];
        c64_row[3] = s.part_signal_rd_cost[0][3] + split_32_sum;
    }

    refit_circuit_continuous_head_regret(
        c64, ds.feats_64.data(), costs_64.data(), ds.num_sb, adam_steps, final_tau);
}

// ============================================================================
// Component 4a: Empirical 16-Phase Wiener-6tap -> VP9 8-Tap Spectral LUT
// ============================================================================
void synthesize_wiener_phase_lut(
    const std::vector<SuperblockOracleSample>& corpus,
    uint8_t (&lut)[4][4][4]) {

    double cell_cost[4][4][4][3] = {};
    uint64_t cell_cnt[4][4][4] = {};
    double phase_cost[4][4][3] = {};
    uint64_t phase_cnt[4][4] = {};
    double fb_cost[4][3] = {};
    uint64_t fb_cnt[4] = {};

    for (const auto& s : corpus) {
        for (int m = 0; m < 16; ++m) {
            if (s.mb_is_inter[m] == 0) continue;
            const int py = s.mb_qpel_phase_y[m] & 3;
            const int px = s.mb_qpel_phase_x[m] & 3;
            const int fb = s.mb_freq_band[m] & 3;
            for (int f = 0; f < 3; ++f) {
                const double c = static_cast<double>(s.mb_filter_rd_cost[m][f]);
                cell_cost[py][px][fb][f] += c;
                phase_cost[py][px][f] += c;
                fb_cost[fb][f] += c;
            }
            cell_cnt[py][px][fb]++;
            phase_cnt[py][px]++;
            fb_cnt[fb]++;
        }
    }

    for (int py = 0; py < 4; ++py) {
        for (int px = 0; px < 4; ++px) {
            for (int fb = 0; fb < 4; ++fb) {
                if (py == 0 && px == 0) {
                    lut[py][px][fb] = 0; // Full-pel integer phase: 8-tap filters are identical
                    continue;
                }
                const double* src = nullptr;
                if (cell_cnt[py][px][fb] > 0) {
                    src = cell_cost[py][px][fb];
                } else if (phase_cnt[py][px] > 0) {
                    src = phase_cost[py][px];
                } else if (fb_cnt[fb] > 0) {
                    src = fb_cost[fb];
                }
                if (src != nullptr) {
                    int best_f = 0;
                    if (src[1] < src[best_f]) best_f = 1;
                    if (src[2] < src[best_f]) best_f = 2;
                    lut[py][px][fb] = static_cast<uint8_t>(best_f);
                } else {
                    // Spectral prior: qpel bilinear benefits from SMOOTH at low freq, half-pel high-freq -> SHARP
                    if (fb >= 3 && (py == 2 || px == 2)) lut[py][px][fb] = 2;
                    else if (fb == 0 && ((py & 1) || (px & 1))) lut[py][px][fb] = 1;
                    else lut[py][px][fb] = 0;
                }
            }
        }
    }
}

// ============================================================================
// Component 4b: Cascaded Laplacian Double-Quantization Harmonic Step Alignment
// ============================================================================
void synthesize_harmonic_quantization_tables(
    const std::vector<SuperblockOracleSample>& corpus,
    uint8_t (&h264_qp_to_vp9_qindex)[52],
    uint16_t (&deadzone_dc_permille)[4],
    uint16_t (&deadzone_ac_permille)[4],
    SourceCodecKind source_codec = SourceCodecKind::H264) {

    const bool is_vp9_src = (source_codec == SourceCodecKind::VP9);

    // Estimate empirical high-frequency ratio from corpus to calibrate Laplacian scales per TX size
    double mean_hf = 0.25;
    if (!corpus.empty()) {
        double sum_hf = 0.0;
        uint64_t cnt = 0;
        for (const auto& s : corpus) {
            sum_hf += static_cast<double>(s.feats.node_feats[0][17]);
            ++cnt;
        }
        if (cnt > 0) mean_hf = std::clamp(sum_hf / static_cast<double>(cnt), 0.08, 0.65);
    }

    // 1. Optimal source QP [0..51] -> VP9 q_index [0..255] minimizing expected cascaded
    //    Laplacian double-quantization RD cost: E[(X - Q_vp9(Q_src(X)))^2] + lambda * H(Q_vp9(Q_src(X))).
    //    For VP9 -> VP9 transrating, Stage 1 models VP9's exact AC quantizer step & 0.375 rounding
    //    and enforces q >= q_nom so transrating never maps downward to a finer quantizer step.
    double raw_best_q[52] = {};
    #pragma omp parallel for schedule(static)
    for (int qp = 0; qp < 52; ++qp) {
        const int q_nom = h264_qp_to_nominal_vp9_qindex(qp);
        const double q_src = is_vp9_src
            ? (static_cast<double>(vp9_ac_quant(q_nom, 0, VPX_BITS_8)) / 4.0)
            : (0.625 * std::pow(2.0, (static_cast<double>(qp) - 4.0) / 6.0));
        const double src_round = is_vp9_src ? 0.375 : 0.3333;
        // Shannon-Gish-Pierce stationary multiplier lambda = (ln(2)/6) * Q_src^2
        const double lambda_bits = 0.11552453 * q_src * q_src;
        const int q_lo = is_vp9_src ? q_nom : std::max(0, q_nom - 20);
        const int q_hi = std::min(255, q_nom + 20);

        constexpr int kNumPts = 1601;
        const double max_range = 10.0 * q_src;
        const double dx = (2.0 * max_range) / static_cast<double>(kNumPts - 1);
        const double scales[3] = {0.55 * q_src, 1.15 * q_src, 2.40 * q_src};
        const double scale_w[3] = {0.50, 0.35, 0.15};

        int best_q = q_nom;
        double best_loss = 1e30;

        for (int q = q_lo; q <= q_hi; ++q) {
            const double q_vp9 = static_cast<double>(vp9_ac_quant(q, 0, VPX_BITS_8)) / 4.0;
            double total_rd = 0.0;

            for (int sc = 0; sc < 3; ++sc) {
                const double b = scales[sc];
                constexpr int kMaxBin = 64;
                double bin_prob[2 * kMaxBin + 1] = {};
                double p_norm = 0.0;
                double mse_acc = 0.0;

                for (int j = 0; j < kNumPts; ++j) {
                    const double x = -max_range + j * dx;
                    const double w = std::exp(-std::abs(x) / b) * dx / (2.0 * b);
                    p_norm += w;

                    // Stage 1: Source forward deadzone quantizer + reconstruction
                    const int k1 = static_cast<int>(std::floor((std::abs(x) + src_round * q_src) / q_src));
                    const double y_src = (x >= 0.0 ? 1.0 : -1.0) * static_cast<double>(k1) * q_src;

                    // Stage 2: VP9 quantizer + dequantizer
                    int k2 = static_cast<int>(std::floor((std::abs(y_src) + 0.40 * q_vp9) / q_vp9));
                    k2 = std::min(k2, kMaxBin);
                    const int signed_k2 = (y_src >= 0.0) ? k2 : -k2;
                    const double y_vp9 = static_cast<double>(signed_k2) * q_vp9;

                    const double err = x - y_vp9;
                    mse_acc += w * err * err;
                    bin_prob[signed_k2 + kMaxBin] += w;
                }

                const double inv_p = 1.0 / std::max(1e-15, p_norm);
                mse_acc *= inv_p;
                double entropy_bits = 0.0;
                for (int b_idx = 0; b_idx <= 2 * kMaxBin; ++b_idx) {
                    const double pk = bin_prob[b_idx] * inv_p;
                    if (pk > 1e-12) {
                        entropy_bits -= pk * std::log2(pk);
                    }
                }
                total_rd += scale_w[sc] * (mse_acc + lambda_bits * entropy_bits);
            }

            if (total_rd < best_loss) {
                best_loss = total_rd;
                best_q = q;
            }
        }
        raw_best_q[qp] = static_cast<double>(best_q);
    }

    // Enforce strict isotonic non-decreasing monotonicity over QP [0..51]
    int prev_q = 0;
    for (int qp = 0; qp < 52; ++qp) {
        int q = std::clamp(static_cast<int>(std::lround(raw_best_q[qp])), prev_q, 255);
        h264_qp_to_vp9_qindex[qp] = static_cast<uint8_t>(q);
        prev_q = q;
    }

    // 2. Optimize per-TX_SIZE DC & AC deadzone rounding biases (in permille of qstep)
    //    matching dev_quantize_and_dequant: q = (|c| + round(qs * permille / 1000)) / qs
    //    via exact discrete bin Shannon entropy -sum_k P(k)*log2(P(k)) over the cascaded
    //    Laplacian + harmonic step-aligned VP9 pre-quantizer transform density.
    constexpr double kTwoPi = 6.28318530717958647692;
    for (int tx = 0; tx < 4; ++tx) {
        // Larger TX sizes concentrate more energy into DC while making AC sparser
        const double dc_scale = 2.10 + 0.32 * static_cast<double>(tx);
        const double ac_scale = (0.62 - 0.05 * static_cast<double>(tx)) * (0.85 + 0.5 * mean_hf);
        const double lambda_norm = 0.11552453; // normalized to Q_step = 1.0
        const double dc_eob_pen = 0.08 + 0.02 * static_cast<double>(tx);
        const double ac_eob_pen = 0.22 + 0.05 * static_cast<double>(tx);

        auto optimize_permille = [&](double b_scale, double nz_overhead_bits, int lo_pm, int hi_pm) -> uint16_t {
            int best_pm = (lo_pm + hi_pm) / 2;
            double best_j = 1e30;
            constexpr int kGrid = 1601;
            constexpr int kMaxBin = 24;
            const double ymax = 12.0;
            const double step_y = (2.0 * ymax) / static_cast<double>(kGrid - 1);

            for (int pm = lo_pm; pm <= hi_pm; pm += 2) {
                const double rb = static_cast<double>(pm) * 0.001;
                double bin_p[2 * kMaxBin + 1] = {0.0};
                double p_sum = 0.0, d_sum = 0.0;
                for (int j = 0; j < kGrid; ++j) {
                    const double y = -ymax + j * step_y;
                    // Continuous Laplacian residual + 35% source-step-aligned harmonic peak modulation
                    const double wy = std::exp(-std::abs(y) / b_scale)
                                    * (1.0 + 0.0875 * std::cos(kTwoPi * y))
                                    * step_y / (2.0 * b_scale);
                    const int q_abs = std::min(kMaxBin, static_cast<int>(std::floor(std::abs(y) + rb)));
                    const int q_signed = (y >= 0.0) ? q_abs : -q_abs;
                    const double err = y - static_cast<double>(q_signed);
                    p_sum += wy;
                    d_sum += wy * err * err;
                    bin_p[q_signed + kMaxBin] += wy;
                }
                const double inv_p = 1.0 / std::max(1e-12, p_sum);
                double h_bits = 0.0;
                for (int b = 0; b <= 2 * kMaxBin; ++b) {
                    const double pk = bin_p[b] * inv_p;
                    if (pk > 1e-15) {
                        h_bits -= pk * std::log2(pk);
                    }
                }
                const double p_zero = bin_p[kMaxBin] * inv_p;
                const double r_bits = h_bits + nz_overhead_bits * (1.0 - p_zero);
                const double j_cost = (d_sum * inv_p) + lambda_norm * r_bits;
                if (j_cost < best_j) {
                    best_j = j_cost;
                    best_pm = pm;
                }
            }
            return static_cast<uint16_t>(best_pm);
        };

        deadzone_dc_permille[tx] = optimize_permille(dc_scale, dc_eob_pen, 390, 490);
        deadzone_ac_permille[tx] = optimize_permille(ac_scale, ac_eob_pen, 300, 430);
    }
}

// ============================================================================
// Component 4c: Optimize Segmentation Variance Weight & GOP AltRef Policy
// ============================================================================
void optimize_segmentation_and_gop_params(
    const std::vector<FrameCompressedIR>& raw_frames,
    DiscoveredTranscodeModel& model) {

    if (raw_frames.empty()) return;

    // 1. Optimize seg_spatial_var_weight over sample inter frames using solve_optimal_vp9_segments_dp
    std::vector<int> sample_indices;
    const int stride = std::max(1, static_cast<int>(raw_frames.size()) / 24);
    for (int i = 0; i < static_cast<int>(raw_frames.size()); i += stride) {
        if (raw_frames[static_cast<size_t>(i)].is_keyframe == 0 &&
            raw_frames[static_cast<size_t>(i)].mb16_cols * raw_frames[static_cast<size_t>(i)].mb16_rows > 0) {
            sample_indices.push_back(i);
        }
    }

    if (!sample_indices.empty()) {
        float best_w = 0.22f;
        double best_seg_score = 1e30;
        for (int wi = 1; wi <= 9; ++wi) {
            const float cand_w = 0.04f * static_cast<float>(wi); // 0.04 .. 0.36
            model.seg_spatial_var_weight = cand_w;
            double score_acc = 0.0;

            for (int f_idx : sample_indices) {
                const FrameCompressedIR& f = raw_frames[static_cast<size_t>(f_idx)];
                const FrameQuantSegmentation seg = solve_optimal_vp9_segments_dp(f, model, 0);
                const int num_mbs = f.mb16_cols * f.mb16_rows;
                const int mi_cols = f.sb_cols * 8;

                double q_err2 = 0.0;
                for (int mr = 0; mr < f.mb16_rows; ++mr) {
                    for (int mc = 0; mc < f.mb16_cols; ++mc) {
                        const int sid = seg.enabled
                            ? seg.mi_segment_ids[static_cast<size_t>(mr * 2) * mi_cols + (mc * 2)]
                            : 0;
                        const int q_assigned = seg.seg_abs_qindex[sid & 7];
                        const int q_harm = model.h264_qp_to_vp9_qindex[std::clamp<int>(f.mb_qps[mr * f.mb16_cols + mc], 0, 51)];
                        const double dq = static_cast<double>(q_assigned - q_harm);
                        q_err2 += dq * dq;
                    }
                }
                // Balance harmonic fidelity, perceptual spatial adaptation bonus, and segment map overhead
                const double seg_map_bits = seg.enabled ? (1.6 * num_mbs * std::log2(static_cast<double>(seg.num_active_segments))) : 0.0;
                const double aq_perceptual_gain = (f.qp_std < 1.0f ? 14.0 : 6.0) * cand_w * (1.0 - 1.8 * cand_w) * num_mbs;
                score_acc += q_err2 + 0.35 * seg_map_bits - aq_perceptual_gain;
            }
            if (score_acc < best_seg_score) {
                best_seg_score = score_acc;
                best_w = cand_w;
            }
        }
        model.seg_spatial_var_weight = best_w;
    }

    // 2. Partition raw_frames into clip sequences (split on stream resets where decode_idx == 0)
    //    and optimize GopAltRefParams by evaluating schedule_gop_compressed_domain!
    std::vector<std::vector<FrameCompressedIR>> clips;
    for (size_t i = 0; i < raw_frames.size(); ++i) {
        if (clips.empty() || (i > 0 && raw_frames[i].decode_idx == 0)) {
            clips.emplace_back();
        }
        // Lightweight metadata-only copy (no YUV plane copy needed for compressed-domain GOP scheduler!)
        FrameCompressedIR meta{};
        meta.decode_idx = raw_frames[i].decode_idx;
        meta.pts_idx = raw_frames[i].pts_idx;
        meta.is_keyframe = raw_frames[i].is_keyframe;
        meta.slice_type = raw_frames[i].slice_type;
        meta.mean_mv_mag_q8 = raw_frames[i].mean_mv_mag_q8;
        meta.mv_temporal_accel = raw_frames[i].mv_temporal_accel;
        meta.intra_fraction = raw_frames[i].intra_fraction;
        meta.skip_fraction = raw_frames[i].skip_fraction;
        meta.qp_mean = raw_frames[i].qp_mean;
        clips.back().push_back(meta);
    }

    GopAltRefParams best_gop = model.gop;
    double best_gop_cost = 1e30;

    static constexpr int kIntervals[4] = {6, 8, 10, 12};
    static constexpr int kArfBoosts[3] = {-26, -22, -18};
    static constexpr float kIntraCaps[3] = {0.22f, 0.28f, 0.34f};
    static constexpr float kAccelCaps[3] = {20.0f, 28.0f, 36.0f};

    for (int iv : kIntervals) {
        for (int ab : kArfBoosts) {
            for (float ic : kIntraCaps) {
                for (float ac : kAccelCaps) {
                    GopAltRefParams cand{};
                    cand.arf_interval = iv;
                    cand.arf_qindex_boost = ab;
                    cand.golden_qindex_boost = (ab * 2) / 3;
                    cand.max_intra_ratio_for_arf = ic;
                    cand.max_mv_accel_for_arf = ac;
                    cand.steady_bonus_weight = 1.15f;

                    double total_cost = 0.0;
                    for (const auto& clip : clips) {
                        const auto sched = schedule_gop_compressed_domain(clip, cand, true, true);
                        for (size_t c_idx = 0; c_idx < sched.size(); ++c_idx) {
                            const ScheduledVp9Cmd& cmd = sched[c_idx];
                            const FrameCompressedIR& cf = clip[static_cast<size_t>(cmd.source_frame_idx)];
                            if (cmd.role == Vp9FrameRole::KeyFrame) {
                                total_cost += 3.2;
                            } else if (cmd.role == Vp9FrameRole::InvisibleAltRef) {
                                const double boost_rate = std::pow(2.0, -static_cast<double>(cmd.qindex_delta) / 26.0);
                                const double anchor_quality = std::exp(-static_cast<double>(cf.mv_temporal_accel) / 32.0) *
                                                              (1.0 - static_cast<double>(cf.intra_fraction));
                                total_cost += 0.95 * boost_rate - 0.55 * anchor_quality;
                            } else if (cmd.role == Vp9FrameRole::ShowExistingAltRef) {
                                // 1-byte zero-compute packet!
                                total_cost += 0.002;
                            } else if (cmd.role == Vp9FrameRole::GoldenRefresh) {
                                total_cost += 1.12;
                            } else {
                                // NormalInter: cheaper if bracketed by a nearby steady AltRef anchor!
                                const bool has_arf = (cmd.alt_fb_idx == 2 && cmd.qindex_delta > 0);
                                if (has_arf) {
                                    const int span = std::abs( static_cast<int>(cmd.source_frame_idx) );
                                    (void)span;
                                    const double corr = std::exp(-0.022 * static_cast<double>(iv) -
                                                                 0.008 * static_cast<double>(cf.mv_temporal_accel)) *
                                                        (1.0 - static_cast<double>(cf.intra_fraction));
                                    total_cost += 1.0 - 0.24 * corr + 0.35 * std::max(0.0f, cf.intra_fraction - 0.25f);
                                } else {
                                    total_cost += 1.0;
                                }
                            }
                        }
                    }

                    if (total_cost < best_gop_cost) {
                        best_gop_cost = total_cost;
                        best_gop = cand;
                    }
                }
            }
        }
    }
    model.gop = best_gop;
}

// Exact pure top-down greedy tree RD cost J = SSE + lambda * Bits (free of margin penalties)
double compute_exact_hard_tree_mean_rd(
    const std::vector<SuperblockOracleSample>& corpus,
    const BilinearCircuit<24, 4, 20>& c64,
    const BilinearCircuit<24, 4, 20>& c32,
    const BilinearCircuit<24, 4, 20>& c16) {

    const int n_sb = static_cast<int>(corpus.size());
    if (n_sb <= 0) return 0.0;

    double sum_rd = 0.0;
    #pragma omp parallel for reduction(+:sum_rd) schedule(static)
    for (int idx = 0; idx < n_sb; ++idx) {
        const SuperblockOracleSample& smp = corpus[static_cast<size_t>(idx)];
        const int p64 = c64.argmax(smp.feats.node_feats[0]);
        float cost = smp.part_signal_rd_cost[0][p64];
        if (p64 == 0) {
            cost += smp.geom_best_rd_cost[0];
        } else if (p64 == 1) {
            cost += smp.geom_best_rd_cost[1] + smp.geom_best_rd_cost[2];
        } else if (p64 == 2) {
            cost += smp.geom_best_rd_cost[3] + smp.geom_best_rd_cost[4];
        } else {
            for (int q = 0; q < 4; ++q) {
                const int p32 = c32.argmax(smp.feats.node_feats[1 + q]);
                cost += smp.part_signal_rd_cost[1][p32];
                if (p32 == 0) {
                    cost += smp.geom_best_rd_cost[5 + q];
                } else if (p32 == 1) {
                    cost += smp.geom_best_rd_cost[9 + q * 2 + 0] + smp.geom_best_rd_cost[9 + q * 2 + 1];
                } else if (p32 == 2) {
                    cost += smp.geom_best_rd_cost[17 + q * 2 + 0] + smp.geom_best_rd_cost[17 + q * 2 + 1];
                } else {
                    for (int sub = 0; sub < 4; ++sub) {
                        const int idx16 = q * 4 + sub;
                        const int p16 = c16.argmax(smp.feats.node_feats[5 + idx16]);
                        cost += smp.part_signal_rd_cost[2][p16];
                        if (p16 == 0) {
                            cost += smp.geom_best_rd_cost[25 + idx16];
                        } else if (p16 == 1) {
                            cost += smp.geom_best_rd_cost[41 + idx16 * 2 + 0] + smp.geom_best_rd_cost[41 + idx16 * 2 + 1];
                        } else if (p16 == 2) {
                            cost += smp.geom_best_rd_cost[73 + idx16 * 2 + 0] + smp.geom_best_rd_cost[73 + idx16 * 2 + 1];
                        } else {
                            cost += smp.geom_best_rd_cost[105 + idx16 * 4 + 0] +
                                    smp.geom_best_rd_cost[105 + idx16 * 4 + 1] +
                                    smp.geom_best_rd_cost[105 + idx16 * 4 + 2] +
                                    smp.geom_best_rd_cost[105 + idx16 * 4 + 3];
                        }
                    }
                }
            }
        }
        sum_rd += static_cast<double>(cost);
    }
    return sum_rd / static_cast<double>(n_sb);
}

// ============================================================================
// Component 4d: Pareto Confidence Threshold Calibration (norm_margin Sweep)
// ============================================================================
struct MarginHistCalibrator {
    static constexpr int kBins = 768;
    static constexpr float kBinStep = 0.005f; // Covers norm_margin in [0.000, 3.835+]

    uint64_t cnt[kBins] = {};
    double reg_hard[kBins] = {};
    double reg_soft[kBins] = {};
    uint64_t total_n = 0;
    double sum_oracle = 0.0;

    void merge_from(const MarginHistCalibrator& o) {
        for (int b = 0; b < kBins; ++b) {
            cnt[b] += o.cnt[b];
            reg_hard[b] += o.reg_hard[b];
            reg_soft[b] += o.reg_soft[b];
        }
        total_n += o.total_n;
        sum_oracle += o.sum_oracle;
    }

    void add_sample(float norm_margin, double j_oracle, double j_top1, double j_top2_min) {
        const int b = std::clamp(static_cast<int>(norm_margin / kBinStep), 0, kBins - 1);
        cnt[b] += 1;
        reg_hard[b] += std::max(0.0, j_top1 - j_oracle);
        reg_soft[b] += std::max(0.0, j_top2_min - j_oracle);
        total_n += 1;
        sum_oracle += std::max(0.0, j_oracle);
    }

    float select_hard_tau(double rel_budget, float min_tau, float max_tau,
                          double& out_prune_pct, double& out_rel_regret_pct) const {
        if (total_n == 0 || sum_oracle <= 1e-6) {
            out_prune_pct = 0.0;
            out_rel_regret_pct = 0.0;
            return std::clamp(1.0f, min_tau, max_tau);
        }
        const int b_min = std::clamp(static_cast<int>(std::ceil(min_tau / kBinStep)), 0, kBins - 1);
        const int b_max = std::clamp(static_cast<int>(std::floor(max_tau / kBinStep)), b_min, kBins - 1);
        const double max_total_regret = rel_budget * sum_oracle;

        uint64_t cum_n = 0;
        double cum_reg = 0.0;
        for (int b = kBins - 1; b > b_max; --b) {
            cum_n += cnt[b];
            cum_reg += reg_hard[b];
        }

        int best_b = b_max;
        uint64_t best_n = cum_n + cnt[b_max];
        double best_reg = cum_reg + reg_hard[b_max];

        for (int b = b_max; b >= b_min; --b) {
            cum_n += cnt[b];
            cum_reg += reg_hard[b];
            if (cum_reg <= max_total_regret) {
                best_b = b;
                best_n = cum_n;
                best_reg = cum_reg;
            }
        }

        out_prune_pct = 100.0 * static_cast<double>(best_n) / static_cast<double>(total_n);
        out_rel_regret_pct = 100.0 * best_reg / sum_oracle;
        return std::clamp(static_cast<float>(best_b) * kBinStep, min_tau, max_tau);
    }

    // Calibrates Top-2 shortlist threshold strictly below tau_hard over the band [tau_soft, tau_hard)
    float select_soft_band_tau(float tau_hard, double rel_band_budget, float min_tau,
                               double& out_band_pct, double& out_band_regret_pct) const {
        const float max_soft = std::max(min_tau, tau_hard - 0.05f);
        if (total_n == 0 || sum_oracle <= 1e-6) {
            out_band_pct = 0.0;
            out_band_regret_pct = 0.0;
            return std::clamp(0.35f, min_tau, max_soft);
        }
        const int b_hard = std::clamp(static_cast<int>(std::lround(tau_hard / kBinStep)), 1, kBins - 1);
        const int b_min  = std::clamp(static_cast<int>(std::ceil(min_tau / kBinStep)), 0, b_hard - 1);
        const int b_start = std::clamp(static_cast<int>(std::floor(max_soft / kBinStep)), b_min, b_hard - 1);
        const double max_band_regret = rel_band_budget * sum_oracle;

        uint64_t band_n = 0;
        double band_reg = 0.0;
        for (int b = b_hard - 1; b > b_start; --b) {
            band_n += cnt[b];
            band_reg += reg_soft[b];
        }

        int best_b = b_start;
        uint64_t best_n = band_n + cnt[b_start];
        double best_reg = band_reg + reg_soft[b_start];

        for (int b = b_start; b >= b_min; --b) {
            band_n += cnt[b];
            band_reg += reg_soft[b];
            if (band_reg <= max_band_regret) {
                best_b = b;
                best_n = band_n;
                best_reg = band_reg;
            }
        }

        out_band_pct = 100.0 * static_cast<double>(best_n) / static_cast<double>(total_n);
        out_band_regret_pct = 100.0 * best_reg / sum_oracle;
        return std::clamp(static_cast<float>(best_b) * kBinStep, min_tau, max_soft);
    }
};

void calibrate_role_action_qp_thresholds(
    const std::vector<SuperblockOracleSample>& corpus,
    DiscoveredTranscodeModel& model,
    bool verbose) {

    const int n_sb = static_cast<int>(corpus.size());
    if (n_sb <= 0) return;

    const int n_threads =
#ifdef _OPENMP
        std::max(1, omp_get_max_threads());
#else
        1;
#endif

    struct ThreadCalState {
        // [role 0..1][lvl 0..2]
        MarginHistCalibrator cal_none[2][3]{};
        MarginHistCalibrator cal_split[2][3]{};
        MarginHistCalibrator cal_all[2][3]{};
        // Aux: [0]=filter, [1]=radius, [2]=tx
        MarginHistCalibrator cal_aux[3]{};
        double qp_reg_sum[4] = {};
        double qp_orc_sum[4] = {};
        uint64_t qp_cnt[4] = {};
        std::vector<float> low_reg_none_mv_var[3];
    };
    std::vector<ThreadCalState> tls(static_cast<size_t>(n_threads));

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        auto& loc = tls[static_cast<size_t>(tid)];

        #pragma omp for schedule(static)
        for (int s_idx = 0; s_idx < n_sb; ++s_idx) {
            const SuperblockOracleSample& s = corpus[static_cast<size_t>(s_idx)];
            const int role = (s.is_boosted_frame != 0) ? 1 : 0;
            const bool use_boosted = (role == 1 && model.has_boosted_circuits != 0);
            const auto& c64 = use_boosted ? model.boosted_part_64x64 : model.part_64x64;
            const auto& c32 = use_boosted ? model.boosted_part_32x32 : model.part_32x32;
            const auto& c16 = use_boosted ? model.boosted_part_16x16 : model.part_16x16;
            const auto& c_filt = use_boosted ? model.boosted_interp_filter : model.interp_filter;
            const auto& c_rad  = use_boosted ? model.boosted_subpel_radius : model.subpel_radius;
            const auto& c_tx   = use_boosted ? model.boosted_tx_size : model.tx_size;
            const int qpb = s.qp_band & 3;

            float j16_star[16];
            for (int idx16 = 0; idx16 < 16; ++idx16) {
                float j16[4];
                j16[0] = s.part_signal_rd_cost[2][0] + s.geom_best_rd_cost[25 + idx16];
                j16[1] = s.part_signal_rd_cost[2][1] + s.geom_best_rd_cost[41 + idx16 * 2 + 0]
                                                     + s.geom_best_rd_cost[41 + idx16 * 2 + 1];
                j16[2] = s.part_signal_rd_cost[2][2] + s.geom_best_rd_cost[73 + idx16 * 2 + 0]
                                                     + s.geom_best_rd_cost[73 + idx16 * 2 + 1];
                j16[3] = s.part_signal_rd_cost[2][3] + s.geom_best_rd_cost[105 + idx16 * 4 + 0]
                                                     + s.geom_best_rd_cost[105 + idx16 * 4 + 1]
                                                     + s.geom_best_rd_cost[105 + idx16 * 4 + 2]
                                                     + s.geom_best_rd_cost[105 + idx16 * 4 + 3];
                const float j_opt = std::min({j16[0], j16[1], j16[2], j16[3]});
                j16_star[idx16] = j_opt;

                if (j16[0] <= j_opt * 1.002f && loc.low_reg_none_mv_var[2].size() < 16384) {
                    loc.low_reg_none_mv_var[2].push_back(s.feats.node_feats[5 + idx16][0]);
                }

                float logits[4]; int t1 = 0, t2 = 1; float margin = 0.0f;
                c16.evaluate_normalized(s.feats.node_feats[5 + idx16], logits, t1, t2, margin);
                const float j_t2 = std::min(j16[t1], j16[t2]);
                loc.cal_all[role][2].add_sample(margin, j_opt, j16[t1], j_t2);
                if (t1 == 0) loc.cal_none[role][2].add_sample(margin, j_opt, j16[t1], j_t2);
                else         loc.cal_split[role][2].add_sample(margin, j_opt, j16[t1], j_t2);
            }

            float j32_star[4];
            for (int q = 0; q < 4; ++q) {
                float j32[4];
                j32[0] = s.part_signal_rd_cost[1][0] + s.geom_best_rd_cost[5 + q];
                j32[1] = s.part_signal_rd_cost[1][1] + s.geom_best_rd_cost[9 + q * 2 + 0]
                                                     + s.geom_best_rd_cost[9 + q * 2 + 1];
                j32[2] = s.part_signal_rd_cost[1][2] + s.geom_best_rd_cost[17 + q * 2 + 0]
                                                     + s.geom_best_rd_cost[17 + q * 2 + 1];
                j32[3] = s.part_signal_rd_cost[1][3] + j16_star[q * 4 + 0] + j16_star[q * 4 + 1]
                                                     + j16_star[q * 4 + 2] + j16_star[q * 4 + 3];
                const float j_opt = std::min({j32[0], j32[1], j32[2], j32[3]});
                j32_star[q] = j_opt;

                if (j32[0] <= j_opt * 1.002f && loc.low_reg_none_mv_var[1].size() < 16384) {
                    loc.low_reg_none_mv_var[1].push_back(s.feats.node_feats[1 + q][0]);
                }

                float logits[4]; int t1 = 0, t2 = 1; float margin = 0.0f;
                c32.evaluate_normalized(s.feats.node_feats[1 + q], logits, t1, t2, margin);
                const float j_t2 = std::min(j32[t1], j32[t2]);
                loc.cal_all[role][1].add_sample(margin, j_opt, j32[t1], j_t2);
                if (t1 == 0) loc.cal_none[role][1].add_sample(margin, j_opt, j32[t1], j_t2);
                else         loc.cal_split[role][1].add_sample(margin, j_opt, j32[t1], j_t2);
            }

            {
                float j64[4];
                j64[0] = s.part_signal_rd_cost[0][0] + s.geom_best_rd_cost[0];
                j64[1] = s.part_signal_rd_cost[0][1] + s.geom_best_rd_cost[1] + s.geom_best_rd_cost[2];
                j64[2] = s.part_signal_rd_cost[0][2] + s.geom_best_rd_cost[3] + s.geom_best_rd_cost[4];
                j64[3] = s.part_signal_rd_cost[0][3] + j32_star[0] + j32_star[1] + j32_star[2] + j32_star[3];
                const float j_opt = std::min({j64[0], j64[1], j64[2], j64[3]});

                if (j64[0] <= j_opt * 1.0015f && loc.low_reg_none_mv_var[0].size() < 16384) {
                    loc.low_reg_none_mv_var[0].push_back(s.feats.node_feats[0][0]);
                }

                float logits[4]; int t1 = 0, t2 = 1; float margin = 0.0f;
                c64.evaluate_normalized(s.feats.node_feats[0], logits, t1, t2, margin);
                const float j_t2 = std::min(j64[t1], j64[t2]);
                loc.cal_all[role][0].add_sample(margin, j_opt, j64[t1], j_t2);
                if (t1 == 0) loc.cal_none[role][0].add_sample(margin, j_opt, j64[t1], j_t2);
                else         loc.cal_split[role][0].add_sample(margin, j_opt, j64[t1], j_t2);

                loc.qp_reg_sum[qpb] += std::max(0.0, static_cast<double>(j64[t1] - j_opt));
                loc.qp_orc_sum[qpb] += std::max(1.0, static_cast<double>(j_opt));
                loc.qp_cnt[qpb] += 1;
            }

            for (int m = 0; m < 16; ++m) {
                if (s.mb_is_inter[m] == 0) continue;
                const float* ax = s.feats.mb_aux_feats[m];
                {
                    float logits[3]; int t1 = 0, t2 = 1; float margin = 0.0f;
                    c_filt.evaluate_normalized(ax, logits, t1, t2, margin);
                    const float* cf = s.mb_filter_rd_cost[m];
                    loc.cal_aux[0].add_sample(margin, std::min({cf[0], cf[1], cf[2]}), cf[t1], std::min(cf[t1], cf[t2]));
                }
                {
                    float logits[3]; int t1 = 0, t2 = 1; float margin = 0.0f;
                    c_rad.evaluate_normalized(ax, logits, t1, t2, margin);
                    const float* cr = s.mb_radius_rd_cost[m];
                    loc.cal_aux[1].add_sample(margin, std::min({cr[0], cr[1], cr[2]}), cr[t1], std::min(cr[t1], cr[t2]));
                }
                {
                    float logits[4]; int t1 = 0, t2 = 1; float margin = 0.0f;
                    c_tx.evaluate_normalized(ax, logits, t1, t2, margin);
                    const float* ct = s.mb_tx_rd_cost[m];
                    loc.cal_aux[2].add_sample(margin, std::min({ct[0], ct[1], ct[2], ct[3]}), ct[t1], std::min(ct[t1], ct[t2]));
                }
            }
        }
    }

    ThreadCalState merged{};
    for (int t = 0; t < n_threads; ++t) {
        const auto& src = tls[static_cast<size_t>(t)];
        for (int role = 0; role < 2; ++role) {
            for (int lvl = 0; lvl < 3; ++lvl) {
                merged.cal_none[role][lvl].merge_from(src.cal_none[role][lvl]);
                merged.cal_split[role][lvl].merge_from(src.cal_split[role][lvl]);
                merged.cal_all[role][lvl].merge_from(src.cal_all[role][lvl]);
            }
        }
        for (int a = 0; a < 3; ++a) merged.cal_aux[a].merge_from(src.cal_aux[a]);
        for (int b = 0; b < 4; ++b) {
            merged.qp_reg_sum[b] += src.qp_reg_sum[b];
            merged.qp_orc_sum[b] += src.qp_orc_sum[b];
            merged.qp_cnt[b] += src.qp_cnt[b];
        }
        for (int lvl = 0; lvl < 3; ++lvl) {
            merged.low_reg_none_mv_var[lvl].insert(
                merged.low_reg_none_mv_var[lvl].end(),
                src.low_reg_none_mv_var[lvl].begin(),
                src.low_reg_none_mv_var[lvl].end());
        }
    }

    const bool is_vp9 = (model.source_codec == static_cast<uint32_t>(SourceCodecKind::VP9));
    static constexpr double kNoneBudgets[3] = {0.0012, 0.0018, 0.0025};
    const float none_min_tau0 = is_vp9 ? 0.55f : 0.70f;
    const float split_min_tau0 = is_vp9 ? 0.48f : 0.55f;
    const float none_min_tau1 = is_vp9 ? 0.62f : 0.75f;
    const float split_min_tau1 = is_vp9 ? 0.54f : 0.60f;
    double d0 = 0.0, d1 = 0.0;
    for (int lvl = 0; lvl < 3; ++lvl) {
        model.thresholds.part_tau_hard[lvl] =
            merged.cal_all[0][lvl].select_hard_tau(0.0025, split_min_tau0, 2.80f, d0, d1);
        model.thresholds.part_tau_hard_none[0][lvl] =
            merged.cal_none[0][lvl].select_hard_tau(kNoneBudgets[lvl], none_min_tau0, 3.20f, d0, d1);
        model.thresholds.part_tau_hard_split[0][lvl] =
            merged.cal_split[0][lvl].select_hard_tau(0.0028, split_min_tau0, 3.00f, d0, d1);
        const float hard_ref_0 = std::min(model.thresholds.part_tau_hard_none[0][lvl],
                                          model.thresholds.part_tau_hard_split[0][lvl]);
        model.thresholds.part_tau_soft_role[0][lvl] =
            merged.cal_all[0][lvl].select_soft_band_tau(hard_ref_0, 0.0020, 0.12f, d0, d1);
        model.thresholds.part_tau_soft[lvl] = model.thresholds.part_tau_soft_role[0][lvl];

        if (merged.cal_all[1][lvl].total_n >= 32) {
            model.thresholds.part_tau_hard_none[1][lvl] =
                merged.cal_none[1][lvl].select_hard_tau(0.60 * kNoneBudgets[lvl], none_min_tau1, 3.40f, d0, d1);
            model.thresholds.part_tau_hard_split[1][lvl] =
                merged.cal_split[1][lvl].select_hard_tau(0.0040, split_min_tau1, 3.20f, d0, d1);
            const float hard_ref_1 = std::min(model.thresholds.part_tau_hard_none[1][lvl],
                                              model.thresholds.part_tau_hard_split[1][lvl]);
            model.thresholds.part_tau_soft_role[1][lvl] =
                merged.cal_all[1][lvl].select_soft_band_tau(hard_ref_1, 0.0012, 0.18f, d0, d1);
        } else {
            model.thresholds.part_tau_hard_none[1][lvl] =
                std::clamp(model.thresholds.part_tau_hard_none[0][lvl] * 1.18f, none_min_tau1, 3.40f);
            model.thresholds.part_tau_hard_split[1][lvl] =
                std::clamp(model.thresholds.part_tau_hard_split[0][lvl] * 1.18f, split_min_tau1, 3.20f);
            model.thresholds.part_tau_soft_role[1][lvl] =
                std::clamp(model.thresholds.part_tau_soft_role[0][lvl] * 1.15f, 0.18f, 2.50f);
        }

        auto& mv_vec = merged.low_reg_none_mv_var[lvl];
        if (mv_vec.size() >= 16) {
            const size_t idx92 = (mv_vec.size() * 92) / 100;
            std::nth_element(mv_vec.begin(), mv_vec.begin() + static_cast<ptrdiff_t>(idx92), mv_vec.end());
            model.thresholds.none_max_mv_var[lvl] = std::clamp(mv_vec[idx92], 0.60f, 4.50f);
        }
    }

    double tot_reg = 0.0, tot_orc = 0.0;
    for (int b = 0; b < 4; ++b) { tot_reg += merged.qp_reg_sum[b]; tot_orc += merged.qp_orc_sum[b]; }
    const double mean_rel = (tot_orc > 1e-6) ? (tot_reg / tot_orc) : 0.0;
    static constexpr float kPriorScale[4] = {1.12f, 1.00f, 0.92f, 0.85f};
    for (int b = 0; b < 4; ++b) {
        if (merged.qp_cnt[b] >= 16 && mean_rel > 1e-7) {
            const double rel_b = merged.qp_reg_sum[b] / std::max(1.0, merged.qp_orc_sum[b]);
            const float emp = static_cast<float>(std::sqrt(std::clamp(rel_b / mean_rel, 0.55, 1.65)));
            model.thresholds.qp_band_tau_scale[b] = std::clamp(0.5f * emp + 0.5f * kPriorScale[b], 0.80f, 1.25f);
        } else {
            model.thresholds.qp_band_tau_scale[b] = kPriorScale[b];
        }
    }

    model.thresholds.filter_tau_hard = merged.cal_aux[0].select_hard_tau(0.0040, 0.20f, 2.40f, d0, d1);
    model.thresholds.filter_tau_soft = merged.cal_aux[0].select_soft_band_tau(model.thresholds.filter_tau_hard, 0.0015, 0.08f, d0, d1);
    model.thresholds.mv_radius_tau_hard = merged.cal_aux[1].select_hard_tau(0.0050, 0.25f, 2.40f, d0, d1);
    model.thresholds.tx_tau_hard = merged.cal_aux[2].select_hard_tau(0.0050, 0.20f, 2.40f, d0, d1);

    if (verbose) {
        printf("[Calibration] Role-Aware Action-Asymmetric Thresholds (Normal vs Boosted):\n");
        const char* kLvlNames[3] = {"64x64", "32x32", "16x16"};
        for (int lvl = 0; lvl < 3; ++lvl) {
            printf("  - %s : Norm[none=%.3f, split=%.3f, soft=%.3f] | Boost[none=%.3f, split=%.3f, soft=%.3f] | max_mv_var=%.2f\n",
                   kLvlNames[lvl],
                   model.thresholds.part_tau_hard_none[0][lvl],
                   model.thresholds.part_tau_hard_split[0][lvl],
                   model.thresholds.part_tau_soft_role[0][lvl],
                   model.thresholds.part_tau_hard_none[1][lvl],
                   model.thresholds.part_tau_hard_split[1][lvl],
                   model.thresholds.part_tau_soft_role[1][lvl],
                   model.thresholds.none_max_mv_var[lvl]);
        }
        printf("  - QP-band scales: [CQ20=%.2f, CQ28=%.2f, CQ36=%.2f, CQ44=%.2f] | filt_soft=%.3f | mv_hard=%.3f | tx_hard=%.3f\n",
               model.thresholds.qp_band_tau_scale[0], model.thresholds.qp_band_tau_scale[1],
               model.thresholds.qp_band_tau_scale[2], model.thresholds.qp_band_tau_scale[3],
               model.thresholds.filter_tau_soft, model.thresholds.mv_radius_tau_hard, model.thresholds.tx_tau_hard);
    }
}

// ============================================================================
// Lever 3A: Hardware-in-the-Loop (HIL) libvpx BD-Rate vs Speedup Calibration
// ============================================================================
void run_hil_libvpx_calibration(
    const MultiGpuManager& gpu_mgr,
    const std::vector<std::string>& raw_val_clips,
    const std::vector<std::string>& holdout_clips,
    double hil_budget_sec,
    bool verbose,
    DiscoveredTranscodeModel& model) {

    if (hil_budget_sec <= 1.5) return;
    std::vector<std::string> clips;
    for (const auto& p : raw_val_clips) {
        if (!p.empty() && !is_holdout_video_path(p, holdout_clips) && std::filesystem::exists(p)) {
            clips.push_back(p);
        }
    }
    if (clips.empty()) return;

    const bool is_vp9 = (model.source_codec == static_cast<uint32_t>(SourceCodecKind::VP9));
    const int max_clips = (hil_budget_sec >= 90.0) ? 4 : ((hil_budget_sec >= 40.0) ? 2 : 1);
    if (static_cast<int>(clips.size()) > max_clips) clips.resize(static_cast<size_t>(max_clips));
    const int hil_frames = (hil_budget_sec >= 45.0) ? 30 : 18;
    static constexpr int kDefaultCqs[4] = {20, 28, 36, 44};
    static constexpr int kVp9TransrateCqs[4] = {24, 32, 40, 48};
    const int* const kCqs = is_vp9 ? kVp9TransrateCqs : kDefaultCqs;

    std::error_code ec;
    std::filesystem::create_directories("build/discovery_cache_v3", ec);
    const std::string tmp_ivf = "build/discovery_cache_v3/_hil_cal_tmp.ivf";

    Stopwatch sw_hil;
    const int V = static_cast<int>(clips.size());
    std::vector<std::array<double, 4>> stock_rate(static_cast<size_t>(V));
    std::vector<std::array<double, 4>> stock_psnr(static_cast<size_t>(V));
    double stock_wall_sum = 0.0;

    for (int v = 0; v < V; ++v) {
        for (int q = 0; q < 4; ++q) {
            TranscodeOptions opts;
            opts.input_path = clips[static_cast<size_t>(v)];
            opts.output_path = tmp_ivf;
            opts.backend = TranscodeBackend::LibvpxStock;
            opts.cpu_used = 2;
            opts.cq_level = kCqs[q];
            opts.libvpx_threads = 8;
            opts.keyint = 30;
            opts.max_frames = hil_frames;
            opts.verify_decode = true;
            opts.verbose = false;

            TranscodeStats st{};
            const bool ok = run_libvpx_transcode(gpu_mgr, model, opts, st);
            std::filesystem::remove(tmp_ivf, ec);
            if (!ok || st.output_bytes == 0 || st.avg_psnr_y <= 1.0) return;
            stock_rate[static_cast<size_t>(v)][static_cast<size_t>(q)] = static_cast<double>(st.output_bytes) * 8.0;
            stock_psnr[static_cast<size_t>(v)][static_cast<size_t>(q)] = st.avg_psnr_y;
            stock_wall_sum += std::max(1e-4, st.encode_wall_sec > 0.0 ? st.encode_wall_sec : st.wall_time_sec);
        }
        if (sw_hil.elapsed_sec() > hil_budget_sec * 0.45 && v + 1 < V) {
            clips.resize(static_cast<size_t>(v + 1));
            break;
        }
    }
    const int eff_V = static_cast<int>(clips.size());

    auto eval_guided = [&](const DiscoveredTranscodeModel& cand, double& out_spd, double& out_bd) -> bool {
        double guided_wall = 0.0;
        double bd_sum = 0.0;
        for (int v = 0; v < eff_V; ++v) {
            double tr[4] = {}, tp[4] = {};
            for (int q = 0; q < 4; ++q) {
                TranscodeOptions opts;
                opts.input_path = clips[static_cast<size_t>(v)];
                opts.output_path = tmp_ivf;
                opts.backend = TranscodeBackend::LibvpxGuided;
                opts.ablation = GuidanceAblationMask::AllNoAq;
                opts.cpu_used = 2;
                opts.cq_level = kCqs[q];
                opts.libvpx_threads = 8;
                opts.keyint = 30;
                opts.max_frames = hil_frames;
                opts.verify_decode = true;
                opts.verbose = false;

                TranscodeStats st{};
                const bool ok = run_libvpx_transcode(gpu_mgr, cand, opts, st);
                std::filesystem::remove(tmp_ivf, ec);
                if (!ok || st.output_bytes == 0 || st.avg_psnr_y <= 1.0) return false;
                tr[q] = static_cast<double>(st.output_bytes) * 8.0;
                tp[q] = st.avg_psnr_y;
                guided_wall += std::max(1e-4, st.encode_wall_sec > 0.0 ? st.encode_wall_sec : st.wall_time_sec);
            }
            bd_sum += compute_bjontegaard_bd_rate_4pt(
                stock_rate[static_cast<size_t>(v)].data(), stock_psnr[static_cast<size_t>(v)].data(), tr, tp);
        }
        out_spd = stock_wall_sum / std::max(1e-4, guided_wall);
        out_bd = bd_sum / static_cast<double>(eff_V);
        return true;
    };

    const double bd_cap = is_vp9 ? 0.65 : 0.85;
    auto hil_score = [bd_cap](double spd, double bd) -> double {
        if (bd <= bd_cap) return spd - 0.12 * std::max(0.0, bd + 0.20);
        return -10.0 - 4.0 * (bd - bd_cap) + 0.05 * spd;
    };

    double best_spd = 0.0, best_bd = 999.0;
    if (!eval_guided(model, best_spd, best_bd)) return;
    double best_obj = hil_score(best_spd, best_bd);
    GuidanceThresholds best_th = model.thresholds;

    auto try_th = [&](const GuidanceThresholds& th_cand) {
        if (sw_hil.elapsed_sec() >= hil_budget_sec * 0.92) return;
        DiscoveredTranscodeModel cand = model;
        cand.thresholds = th_cand;
        double spd = 0.0, bd = 999.0;
        if (eval_guided(cand, spd, bd)) {
            const double obj = hil_score(spd, bd);
            if (obj > best_obj + 0.004) {
                best_obj = obj; best_spd = spd; best_bd = bd; best_th = th_cand;
            }
        }
    };

    // 1. Global hard/soft threshold scale probes (safer-first + faster-tighter)
    for (float hs : {1.20f, 1.48f, 1.85f, 2.25f, 0.88f, 0.76f}) {
        GuidanceThresholds tc = best_th;
        for (int l = 0; l < 3; ++l) {
            tc.part_tau_hard[l] = std::clamp(tc.part_tau_hard[l] * hs, 0.45f, 3.80f);
            for (int r = 0; r < 2; ++r) {
                tc.part_tau_hard_none[r][l]  = std::clamp(tc.part_tau_hard_none[r][l] * hs, 0.60f, 3.90f);
                tc.part_tau_hard_split[r][l] = std::clamp(tc.part_tau_hard_split[r][l] * hs, 0.50f, 3.80f);
                tc.part_tau_soft_role[r][l]  = std::min(tc.part_tau_soft_role[r][l],
                    std::min(tc.part_tau_hard_none[r][l], tc.part_tau_hard_split[r][l]) - 0.08f);
            }
            tc.part_tau_soft[l] = tc.part_tau_soft_role[0][l];
        }
        tc.mv_radius_tau_hard = std::clamp(tc.mv_radius_tau_hard * hs, 0.35f, 3.50f);
        tc.filter_tau_hard    = std::clamp(tc.filter_tau_hard * hs, 0.35f, 3.50f);
        tc.tx_tau_hard        = std::clamp(tc.tx_tau_hard * hs, 0.35f, 3.60f);
        try_th(tc);
    }

    for (float ss : {1.25f, 0.82f, 1.50f, 0.65f}) {
        GuidanceThresholds tc = best_th;
        for (int l = 0; l < 3; ++l) {
            for (int r = 0; r < 2; ++r) {
                const float cap = std::min(tc.part_tau_hard_none[r][l], tc.part_tau_hard_split[r][l]) - 0.08f;
                tc.part_tau_soft_role[r][l] = std::clamp(tc.part_tau_soft_role[r][l] * ss, 0.10f, std::max(0.15f, cap));
            }
            tc.part_tau_soft[l] = tc.part_tau_soft_role[0][l];
        }
        tc.filter_tau_soft = std::clamp(tc.filter_tau_soft * ss, 0.08f, std::max(0.12f, tc.filter_tau_hard - 0.06f));
        try_th(tc);
    }

    // 2. Coordinate polish over individual tool thresholds
    for (float step : {0.18f, 0.09f}) {
        if (sw_hil.elapsed_sec() >= hil_budget_sec * 0.92) break;
        for (int coord = 0; coord < 8; ++coord) {
            if (sw_hil.elapsed_sec() >= hil_budget_sec * 0.92) break;
            for (float dir : {-1.0f, 1.0f}) {
                GuidanceThresholds tc = best_th;
                const float d = dir * step;
                if (coord < 3) {
                    const int l = coord;
                    for (int r = 0; r < 2; ++r) {
                        const float cap = std::min(tc.part_tau_hard_none[r][l], tc.part_tau_hard_split[r][l]) - 0.08f;
                        tc.part_tau_soft_role[r][l] = std::clamp(tc.part_tau_soft_role[r][l] + d, 0.10f, std::max(0.15f, cap));
                    }
                    tc.part_tau_soft[l] = tc.part_tau_soft_role[0][l];
                } else if (coord < 5) {
                    const int l = coord - 2; // lvl 1 (32x32) or 2 (16x16)
                    tc.part_tau_hard[l] = std::clamp(tc.part_tau_hard[l] + d, 0.45f, 3.60f);
                    for (int r = 0; r < 2; ++r) {
                        tc.part_tau_hard_split[r][l] = std::clamp(tc.part_tau_hard_split[r][l] + d, 0.45f, 3.60f);
                        tc.part_tau_hard_none[r][l]  = std::clamp(tc.part_tau_hard_none[r][l] + d, 0.60f, 3.70f);
                    }
                } else if (coord == 5) {
                    tc.mv_radius_tau_hard = std::clamp(tc.mv_radius_tau_hard + d, 0.35f, 3.20f);
                } else if (coord == 6) {
                    tc.filter_tau_soft = std::clamp(tc.filter_tau_soft + d, 0.08f, std::max(0.12f, tc.filter_tau_hard - 0.06f));
                } else {
                    tc.tx_tau_hard = std::clamp(tc.tx_tau_hard + d, 0.35f, 3.40f);
                }
                try_th(tc);
            }
        }
    }

    model.thresholds = best_th;
    model.telemetry.hil_calibrated_speedup = best_spd;
    model.telemetry.hil_calibrated_bdrate_pct = best_bd;
    if (verbose) {
        printf("[HIL-Calib] %d val clip(s) x %df (%.1fs): Speedup = %.2fx | 4-pt BD-rate vs Stock = %+.2f%%\n",
               eff_V, hil_frames, sw_hil.elapsed_sec(), best_spd, best_bd);
    }
}

// ============================================================================
// Lever 3B: Closed-Loop GPU Encoder Rollout Calibration (Exact Bitstream RDO)
// ============================================================================
void run_closed_loop_gpu_rollout_calibration(
    const MultiGpuManager& gpu_mgr,
    const std::vector<std::string>& raw_val_clips,
    const std::vector<std::string>& holdout_clips,
    double gpu_budget_sec,
    bool verbose,
    DiscoveredTranscodeModel& model) {

    if (gpu_budget_sec <= 1.5) return;
    std::vector<std::string> clips;
    for (const auto& p : raw_val_clips) {
        if (!p.empty() && !is_holdout_video_path(p, holdout_clips) && std::filesystem::exists(p)) {
            clips.push_back(p);
        }
    }
    if (clips.empty()) return;

    const bool is_vp9 = (model.source_codec == static_cast<uint32_t>(SourceCodecKind::VP9));
    const int max_clips = (gpu_budget_sec >= 60.0) ? 4 : ((gpu_budget_sec >= 24.0) ? 2 : 1);
    if (static_cast<int>(clips.size()) > max_clips) clips.resize(static_cast<size_t>(max_clips));
    const int gpu_frames = (gpu_budget_sec >= 24.0) ? 30 : 18;
    static constexpr int kDefaultCqs[4] = {20, 28, 36, 44};
    static constexpr int kVp9TransrateCqs[4] = {24, 32, 40, 48};
    const int* const kCqs = is_vp9 ? kVp9TransrateCqs : kDefaultCqs;

    std::error_code ec;
    std::filesystem::create_directories("build/discovery_cache_v3", ec);
    const std::string tmp_ivf = "build/discovery_cache_v3/_gpu_cal_tmp.ivf";

    Stopwatch sw_gpu;
    const int V = static_cast<int>(clips.size());
    std::vector<std::array<double, 4>> init_rate(static_cast<size_t>(V));
    std::vector<std::array<double, 4>> init_psnr(static_cast<size_t>(V));

    for (int v = 0; v < V; ++v) {
        for (int q = 0; q < 4; ++q) {
            TranscodeOptions opts;
            opts.input_path = clips[static_cast<size_t>(v)];
            opts.output_path = tmp_ivf;
            opts.backend = TranscodeBackend::CudaFast;
            opts.cq_level = kCqs[q];
            opts.keyint = 30;
            opts.max_frames = gpu_frames;
            opts.num_gpus = gpu_mgr.num_gpus();
            opts.enable_altref = true;
            opts.enable_segments = true;
            opts.verify_decode = true;
            opts.verbose = false;

            TranscodeStats st{};
            const bool ok = run_h264_to_vp9_transcode(gpu_mgr, model, opts, st);
            std::filesystem::remove(tmp_ivf, ec);
            if (!ok || st.output_bytes == 0 || st.avg_psnr_y <= 1.0 || st.max_recon_drift_lsb != 0) {
                return;
            }
            init_rate[static_cast<size_t>(v)][static_cast<size_t>(q)] = static_cast<double>(st.output_bytes) * 8.0;
            init_psnr[static_cast<size_t>(v)][static_cast<size_t>(q)] = st.avg_psnr_y;
        }
        if (sw_gpu.elapsed_sec() > gpu_budget_sec * 0.35 && v + 1 < V) {
            clips.resize(static_cast<size_t>(v + 1));
            break;
        }
    }
    const int eff_V = static_cast<int>(clips.size());

    double best_bd_vs_init = 0.0;
    DiscoveredTranscodeModel best_m = model;

    auto try_gpu_cand = [&](const DiscoveredTranscodeModel& cand) {
        if (sw_gpu.elapsed_sec() >= gpu_budget_sec * 0.93) return;
        double bd_sum = 0.0;
        for (int v = 0; v < eff_V; ++v) {
            double tr[4] = {}, tp[4] = {};
            for (int q = 0; q < 4; ++q) {
                TranscodeOptions opts;
                opts.input_path = clips[static_cast<size_t>(v)];
                opts.output_path = tmp_ivf;
                opts.backend = TranscodeBackend::CudaFast;
                opts.cq_level = kCqs[q];
                opts.keyint = 30;
                opts.max_frames = gpu_frames;
                opts.num_gpus = gpu_mgr.num_gpus();
                opts.enable_altref = true;
                opts.enable_segments = true;
                opts.verify_decode = true;
                opts.verbose = false;

                TranscodeStats st{};
                const bool ok = run_h264_to_vp9_transcode(gpu_mgr, cand, opts, st);
                std::filesystem::remove(tmp_ivf, ec);
                if (!ok || st.output_bytes == 0 || st.avg_psnr_y <= 1.0 || st.max_recon_drift_lsb != 0) {
                    return;
                }
                tr[q] = static_cast<double>(st.output_bytes) * 8.0;
                tp[q] = st.avg_psnr_y;
            }
            bd_sum += compute_bjontegaard_bd_rate_4pt(
                init_rate[static_cast<size_t>(v)].data(), init_psnr[static_cast<size_t>(v)].data(), tr, tp);
        }
        const double mean_bd = bd_sum / static_cast<double>(eff_V);
        if (mean_bd < best_bd_vs_init - 0.01) {
            best_bd_vs_init = mean_bd;
            best_m = cand;
        }
    };

    // 1. Deadzone DC/AC rounding bias shifts (uniform + per-TX)
    for (int shift : {-25, 25, -45, 45}) {
        {
            DiscoveredTranscodeModel c = best_m;
            for (int t = 0; t < 4; ++t) {
                c.deadzone_round_ac_permille[t] = static_cast<uint16_t>(
                    std::clamp(static_cast<int>(c.deadzone_round_ac_permille[t]) + shift, 280, 520));
            }
            try_gpu_cand(c);
        }
        {
            DiscoveredTranscodeModel c = best_m;
            for (int t = 0; t < 4; ++t) {
                c.deadzone_round_dc_permille[t] = static_cast<uint16_t>(
                    std::clamp(static_cast<int>(c.deadzone_round_dc_permille[t]) + shift, 320, 560));
            }
            try_gpu_cand(c);
        }
    }

    // 2. GOP / AltRef promotion & segmentation activity weights
    for (int arf_len : {6, 8, 10, 12}) {
        if (arf_len == best_m.gop.arf_interval) continue;
        DiscoveredTranscodeModel c = best_m;
        c.gop.arf_interval = arf_len;
        try_gpu_cand(c);
    }
    for (int arf_boost : {-36, -28, -20, -14}) {
        if (arf_boost == best_m.gop.arf_qindex_boost) continue;
        DiscoveredTranscodeModel c = best_m;
        c.gop.arf_qindex_boost = arf_boost;
        try_gpu_cand(c);
    }
    for (float seg_d : {-0.12f, 0.12f}) {
        DiscoveredTranscodeModel c = best_m;
        c.seg_spatial_var_weight = std::clamp(c.seg_spatial_var_weight + seg_d, 0.05f, 0.95f);
        try_gpu_cand(c);
    }

    // 3. Closed-loop Partition Circuit Decision Bias Polish (64x64, 32x32, 16x16)
    for (float bstep : {0.16f, 0.08f}) {
        if (sw_gpu.elapsed_sec() >= gpu_budget_sec * 0.93) break;
        for (int lvl = 0; lvl < 3; ++lvl) {
            for (int k = 0; k < 4; ++k) {
                if (sw_gpu.elapsed_sec() >= gpu_budget_sec * 0.93) break;
                for (float dir : {-1.0f, 1.0f}) {
                    DiscoveredTranscodeModel c = best_m;
                    const float delta = dir * bstep;
                    if (lvl == 0) {
                        c.part_64x64.bias[k] += delta;
                        if (c.has_boosted_circuits) c.boosted_part_64x64.bias[k] += delta;
                    } else if (lvl == 1) {
                        c.part_32x32.bias[k] += delta;
                        if (c.has_boosted_circuits) c.boosted_part_32x32.bias[k] += delta;
                    } else {
                        c.part_16x16.bias[k] += delta;
                        if (c.has_boosted_circuits) c.boosted_part_16x16.bias[k] += delta;
                    }
                    try_gpu_cand(c);
                }
            }
        }
    }

    model = best_m;
    model.telemetry.closed_loop_gpu_bdrate_gain_pct = std::max(0.0, -best_bd_vs_init);
    if (verbose) {
        printf("[GPU-Rollout-Calib] %d val clip(s) x %df (%.1fs): Closed-loop 4-pt BD-rate delta = %+.2f%% (0-LSB drift OK)\n",
               eff_V, gpu_frames, sw_gpu.elapsed_sec(), best_bd_vs_init);
    }
}

double compute_role_aware_hard_tree_mean_rd(
    const std::vector<SuperblockOracleSample>& corpus,
    const DiscoveredTranscodeModel& m) {
    const int n_sb = static_cast<int>(corpus.size());
    if (n_sb <= 0) return 0.0;
    double sum_rd = 0.0;
    #pragma omp parallel for reduction(+:sum_rd) schedule(static)
    for (int idx = 0; idx < n_sb; ++idx) {
        const SuperblockOracleSample& smp = corpus[static_cast<size_t>(idx)];
        const bool boost = (smp.is_boosted_frame != 0 && m.has_boosted_circuits != 0);
        const auto& c64 = boost ? m.boosted_part_64x64 : m.part_64x64;
        const auto& c32 = boost ? m.boosted_part_32x32 : m.part_32x32;
        const auto& c16 = boost ? m.boosted_part_16x16 : m.part_16x16;

        const int p64 = c64.argmax(smp.feats.node_feats[0]);
        float cost = smp.part_signal_rd_cost[0][p64];
        if (p64 == 0) cost += smp.geom_best_rd_cost[0];
        else if (p64 == 1) cost += smp.geom_best_rd_cost[1] + smp.geom_best_rd_cost[2];
        else if (p64 == 2) cost += smp.geom_best_rd_cost[3] + smp.geom_best_rd_cost[4];
        else {
            for (int q = 0; q < 4; ++q) {
                const int p32 = c32.argmax(smp.feats.node_feats[1 + q]);
                cost += smp.part_signal_rd_cost[1][p32];
                if (p32 == 0) cost += smp.geom_best_rd_cost[5 + q];
                else if (p32 == 1) cost += smp.geom_best_rd_cost[9 + q * 2 + 0] + smp.geom_best_rd_cost[9 + q * 2 + 1];
                else if (p32 == 2) cost += smp.geom_best_rd_cost[17 + q * 2 + 0] + smp.geom_best_rd_cost[17 + q * 2 + 1];
                else {
                    for (int sub = 0; sub < 4; ++sub) {
                        const int idx16 = q * 4 + sub;
                        const int p16 = c16.argmax(smp.feats.node_feats[5 + idx16]);
                        cost += smp.part_signal_rd_cost[2][p16];
                        if (p16 == 0) cost += smp.geom_best_rd_cost[25 + idx16];
                        else if (p16 == 1) cost += smp.geom_best_rd_cost[41 + idx16 * 2 + 0] + smp.geom_best_rd_cost[41 + idx16 * 2 + 1];
                        else if (p16 == 2) cost += smp.geom_best_rd_cost[73 + idx16 * 2 + 0] + smp.geom_best_rd_cost[73 + idx16 * 2 + 1];
                        else cost += smp.geom_best_rd_cost[105 + idx16 * 4 + 0] + smp.geom_best_rd_cost[105 + idx16 * 4 + 1]
                                   + smp.geom_best_rd_cost[105 + idx16 * 4 + 2] + smp.geom_best_rd_cost[105 + idx16 * 4 + 3];
                    }
                }
            }
        }
        sum_rd += static_cast<double>(cost);
    }
    return sum_rd / static_cast<double>(n_sb);
}

struct RoleSearchResult {
    BilinearCircuit<24, 4, 20> p64;
    BilinearCircuit<24, 4, 20> p32;
    BilinearCircuit<24, 4, 20> p16;
    BilinearCircuit<12, 3, 14> filt;
    BilinearCircuit<12, 3, 12> rad;
    BilinearCircuit<12, 4, 14> tx;
    double oracle_mean_rd = 0.0;
    double discovered_pure_rd = 0.0;
    int initial_rank = 0;
    int final_rank = 0;
    uint64_t total_evals = 0;
    uint64_t accepted_flips = 0;
    uint64_t accepted_plus_moves = 0;
    uint64_t successful_rank_reductions = 0;
};

RoleSearchResult run_role_circuit_search(
    const char* role_name,
    const MultiGpuManager& gpu_mgr,
    const std::vector<SuperblockOracleSample>& role_corpus,
    const DiscoveryConfig& cfg,
    double role_budget_sec,
    int role_max_iters,
    const DiscoveredTranscodeModel* warm_seed,
    DiscoveredTranscodeModel& io_ckpt_model,
    bool is_boosted_role) {

    Stopwatch sw_role;
    RoleSearchResult res{};
    const DiscoveredTranscodeModel naive_model = make_naive_1to1_baseline_model();
    const DiscoveredTranscodeModel heur_model  = make_handcrafted_heuristic_baseline_model();
    const bool is_vp9_codec = (cfg.target_codec == SourceCodecKind::VP9);
    const DiscoveredTranscodeModel vp9_seed_model = make_vp9_transrate_warm_seed_model();

    const int init_rank_part = std::clamp(cfg.initial_rank_part, 1, 20);
    const int min_rank_part  = std::clamp(cfg.target_min_rank_part, 1, init_rank_part);
    constexpr int kInitRankFilt = 12;
    constexpr int kInitRankRad  = 10;
    constexpr int kInitRankTx   = 12;
    res.initial_rank = 3 * init_rank_part + kInitRankFilt + kInitRankRad + kInitRankTx;

    if (role_corpus.empty()) {
        const auto& fb = (warm_seed != nullptr) ? *warm_seed : heur_model;
        res.p64 = fb.part_64x64; res.p32 = fb.part_32x32; res.p16 = fb.part_16x16;
        res.filt = fb.interp_filter; res.rad = fb.subpel_radius; res.tx = fb.tx_size;
        res.final_rank = res.p64.active_rank + res.p32.active_rank + res.p16.active_rank +
                         res.filt.active_rank + res.rad.active_rank + res.tx.active_rank;
        return res;
    }

    GpuOracleEvaluator evaluator(gpu_mgr, role_corpus);
    double oracle_sum = 0.0;
    #pragma omp parallel for reduction(+:oracle_sum) schedule(static)
    for (int i = 0; i < static_cast<int>(role_corpus.size()); ++i) {
        oracle_sum += static_cast<double>(role_corpus[static_cast<size_t>(i)].oracle_optimal_tree_rd_cost);
    }
    res.oracle_mean_rd = oracle_sum / static_cast<double>(role_corpus.size());

    double naive_part_rd = 0.0, heur_part_rd = 0.0;
    evaluator.evaluate_partition_batch(&naive_model.part_64x64, &naive_model.part_32x32, &naive_model.part_16x16, 1, &naive_part_rd);
    evaluator.evaluate_partition_batch(&heur_model.part_64x64, &heur_model.part_32x32, &heur_model.part_16x16, 1, &heur_part_rd);
    double naive_filt_rd = 0.0, naive_rad_rd = 0.0, naive_tx_rd = 0.0;
    evaluator.evaluate_aux_circuits(&naive_model.interp_filter, &naive_model.subpel_radius, &naive_model.tx_size,
                                    1, &naive_filt_rd, &naive_rad_rd, &naive_tx_rd);
    res.total_evals += 3;

    const HostCounterfactualDataset ds = build_host_counterfactual_dataset(role_corpus, 8192);
    const int R_pop = std::max(16, cfg.num_Replicas);
    const double regret_scale = std::max(1.0, std::min(naive_part_rd, heur_part_rd) - res.oracle_mean_rd);
    const double t_min = std::max(0.015, 0.0020 * regret_scale);
    const double t_max = std::max(1.50, 0.38 * regret_scale);

    std::vector<double> temps(static_cast<size_t>(R_pop));
    for (int m = 0; m < R_pop; ++m) {
        const double frac = (R_pop > 1) ? (static_cast<double>(m) / static_cast<double>(R_pop - 1)) : 0.0;
        temps[static_cast<size_t>(m)] = t_min * std::pow(t_max / t_min, frac);
    }

    std::vector<BilinearCircuit<24, 4, 20>> pop_p64(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<24, 4, 20>> pop_p32(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<24, 4, 20>> pop_p16(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<12, 3, 14>> pop_filt(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<12, 3, 12>> pop_rad(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<12, 4, 14>> pop_tx(static_cast<size_t>(R_pop));

    std::vector<std::mt19937_64> rngs(static_cast<size_t>(R_pop));
    const uint64_t role_salt = is_boosted_role ? 0xD1B54A32D192ED03ULL : 0ULL;
    for (int m = 0; m < R_pop; ++m) {
        rngs[static_cast<size_t>(m)].seed((0x9E3779B97F4A7C15ULL ^ role_salt) ^ (static_cast<uint64_t>(m + 1) * 0xBF58476D1CE4E5B9ULL));
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m < R_pop; ++m) {
        auto& rng = rngs[static_cast<size_t>(m)];
        if (warm_seed != nullptr && (m == 0 || m % 4 == 0)) {
            pop_p64[m] = warm_seed->part_64x64;
            pop_p32[m] = warm_seed->part_32x32;
            pop_p16[m] = warm_seed->part_16x16;
            pop_filt[m] = warm_seed->interp_filter;
            pop_rad[m]  = warm_seed->subpel_radius;
            pop_tx[m]   = warm_seed->tx_size;
            if (m > 0) {
                while (pop_p64[m].active_rank < init_rank_part) apply_plus_transition(pop_p64[m], rng, 0.05f);
                while (pop_p32[m].active_rank < init_rank_part) apply_plus_transition(pop_p32[m], rng, 0.05f);
                while (pop_p16[m].active_rank < init_rank_part) apply_plus_transition(pop_p16[m], rng, 0.05f);
            }
            continue;
        }

        const auto& base_part_model = (m % 3 == 1)
            ? naive_model
            : ((is_vp9_codec && (m % 3 == 2)) ? vp9_seed_model : heur_model);
        pop_p64[m] = base_part_model.part_64x64;
        pop_p32[m] = base_part_model.part_32x32;
        pop_p16[m] = base_part_model.part_16x16;
        pop_filt[m] = heur_model.interp_filter;
        pop_rad[m]  = heur_model.subpel_radius;
        pop_tx[m]   = heur_model.tx_size;

        pop_p64[m].active_rank = init_rank_part;
        pop_p32[m].active_rank = init_rank_part;
        pop_p16[m].active_rank = init_rank_part;
        pop_filt[m].active_rank = kInitRankFilt;
        pop_rad[m].active_rank  = kInitRankRad;
        pop_tx[m].active_rank   = kInitRankTx;

        const int max_struct_r = is_vp9_codec ? 20 : 16;
        for (int r = 0; r < init_rank_part; ++r) {
            if (m < R_pop / 2 && r < max_struct_r) {
                set_structured_part_term(pop_p64[m], r, r + m, cfg.target_codec);
                set_structured_part_term(pop_p32[m], r, r + m + 3, cfg.target_codec);
                set_structured_part_term(pop_p16[m], r, r + m + 7, cfg.target_codec);
            } else {
                seed_sparse_vec(pop_p64[m].U[r], rng, 3); seed_sparse_vec(pop_p64[m].V[r], rng, 3);
                seed_sparse_vec(pop_p32[m].U[r], rng, 3); seed_sparse_vec(pop_p32[m].V[r], rng, 3);
                seed_sparse_vec(pop_p16[m].U[r], rng, 3); seed_sparse_vec(pop_p16[m].V[r], rng, 3);
            }
        }
        for (int r = 0; r < kInitRankFilt; ++r) {
            if (m < R_pop / 2 && r < 10) set_structured_aux_term(pop_filt[m], r, r + m);
            else { seed_sparse_vec(pop_filt[m].U[r], rng, 3); seed_sparse_vec(pop_filt[m].V[r], rng, 3); }
        }
        for (int r = 0; r < kInitRankRad; ++r) {
            if (m < R_pop / 2 && r < 10) set_structured_aux_term(pop_rad[m], r, r + m + 2);
            else { seed_sparse_vec(pop_rad[m].U[r], rng, 3); seed_sparse_vec(pop_rad[m].V[r], rng, 3); }
        }
        for (int r = 0; r < kInitRankTx; ++r) {
            if (m < R_pop / 2 && r < 10) set_structured_aux_term(pop_tx[m], r, r + m + 4);
            else { seed_sparse_vec(pop_tx[m].U[r], rng, 3); seed_sparse_vec(pop_tx[m].V[r], rng, 3); }
        }

        if (m >= 1 && m <= 8) {
            const float tau = 0.12f + 0.09f * static_cast<float>(m);
            refit_partition_hierarchy_coupled(pop_p64[m], pop_p32[m], pop_p16[m], role_corpus, ds, 22, tau);
            if (ds.num_inter_mb > 0) {
                refit_circuit_continuous_head_regret(pop_filt[m], ds.feats_aux.data(), ds.costs_filt.data(), ds.num_inter_mb, 20, tau);
                refit_circuit_continuous_head_regret(pop_rad[m],  ds.feats_aux.data(), ds.costs_rad.data(),  ds.num_inter_mb, 20, tau);
                refit_circuit_continuous_head_regret(pop_tx[m],   ds.feats_aux.data(), ds.costs_tx.data(),   ds.num_inter_mb, 20, tau);
            }
        } else if (m > 8) {
            const float sigma = 0.08f + 0.25f * static_cast<float>(m) / static_cast<float>(R_pop);
            mutate_continuous_weights(pop_p64[m], rng, sigma);
            mutate_continuous_weights(pop_p32[m], rng, sigma);
            mutate_continuous_weights(pop_p16[m], rng, sigma);
            mutate_continuous_weights(pop_filt[m], rng, sigma);
            mutate_continuous_weights(pop_rad[m], rng, sigma);
            mutate_continuous_weights(pop_tx[m], rng, sigma);
        }
    }
    auto part_regularizer = [&](int idx, const auto& v64, const auto& v32, const auto& v16) -> double {
        const int r_sum = v64[idx].active_rank + v32[idx].active_rank + v16[idx].active_rank;
        const int nnz = v64[idx].count_nonzero_factors() + v32[idx].count_nonzero_factors() + v16[idx].count_nonzero_factors();
        return cfg.rank_penalty_lambda * static_cast<double>(r_sum) + 0.01 * static_cast<double>(nnz);
    };
    auto aux_regularizer = [&](const auto& c) -> double {
        return 0.25 * cfg.rank_penalty_lambda * static_cast<double>(c.active_rank) +
               0.01 * static_cast<double>(c.count_nonzero_factors());
    };

    std::vector<double> cur_part_rd(static_cast<size_t>(R_pop), 0.0);
    std::vector<double> cur_filt_rd(static_cast<size_t>(R_pop), 0.0);
    std::vector<double> cur_rad_rd(static_cast<size_t>(R_pop), 0.0);
    std::vector<double> cur_tx_rd(static_cast<size_t>(R_pop), 0.0);

    evaluator.evaluate_partition_batch(pop_p64.data(), pop_p32.data(), pop_p16.data(), R_pop, cur_part_rd.data());
    evaluator.evaluate_aux_circuits(pop_filt.data(), pop_rad.data(), pop_tx.data(), R_pop,
                                    cur_filt_rd.data(), cur_rad_rd.data(), cur_tx_rd.data());
    res.total_evals += static_cast<uint64_t>(R_pop) * 2ULL;

    BilinearCircuit<24, 4, 20> champ_p64 = (warm_seed != nullptr) ? warm_seed->part_64x64 : heur_model.part_64x64;
    BilinearCircuit<24, 4, 20> champ_p32 = (warm_seed != nullptr) ? warm_seed->part_32x32 : heur_model.part_32x32;
    BilinearCircuit<24, 4, 20> champ_p16 = (warm_seed != nullptr) ? warm_seed->part_16x16 : heur_model.part_16x16;
    double champ_part_rd = (heur_part_rd <= naive_part_rd) ? heur_part_rd : naive_part_rd;
    if (heur_part_rd > naive_part_rd && warm_seed == nullptr) {
        champ_p64 = naive_model.part_64x64;
        champ_p32 = naive_model.part_32x32;
        champ_p16 = naive_model.part_16x16;
    }
    if (warm_seed != nullptr) {
        double ws_rd = 0.0;
        evaluator.evaluate_partition_batch(&champ_p64, &champ_p32, &champ_p16, 1, &ws_rd);
        res.total_evals += 1;
        champ_part_rd = std::min(champ_part_rd, ws_rd);
    } else if (is_vp9_codec) {
        double vp9_ws_rd = 0.0;
        evaluator.evaluate_partition_batch(
            &vp9_seed_model.part_64x64, &vp9_seed_model.part_32x32, &vp9_seed_model.part_16x16,
            1, &vp9_ws_rd);
        res.total_evals += 1;
        if (vp9_ws_rd < champ_part_rd) {
            champ_part_rd = vp9_ws_rd;
            champ_p64 = vp9_seed_model.part_64x64;
            champ_p32 = vp9_seed_model.part_32x32;
            champ_p16 = vp9_seed_model.part_16x16;
        }
    }

    BilinearCircuit<12, 3, 14> champ_filt = (warm_seed != nullptr) ? warm_seed->interp_filter : naive_model.interp_filter;
    BilinearCircuit<12, 3, 12> champ_rad  = (warm_seed != nullptr) ? warm_seed->subpel_radius : naive_model.subpel_radius;
    BilinearCircuit<12, 4, 14> champ_tx   = (warm_seed != nullptr) ? warm_seed->tx_size       : naive_model.tx_size;
    double champ_filt_rd = naive_filt_rd, champ_rad_rd = naive_rad_rd, champ_tx_rd = naive_tx_rd;

    for (int m = 0; m < R_pop; ++m) {
        if (cur_part_rd[m] < champ_part_rd) {
            champ_part_rd = cur_part_rd[m];
            champ_p64 = pop_p64[m]; champ_p32 = pop_p32[m]; champ_p16 = pop_p16[m];
        }
        if (cur_filt_rd[m] < champ_filt_rd) { champ_filt_rd = cur_filt_rd[m]; champ_filt = pop_filt[m]; }
        if (cur_rad_rd[m]  < champ_rad_rd)  { champ_rad_rd  = cur_rad_rd[m];  champ_rad  = pop_rad[m];  }
        if (cur_tx_rd[m]   < champ_tx_rd)   { champ_tx_rd   = cur_tx_rd[m];   champ_tx   = pop_tx[m];   }
    }

    std::vector<BilinearCircuit<24, 4, 20>> cand_p64(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<24, 4, 20>> cand_p32(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<24, 4, 20>> cand_p16(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<12, 3, 14>> cand_filt(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<12, 3, 12>> cand_rad(static_cast<size_t>(R_pop));
    std::vector<BilinearCircuit<12, 4, 14>> cand_tx(static_cast<size_t>(R_pop));

    std::vector<double> cand_part_rd(static_cast<size_t>(R_pop), 0.0);
    std::vector<double> cand_filt_rd(static_cast<size_t>(R_pop), 0.0);
    std::vector<double> cand_rad_rd(static_cast<size_t>(R_pop), 0.0);
    std::vector<double> cand_tx_rd(static_cast<size_t>(R_pop), 0.0);

    std::vector<MoveKind> part_move_kind(static_cast<size_t>(R_pop), MoveKind::ContinuousPolish);
    std::vector<MoveKind> aux_move_kind(static_cast<size_t>(R_pop), MoveKind::ContinuousPolish);
    std::vector<int> stagnation(static_cast<size_t>(R_pop), 0);

    const int max_iters = (role_budget_sec > 0.0) ? 1000000 : std::max(16, role_max_iters);
    double last_log_sec = 0.0;
    double last_ckpt_sec = 0.0;

    for (int iter = 0; iter < max_iters; ++iter) {
        const double el = sw_role.elapsed_sec();
        if (role_budget_sec > 0.0 && el >= role_budget_sec * 0.80) break;

        const float prog = (role_budget_sec > 0.0)
            ? static_cast<float>(std::clamp(el / std::max(0.1, role_budget_sec * 0.80), 0.0, 1.0))
            : (static_cast<float>(iter) / static_cast<float>(std::max(1, max_iters)));
        const float cool = 1.0f - 0.55f * prog;

        #pragma omp parallel for schedule(static)
        for (int m = 0; m < R_pop; ++m) {
            auto& rng = rngs[static_cast<size_t>(m)];
            cand_p64[m] = pop_p64[m]; cand_p32[m] = pop_p32[m]; cand_p16[m] = pop_p16[m];
            cand_filt[m] = pop_filt[m]; cand_rad[m] = pop_rad[m]; cand_tx[m] = pop_tx[m];

            const float temp_ratio = static_cast<float>(m) / static_cast<float>(std::max(1, R_pop - 1));
            const float step_sigma = cool * (0.015f + 0.18f * temp_ratio * temp_ratio);
            const int target_lvl = static_cast<int>(rng() % 4ULL);

            auto pick_and_mutate_part = [&](BilinearCircuit<24, 4, 20>& c, bool allow_plus) -> MoveKind {
                if (allow_plus && stagnation[m] >= 7 && c.active_rank < 20 && (rng() % 100ULL) < 45ULL) {
                    if (apply_plus_transition(c, rng, 0.0f)) return MoveKind::PlusTransition;
                }
                const uint64_t roll = rng() % 100ULL;
                if (roll < 38ULL && c.active_rank >= 2) {
                    apply_algebraic_bilinear_flip(c, rng);
                    return MoveKind::AlgebraicFlip;
                } else if (roll < 66ULL) {
                    mutate_sparse_factor(c, rng);
                    mutate_continuous_weights(c, rng, 0.5f * step_sigma);
                    return MoveKind::SparseFactor;
                } else {
                    mutate_continuous_weights(c, rng, step_sigma);
                    return MoveKind::ContinuousPolish;
                }
            };

            const bool cold_half = (m < (R_pop * 2) / 3);
            if (target_lvl == 0)      part_move_kind[m] = pick_and_mutate_part(cand_p64[m], cold_half);
            else if (target_lvl == 1) part_move_kind[m] = pick_and_mutate_part(cand_p32[m], cold_half);
            else if (target_lvl == 2) part_move_kind[m] = pick_and_mutate_part(cand_p16[m], cold_half);
            else {
                part_move_kind[m] = pick_and_mutate_part(cand_p64[m], false);
                pick_and_mutate_part(cand_p32[m], false);
                pick_and_mutate_part(cand_p16[m], false);
            }

            const uint64_t aroll = rng() % 100ULL;
            if (stagnation[m] >= 9 && cold_half && aroll < 18ULL) {
                bool p1 = apply_plus_transition(cand_filt[m], rng, 0.0f);
                bool p2 = apply_plus_transition(cand_rad[m], rng, 0.0f);
                bool p3 = apply_plus_transition(cand_tx[m], rng, 0.0f);
                aux_move_kind[m] = (p1 || p2 || p3) ? MoveKind::PlusTransition : MoveKind::ContinuousPolish;
            } else if (aroll < 48ULL) {
                apply_algebraic_bilinear_flip(cand_filt[m], rng);
                apply_algebraic_bilinear_flip(cand_rad[m], rng);
                apply_algebraic_bilinear_flip(cand_tx[m], rng);
                aux_move_kind[m] = MoveKind::AlgebraicFlip;
            } else if (aroll < 74ULL) {
                mutate_sparse_factor(cand_filt[m], rng);
                mutate_sparse_factor(cand_rad[m], rng);
                mutate_sparse_factor(cand_tx[m], rng);
                aux_move_kind[m] = MoveKind::SparseFactor;
            } else {
                mutate_continuous_weights(cand_filt[m], rng, step_sigma);
                mutate_continuous_weights(cand_rad[m], rng, step_sigma);
                mutate_continuous_weights(cand_tx[m], rng, step_sigma);
                aux_move_kind[m] = MoveKind::ContinuousPolish;
            }
        }

        evaluator.evaluate_partition_batch(cand_p64.data(), cand_p32.data(), cand_p16.data(), R_pop, cand_part_rd.data());
        evaluator.evaluate_aux_circuits(cand_filt.data(), cand_rad.data(), cand_tx.data(), R_pop,
                                        cand_filt_rd.data(), cand_rad_rd.data(), cand_tx_rd.data());
        res.total_evals += static_cast<uint64_t>(R_pop) * 2ULL;

        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int m = 0; m < R_pop; ++m) {
            auto& rng = rngs[static_cast<size_t>(m)];
            const double T = temps[static_cast<size_t>(m)];
            const double cur_reg = part_regularizer(m, pop_p64, pop_p32, pop_p16);
            const double cand_reg = part_regularizer(m, cand_p64, cand_p32, cand_p16);
            const double eff_cand_reg = (part_move_kind[m] == MoveKind::PlusTransition)
                ? (cur_reg + 0.05 * (cand_reg - cur_reg)) : cand_reg;
            const double dE = (cand_part_rd[m] + eff_cand_reg) - (cur_part_rd[m] + cur_reg);

            if (dE <= 0.0 || u01(rng) < std::exp(-dE / T)) {
                pop_p64[m] = cand_p64[m]; pop_p32[m] = cand_p32[m]; pop_p16[m] = cand_p16[m];
                const bool improved = (cand_part_rd[m] + 1e-6 < cur_part_rd[m]);
                cur_part_rd[m] = cand_part_rd[m];
                stagnation[m] = improved ? 0 : (stagnation[m] + 1);
                if (part_move_kind[m] == MoveKind::AlgebraicFlip) ++res.accepted_flips;
                else if (part_move_kind[m] == MoveKind::PlusTransition) { ++res.accepted_plus_moves; stagnation[m] = 0; }
                if (cur_part_rd[m] < champ_part_rd) {
                    champ_part_rd = cur_part_rd[m];
                    champ_p64 = pop_p64[m]; champ_p32 = pop_p32[m]; champ_p16 = pop_p16[m];
                }
            } else {
                stagnation[m]++;
            }

            const double T_aux = std::max(0.005, 0.25 * T);
            auto mh_accept_aux = [&](auto& cur_c, const auto& cnd_c, double& cur_rd, double cnd_rd, auto& ch_c, double& ch_rd) {
                const double r_cur = aux_regularizer(cur_c);
                const double r_cnd = (aux_move_kind[m] == MoveKind::PlusTransition) ? r_cur : aux_regularizer(cnd_c);
                const double de = (cnd_rd + r_cnd) - (cur_rd + r_cur);
                if (de <= 0.0 || u01(rng) < std::exp(-de / T_aux)) {
                    cur_c = cnd_c; cur_rd = cnd_rd;
                    if (aux_move_kind[m] == MoveKind::AlgebraicFlip) ++res.accepted_flips;
                    else if (aux_move_kind[m] == MoveKind::PlusTransition) ++res.accepted_plus_moves;
                    if (cur_rd < ch_rd) { ch_rd = cur_rd; ch_c = cur_c; }
                }
            };
            mh_accept_aux(pop_filt[m], cand_filt[m], cur_filt_rd[m], cand_filt_rd[m], champ_filt, champ_filt_rd);
            mh_accept_aux(pop_rad[m],  cand_rad[m],  cur_rad_rd[m],  cand_rad_rd[m],  champ_rad,  champ_rad_rd);
            mh_accept_aux(pop_tx[m],   cand_tx[m],   cur_tx_rd[m],   cand_tx_rd[m],   champ_tx,   champ_tx_rd);
        }

        // Parallel Tempering Replica Exchange
        for (int m = (iter & 1); m + 1 < R_pop; m += 2) {
            const double beta_lo = 1.0 / temps[static_cast<size_t>(m)];
            const double beta_hi = 1.0 / temps[static_cast<size_t>(m + 1)];
            const double E_lo = cur_part_rd[m] + part_regularizer(m, pop_p64, pop_p32, pop_p16);
            const double E_hi = cur_part_rd[m + 1] + part_regularizer(m + 1, pop_p64, pop_p32, pop_p16);
            const double log_acc = (beta_lo - beta_hi) * (E_lo - E_hi);
            if (log_acc >= 0.0 || u01(rngs[static_cast<size_t>(m)]) < std::exp(log_acc)) {
                std::swap(pop_p64[m], pop_p64[m + 1]);
                std::swap(pop_p32[m], pop_p32[m + 1]);
                std::swap(pop_p16[m], pop_p16[m + 1]);
                std::swap(cur_part_rd[m], cur_part_rd[m + 1]);
                std::swap(stagnation[m], stagnation[m + 1]);
            }
        }
        // Every 20 steps: 16-Thread OpenMP Coupled Head Refit on Cold Replicas 1..8
        if ((iter + 1) % 20 == 0) {
            const int n_refit = std::min(8, R_pop - 1);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int m = 1; m <= n_refit; ++m) {
                cand_p64[m] = pop_p64[m]; cand_p32[m] = pop_p32[m]; cand_p16[m] = pop_p16[m];
                refit_partition_hierarchy_coupled(
                    cand_p64[m], cand_p32[m], cand_p16[m], role_corpus, ds, 18, 0.14f + 0.04f * static_cast<float>(m));
            }
            evaluator.evaluate_partition_batch(
                cand_p64.data() + 1, cand_p32.data() + 1, cand_p16.data() + 1, n_refit, cand_part_rd.data() + 1);
            res.total_evals += static_cast<uint64_t>(n_refit);

            for (int m = 1; m <= n_refit; ++m) {
                if (cand_part_rd[m] < cur_part_rd[m]) {
                    pop_p64[m] = cand_p64[m]; pop_p32[m] = cand_p32[m]; pop_p16[m] = cand_p16[m];
                    cur_part_rd[m] = cand_part_rd[m];
                    if (cur_part_rd[m] < champ_part_rd) {
                        champ_part_rd = cur_part_rd[m];
                        champ_p64 = pop_p64[m]; champ_p32 = pop_p32[m]; champ_p16 = pop_p16[m];
                    }
                }
            }
            pop_p64[0] = champ_p64; pop_p32[0] = champ_p32; pop_p16[0] = champ_p16;
            cur_part_rd[0] = champ_part_rd;
        }

        // Every 40 steps: Multi-Island Stagnation Restart on Hot Replicas (m >= R_pop / 2)
        if ((iter + 1) % 40 == 0) {
            const int elite_k = std::max(1, std::min(8, R_pop / 2));
            bool any_restarted = false;
            #pragma omp parallel for schedule(static) reduction(|:any_restarted)
            for (int m = R_pop / 2; m < R_pop; ++m) {
                if (stagnation[m] >= 32) {
                    auto& rng = rngs[static_cast<size_t>(m)];
                    const int src = m % elite_k;
                    pop_p64[m] = pop_p64[src]; pop_p32[m] = pop_p32[src]; pop_p16[m] = pop_p16[src];
                    apply_algebraic_bilinear_flip(pop_p64[m], rng);
                    apply_algebraic_bilinear_flip(pop_p32[m], rng);
                    apply_algebraic_bilinear_flip(pop_p16[m], rng);
                    apply_plus_transition(pop_p64[m], rng, 0.08f);
                    apply_plus_transition(pop_p32[m], rng, 0.08f);
                    apply_plus_transition(pop_p16[m], rng, 0.08f);
                    mutate_continuous_weights(pop_p64[m], rng, 0.10f);
                    stagnation[m] = 0;
                    any_restarted = true;
                }
            }
            if (any_restarted) {
                const int hot_n = R_pop - (R_pop / 2);
                evaluator.evaluate_partition_batch(
                    pop_p64.data() + (R_pop / 2), pop_p32.data() + (R_pop / 2), pop_p16.data() + (R_pop / 2),
                    hot_n, cur_part_rd.data() + (R_pop / 2));
                res.total_evals += static_cast<uint64_t>(hot_n);
            }
        }

        const double now_sec = sw_role.elapsed_sec();
        if (cfg.verbose && ((now_sec - last_log_sec >= 30.0) || (role_budget_sec <= 0.0 && (iter + 1) % 120 == 0))) {
            last_log_sec = now_sec;
            printf("[Discovery:%s] Iter %5d | %.1fs | Best Tree RD = %.2f (regret %.2f) | Flips=%llu | Plus=%llu | Evals=%llu\n",
                   role_name, iter + 1, now_sec, champ_part_rd, champ_part_rd - res.oracle_mean_rd,
                   static_cast<unsigned long long>(res.accepted_flips),
                   static_cast<unsigned long long>(res.accepted_plus_moves),
                   static_cast<unsigned long long>(res.total_evals));
        }
        if (!cfg.checkpoint_path.empty() && (now_sec - last_ckpt_sec >= 60.0)) {
            last_ckpt_sec = now_sec;
            if (is_boosted_role) {
                io_ckpt_model.has_boosted_circuits = 1;
                io_ckpt_model.boosted_part_64x64 = champ_p64; io_ckpt_model.boosted_part_32x32 = champ_p32; io_ckpt_model.boosted_part_16x16 = champ_p16;
                io_ckpt_model.boosted_interp_filter = champ_filt; io_ckpt_model.boosted_subpel_radius = champ_rad; io_ckpt_model.boosted_tx_size = champ_tx;
            } else {
                io_ckpt_model.part_64x64 = champ_p64; io_ckpt_model.part_32x32 = champ_p32; io_ckpt_model.part_16x16 = champ_p16;
                io_ckpt_model.interp_filter = champ_filt; io_ckpt_model.subpel_radius = champ_rad; io_ckpt_model.tx_size = champ_tx;
            }
            save_checkpoint_atomic(io_ckpt_model, cfg.checkpoint_path);
        }
    }

    // Dedicated Iterative O(R^2) Pairwise Algebraic Merge + Single-Removal Rank-Reduction Phase
    const double baseline_best = std::min(naive_part_rd, heur_part_rd);
    double ref_best_part_rd = champ_part_rd;

    while (true) {
        if (role_budget_sec > 0.0 && sw_role.elapsed_sec() >= role_budget_sec * 0.94) break;
        std::vector<BilinearCircuit<24, 4, 20>> rr_p64, rr_p32, rr_p16;
        auto push_cand = [&](const auto& a, const auto& b, const auto& c) {
            rr_p64.push_back(a); rr_p32.push_back(b); rr_p16.push_back(c);
        };

        if (champ_p64.active_rank > min_rank_part) {
            for (int r = 0; r < champ_p64.active_rank; ++r) {
                auto c = champ_p64; remove_rank1_component(c, r); push_cand(c, champ_p32, champ_p16);
            }
            std::vector<BilinearCircuit<24, 4, 20>> m64;
            generate_pairwise_merge_candidates(champ_p64, 12, m64);
            for (const auto& mc : m64) push_cand(mc, champ_p32, champ_p16);
        }
        if (champ_p32.active_rank > min_rank_part) {
            for (int r = 0; r < champ_p32.active_rank; ++r) {
                auto c = champ_p32; remove_rank1_component(c, r); push_cand(champ_p64, c, champ_p16);
            }
            std::vector<BilinearCircuit<24, 4, 20>> m32;
            generate_pairwise_merge_candidates(champ_p32, 12, m32);
            for (const auto& mc : m32) push_cand(champ_p64, mc, champ_p16);
        }
        if (champ_p16.active_rank > min_rank_part) {
            for (int r = 0; r < champ_p16.active_rank; ++r) {
                auto c = champ_p16; remove_rank1_component(c, r); push_cand(champ_p64, champ_p32, c);
            }
            std::vector<BilinearCircuit<24, 4, 20>> m16;
            generate_pairwise_merge_candidates(champ_p16, 12, m16);
            for (const auto& mc : m16) push_cand(champ_p64, champ_p32, mc);
        }

        const int nb = static_cast<int>(rr_p64.size());
        if (nb == 0) break;

        std::vector<double> rr_rd(static_cast<size_t>(nb), 0.0);
        evaluator.evaluate_partition_batch(rr_p64.data(), rr_p32.data(), rr_p16.data(), nb, rr_rd.data());
        res.total_evals += static_cast<uint64_t>(nb);

        std::vector<int> ord(static_cast<size_t>(nb));
        std::iota(ord.begin(), ord.end(), 0);
        const int k_top = std::min(8, nb);
        std::partial_sort(ord.begin(), ord.begin() + k_top, ord.end(),
                          [&](int a, int b) { return rr_rd[static_cast<size_t>(a)] < rr_rd[static_cast<size_t>(b)]; });

        std::vector<BilinearCircuit<24, 4, 20>> ref_c64(static_cast<size_t>(k_top)), ref_c32(static_cast<size_t>(k_top)), ref_c16(static_cast<size_t>(k_top));
        #pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < k_top; ++k) {
            const int idx = ord[static_cast<size_t>(k)];
            ref_c64[k] = rr_p64[idx]; ref_c32[k] = rr_p32[idx]; ref_c16[k] = rr_p16[idx];
            refit_partition_hierarchy_coupled(ref_c64[k], ref_c32[k], ref_c16[k], role_corpus, ds, 18, 0.16f);
        }
        std::vector<double> ref_rd(static_cast<size_t>(k_top), 0.0);
        evaluator.evaluate_partition_batch(ref_c64.data(), ref_c32.data(), ref_c16.data(), k_top, ref_rd.data());
        res.total_evals += static_cast<uint64_t>(k_top);

        double win_rd = rr_rd[static_cast<size_t>(ord[0])];
        BilinearCircuit<24, 4, 20> win_64 = rr_p64[ord[0]], win_32 = rr_p32[ord[0]], win_16 = rr_p16[ord[0]];
        for (int k = 0; k < k_top; ++k) {
            if (ref_rd[k] < win_rd) {
                win_rd = ref_rd[k]; win_64 = ref_c64[k]; win_32 = ref_c32[k]; win_16 = ref_c16[k];
            }
        }

        const double margin_vs_base = std::max(0.0, baseline_best - ref_best_part_rd);
        const double max_allowed_rd = std::min(ref_best_part_rd * 1.0005, ref_best_part_rd + 0.04 * margin_vs_base);
        const bool penalized_improves = (win_rd - champ_part_rd) <= cfg.rank_penalty_lambda;

        if (win_rd <= max_allowed_rd || (penalized_improves && win_rd < baseline_best - 0.92 * margin_vs_base)) {
            champ_p64 = win_64; champ_p32 = win_32; champ_p16 = win_16;
            champ_part_rd = win_rd;
            ref_best_part_rd = std::min(ref_best_part_rd, win_rd);
            ++res.successful_rank_reductions;
        } else {
            break;
        }
    }

    // Aux Circuit O(R^2) + Single-Removal Rank Reduction
    constexpr int kMinAuxRank = 4;
    for (int step = 0; step < 20; ++step) {
        if (role_budget_sec > 0.0 && sw_role.elapsed_sec() >= role_budget_sec * 0.96) break;
        bool any_reduced = false;
        std::vector<BilinearCircuit<12, 3, 14>> bf;
        std::vector<BilinearCircuit<12, 3, 12>> br;
        std::vector<BilinearCircuit<12, 4, 14>> bt;
        if (champ_filt.active_rank > kMinAuxRank) {
            for (int r = 0; r < champ_filt.active_rank; ++r) { auto c = champ_filt; remove_rank1_component(c, r); bf.push_back(c); }
            generate_pairwise_merge_candidates(champ_filt, 8, bf);
        }
        if (champ_rad.active_rank > kMinAuxRank) {
            for (int r = 0; r < champ_rad.active_rank; ++r) { auto c = champ_rad; remove_rank1_component(c, r); br.push_back(c); }
            generate_pairwise_merge_candidates(champ_rad, 8, br);
        }
        if (champ_tx.active_rank > kMinAuxRank) {
            for (int r = 0; r < champ_tx.active_rank; ++r) { auto c = champ_tx; remove_rank1_component(c, r); bt.push_back(c); }
            generate_pairwise_merge_candidates(champ_tx, 8, bt);
        }
        const int max_b = static_cast<int>(std::max({bf.size(), br.size(), bt.size()}));
        if (max_b == 0) break;
        const int nf = static_cast<int>(bf.size()), nr = static_cast<int>(br.size()), nt = static_cast<int>(bt.size());
        bf.resize(static_cast<size_t>(max_b), champ_filt);
        br.resize(static_cast<size_t>(max_b), champ_rad);
        bt.resize(static_cast<size_t>(max_b), champ_tx);
        std::vector<double> cf_rd(static_cast<size_t>(max_b)), cr_rd(static_cast<size_t>(max_b)), ct_rd(static_cast<size_t>(max_b));
        evaluator.evaluate_aux_circuits(bf.data(), br.data(), bt.data(), max_b, cf_rd.data(), cr_rd.data(), ct_rd.data());
        res.total_evals += static_cast<uint64_t>(max_b);

        auto try_accept_aux = [&](auto& ch_c, double& ch_rd, double base_rd, const auto& batch, const auto& rds, int n_valid) {
            if (ch_c.active_rank <= kMinAuxRank || n_valid <= 0) return;
            int bi = 0;
            for (int i = 1; i < n_valid; ++i) if (rds[i] < rds[bi]) bi = i;
            if (rds[bi] <= ch_rd * 1.0005 && rds[bi] <= base_rd) {
                ch_c = batch[bi]; ch_rd = rds[bi]; ++res.successful_rank_reductions; any_reduced = true;
            }
        };
        try_accept_aux(champ_filt, champ_filt_rd, naive_filt_rd, bf, cf_rd, nf);
        try_accept_aux(champ_rad,  champ_rad_rd,  naive_rad_rd,  br, cr_rd, nr);
        try_accept_aux(champ_tx,   champ_tx_rd,   naive_tx_rd,   bt, ct_rd, nt);
        if (!any_reduced) break;
    }

    // Final Greedy GPU-Batch Coordinate Polish
    float polish_step = 0.08f;
    const int max_polish = (role_budget_sec > 0.0) ? 4096 : 20;
    for (int pass = 0; pass < max_polish; ++pass) {
        if (role_budget_sec > 0.0 && sw_role.elapsed_sec() >= role_budget_sec * 0.99) break;
        if (polish_step < 1e-4f) polish_step = 0.04f;
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < R_pop; ++m) {
            auto& rng = rngs[static_cast<size_t>(m)];
            cand_p64[m] = champ_p64; cand_p32[m] = champ_p32; cand_p16[m] = champ_p16;
            const int lvl = m % 3;
            auto& target = (lvl == 0) ? cand_p64[m] : ((lvl == 1) ? cand_p32[m] : cand_p16[m]);
            if (m < 24) {
                const int k = (m / 3) % 4;
                target.bias[k] += ((m / 12) == 0 ? 1.0f : -1.0f) * polish_step;
            } else {
                mutate_continuous_weights(target, rng, polish_step);
            }
        }
        evaluator.evaluate_partition_batch(cand_p64.data(), cand_p32.data(), cand_p16.data(), R_pop, cand_part_rd.data());
        res.total_evals += static_cast<uint64_t>(R_pop);

        int best_m = -1;
        for (int m = 0; m < R_pop; ++m) {
            if (cand_part_rd[m] < champ_part_rd) { champ_part_rd = cand_part_rd[m]; best_m = m; }
        }
        if (best_m >= 0) {
            champ_p64 = cand_p64[best_m]; champ_p32 = cand_p32[best_m]; champ_p16 = cand_p16[best_m];
        } else {
            polish_step *= 0.65f;
        }
    }

    res.p64 = champ_p64; res.p32 = champ_p32; res.p16 = champ_p16;
    res.filt = champ_filt; res.rad = champ_rad; res.tx = champ_tx;
    res.discovered_pure_rd = compute_exact_hard_tree_mean_rd(role_corpus, res.p64, res.p32, res.p16);
    res.final_rank = res.p64.active_rank + res.p32.active_rank + res.p16.active_rank +
                     res.filt.active_rank + res.rad.active_rank + res.tx.active_rank;
    return res;
}

} // namespace

DiscoveredTranscodeModel run_full_transcode_discovery(
    const MultiGpuManager& gpu_mgr,
    const std::vector<SuperblockOracleSample>& corpus,
    const std::vector<FrameCompressedIR>& raw_corpus_frames,
    const DiscoveryConfig& cfg) {

    Stopwatch sw;
    const bool is_vp9_codec = (cfg.target_codec == SourceCodecKind::VP9);
    const bool is_vp8_codec = (cfg.target_codec == SourceCodecKind::VP8);
    DiscoveredTranscodeModel best_model = is_vp9_codec
        ? make_vp9_transrate_warm_seed_model()
        : (is_vp8_codec ? make_vp8_warm_seed_model() : make_handcrafted_heuristic_baseline_model());
    best_model.version = 3;
    best_model.source_codec = static_cast<uint32_t>(cfg.target_codec);
    const DiscoveredTranscodeModel naive_model = make_naive_1to1_baseline_model();
    const DiscoveredTranscodeModel heur_model  = make_handcrafted_heuristic_baseline_model();

    const int init_rank_part = std::clamp(cfg.initial_rank_part, 1, 20);
    const int initial_total_rank = 3 * init_rank_part + 12 + 10 + 12;

    if (corpus.empty()) {
        synthesize_harmonic_quantization_tables(
            corpus, best_model.h264_qp_to_vp9_qindex,
            best_model.deadzone_round_dc_permille, best_model.deadzone_round_ac_permille,
            cfg.target_codec);
        optimize_segmentation_and_gop_params(raw_corpus_frames, best_model);
        best_model.telemetry.initial_total_rank = initial_total_rank;
        best_model.telemetry.final_reduced_rank = 0;
        best_model.telemetry.search_wall_time_sec = sw.elapsed_sec();
        return best_model;
    }

    // 1. Measure global corpus baseline RD costs & partition Normal vs Boosted ARF/GF roles
    double oracle_sum = 0.0;
    #pragma omp parallel for reduction(+:oracle_sum) schedule(static)
    for (int i = 0; i < static_cast<int>(corpus.size()); ++i) {
        oracle_sum += static_cast<double>(corpus[static_cast<size_t>(i)].oracle_optimal_tree_rd_cost);
    }
    const double oracle_mean_rd = oracle_sum / static_cast<double>(corpus.size());
    const double naive_pure_rd = compute_exact_hard_tree_mean_rd(
        corpus, naive_model.part_64x64, naive_model.part_32x32, naive_model.part_16x16);
    const double heur_pure_rd = compute_exact_hard_tree_mean_rd(
        corpus, heur_model.part_64x64, heur_model.part_32x32, heur_model.part_16x16);

    std::vector<SuperblockOracleSample> normal_corpus;
    std::vector<SuperblockOracleSample> boosted_corpus;
    normal_corpus.reserve(corpus.size());
    boosted_corpus.reserve(corpus.size() / 4 + 64);

    uint64_t libvpx_cf_sbs = 0;
    uint64_t boosted_sbs = 0;
    for (const auto& s : corpus) {
        if (s.has_libvpx_cf != 0) ++libvpx_cf_sbs;
        if (s.is_boosted_frame != 0) {
            ++boosted_sbs;
            boosted_corpus.push_back(s);
        } else {
            normal_corpus.push_back(s);
        }
    }
    if (normal_corpus.empty()) normal_corpus = corpus;
    if (boosted_corpus.size() < 64) {
        for (const auto& s : corpus) {
            if (s.is_boosted_frame == 0 && s.qp_band == 0) {
                boosted_corpus.push_back(s);
                if (boosted_corpus.size() >= 1024) break;
            }
        }
        if (boosted_corpus.empty()) boosted_corpus = normal_corpus;
    }

    const double eff_flip_sec = (cfg.flip_budget_sec > 0.0)
        ? cfg.flip_budget_sec
        : ((cfg.search_time_budget_sec > 0.0) ? (0.72 * cfg.search_time_budget_sec) : 0.0);
    const double eff_calib_sec = (cfg.calib_budget_sec > 0.0)
        ? cfg.calib_budget_sec
        : ((cfg.search_time_budget_sec > 0.0)
               ? (0.25 * cfg.search_time_budget_sec)
               : ((is_vp9_codec && cfg.search_iterations >= 200) ? 75.0 : 0.0));

    if (cfg.verbose) {
        const char* codec_label =
            (cfg.target_codec == SourceCodecKind::H265) ? "H265" :
            (cfg.target_codec == SourceCodecKind::AV1)  ? "AV1"  :
            (cfg.target_codec == SourceCodecKind::VP9)  ? "VP9"  :
            (cfg.target_codec == SourceCodecKind::VP8)  ? "VP8"  : "H264";
        printf("[Discovery-v3|%s] Corpus: %zu SBs (Normal=%zu, Boosted=%llu, libvpx-CF=%llu) | Oracle* J = %.2f | Naive J = %.2f | Heur J = %.2f\n",
               codec_label, corpus.size(), normal_corpus.size(),
               static_cast<unsigned long long>(boosted_sbs),
               static_cast<unsigned long long>(libvpx_cf_sbs),
               oracle_mean_rd, naive_pure_rd, heur_pure_rd);
    }

    // 2. Pre-synthesize Wiener 16-Phase LUT, Harmonic Double-Quant LUT, Segmentation & GOP Params
    synthesize_wiener_phase_lut(corpus, best_model.wiener_phase_filter_lut);
    synthesize_harmonic_quantization_tables(
        corpus, best_model.h264_qp_to_vp9_qindex,
        best_model.deadzone_round_dc_permille, best_model.deadzone_round_ac_permille,
        cfg.target_codec);
    optimize_segmentation_and_gop_params(raw_corpus_frames, best_model);

    // 3. Lever 4A: Normal Inter-Frame Circuit Search (256 Replicas, [-8..+8] Flip-Graph + O(R^2) Rank Reduction)
    const double norm_budget = (eff_flip_sec > 0.0) ? (0.70 * eff_flip_sec) : 0.0;
    const RoleSearchResult norm_res = run_role_circuit_search(
        "Normal", gpu_mgr, normal_corpus, cfg, norm_budget, cfg.search_iterations,
        nullptr, best_model, false);

    best_model.part_64x64    = norm_res.p64;
    best_model.part_32x32    = norm_res.p32;
    best_model.part_16x16    = norm_res.p16;
    best_model.interp_filter = norm_res.filt;
    best_model.subpel_radius = norm_res.rad;
    best_model.tx_size       = norm_res.tx;
    save_checkpoint_atomic(best_model, cfg.checkpoint_path);

    // 4. Lever 4B: Boosted ARF/GF Anchor Role-Specialized Circuit Search (warm-seeded from Normal champion)
    const double boost_budget = (eff_flip_sec > 0.0) ? (0.30 * eff_flip_sec) : 0.0;
    const int boost_iters = std::max(24, cfg.search_iterations / 2);
    const RoleSearchResult boost_res = run_role_circuit_search(
        "Boosted-ARF", gpu_mgr, boosted_corpus, cfg, boost_budget, boost_iters,
        &best_model, best_model, true);

    best_model.has_boosted_circuits  = 1;
    best_model.boosted_part_64x64    = boost_res.p64;
    best_model.boosted_part_32x32    = boost_res.p32;
    best_model.boosted_part_16x16    = boost_res.p16;
    best_model.boosted_interp_filter = boost_res.filt;
    best_model.boosted_subpel_radius = boost_res.rad;
    best_model.boosted_tx_size       = boost_res.tx;
    save_checkpoint_atomic(best_model, cfg.checkpoint_path);

    // 5. Role-Aware + Action-Asymmetric + QP-Band Counterfactual Threshold Calibration
    calibrate_role_action_qp_thresholds(corpus, best_model, cfg.verbose);
    save_checkpoint_atomic(best_model, cfg.checkpoint_path);

    // 6. Lever 3A & 3B: Closed-Loop HIL libvpx Calibration + Closed-Loop GPU Rollout Calibration
    if (eff_calib_sec > 2.0 && !cfg.validation_clip_paths.empty()) {
        const VideoPathsConfig vp_cfg = load_video_paths_config(cfg.video_paths_file);
        run_hil_libvpx_calibration(
            gpu_mgr, cfg.validation_clip_paths, vp_cfg.holdouts,
            0.60 * eff_calib_sec, cfg.verbose, best_model);
        save_checkpoint_atomic(best_model, cfg.checkpoint_path);

        run_closed_loop_gpu_rollout_calibration(
            gpu_mgr, cfg.validation_clip_paths, vp_cfg.holdouts,
            0.40 * eff_calib_sec, cfg.verbose, best_model);
        save_checkpoint_atomic(best_model, cfg.checkpoint_path);
    }

    // 7. Populate Exact v3 Discovery Telemetry & Provenance
    const double discovered_pure_rd = compute_role_aware_hard_tree_mean_rd(corpus, best_model);
    best_model.telemetry.total_superblocks_evaluated = static_cast<uint64_t>(corpus.size());
    best_model.telemetry.total_circuit_evaluations = norm_res.total_evals + boost_res.total_evals;
    best_model.telemetry.accepted_flips = norm_res.accepted_flips + boost_res.accepted_flips;
    best_model.telemetry.accepted_plus_moves = norm_res.accepted_plus_moves + boost_res.accepted_plus_moves;
    best_model.telemetry.successful_rank_reductions =
        norm_res.successful_rank_reductions + boost_res.successful_rank_reductions;
    best_model.telemetry.initial_total_rank = norm_res.initial_rank;
    best_model.telemetry.final_reduced_rank = norm_res.final_rank;
    best_model.telemetry.oracle_mean_rd_cost = oracle_mean_rd;
    best_model.telemetry.naive_1to1_mean_rd_cost = naive_pure_rd;
    best_model.telemetry.heuristic_var_mean_rd_cost = heur_pure_rd;
    best_model.telemetry.discovered_mean_rd_cost = discovered_pure_rd;
    best_model.telemetry.regret_reduction_vs_naive_pct =
        100.0 * (naive_pure_rd - discovered_pure_rd) / std::max(1e-9, naive_pure_rd - oracle_mean_rd);
    best_model.telemetry.regret_reduction_vs_heuristic_pct =
        100.0 * (heur_pure_rd - discovered_pure_rd) / std::max(1e-9, heur_pure_rd - oracle_mean_rd);
    best_model.telemetry.libvpx_counterfactual_sbs = libvpx_cf_sbs;
    best_model.telemetry.boosted_role_sbs = boosted_sbs;
    best_model.telemetry.boosted_initial_rank = boost_res.initial_rank;
    best_model.telemetry.boosted_final_rank = boost_res.final_rank;
    best_model.telemetry.boosted_oracle_mean_rd = boost_res.oracle_mean_rd;
    best_model.telemetry.boosted_discovered_mean_rd = boost_res.discovered_pure_rd;
    best_model.telemetry.search_wall_time_sec = sw.elapsed_sec();

    save_checkpoint_atomic(best_model, cfg.checkpoint_path);

    if (cfg.verbose) {
        print_discovered_model_report(best_model);
    }

    return best_model;
}

} // namespace hcdt
