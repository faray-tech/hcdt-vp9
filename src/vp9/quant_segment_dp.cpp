#include "hcdt/quant_segment_dp.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

extern "C" {
#include "vp9/common/vp9_quant_common.h"
}

namespace hcdt {

// Maps H.264 QP [0..51] (where Qstep = 0.625 * 2^((QP-4)/6) in 8-bit pixel scale,
// and VP9 ac_qlookup[q] is in 1/4-pel DCT scale i.e. 4 * Qstep_px!)
// Notice: VP9 UNIT_QUANT_FACTOR = 4! Let's match ac_qlookup[q] / 4.0 to H.264 Qstep!
int h264_qp_to_nominal_vp9_qindex(int qp_h264) {
    const int qp = std::clamp(qp_h264, 0, 51);
    const double h264_qstep_x4 = 4.0 * 0.625 * std::pow(2.0, (qp - 4.0) / 6.0);
    int best_q = 0;
    double best_diff = 1e30;
    for (int q = 0; q < 256; ++q) {
        const double vp9_q = static_cast<double>(vp9_ac_quant(q, 0, VPX_BITS_8));
        const double diff = std::abs(vp9_q - h264_qstep_x4);
        if (diff < best_diff) {
            best_diff = diff;
            best_q = q;
        }
    }
    return best_q;
}

double compute_vp9_rd_lambda_bits(int qindex) {
    const int q = std::clamp(qindex, 0, 255);
    // VP9 AC quantizer in pixel units is ac_qlookup[q] / 4.0
    const double q_px = static_cast<double>(vp9_ac_quant(q, 0, VPX_BITS_8)) / 4.0;
    // Standard Lagrangian SSE-per-bit multiplier: ~ 0.11 * Q_step^2
    return std::max(0.25, 0.115 * q_px * q_px);
}

FrameQuantSegmentation solve_optimal_vp9_segments_dp(
    const FrameCompressedIR& frame,
    const DiscoveredTranscodeModel& model,
    int target_qindex_offset) {

    FrameQuantSegmentation res{};
    const int mi_cols = frame.sb_cols * 8;
    const int mi_rows = frame.sb_rows * 8;
    res.mi_segment_ids.assign(static_cast<size_t>(mi_rows) * mi_cols, 0);

    const int mb_cols = frame.mb16_cols;
    const int mb_rows = frame.mb16_rows;
    const int num_mbs = mb_cols * mb_rows;
    if (num_mbs <= 0) {
        res.base_qindex = std::clamp(
            static_cast<int>(model.h264_qp_to_vp9_qindex[std::clamp<int>(frame.base_qp, 0, 51)]) + target_qindex_offset,
            0, 255);
        return res;
    }

    // 1. Check visible in-frame 16x16 macroblocks for genuine source per-MB dQP
    const int valid_mb_cols = (frame.width > 0)
        ? std::clamp((frame.width + 15) / 16, 1, mb_cols) : mb_cols;
    const int valid_mb_rows = (frame.height > 0)
        ? std::clamp((frame.height + 15) / 16, 1, mb_rows) : mb_rows;
    const int valid_mbs = std::max(1, valid_mb_rows * valid_mb_cols);

    int min_hq = 255;
    int max_hq = 0;
    for (int mr = 0; mr < valid_mb_rows; ++mr) {
        for (int mc = 0; mc < valid_mb_cols; ++mc) {
            const int qp264 = std::clamp<int>(frame.mb_qps[mr * mb_cols + mc], 0, 51);
            const int hq = static_cast<int>(model.h264_qp_to_vp9_qindex[qp264]);
            min_hq = std::min(min_hq, hq);
            max_hq = std::max(max_hq, hq);
        }
    }
    const bool has_source_dqp = (max_hq - min_hq) >= 8;
    const double aq_weight = std::clamp<double>(model.seg_spatial_var_weight, 0.0, 0.30);

    std::vector<float> mb_log_var;
    double mean_log_var = 0.0;
    if (has_source_dqp && aq_weight > 0.0) {
        const int src_y_stride = (frame.y_stride > 0) ? frame.y_stride : std::max(1, frame.width);
        const int lim_h = (frame.height > 0) ? frame.height : (mb_rows * 16);
        const int lim_w = (frame.width > 0) ? frame.width : (mb_cols * 16);
        mb_log_var.assign(num_mbs, 0.0f);
        for (int mr = 0; mr < valid_mb_rows; ++mr) {
            for (int mc = 0; mc < valid_mb_cols; ++mc) {
                uint64_t sum = 0, sum2 = 0;
                const int y0 = mr * 16;
                const int x0 = mc * 16;
                for (int dy = 0; dy < 16; ++dy) {
                    const int sy = std::min(y0 + dy, lim_h - 1);
                    const uint8_t* row = frame.y_plane.data() + static_cast<size_t>(sy) * src_y_stride;
                    for (int dx = 0; dx < 16; ++dx) {
                        const uint32_t v = row[std::min(x0 + dx, lim_w - 1)];
                        sum += v;
                        sum2 += v * v;
                    }
                }
                const double mean = static_cast<double>(sum) / 256.0;
                const double var = std::max(0.0, static_cast<double>(sum2) / 256.0 - mean * mean);
                const float lv = static_cast<float>(std::log2(1.0 + var));
                mb_log_var[mr * mb_cols + mc] = lv;
                mean_log_var += lv;
            }
        }
        mean_log_var /= static_cast<double>(valid_mbs);
    }

    // 2. Map each visible 16x16 MB to its harmonic target VP9 q_index [0..255]
    std::vector<int> mb_target_q(num_mbs, 128);
    double hist_w[256] = {0.0};
    for (int mr = 0; mr < valid_mb_rows; ++mr) {
        for (int mc = 0; mc < valid_mb_cols; ++mc) {
            const int m = mr * mb_cols + mc;
            const int qp264 = std::clamp<int>(frame.mb_qps[m], 0, 51);
            const int harmonic_q = model.h264_qp_to_vp9_qindex[qp264];
            const double aq_delta = (has_source_dqp && aq_weight > 0.0)
                ? std::clamp(aq_weight * 2.0 * (static_cast<double>(mb_log_var[m]) - mean_log_var), -5.0, 5.0)
                : 0.0;
            const int tq = std::clamp(
                static_cast<int>(std::lround(harmonic_q + aq_delta)) + target_qindex_offset,
                0, 255);
            mb_target_q[m] = tq;
            hist_w[tq] += 1.0;
        }
    }

    // 3. Exact 1D Weighted K-Means Dynamic Programming over [0..255] for K = 1..8 segments!
    double pref_w[257] = {0.0};
    double pref_wq[257] = {0.0};
    double pref_wq2[257] = {0.0};
    for (int q = 0; q < 256; ++q) {
        pref_w[q + 1] = pref_w[q] + hist_w[q];
        pref_wq[q + 1] = pref_wq[q] + hist_w[q] * q;
        pref_wq2[q + 1] = pref_wq2[q] + hist_w[q] * q * q;
    }

    auto interval_cost = [&](int a, int b, int& out_centroid) -> double {
        const double w = pref_w[b + 1] - pref_w[a];
        if (w <= 0.0) {
            out_centroid = (a + b) / 2;
            return 0.0;
        }
        const double wq = pref_wq[b + 1] - pref_wq[a];
        const double wq2 = pref_wq2[b + 1] - pref_wq2[a];
        const int c = std::clamp(static_cast<int>(std::lround(wq / w)), a, b);
        out_centroid = c;
        return std::max(0.0, wq2 - 2.0 * c * wq + double(c) * double(c) * w);
    };

    constexpr int kMaxK = 8;
    const double INF = 1e30;
    double dp[kMaxK + 1][256];
    int parent_split[kMaxK + 1][256];
    for (int k = 0; k <= kMaxK; ++k) {
        for (int b = 0; b < 256; ++b) {
            dp[k][b] = INF;
            parent_split[k][b] = 0;
        }
    }

    for (int b = 0; b < 256; ++b) {
        int c = 0;
        dp[1][b] = interval_cost(0, b, c);
        parent_split[1][b] = 0;
    }

    for (int k = 2; k <= kMaxK; ++k) {
        for (int b = 0; b < 256; ++b) {
            double best = INF;
            int best_a = 0;
            for (int a = 1; a <= b; ++a) {
                int c = 0;
                const double v = dp[k - 1][a - 1] + interval_cost(a, b, c);
                if (v < best) {
                    best = v;
                    best_a = a;
                }
            }
            dp[k][b] = best;
            parent_split[k][b] = best_a;
        }
    }

    // Choose optimal K* balancing quantization step-mismatch SSE vs VP9 segment map signaling overhead
    const double activation_overhead = 28.0 * valid_mbs;
    const double overhead_per_extra_seg = std::max(12.0, 12.0 * valid_mbs);
    int best_k = 1;
    double best_obj = dp[1][255];
    for (int k = 2; k <= kMaxK; ++k) {
        const double obj = dp[k][255] + activation_overhead + (k - 1) * overhead_per_extra_seg;
        if (obj < best_obj) {
            best_obj = obj;
            best_k = k;
        }
    }

    // Backtrack exact optimal partition intervals [a_s, b_s]
    int seg_lo[8] = {0}, seg_hi[8] = {255}, seg_cent[8] = {128};
    int cur_b = 255;
    for (int s = best_k - 1; s >= 0; --s) {
        const int a = parent_split[s + 1][cur_b];
        seg_lo[s] = a;
        seg_hi[s] = cur_b;
        interval_cost(a, cur_b, seg_cent[s]);
        cur_b = a - 1;
    }

    // Filter out any degenerate zero-weight segments and find modal segment for base_qindex
    int active_k = 0;
    int final_cent[8] = {0};
    double final_w[8] = {0.0};
    int bin_to_seg[256] = {0};
    for (int s = 0; s < best_k; ++s) {
        const double w = pref_w[seg_hi[s] + 1] - pref_w[seg_lo[s]];
        if (w > 0.0 || active_k == 0) {
            final_cent[active_k] = seg_cent[s];
            final_w[active_k] = w;
            for (int q = seg_lo[s]; q <= seg_hi[s]; ++q) {
                bin_to_seg[q] = active_k;
            }
            ++active_k;
        } else {
            for (int q = seg_lo[s]; q <= seg_hi[s]; ++q) {
                bin_to_seg[q] = active_k - 1;
            }
        }
    }

    int modal_seg = 0;
    for (int s = 1; s < active_k; ++s) {
        if (final_w[s] > final_w[modal_seg]) {
            modal_seg = s;
        }
    }

    // Base q_index = modal segment's centroid (representative ambient q_index + zero delta on modal segment!)
    res.base_qindex = final_cent[modal_seg];
    res.num_active_segments = active_k;
    res.enabled = (active_k > 1);

    // Map H.264 chroma_qp_delta into VP9 uv_dc_delta_q / uv_ac_delta_q [-15..+15]
    const int uv_delta = std::clamp(static_cast<int>(frame.chroma_qp_delta) * 2, -15, 15);
    res.y_dc_delta_q = 0;
    res.uv_dc_delta_q = uv_delta;
    res.uv_ac_delta_q = uv_delta;

    for (int s = 0; s < 8; ++s) {
        if (s < active_k) {
            res.seg_abs_qindex[s] = static_cast<uint8_t>(final_cent[s]);
            res.seg_qindex_delta[s] = static_cast<int16_t>(final_cent[s] - res.base_qindex);
        } else {
            res.seg_abs_qindex[s] = static_cast<uint8_t>(res.base_qindex);
            res.seg_qindex_delta[s] = 0;
        }
    }

    if (!res.enabled) {
        return res;
    }

    // Populate 8x8 MI grid segment assignments and compute exact binary segment tree probabilities
    const int vis_mi_rows = (frame.height > 0) ? std::min(mi_rows, (frame.height + 7) >> 3) : mi_rows;
    const int vis_mi_cols = (frame.width > 0) ? std::min(mi_cols, (frame.width + 7) >> 3) : mi_cols;
    uint32_t seg_counts[8] = {0};
    for (int mir = 0; mir < mi_rows; ++mir) {
        const int mr = std::min(mir / 2, valid_mb_rows - 1);
        for (int mic = 0; mic < mi_cols; ++mic) {
            const int mc = std::min(mic / 2, valid_mb_cols - 1);
            const uint8_t sid = static_cast<uint8_t>(bin_to_seg[mb_target_q[mr * mb_cols + mc]]);
            res.mi_segment_ids[static_cast<size_t>(mir) * mi_cols + mic] = sid;
            if (mir < vis_mi_rows && mic < vis_mi_cols) {
                seg_counts[sid]++;
            }
        }
    }

    auto calc_prob = [](uint32_t left_cnt, uint32_t right_cnt) -> uint8_t {
        const uint32_t tot = left_cnt + right_cnt;
        if (tot == 0) return 255; // MAX_PROB = no update needed
        int p = static_cast<int>((static_cast<uint64_t>(left_cnt) * 256u + tot / 2u) / tot);
        return static_cast<uint8_t>(std::clamp(p, 1, 255));
    };

    // VP9 segment tree is a balanced 3-level binary tree over 0..7:
    //   node 0: [0..3] vs [4..7]
    //   node 1: [0..1] vs [2..3], node 2: [4..5] vs [6..7]
    //   node 3: 0 vs 1, node 4: 2 vs 3, node 5: 4 vs 5, node 6: 6 vs 7
    const uint32_t c01 = seg_counts[0] + seg_counts[1];
    const uint32_t c23 = seg_counts[2] + seg_counts[3];
    const uint32_t c45 = seg_counts[4] + seg_counts[5];
    const uint32_t c67 = seg_counts[6] + seg_counts[7];
    res.seg_tree_probs[0] = calc_prob(c01 + c23, c45 + c67);
    res.seg_tree_probs[1] = calc_prob(c01, c23);
    res.seg_tree_probs[2] = calc_prob(c45, c67);
    res.seg_tree_probs[3] = calc_prob(seg_counts[0], seg_counts[1]);
    res.seg_tree_probs[4] = calc_prob(seg_counts[2], seg_counts[3]);
    res.seg_tree_probs[5] = calc_prob(seg_counts[4], seg_counts[5]);
    res.seg_tree_probs[6] = calc_prob(seg_counts[6], seg_counts[7]);

    return res;
}

} // namespace hcdt
