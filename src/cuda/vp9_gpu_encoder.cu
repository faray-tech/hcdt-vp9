#include "hcdt/cuda_pipeline.cuh"
#include "vp9_cuda_dsp.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace hcdt {
namespace {

using namespace cuda_dsp;

constexpr int kYBorder = 96;
constexpr int kUvBorder = 48;
constexpr int kReconPad = 16;
constexpr int kMaxLeavesPerSb = 64;

struct alignas(16) SbLeafDesc {
    uint8_t r_mi;
    uint8_t c_mi;
    uint8_t bsize;
    uint8_t tx_size;
    uint8_t interp_filter;
    uint8_t subpel_radius;
    uint8_t ref_frame0;
    uint8_t intra_hint;
    int16_t mv_row_q3;
    int16_t mv_col_q3;
    int16_t alt_mv_row_q3;
    int16_t alt_mv_col_q3;
};
static_assert(sizeof(SbLeafDesc) == 16, "Expected 16-byte SbLeafDesc");

struct EncoderFrameParams {
    int width;
    int height;
    int uv_crop_w;
    int uv_crop_h;
    int mi_cols;
    int mi_rows;
    int sb_cols;
    int sb_rows;
    int aligned_y_w;
    int aligned_y_h;
    int aligned_uv_w;
    int aligned_uv_h;
    int src_y_stride;
    int src_uv_stride;
    int recon_y_stride;
    int recon_uv_stride;
    int dpb_y_stride;
    int dpb_uv_stride;
    int log2_tile_cols;
    int is_keyframe;
    int use_boosted_role;
    int seg_enabled;
    int b4_cols;
    int b4_rows;
    int lst_fb_idx;
    int gld_fb_idx;
    int alt_fb_idx;
    int lst_ref_dist;
    int gld_ref_dist;
    int alt_ref_dist;
    int allow_hp_mv;
    float rd_lambda_sse;

    int16_t y_dequant[8][2];
    int16_t uv_dequant[8][2];

    const DiscoveredTranscodeModel* d_model;
    const SuperblockExtractedFeatures* d_sb_feats;
    const SubBlock4x4Meta* d_blocks_4x4;
    const int8_t* d_b4_ref_dist_l0;
    const int8_t* d_b4_ref_dist_l1;
    const uint8_t* d_seg_map;

    const uint8_t* d_src_y;
    const uint8_t* d_src_u;
    const uint8_t* d_src_v;

    uint8_t* d_recon_y_origin;
    uint8_t* d_recon_u_origin;
    uint8_t* d_recon_v_origin;

    const uint8_t* d_dpb_y_origins[8];
    const uint8_t* d_dpb_u_origins[8];
    const uint8_t* d_dpb_v_origins[8];

    SbLeafDesc* d_sb_leaves;
    uint8_t* d_sb_leaf_counts;
    int* d_frame_has_intra;
    uint8_t* d_sb_has_mv_ge64;
    const uint8_t* d_prev_sb_has_mv_ge64;
    int* d_active_sb_count;
    int32_t* d_sb_compact_idx;

    GpuEncodedMiCell* d_mi_grid;
    int16_t* d_qcoeff_y;
    int16_t* d_qcoeff_u;
    int16_t* d_qcoeff_v;
    uint16_t* d_eob_y;
    uint16_t* d_eob_u;
    uint16_t* d_eob_v;
};

__device__ __forceinline__ int dev_bsize_w_mi(uint8_t bsize) {
    switch (bsize) {
        case VP9_BLOCK_8X8:
        case VP9_BLOCK_8X16:  return 1;
        case VP9_BLOCK_16X8:
        case VP9_BLOCK_16X16:
        case VP9_BLOCK_16X32: return 2;
        case VP9_BLOCK_32X16:
        case VP9_BLOCK_32X32:
        case VP9_BLOCK_32X64: return 4;
        default:              return 8;
    }
}

__device__ __forceinline__ int dev_bsize_h_mi(uint8_t bsize) {
    switch (bsize) {
        case VP9_BLOCK_8X8:
        case VP9_BLOCK_16X8:  return 1;
        case VP9_BLOCK_8X16:
        case VP9_BLOCK_16X16:
        case VP9_BLOCK_32X16: return 2;
        case VP9_BLOCK_16X32:
        case VP9_BLOCK_32X32:
        case VP9_BLOCK_64X32: return 4;
        default:              return 8;
    }
}

__device__ __forceinline__ uint8_t dev_max_tx_for_bsize(uint8_t bsize) {
    if (bsize >= VP9_BLOCK_32X32) return VP9_TX_32X32;
    if (bsize >= VP9_BLOCK_16X16) return VP9_TX_16X16;
    return VP9_TX_8X8;
}

__device__ __forceinline__ uint8_t dev_max_uv_tx_for_bsize(uint8_t bsize) {
    if (bsize >= VP9_BLOCK_64X64) return VP9_TX_32X32;
    if (bsize >= VP9_BLOCK_32X32) return VP9_TX_16X16;
    if (bsize >= VP9_BLOCK_16X16) return VP9_TX_8X8;
    return VP9_TX_4X4;
}

__device__ __forceinline__ void dev_get_tile_col_bounds(
    int mi_col, int mi_cols, int sb64_cols, int log2_tile_cols,
    int& out_start, int& out_end)
{
    if (log2_tile_cols <= 0) {
        out_start = 0;
        out_end = mi_cols;
        return;
    }
    const int num_tiles = 1 << log2_tile_cols;
    for (int tc = 0; tc < num_tiles; ++tc) {
        const int s = min(((tc * sb64_cols) >> log2_tile_cols) << 3, mi_cols);
        const int e = min((((tc + 1) * sb64_cols) >> log2_tile_cols) << 3, mi_cols);
        if (mi_col >= s && mi_col < e) {
            out_start = s;
            out_end = e;
            return;
        }
    }
    out_start = 0;
    out_end = mi_cols;
}

__device__ __forceinline__ uint64_t dev_cta_sum_u64(int tid, uint64_t v, uint64_t* red)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    const uint64_t total = red[0] + red[1];
    __syncthreads();
    return total;
}

__global__ void kernel_replicate_src_edges(
    uint8_t* plane, int stride, int crop_w, int crop_h, int aligned_w, int aligned_h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= aligned_w || y >= aligned_h) return;
    if (x < crop_w && y < crop_h) return;
    const int sx = min(x, crop_w - 1);
    const int sy = min(y, crop_h - 1);
    plane[y * stride + x] = plane[sy * stride + sx];
}

__global__ void kernel_extend_dpb_borders(
    const uint8_t* recon_origin, int recon_stride,
    uint8_t* dpb_base, int dpb_stride,
    int border, int crop_w, int crop_h, int total_w, int total_h)
{
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= total_w || gy >= total_h) return;
    const int sx = clamp_int_dev(gx - border, 0, crop_w - 1);
    const int sy = clamp_int_dev(gy - border, 0, crop_h - 1);
    dpb_base[gy * dpb_stride + gx] = recon_origin[sy * recon_stride + sx];
}

__device__ __forceinline__ int32_t dev_scale_mv_dist(int32_t mv_q8, int target_dt, int src_dt)
{
    if (src_dt == 0 || target_dt == src_dt) return mv_q8;
    int32_t num = mv_q8 * target_dt;
    int32_t den = src_dt;
    if (den < 0) {
        num = -num;
        den = -den;
    }
    return (num >= 0) ? ((num + (den >> 1)) / den) : -((-num + (den >> 1)) / den);
}

__device__ __forceinline__ void dev_finalize_mv_q3(
    int32_t sum_x, int32_t sum_y, int32_t cnt, int allow_hp_mv, int16_t& out_r_q3, int16_t& out_c_q3)
{
    if (cnt <= 0) {
        out_r_q3 = 0;
        out_c_q3 = 0;
        return;
    }
    int avg_r = (sum_y >= 0) ? ((sum_y + cnt / 2) / cnt)
                             : -((-sum_y + cnt / 2) / cnt);
    int avg_c = (sum_x >= 0) ? ((sum_x + cnt / 2) / cnt)
                             : -((-sum_x + cnt / 2) / cnt);
    if (!allow_hp_mv) {
        avg_r &= ~1;
        avg_c &= ~1;
    }
    out_r_q3 = static_cast<int16_t>(clamp_int_dev(avg_r, -8190, 8190));
    out_c_q3 = static_cast<int16_t>(clamp_int_dev(avg_c, -8190, 8190));
}

__device__ uint8_t dev_emit_leaf(
    const DiscoveredTranscodeModel* d_model,
    const SuperblockExtractedFeatures* feats,
    const SubBlock4x4Meta* d_blocks_4x4,
    const int8_t* d_b4_d0,
    const int8_t* d_b4_d1,
    SbLeafDesc* leaves,
    uint64_t mi_b4_dims,
    uint64_t leaf_pos_b4s,
    uint64_t dists_idx)
{
    const int mi_rows   = int((mi_b4_dims >> 48) & 0xFFFFu);
    const int mi_cols   = int((mi_b4_dims >> 32) & 0xFFFFu);
    const int b4_r_lim  = int((mi_b4_dims >> 16) & 0xFFFFu);
    const int b4_c_lim  = int(mi_b4_dims & 0xFFFFu);
    const int mi_row    = int((leaf_pos_b4s >> 48) & 0xFFFFu);
    const int mi_col    = int((leaf_pos_b4s >> 32) & 0xFFFFu);
    const int b4_stride = int((leaf_pos_b4s >> 16) & 0xFFFFu);
    const uint8_t bsize = uint8_t((leaf_pos_b4s >> 8) & 0xFFu);
    const uint8_t flags = uint8_t(leaf_pos_b4s & 0xFFu);
    const bool is_keyframe      = (flags & 1u) != 0;
    const bool use_boosted_role = (flags & 2u) != 0;
    const int allow_hp_mv       = (flags & 4u) ? 1 : 0;
    const int lst_ref_dist = int(int16_t(dists_idx & 0xFFFFu));
    const int alt_ref_dist = int(int16_t((dists_idx >> 16) & 0xFFFFu));
    uint8_t leaf_count     = uint8_t((dists_idx >> 32) & 0xFFu);

    if (mi_row >= mi_rows || mi_col >= mi_cols) return leaf_count;
    if (leaf_count >= kMaxLeavesPerSb) return leaf_count;

    const int bw_mi = dev_bsize_w_mi(bsize);
    const int bh_mi = dev_bsize_h_mi(bsize);
    const int mb = ((mi_row & 7) >> 1) * 4 + ((mi_col & 7) >> 1);

    const auto& filt_circ = use_boosted_role ? d_model->boosted_interp_filter : d_model->interp_filter;
    const auto& rad_circ  = use_boosted_role ? d_model->boosted_subpel_radius : d_model->subpel_radius;
    uint8_t filt = static_cast<uint8_t>(clamp_int_dev(
        filt_circ.argmax(feats->mb_aux_feats[mb]), 0, 2));
    uint8_t radius = static_cast<uint8_t>(clamp_int_dev(
        rad_circ.argmax(feats->mb_aux_feats[mb]), 0, 2));

    const int b4_r0 = mi_row * 2;
    const int b4_c0 = mi_col * 2;
    const int b4_r1 = min(b4_r0 + bh_mi * 2, b4_r_lim);
    const int b4_c1 = min(b4_c0 + bw_mi * 2, b4_c_lim);

    int32_t l0_sum_x = 0, l0_sum_y = 0, l0_cnt = 0;
    int32_t l0_min_x = 2147483647, l0_max_x = -2147483647;
    int32_t l0_min_y = 2147483647, l0_max_y = -2147483647;
    int32_t l0_fb_sum_x = 0, l0_fb_sum_y = 0, l0_fb_cnt = 0;
    int32_t alt_pref_sum_x = 0, alt_pref_sum_y = 0, alt_pref_cnt = 0;
    int32_t alt_fb_sum_x = 0, alt_fb_sum_y = 0, alt_fb_cnt = 0;
    int32_t intra_cnt = 0, wiener_cnt = 0, skip_or_zero_cnt = 0, hf_sum = 0, total_4x4 = 0;
    uint16_t mode_w[10] = {0};
    int32_t total_mode_w = 0;
    uint8_t hint = VP9_DC_PRED;

    if (d_blocks_4x4) {
        hint = d_blocks_4x4[b4_r0 * b4_stride + b4_c0].intra_mode_hint;
        if (hint > VP9_TM_PRED) hint = VP9_DC_PRED;
        for (int r = b4_r0; r < b4_r1; ++r) {
            for (int c = b4_c0; c < b4_c1; ++c) {
                const int idx = r * b4_stride + c;
                const SubBlock4x4Meta& m = d_blocks_4x4[idx];
                ++total_4x4;
                hf_sum += int32_t(m.high_freq_ratio);
                if (m.flags & (SB4_FLAG_IS_SKIP | SB4_FLAG_DC_ONLY_EOB)) {
                    ++skip_or_zero_cnt;
                }
                const uint8_t mh = (m.intra_mode_hint <= VP9_TM_PRED) ? m.intra_mode_hint : VP9_DC_PRED;
                const uint16_t mw = (m.flags & SB4_FLAG_IS_INTRA) ? 4u : 1u;
                mode_w[mh] += mw;
                total_mode_w += int32_t(mw);
                if (m.flags & SB4_FLAG_IS_INTRA) {
                    ++intra_cnt;
                } else {
                    const bool has_l0 = (m.flags & SB4_FLAG_HAS_L0) != 0;
                    const bool has_l1 = (m.flags & SB4_FLAG_HAS_L1) != 0;
                    const int d0 = d_b4_d0 ? int(d_b4_d0[idx]) : 0;
                    const int d1 = d_b4_d1 ? int(d_b4_d1[idx]) : 0;

                    if (has_l0) {
                        const int32_t sx = dev_scale_mv_dist(int32_t(m.mv_x_q8), lst_ref_dist, d0);
                        const int32_t sy = dev_scale_mv_dist(int32_t(m.mv_y_q8), lst_ref_dist, d0);
                        l0_sum_x += sx;
                        l0_sum_y += sy;
                        if (sx < l0_min_x) l0_min_x = sx;
                        if (sx > l0_max_x) l0_max_x = sx;
                        if (sy < l0_min_y) l0_min_y = sy;
                        if (sy > l0_max_y) l0_max_y = sy;
                        ++l0_cnt;
                    } else if (has_l1) {
                        l0_fb_sum_x += dev_scale_mv_dist(int32_t(m.bwd_mv_x_q8), lst_ref_dist, d1);
                        l0_fb_sum_y += dev_scale_mv_dist(int32_t(m.bwd_mv_y_q8), lst_ref_dist, d1);
                        ++l0_fb_cnt;
                    }

                    if (has_l1 && (int32_t(d1) * int32_t(alt_ref_dist) > 0)) {
                        alt_pref_sum_x += dev_scale_mv_dist(int32_t(m.bwd_mv_x_q8), alt_ref_dist, d1);
                        alt_pref_sum_y += dev_scale_mv_dist(int32_t(m.bwd_mv_y_q8), alt_ref_dist, d1);
                        ++alt_pref_cnt;
                    } else if (has_l0 && (int32_t(d0) * int32_t(alt_ref_dist) > 0)) {
                        alt_pref_sum_x += dev_scale_mv_dist(int32_t(m.mv_x_q8), alt_ref_dist, d0);
                        alt_pref_sum_y += dev_scale_mv_dist(int32_t(m.mv_y_q8), alt_ref_dist, d0);
                        ++alt_pref_cnt;
                    } else if (has_l0) {
                        alt_fb_sum_x += dev_scale_mv_dist(int32_t(m.mv_x_q8), alt_ref_dist, d0);
                        alt_fb_sum_y += dev_scale_mv_dist(int32_t(m.mv_y_q8), alt_ref_dist, d0);
                        ++alt_fb_cnt;
                    } else if (has_l1) {
                        alt_fb_sum_x += dev_scale_mv_dist(int32_t(m.bwd_mv_x_q8), alt_ref_dist, d1);
                        alt_fb_sum_y += dev_scale_mv_dist(int32_t(m.bwd_mv_y_q8), alt_ref_dist, d1);
                        ++alt_fb_cnt;
                    }
                }
                if (m.flags & SB4_FLAG_WIENER6_SUBPEL) ++wiener_cnt;
            }
        }

        // Spatial neighbor MV inheritance for source-intra blocks inside inter frames
        if (!is_keyframe && l0_cnt == 0 && l0_fb_cnt == 0) {
            auto sample_nb_4x4 = [&](int nr, int nc) {
                const int nidx = nr * b4_stride + nc;
                const SubBlock4x4Meta& nm = d_blocks_4x4[nidx];
                if (nm.flags & SB4_FLAG_IS_INTRA) return;
                const bool has_l0 = (nm.flags & SB4_FLAG_HAS_L0) != 0;
                const bool has_l1 = (nm.flags & SB4_FLAG_HAS_L1) != 0;
                const int d0 = d_b4_d0 ? int(d_b4_d0[nidx]) : 0;
                const int d1 = d_b4_d1 ? int(d_b4_d1[nidx]) : 0;
                if (has_l0) {
                    l0_fb_sum_x += dev_scale_mv_dist(int32_t(nm.mv_x_q8), lst_ref_dist, d0);
                    l0_fb_sum_y += dev_scale_mv_dist(int32_t(nm.mv_y_q8), lst_ref_dist, d0);
                    ++l0_fb_cnt;
                    alt_fb_sum_x += dev_scale_mv_dist(int32_t(nm.mv_x_q8), alt_ref_dist, d0);
                    alt_fb_sum_y += dev_scale_mv_dist(int32_t(nm.mv_y_q8), alt_ref_dist, d0);
                    ++alt_fb_cnt;
                } else if (has_l1) {
                    l0_fb_sum_x += dev_scale_mv_dist(int32_t(nm.bwd_mv_x_q8), lst_ref_dist, d1);
                    l0_fb_sum_y += dev_scale_mv_dist(int32_t(nm.bwd_mv_y_q8), lst_ref_dist, d1);
                    ++l0_fb_cnt;
                    alt_fb_sum_x += dev_scale_mv_dist(int32_t(nm.bwd_mv_x_q8), alt_ref_dist, d1);
                    alt_fb_sum_y += dev_scale_mv_dist(int32_t(nm.bwd_mv_y_q8), alt_ref_dist, d1);
                    ++alt_fb_cnt;
                }
            };
            if (b4_r0 > 0) {
                for (int c = b4_c0; c < b4_c1; ++c) sample_nb_4x4(b4_r0 - 1, c);
            }
            if (b4_c0 > 0) {
                for (int r = b4_r0; r < b4_r1; ++r) sample_nb_4x4(r, b4_c0 - 1);
            }
            if (b4_r0 > 0 && b4_c0 > 0 && l0_fb_cnt == 0) {
                sample_nb_4x4(b4_r0 - 1, b4_c0 - 1);
            }
        }
    }

    const auto& tx_circ = use_boosted_role ? d_model->boosted_tx_size : d_model->tx_size;
    const float* mb_af = feats->mb_aux_feats[mb];
    uint8_t tx_size = static_cast<uint8_t>(clamp_int_dev(
        tx_circ.argmax(mb_af), 0, 3));
    const uint8_t max_tx = dev_max_tx_for_bsize(bsize);
    tx_size = min(tx_size, max_tx);
    if (mi_row + bh_mi > mi_rows || mi_col + bw_mi > mi_cols) {
        tx_size = VP9_TX_4X4;
    } else if (max_tx >= VP9_TX_16X16 && tx_size == VP9_TX_8X8) {
        // Promote genuinely smooth/low-HF 16x16..64x64 leaves from TX_8X8 to TX_16X16 / TX_32X32
        const float res_log  = mb_af[6];
        const float hf_ratio = mb_af[7];
        const float grad_log = mb_af[8];
        if (is_keyframe) {
            if (grad_log < 0.72f && hf_ratio < 0.36f) {
                tx_size = (max_tx >= VP9_TX_32X32 && grad_log < 0.48f) ? VP9_TX_32X32 : VP9_TX_16X16;
            }
        } else {
            if (grad_log < 0.68f && res_log < 1.35f && hf_ratio < 0.35f) {
                tx_size = (max_tx >= VP9_TX_32X32 && grad_log < 0.45f && res_log < 1.05f)
                    ? VP9_TX_32X32 : VP9_TX_16X16;
            }
        }
    }

    int16_t mv_r_q3 = 0, mv_c_q3 = 0;
    if (l0_cnt > 0) {
        if (d_blocks_4x4 && l0_cnt >= 2 && ((l0_max_x - l0_min_x) > 4 || (l0_max_y - l0_min_y) > 4)) {
            // Vector medoid: snap bimodal/edge leaf MV to the true dominant object motion rather than mid-air mean
            const int32_t mean_x = l0_sum_x / l0_cnt;
            const int32_t mean_y = l0_sum_y / l0_cnt;
            int32_t best_dist = 2147483647;
            int32_t med_x = mean_x, med_y = mean_y;
            const int step_rc = ((b4_r1 - b4_r0) > 8 || (b4_c1 - b4_c0) > 8) ? 2 : 1;
            for (int r = b4_r0; r < b4_r1; r += step_rc) {
                for (int c = b4_c0; c < b4_c1; c += step_rc) {
                    const int idx = r * b4_stride + c;
                    const SubBlock4x4Meta& m = d_blocks_4x4[idx];
                    if (!(m.flags & SB4_FLAG_IS_INTRA) && (m.flags & SB4_FLAG_HAS_L0)) {
                        const int d0 = d_b4_d0 ? int(d_b4_d0[idx]) : 0;
                        const int32_t sx = dev_scale_mv_dist(int32_t(m.mv_x_q8), lst_ref_dist, d0);
                        const int32_t sy = dev_scale_mv_dist(int32_t(m.mv_y_q8), lst_ref_dist, d0);
                        const int32_t dist = abs(sx - mean_x) + abs(sy - mean_y);
                        if (dist < best_dist) {
                            best_dist = dist;
                            med_x = sx;
                            med_y = sy;
                        }
                    }
                }
            }
            dev_finalize_mv_q3(med_x, med_y, 1, allow_hp_mv, mv_r_q3, mv_c_q3);
        } else {
            dev_finalize_mv_q3(l0_sum_x, l0_sum_y, l0_cnt, allow_hp_mv, mv_r_q3, mv_c_q3);
        }
    } else {
        dev_finalize_mv_q3(l0_fb_sum_x, l0_fb_sum_y, l0_fb_cnt, allow_hp_mv, mv_r_q3, mv_c_q3);
    }

    int16_t alt_mv_r_q3 = 0, alt_mv_c_q3 = 0;
    if (alt_pref_cnt > 0) {
        dev_finalize_mv_q3(alt_pref_sum_x, alt_pref_sum_y, alt_pref_cnt, allow_hp_mv, alt_mv_r_q3, alt_mv_c_q3);
    } else {
        dev_finalize_mv_q3(alt_fb_sum_x, alt_fb_sum_y, alt_fb_cnt, allow_hp_mv, alt_mv_r_q3, alt_mv_c_q3);
    }

    uint8_t lut_filt = filt;
    if (total_4x4 > 0 && wiener_cnt * 2 >= total_4x4) {
        const int py = (abs(int(mv_r_q3)) >> 1) & 3;
        const int px = (abs(int(mv_c_q3)) >> 1) & 3;
        const int fb = clamp_int_dev((hf_sum / total_4x4) >> 6, 0, 3);
        const uint8_t lf = d_model->wiener_phase_filter_lut[py][px][fb];
        if (lf <= 2) lut_filt = lf;
    }

    uint16_t best_mw = 0;
    if (total_mode_w > 0) {
        for (int m_i = 0; m_i < 10; ++m_i) {
            if (mode_w[m_i] > best_mw) {
                best_mw = mode_w[m_i];
                hint = static_cast<uint8_t>(m_i);
            }
        }
    }
    const bool high_conf_intra =
        (total_4x4 > 0 && intra_cnt * 4 >= total_4x4 * 3 &&
         total_mode_w > 0 && int32_t(best_mw) * 8 >= total_mode_w * 5);
    const bool all_src_skip =
        (total_4x4 > 0 && skip_or_zero_cnt == total_4x4 && intra_cnt == 0);

    SbLeafDesc leaf{};
    leaf.r_mi = static_cast<uint8_t>(mi_row & 7);
    leaf.c_mi = static_cast<uint8_t>(mi_col & 7);
    leaf.bsize = bsize;
    leaf.tx_size = tx_size;
    leaf.interp_filter = filt;
    leaf.subpel_radius = radius;
    leaf.ref_frame0 = is_keyframe ? 0 : ((total_4x4 > 0 && intra_cnt * 2 > total_4x4) ? 0 : 1);
    leaf.intra_hint = static_cast<uint8_t>(
        (hint & 0x0F) | ((lut_filt & 3) << 4) |
        (all_src_skip ? 0x40u : 0u) | (high_conf_intra ? 0x80u : 0u));
    leaf.mv_row_q3 = mv_r_q3;
    leaf.mv_col_q3 = mv_c_q3;
    leaf.alt_mv_row_q3 = alt_mv_r_q3;
    leaf.alt_mv_col_q3 = alt_mv_c_q3;
    leaves[leaf_count++] = leaf;
    return leaf_count;
}

__device__ __forceinline__ int dev_clamp_part(int part, int mi_row, int mi_col, int hbs, int mi_rows, int mi_cols)
{
    const bool has_rows = (mi_row + hbs) < mi_rows;
    const bool has_cols = (mi_col + hbs) < mi_cols;
    if (!has_rows && !has_cols) return 3;
    if (!has_rows && has_cols) return (part == 1 || part == 3) ? part : 3;
    if (has_rows && !has_cols) return (part == 2 || part == 3) ? part : 3;
    return part;
}

__global__ void kernel_plan_sb_leaves(EncoderFrameParams p)
{
    const int sb_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sb_idx >= p.sb_rows * p.sb_cols) return;

    const int r64 = (sb_idx / p.sb_cols) * 8;
    const int c64 = (sb_idx % p.sb_cols) * 8;
    if (r64 >= p.mi_rows || c64 >= p.mi_cols) return;

    const SuperblockExtractedFeatures* feats = p.d_sb_feats + sb_idx;
    SbLeafDesc* leaves = p.d_sb_leaves + sb_idx * kMaxLeavesPerSb;
    const int b4_stride   = (p.b4_cols > 0) ? p.b4_cols : (p.sb_cols * 16);
    const int b4_rows_raw = (p.b4_rows > 0) ? p.b4_rows : (p.mi_rows * 2);
    const int b4_r_lim    = min(b4_rows_raw, max(1, (p.height + 3) >> 2));
    const int b4_c_lim    = min(b4_stride,   max(1, (p.width + 3) >> 2));
    const uint64_t mi_b4_dims =
        (uint64_t(uint16_t(p.mi_rows)) << 48) |
        (uint64_t(uint16_t(p.mi_cols)) << 32) |
        (uint64_t(uint16_t(b4_r_lim))  << 16) |
         uint64_t(uint16_t(b4_c_lim));
    const uint8_t emit_flags = uint8_t(
        (p.is_keyframe ? 1u : 0u) |
        (p.use_boosted_role ? 2u : 0u) |
        (p.allow_hp_mv ? 4u : 0u));
    const uint64_t base_dists =
        uint64_t(uint16_t(int16_t(p.lst_ref_dist))) |
        (uint64_t(uint16_t(int16_t(p.alt_ref_dist))) << 16);
    uint8_t leaf_count = 0;

    auto emit = [&](int r, int c, uint8_t bsize) {
        const uint64_t pos =
            (uint64_t(uint16_t(r)) << 48) |
            (uint64_t(uint16_t(c)) << 32) |
            (uint64_t(uint16_t(b4_stride)) << 16) |
            (uint64_t(bsize) << 8) |
             uint64_t(emit_flags);
        leaf_count = dev_emit_leaf(
            p.d_model, feats, p.d_blocks_4x4, p.d_b4_ref_dist_l0, p.d_b4_ref_dist_l1,
            leaves, mi_b4_dims, pos, base_dists | (uint64_t(leaf_count) << 32));
    };

    const auto& p64_circ = p.use_boosted_role ? p.d_model->boosted_part_64x64 : p.d_model->part_64x64;
    const auto& p32_circ = p.use_boosted_role ? p.d_model->boosted_part_32x32 : p.d_model->part_32x32;
    const auto& p16_circ = p.use_boosted_role ? p.d_model->boosted_part_16x16 : p.d_model->part_16x16;

    int part64 = dev_clamp_part(
        p64_circ.argmax(feats->node_feats[0]), r64, c64, 4, p.mi_rows, p.mi_cols);
    if (part64 == 0 && !p.is_keyframe && p.d_blocks_4x4) {
        // Split 64x64 -> 32x32 quadrants when true multi-object L0 motion shear exceeds 4 px (> 32 q8)
        const int br0 = r64 * 2, bc0 = c64 * 2;
        const int br1 = min(br0 + 16, b4_r_lim), bc1 = min(bc0 + 16, b4_c_lim);
        int32_t min_sx = 2147483647, max_sx = -2147483647;
        int32_t min_sy = 2147483647, max_sy = -2147483647;
        int cnt = 0;
        for (int r = br0 + 1; r < br1; r += 4) {
            for (int c = bc0 + 1; c < bc1; c += 4) {
                const int idx = r * b4_stride + c;
                const SubBlock4x4Meta& m = p.d_blocks_4x4[idx];
                if (!(m.flags & SB4_FLAG_IS_INTRA) && (m.flags & SB4_FLAG_HAS_L0)) {
                    const int d0 = p.d_b4_ref_dist_l0 ? int(p.d_b4_ref_dist_l0[idx]) : 0;
                    const int32_t sx = dev_scale_mv_dist(int32_t(m.mv_x_q8), p.lst_ref_dist, d0);
                    const int32_t sy = dev_scale_mv_dist(int32_t(m.mv_y_q8), p.lst_ref_dist, d0);
                    min_sx = min(min_sx, sx); max_sx = max(max_sx, sx);
                    min_sy = min(min_sy, sy); max_sy = max(max_sy, sy);
                    ++cnt;
                }
            }
        }
        if (cnt >= 2 && ((max_sx - min_sx) > 32 || (max_sy - min_sy) > 32)) {
            part64 = 3;
        }
    }
    if (part64 != 3) {
        const uint8_t bs64 = (part64 == 0) ? VP9_BLOCK_64X64
                           : ((part64 == 1) ? VP9_BLOCK_64X32 : VP9_BLOCK_32X64);
        emit(r64, c64, bs64);
        if (part64 == 1 && r64 + 4 < p.mi_rows) emit(r64 + 4, c64, bs64);
        if (part64 == 2 && c64 + 4 < p.mi_cols) emit(r64, c64 + 4, bs64);
    } else {
        for (int q = 0; q < 4; ++q) {
            const int r32 = r64 + (q >> 1) * 4;
            const int c32 = c64 + (q & 1) * 4;
            if (r32 >= p.mi_rows || c32 >= p.mi_cols) continue;

            const int part32 = dev_clamp_part(
                p32_circ.argmax(feats->node_feats[1 + q]), r32, c32, 2, p.mi_rows, p.mi_cols);
            if (part32 != 3) {
                const uint8_t bs32 = (part32 == 0) ? VP9_BLOCK_32X32
                                   : ((part32 == 1) ? VP9_BLOCK_32X16 : VP9_BLOCK_16X32);
                emit(r32, c32, bs32);
                if (part32 == 1 && r32 + 2 < p.mi_rows) emit(r32 + 2, c32, bs32);
                if (part32 == 2 && c32 + 2 < p.mi_cols) emit(r32, c32 + 2, bs32);
            } else {
                for (int sq = 0; sq < 4; ++sq) {
                    const int r16 = r32 + (sq >> 1) * 2;
                    const int c16 = c32 + (sq & 1) * 2;
                    if (r16 >= p.mi_rows || c16 >= p.mi_cols) continue;
                    const int mb = ((r16 & 7) >> 1) * 4 + ((c16 & 7) >> 1);
                    const int part16 = dev_clamp_part(
                        p16_circ.argmax(feats->node_feats[5 + mb]), r16, c16, 1, p.mi_rows, p.mi_cols);
                    if (part16 != 3) {
                        const uint8_t bs16 = (part16 == 0) ? VP9_BLOCK_16X16
                                           : ((part16 == 1) ? VP9_BLOCK_16X8 : VP9_BLOCK_8X16);
                        emit(r16, c16, bs16);
                        if (part16 == 1 && r16 + 1 < p.mi_rows) emit(r16 + 1, c16, bs16);
                        if (part16 == 2 && c16 + 1 < p.mi_cols) emit(r16, c16 + 1, bs16);
                    } else {
                        for (int k8 = 0; k8 < 4; ++k8) {
                            emit(r16 + (k8 >> 1), c16 + (k8 & 1), VP9_BLOCK_8X8);
                        }
                    }
                }
            }
        }
    }
    p.d_sb_leaf_counts[sb_idx] = leaf_count;
}

__global__ void kernel_inter_search_leaves(EncoderFrameParams p)
{
    __shared__ uint8_t s_pred[64 * 64];
    __shared__ uint8_t s_horiz[71 * 64];
    __shared__ uint64_t s_red[2];

    const int sb_idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (p.is_keyframe || sb_idx >= p.sb_rows * p.sb_cols) return;

    const int sb_r = sb_idx / p.sb_cols;
    const int sb_c = sb_idx % p.sb_cols;
    const int leaf_cnt = int(p.d_sb_leaf_counts[sb_idx]);
    const int mv_mask = p.allow_hp_mv ? ~0 : ~1;
    const int min_subpel_step = p.allow_hp_mv ? 1 : 2;
    const float role_lam_scale = p.use_boosted_role ? 0.0020f : 0.0028f;

    int16_t nb0_r = 0, nb0_c = 0;
    int16_t nb1_r = 0, nb1_c = 0;
    bool has_nb0 = false, has_nb1 = false;
    bool sb_any_mv_ge64 = false;

    // Seed cross-SB NEAREST/NEAR MV predictors from tile-valid above/left 4x4 source blocks
    // so 64x64 / top-left leaves match Vp9BitstreamPacker's vp9_find_mv_refs() and avoid NEWMV bloat.
    if (p.d_blocks_4x4) {
        const int b4_stride   = (p.b4_cols > 0) ? p.b4_cols : (p.sb_cols * 16);
        const int b4_rows_raw = (p.b4_rows > 0) ? p.b4_rows : (p.mi_rows * 2);
        const int b4_r_lim    = min(b4_rows_raw, max(1, (p.height + 3) >> 2));
        const int b4_c_lim    = min(b4_stride,   max(1, (p.width + 3) >> 2));
        const int b4_r0 = sb_r * 16;
        const int b4_c0 = sb_c * 16;
        int tile_col_start = 0, tile_col_end = p.mi_cols;
        dev_get_tile_col_bounds(sb_c * 8, p.mi_cols, p.sb_cols, p.log2_tile_cols, tile_col_start, tile_col_end);

        auto load_sb_nb_mv = [&](int br, int bc, int16_t& out_r, int16_t& out_c) -> bool {
            if (br < 0 || bc < 0 || br >= b4_r_lim || bc >= b4_c_lim) return false;
            const int idx = br * b4_stride + bc;
            const SubBlock4x4Meta& m = p.d_blocks_4x4[idx];
            if (m.flags & SB4_FLAG_IS_INTRA) return false;
            if (m.flags & SB4_FLAG_HAS_L0) {
                const int d0 = p.d_b4_ref_dist_l0 ? int(p.d_b4_ref_dist_l0[idx]) : 0;
                const int32_t sx = dev_scale_mv_dist(int32_t(m.mv_x_q8), p.lst_ref_dist, d0);
                const int32_t sy = dev_scale_mv_dist(int32_t(m.mv_y_q8), p.lst_ref_dist, d0);
                dev_finalize_mv_q3(sx, sy, 1, p.allow_hp_mv, out_r, out_c);
                return (out_r != 0 || out_c != 0);
            }
            if (m.flags & SB4_FLAG_HAS_L1) {
                const int d1 = p.d_b4_ref_dist_l1 ? int(p.d_b4_ref_dist_l1[idx]) : 0;
                const int32_t sx = dev_scale_mv_dist(int32_t(m.bwd_mv_x_q8), p.lst_ref_dist, d1);
                const int32_t sy = dev_scale_mv_dist(int32_t(m.bwd_mv_y_q8), p.lst_ref_dist, d1);
                dev_finalize_mv_q3(sx, sy, 1, p.allow_hp_mv, out_r, out_c);
                return (out_r != 0 || out_c != 0);
            }
            return false;
        };

        if (sb_r > 0) {
            has_nb0 = load_sb_nb_mv(b4_r0 - 1, b4_c0, nb0_r, nb0_c);
        }
        if (sb_c * 8 > tile_col_start) {
            int16_t lr = 0, lc = 0;
            if (load_sb_nb_mv(b4_r0, b4_c0 - 1, lr, lc)) {
                if (!has_nb0) {
                    nb0_r = lr; nb0_c = lc; has_nb0 = true;
                } else if (lr != nb0_r || lc != nb0_c) {
                    nb1_r = lr; nb1_c = lc; has_nb1 = true;
                }
            }
        }
        if (!has_nb1 && sb_r > 0 && b4_c0 + 8 < b4_c_lim) {
            int16_t tr = 0, tc = 0;
            if (load_sb_nb_mv(b4_r0 - 1, b4_c0 + 8, tr, tc)) {
                if (!has_nb0) {
                    nb0_r = tr; nb0_c = tc; has_nb0 = true;
                } else if (tr != nb0_r || tc != nb0_c) {
                    nb1_r = tr; nb1_c = tc; has_nb1 = true;
                }
            }
        }
    }

    for (int li = 0; li < leaf_cnt; ++li) {
        SbLeafDesc leaf = p.d_sb_leaves[sb_idx * kMaxLeavesPerSb + li];
        const int mi_row = sb_r * 8 + int(leaf.r_mi);
        const int mi_col = sb_c * 8 + int(leaf.c_mi);
        const int bw_mi = dev_bsize_w_mi(leaf.bsize);
        const int bh_mi = dev_bsize_h_mi(leaf.bsize);
        const int bw_px = bw_mi * 8;
        const int bh_px = bh_mi * 8;
        const int valid_w = min(bw_px, p.aligned_y_w - mi_col * 8);
        const int valid_h = min(bh_px, p.aligned_y_h - mi_row * 8);
        const int n_valid = valid_w * valid_h;
        const uint8_t* src_blk = p.d_src_y + (mi_row * 8) * p.src_y_stride + (mi_col * 8);

        const uint8_t seg_id = p.seg_enabled
            ? min(p.d_seg_map[mi_row * p.mi_cols + mi_col], uint8_t(7)) : uint8_t(0);
        const float leaf_ac_deq = static_cast<float>(p.y_dequant[seg_id][1]);
        const float leaf_lambda = fmaxf(0.15f, role_lam_scale * leaf_ac_deq * leaf_ac_deq);

        uint64_t s1 = 0, s2 = 0;
        for (int idx = tid; idx < n_valid; idx += 64) {
            const uint64_t v = src_blk[(idx / valid_w) * p.src_y_stride + (idx % valid_w)];
            s1 += v;
            s2 += v * v;
        }
        s1 = dev_cta_sum_u64(tid, s1, s_red);
        s2 = dev_cta_sum_u64(tid, s2, s_red);
        const uint64_t var_sse = s2 - (s1 * s1) / uint64_t(max(n_valid, 1));

        const bool src_was_intra = (leaf.ref_frame0 == 0);
        const bool all_src_skip = (leaf.intra_hint & 0x40) != 0;
        const uint8_t f0 = min(leaf.interp_filter, uint8_t(2));
        const uint8_t f1 = min(uint8_t((leaf.intra_hint >> 4) & 3), uint8_t(2));

        const int lst_slot = p.lst_fb_idx & 7;
        const int gld_slot = p.gld_fb_idx & 7;
        const int alt_slot = p.alt_fb_idx & 7;
        const int16_t base_r = static_cast<int16_t>(leaf.mv_row_q3 & mv_mask);
        const int16_t base_c = static_cast<int16_t>(leaf.mv_col_q3 & mv_mask);
        const int16_t alt_r  = static_cast<int16_t>(leaf.alt_mv_row_q3 & mv_mask);
        const int16_t alt_c  = static_cast<int16_t>(leaf.alt_mv_col_q3 & mv_mask);

        float best_cost = 1e30f;
        uint64_t best_sse = ~uint64_t(0);
        uint8_t best_ref = 1;
        uint8_t best_filt = f0;
        int16_t best_r_q3 = 0, best_c_q3 = 0;

        auto eval_cand = [&](uint8_t ref_id, int slot, int r_in, int c_in, uint8_t filt, float extra_bits) -> float {
            const int16_t r_q3 = static_cast<int16_t>(clamp_int_dev(r_in & mv_mask, -8190, 8190));
            const int16_t c_q3 = static_cast<int16_t>(clamp_int_dev(c_in & mv_mask, -8190, 8190));
            int mv_r_q4 = 0, mv_c_q4 = 0;
            dev_clamp_mv_to_umv_border_sb(
                mi_row, mi_col, p.mi_rows, p.mi_cols,
                bw_mi, bh_mi, bw_px, bh_px, 0, 0, r_q3, c_q3, mv_r_q4, mv_c_q4);

            uint64_t sse = 0;
            if (((mv_r_q4 | mv_c_q4) & 15) == 0) {
                // Exact normative phase-(0,0) direct L1 load (VP9 8-tap filter at subpel 0 is identity 128)
                const uint8_t* ref_blk = p.d_dpb_y_origins[slot & 7] +
                    (mi_row * 8 + (mv_r_q4 >> 4)) * p.dpb_y_stride +
                    (mi_col * 8 + (mv_c_q4 >> 4));
                for (int idx = tid; idx < n_valid; idx += 64) {
                    const int y = idx / valid_w, x = idx % valid_w;
                    const int d = int(src_blk[y * p.src_y_stride + x]) - int(ref_blk[y * p.dpb_y_stride + x]);
                    sse += uint64_t(d * d);
                }
            } else {
                dev_convolve8_cta64(
                    tid, p.d_dpb_y_origins[slot & 7], p.dpb_y_stride,
                    mi_col * 8, mi_row * 8, bw_px, bh_px,
                    mv_r_q4, mv_c_q4, filt, s_pred, 64, s_horiz);
                for (int idx = tid; idx < n_valid; idx += 64) {
                    const int y = idx / valid_w, x = idx % valid_w;
                    const int d = int(src_blk[y * p.src_y_stride + x]) - int(s_pred[y * 64 + x]);
                    sse += uint64_t(d * d);
                }
            }
            sse = dev_cta_sum_u64(tid, sse, s_red);

            // Price mv_bits accurately across ZEROMV, NEARESTMV/NEARMV, source-derived MV, and random NEWMV
            float mv_bits;
            if (r_q3 == 0 && c_q3 == 0) {
                mv_bits = 1.20f;
            } else if (ref_id == 1 && has_nb0 && r_q3 == nb0_r && c_q3 == nb0_c) {
                mv_bits = 1.80f;
            } else if (ref_id == 1 && has_nb1 && r_q3 == nb1_r && c_q3 == nb1_c) {
                mv_bits = 2.60f;
            } else if ((ref_id == 1 && r_q3 == base_r && c_q3 == base_c) ||
                       (ref_id == 3 && r_q3 == alt_r && c_q3 == alt_c)) {
                mv_bits = 3.20f;
            } else {
                const float ref_pr = (ref_id == 1)
                    ? static_cast<float>(has_nb0 ? nb0_r : base_r)
                    : ((ref_id == 3) ? static_cast<float>(alt_r) : 0.0f);
                const float ref_pc = (ref_id == 1)
                    ? static_cast<float>(has_nb0 ? nb0_c : base_c)
                    : ((ref_id == 3) ? static_cast<float>(alt_c) : 0.0f);
                const float dr = fabsf(static_cast<float>(r_q3) - ref_pr);
                const float dc = fabsf(static_cast<float>(c_q3) - ref_pc);
                mv_bits = 9.5f + 1.4f * (__log2f(1.0f + 0.5f * dr) +
                                         __log2f(1.0f + 0.5f * dc));
            }
            const float cost = static_cast<float>(sse) + leaf_lambda * (mv_bits + extra_bits);
            if (cost < best_cost) {
                best_cost = cost;
                best_sse = sse;
                best_ref = ref_id;
                best_filt = filt;
                best_r_q3 = r_q3;
                best_c_q3 = c_q3;
            }
            return cost;
        };

        // 1. Seed evaluation on LAST_FRAME: ZEROMV, cross-SB/intra-SB NEAREST/NEAR MVs, and scaled source MV
        eval_cand(1, lst_slot, 0, 0, f0, 0.0f);
        if (has_nb0 && (nb0_r != 0 || nb0_c != 0)) {
            eval_cand(1, lst_slot, nb0_r, nb0_c, f0, 0.0f);
        }
        if (has_nb1 && (nb1_r != 0 || nb1_c != 0) && (nb1_r != nb0_r || nb1_c != nb0_c)) {
            eval_cand(1, lst_slot, nb1_r, nb1_c, f0, 0.0f);
        }
        if ((base_r != 0 || base_c != 0) &&
            (!has_nb0 || base_r != nb0_r || base_c != nb0_c) &&
            (!has_nb1 || base_r != nb1_r || base_c != nb1_c)) {
            eval_cand(1, lst_slot, base_r, base_c, f0, 0.0f);
        }

        const bool skip_fast_accept = all_src_skip &&
            (best_sse == 0u || (!p.use_boosted_role && best_sse * 4u <= uint64_t(n_valid)));

        if (!skip_fast_accept) {
        // 2. Fast phase-(0,0) direct-load integer-pel diamond search:
        //    gated to source-intra blocks or non-trivial residual inter blocks (best_sse > 32 * n_valid)
        if (src_was_intra || best_sse > uint64_t(n_valid) * 32u) {
            const int init_ir = int(best_r_q3) & ~7;
            const int init_ic = int(best_c_q3) & ~7;
            if (init_ir != int(best_r_q3) || init_ic != int(best_c_q3)) {
                eval_cand(1, lst_slot, init_ir, init_ic, f0, 0.0f);
            }
            const int max_int_step = src_was_intra
                ? ((best_sse > uint64_t(n_valid) * 64u) ? 128 : 64)
                : 32;
            for (int step = max_int_step; step >= 8; step >>= 1) {
                const int cr = int(best_r_q3) & ~7;
                const int cc = int(best_c_q3) & ~7;
                eval_cand(1, lst_slot, cr - step, cc,        f0, 0.0f);
                eval_cand(1, lst_slot, cr + step, cc,        f0, 0.0f);
                eval_cand(1, lst_slot, cr,        cc - step, f0, 0.0f);
                eval_cand(1, lst_slot, cr,        cc + step, f0, 0.0f);
            }
        }

        // 3. Normative 8-tap half-pel & quarter-pel diamond refinement (step = 4, 2)
        const bool do_subpel = (leaf.subpel_radius >= 1) || src_was_intra;
        if (do_subpel && best_sse > uint64_t(n_valid) * 2u) {
            for (int step = 4; step >= min_subpel_step; step >>= 1) {
                const int16_t cr = best_r_q3, cc = best_c_q3;
                eval_cand(1, lst_slot, int(cr) - step, int(cc),        f0, 0.0f);
                eval_cand(1, lst_slot, int(cr) + step, int(cc),        f0, 0.0f);
                eval_cand(1, lst_slot, int(cr),        int(cc) - step, f0, 0.0f);
                eval_cand(1, lst_slot, int(cr),        int(cc) + step, f0, 0.0f);
            }
        }

        // 4. Secondary reference checks: GOLDEN_FRAME (clean KF/GF anchor) & ALTREF_FRAME (future ARF)
        if (gld_slot != lst_slot) {
            float gld_best_cost = eval_cand(2, gld_slot, 0, 0, f0, 2.0f);
            int16_t gld_best_r = 0, gld_best_c = 0;
            auto eval_gld = [&](int r_in, int c_in) {
                const int16_t rq = static_cast<int16_t>(clamp_int_dev(r_in & mv_mask, -8190, 8190));
                const int16_t cq = static_cast<int16_t>(clamp_int_dev(c_in & mv_mask, -8190, 8190));
                const float c = eval_cand(2, gld_slot, rq, cq, f0, 2.0f);
                if (c < gld_best_cost) {
                    gld_best_cost = c;
                    gld_best_r = rq;
                    gld_best_c = cq;
                }
            };
            if (base_r != 0 || base_c != 0) {
                eval_gld(base_r, base_c);
                if (p.gld_ref_dist != p.lst_ref_dist) {
                    const int16_t gr = static_cast<int16_t>(clamp_int_dev(
                        dev_scale_mv_dist(int32_t(base_r), p.gld_ref_dist, p.lst_ref_dist) & mv_mask, -8190, 8190));
                    const int16_t gc = static_cast<int16_t>(clamp_int_dev(
                        dev_scale_mv_dist(int32_t(base_c), p.gld_ref_dist, p.lst_ref_dist) & mv_mask, -8190, 8190));
                    if ((gr != 0 || gc != 0) && (gr != base_r || gc != base_c)) {
                        eval_gld(gr, gc);
                    }
                }
            }
            if (src_was_intra && best_sse > uint64_t(n_valid) * 28u) {
                for (int step = 32; step >= 8; step >>= 1) {
                    const int cr = int(gld_best_r) & ~7;
                    const int cc = int(gld_best_c) & ~7;
                    eval_gld(cr - step, cc);
                    eval_gld(cr + step, cc);
                    eval_gld(cr,        cc - step);
                    eval_gld(cr,        cc + step);
                }
            }
            if (do_subpel && best_sse > uint64_t(n_valid) * 12u &&
                gld_best_cost <= 1.05f * best_cost) {
                for (int step = 4; step >= min_subpel_step; step >>= 1) {
                    const int16_t cr = gld_best_r, cc = gld_best_c;
                    eval_gld(int(cr) - step, int(cc));
                    eval_gld(int(cr) + step, int(cc));
                    eval_gld(int(cr),        int(cc) - step);
                    eval_gld(int(cr),        int(cc) + step);
                }
            }
        }
        if (alt_slot != lst_slot && alt_slot != gld_slot) {
            float alt_best_cost = 1e30f;
            int16_t alt_best_r = 0, alt_best_c = 0;
            auto eval_alt = [&](int r_in, int c_in) {
                const int16_t rq = static_cast<int16_t>(clamp_int_dev(r_in & mv_mask, -8190, 8190));
                const int16_t cq = static_cast<int16_t>(clamp_int_dev(c_in & mv_mask, -8190, 8190));
                const float cost = eval_cand(3, alt_slot, rq, cq, f0, 1.6f);
                if (cost < alt_best_cost) {
                    alt_best_cost = cost;
                    alt_best_r = rq;
                    alt_best_c = cq;
                }
            };
            eval_alt(0, 0);
            if (alt_r != 0 || alt_c != 0) eval_alt(alt_r, alt_c);
            if (base_r != 0 || base_c != 0) {
                const int16_t ar = static_cast<int16_t>(clamp_int_dev(
                    dev_scale_mv_dist(int32_t(base_r), p.alt_ref_dist, p.lst_ref_dist) & mv_mask, -8190, 8190));
                const int16_t ac = static_cast<int16_t>(clamp_int_dev(
                    dev_scale_mv_dist(int32_t(base_c), p.alt_ref_dist, p.lst_ref_dist) & mv_mask, -8190, 8190));
                if ((ar != 0 || ac != 0) && (ar != alt_r || ac != alt_c)) {
                    eval_alt(ar, ac);
                }
            }
            if (has_nb0 && (nb0_r != 0 || nb0_c != 0)) {
                const int16_t ar2 = static_cast<int16_t>(clamp_int_dev(
                    dev_scale_mv_dist(int32_t(nb0_r), p.alt_ref_dist, p.lst_ref_dist) & mv_mask, -8190, 8190));
                const int16_t ac2 = static_cast<int16_t>(clamp_int_dev(
                    dev_scale_mv_dist(int32_t(nb0_c), p.alt_ref_dist, p.lst_ref_dist) & mv_mask, -8190, 8190));
                if (ar2 != 0 || ac2 != 0) eval_alt(ar2, ac2);
            }
            if (src_was_intra || best_sse > uint64_t(n_valid) * 28u) {
                for (int step = 32; step >= 8; step >>= 1) {
                    const int cr = int(alt_best_r) & ~7;
                    const int cc = int(alt_best_c) & ~7;
                    eval_alt(cr - step, cc);
                    eval_alt(cr + step, cc);
                    eval_alt(cr,        cc - step);
                    eval_alt(cr,        cc + step);
                }
            }
            if (do_subpel && alt_best_cost <= 1.06f * best_cost && best_sse > uint64_t(n_valid) * 4u) {
                for (int step = 4; step >= min_subpel_step; step >>= 1) {
                    const int16_t cr = alt_best_r, cc = alt_best_c;
                    eval_alt(int(cr) - step, int(cc));
                    eval_alt(int(cr) + step, int(cc));
                    eval_alt(int(cr),        int(cc) - step);
                    eval_alt(int(cr),        int(cc) + step);
                }
            }
        }
        if ((best_r_q3 & 7) != 0 || (best_c_q3 & 7) != 0) {
            const int win_slot = (best_ref == 1) ? lst_slot : ((best_ref == 2) ? gld_slot : alt_slot);
            const float win_extra = (best_ref == 1) ? 0.0f : ((best_ref == 2) ? 2.0f : 1.6f);
            // With loop_filter_level == 0 in the GPU DPB loop, EIGHTTAP_REGULAR/SHARP negative sidelobes
            // amplify 8x8 block edges across multi-frame P-chains; always test EIGHTTAP_SMOOTH (1) and
            // apply a mild anti-ringing temporal-propagation credit.
            const float ring_pen = p.use_boosted_role ? 0.20f : 0.70f;
            if (best_filt != 1) {
                best_cost += ring_pen * leaf_lambda;
            }
            const uint8_t alt_f = (f0 == 1) ? uint8_t(0) : uint8_t(1);
            eval_cand(best_ref, win_slot, best_r_q3, best_c_q3, alt_f,
                      win_extra + ((alt_f != 1) ? ring_pen : 0.0f));
            if (f1 <= 2 && f1 != f0 && f1 != alt_f) {
                eval_cand(best_ref, win_slot, best_r_q3, best_c_q3, f1,
                          win_extra + ((f1 != 1) ? ring_pen : 0.0f));
            }
        } else if (!p.use_boosted_role && ((best_r_q3 & 15) != 0 || (best_c_q3 & 15) != 0)) {
            // Odd-integer luma MV: luma is exact phase 0 (identical luma SSE across all filters) while
            // 4:2:0 chroma is half-pel -> use EIGHTTAP_SMOOTH (1) to smooth chroma DPB edges for free.
            best_filt = 1;
        }
        } // !skip_fast_accept

        // Allow intra fallback on source-marked disocclusions (e.g. panning borders) when inter match fails,
        // while keeping normal source-inter blocks on 1-launch kernel_parallel_inter_sb_recon.
        const bool go_intra = src_was_intra
            ? (var_sse > 512u &&
               best_sse > uint64_t(n_valid) * 36u &&
               best_cost > (1.35f * static_cast<float>(var_sse) + 24.0f * leaf_lambda))
            : (var_sse > uint64_t(n_valid) * 36u &&
               best_sse > uint64_t(n_valid) * 576u &&
               best_cost > (1.45f * static_cast<float>(var_sse) + 56.0f * leaf_lambda));

        if (go_intra) {
            leaf.ref_frame0 = 0;
            leaf.interp_filter = 3;
            leaf.mv_row_q3 = 0;
            leaf.mv_col_q3 = 0;
            if (tid == 0) *p.d_frame_has_intra = 1;
        } else {
            leaf.ref_frame0 = best_ref;
            leaf.interp_filter = best_filt;
            leaf.mv_row_q3 = best_r_q3;
            leaf.mv_col_q3 = best_c_q3;
            if (best_ref == 1 && (best_r_q3 != 0 || best_c_q3 != 0)) {
                if (!has_nb0) {
                    nb0_r = best_r_q3; nb0_c = best_c_q3; has_nb0 = true;
                } else if (best_r_q3 != nb0_r || best_c_q3 != nb0_c) {
                    nb1_r = nb0_r; nb1_c = nb0_c; has_nb1 = true;
                    nb0_r = best_r_q3; nb0_c = best_c_q3;
                }
            }
            if (abs(int(best_r_q3)) >= 63 || abs(int(best_c_q3)) >= 63) {
                sb_any_mv_ge64 = true;
            }
        }
        if (tid == 0) p.d_sb_leaves[sb_idx * kMaxLeavesPerSb + li] = leaf;
        __syncthreads();
    }

    if (tid == 0) {
        p.d_sb_has_mv_ge64[sb_idx] = sb_any_mv_ge64 ? 1u : 0u;
    }
}

struct SharedSbWorkspace {
    union {
        uint8_t horiz[71 * 64];
        int32_t tx_scratch[1024];
    };
    uint8_t pred[4096];
    int16_t diff[1024];
    int16_t coeff[1024];
    int16_t qcoeff[1024];
    int16_t dqcoeff[1024];
    uint32_t warp_red[6];
    uint64_t red64[2];
    int sb_compact_slot;
};

__device__ bool dev_tx_quant_iht_cta64(
    int tid, SharedSbWorkspace& sm,
    const uint8_t* src_ptr, int src_stride,
    const uint8_t* pred_ptr, int pred_stride, bool copy_pred_to_dst,
    uint8_t* dst_ptr, int dst_stride,
    int16_t* qc_plane_base, size_t qc_sb_stride, size_t qc_block_offset,
    int* d_active_sb_count,
    uint16_t* dst_eob,
    uint8_t tx_size, uint8_t tx_type,
    int16_t dc_deq, int16_t ac_deq, uint16_t dc_rnd, uint16_t ac_rnd)
{
    const int tx_log2 = static_cast<int>(tx_size) + 2;
    const int bs = 1 << tx_log2;
    const int bs_mask = bs - 1;
    const int n = bs * bs;
    uint32_t local_l1 = 0;
    for (int idx = tid; idx < n; idx += 64) {
        const int y = idx >> tx_log2;
        const int x = idx & bs_mask;
        const uint8_t pv = copy_pred_to_dst ? pred_ptr[y * pred_stride + x] : dst_ptr[y * dst_stride + x];
        if (copy_pred_to_dst) dst_ptr[y * dst_stride + x] = pv;
        const int16_t d = static_cast<int16_t>(int(src_ptr[y * src_stride + x]) - int(pv));
        sm.diff[idx] = d;
        local_l1 += static_cast<uint32_t>(d < 0 ? -d : d);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_l1 += __shfl_down_sync(0xffffffffu, local_l1, offset);
    }
    if ((tid & 31) == 0) {
        sm.warp_red[tid >> 5] = local_l1;
    }
    __syncthreads();
    const uint32_t total_l1 = sm.warp_red[0] + sm.warp_red[1];
    {
        const bool is_32x32 = (tx_size == VP9_TX_32X32);
        const int32_t qstep_dc = is_32x32 ? max(1, int32_t(dc_deq) / 2) : max(1, int32_t(dc_deq));
        const int32_t qstep_ac = is_32x32 ? max(1, int32_t(ac_deq) / 2) : max(1, int32_t(ac_deq));
        const int32_t dz_dc = qstep_dc - ((qstep_dc * int32_t(dc_rnd) + 500) / 1000);
        const int32_t dz_ac = qstep_ac - ((qstep_ac * int32_t(ac_rnd) + 500) / 1000);
        const int32_t min_dz = min(dz_dc, dz_ac);
        const int32_t coeff_upper = (total_l1 == 0u) ? 0 :
            ((tx_size == VP9_TX_4X4)   ? (int32_t(total_l1) * 4 + 2) :
             (tx_size == VP9_TX_8X8)   ? (int32_t(total_l1) * 2 + 4) :
             (tx_size == VP9_TX_16X16) ? (int32_t(total_l1) * 2 + 8) :
                                         (int32_t(total_l1) + 8));
        if (total_l1 == 0u || coeff_upper < min_dz) {
            if (tid == 0) *dst_eob = 0;
            __syncthreads();
            return false;
        }
    }

    dev_fht_cta64(tid, sm.diff, bs, sm.coeff, tx_size, tx_type, sm.tx_scratch);
    const uint16_t nz = dev_quantize_dequant_cta64(
        tid, sm.coeff, n, tx_size, dc_deq, ac_deq, dc_rnd, ac_rnd,
        sm.qcoeff, sm.dqcoeff, sm.warp_red);

    if (nz == 0) {
        if (tid == 0) *dst_eob = 0;
        __syncthreads();
        return false;
    }

    const bool need_slot = (sm.sb_compact_slot < 0);
    __syncthreads();
    if (need_slot) {
        if (tid == 0) {
            sm.sb_compact_slot = atomicAdd(d_active_sb_count, 1);
        }
        __syncthreads();
    }
    int16_t* dst_qc = qc_plane_base + size_t(sm.sb_compact_slot) * qc_sb_stride + qc_block_offset;
    for (int idx = tid; idx < n; idx += 64) {
        dst_qc[idx] = sm.qcoeff[idx];
    }
    if (tid == 0) *dst_eob = nz;
    dev_iht_add_cta64(
        tid, sm.dqcoeff, dst_ptr, dst_stride, tx_size, tx_type,
        reinterpret_cast<int16_t*>(sm.tx_scratch));
    __syncthreads();
    return true;
}

__device__ __noinline__ void dev_predict_intra_noinline(
    const uint8_t* recon_plane, int recon_stride,
    uint8_t* dst, int dst_stride,
    int frame_width, int frame_height,
    int mb_to_right_edge, int mb_to_bottom_edge,
    bool up_available, bool left_available, bool right_available,
    int x0, int y0,
    uint8_t tx_size, uint8_t mode)
{
    dev_predict_intra_block(
        recon_plane, recon_stride, dst, dst_stride,
        frame_width, frame_height, mb_to_right_edge, mb_to_bottom_edge,
        up_available, left_available, right_available,
        x0, y0, tx_size, mode);
}

template <bool InterOnly>
__device__ void dev_reconstruct_sb_cta64(
    const EncoderFrameParams& p, int sb_idx, SharedSbWorkspace& sm)
{
    const int tid = threadIdx.x;
    const int sb_r = sb_idx / p.sb_cols;
    const int sb_c = sb_idx % p.sb_cols;
    const int leaf_cnt = int(p.d_sb_leaf_counts[sb_idx]);

    if (tid == 0) {
        sm.sb_compact_slot = -1;
    }
    __syncthreads();

    // Normative use_mv_hp(&nearest_mv) 0-LSB safety guarantee:
    // allow odd 1/8-pel MVs on a leaf iff every possible spatial/temporal MV ref candidate in VP9
    // has |row| < 64 && |col| < 64 and clamp_mv_ref cannot perturb (-64, 64).
    bool sb_hp_ok = false;
    if (p.allow_hp_mv != 0 && !p.is_keyframe) {
        bool any_ge64 = (p.d_sb_has_mv_ge64[sb_idx] != 0) ||
                        (p.d_prev_sb_has_mv_ge64[sb_idx] != 0);
        if (!any_ge64 && sb_r > 0) {
            any_ge64 = (p.d_sb_has_mv_ge64[(sb_r - 1) * p.sb_cols + sb_c] != 0);
            if (!any_ge64 && sb_c > 0) {
                any_ge64 = (p.d_sb_has_mv_ge64[(sb_r - 1) * p.sb_cols + (sb_c - 1)] != 0);
            }
        }
        if (!any_ge64 && sb_c > 0) {
            any_ge64 = (p.d_sb_has_mv_ge64[sb_r * p.sb_cols + (sb_c - 1)] != 0);
        }
        sb_hp_ok = !any_ge64;
    }

    for (int li = 0; li < leaf_cnt; ++li) {
        const SbLeafDesc leaf = p.d_sb_leaves[sb_idx * kMaxLeavesPerSb + li];
        const int mi_row = sb_r * 8 + int(leaf.r_mi);
        const int mi_col = sb_c * 8 + int(leaf.c_mi);
        const uint8_t bsize = leaf.bsize;
        const int bw_mi = dev_bsize_w_mi(bsize);
        const int bh_mi = dev_bsize_h_mi(bsize);
        const uint8_t tx_size = leaf.tx_size;
        const uint8_t uv_tx_size = min(tx_size, dev_max_uv_tx_for_bsize(bsize));

        const uint8_t seg_id = p.seg_enabled
            ? min(p.d_seg_map[mi_row * p.mi_cols + mi_col], uint8_t(7)) : 0;
        const int16_t y_dc_deq  = p.y_dequant[seg_id][0],  y_ac_deq  = p.y_dequant[seg_id][1];
        const int16_t uv_dc_deq = p.uv_dequant[seg_id][0], uv_ac_deq = p.uv_dequant[seg_id][1];
        const uint16_t y_dc_rnd  = p.d_model->deadzone_round_dc_permille[tx_size];
        const uint16_t y_ac_rnd  = p.d_model->deadzone_round_ac_permille[tx_size];
        const uint16_t uv_dc_rnd = p.d_model->deadzone_round_dc_permille[uv_tx_size];
        const uint16_t uv_ac_rnd = p.d_model->deadzone_round_ac_permille[uv_tx_size];

        const int mb_to_right_edge  = (p.mi_cols - bw_mi - mi_col) * 64;
        const int mb_to_bottom_edge = (p.mi_rows - bh_mi - mi_row) * 64;
        const int max_bw_y  = (mb_to_right_edge  >= 0) ? (bw_mi * 2) : ((p.mi_cols - mi_col) * 2);
        const int max_bh_y  = (mb_to_bottom_edge >= 0) ? (bh_mi * 2) : ((p.mi_rows - mi_row) * 2);
        const int max_bw_uv = (mb_to_right_edge  >= 0) ? bw_mi       : (p.mi_cols - mi_col);
        const int max_bh_uv = (mb_to_bottom_edge >= 0) ? bh_mi       : (p.mi_rows - mi_row);

        const int step_y  = 1 << tx_size;
        const int step_uv = 1 << uv_tx_size;

        int tile_col_start = 0, tile_col_end = p.mi_cols;
        dev_get_tile_col_bounds(mi_col, p.mi_cols, p.sb_cols, p.log2_tile_cols, tile_col_start, tile_col_end);

        bool block_has_nz = false;
        uint8_t out_mode = VP9_DC_PRED;
        uint8_t out_uv_mode = VP9_DC_PRED;
        int16_t eff_mv_r_q3 = 0;
        int16_t eff_mv_c_q3 = 0;

        if (InterOnly || leaf.ref_frame0 > 0) {
            const bool leaf_hp_ok = sb_hp_ok &&
                (mi_row + bh_mi <= p.mi_rows + 1) &&
                (mi_col + bw_mi <= p.mi_cols + 1);
            eff_mv_r_q3 = leaf_hp_ok ? leaf.mv_row_q3 : static_cast<int16_t>(leaf.mv_row_q3 & ~1);
            eff_mv_c_q3 = leaf_hp_ok ? leaf.mv_col_q3 : static_cast<int16_t>(leaf.mv_col_q3 & ~1);

            const int slot = ((leaf.ref_frame0 == 1) ? p.lst_fb_idx
                            : (leaf.ref_frame0 == 2) ? p.gld_fb_idx : p.alt_fb_idx) & 7;
            const int bw_px = bw_mi * 8, bh_px = bh_mi * 8;
            int mv_r_q4 = 0, mv_c_q4 = 0;
            dev_clamp_mv_to_umv_border_sb(
                mi_row, mi_col, p.mi_rows, p.mi_cols,
                bw_mi, bh_mi, bw_px, bh_px, 0, 0, eff_mv_r_q3, eff_mv_c_q3, mv_r_q4, mv_c_q4);
            dev_convolve8_cta64(
                tid, p.d_dpb_y_origins[slot], p.dpb_y_stride,
                mi_col * 8, mi_row * 8, bw_px, bh_px,
                mv_r_q4, mv_c_q4, leaf.interp_filter, sm.pred, 64, sm.horiz);

            for (int r4 = 0; r4 < max_bh_y; r4 += step_y) {
                for (int c4 = 0; c4 < max_bw_y; c4 += step_y) {
                    const int x0 = mi_col * 8 + c4 * 4, y0 = mi_row * 8 + r4 * 4;
                    const uint32_t m = morton2d_u16(((mi_row & 7) << 1) + r4, ((mi_col & 7) << 1) + c4);
                    if (dev_tx_quant_iht_cta64(
                            tid, sm,
                            p.d_src_y + y0 * p.src_y_stride + x0, p.src_y_stride,
                            sm.pred + (r4 * 4) * 64 + (c4 * 4), 64, true,
                            p.d_recon_y_origin + y0 * p.recon_y_stride + x0, p.recon_y_stride,
                            p.d_qcoeff_y, 4096u, size_t(m) * 16u, p.d_active_sb_count,
                            &p.d_eob_y[size_t(sb_idx) * 256u + size_t(m)],
                            tx_size, VP9_DCT_DCT, y_dc_deq, y_ac_deq, y_dc_rnd, y_ac_rnd)) {
                        block_has_nz = true;
                    }
                }
            }

            const int uv_bw_px = bw_mi * 4, uv_bh_px = bh_mi * 4;
            int uv_mv_r_q4 = 0, uv_mv_c_q4 = 0;
            dev_clamp_mv_to_umv_border_sb(
                mi_row, mi_col, p.mi_rows, p.mi_cols,
                bw_mi, bh_mi, uv_bw_px, uv_bh_px, 1, 1, eff_mv_r_q3, eff_mv_c_q3, uv_mv_r_q4, uv_mv_c_q4);

            for (int pl = 0; pl < 2; ++pl) {
                const uint8_t* ref_uv = (pl == 0) ? p.d_dpb_u_origins[slot] : p.d_dpb_v_origins[slot];
                const uint8_t* src_uv = (pl == 0) ? p.d_src_u : p.d_src_v;
                uint8_t* rec_uv       = (pl == 0) ? p.d_recon_u_origin : p.d_recon_v_origin;
                int16_t* qc_uv_base   = (pl == 0) ? p.d_qcoeff_u : p.d_qcoeff_v;
                uint16_t* eob_uv_base = (pl == 0) ? p.d_eob_u : p.d_eob_v;

                dev_convolve8_cta64(
                    tid, ref_uv, p.dpb_uv_stride, mi_col * 4, mi_row * 4, uv_bw_px, uv_bh_px,
                    uv_mv_r_q4, uv_mv_c_q4, leaf.interp_filter, sm.pred, 32, sm.horiz);

                for (int r4 = 0; r4 < max_bh_uv; r4 += step_uv) {
                    for (int c4 = 0; c4 < max_bw_uv; c4 += step_uv) {
                        const int x0 = mi_col * 4 + c4 * 4, y0 = mi_row * 4 + r4 * 4;
                        const uint32_t m_uv = morton2d_u16((mi_row & 7) + r4, (mi_col & 7) + c4);
                        if (dev_tx_quant_iht_cta64(
                                tid, sm,
                                src_uv + y0 * p.src_uv_stride + x0, p.src_uv_stride,
                                sm.pred + (r4 * 4) * 32 + (c4 * 4), 32, true,
                                rec_uv + y0 * p.recon_uv_stride + x0, p.recon_uv_stride,
                                qc_uv_base, 1024u, size_t(m_uv) * 16u, p.d_active_sb_count,
                                &eob_uv_base[size_t(sb_idx) * 64u + size_t(m_uv)],
                                uv_tx_size, VP9_DCT_DCT, uv_dc_deq, uv_ac_deq, uv_dc_rnd, uv_ac_rnd)) {
                            block_has_nz = true;
                        }
                    }
                }
            }
            out_mode = (eff_mv_r_q3 == 0 && eff_mv_c_q3 == 0) ? VP9_ZEROMV : VP9_NEWMV;
            out_uv_mode = VP9_DC_PRED;
        } else {
          if constexpr (!InterOnly) {
            const int bs_y  = 4 << tx_size,    n_y  = bs_y * bs_y;
            const int bs_uv = 4 << uv_tx_size, n_uv = bs_uv * bs_uv;
            const bool high_conf = (leaf.intra_hint & 0x80) != 0;
            const uint8_t hint = leaf.intra_hint & 0x0F;
            uint8_t y_cands[5];
            int n_ycands = 0;
            if (high_conf && hint <= VP9_TM_PRED) {
                if (!(tx_size == VP9_TX_4X4 && (hint == VP9_D45_PRED || hint == VP9_D63_PRED))) {
                    y_cands[n_ycands++] = hint;
                }
                if (hint != VP9_DC_PRED) y_cands[n_ycands++] = VP9_DC_PRED;
                if (hint != VP9_TM_PRED) y_cands[n_ycands++] = VP9_TM_PRED;
            } else {
                y_cands[0] = VP9_DC_PRED;
                y_cands[1] = VP9_V_PRED;
                y_cands[2] = VP9_H_PRED;
                y_cands[3] = VP9_TM_PRED;
                n_ycands = 4;
                if (hint <= VP9_TM_PRED && hint != VP9_DC_PRED && hint != VP9_V_PRED &&
                    hint != VP9_H_PRED && hint != VP9_TM_PRED &&
                    !(tx_size == VP9_TX_4X4 && (hint == VP9_D45_PRED || hint == VP9_D63_PRED))) {
                    y_cands[n_ycands++] = hint;
                }
            }

            uint8_t best_y_mode = VP9_DC_PRED;
            uint64_t best_y_score = ~uint64_t(0);
            for (int ci = 0; ci < n_ycands; ++ci) {
                const uint8_t m = y_cands[ci];
                uint64_t sad = 0;
                for (int r4 = 0; r4 < max_bh_y; r4 += step_y) {
                    for (int c4 = 0; c4 < max_bw_y; c4 += step_y) {
                        const int x0 = mi_col * 8 + c4 * 4, y0 = mi_row * 8 + r4 * 4;
                        const bool use_rec = (r4 == 0 && c4 == 0);
                        if (tid == 0) {
                            dev_predict_intra_noinline(
                                use_rec ? p.d_recon_y_origin : p.d_src_y,
                                use_rec ? p.recon_y_stride : p.src_y_stride,
                                sm.pred, bs_y, p.aligned_y_w, p.aligned_y_h,
                                mb_to_right_edge, mb_to_bottom_edge,
                                (mi_row > 0) || (r4 > 0), (mi_col > tile_col_start) || (c4 > 0),
                                (c4 + step_y < max_bw_y), x0, y0, tx_size, m);
                        }
                        __syncthreads();
                        for (int idx = tid; idx < n_y; idx += 64) {
                            const int y = idx / bs_y, x = idx % bs_y;
                            const int d = int(p.d_src_y[(y0 + y) * p.src_y_stride + (x0 + x)]) - int(sm.pred[idx]);
                            sad += uint64_t(d < 0 ? -d : d);
                        }
                        __syncthreads();
                    }
                }
                sad = dev_cta_sum_u64(tid, sad, sm.red64);
                const uint64_t bias = (m == VP9_DC_PRED) ? 0u : ((m == hint) ? 16u : 32u);
                if (sad + bias < best_y_score) {
                    best_y_score = sad + bias;
                    best_y_mode = m;
                }
            }

            const uint8_t y_tx_type = (tx_size < VP9_TX_32X32) ? kIntraModeToTxTypeDev[best_y_mode] : VP9_DCT_DCT;
            for (int r4 = 0; r4 < max_bh_y; r4 += step_y) {
                for (int c4 = 0; c4 < max_bw_y; c4 += step_y) {
                    const int x0 = mi_col * 8 + c4 * 4, y0 = mi_row * 8 + r4 * 4;
                    uint8_t* dst = p.d_recon_y_origin + y0 * p.recon_y_stride + x0;
                    if (tid == 0) {
                        dev_predict_intra_noinline(
                            p.d_recon_y_origin, p.recon_y_stride, dst, p.recon_y_stride,
                            p.aligned_y_w, p.aligned_y_h, mb_to_right_edge, mb_to_bottom_edge,
                            (mi_row > 0) || (r4 > 0), (mi_col > tile_col_start) || (c4 > 0),
                            (c4 + step_y < max_bw_y), x0, y0, tx_size, best_y_mode);
                    }
                    __syncthreads();
                    const uint32_t m = morton2d_u16(((mi_row & 7) << 1) + r4, ((mi_col & 7) << 1) + c4);
                    if (dev_tx_quant_iht_cta64(
                            tid, sm,
                            p.d_src_y + y0 * p.src_y_stride + x0, p.src_y_stride,
                            nullptr, 0, false, dst, p.recon_y_stride,
                            p.d_qcoeff_y, 4096u, size_t(m) * 16u, p.d_active_sb_count,
                            &p.d_eob_y[size_t(sb_idx) * 256u + size_t(m)],
                            tx_size, y_tx_type, y_dc_deq, y_ac_deq, y_dc_rnd, y_ac_rnd)) {
                        block_has_nz = true;
                    }
                }
            }

            const uint8_t uv_cands[4] = {VP9_DC_PRED, VP9_V_PRED, VP9_H_PRED, VP9_TM_PRED};
            uint8_t best_uv_mode = VP9_DC_PRED;
            uint64_t best_uv_score = ~uint64_t(0);
            for (int ci = 0; ci < 4; ++ci) {
                const uint8_t cm = uv_cands[ci];
                uint64_t sad = 0;
                for (int r4 = 0; r4 < max_bh_uv; r4 += step_uv) {
                    for (int c4 = 0; c4 < max_bw_uv; c4 += step_uv) {
                        const int x0 = mi_col * 4 + c4 * 4, y0 = mi_row * 4 + r4 * 4;
                        const bool use_rec = (r4 == 0 && c4 == 0);
                        const bool up_av = (mi_row > 0) || (r4 > 0);
                        const bool lf_av = (mi_col > tile_col_start) || (c4 > 0);
                        const bool rt_av = (c4 + step_uv < max_bw_uv);
                        for (int pl = 0; pl < 2; ++pl) {
                            const uint8_t* src_uv = (pl == 0) ? p.d_src_u : p.d_src_v;
                            const uint8_t* rec_uv = (pl == 0) ? p.d_recon_u_origin : p.d_recon_v_origin;
                            if (tid == 0) {
                                dev_predict_intra_noinline(
                                    use_rec ? rec_uv : src_uv,
                                    use_rec ? p.recon_uv_stride : p.src_uv_stride,
                                    sm.pred, bs_uv, p.aligned_uv_w, p.aligned_uv_h,
                                    mb_to_right_edge, mb_to_bottom_edge, up_av, lf_av, rt_av, x0, y0, uv_tx_size, cm);
                            }
                            __syncthreads();
                            for (int idx = tid; idx < n_uv; idx += 64) {
                                const int y = idx / bs_uv, x = idx % bs_uv;
                                const int d = int(src_uv[(y0 + y) * p.src_uv_stride + (x0 + x)]) - int(sm.pred[idx]);
                                sad += uint64_t(d < 0 ? -d : d);
                            }
                            __syncthreads();
                        }
                    }
                }
                sad = dev_cta_sum_u64(tid, sad, sm.red64);
                const uint64_t bias = (cm == VP9_DC_PRED) ? 0u : 12u;
                if (sad + bias < best_uv_score) {
                    best_uv_score = sad + bias;
                    best_uv_mode = cm;
                }
            }

            for (int pl = 0; pl < 2; ++pl) {
                const uint8_t* src_uv = (pl == 0) ? p.d_src_u : p.d_src_v;
                uint8_t* rec_uv       = (pl == 0) ? p.d_recon_u_origin : p.d_recon_v_origin;
                int16_t* qc_uv_base   = (pl == 0) ? p.d_qcoeff_u : p.d_qcoeff_v;
                uint16_t* eob_uv_base = (pl == 0) ? p.d_eob_u : p.d_eob_v;
                for (int r4 = 0; r4 < max_bh_uv; r4 += step_uv) {
                    for (int c4 = 0; c4 < max_bw_uv; c4 += step_uv) {
                        const int x0 = mi_col * 4 + c4 * 4, y0 = mi_row * 4 + r4 * 4;
                        uint8_t* dst = rec_uv + y0 * p.recon_uv_stride + x0;
                        if (tid == 0) {
                            dev_predict_intra_noinline(
                                rec_uv, p.recon_uv_stride, dst, p.recon_uv_stride,
                                p.aligned_uv_w, p.aligned_uv_h, mb_to_right_edge, mb_to_bottom_edge,
                                (mi_row > 0) || (r4 > 0), (mi_col > tile_col_start) || (c4 > 0),
                                (c4 + step_uv < max_bw_uv), x0, y0, uv_tx_size, best_uv_mode);
                        }
                        __syncthreads();
                        const uint32_t m_uv = morton2d_u16((mi_row & 7) + r4, (mi_col & 7) + c4);
                        if (dev_tx_quant_iht_cta64(
                                tid, sm,
                                src_uv + y0 * p.src_uv_stride + x0, p.src_uv_stride,
                                nullptr, 0, false, dst, p.recon_uv_stride,
                                qc_uv_base, 1024u, size_t(m_uv) * 16u, p.d_active_sb_count,
                                &eob_uv_base[size_t(sb_idx) * 64u + size_t(m_uv)],
                                uv_tx_size, VP9_DCT_DCT, uv_dc_deq, uv_ac_deq, uv_dc_rnd, uv_ac_rnd)) {
                            block_has_nz = true;
                        }
                    }
                }
            }
            out_mode = best_y_mode;
            out_uv_mode = best_uv_mode;
          }
        }

        const int x_mis = min(bw_mi, p.mi_cols - mi_col);
        const int y_mis = min(bh_mi, p.mi_rows - mi_row);
        const uint8_t skip_flag = block_has_nz ? 0 : 1;
        const int total_cells = y_mis * x_mis;
        for (int idx = tid; idx < total_cells; idx += 64) {
            const int dr = idx / x_mis, dc = idx % x_mis;
            GpuEncodedMiCell cell{};
            cell.bsize = bsize;
            cell.is_block_head = (dr == 0 && dc == 0) ? 1 : 0;
            cell.segment_id = seg_id;
            cell.skip = skip_flag;
            cell.tx_size = tx_size;
            cell.mode = out_mode;
            cell.uv_mode = out_uv_mode;
            cell.ref_frame0 = leaf.ref_frame0;
            cell.interp_filter = (leaf.ref_frame0 > 0) ? leaf.interp_filter : 3;
            cell.mv_row_q3 = (leaf.ref_frame0 > 0) ? eff_mv_r_q3 : 0;
            cell.mv_col_q3 = (leaf.ref_frame0 > 0) ? eff_mv_c_q3 : 0;
            p.d_mi_grid[(mi_row + dr) * p.mi_cols + (mi_col + dc)] = cell;
        }
        __syncthreads();
    }

    if (tid == 0) {
        p.d_sb_compact_idx[sb_idx] = sm.sb_compact_slot;
    }
}

__global__ void kernel_parallel_inter_sb_recon(EncoderFrameParams p)
{
    __shared__ SharedSbWorkspace sm;
    const int sb_idx = blockIdx.x;
    if (sb_idx < p.sb_rows * p.sb_cols) {
        dev_reconstruct_sb_cta64<true>(p, sb_idx, sm);
    }
}

__global__ void kernel_wavefront_cta_sb_recon(EncoderFrameParams p, int wave_idx)
{
    __shared__ SharedSbWorkspace sm;
    const int task_id = blockIdx.x;
    const int num_tiles = 1 << p.log2_tile_cols;
    if (task_id >= num_tiles * p.sb_rows) return;

    const int tc = task_id / p.sb_rows;
    const int sb_r = task_id % p.sb_rows;
    const int tile_sb_start = (tc * p.sb_cols) >> p.log2_tile_cols;
    const int tile_sb_end   = ((tc + 1) * p.sb_cols) >> p.log2_tile_cols;
    const int local_sb_c = wave_idx - 2 * sb_r;
    if (local_sb_c < 0 || local_sb_c >= (tile_sb_end - tile_sb_start)) return;

    const int sb_c = tile_sb_start + local_sb_c;
    const int sb_idx = sb_r * p.sb_cols + sb_c;
    dev_reconstruct_sb_cta64<false>(p, sb_idx, sm);
}

} // namespace

namespace {

constexpr int16_t kHostVp9DcQlookup[256] = {
    4,    8,    8,    9,    10,  11,  12,  12,  13,  14,  15,   16,   17,   18,
    19,   19,   20,   21,   22,  23,  24,  25,  26,  26,  27,   28,   29,   30,
    31,   32,   32,   33,   34,  35,  36,  37,  38,  38,  39,   40,   41,   42,
    43,   43,   44,   45,   46,  47,  48,  48,  49,  50,  51,   52,   53,   53,
    54,   55,   56,   57,   57,  58,  59,  60,  61,  62,  62,   63,   64,   65,
    66,   66,   67,   68,   69,  70,  70,  71,  72,  73,  74,   74,   75,   76,
    77,   78,   78,   79,   80,  81,  81,  82,  83,  84,  85,   85,   87,   88,
    90,   92,   93,   95,   96,  98,  99,  101, 102, 104, 105,  107,  108,  110,
    111,  113,  114,  116,  117, 118, 120, 121, 123, 125, 127,  129,  131,  134,
    136,  138,  140,  142,  144, 146, 148, 150, 152, 154, 156,  158,  161,  164,
    166,  169,  172,  174,  177, 180, 182, 185, 187, 190, 192,  195,  199,  202,
    205,  208,  211,  214,  217, 220, 223, 226, 230, 233, 237,  240,  243,  247,
    250,  253,  257,  261,  265, 269, 272, 276, 280, 284, 288,  292,  296,  300,
    304,  309,  313,  317,  322, 326, 330, 335, 340, 344, 349,  354,  359,  364,
    369,  374,  379,  384,  389, 395, 400, 406, 411, 417, 423,  429,  435,  441,
    447,  454,  461,  467,  475, 482, 489, 497, 505, 513, 522,  530,  539,  549,
    559,  569,  579,  590,  602, 614, 626, 640, 654, 668, 684,  700,  717,  736,
    755,  775,  796,  819,  843, 869, 896, 925, 955, 988, 1022, 1058, 1098, 1139,
    1184, 1232, 1282, 1336
};

constexpr int16_t kHostVp9AcQlookup[256] = {
    4,    8,    9,    10,   11,   12,   13,   14,   15,   16,   17,   18,   19,
    20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,   31,   32,
    33,   34,   35,   36,   37,   38,   39,   40,   41,   42,   43,   44,   45,
    46,   47,   48,   49,   50,   51,   52,   53,   54,   55,   56,   57,   58,
    59,   60,   61,   62,   63,   64,   65,   66,   67,   68,   69,   70,   71,
    72,   73,   74,   75,   76,   77,   78,   79,   80,   81,   82,   83,   84,
    85,   86,   87,   88,   89,   90,   91,   92,   93,   94,   95,   96,   97,
    98,   99,   100,  101,  102,  104,  106,  108,  110,  112,  114,  116,  118,
    120,  122,  124,  126,  128,  130,  132,  134,  136,  138,  140,  142,  144,
    146,  148,  150,  152,  155,  158,  161,  164,  167,  170,  173,  176,  179,
    182,  185,  188,  191,  194,  197,  200,  203,  207,  211,  215,  219,  223,
    227,  231,  235,  239,  243,  247,  251,  255,  260,  265,  270,  275,  280,
    285,  290,  295,  300,  305,  311,  317,  323,  329,  335,  341,  347,  353,
    359,  366,  373,  380,  387,  394,  401,  408,  416,  424,  432,  440,  448,
    456,  465,  474,  483,  492,  501,  510,  520,  530,  540,  550,  560,  571,
    582,  593,  604,  615,  627,  639,  651,  663,  676,  689,  702,  715,  729,
    743,  757,  771,  786,  801,  816,  832,  848,  864,  881,  898,  915,  933,
    951,  969,  988,  1007, 1026, 1046, 1066, 1087, 1108, 1129, 1151, 1173, 1196,
    1219, 1243, 1267, 1292, 1317, 1343, 1369, 1396, 1423, 1451, 1479, 1508, 1537,
    1567, 1597, 1628, 1660, 1692, 1725, 1759, 1793, 1828
};

} // namespace

struct GpuVp9EncoderEngine::Impl {
    int device_id = 0;
    int width = 0;
    int height = 0;
    int uv_crop_w = 0;
    int uv_crop_h = 0;
    int mi_cols = 0;
    int mi_rows = 0;
    int sb_cols = 0;
    int sb_rows = 0;
    int aligned_y_w = 0;
    int aligned_y_h = 0;
    int aligned_uv_w = 0;
    int aligned_uv_h = 0;
    int src_y_stride = 0;
    int src_y_pad_h = 0;
    int src_uv_stride = 0;
    int src_uv_pad_h = 0;
    int recon_y_stride = 0;
    int recon_y_total_h = 0;
    int recon_uv_stride = 0;
    int recon_uv_total_h = 0;
    int dpb_y_stride = 0;
    int dpb_y_total_h = 0;
    int dpb_uv_stride = 0;
    int dpb_uv_total_h = 0;
    int log2_tile_cols = 0;

    cudaStream_t stream = nullptr;
    DiscoveredTranscodeModel host_model{};
    DiscoveredTranscodeModel* d_model_ = nullptr;

    uint8_t* d_dpb_y[8] = {};
    uint8_t* d_dpb_u[8] = {};
    uint8_t* d_dpb_v[8] = {};

    uint8_t* d_src_y = nullptr;
    uint8_t* d_src_u = nullptr;
    uint8_t* d_src_v = nullptr;

    uint8_t* d_recon_y = nullptr;
    uint8_t* d_recon_u = nullptr;
    uint8_t* d_recon_v = nullptr;

    SuperblockExtractedFeatures* d_sb_feats = nullptr;
    SubBlock4x4Meta* d_blocks_4x4 = nullptr;
    size_t d_blocks_4x4_cap = 0;
    int8_t* d_b4_ref_dist_l0 = nullptr;
    int8_t* d_b4_ref_dist_l1 = nullptr;
    size_t d_b4_dist_cap = 0;
    uint8_t* d_seg_map = nullptr;

    SbLeafDesc* d_sb_leaves = nullptr;
    uint8_t* d_sb_leaf_counts = nullptr;
    int* d_frame_has_intra = nullptr;
    int* h_frame_has_intra = nullptr;
    uint8_t* d_sb_has_mv_ge64 = nullptr;
    uint8_t* d_prev_sb_has_mv_ge64 = nullptr;
    int* d_active_sb_count = nullptr;
    int* h_active_sb_count = nullptr;
    int32_t* d_sb_compact_idx = nullptr;
    int32_t* h_sb_compact_idx = nullptr;

    GpuEncodedMiCell* d_mi_grid = nullptr;
    int16_t* d_qcoeff_y = nullptr;
    int16_t* d_qcoeff_u = nullptr;
    int16_t* d_qcoeff_v = nullptr;
    uint16_t* d_eob_y = nullptr;
    uint16_t* d_eob_u = nullptr;
    uint16_t* d_eob_v = nullptr;

    GpuEncodedMiCell* h_mi_grid = nullptr;
    int16_t* h_qcoeff_y = nullptr;
    int16_t* h_qcoeff_u = nullptr;
    int16_t* h_qcoeff_v = nullptr;
    uint16_t* h_eob_y = nullptr;
    uint16_t* h_eob_u = nullptr;
    uint16_t* h_eob_v = nullptr;

    bool dpb_slot_valid[8] = {};
    int dpb_pts_idx[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int dpb_poc[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
};

GpuVp9EncoderEngine::GpuVp9EncoderEngine(
    int device_id, int width, int height, const DiscoveredTranscodeModel& model)
    : impl_(new Impl())
{
    HCDT_CUDA_CHECK(cudaSetDevice(device_id));
    impl_->device_id = device_id;
    impl_->width = width;
    impl_->height = height;
    impl_->uv_crop_w = (width + 1) >> 1;
    impl_->uv_crop_h = (height + 1) >> 1;
    impl_->mi_cols = (width + 7) >> 3;
    impl_->mi_rows = (height + 7) >> 3;
    impl_->sb_cols = (impl_->mi_cols + 7) >> 3;
    impl_->sb_rows = (impl_->mi_rows + 7) >> 3;
    impl_->aligned_y_w = impl_->mi_cols * 8;
    impl_->aligned_y_h = impl_->mi_rows * 8;
    impl_->aligned_uv_w = impl_->mi_cols * 4;
    impl_->aligned_uv_h = impl_->mi_rows * 4;
    impl_->src_y_stride = impl_->sb_cols * 64;
    impl_->src_y_pad_h = impl_->sb_rows * 64;
    impl_->src_uv_stride = impl_->sb_cols * 32;
    impl_->src_uv_pad_h = impl_->sb_rows * 32;
    impl_->recon_y_stride = impl_->aligned_y_w + 2 * kReconPad;
    impl_->recon_y_total_h = impl_->aligned_y_h + 2 * kReconPad;
    impl_->recon_uv_stride = impl_->aligned_uv_w + 2 * kReconPad;
    impl_->recon_uv_total_h = impl_->aligned_uv_h + 2 * kReconPad;
    impl_->dpb_y_stride = impl_->aligned_y_w + 2 * kYBorder;
    impl_->dpb_y_total_h = impl_->aligned_y_h + 2 * kYBorder;
    impl_->dpb_uv_stride = impl_->aligned_uv_w + 2 * kUvBorder;
    impl_->dpb_uv_total_h = impl_->aligned_uv_h + 2 * kUvBorder;
    impl_->log2_tile_cols = choose_vp9_log2_tile_cols(impl_->mi_cols);

    HCDT_CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_model_, sizeof(DiscoveredTranscodeModel)));

    const size_t dpb_y_bytes = size_t(impl_->dpb_y_stride) * size_t(impl_->dpb_y_total_h);
    const size_t dpb_uv_bytes = size_t(impl_->dpb_uv_stride) * size_t(impl_->dpb_uv_total_h);
    for (int s = 0; s < 8; ++s) {
        HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_dpb_y[s], dpb_y_bytes));
        HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_dpb_u[s], dpb_uv_bytes));
        HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_dpb_v[s], dpb_uv_bytes));
    }

    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_src_y, size_t(impl_->src_y_stride) * size_t(impl_->src_y_pad_h)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_src_u, size_t(impl_->src_uv_stride) * size_t(impl_->src_uv_pad_h)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_src_v, size_t(impl_->src_uv_stride) * size_t(impl_->src_uv_pad_h)));

    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_recon_y, size_t(impl_->recon_y_stride) * impl_->recon_y_total_h));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_recon_u, size_t(impl_->recon_uv_stride) * impl_->recon_uv_total_h));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_recon_v, size_t(impl_->recon_uv_stride) * impl_->recon_uv_total_h));

    const size_t num_sbs = size_t(impl_->sb_rows) * size_t(impl_->sb_cols);
    const size_t num_mis = size_t(impl_->mi_rows) * size_t(impl_->mi_cols);
    impl_->d_blocks_4x4_cap = num_sbs * 256u;
    impl_->d_b4_dist_cap = num_sbs * 256u;
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_sb_feats, num_sbs * sizeof(SuperblockExtractedFeatures)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_blocks_4x4, impl_->d_blocks_4x4_cap * sizeof(SubBlock4x4Meta)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_b4_ref_dist_l0, impl_->d_b4_dist_cap * sizeof(int8_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_b4_ref_dist_l1, impl_->d_b4_dist_cap * sizeof(int8_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_seg_map, num_mis));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_sb_leaves, num_sbs * kMaxLeavesPerSb * sizeof(SbLeafDesc)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_sb_leaf_counts, num_sbs));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_frame_has_intra, sizeof(int)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_frame_has_intra, sizeof(int)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_sb_has_mv_ge64, num_sbs));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_prev_sb_has_mv_ge64, num_sbs));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_active_sb_count, sizeof(int)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_active_sb_count, sizeof(int)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_sb_compact_idx, num_sbs * sizeof(int32_t)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_sb_compact_idx, num_sbs * sizeof(int32_t)));

    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_mi_grid, num_mis * sizeof(GpuEncodedMiCell)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_qcoeff_y, num_sbs * 4096u * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_qcoeff_u, num_sbs * 1024u * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_qcoeff_v, num_sbs * 1024u * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_eob_y, num_sbs * 256u * sizeof(uint16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_eob_u, num_sbs * 64u * sizeof(uint16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_eob_v, num_sbs * 64u * sizeof(uint16_t)));

    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_mi_grid, num_mis * sizeof(GpuEncodedMiCell)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_qcoeff_y, num_sbs * 4096u * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_qcoeff_u, num_sbs * 1024u * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_qcoeff_v, num_sbs * 1024u * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_eob_y, num_sbs * 256u * sizeof(uint16_t)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_eob_u, num_sbs * 64u * sizeof(uint16_t)));
    HCDT_CUDA_CHECK(cudaMallocHost(&impl_->h_eob_v, num_sbs * 64u * sizeof(uint16_t)));

    update_model(model);
    reset_dpb();
}

GpuVp9EncoderEngine::~GpuVp9EncoderEngine()
{
    if (!impl_) return;
    try {
        HCDT_CUDA_CHECK(cudaSetDevice(impl_->device_id));
    } catch (...) {
    }
    if (impl_->stream) cudaStreamSynchronize(impl_->stream);
    for (int s = 0; s < 8; ++s) {
        cudaFree(impl_->d_dpb_y[s]);
        cudaFree(impl_->d_dpb_u[s]);
        cudaFree(impl_->d_dpb_v[s]);
    }
    cudaFree(impl_->d_model_);
    cudaFree(impl_->d_src_y);
    cudaFree(impl_->d_src_u);
    cudaFree(impl_->d_src_v);
    cudaFree(impl_->d_recon_y);
    cudaFree(impl_->d_recon_u);
    cudaFree(impl_->d_recon_v);
    cudaFree(impl_->d_sb_feats);
    cudaFree(impl_->d_blocks_4x4);
    cudaFree(impl_->d_b4_ref_dist_l0);
    cudaFree(impl_->d_b4_ref_dist_l1);
    cudaFree(impl_->d_seg_map);
    cudaFree(impl_->d_sb_leaves);
    cudaFree(impl_->d_sb_leaf_counts);
    cudaFree(impl_->d_frame_has_intra);
    cudaFreeHost(impl_->h_frame_has_intra);
    cudaFree(impl_->d_sb_has_mv_ge64);
    cudaFree(impl_->d_prev_sb_has_mv_ge64);
    cudaFree(impl_->d_active_sb_count);
    cudaFreeHost(impl_->h_active_sb_count);
    cudaFree(impl_->d_sb_compact_idx);
    cudaFreeHost(impl_->h_sb_compact_idx);
    cudaFree(impl_->d_mi_grid);
    cudaFree(impl_->d_qcoeff_y);
    cudaFree(impl_->d_qcoeff_u);
    cudaFree(impl_->d_qcoeff_v);
    cudaFree(impl_->d_eob_y);
    cudaFree(impl_->d_eob_u);
    cudaFree(impl_->d_eob_v);
    cudaFreeHost(impl_->h_mi_grid);
    cudaFreeHost(impl_->h_qcoeff_y);
    cudaFreeHost(impl_->h_qcoeff_u);
    cudaFreeHost(impl_->h_qcoeff_v);
    cudaFreeHost(impl_->h_eob_y);
    cudaFreeHost(impl_->h_eob_u);
    cudaFreeHost(impl_->h_eob_v);
    if (impl_->stream) cudaStreamDestroy(impl_->stream);
    delete impl_;
    impl_ = nullptr;
}

void GpuVp9EncoderEngine::update_model(const DiscoveredTranscodeModel& model)
{
    HCDT_CUDA_CHECK(cudaSetDevice(impl_->device_id));
    impl_->host_model = model;
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_model_, &impl_->host_model, sizeof(DiscoveredTranscodeModel),
        cudaMemcpyHostToDevice, impl_->stream));
    HCDT_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void GpuVp9EncoderEngine::reset_dpb()
{
    HCDT_CUDA_CHECK(cudaSetDevice(impl_->device_id));
    const size_t dpb_y_bytes = size_t(impl_->dpb_y_stride) * size_t(impl_->dpb_y_total_h);
    const size_t dpb_uv_bytes = size_t(impl_->dpb_uv_stride) * size_t(impl_->dpb_uv_total_h);
    for (int s = 0; s < 8; ++s) {
        HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_dpb_y[s], 128, dpb_y_bytes, impl_->stream));
        HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_dpb_u[s], 128, dpb_uv_bytes, impl_->stream));
        HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_dpb_v[s], 128, dpb_uv_bytes, impl_->stream));
        impl_->dpb_slot_valid[s] = false;
        impl_->dpb_pts_idx[s] = -1;
        impl_->dpb_poc[s] = -1;
    }
    const size_t recon_y_bytes = size_t(impl_->recon_y_stride) * size_t(impl_->recon_y_total_h);
    const size_t recon_uv_bytes = size_t(impl_->recon_uv_stride) * size_t(impl_->recon_uv_total_h);
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_recon_y, 128, recon_y_bytes, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_recon_u, 128, recon_uv_bytes, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_recon_v, 128, recon_uv_bytes, impl_->stream));
    const size_t num_sbs = size_t(impl_->sb_rows) * size_t(impl_->sb_cols);
    if (impl_->d_prev_sb_has_mv_ge64 && num_sbs > 0) {
        HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_prev_sb_has_mv_ge64, 0, num_sbs, impl_->stream));
    }
}

void GpuVp9EncoderEngine::encode_frame_on_gpu(
    const FrameCompressedIR& src_frame,
    const ScheduledVp9Cmd& sched,
    const FrameQuantSegmentation& seg,
    EncodedVp9FrameData& out_encoded,
    std::vector<uint8_t>* debug_recon_y,
    std::vector<uint8_t>* debug_recon_u,
    std::vector<uint8_t>* debug_recon_v)
{
    HCDT_CUDA_CHECK(cudaSetDevice(impl_->device_id));

    out_encoded.width = impl_->width;
    out_encoded.height = impl_->height;
    out_encoded.mi_cols = impl_->mi_cols;
    out_encoded.mi_rows = impl_->mi_rows;
    out_encoded.sb_cols = impl_->sb_cols;
    out_encoded.sb_rows = impl_->sb_rows;
    out_encoded.sched = sched;
    out_encoded.loop_filter_level = 0;
    out_encoded.loop_filter_sharpness = 0;
    out_encoded.allow_high_precision_mv = false;

    if (sched.role == Vp9FrameRole::ShowExistingAltRef) {
        out_encoded.seg = seg;
        const int slot = sched.show_existing_idx & 7;
        if (debug_recon_y) {
            debug_recon_y->resize(size_t(impl_->width) * size_t(impl_->height));
            const uint8_t* src_ptr = impl_->d_dpb_y[slot] + kYBorder * impl_->dpb_y_stride + kYBorder;
            HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
                debug_recon_y->data(), impl_->width, src_ptr, impl_->dpb_y_stride,
                impl_->width, impl_->height, cudaMemcpyDeviceToHost, impl_->stream));
        }
        if (debug_recon_u) {
            debug_recon_u->resize(size_t(impl_->uv_crop_w) * size_t(impl_->uv_crop_h));
            const uint8_t* src_ptr = impl_->d_dpb_u[slot] + kUvBorder * impl_->dpb_uv_stride + kUvBorder;
            HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
                debug_recon_u->data(), impl_->uv_crop_w, src_ptr, impl_->dpb_uv_stride,
                impl_->uv_crop_w, impl_->uv_crop_h, cudaMemcpyDeviceToHost, impl_->stream));
        }
        if (debug_recon_v) {
            debug_recon_v->resize(size_t(impl_->uv_crop_w) * size_t(impl_->uv_crop_h));
            const uint8_t* src_ptr = impl_->d_dpb_v[slot] + kUvBorder * impl_->dpb_uv_stride + kUvBorder;
            HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
                debug_recon_v->data(), impl_->uv_crop_w, src_ptr, impl_->dpb_uv_stride,
                impl_->uv_crop_w, impl_->uv_crop_h, cudaMemcpyDeviceToHost, impl_->stream));
        }
        if (debug_recon_y || debug_recon_u || debug_recon_v) {
            HCDT_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        }
        return;
    }

    out_encoded.seg = seg;
    if (out_encoded.seg.base_qindex <= 0 &&
        out_encoded.seg.y_dc_delta_q == 0 &&
        out_encoded.seg.uv_dc_delta_q == 0 &&
        out_encoded.seg.uv_ac_delta_q == 0) {
        out_encoded.seg.base_qindex = 1;
    } else {
        out_encoded.seg.base_qindex = std::clamp(out_encoded.seg.base_qindex, 1, 255);
    }
    for (int s = 0; s < 8; ++s) {
        if (out_encoded.seg.enabled) {
            const int q = std::clamp(
                out_encoded.seg.base_qindex + static_cast<int>(out_encoded.seg.seg_qindex_delta[s]), 1, 255);
            out_encoded.seg.seg_abs_qindex[s] = static_cast<uint8_t>(q);
            out_encoded.seg.seg_qindex_delta[s] = static_cast<int16_t>(q - out_encoded.seg.base_qindex);
        } else {
            out_encoded.seg.seg_abs_qindex[s] = static_cast<uint8_t>(out_encoded.seg.base_qindex);
            out_encoded.seg.seg_qindex_delta[s] = 0;
        }
    }

    const bool is_keyframe = (sched.role == Vp9FrameRole::KeyFrame);
    const bool allow_hp_mv = false;
    out_encoded.allow_high_precision_mv = allow_hp_mv;

    const size_t num_sbs = size_t(impl_->sb_rows) * size_t(impl_->sb_cols);
    const size_t num_mis = size_t(impl_->mi_rows) * size_t(impl_->mi_cols);

    if (!src_frame.blocks_4x4.empty()) {
        if (src_frame.blocks_4x4.size() > impl_->d_blocks_4x4_cap) {
            cudaFree(impl_->d_blocks_4x4);
            impl_->d_blocks_4x4_cap = src_frame.blocks_4x4.size();
            HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_blocks_4x4, impl_->d_blocks_4x4_cap * sizeof(SubBlock4x4Meta)));
        }
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_blocks_4x4, src_frame.blocks_4x4.data(),
            src_frame.blocks_4x4.size() * sizeof(SubBlock4x4Meta),
            cudaMemcpyHostToDevice, impl_->stream));
    }

    const size_t need_dist_cap = std::max(src_frame.b4_ref_dist_l0.size(), src_frame.b4_ref_dist_l1.size());
    if (need_dist_cap > impl_->d_b4_dist_cap) {
        cudaFree(impl_->d_b4_ref_dist_l0);
        cudaFree(impl_->d_b4_ref_dist_l1);
        impl_->d_b4_dist_cap = need_dist_cap;
        HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_b4_ref_dist_l0, impl_->d_b4_dist_cap * sizeof(int8_t)));
        HCDT_CUDA_CHECK(cudaMalloc(&impl_->d_b4_ref_dist_l1, impl_->d_b4_dist_cap * sizeof(int8_t)));
    }
    if (!src_frame.b4_ref_dist_l0.empty()) {
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_b4_ref_dist_l0, src_frame.b4_ref_dist_l0.data(),
            src_frame.b4_ref_dist_l0.size() * sizeof(int8_t),
            cudaMemcpyHostToDevice, impl_->stream));
    }
    if (!src_frame.b4_ref_dist_l1.empty()) {
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_b4_ref_dist_l1, src_frame.b4_ref_dist_l1.data(),
            src_frame.b4_ref_dist_l1.size() * sizeof(int8_t),
            cudaMemcpyHostToDevice, impl_->stream));
    }

    if (out_encoded.seg.enabled && !out_encoded.seg.mi_segment_ids.empty()) {
        const int seg_stride = (out_encoded.seg.mi_segment_ids.size() ==
            size_t(impl_->sb_rows) * 8u * size_t(impl_->sb_cols) * 8u)
            ? (impl_->sb_cols * 8)
            : impl_->mi_cols;
        HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
            impl_->d_seg_map, impl_->mi_cols,
            out_encoded.seg.mi_segment_ids.data(), seg_stride,
            impl_->mi_cols, impl_->mi_rows, cudaMemcpyHostToDevice, impl_->stream));
    } else {
        HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_seg_map, 0, num_mis, impl_->stream));
    }

    const int src_y_pitch = (src_frame.y_stride > 0) ? src_frame.y_stride : impl_->width;
    const int src_uv_pitch = (src_frame.uv_stride > 0) ? src_frame.uv_stride : impl_->uv_crop_w;
    HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
        impl_->d_src_y, impl_->src_y_stride, src_frame.y_plane.data(), src_y_pitch,
        impl_->width, impl_->height, cudaMemcpyHostToDevice, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
        impl_->d_src_u, impl_->src_uv_stride, src_frame.u_plane.data(), src_uv_pitch,
        impl_->uv_crop_w, impl_->uv_crop_h, cudaMemcpyHostToDevice, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
        impl_->d_src_v, impl_->src_uv_stride, src_frame.v_plane.data(), src_uv_pitch,
        impl_->uv_crop_w, impl_->uv_crop_h, cudaMemcpyHostToDevice, impl_->stream));

    dim3 blk16(16, 16);
    if (impl_->width < impl_->src_y_stride || impl_->height < impl_->src_y_pad_h) {
        dim3 grd_y((impl_->src_y_stride + 15) / 16, (impl_->src_y_pad_h + 15) / 16);
        kernel_replicate_src_edges<<<grd_y, blk16, 0, impl_->stream>>>(
            impl_->d_src_y, impl_->src_y_stride, impl_->width, impl_->height,
            impl_->src_y_stride, impl_->src_y_pad_h);
    }
    if (impl_->uv_crop_w < impl_->src_uv_stride || impl_->uv_crop_h < impl_->src_uv_pad_h) {
        dim3 grd_uv((impl_->src_uv_stride + 15) / 16, (impl_->src_uv_pad_h + 15) / 16);
        kernel_replicate_src_edges<<<grd_uv, blk16, 0, impl_->stream>>>(
            impl_->d_src_u, impl_->src_uv_stride, impl_->uv_crop_w, impl_->uv_crop_h,
            impl_->src_uv_stride, impl_->src_uv_pad_h);
        kernel_replicate_src_edges<<<grd_uv, blk16, 0, impl_->stream>>>(
            impl_->d_src_v, impl_->src_uv_stride, impl_->uv_crop_w, impl_->uv_crop_h,
            impl_->src_uv_stride, impl_->src_uv_pad_h);
    }

    const int lst_slot = sched.lst_fb_idx & 7;
    const int gld_slot = sched.gld_fb_idx & 7;
    const int alt_slot = sched.alt_fb_idx & 7;
    const int poc_per_pts = (src_frame.codec == SourceCodecKind::H264) ? 2 : 1;
    auto slot_dist = [&](int slot) -> int {
        if (is_keyframe || !impl_->dpb_slot_valid[slot] || impl_->dpb_pts_idx[slot] < 0) {
            return poc_per_pts;
        }
        int d = 0;
        const bool prefer_pts =
            (src_frame.codec == SourceCodecKind::VP9) ||
            (src_frame.codec == SourceCodecKind::VP8) ||
            (src_frame.codec == SourceCodecKind::AV1) ||
            (src_frame.poc == 0 && src_frame.pts_idx > 0) ||
            (impl_->dpb_poc[slot] == 0 && impl_->dpb_pts_idx[slot] > 0);
        if (prefer_pts) {
            d = (src_frame.pts_idx - impl_->dpb_pts_idx[slot]) * poc_per_pts;
        } else {
            d = src_frame.poc - impl_->dpb_poc[slot];
            if (d == 0) {
                d = (src_frame.pts_idx - impl_->dpb_pts_idx[slot]) * poc_per_pts;
            }
        }
        if (d == 0) d = poc_per_pts;
        return std::clamp(d, -254, 254);
    };
    const int lst_ref_dist = slot_dist(lst_slot);
    const int gld_ref_dist = slot_dist(gld_slot);
    const int alt_ref_dist = slot_dist(alt_slot);

    const uint8_t* d_feat_ref_y = (!is_keyframe && impl_->dpb_slot_valid[lst_slot])
        ? (impl_->d_dpb_y[lst_slot] + kYBorder * impl_->dpb_y_stride + kYBorder)
        : nullptr;
    const int b4_cols = (src_frame.b4_cols > 0) ? src_frame.b4_cols : (impl_->mi_cols * 2);
    const int b4_rows = (src_frame.b4_rows > 0) ? src_frame.b4_rows : (impl_->mi_rows * 2);
    gpu_extract_frame_sb_features_device(
        impl_->device_id, impl_->stream,
        impl_->d_src_y, impl_->src_y_stride,
        d_feat_ref_y, impl_->dpb_y_stride,
        impl_->width, impl_->height,
        b4_cols, b4_rows,
        impl_->sb_cols, impl_->sb_rows,
        out_encoded.seg.base_qindex,
        src_frame.blocks_4x4.empty() ? nullptr : impl_->d_blocks_4x4,
        impl_->d_sb_feats,
        src_frame.b4_ref_dist_l0.empty() ? nullptr : impl_->d_b4_ref_dist_l0,
        lst_ref_dist,
        poc_per_pts,
        static_cast<int>(src_frame.codec));

    // Zero only EOB metadata + atomic counters (d_qcoeff_{y,u,v} is lazily written per active SB!)
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_eob_y, 0, num_sbs * 256u * sizeof(uint16_t), impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_eob_u, 0, num_sbs * 64u * sizeof(uint16_t), impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_eob_v, 0, num_sbs * 64u * sizeof(uint16_t), impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_frame_has_intra, 0, sizeof(int), impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_active_sb_count, 0, sizeof(int), impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_sb_has_mv_ge64, 0, num_sbs, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_sb_compact_idx, 0xFF, num_sbs * sizeof(int32_t), impl_->stream));

    EncoderFrameParams p{};
    p.width = impl_->width;
    p.height = impl_->height;
    p.uv_crop_w = impl_->uv_crop_w;
    p.uv_crop_h = impl_->uv_crop_h;
    p.mi_cols = impl_->mi_cols;
    p.mi_rows = impl_->mi_rows;
    p.sb_cols = impl_->sb_cols;
    p.sb_rows = impl_->sb_rows;
    p.aligned_y_w = impl_->aligned_y_w;
    p.aligned_y_h = impl_->aligned_y_h;
    p.aligned_uv_w = impl_->aligned_uv_w;
    p.aligned_uv_h = impl_->aligned_uv_h;
    p.src_y_stride = impl_->src_y_stride;
    p.src_uv_stride = impl_->src_uv_stride;
    p.recon_y_stride = impl_->recon_y_stride;
    p.recon_uv_stride = impl_->recon_uv_stride;
    p.dpb_y_stride = impl_->dpb_y_stride;
    p.dpb_uv_stride = impl_->dpb_uv_stride;
    p.log2_tile_cols = impl_->log2_tile_cols;
    p.is_keyframe = is_keyframe ? 1 : 0;
    p.use_boosted_role = (impl_->host_model.version >= 3 &&
                          impl_->host_model.has_boosted_circuits != 0 &&
                          (sched.role == Vp9FrameRole::InvisibleAltRef ||
                           sched.role == Vp9FrameRole::GoldenRefresh)) ? 1 : 0;
    p.seg_enabled = out_encoded.seg.enabled ? 1 : 0;
    p.b4_cols = b4_cols;
    p.b4_rows = b4_rows;
    p.lst_fb_idx = lst_slot;
    p.gld_fb_idx = gld_slot;
    p.alt_fb_idx = alt_slot;
    p.lst_ref_dist = lst_ref_dist;
    p.gld_ref_dist = gld_ref_dist;
    p.alt_ref_dist = alt_ref_dist;
    p.allow_hp_mv = allow_hp_mv ? 1 : 0;
    p.rd_lambda_sse = static_cast<float>(compute_vp9_rd_lambda_bits(out_encoded.seg.base_qindex));

    for (int s = 0; s < 8; ++s) {
        const int q = out_encoded.seg.enabled
            ? std::clamp(out_encoded.seg.base_qindex + static_cast<int>(out_encoded.seg.seg_qindex_delta[s]), 0, 255)
            : out_encoded.seg.base_qindex;
        p.y_dequant[s][0] = kHostVp9DcQlookup[std::clamp(q + out_encoded.seg.y_dc_delta_q, 0, 255)];
        p.y_dequant[s][1] = kHostVp9AcQlookup[q];
        p.uv_dequant[s][0] = kHostVp9DcQlookup[std::clamp(q + out_encoded.seg.uv_dc_delta_q, 0, 255)];
        p.uv_dequant[s][1] = kHostVp9AcQlookup[std::clamp(q + out_encoded.seg.uv_ac_delta_q, 0, 255)];
    }

    p.d_model = impl_->d_model_;
    p.d_sb_feats = impl_->d_sb_feats;
    p.d_blocks_4x4 = src_frame.blocks_4x4.empty() ? nullptr : impl_->d_blocks_4x4;
    p.d_b4_ref_dist_l0 = src_frame.b4_ref_dist_l0.empty() ? nullptr : impl_->d_b4_ref_dist_l0;
    p.d_b4_ref_dist_l1 = src_frame.b4_ref_dist_l1.empty() ? nullptr : impl_->d_b4_ref_dist_l1;
    p.d_seg_map = impl_->d_seg_map;
    p.d_src_y = impl_->d_src_y;
    p.d_src_u = impl_->d_src_u;
    p.d_src_v = impl_->d_src_v;
    p.d_recon_y_origin = impl_->d_recon_y + kReconPad * impl_->recon_y_stride + kReconPad;
    p.d_recon_u_origin = impl_->d_recon_u + kReconPad * impl_->recon_uv_stride + kReconPad;
    p.d_recon_v_origin = impl_->d_recon_v + kReconPad * impl_->recon_uv_stride + kReconPad;
    for (int s = 0; s < 8; ++s) {
        p.d_dpb_y_origins[s] = impl_->d_dpb_y[s] + kYBorder * impl_->dpb_y_stride + kYBorder;
        p.d_dpb_u_origins[s] = impl_->d_dpb_u[s] + kUvBorder * impl_->dpb_uv_stride + kUvBorder;
        p.d_dpb_v_origins[s] = impl_->d_dpb_v[s] + kUvBorder * impl_->dpb_uv_stride + kUvBorder;
    }
    p.d_sb_leaves = impl_->d_sb_leaves;
    p.d_sb_leaf_counts = impl_->d_sb_leaf_counts;
    p.d_frame_has_intra = impl_->d_frame_has_intra;
    p.d_sb_has_mv_ge64 = impl_->d_sb_has_mv_ge64;
    p.d_prev_sb_has_mv_ge64 = impl_->d_prev_sb_has_mv_ge64;
    p.d_active_sb_count = impl_->d_active_sb_count;
    p.d_sb_compact_idx = impl_->d_sb_compact_idx;
    p.d_mi_grid = impl_->d_mi_grid;
    p.d_qcoeff_y = impl_->d_qcoeff_y;
    p.d_qcoeff_u = impl_->d_qcoeff_u;
    p.d_qcoeff_v = impl_->d_qcoeff_v;
    p.d_eob_y = impl_->d_eob_y;
    p.d_eob_u = impl_->d_eob_u;
    p.d_eob_v = impl_->d_eob_v;

    kernel_plan_sb_leaves<<<int((num_sbs + 63) / 64), 64, 0, impl_->stream>>>(p);

    bool use_parallel_inter = false;
    if (!is_keyframe) {
        kernel_inter_search_leaves<<<int(num_sbs), 64, 0, impl_->stream>>>(p);
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_frame_has_intra, impl_->d_frame_has_intra, sizeof(int),
            cudaMemcpyDeviceToHost, impl_->stream));
        HCDT_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        use_parallel_inter = (*impl_->h_frame_has_intra == 0);
    }

    if (use_parallel_inter) {
        kernel_parallel_inter_sb_recon<<<int(num_sbs), 64, 0, impl_->stream>>>(p);
    } else {
        const int num_tiles = 1 << impl_->log2_tile_cols;
        int max_tile_sb_w = 0;
        for (int tc = 0; tc < num_tiles; ++tc) {
            const int ts = (tc * impl_->sb_cols) >> impl_->log2_tile_cols;
            const int te = ((tc + 1) * impl_->sb_cols) >> impl_->log2_tile_cols;
            max_tile_sb_w = std::max(max_tile_sb_w, te - ts);
        }
        const int max_wave = 2 * (impl_->sb_rows - 1) + (max_tile_sb_w - 1);
        const int wave_tasks = num_tiles * impl_->sb_rows;
        for (int w = 0; w <= max_wave; ++w) {
            kernel_wavefront_cta_sb_recon<<<wave_tasks, 64, 0, impl_->stream>>>(p, w);
        }
    }

    // Update temporal prev_mvs >=64 flag in exact 1-to-1 lockstep with Vp9BitstreamPacker::pack_frame
    if (is_keyframe) {
        HCDT_CUDA_CHECK(cudaMemsetAsync(impl_->d_prev_sb_has_mv_ge64, 0, num_sbs, impl_->stream));
    } else {
        std::swap(impl_->d_prev_sb_has_mv_ge64, impl_->d_sb_has_mv_ge64);
    }

    const uint8_t refresh_mask = is_keyframe ? 0xFF : sched.refresh_frame_flags;
    if (refresh_mask != 0) {
        const int dpb_y_ext_w = kYBorder + impl_->width + kYBorder + (impl_->aligned_y_w - impl_->width);
        const int dpb_y_ext_h = kYBorder + impl_->height + kYBorder + (impl_->aligned_y_h - impl_->height);
        const int dpb_uv_ext_w = kUvBorder + impl_->uv_crop_w + kUvBorder + (impl_->aligned_uv_w - impl_->uv_crop_w);
        const int dpb_uv_ext_h = kUvBorder + impl_->uv_crop_h + kUvBorder + (impl_->aligned_uv_h - impl_->uv_crop_h);
        dim3 grd_dpb_y((dpb_y_ext_w + 15) / 16, (dpb_y_ext_h + 15) / 16);
        dim3 grd_dpb_uv((dpb_uv_ext_w + 15) / 16, (dpb_uv_ext_h + 15) / 16);
        for (int s = 0; s < 8; ++s) {
            if ((refresh_mask & (1u << s)) == 0) continue;
            kernel_extend_dpb_borders<<<grd_dpb_y, blk16, 0, impl_->stream>>>(
                p.d_recon_y_origin, impl_->recon_y_stride,
                impl_->d_dpb_y[s], impl_->dpb_y_stride,
                kYBorder, impl_->width, impl_->height, dpb_y_ext_w, dpb_y_ext_h);
            kernel_extend_dpb_borders<<<grd_dpb_uv, blk16, 0, impl_->stream>>>(
                p.d_recon_u_origin, impl_->recon_uv_stride,
                impl_->d_dpb_u[s], impl_->dpb_uv_stride,
                kUvBorder, impl_->uv_crop_w, impl_->uv_crop_h, dpb_uv_ext_w, dpb_uv_ext_h);
            kernel_extend_dpb_borders<<<grd_dpb_uv, blk16, 0, impl_->stream>>>(
                p.d_recon_v_origin, impl_->recon_uv_stride,
                impl_->d_dpb_v[s], impl_->dpb_uv_stride,
                kUvBorder, impl_->uv_crop_w, impl_->uv_crop_h, dpb_uv_ext_w, dpb_uv_ext_h);
            impl_->dpb_slot_valid[s] = true;
            impl_->dpb_pts_idx[s] = src_frame.pts_idx;
            impl_->dpb_poc[s] = src_frame.poc;
        }
    }

    // Stage 1 D2H: copy compact metadata + active SB count (plus optional debug recon)
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->h_mi_grid, impl_->d_mi_grid, num_mis * sizeof(GpuEncodedMiCell),
        cudaMemcpyDeviceToHost, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->h_eob_y, impl_->d_eob_y, num_sbs * 256u * sizeof(uint16_t),
        cudaMemcpyDeviceToHost, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->h_eob_u, impl_->d_eob_u, num_sbs * 64u * sizeof(uint16_t),
        cudaMemcpyDeviceToHost, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->h_eob_v, impl_->d_eob_v, num_sbs * 64u * sizeof(uint16_t),
        cudaMemcpyDeviceToHost, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->h_sb_compact_idx, impl_->d_sb_compact_idx, num_sbs * sizeof(int32_t),
        cudaMemcpyDeviceToHost, impl_->stream));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(
        impl_->h_active_sb_count, impl_->d_active_sb_count, sizeof(int),
        cudaMemcpyDeviceToHost, impl_->stream));

    if (debug_recon_y) {
        debug_recon_y->resize(size_t(impl_->width) * size_t(impl_->height));
        HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
            debug_recon_y->data(), impl_->width, p.d_recon_y_origin, impl_->recon_y_stride,
            impl_->width, impl_->height, cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (debug_recon_u) {
        debug_recon_u->resize(size_t(impl_->uv_crop_w) * size_t(impl_->uv_crop_h));
        HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
            debug_recon_u->data(), impl_->uv_crop_w, p.d_recon_u_origin, impl_->recon_uv_stride,
            impl_->uv_crop_w, impl_->uv_crop_h, cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (debug_recon_v) {
        debug_recon_v->resize(size_t(impl_->uv_crop_w) * size_t(impl_->uv_crop_h));
        HCDT_CUDA_CHECK(cudaMemcpy2DAsync(
            debug_recon_v->data(), impl_->uv_crop_w, p.d_recon_v_origin, impl_->recon_uv_stride,
            impl_->uv_crop_w, impl_->uv_crop_h, cudaMemcpyDeviceToHost, impl_->stream));
    }

    out_encoded.mi_grid.resize(num_mis);
    out_encoded.eob_y.resize(num_sbs * 256u);
    out_encoded.eob_u.resize(num_sbs * 64u);
    out_encoded.eob_v.resize(num_sbs * 64u);
    out_encoded.sb_qcoeff_slot.resize(num_sbs);

    HCDT_CUDA_CHECK(cudaGetLastError());
    HCDT_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

    const size_t active_sbs = static_cast<size_t>(
        std::clamp(*impl_->h_active_sb_count, 0, static_cast<int>(num_sbs)));

    // Stage 2 D2H: transfer ONLY active non-skipped superblocks of quantized coefficients!
    if (active_sbs > 0) {
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_qcoeff_y, impl_->d_qcoeff_y, active_sbs * 4096u * sizeof(int16_t),
            cudaMemcpyDeviceToHost, impl_->stream));
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_qcoeff_u, impl_->d_qcoeff_u, active_sbs * 1024u * sizeof(int16_t),
            cudaMemcpyDeviceToHost, impl_->stream));
        HCDT_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_qcoeff_v, impl_->d_qcoeff_v, active_sbs * 1024u * sizeof(int16_t),
            cudaMemcpyDeviceToHost, impl_->stream));
    }

    // Overlap CPU metadata memcpy + vector sizing while PCIe DMA transfers active qcoeffs
    std::memcpy(out_encoded.mi_grid.data(), impl_->h_mi_grid, num_mis * sizeof(GpuEncodedMiCell));
    std::memcpy(out_encoded.eob_y.data(), impl_->h_eob_y, num_sbs * 256u * sizeof(uint16_t));
    std::memcpy(out_encoded.eob_u.data(), impl_->h_eob_u, num_sbs * 64u * sizeof(uint16_t));
    std::memcpy(out_encoded.eob_v.data(), impl_->h_eob_v, num_sbs * 64u * sizeof(uint16_t));
    std::memcpy(out_encoded.sb_qcoeff_slot.data(), impl_->h_sb_compact_idx, num_sbs * sizeof(int32_t));

    out_encoded.qcoeff_y.resize(active_sbs * 4096u);
    out_encoded.qcoeff_u.resize(active_sbs * 1024u);
    out_encoded.qcoeff_v.resize(active_sbs * 1024u);

    if (active_sbs > 0) {
        HCDT_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        std::memcpy(out_encoded.qcoeff_y.data(), impl_->h_qcoeff_y, active_sbs * 4096u * sizeof(int16_t));
        std::memcpy(out_encoded.qcoeff_u.data(), impl_->h_qcoeff_u, active_sbs * 1024u * sizeof(int16_t));
        std::memcpy(out_encoded.qcoeff_v.data(), impl_->h_qcoeff_v, active_sbs * 1024u * sizeof(int16_t));
    }
}

} // namespace hcdt
