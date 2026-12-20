#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/quant_segment_dp.hpp"
#include "vp9_cuda_dsp.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

extern "C" {
#include "./vpx_config.h"
#include "./vpx_dsp_rtcd.h"
#include "./vp9_rtcd.h"
#include "vp9/common/vp9_filter.h"
#include "vp9/common/vp9_reconintra.h"
#include "vp9/common/vp9_idct.h"
}

namespace hcdt {

namespace {

// H.264 6-tap half-pel Wiener filter + quarter-pel average predictor for one 4x4 luma block
__device__ inline void dev_h264_mc_4x4(
    const uint8_t* ref_y, int stride, int img_w, int img_h,
    int x0, int y0, int mv_x_q4_h264, int mv_y_q4_h264,
    uint8_t pred[16])
{
    auto fetch = [&](int x, int y) -> int {
        int cx = x < 0 ? 0 : (x >= img_w ? img_w - 1 : x);
        int cy = y < 0 ? 0 : (y >= img_h ? img_h - 1 : y);
        return int(ref_y[cy * stride + cx]);
    };

    auto hpel_sample = [&](int ix, int iy, int hx, int hy) -> uint8_t {
        if (hx == 0 && hy == 0) {
            return static_cast<uint8_t>(fetch(ix, iy));
        }
        if (hy == 0) {
            int s = fetch(ix - 2, iy) - 5 * fetch(ix - 1, iy) + 20 * fetch(ix, iy)
                  + 20 * fetch(ix + 1, iy) - 5 * fetch(ix + 2, iy) + fetch(ix + 3, iy);
            return cuda_dsp::clip_pixel_dev((s + 16) >> 5);
        }
        if (hx == 0) {
            int s = fetch(ix, iy - 2) - 5 * fetch(ix, iy - 1) + 20 * fetch(ix, iy)
                  + 20 * fetch(ix, iy + 1) - 5 * fetch(ix, iy + 2) + fetch(ix, iy + 3);
            return cuda_dsp::clip_pixel_dev((s + 16) >> 5);
        }
        // Center (2,2) half-pel: 6-tap horizontal -> unrounded int -> 6-tap vertical / 1024
        int hrow[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int ry = iy - 2 + k;
            hrow[k] = fetch(ix - 2, ry) - 5 * fetch(ix - 1, ry) + 20 * fetch(ix, ry)
                    + 20 * fetch(ix + 1, ry) - 5 * fetch(ix + 2, ry) + fetch(ix + 3, ry);
        }
        int v = hrow[0] - 5 * hrow[1] + 20 * hrow[2] + 20 * hrow[3] - 5 * hrow[4] + hrow[5];
        return cuda_dsp::clip_pixel_dev((v + 512) >> 10);
    };

    const int dx = mv_x_q4_h264 & 3;
    const int dy = mv_y_q4_h264 & 3;
    const int base_x = x0 + (mv_x_q4_h264 >> 2);
    const int base_y = y0 + (mv_y_q4_h264 >> 2);

    // H.264 Table 8-12 qpel bilinear decomposition into two half/full-pel positions
    int ax = 0, ay = 0, bx = 0, by = 0, off_bx = 0, off_by = 0;
    if (dx == 0 && dy == 0) { ax = 0; ay = 0; bx = 0; by = 0; }
    else if (dy == 0) {
        if (dx == 1) { ax = 0; bx = 2; }
        else if (dx == 2) { ax = 2; bx = 2; }
        else { ax = 2; bx = 0; off_bx = 1; }
    } else if (dx == 0) {
        if (dy == 1) { ay = 0; by = 2; }
        else if (dy == 2) { ay = 2; by = 2; }
        else { ay = 2; by = 0; off_by = 1; }
    } else if (dx == 2) {
        ax = 2; bx = 2;
        if (dy == 1) { ay = 0; by = 2; }
        else if (dy == 2) { ay = 2; by = 2; }
        else { ay = 2; by = 0; off_by = 1; }
    } else if (dy == 2) {
        ay = 2; by = 2;
        if (dx == 1) { ax = 0; bx = 2; }
        else { ax = 2; bx = 0; off_bx = 1; }
    } else {
        // Corner quarter-pel (1,1), (3,1), (1,3), (3,3) -> average of (2,0)/(2,2) and (0,2)
        ax = 2; ay = 0; off_by = (dy == 3) ? 1 : 0;
        bx = 0; by = 2; off_bx = (dx == 3) ? 1 : 0;
    }

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            uint8_t p0 = hpel_sample(base_x + c + (dy == 3 && dx != 0 && dx != 2 ? 0 : 0),
                                     base_y + r + (dx != 0 && dx != 2 && dy == 3 ? 1 : 0),
                                     ax, ay);
            uint8_t p1 = hpel_sample(base_x + c + off_bx, base_y + r + off_by, bx, by);
            pred[r * 4 + c] = static_cast<uint8_t>((int(p0) + int(p1) + 1) >> 1);
        }
    }
}

// 8-tap 1/8-pel luma motion compensation on a 4x4 block for H.265 / AV1 source streams
// (when SB4_FLAG_WIENER6_SUBPEL is not set), handling both quarter-pel and odd 1/8-pel MVs.
__device__ inline void dev_8tap_mc_4x4(
    const uint8_t* ref_y, int stride, int img_w, int img_h,
    int x0, int y0, int mv_x_q8, int mv_y_q8,
    uint8_t pred[16])
{
    auto fetch = [&](int x, int y) -> int {
        int cx = cuda_dsp::clamp_int_dev(x, 0, img_w - 1);
        int cy = cuda_dsp::clamp_int_dev(y, 0, img_h - 1);
        return static_cast<int>(ref_y[cy * stride + cx]);
    };

    const int base_x = x0 + (mv_x_q8 >> 3);
    const int base_y = y0 + (mv_y_q8 >> 3);
    const int px16   = (mv_x_q8 & 7) << 1;
    const int py16   = (mv_y_q8 & 7) << 1;

    if (px16 == 0 && py16 == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                pred[r * 4 + c] = static_cast<uint8_t>(fetch(base_x + c, base_y + r));
            }
        }
        return;
    }

    uint8_t tmp[11 * 4];
    for (int r = 0; r < 11; ++r) {
        const int sy = base_y + r - 3;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int sx = base_x + c;
            if (px16 == 0) {
                tmp[r * 4 + c] = static_cast<uint8_t>(fetch(sx, sy));
            } else {
                int sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum += fetch(sx - 3 + k, sy) * int(cuda_dsp::kVp9InterpKernels[0][px16][k]);
                }
                tmp[r * 4 + c] = cuda_dsp::clip_pixel_dev((sum + 64) >> 7);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (py16 == 0) {
                pred[r * 4 + c] = tmp[(r + 3) * 4 + c];
            } else {
                int sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum += int(tmp[(r + k) * 4 + c]) * int(cuda_dsp::kVp9InterpKernels[0][py16][k]);
                }
                pred[r * 4 + c] = cuda_dsp::clip_pixel_dev((sum + 64) >> 7);
            }
        }
    }
}

__constant__ int16_t kVp8SubpelKernels[8][6] = {
    { 0,   0, 128,   0,   0, 0 },
    { 0,  -6, 123,  12,  -1, 0 },
    { 2, -11, 108,  36,  -8, 1 },
    { 0,  -9,  93,  50,  -6, 0 },
    { 3, -16,  77,  77, -16, 3 },
    { 0,  -6,  50,  93,  -9, 0 },
    { 1,  -8,  36, 108, -11, 2 },
    { 0,  -1,  12, 123,  -6, 0 }
};

// VP8 6-tap bicubic & 2-tap bilinear 1/8-pel luma motion compensation (VP8_FILTER_SHIFT = 7)
__device__ inline void dev_vp8_mc_4x4(
    const uint8_t* ref_y, int stride, int img_w, int img_h,
    int x0, int y0, int mv_x_q8, int mv_y_q8, bool is_bilinear,
    uint8_t pred[16])
{
    auto fetch = [&](int x, int y) -> int {
        int cx = cuda_dsp::clamp_int_dev(x, 0, img_w - 1);
        int cy = cuda_dsp::clamp_int_dev(y, 0, img_h - 1);
        return static_cast<int>(ref_y[cy * stride + cx]);
    };

    const int base_x = x0 + (mv_x_q8 >> 3);
    const int base_y = y0 + (mv_y_q8 >> 3);
    const int fx = mv_x_q8 & 7;
    const int fy = mv_y_q8 & 7;

    if (fx == 0 && fy == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                pred[r * 4 + c] = static_cast<uint8_t>(fetch(base_x + c, base_y + r));
            }
        }
        return;
    }

    if (is_bilinear) {
        const int wx0 = 128 - 16 * fx;
        const int wx1 = 16 * fx;
        const int wy0 = 128 - 16 * fy;
        const int wy1 = 16 * fy;
        uint8_t tmp[5 * 4];
        for (int r = 0; r < 5; ++r) {
            const int sy = base_y + r;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int sx = base_x + c;
                if (fx == 0) {
                    tmp[r * 4 + c] = static_cast<uint8_t>(fetch(sx, sy));
                } else {
                    const int sum = fetch(sx, sy) * wx0 + fetch(sx + 1, sy) * wx1;
                    tmp[r * 4 + c] = cuda_dsp::clip_pixel_dev((sum + 64) >> 7);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (fy == 0) {
                    pred[r * 4 + c] = tmp[r * 4 + c];
                } else {
                    const int sum = int(tmp[r * 4 + c]) * wy0 + int(tmp[(r + 1) * 4 + c]) * wy1;
                    pred[r * 4 + c] = cuda_dsp::clip_pixel_dev((sum + 64) >> 7);
                }
            }
        }
        return;
    }

    uint8_t tmp[9 * 4];
    for (int r = 0; r < 9; ++r) {
        const int sy = base_y + r - 2;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int sx = base_x + c;
            if (fx == 0) {
                tmp[r * 4 + c] = static_cast<uint8_t>(fetch(sx, sy));
            } else {
                int sum = 0;
                #pragma unroll
                for (int k = 0; k < 6; ++k) {
                    sum += fetch(sx - 2 + k, sy) * int(kVp8SubpelKernels[fx][k]);
                }
                tmp[r * 4 + c] = cuda_dsp::clip_pixel_dev((sum + 64) >> 7);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (fy == 0) {
                pred[r * 4 + c] = tmp[(r + 2) * 4 + c];
            } else {
                int sum = 0;
                #pragma unroll
                for (int k = 0; k < 6; ++k) {
                    sum += int(tmp[(r + k) * 4 + c]) * int(kVp8SubpelKernels[fy][k]);
                }
                pred[r * 4 + c] = cuda_dsp::clip_pixel_dev((sum + 64) >> 7);
            }
        }
    }
}

__device__ __forceinline__ int dev_scale_mv_q8_dist(int mv_q8, int src_dist, int dst_dist) {
    if (src_dist == 0 || src_dist == dst_dist) return mv_q8;
    const int den = (src_dist > 0) ? src_dist : -src_dist;
    const int num = mv_q8 * ((src_dist > 0) ? dst_dist : -dst_dist);
    const int scaled = (num >= 0)
        ? ((num + (den >> 1)) / den)
        : -((-num + (den >> 1)) / den);
    return cuda_dsp::clamp_int_dev(scaled, -32767, 32767);
}

__device__ __forceinline__ void dev_canonical_vel_q8(
    const SubBlock4x4Meta& m,
    const int8_t* __restrict__ b4_ref_dist_l0,
    int b4_idx,
    int poc_per_pts,
    float& out_vx,
    float& out_vy)
{
    if (m.flags & SB4_FLAG_IS_INTRA) {
        out_vx = 0.0f;
        out_vy = 0.0f;
        return;
    }
    out_vx = static_cast<float>(m.mv_x_q8);
    out_vy = static_cast<float>(m.mv_y_q8);
    if (b4_ref_dist_l0 != nullptr && poc_per_pts > 0) {
        const int d0 = static_cast<int>(b4_ref_dist_l0[b4_idx]);
        if (d0 != 0 && d0 != poc_per_pts) {
            const float scale = static_cast<float>(poc_per_pts) / static_cast<float>(d0);
            out_vx *= scale;
            out_vy *= scale;
        }
    }
}

__global__ void kernel_compute_4x4_wiener_and_spectral(
    const uint8_t* __restrict__ cur_y,
    int cur_y_stride,
    const uint8_t* __restrict__ ref_y,
    int ref_y_stride,
    int valid_w,
    int valid_h,
    int b4_cols,
    int b4_rows,
    SubBlock4x4Meta* __restrict__ blocks_4x4,
    const int8_t* __restrict__ b4_ref_dist_l0,
    int target_dist_last,
    int source_codec)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = b4_cols * b4_rows;
    if (idx >= total) return;

    const int r4 = idx / b4_cols;
    const int c4 = idx % b4_cols;
    const int x0 = c4 * 4;
    const int y0 = r4 * 4;

    SubBlock4x4Meta meta = blocks_4x4[idx];
    uint8_t src[16];
    int gx = 0, gy = 0;
    int sum_px = 0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            uint8_t v = cur_y[(y0 + r) * cur_y_stride + (x0 + c)];
            src[r * 4 + c] = v;
            sum_px += int(v);
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 3; ++c) gx += abs(int(src[r * 4 + c + 1]) - int(src[r * 4 + c]));
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) gy += abs(int(src[(r + 1) * 4 + c]) - int(src[r * 4 + c]));
    }

    // Preserve decoded bitstream intra mode when available; otherwise fall back to local gradient orientation.
    if (!(meta.flags & SB4_FLAG_IS_INTRA) || meta.intra_mode_hint > cuda_dsp::VP9_TM_PRED) {
        uint8_t hint = cuda_dsp::VP9_DC_PRED;
        if (gx + gy > 24) {
            if (gx > 2 * gy) hint = cuda_dsp::VP9_V_PRED;       // vertical edges -> V_PRED
            else if (gy > 2 * gx) hint = cuda_dsp::VP9_H_PRED;  // horizontal edges -> H_PRED
            else {
                int d135 = abs(int(src[0]) - int(src[15])) + abs(int(src[5]) - int(src[10]));
                int d45  = abs(int(src[3]) - int(src[12])) + abs(int(src[6]) - int(src[9]));
                hint = (d135 < d45) ? cuda_dsp::VP9_D135_PRED : cuda_dsp::VP9_D45_PRED;
            }
        }
        meta.intra_mode_hint = hint;
    }

    uint8_t pred[16];
    if (!(meta.flags & SB4_FLAG_IS_INTRA) && ref_y != nullptr) {
        int mvx_q8 = int(meta.mv_x_q8);
        int mvy_q8 = int(meta.mv_y_q8);
        if (b4_ref_dist_l0 != nullptr && target_dist_last != 0) {
            const int d0 = int(b4_ref_dist_l0[idx]);
            if (d0 != 0 && d0 != target_dist_last) {
                mvx_q8 = dev_scale_mv_q8_dist(mvx_q8, d0, target_dist_last);
                mvy_q8 = dev_scale_mv_q8_dist(mvy_q8, d0, target_dist_last);
            }
        }
        if (source_codec == static_cast<int>(SourceCodecKind::VP8)) {
            const bool is_bilinear = (meta.flags & SB4_FLAG_VP8_BILINEAR) != 0;
            dev_vp8_mc_4x4(ref_y, ref_y_stride, valid_w, valid_h,
                           x0, y0, mvx_q8, mvy_q8, is_bilinear, pred);
        } else if (meta.flags & SB4_FLAG_WIENER6_SUBPEL) {
            dev_h264_mc_4x4(ref_y, ref_y_stride, valid_w, valid_h,
                            x0, y0, mvx_q8 >> 1, mvy_q8 >> 1, pred);
        } else {
            dev_8tap_mc_4x4(ref_y, ref_y_stride, valid_w, valid_h,
                            x0, y0, mvx_q8, mvy_q8, pred);
        }
    } else {
        uint8_t dc = static_cast<uint8_t>((sum_px + 8) >> 4);
        for (int i = 0; i < 16; ++i) pred[i] = dc;
    }

    int16_t diff[16], coeff[16];
    int sad = 0;
    for (int i = 0; i < 16; ++i) {
        int d = int(src[i]) - int(pred[i]);
        diff[i] = static_cast<int16_t>(d);
        sad += (d < 0 ? -d : d);
    }
    cuda_dsp::dev_fht4x4(diff, coeff, 4, cuda_dsp::VP9_DCT_DCT);

    int low_e = 1, high_e = 0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            int a = abs(int(coeff[r * 4 + c]));
            if (r + c <= 2) low_e += a;
            else high_e += a;
        }
    }
    meta.residual_sad = static_cast<uint16_t>(sad > 65535 ? 65535 : sad);
    meta.high_freq_ratio = static_cast<uint8_t>(
        cuda_dsp::clamp_int_dev((high_e * 255) / (low_e + high_e), 0, 255));
    blocks_4x4[idx] = meta;
}

__device__ void extract_single_node_features_dev(
    const uint8_t* __restrict__ cur_y, int y_stride,
    const SubBlock4x4Meta* __restrict__ blocks_4x4, int b4_cols,
    const int8_t* __restrict__ b4_ref_dist_l0, int poc_per_pts,
    int sb_b4_r, int sb_b4_c,
    int off_b4_r, int off_b4_c, int n_b4, // n_b4 in {16 (64x64), 8 (32x32), 4 (16x16)}
    float vp9_lambda_log_val,
    int source_codec,
    float out_feats[kNumNodeFeatures])
{
    const int half = n_b4 >> 1;
    const int cnt = n_b4 * n_b4;
    const float inv_cnt = 1.0f / static_cast<float>(cnt);
    const float inv_quad_cnt = 4.0f * inv_cnt;
    const float node_bw = static_cast<float>(n_b4 * 4);
    const float node_bh = node_bw;

    float sum_vx = 0.0f, sum_vy = 0.0f, sum_v2 = 0.0f;
    float q_vx[4] = {0, 0, 0, 0}, q_vy[4] = {0, 0, 0, 0}, q_v2[4] = {0, 0, 0, 0};
    float q_sad[4] = {0, 0, 0, 0};
    float max_shear = 0.0f;
    float sum_part_dens = 0.0f, sum_aniso = 0.0f;
    int intra_cnt = 0, skip_cnt = 0, bwd_cnt = 0;
    float sum_sad = 0.0f, sum_hf = 0.0f, sum_qp = 0.0f;
    float sum_tex_var = 0.0f;

    for (int lr = 0; lr < n_b4; ++lr) {
        const int r4 = sb_b4_r + off_b4_r + lr;
        const int qr = (lr >= half) ? 1 : 0;
        for (int lc = 0; lc < n_b4; ++lc) {
            const int c4 = sb_b4_c + off_b4_c + lc;
            const int q = qr * 2 + ((lc >= half) ? 1 : 0);
            const int b4_idx = r4 * b4_cols + c4;
            const SubBlock4x4Meta m = blocks_4x4[b4_idx];

            float vx = 0.0f, vy = 0.0f;
            dev_canonical_vel_q8(m, b4_ref_dist_l0, b4_idx, poc_per_pts, vx, vy);
            const float v2 = vx * vx + vy * vy;
            sum_vx += vx; sum_vy += vy; sum_v2 += v2;
            q_vx[q] += vx; q_vy[q] += vy; q_v2[q] += v2;
            q_sad[q] += static_cast<float>(m.residual_sad);

            if (lc + 1 < n_b4) {
                const int r_idx = r4 * b4_cols + c4 + 1;
                float rvx = 0.0f, rvy = 0.0f;
                dev_canonical_vel_q8(blocks_4x4[r_idx], b4_ref_dist_l0, r_idx, poc_per_pts, rvx, rvy);
                const float dx = vx - rvx;
                const float dy = vy - rvy;
                max_shear = fmaxf(max_shear, sqrtf(dx * dx + dy * dy));
            }
            if (lr + 1 < n_b4) {
                const int d_idx = (r4 + 1) * b4_cols + c4;
                float dvx = 0.0f, dvy = 0.0f;
                dev_canonical_vel_q8(blocks_4x4[d_idx], b4_ref_dist_l0, d_idx, poc_per_pts, dvx, dvy);
                const float dx = vx - dvx;
                const float dy = vy - dvy;
                max_shear = fmaxf(max_shear, sqrtf(dx * dx + dy * dy));
            }

            // Codec-universal node-relative partition density & directional anisotropy
            // across H.264 (<=16x16), H.265 (<=64x64), and AV1 (<=128x128).
            const float pw = fmaxf(4.0f, static_cast<float>(m.part_w_px));
            const float ph = fmaxf(4.0f, static_cast<float>(m.part_h_px));
            const float eff_w = fminf(pw, node_bw);
            const float eff_h = fminf(ph, node_bh);
            const float sub_w = (pw < node_bw) ? 1.0f : 0.0f;
            const float sub_h = (ph < node_bh) ? 1.0f : 0.0f;

            float block_dens = 0.5f * (sub_w + sub_h)
                             + 0.25f * log2f((node_bw * node_bh) / (eff_w * eff_h));
            const bool is_mb16_ceiling_codec =
                ((m.flags & SB4_FLAG_WIENER6_SUBPEL) != 0) ||
                (source_codec == static_cast<int>(SourceCodecKind::VP8));
            if (is_mb16_ceiling_codec && pw >= 16.0f && ph >= 16.0f) {
                // H.264 / VP8 syntax ceiling is 16x16: unsplit 16x16 macroblocks (especially Skip/ZeroMV)
                // do not imply forced quad-splits inside 32x32 / 64x64 VP9 nodes.
                block_dens = (m.flags & SB4_FLAG_IS_SKIP)
                    ? 0.0f
                    : ((node_bw > 16.0f) ? (0.25f * log2f(node_bw * (1.0f / 16.0f))) : 0.0f);
            }
            sum_part_dens += block_dens;
            sum_aniso += ((eff_w - eff_h) / fmaxf(eff_w, eff_h)) + 0.5f * (sub_h - sub_w);

            if (m.flags & SB4_FLAG_IS_INTRA) ++intra_cnt;
            if (m.flags & SB4_FLAG_IS_SKIP) ++skip_cnt;
            if (m.flags & SB4_FLAG_HAS_L1) ++bwd_cnt;

            sum_sad += static_cast<float>(m.residual_sad);
            sum_hf += static_cast<float>(m.high_freq_ratio) * (1.0f / 255.0f);
            sum_qp += static_cast<float>(m.qp_y);

            // 4x4 pixel variance
            const uint8_t* p4 = cur_y + (r4 * 4) * y_stride + (c4 * 4);
            int ps = 0, ps2 = 0;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                #pragma unroll
                for (int pc = 0; pc < 4; ++pc) {
                    int v = int(p4[pr * y_stride + pc]);
                    ps += v;
                    ps2 += v * v;
                }
            }
            float pmean = ps * (1.0f / 16.0f);
            sum_tex_var += fmaxf(0.0f, ps2 * (1.0f / 16.0f) - pmean * pmean);
        }
    }

    const float mean_vx = sum_vx * inv_cnt;
    const float mean_vy = sum_vy * inv_cnt;
    const float mv_var = fmaxf(0.0f, sum_v2 * inv_cnt - (mean_vx * mean_vx + mean_vy * mean_vy));

    for (int q = 0; q < 4; ++q) {
        q_vx[q] *= inv_quad_cnt;
        q_vy[q] *= inv_quad_cnt;
        q_v2[q] *= inv_quad_cnt;
    }

    const float top_vx  = 0.5f * (q_vx[0] + q_vx[1]), top_vy  = 0.5f * (q_vy[0] + q_vy[1]);
    const float bot_vx  = 0.5f * (q_vx[2] + q_vx[3]), bot_vy  = 0.5f * (q_vy[2] + q_vy[3]);
    const float left_vx = 0.5f * (q_vx[0] + q_vx[2]), left_vy = 0.5f * (q_vy[0] + q_vy[2]);
    const float rgt_vx  = 0.5f * (q_vx[1] + q_vx[3]), rgt_vy  = 0.5f * (q_vy[1] + q_vy[3]);

    const float horz_jump = hypotf(top_vx - bot_vx, top_vy - bot_vy);
    const float vert_jump = hypotf(left_vx - rgt_vx, left_vy - rgt_vy);
    const float saddle_jump = hypotf((q_vx[0] + q_vx[3]) - (q_vx[1] + q_vx[2]),
                                     (q_vy[0] + q_vy[3]) - (q_vy[1] + q_vy[2]));

    const float top_var  = fmaxf(0.0f, 0.5f * (q_v2[0] + q_v2[1]) - (top_vx * top_vx + top_vy * top_vy));
    const float bot_var  = fmaxf(0.0f, 0.5f * (q_v2[2] + q_v2[3]) - (bot_vx * bot_vx + bot_vy * bot_vy));
    const float left_var = fmaxf(0.0f, 0.5f * (q_v2[0] + q_v2[2]) - (left_vx * left_vx + left_vy * left_vy));
    const float rgt_var  = fmaxf(0.0f, 0.5f * (q_v2[1] + q_v2[3]) - (rgt_vx * rgt_vx + rgt_vy * rgt_vy));

    // Affine divergence (zoom) & curl (rotation) across quadrant centers
    const float dvx_dx = rgt_vx - left_vx;
    const float dvy_dy = bot_vy - top_vy;
    const float dvy_dx = rgt_vy - left_vy;
    const float dvx_dy = bot_vx - top_vx;

    // Bisector pixel edge contrast
    const int px_x0 = (sb_b4_c + off_b4_c) * 4;
    const int px_y0 = (sb_b4_r + off_b4_r) * 4;
    const int px_n = n_b4 * 4;
    const int px_half = px_n >> 1;
    float h_edge = 0.0f, v_edge = 0.0f;
    for (int k = 0; k < px_n; ++k) {
        h_edge += fabsf(float(cur_y[(px_y0 + px_half) * y_stride + px_x0 + k]) -
                        float(cur_y[(px_y0 + px_half - 1) * y_stride + px_x0 + k]));
        v_edge += fabsf(float(cur_y[(px_y0 + k) * y_stride + px_x0 + px_half]) -
                        float(cur_y[(px_y0 + k) * y_stride + px_x0 + px_half - 1]));
    }
    h_edge /= static_cast<float>(px_n);
    v_edge /= static_cast<float>(px_n);

    const float sad_top = q_sad[0] + q_sad[1], sad_bot = q_sad[2] + q_sad[3];
    const float sad_lft = q_sad[0] + q_sad[2], sad_rgt = q_sad[1] + q_sad[3];
    const float h_jump_f = 0.35f * log2f(1.0f + horz_jump);
    const float v_jump_f = 0.35f * log2f(1.0f + vert_jump);

    out_feats[0]  = 0.25f * log2f(1.0f + mv_var);
    out_feats[1]  = h_jump_f;
    out_feats[2]  = v_jump_f;
    out_feats[3]  = 0.35f * log2f(1.0f + saddle_jump);
    out_feats[4]  = 0.25f * log2f(1.0f + 0.5f * (top_var + bot_var));
    out_feats[5]  = 0.25f * log2f(1.0f + 0.5f * (left_var + rgt_var));
    out_feats[6]  = 0.35f * log2f(1.0f + fabsf(dvx_dx + dvy_dy));
    out_feats[7]  = 0.35f * log2f(1.0f + fabsf(dvy_dx - dvx_dy));
    out_feats[8]  = 0.30f * log2f(1.0f + max_shear);
    out_feats[9]  = sum_part_dens * inv_cnt;
    out_feats[10] = sum_aniso * inv_cnt;
    out_feats[11] = static_cast<float>(intra_cnt) * inv_cnt;
    out_feats[12] = static_cast<float>(skip_cnt) * inv_cnt;
    out_feats[13] = static_cast<float>(bwd_cnt) * inv_cnt;
    out_feats[14] = 0.25f * log2f(1.0f + sum_sad * inv_cnt);
    out_feats[15] = (sad_top - sad_bot) / (sad_top + sad_bot + 32.0f);
    out_feats[16] = (sad_lft - sad_rgt) / (sad_lft + sad_rgt + 32.0f);
    out_feats[17] = sum_hf * inv_cnt;
    out_feats[18] = 0.20f * log2f(1.0f + sum_tex_var * inv_cnt);
    out_feats[19] = 0.25f * log2f(1.0f + h_edge);
    out_feats[20] = 0.25f * log2f(1.0f + v_edge);
    out_feats[21] = (sum_qp * inv_cnt - 26.0f) * (1.0f / 12.0f);
    out_feats[22] = vp9_lambda_log_val;
    out_feats[23] = fmaxf(h_jump_f, v_jump_f) / fmaxf(0.35f, 1.0f + 0.5f * vp9_lambda_log_val);
}

__global__ void kernel_extract_sb_multiscale_features(
    const uint8_t* __restrict__ cur_y, int y_stride,
    const SubBlock4x4Meta* __restrict__ blocks_4x4, int b4_cols,
    const int8_t* __restrict__ b4_ref_dist_l0, int poc_per_pts,
    int sb_cols, int sb_rows,
    float vp9_lambda_log_val,
    int source_codec,
    SuperblockExtractedFeatures* __restrict__ out_sb_feats)
{
    const int sb_idx = blockIdx.x;
    if (sb_idx >= sb_cols * sb_rows) return;
    const int sb_r = sb_idx / sb_cols;
    const int sb_c = sb_idx % sb_cols;
    const int sb_b4_r = sb_r * 16;
    const int sb_b4_c = sb_c * 16;

    const int tid = threadIdx.x;
    // Threads 0..20 compute the 21 hierarchical split nodes in parallel!
    if (tid < kNumTreeInternalNodes) {
        int off_r = 0, off_c = 0, n_b4 = 16;
        if (tid == 0) {
            off_r = 0; off_c = 0; n_b4 = 16;
        } else if (tid <= 4) {
            int q = tid - 1;
            off_r = (q >> 1) * 8;
            off_c = (q & 1) * 8;
            n_b4 = 8;
        } else {
            int idx16 = tid - 5; // idx16 = q * 4 + sub
            int q = idx16 >> 2;
            int sub = idx16 & 3;
            off_r = (q >> 1) * 8 + (sub >> 1) * 4;
            off_c = (q & 1) * 8 + (sub & 1) * 4;
            n_b4 = 4;
        }
        extract_single_node_features_dev(
            cur_y, y_stride, blocks_4x4, b4_cols,
            b4_ref_dist_l0, poc_per_pts,
            sb_b4_r, sb_b4_c, off_r, off_c, n_b4,
            vp9_lambda_log_val,
            source_codec,
            out_sb_feats[sb_idx].node_feats[tid]);
    }

    // Threads 21..36 compute the 16 16x16 macroblock auxiliary features (indexed by idx16 = q*4 + sub)
    if (tid >= 21 && tid < 37) {
        const int idx16 = tid - 21;
        const int q = idx16 >> 2;
        const int sub = idx16 & 3;
        const int off_r = (q >> 1) * 8 + (sub >> 1) * 4;
        const int off_c = (q & 1) * 8 + (sub & 1) * 4;

        float sum_vx = 0.0f, sum_vy = 0.0f, sum_v2 = 0.0f;
        float sum_sad = 0.0f, sum_hf = 0.0f, sum_bsize = 0.0f, sum_qp = 0.0f;
        float hpel_x = 0.0f, qpel_x = 0.0f, hpel_y = 0.0f, qpel_y = 0.0f;
        for (int lr = 0; lr < 4; ++lr) {
            for (int lc = 0; lc < 4; ++lc) {
                const int b4_idx = (sb_b4_r + off_r + lr) * b4_cols + (sb_b4_c + off_c + lc);
                const SubBlock4x4Meta m = blocks_4x4[b4_idx];
                float vx = 0.0f, vy = 0.0f;
                dev_canonical_vel_q8(m, b4_ref_dist_l0, b4_idx, poc_per_pts, vx, vy);
                sum_vx += vx; sum_vy += vy; sum_v2 += vx * vx + vy * vy;
                sum_sad += float(m.residual_sad);
                sum_hf += float(m.high_freq_ratio) * (1.0f / 255.0f);
                const float pw = fmaxf(4.0f, float(m.part_w_px));
                const float ph = fmaxf(4.0f, float(m.part_h_px));
                sum_bsize += 0.5f * log2f((pw * ph) * (1.0f / 256.0f));
                sum_qp += float(m.qp_y);

                const float w6 = (m.flags & SB4_FLAG_WIENER6_SUBPEL) ? 1.15f : 1.0f;
                const int px8 = int(m.mv_x_q8) & 7;
                const int py8 = int(m.mv_y_q8) & 7;
                if (px8 == 4) hpel_x += 1.0f;
                else if (px8 != 0) qpel_x += w6;
                if (py8 == 4) hpel_y += 1.0f;
                else if (py8 != 0) qpel_y += w6;
            }
        }
        const float mvx = sum_vx * (1.0f / 16.0f), mvy = sum_vy * (1.0f / 16.0f);
        const float mv_var = fmaxf(0.0f, sum_v2 * (1.0f / 16.0f) - (mvx * mvx + mvy * mvy));

        // 16x16 spatial gradient energy
        const int x0 = (sb_b4_c + off_c) * 4;
        const int y0 = (sb_b4_r + off_r) * 4;
        float grad = 0.0f;
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 15; ++c) {
                int p  = int(cur_y[(y0 + r) * y_stride + (x0 + c)]);
                int px = int(cur_y[(y0 + r) * y_stride + (x0 + c + 1)]);
                int py = int(cur_y[(y0 + r + 1) * y_stride + (x0 + c)]);
                grad += float(abs(px - p) + abs(py - p));
            }
        }

        float* af = out_sb_feats[sb_idx].mb_aux_feats[idx16];
        af[0]  = hpel_x * (1.0f / 16.0f);
        af[1]  = qpel_x * (1.0f / 16.0f);
        af[2]  = hpel_y * (1.0f / 16.0f);
        af[3]  = qpel_y * (1.0f / 16.0f);
        af[4]  = 0.25f * log2f(1.0f + hypotf(mvx, mvy));
        af[5]  = 0.25f * log2f(1.0f + mv_var);
        af[6]  = 0.25f * log2f(1.0f + sum_sad * (1.0f / 16.0f));
        af[7]  = sum_hf * (1.0f / 16.0f);
        af[8]  = 0.20f * log2f(1.0f + grad * (1.0f / 225.0f));
        af[9]  = (sum_bsize * (1.0f / 16.0f)) * 0.5f;
        af[10] = (sum_qp * (1.0f / 16.0f) - 26.0f) * (1.0f / 12.0f);
        af[11] = vp9_lambda_log_val;
    }
}

// ============================================================================
// Bit-Exactness Selftest CUDA Kernel (tests IDCT, IHT, FDCT, FHT, Convolve8, Intra)
// ============================================================================
__global__ void kernel_dsp_bitexact_test(
    const int16_t* d_diff,
    int16_t* d_fht4, int16_t* d_fht8, int16_t* d_fht16, int16_t* d_fdct32,
    const int16_t* d_dq,
    uint8_t* d_recon4, uint8_t* d_recon8, uint8_t* d_recon16, uint8_t* d_recon32,
    const uint8_t* d_ref_ext, int ref_stride,
    uint8_t* d_mc_out,
    const uint8_t* d_intra_canvas, int intra_stride,
    uint8_t* d_intra_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // 1. All 4 TX_TYPEs for 4x4, 8x8, 16x16 + 32x32 DCT_DCT
    for (int t = 0; t < 4; ++t) {
        cuda_dsp::dev_fht4x4(d_diff, d_fht4 + t * 16, 32, t);
        cuda_dsp::dev_fht8x8(d_diff, d_fht8 + t * 64, 32, t);
        cuda_dsp::dev_fht16x16(d_diff, d_fht16 + t * 256, 32, t);

        cuda_dsp::dev_iht4x4_add(d_dq, d_recon4 + t * 16, 4, t);
        cuda_dsp::dev_iht8x8_add(d_dq, d_recon8 + t * 64, 8, t);
        cuda_dsp::dev_iht16x16_add(d_dq, d_recon16 + t * 256, 16, t);
    }
    cuda_dsp::dev_fdct32x32(d_diff, d_fdct32, 32);
    cuda_dsp::dev_idct32x32_add(d_dq, d_recon32, 32);

    // 2. All 4 subpel filters x multiple subpel (x, y) phases on 16x16 block
    for (int f = 0; f < 4; ++f) {
        int sub_x = (f * 5 + 3) & 15;
        int sub_y = (f * 7 + 6) & 15;
        cuda_dsp::dev_convolve8_block(
            d_ref_ext + 16 * ref_stride + 16, ref_stride,
            4, 4, 16, 16,
            (-2 * 16) + sub_y, (3 * 16) + sub_x,
            static_cast<uint8_t>(f),
            d_mc_out + f * 256, 16);
    }

    // 3. All 10 Intra modes across TX_4X4, TX_8X8, TX_16X16, TX_32X32
    int offset = 0;
    for (int tx = 0; tx < 4; ++tx) {
        const int bs = 4 << tx;
        for (int mode = 0; mode < 10; ++mode) {
            cuda_dsp::dev_predict_intra_block(
                d_intra_canvas, intra_stride,
                d_intra_out + offset, bs,
                128, 128, 64 * 8, 64 * 8,
                true, true, (tx == 0),
                32, 32, static_cast<uint8_t>(tx), static_cast<uint8_t>(mode));
            offset += bs * bs;
        }
    }
}

__global__ void kernel_dsp_cta64_bitexact_test(
    const int16_t* d_diff,
    int16_t* d_fht4, int16_t* d_fht8, int16_t* d_fht16, int16_t* d_fdct32,
    const int16_t* d_dq,
    uint8_t* d_recon4, uint8_t* d_recon8, uint8_t* d_recon16, uint8_t* d_recon32,
    const uint8_t* d_ref_ext, int ref_stride,
    uint8_t* d_mc16_out, uint8_t* d_mc64_out, uint8_t* d_mc_paths_out,
    int16_t* d_q_cta, int16_t* d_dq_cta, uint16_t* d_nz_cta,
    int16_t* d_q_ref, int16_t* d_dq_ref, uint16_t* d_nz_ref)
{
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;

    __shared__ union {
        uint8_t horiz[71 * 64];
        int32_t tx_i32[1024];
        int16_t tx_i16[1024];
    } smem;
    __shared__ uint32_t s_warp_sums[2];

    for (int t = 0; t < 4; ++t) {
        cuda_dsp::dev_fht_cta64(tid, d_diff, 32, d_fht4 + t * 16, cuda_dsp::VP9_TX_4X4, static_cast<uint8_t>(t), smem.tx_i32);
        cuda_dsp::dev_fht_cta64(tid, d_diff, 32, d_fht8 + t * 64, cuda_dsp::VP9_TX_8X8, static_cast<uint8_t>(t), smem.tx_i32);
        cuda_dsp::dev_fht_cta64(tid, d_diff, 32, d_fht16 + t * 256, cuda_dsp::VP9_TX_16X16, static_cast<uint8_t>(t), smem.tx_i32);

        cuda_dsp::dev_iht_add_cta64(tid, d_dq, d_recon4 + t * 16, 4, cuda_dsp::VP9_TX_4X4, static_cast<uint8_t>(t), smem.tx_i16);
        cuda_dsp::dev_iht_add_cta64(tid, d_dq, d_recon8 + t * 64, 8, cuda_dsp::VP9_TX_8X8, static_cast<uint8_t>(t), smem.tx_i16);
        cuda_dsp::dev_iht_add_cta64(tid, d_dq, d_recon16 + t * 256, 16, cuda_dsp::VP9_TX_16X16, static_cast<uint8_t>(t), smem.tx_i16);
    }
    cuda_dsp::dev_fht_cta64(tid, d_diff, 32, d_fdct32, cuda_dsp::VP9_TX_32X32, cuda_dsp::VP9_DCT_DCT, smem.tx_i32);
    cuda_dsp::dev_iht_add_cta64(tid, d_dq, d_recon32, 32, cuda_dsp::VP9_TX_32X32, cuda_dsp::VP9_DCT_DCT, smem.tx_i16);

    for (int f = 0; f < 4; ++f) {
        int sub_x = (f * 5 + 3) & 15;
        int sub_y = (f * 7 + 6) & 15;
        cuda_dsp::dev_convolve8_cta64(
            tid,
            d_ref_ext + 16 * ref_stride + 16, ref_stride,
            4, 4, 16, 16,
            (-2 * 16) + sub_y, (3 * 16) + sub_x,
            static_cast<uint8_t>(f),
            d_mc16_out + f * 256, 16, smem.horiz);
    }
    cuda_dsp::dev_convolve8_cta64(
        tid,
        d_ref_ext + 16 * ref_stride + 16, ref_stride,
        0, 0, 64, 64,
        7, 11,
        0,
        d_mc64_out, 64, smem.horiz);
    cuda_dsp::dev_convolve8_cta64(tid, d_ref_ext + 16 * ref_stride + 16, ref_stride, 4, 4, 16, 16, 0, 0, 0, d_mc_paths_out + 0 * 256, 16, smem.horiz);
    cuda_dsp::dev_convolve8_cta64(tid, d_ref_ext + 16 * ref_stride + 16, ref_stride, 4, 4, 16, 16, 0, 9, 1, d_mc_paths_out + 1 * 256, 16, smem.horiz);
    cuda_dsp::dev_convolve8_cta64(tid, d_ref_ext + 16 * ref_stride + 16, ref_stride, 4, 4, 16, 16, 5, 0, 2, d_mc_paths_out + 2 * 256, 16, smem.horiz);

    int q_off = 0;
    for (int tx = 0; tx < 4; ++tx) {
        const int n = (4 << tx) * (4 << tx);
        uint16_t nz = cuda_dsp::dev_quantize_dequant_cta64(
            tid, d_fdct32, n, static_cast<uint8_t>(tx),
            24, 32, 420, 380,
            d_q_cta + q_off, d_dq_cta + q_off, s_warp_sums);
        if (tid == 0) {
            d_nz_cta[tx] = nz;
            uint16_t ref_nz = 0;
            cuda_dsp::dev_quantize_and_dequant(
                d_fdct32, n, static_cast<uint8_t>(tx),
                24, 32, 420, 380,
                d_q_ref + q_off, d_dq_ref + q_off, ref_nz);
            d_nz_ref[tx] = ref_nz;
        }
        __syncthreads();
        q_off += n;
    }
}

} // namespace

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
    const int8_t* d_b4_ref_dist_l0,
    int target_dist_last,
    int poc_per_pts,
    int source_codec)
{
    HCDT_CUDA_CHECK(cudaSetDevice(device_id));
    const int num_sb = sb_cols * sb_rows;
    const int num_b4 = b4_cols * b4_rows;
    if (num_sb <= 0 || d_cur_y == nullptr || d_out_sb_feats == nullptr) return;

    if (d_blocks_4x4 != nullptr && num_b4 > 0) {
        const int threads_b4 = 256;
        const int blocks_b4 = (num_b4 + threads_b4 - 1) / threads_b4;
        kernel_compute_4x4_wiener_and_spectral<<<blocks_b4, threads_b4, 0, stream>>>(
            d_cur_y, cur_y_stride, d_ref_y, ref_y_stride,
            valid_w, valid_h, b4_cols, b4_rows, d_blocks_4x4,
            d_b4_ref_dist_l0, target_dist_last, source_codec);
    }

    const double lam = compute_vp9_rd_lambda_bits(base_vp9_qindex);
    const float lam_log = static_cast<float>((std::log2(1.0 + lam) - 4.0) * 0.25);

    if (d_blocks_4x4 != nullptr) {
        kernel_extract_sb_multiscale_features<<<num_sb, 64, 0, stream>>>(
            d_cur_y, cur_y_stride, d_blocks_4x4, b4_cols,
            d_b4_ref_dist_l0, poc_per_pts,
            sb_cols, sb_rows, lam_log, source_codec, d_out_sb_feats);
    }
}

void gpu_extract_frame_sb_features(
    int device_id,
    cudaStream_t stream,
    const FrameCompressedIR& cur_frame,
    const FrameCompressedIR* ref_frame,
    int base_vp9_qindex,
    std::vector<SuperblockExtractedFeatures>& out_sb_feats)
{
    HCDT_CUDA_CHECK(cudaSetDevice(device_id));
    const int num_sb = cur_frame.sb_cols * cur_frame.sb_rows;
    const int num_b4 = cur_frame.b4_cols * cur_frame.b4_rows;
    out_sb_feats.resize(num_sb);

    uint8_t* d_cur_y = nullptr;
    uint8_t* d_ref_y = nullptr;
    SubBlock4x4Meta* d_b4 = nullptr;
    int8_t* d_dist_l0 = nullptr;
    SuperblockExtractedFeatures* d_feats = nullptr;

    HCDT_CUDA_CHECK(cudaMalloc(&d_cur_y, cur_frame.y_plane.size()));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(d_cur_y, cur_frame.y_plane.data(), cur_frame.y_plane.size(),
                                    cudaMemcpyHostToDevice, stream));
    int ref_y_stride = 0;
    int poc_per_pts = (cur_frame.codec == SourceCodecKind::H264) ? 2 : 1;
    int target_dist_last = poc_per_pts;
    if (ref_frame && !ref_frame->y_plane.empty()) {
        ref_y_stride = ref_frame->y_stride;
        HCDT_CUDA_CHECK(cudaMalloc(&d_ref_y, ref_frame->y_plane.size()));
        HCDT_CUDA_CHECK(cudaMemcpyAsync(d_ref_y, ref_frame->y_plane.data(), ref_frame->y_plane.size(),
                                        cudaMemcpyHostToDevice, stream));
        const int d_pts = cur_frame.pts_idx - ref_frame->pts_idx;
        const int d_poc = cur_frame.poc - ref_frame->poc;
        if (d_pts != 0 && d_poc != 0 && ((d_pts > 0) == (d_poc > 0))) {
            poc_per_pts = std::clamp(
                (std::abs(d_poc) + (std::abs(d_pts) >> 1)) / std::abs(d_pts), 1, 4);
        }
        if (d_pts != 0) {
            target_dist_last = std::clamp(d_pts * poc_per_pts, -256, 256);
        } else if (d_poc != 0) {
            target_dist_last = std::clamp(d_poc, -256, 256);
        }
    }
    HCDT_CUDA_CHECK(cudaMalloc(&d_b4, num_b4 * sizeof(SubBlock4x4Meta)));
    HCDT_CUDA_CHECK(cudaMemcpyAsync(d_b4, cur_frame.blocks_4x4.data(),
                                    num_b4 * sizeof(SubBlock4x4Meta),
                                    cudaMemcpyHostToDevice, stream));
    if (static_cast<int>(cur_frame.b4_ref_dist_l0.size()) == num_b4 && num_b4 > 0) {
        HCDT_CUDA_CHECK(cudaMalloc(&d_dist_l0, static_cast<size_t>(num_b4)));
        HCDT_CUDA_CHECK(cudaMemcpyAsync(d_dist_l0, cur_frame.b4_ref_dist_l0.data(),
                                        static_cast<size_t>(num_b4),
                                        cudaMemcpyHostToDevice, stream));
    }
    HCDT_CUDA_CHECK(cudaMalloc(&d_feats, num_sb * sizeof(SuperblockExtractedFeatures)));

    gpu_extract_frame_sb_features_device(
        device_id, stream,
        d_cur_y, cur_frame.y_stride,
        d_ref_y, ref_y_stride,
        cur_frame.width, cur_frame.height,
        cur_frame.b4_cols, cur_frame.b4_rows,
        cur_frame.sb_cols, cur_frame.sb_rows,
        base_vp9_qindex,
        d_b4, d_feats,
        d_dist_l0, target_dist_last, poc_per_pts,
        static_cast<int>(cur_frame.codec));

    HCDT_CUDA_CHECK(cudaMemcpyAsync(out_sb_feats.data(), d_feats,
                                    num_sb * sizeof(SuperblockExtractedFeatures),
                                    cudaMemcpyDeviceToHost, stream));
    HCDT_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaFree(d_feats);
    if (d_dist_l0) cudaFree(d_dist_l0);
    cudaFree(d_b4);
    if (d_ref_y) cudaFree(d_ref_y);
    cudaFree(d_cur_y);
}

bool run_cuda_vp9_dsp_bitexact_selftest(int device_id) {
    HCDT_CUDA_CHECK(cudaSetDevice(device_id));
    vp9_rtcd();
    vpx_dsp_rtcd();
    vp9_init_intra_predictors();

    std::mt19937 rng(20261113);
    std::uniform_int_distribution<int> diff_dist(-200, 200);
    std::uniform_int_distribution<int> dq_dist(-320, 320);
    std::uniform_int_distribution<int> px_dist(0, 255);

    std::vector<int16_t> h_diff(32 * 32);
    std::vector<int16_t> h_dq(32 * 32);
    for (int i = 0; i < 1024; ++i) {
        h_diff[i] = static_cast<int16_t>(diff_dist(rng));
        // Keep high frequencies modest so 16-bit inverse stages obey valid VP9 bitstream range
        h_dq[i] = static_cast<int16_t>(dq_dist(rng) / (1 + (i / 32) + (i % 32)));
    }

    std::vector<uint8_t> h_recon4_init(4 * 16), h_recon8_init(4 * 64), h_recon16_init(4 * 256), h_recon32_init(1024);
    for (auto& x : h_recon4_init)  x = static_cast<uint8_t>(px_dist(rng));
    for (auto& x : h_recon8_init)  x = static_cast<uint8_t>(px_dist(rng));
    for (auto& x : h_recon16_init) x = static_cast<uint8_t>(px_dist(rng));
    for (auto& x : h_recon32_init) x = static_cast<uint8_t>(px_dist(rng));

    const int ref_stride = 96;
    std::vector<uint8_t> h_ref_ext(96 * 96);
    for (auto& x : h_ref_ext) x = static_cast<uint8_t>(px_dist(rng));

    const int intra_stride = 128;
    std::vector<uint8_t> h_intra_canvas(128 * 128);
    for (auto& x : h_intra_canvas) x = static_cast<uint8_t>(px_dist(rng));

    int total_intra_px = 0;
    for (int tx = 0; tx < 4; ++tx) total_intra_px += 10 * (4 << tx) * (4 << tx);

    int16_t *d_diff = nullptr, *d_dq = nullptr;
    int16_t *d_fht4 = nullptr, *d_fht8 = nullptr, *d_fht16 = nullptr, *d_fdct32 = nullptr;
    uint8_t *d_recon4 = nullptr, *d_recon8 = nullptr, *d_recon16 = nullptr, *d_recon32 = nullptr;
    uint8_t *d_ref_ext = nullptr, *d_mc_out = nullptr;
    uint8_t *d_intra_canvas = nullptr, *d_intra_out = nullptr;

    HCDT_CUDA_CHECK(cudaMalloc(&d_diff, 1024 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_dq, 1024 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_fht4, 4 * 16 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_fht8, 4 * 64 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_fht16, 4 * 256 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_fdct32, 1024 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_recon4, h_recon4_init.size()));
    HCDT_CUDA_CHECK(cudaMalloc(&d_recon8, h_recon8_init.size()));
    HCDT_CUDA_CHECK(cudaMalloc(&d_recon16, h_recon16_init.size()));
    HCDT_CUDA_CHECK(cudaMalloc(&d_recon32, h_recon32_init.size()));
    HCDT_CUDA_CHECK(cudaMalloc(&d_ref_ext, h_ref_ext.size()));
    HCDT_CUDA_CHECK(cudaMalloc(&d_mc_out, 4 * 256));
    HCDT_CUDA_CHECK(cudaMalloc(&d_intra_canvas, h_intra_canvas.size()));
    HCDT_CUDA_CHECK(cudaMalloc(&d_intra_out, total_intra_px));

    HCDT_CUDA_CHECK(cudaMemcpy(d_diff, h_diff.data(), 1024 * sizeof(int16_t), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_dq, h_dq.data(), 1024 * sizeof(int16_t), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon4, h_recon4_init.data(), h_recon4_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon8, h_recon8_init.data(), h_recon8_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon16, h_recon16_init.data(), h_recon16_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon32, h_recon32_init.data(), h_recon32_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_ref_ext, h_ref_ext.data(), h_ref_ext.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_intra_canvas, h_intra_canvas.data(), h_intra_canvas.size(), cudaMemcpyHostToDevice));

    kernel_dsp_bitexact_test<<<1, 1>>>(
        d_diff, d_fht4, d_fht8, d_fht16, d_fdct32,
        d_dq, d_recon4, d_recon8, d_recon16, d_recon32,
        d_ref_ext, ref_stride, d_mc_out,
        d_intra_canvas, intra_stride, d_intra_out);
    HCDT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int16_t> g_fht4(64), g_fht8(256), g_fht16(1024), g_fdct32(1024);
    std::vector<uint8_t> g_recon4(64), g_recon8(256), g_recon16(1024), g_recon32(1024);
    std::vector<uint8_t> g_mc(4 * 256), g_intra(total_intra_px);

    HCDT_CUDA_CHECK(cudaMemcpy(g_fht4.data(), d_fht4, 64 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_fht8.data(), d_fht8, 256 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_fht16.data(), d_fht16, 1024 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_fdct32.data(), d_fdct32, 1024 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_recon4.data(), d_recon4, 64, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_recon8.data(), d_recon8, 256, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_recon16.data(), d_recon16, 1024, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_recon32.data(), d_recon32, 1024, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_mc.data(), d_mc_out, 4 * 256, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(g_intra.data(), d_intra_out, total_intra_px, cudaMemcpyDeviceToHost));

    // Cooperative CTA-64 <<<1, 64>>> bit-exactness verification across all 4 cta64 helpers!
    constexpr int kTotalQuantCoeffs = 16 + 64 + 256 + 1024;
    uint8_t *d_mc64_out = nullptr, *d_mc_paths_out = nullptr;
    int16_t *d_q_cta = nullptr, *d_dq_cta = nullptr, *d_q_ref = nullptr, *d_dq_ref = nullptr;
    uint16_t *d_nz_cta = nullptr, *d_nz_ref = nullptr;
    HCDT_CUDA_CHECK(cudaMalloc(&d_mc64_out, 64 * 64));
    HCDT_CUDA_CHECK(cudaMalloc(&d_mc_paths_out, 3 * 256));
    HCDT_CUDA_CHECK(cudaMalloc(&d_q_cta, kTotalQuantCoeffs * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_dq_cta, kTotalQuantCoeffs * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_q_ref, kTotalQuantCoeffs * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_dq_ref, kTotalQuantCoeffs * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_nz_cta, 4 * sizeof(uint16_t)));
    HCDT_CUDA_CHECK(cudaMalloc(&d_nz_ref, 4 * sizeof(uint16_t)));

    HCDT_CUDA_CHECK(cudaMemset(d_fht4, 0, 4 * 16 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMemset(d_fht8, 0, 4 * 64 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMemset(d_fht16, 0, 4 * 256 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMemset(d_fdct32, 0, 1024 * sizeof(int16_t)));
    HCDT_CUDA_CHECK(cudaMemset(d_mc_out, 0, 4 * 256));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon4, h_recon4_init.data(), h_recon4_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon8, h_recon8_init.data(), h_recon8_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon16, h_recon16_init.data(), h_recon16_init.size(), cudaMemcpyHostToDevice));
    HCDT_CUDA_CHECK(cudaMemcpy(d_recon32, h_recon32_init.data(), h_recon32_init.size(), cudaMemcpyHostToDevice));

    kernel_dsp_cta64_bitexact_test<<<1, 64>>>(
        d_diff, d_fht4, d_fht8, d_fht16, d_fdct32,
        d_dq, d_recon4, d_recon8, d_recon16, d_recon32,
        d_ref_ext, ref_stride,
        d_mc_out, d_mc64_out, d_mc_paths_out,
        d_q_cta, d_dq_cta, d_nz_cta,
        d_q_ref, d_dq_ref, d_nz_ref);
    HCDT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int16_t> c64_fht4(64), c64_fht8(256), c64_fht16(1024), c64_fdct32(1024);
    std::vector<uint8_t> c64_recon4(64), c64_recon8(256), c64_recon16(1024), c64_recon32(1024);
    std::vector<uint8_t> c64_mc16(4 * 256), c64_mc64(64 * 64), c64_mc_paths(3 * 256);
    std::vector<int16_t> c64_q(kTotalQuantCoeffs), c64_dq(kTotalQuantCoeffs);
    std::vector<int16_t> ref_q(kTotalQuantCoeffs), ref_dq(kTotalQuantCoeffs);
    std::vector<uint16_t> c64_nz(4), ref_nz(4);

    HCDT_CUDA_CHECK(cudaMemcpy(c64_fht4.data(), d_fht4, 64 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_fht8.data(), d_fht8, 256 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_fht16.data(), d_fht16, 1024 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_fdct32.data(), d_fdct32, 1024 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_recon4.data(), d_recon4, 64, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_recon8.data(), d_recon8, 256, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_recon16.data(), d_recon16, 1024, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_recon32.data(), d_recon32, 1024, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_mc16.data(), d_mc_out, 4 * 256, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_mc64.data(), d_mc64_out, 64 * 64, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_mc_paths.data(), d_mc_paths_out, 3 * 256, cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_q.data(), d_q_cta, kTotalQuantCoeffs * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_dq.data(), d_dq_cta, kTotalQuantCoeffs * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(ref_q.data(), d_q_ref, kTotalQuantCoeffs * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(ref_dq.data(), d_dq_ref, kTotalQuantCoeffs * sizeof(int16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(c64_nz.data(), d_nz_cta, 4 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    HCDT_CUDA_CHECK(cudaMemcpy(ref_nz.data(), d_nz_ref, 4 * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    cudaFree(d_mc64_out); cudaFree(d_mc_paths_out);
    cudaFree(d_q_cta); cudaFree(d_dq_cta); cudaFree(d_q_ref); cudaFree(d_dq_ref);
    cudaFree(d_nz_cta); cudaFree(d_nz_ref);

    cudaFree(d_diff); cudaFree(d_dq);
    cudaFree(d_fht4); cudaFree(d_fht8); cudaFree(d_fht16); cudaFree(d_fdct32);
    cudaFree(d_recon4); cudaFree(d_recon8); cudaFree(d_recon16); cudaFree(d_recon32);
    cudaFree(d_ref_ext); cudaFree(d_mc_out);
    cudaFree(d_intra_canvas); cudaFree(d_intra_out);

    int max_inv_err = 0, max_fwd_err = 0, max_mc_err = 0, max_intra_err = 0, max_cta64_err = 0;

    // Compare transforms against libvpx C reference!
    std::vector<uint8_t> c_recon4 = h_recon4_init;
    std::vector<uint8_t> c_recon8 = h_recon8_init;
    std::vector<uint8_t> c_recon16 = h_recon16_init;
    std::vector<uint8_t> c_recon32 = h_recon32_init;
    int16_t c_fdct32[1024];
    vpx_fdct32x32_c(h_diff.data(), c_fdct32, 32);
    for (int i = 0; i < 1024; ++i) max_fwd_err = std::max(max_fwd_err, std::abs(int(c_fdct32[i]) - int(g_fdct32[i])));

    vpx_idct32x32_1024_add_c(h_dq.data(), c_recon32.data(), 32);
    for (int i = 0; i < 1024; ++i) max_inv_err = std::max(max_inv_err, std::abs(int(c_recon32[i]) - int(g_recon32[i])));

    for (int t = 0; t < 4; ++t) {
        vp9_iht4x4_16_add_c(h_dq.data(), c_recon4.data() + t * 16, 4, t);
        vp9_iht8x8_64_add_c(h_dq.data(), c_recon8.data() + t * 64, 8, t);
        vp9_iht16x16_256_add_c(h_dq.data(), c_recon16.data() + t * 256, 16, t);
        for (int i = 0; i < 16; ++i)  max_inv_err = std::max(max_inv_err, std::abs(int(c_recon4[t * 16 + i]) - int(g_recon4[t * 16 + i])));
        for (int i = 0; i < 64; ++i)  max_inv_err = std::max(max_inv_err, std::abs(int(c_recon8[t * 64 + i]) - int(g_recon8[t * 64 + i])));
        for (int i = 0; i < 256; ++i) max_inv_err = std::max(max_inv_err, std::abs(int(c_recon16[t * 256 + i]) - int(g_recon16[t * 256 + i])));
    }
    int16_t c_fdct4[16], c_fdct8[64], c_fdct16[256];
    vpx_fdct4x4_c(h_diff.data(), c_fdct4, 32);
    vpx_fdct8x8_c(h_diff.data(), c_fdct8, 32);
    vpx_fdct16x16_c(h_diff.data(), c_fdct16, 32);
    for (int i = 0; i < 16; ++i)  max_fwd_err = std::max(max_fwd_err, std::abs(int(c_fdct4[i]) - int(g_fht4[i])));
    for (int i = 0; i < 64; ++i)  max_fwd_err = std::max(max_fwd_err, std::abs(int(c_fdct8[i]) - int(g_fht8[i])));
    for (int i = 0; i < 256; ++i) max_fwd_err = std::max(max_fwd_err, std::abs(int(c_fdct16[i]) - int(g_fht16[i])));

    // Compare 2D 8-tap subpixel convolve against vpx_convolve8_c!
    for (int f = 0; f < 4; ++f) {
        int sub_x = (f * 5 + 3) & 15;
        int sub_y = (f * 7 + 6) & 15;
        uint8_t c_mc[256] = {0};
        const uint8_t* pre = h_ref_ext.data() + (16 + 4 - 2) * ref_stride + (16 + 4 + 3);
        vpx_convolve8_c(pre, ref_stride, c_mc, 16, vp9_filter_kernels[f], sub_x, 16, sub_y, 16, 16, 16);
        for (int i = 0; i < 256; ++i) {
            max_mc_err = std::max(max_mc_err, std::abs(int(c_mc[i]) - int(g_mc[f * 256 + i])));
        }
    }

    // Compare all 10 Intra modes x 4 TX sizes against vp9_predict_intra_block!
    YV12_BUFFER_CONFIG fake_buf{};
    fake_buf.y_width = 128;
    fake_buf.y_height = 128;
    MODE_INFO dummy_mi{};
    MACROBLOCKD xd{};
    xd.cur_buf = &fake_buf;
    xd.above_mi = &dummy_mi;
    xd.left_mi = &dummy_mi;
    xd.mb_to_left_edge = -(4 * 8 * 8);
    xd.mb_to_top_edge = -(4 * 8 * 8);
    xd.mb_to_right_edge = 64 * 8;
    xd.mb_to_bottom_edge = 64 * 8;
    xd.plane[0].subsampling_x = 0;
    xd.plane[0].subsampling_y = 0;

    int offset = 0;
    for (int tx = 0; tx < 4; ++tx) {
        const int bs = 4 << tx;
        std::vector<uint8_t> c_intra(bs * bs, 0);
        // bwl_in = 1 -> bw = 2 (in 4x4 units), so for tx=0 (txw=1), aoff=0 -> have_right = (0+1)<2 == true!
        int bwl_in = (tx == 0) ? 1 : tx;
        const uint8_t* ref_ptr = h_intra_canvas.data() + 32 * intra_stride + 32;
        for (int mode = 0; mode < 10; ++mode) {
            vp9_predict_intra_block(&xd, bwl_in, static_cast<TX_SIZE>(tx),
                                    static_cast<PREDICTION_MODE>(mode),
                                    ref_ptr - (tx == 0 ? 0 : 0), intra_stride,
                                    c_intra.data(), bs, 0, 0, 0);
            // Wait: note in vp9_predict_intra_block, x = aoff*4 = 0, x0 = (-mb_to_left_edge >> 3) + x = 32,
            // and ref passed in is &recon[y0 * stride + x0], which IS ref_ptr!
            for (int i = 0; i < bs * bs; ++i) {
                max_intra_err = std::max(max_intra_err, std::abs(int(c_intra[i]) - int(g_intra[offset + i])));
            }
            offset += bs * bs;
        }
    }

    // Verify cooperative CTA-64 outputs against libvpx C & exact single-thread references!
    for (int i = 0; i < 64; ++i)   max_cta64_err = std::max(max_cta64_err, std::abs(int(g_fht4[i]) - int(c64_fht4[i])));
    for (int i = 0; i < 256; ++i)  max_cta64_err = std::max(max_cta64_err, std::abs(int(g_fht8[i]) - int(c64_fht8[i])));
    for (int i = 0; i < 1024; ++i) max_cta64_err = std::max(max_cta64_err, std::abs(int(g_fht16[i]) - int(c64_fht16[i])));
    for (int i = 0; i < 1024; ++i) max_cta64_err = std::max(max_cta64_err, std::abs(int(c_fdct32[i]) - int(c64_fdct32[i])));

    for (int i = 0; i < 64; ++i)   max_cta64_err = std::max(max_cta64_err, std::abs(int(c_recon4[i]) - int(c64_recon4[i])));
    for (int i = 0; i < 256; ++i)  max_cta64_err = std::max(max_cta64_err, std::abs(int(c_recon8[i]) - int(c64_recon8[i])));
    for (int i = 0; i < 1024; ++i) max_cta64_err = std::max(max_cta64_err, std::abs(int(c_recon16[i]) - int(c64_recon16[i])));
    for (int i = 0; i < 1024; ++i) max_cta64_err = std::max(max_cta64_err, std::abs(int(c_recon32[i]) - int(c64_recon32[i])));

    for (int f = 0; f < 4; ++f) {
        int sub_x = (f * 5 + 3) & 15;
        int sub_y = (f * 7 + 6) & 15;
        uint8_t c_mc[256] = {0};
        const uint8_t* pre = h_ref_ext.data() + (16 + 4 - 2) * ref_stride + (16 + 4 + 3);
        vpx_convolve8_c(pre, ref_stride, c_mc, 16, vp9_filter_kernels[f], sub_x, 16, sub_y, 16, 16, 16);
        for (int i = 0; i < 256; ++i) {
            max_cta64_err = std::max(max_cta64_err, std::abs(int(c_mc[i]) - int(c64_mc16[f * 256 + i])));
        }
    }
    {
        std::vector<uint8_t> c_mc64(64 * 64, 0);
        const uint8_t* pre64 = h_ref_ext.data() + 16 * ref_stride + 16;
        vpx_convolve8_c(pre64, ref_stride, c_mc64.data(), 64, vp9_filter_kernels[0], 11, 16, 7, 16, 64, 64);
        for (int i = 0; i < 64 * 64; ++i) {
            max_cta64_err = std::max(max_cta64_err, std::abs(int(c_mc64[i]) - int(c64_mc64[i])));
        }
        const uint8_t* pre_p = h_ref_ext.data() + (16 + 4) * ref_stride + (16 + 4);
        uint8_t c_p0[256] = {0}, c_p1[256] = {0}, c_p2[256] = {0};
        vpx_convolve8_c(pre_p, ref_stride, c_p0, 16, vp9_filter_kernels[0], 0, 16, 0, 16, 16, 16);
        vpx_convolve8_c(pre_p, ref_stride, c_p1, 16, vp9_filter_kernels[1], 9, 16, 0, 16, 16, 16);
        vpx_convolve8_c(pre_p, ref_stride, c_p2, 16, vp9_filter_kernels[2], 0, 16, 5, 16, 16, 16);
        for (int i = 0; i < 256; ++i) {
            max_cta64_err = std::max(max_cta64_err, std::abs(int(c_p0[i]) - int(c64_mc_paths[0 * 256 + i])));
            max_cta64_err = std::max(max_cta64_err, std::abs(int(c_p1[i]) - int(c64_mc_paths[1 * 256 + i])));
            max_cta64_err = std::max(max_cta64_err, std::abs(int(c_p2[i]) - int(c64_mc_paths[2 * 256 + i])));
        }
    }
    for (int i = 0; i < kTotalQuantCoeffs; ++i) {
        max_cta64_err = std::max(max_cta64_err, std::abs(int(ref_q[i]) - int(c64_q[i])));
        max_cta64_err = std::max(max_cta64_err, std::abs(int(ref_dq[i]) - int(c64_dq[i])));
    }
    for (int tx = 0; tx < 4; ++tx) {
        max_cta64_err = std::max(max_cta64_err, std::abs(int(ref_nz[tx]) - int(c64_nz[tx])));
    }

    printf("[SelfTest][GPU %d] VP9 CUDA DSP vs libvpx C Reference:\n", device_id);
    printf("  - Inverse Transforms (4x4..32x32, all DCT/ADST) max LSB diff : %d\n", max_inv_err);
    printf("  - Forward Transforms (4x4..32x32, DCT/ADST)     max coeff diff: %d\n", max_fwd_err);
    printf("  - 8-Tap 2D Subpixel Convolve (Reg/Smth/Shrp/Bi) max LSB diff : %d\n", max_mc_err);
    printf("  - All 10 Intra Modes (DC..TM, 4x4..32x32)       max LSB diff : %d\n", max_intra_err);
    printf("  - Cooperative CTA-64 (MC/FHT/Quant/IHT, 4..64)  max LSB diff : %d\n", max_cta64_err);

    return (max_inv_err == 0 && max_fwd_err == 0 && max_mc_err == 0 &&
            max_intra_err == 0 && max_cta64_err == 0);
}

} // namespace hcdt
