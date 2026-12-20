#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/quant_segment_dp.hpp"
#include "vp9_cuda_dsp.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hcdt {

namespace {

constexpr int kOracleRefBorder = 96;

template <typename T>
class ScopedDeviceBuffer {
public:
    explicit ScopedDeviceBuffer(int device_id) : device_id_(device_id) {}

    ~ScopedDeviceBuffer() {
        if (ptr_) {
            cudaSetDevice(device_id_);
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
    }

    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;

    void ensure(size_t count) {
        if (count <= cap_) return;
        HCDT_CUDA_CHECK(cudaSetDevice(device_id_));
        if (ptr_) {
            HCDT_CUDA_CHECK(cudaFree(ptr_));
            ptr_ = nullptr;
        }
        HCDT_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
        cap_ = count;
    }

    T* data() const { return ptr_; }

private:
    int device_id_ = 0;
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

// Replicates reference luma crop (crop_w x crop_h) across all 4 borders (border = 96
// plus right/bottom alignment padding) matching libvpx yv12extend.c (extend_plane).
__global__ void kernel_extend_luma_border_96(
    const uint8_t* __restrict__ src_y,
    int src_stride,
    int crop_w,
    int crop_h,
    uint8_t* __restrict__ dst_ext,
    int ext_stride,
    int ext_w,
    int ext_h,
    int border)
{
    const int ax = blockIdx.x * blockDim.x + threadIdx.x;
    const int ay = blockIdx.y * blockDim.y + threadIdx.y;
    if (ax >= ext_w || ay >= ext_h) return;

    const int ix = ax - border;
    const int iy = ay - border;
    const int cx = cuda_dsp::clamp_int_dev(ix, 0, crop_w - 1);
    const int cy = cuda_dsp::clamp_int_dev(iy, 0, crop_h - 1);
    dst_ext[ay * ext_stride + ax] = src_y[cy * src_stride + cx];
}

// Quadrant-hierarchical indexing of all 169 geometric blocks inside a 64x64 Superblock
// (strictly matching h264_invariants.cu lines 359-390 and SuperblockOracleSample contract):
//   q = 0..3 (q_r = q >> 1, q_c = q & 1)
//   sub = 0..3 (sub_r = sub >> 1, sub_c = sub & 1), idx16 = q * 4 + sub
//   [0]                : 64x64 at (0, 0)
//   [1..2]             : 64x32 at (0, 0), (32, 0) (HORZ)
//   [3..4]             : 32x64 at (0, 0), (0, 32) (VERT)
//   [5 + q]            : 32x32 ([5..8])
//   [9 + q*2 + h]      : 32x16 (h=0,1, +16*h row, [9..16])
//   [17 + q*2 + v]     : 16x32 (v=0,1, +16*v col, [17..24])
//   [25 + idx16]       : 16x16 ([25..40])
//   [41 + idx16*2 + h] : 16x8  (h=0,1, +8*h row, [41..72])
//   [73 + idx16*2 + v] : 8x16  (v=0,1, +8*v col, [73..104])
//   [105 + idx16*4+b8] : 8x8   (b8 = r8*2 + c8, [105..168])
__device__ __forceinline__ void dev_get_geom_block(
    int g, int& off_x, int& off_y, int& bw, int& bh, uint8_t& max_tx, uint8_t& out_bsize)
{
    if (g == 0) {
        off_y = 0;
        off_x = 0;
        bw = 64;
        bh = 64;
        max_tx = cuda_dsp::VP9_TX_32X32;
        out_bsize = cuda_dsp::VP9_BLOCK_64X64;
    } else if (g <= 2) {
        const int h = g - 1;
        off_y = h * 32;
        off_x = 0;
        bw = 64;
        bh = 32;
        max_tx = cuda_dsp::VP9_TX_32X32;
        out_bsize = cuda_dsp::VP9_BLOCK_64X32;
    } else if (g <= 4) {
        const int v = g - 3;
        off_y = 0;
        off_x = v * 32;
        bw = 32;
        bh = 64;
        max_tx = cuda_dsp::VP9_TX_32X32;
        out_bsize = cuda_dsp::VP9_BLOCK_32X64;
    } else if (g <= 8) {
        const int q = g - 5;
        off_y = (q >> 1) * 32;
        off_x = (q & 1) * 32;
        bw = 32;
        bh = 32;
        max_tx = cuda_dsp::VP9_TX_32X32;
        out_bsize = cuda_dsp::VP9_BLOCK_32X32;
    } else if (g <= 16) {
        const int t = g - 9;
        const int q = t >> 1;
        const int h = t & 1;
        off_y = (q >> 1) * 32 + h * 16;
        off_x = (q & 1) * 32;
        bw = 32;
        bh = 16;
        max_tx = cuda_dsp::VP9_TX_16X16;
        out_bsize = cuda_dsp::VP9_BLOCK_32X16;
    } else if (g <= 24) {
        const int t = g - 17;
        const int q = t >> 1;
        const int v = t & 1;
        off_y = (q >> 1) * 32;
        off_x = (q & 1) * 32 + v * 16;
        bw = 16;
        bh = 32;
        max_tx = cuda_dsp::VP9_TX_16X16;
        out_bsize = cuda_dsp::VP9_BLOCK_16X32;
    } else if (g <= 40) {
        const int idx16 = g - 25;
        const int q = idx16 >> 2;
        const int sub = idx16 & 3;
        off_y = (q >> 1) * 32 + (sub >> 1) * 16;
        off_x = (q & 1) * 32 + (sub & 1) * 16;
        bw = 16;
        bh = 16;
        max_tx = cuda_dsp::VP9_TX_16X16;
        out_bsize = cuda_dsp::VP9_BLOCK_16X16;
    } else if (g <= 72) {
        const int t = g - 41;
        const int idx16 = t >> 1;
        const int h = t & 1;
        const int q = idx16 >> 2;
        const int sub = idx16 & 3;
        off_y = (q >> 1) * 32 + (sub >> 1) * 16 + h * 8;
        off_x = (q & 1) * 32 + (sub & 1) * 16;
        bw = 16;
        bh = 8;
        max_tx = cuda_dsp::VP9_TX_8X8;
        out_bsize = cuda_dsp::VP9_BLOCK_16X8;
    } else if (g <= 104) {
        const int t = g - 73;
        const int idx16 = t >> 1;
        const int v = t & 1;
        const int q = idx16 >> 2;
        const int sub = idx16 & 3;
        off_y = (q >> 1) * 32 + (sub >> 1) * 16;
        off_x = (q & 1) * 32 + (sub & 1) * 16 + v * 8;
        bw = 8;
        bh = 16;
        max_tx = cuda_dsp::VP9_TX_8X8;
        out_bsize = cuda_dsp::VP9_BLOCK_8X16;
    } else {
        const int t = g - 105;
        const int idx16 = t >> 2;
        const int b8 = t & 3;
        const int q = idx16 >> 2;
        const int sub = idx16 & 3;
        off_y = (q >> 1) * 32 + (sub >> 1) * 16 + (b8 >> 1) * 8;
        off_x = (q & 1) * 32 + (sub & 1) * 16 + (b8 & 1) * 8;
        bw = 8;
        bh = 8;
        max_tx = cuda_dsp::VP9_TX_8X8;
        out_bsize = cuda_dsp::VP9_BLOCK_8X8;
    }
}

__device__ constexpr int16_t kDiamondDrQ3[9] = { 0, -2, +2,  0,  0, -4, +4,  0,  0 };
__device__ constexpr int16_t kDiamondDcQ3[9] = { 0,  0,  0, -2, +2,  0,  0, -4, +4 };

__device__ __forceinline__ int dev_scale_mv_dist(int mv_q8, int src_dist, int dst_dist) {
    if (src_dist == 0 || dst_dist == 0 || src_dist == dst_dist) {
        return cuda_dsp::clamp_int_dev(mv_q8, -8190, 8190);
    }
    int num = mv_q8 * dst_dist;
    int den = src_dist;
    if (den < 0) {
        num = -num;
        den = -den;
    }
    const int scaled = (num >= 0)
        ? ((num + (den >> 1)) / den)
        : -((-num + (den >> 1)) / den);
    return cuda_dsp::clamp_int_dev(scaled, -8190, 8190);
}

// POC-distance-scaled MV projection from source L0/L1 4x4 metadata to target VP9 reference
// temporal distance (target_dist > 0 for past LAST/GOLDEN, target_dist < 0 for future ALTREF).
__device__ __forceinline__ bool dev_project_mv_poc(
    const SubBlock4x4Meta& m,
    int d0,
    int d1,
    int target_dist,
    int& out_vx_q8,
    int& out_vy_q8)
{
    if (m.flags & SB4_FLAG_IS_INTRA) {
        out_vx_q8 = 0;
        out_vy_q8 = 0;
        return false;
    }
    const bool has_l0 = (m.flags & SB4_FLAG_HAS_L0) != 0;
    const bool has_l1 = (m.flags & SB4_FLAG_HAS_L1) != 0;
    const bool ok0 = (has_l0 || !has_l1) && (d0 != 0) && (d0 * target_dist > 0);
    const bool ok1 = has_l1 && (d1 != 0) && (d1 * target_dist > 0);

    if (ok0 && ok1) {
        const int err0 = abs(d0 - target_dist);
        const int err1 = abs(d1 - target_dist);
        const bool pick_l1 = (target_dist < 0) ? (err1 <= err0) : (err1 < err0);
        if (pick_l1) {
            out_vx_q8 = dev_scale_mv_dist(int(m.bwd_mv_x_q8), d1, target_dist);
            out_vy_q8 = dev_scale_mv_dist(int(m.bwd_mv_y_q8), d1, target_dist);
        } else {
            out_vx_q8 = dev_scale_mv_dist(int(m.mv_x_q8), d0, target_dist);
            out_vy_q8 = dev_scale_mv_dist(int(m.mv_y_q8), d0, target_dist);
        }
        return true;
    }
    if (ok0) {
        out_vx_q8 = dev_scale_mv_dist(int(m.mv_x_q8), d0, target_dist);
        out_vy_q8 = dev_scale_mv_dist(int(m.mv_y_q8), d0, target_dist);
        return true;
    }
    if (ok1) {
        out_vx_q8 = dev_scale_mv_dist(int(m.bwd_mv_x_q8), d1, target_dist);
        out_vy_q8 = dev_scale_mv_dist(int(m.bwd_mv_y_q8), d1, target_dist);
        return true;
    }
    if ((has_l0 || !has_l1) && d0 != 0) {
        out_vx_q8 = dev_scale_mv_dist(int(m.mv_x_q8), d0, target_dist);
        out_vy_q8 = dev_scale_mv_dist(int(m.mv_y_q8), d0, target_dist);
        return true;
    }
    if (has_l1 && d1 != 0) {
        out_vx_q8 = dev_scale_mv_dist(int(m.bwd_mv_x_q8), d1, target_dist);
        out_vy_q8 = dev_scale_mv_dist(int(m.bwd_mv_y_q8), d1, target_dist);
        return true;
    }
    if (target_dist < 0 && has_l1) {
        out_vx_q8 = cuda_dsp::clamp_int_dev(int(m.bwd_mv_x_q8), -8190, 8190);
        out_vy_q8 = cuda_dsp::clamp_int_dev(int(m.bwd_mv_y_q8), -8190, 8190);
    } else {
        const int sgn = (target_dist < 0) ? -1 : 1;
        out_vx_q8 = cuda_dsp::clamp_int_dev(sgn * int(m.mv_x_q8), -8190, 8190);
        out_vy_q8 = cuda_dsp::clamp_int_dev(sgn * int(m.mv_y_q8), -8190, 8190);
    }
    return true;
}

__device__ __forceinline__ float dev_mv_comp_bits_qpel(int diff_q3) {
    const int d_qpel = (diff_q3 < 0 ? -diff_q3 : diff_q3) >> 1;
    if (d_qpel == 0) return 0.60f;
    return 2.20f + 1.75f * __log2f(1.0f + static_cast<float>(d_qpel));
}

__device__ __forceinline__ float dev_inter_mode_mv_filter_bits(
    int16_t cand_row_q3,
    int16_t cand_col_q3,
    int16_t ref_row_q3,
    int16_t ref_col_q3,
    bool has_ref_mv,
    uint8_t filt,
    float ref_extra_bits = 0.0f)
{
    const float r_filt = (filt == 0) ? 0.65f : ((filt == 1) ? 1.65f : 1.85f);
    const float r_is_inter = 0.25f + ref_extra_bits;

    float r_mv = 0.0f;
    if (cand_row_q3 == 0 && cand_col_q3 == 0 && (!has_ref_mv || (ref_row_q3 == 0 && ref_col_q3 == 0))) {
        r_mv = 1.25f;
    } else if (has_ref_mv && cand_row_q3 == ref_row_q3 && cand_col_q3 == ref_col_q3) {
        r_mv = 1.45f;
    } else if (cand_row_q3 == 0 && cand_col_q3 == 0) {
        r_mv = 1.80f;
    } else {
        const int drow = int(cand_row_q3) - int(ref_row_q3);
        const int dcol = int(cand_col_q3) - int(ref_col_q3);
        r_mv = 2.60f + dev_mv_comp_bits_qpel(drow) + dev_mv_comp_bits_qpel(dcol);
    }
    return r_is_inter + r_filt + r_mv;
}

__device__ __forceinline__ float dev_compound_mode_mv_filter_bits(
    int16_t r0_q3, int16_t c0_q3, int16_t ref0_r_q3, int16_t ref0_c_q3, bool has_ref0,
    int16_t r1_q3, int16_t c1_q3, int16_t ref1_r_q3, int16_t ref1_c_q3, bool has_ref1,
    uint8_t filt)
{
    const float r_filt = (filt == 0) ? 0.65f : ((filt == 1) ? 1.65f : 1.85f);
    const float r_comp_hdr = 0.25f + 1.50f; // is_inter + comp_mode(COMPOUND_REFERENCE) + comp_ref
    const bool z0 = (r0_q3 == 0 && c0_q3 == 0);
    const bool z1 = (r1_q3 == 0 && c1_q3 == 0);
    const bool m0 = has_ref0 && (r0_q3 == ref0_r_q3 && c0_q3 == ref0_c_q3);
    const bool m1 = has_ref1 && (r1_q3 == ref1_r_q3 && c1_q3 == ref1_c_q3);

    float r_mv = 0.0f;
    if (z0 && z1) {
        r_mv = (!has_ref0 && !has_ref1) ? 1.35f : 1.85f;
    } else if (m0 && m1) {
        r_mv = 1.55f;
    } else {
        const float b0 = dev_mv_comp_bits_qpel(int(r0_q3) - int(ref0_r_q3)) +
                         dev_mv_comp_bits_qpel(int(c0_q3) - int(ref0_c_q3));
        const float b1 = dev_mv_comp_bits_qpel(int(r1_q3) - int(ref1_r_q3)) +
                         dev_mv_comp_bits_qpel(int(c1_q3) - int(ref1_c_q3));
        r_mv = 2.85f + b0 + b1;
    }
    return r_comp_hdr + r_filt + r_mv;
}

__device__ __forceinline__ float dev_tx_size_bits(uint8_t max_tx, uint8_t tx) {
    if (max_tx == 1) {
        return (tx == 0) ? 1.35f : 0.72f;
    }
    if (max_tx == 2) {
        return (tx == 0) ? 3.60f : ((tx == 1) ? 0.85f : 1.40f);
    }
    return (tx == 0) ? 5.50f : ((tx == 1) ? 0.95f : ((tx == 2) ? 3.70f : 1.25f));
}

struct OracleCtaShared {
    int32_t tbuf[1024];       // 4096 B: FDCT scratch + MC horiz (<= 2496 B) + IDCT i16 (2048 B)
    int16_t diff[1024];       // 2048 B: residual diff & dequantized coeffs
    int16_t coeff[1024];      // 2048 B: forward transform coeffs
    uint8_t pred_last[1024];  // 1024 B: 32x32 LAST predictor chunk
    uint8_t pred_alt[1024];   // 1024 B: 32x32 ALTREF predictor chunk
    uint8_t pred_work[1024];  // 1024 B: 32x32 COMPOUND / DC_PRED predictor chunk
    uint8_t recon[1024];      // 1024 B: 32x32 closed-loop reconstruction
    int32_t w_i32[8];
    float   w_f32[4];
    int16_t cand_r[12];
    int16_t cand_c[12];
    float   proxy_cost[12];
    float   sse_tx[4];
    float   rcoeff_tx[4];
    uint32_t nz_tx[4];
    float   j_tx[4];
    float   mb_filt[3];
    float   mb_tx[3];
    float   rad_cost[3];
};

__device__ __forceinline__ float dev_proxy_mc_sse_cta64(
    int tid,
    const uint8_t* __restrict__ cur_y, int y_stride,
    int valid_w, int valid_h,
    const uint8_t* __restrict__ ref_origin, int ref_stride,
    int x0, int y0, int bw, int bh,
    int mv_r_q4, int mv_c_q4,
    uint8_t* sm_pred,
    OracleCtaShared& sm)
{
    const int chunk_w = (bw < 32) ? bw : 32;
    const int chunk_h = (bh < 32) ? bh : 32;
    float total_sse = 0.0f;

    for (int cy0 = 0; cy0 < bh; cy0 += chunk_h) {
        for (int cx0 = 0; cx0 < bw; cx0 += chunk_w) {
            cuda_dsp::dev_convolve8_cta64(
                tid, ref_origin, ref_stride,
                x0 + cx0, y0 + cy0, chunk_w, chunk_h,
                mv_r_q4, mv_c_q4, 0,
                sm_pred, 32, reinterpret_cast<uint8_t*>(sm.tbuf));

            uint32_t local_sse = 0;
            const int n_px = chunk_w * chunk_h;
            for (int idx = tid; idx < n_px; idx += 64) {
                const int r = idx / chunk_w;
                const int c = idx % chunk_w;
                const int ay = y0 + cy0 + r;
                const int ax = x0 + cx0 + c;
                if (ay < valid_h && ax < valid_w) {
                    const int d = int(cur_y[ay * y_stride + ax]) - int(sm_pred[r * 32 + c]);
                    local_sse += static_cast<uint32_t>(d * d);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_sse += __shfl_down_sync(0xffffffffu, local_sse, offset);
            }
            if ((tid & 31) == 0) {
                sm.w_i32[tid >> 5] = static_cast<int32_t>(local_sse);
            }
            __syncthreads();
            total_sse += static_cast<float>(uint32_t(sm.w_i32[0]) + uint32_t(sm.w_i32[1]));
            __syncthreads();
        }
    }
    return total_sse;
}

// Cooperative 64-thread closed-loop FDCT + trellis-calibrated quant/dequant + IDCT-add + SSE
// with zero thread-local arrays (0B stack frame, 0B register spills).
__device__ __forceinline__ void dev_eval_closed_loop_tx_cta64(
    int tid,
    const uint8_t* __restrict__ cur_y,
    int y_stride,
    int valid_w,
    int valid_h,
    int abs_x,
    int abs_y,
    const uint8_t* __restrict__ pred,
    int pred_stride,
    uint8_t tx_size,
    int16_t dc_dequant,
    int16_t ac_dequant,
    uint16_t dc_round_permille,
    uint16_t ac_round_permille,
    OracleCtaShared& sm)
{
    const int ts = 4 << tx_size;
    const int n = ts * ts;

    for (int idx = tid; idx < n; idx += 64) {
        const int r = idx / ts;
        const int c = idx % ts;
        const int sy = (abs_y + r < valid_h) ? (abs_y + r) : (valid_h - 1);
        const int sx = (abs_x + c < valid_w) ? (abs_x + c) : (valid_w - 1);
        const uint8_t sv = cur_y[sy * y_stride + sx];
        const uint8_t pv = pred[r * pred_stride + c];
        sm.diff[idx] = static_cast<int16_t>(int(sv) - int(pv));
        sm.recon[idx] = pv;
    }
    __syncthreads();

    cuda_dsp::dev_fht_cta64(
        tid, sm.diff, ts, sm.coeff, tx_size, cuda_dsp::VP9_DCT_DCT, sm.tbuf);

    const bool is_32x32 = (tx_size == cuda_dsp::VP9_TX_32X32);
    const int32_t qstep_dc = is_32x32 ? max(1, int32_t(dc_dequant) / 2) : max(1, int32_t(dc_dequant));
    const int32_t qstep_ac = is_32x32 ? max(1, int32_t(ac_dequant) / 2) : max(1, int32_t(ac_dequant));
    const int32_t bias_dc = (qstep_dc * int32_t(dc_round_permille) + 500) / 1000;
    const int32_t bias_ac = (qstep_ac * int32_t(ac_round_permille) + 500) / 1000;

    uint32_t local_nz = 0;
    int local_last_nz = -1;
    float local_mag_bits = 0.0f;

    for (int i = tid; i < n; i += 64) {
        const int32_t cv = sm.coeff[i];
        const int32_t abs_c = (cv < 0) ? -cv : cv;
        const int32_t qs = (i == 0) ? qstep_dc : qstep_ac;
        const int32_t rb = (i == 0) ? bias_dc  : bias_ac;
        int32_t q = (abs_c + rb) / qs;
        if (q > 32767) q = 32767;
        const int16_t signed_q = static_cast<int16_t>(cv < 0 ? -q : q);
        const int32_t dq_raw = int32_t(signed_q) * int32_t(i == 0 ? dc_dequant : ac_dequant);
        sm.diff[i] = static_cast<int16_t>(is_32x32 ? (dq_raw / 2) : dq_raw);
        if (q != 0) {
            ++local_nz;
            local_last_nz = i;
            local_mag_bits += (q == 1) ? 2.4f : (3.5f + 1.85f * __log2f(static_cast<float>(q)));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_nz += __shfl_down_sync(0xffffffffu, local_nz, offset);
        const int other_last = __shfl_down_sync(0xffffffffu, local_last_nz, offset);
        if (other_last > local_last_nz) local_last_nz = other_last;
        local_mag_bits += __shfl_down_sync(0xffffffffu, local_mag_bits, offset);
    }
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sm.w_i32[w * 2 + 0] = static_cast<int32_t>(local_nz);
        sm.w_i32[w * 2 + 1] = local_last_nz;
        sm.w_f32[w] = local_mag_bits;
    }
    __syncthreads();

    const uint32_t total_nz = static_cast<uint32_t>(sm.w_i32[0] + sm.w_i32[2]);
    const int last_nz = (sm.w_i32[1] > sm.w_i32[3]) ? sm.w_i32[1] : sm.w_i32[3];
    const float sum_mag = sm.w_f32[0] + sm.w_f32[1];
    __syncthreads();

    if (total_nz > 0) {
        cuda_dsp::dev_iht_add_cta64(
            tid, sm.diff, sm.recon, ts, tx_size, cuda_dsp::VP9_DCT_DCT,
            reinterpret_cast<int16_t*>(sm.tbuf));
    }

    uint32_t local_sse = 0;
    for (int idx = tid; idx < n; idx += 64) {
        const int r = idx / ts;
        const int c = idx % ts;
        if (abs_y + r < valid_h && abs_x + c < valid_w) {
            const int d = int(cur_y[(abs_y + r) * y_stride + (abs_x + c)]) - int(sm.recon[idx]);
            local_sse += static_cast<uint32_t>(d * d);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sse += __shfl_down_sync(0xffffffffu, local_sse, offset);
    }
    if ((tid & 31) == 0) {
        sm.w_i32[tid >> 5] = static_cast<int32_t>(local_sse);
    }
    __syncthreads();

    if (tid == 0) {
        const float r_sub = (total_nz == 0)
            ? 0.35f
            : (0.75f + sum_mag + 0.52f * static_cast<float>((last_nz + 1) - int(total_nz)));
        sm.sse_tx[tx_size] += static_cast<float>(uint32_t(sm.w_i32[0]) + uint32_t(sm.w_i32[1]));
        sm.rcoeff_tx[tx_size] += r_sub;
        sm.nz_tx[tx_size] += total_nz;
    }
    __syncthreads();
}

__device__ __forceinline__ void dev_dc_pred_cta64(
    int tid,
    const uint8_t* __restrict__ cur_y, int y_stride,
    int frame_w, int frame_h,
    int mb_to_right_edge, int mb_to_bottom_edge,
    int ax, int ay, int bs,
    OracleCtaShared& sm)
{
    if (tid == 0) {
        const bool up_avail = (ay > 0);
        const bool left_avail = (ax > 0);
        const uint8_t* ref = cur_y + ay * y_stride + ax;
        int dc_val = 128;
        int sum_left = 0;
        if (left_avail) {
            const int ext_b = (mb_to_bottom_edge < 0 && ay + bs > frame_h)
                ? cuda_dsp::clamp_int_dev(frame_h - ay, 1, bs) : bs;
            for (int i = 0; i < bs; ++i) {
                const int ci = (i < ext_b) ? i : (ext_b - 1);
                sum_left += int(ref[ci * y_stride - 1]);
            }
        }
        int sum_up = 0;
        if (up_avail) {
            const uint8_t* above_ref = ref - y_stride;
            const int ext_r = (mb_to_right_edge < 0 && ax + bs > frame_w)
                ? cuda_dsp::clamp_int_dev(frame_w - ax, 1, bs) : bs;
            for (int i = 0; i < bs; ++i) {
                const int ci = (i < ext_r) ? i : (ext_r - 1);
                sum_up += int(above_ref[ci]);
            }
        }
        if (left_avail && up_avail) dc_val = (sum_left + sum_up + bs) / (2 * bs);
        else if (left_avail)        dc_val = (sum_left + (bs >> 1)) / bs;
        else if (up_avail)          dc_val = (sum_up + (bs >> 1)) / bs;
        sm.w_i32[0] = dc_val;
    }
    __syncthreads();
    const uint8_t fill_dc = static_cast<uint8_t>(sm.w_i32[0]);
    const int count = bs * bs;
    for (int idx = tid; idx < count; idx += 64) {
        sm.pred_work[(idx / bs) * 32 + (idx % bs)] = fill_dc;
    }
    __syncthreads();
}

__device__ __forceinline__ float dev_eval_single_ref_cand_cta64(
    int tid,
    const uint8_t* __restrict__ cur_y, int y_stride,
    int valid_w, int valid_h,
    const uint8_t* __restrict__ ref_origin, int ref_stride,
    int x0, int y0, int bw, int bh,
    int eff_mi_rows, int eff_mi_cols,
    uint8_t max_tx,
    int16_t cand_row_q3, int16_t cand_col_q3,
    int16_t pred_row_q3, int16_t pred_col_q3, bool has_ref_mv,
    uint8_t filt, float ref_extra_bits,
    int16_t dc_dequant, int16_t ac_dequant,
    uint16_t dc_round, uint16_t ac_round,
    float lambda,
    uint8_t* sm_pred,
    OracleCtaShared& sm)
{
    if (tid < 4) {
        sm.sse_tx[tid] = 0.0f;
        sm.rcoeff_tx[tid] = 0.0f;
        sm.nz_tx[tid] = 0u;
        sm.j_tx[tid] = 1e30f;
    }
    __syncthreads();

    int mv_r_q4 = 0, mv_c_q4 = 0;
    cuda_dsp::dev_clamp_mv_to_umv_border_sb(
        y0 >> 3, x0 >> 3, eff_mi_rows, eff_mi_cols,
        bw >> 3, bh >> 3, bw, bh, 0, 0,
        cand_row_q3, cand_col_q3, mv_r_q4, mv_c_q4);

    const int chunk_w = (bw < 32) ? bw : 32;
    const int chunk_h = (bh < 32) ? bh : 32;

    for (int cy0 = 0; cy0 < bh; cy0 += chunk_h) {
        for (int cx0 = 0; cx0 < bw; cx0 += chunk_w) {
            cuda_dsp::dev_convolve8_cta64(
                tid, ref_origin, ref_stride,
                x0 + cx0, y0 + cy0, chunk_w, chunk_h,
                mv_r_q4, mv_c_q4, filt,
                sm_pred, 32, reinterpret_cast<uint8_t*>(sm.tbuf));

            for (uint8_t tx = 0; tx <= max_tx; ++tx) {
                const int ts = 4 << tx;
                for (int ty = 0; ty < chunk_h; ty += ts) {
                    for (int tx_off = 0; tx_off < chunk_w; tx_off += ts) {
                        dev_eval_closed_loop_tx_cta64(
                            tid, cur_y, y_stride, valid_w, valid_h,
                            x0 + cx0 + tx_off, y0 + cy0 + ty,
                            sm_pred + ty * 32 + tx_off, 32,
                            tx, dc_dequant, ac_dequant, dc_round, ac_round, sm);
                    }
                }
            }
        }
    }

    const float r_mv_filt = dev_inter_mode_mv_filter_bits(
        cand_row_q3, cand_col_q3, pred_row_q3, pred_col_q3, has_ref_mv, filt, ref_extra_bits);

    if (tid <= max_tx) {
        const float r_skip = (sm.nz_tx[tid] == 0u) ? 0.45f : 1.15f;
        const float r_tx   = (sm.nz_tx[tid] > 0u)  ? dev_tx_size_bits(max_tx, static_cast<uint8_t>(tid)) : 0.0f;
        sm.j_tx[tid] = sm.sse_tx[tid] + lambda * (r_mv_filt + r_skip + r_tx + sm.rcoeff_tx[tid]);
    }
    __syncthreads();

    float best_j = sm.j_tx[0];
    for (uint8_t tx = 1; tx <= max_tx; ++tx) {
        if (sm.j_tx[tx] < best_j) best_j = sm.j_tx[tx];
    }
    return best_j;
}

__device__ __forceinline__ float dev_eval_compound_cand_cta64(
    int tid,
    const uint8_t* __restrict__ cur_y, int y_stride,
    int valid_w, int valid_h,
    const uint8_t* __restrict__ last_ref_origin, int last_stride,
    const uint8_t* __restrict__ alt_ref_origin, int alt_stride,
    int x0, int y0, int bw, int bh,
    int eff_mi_rows, int eff_mi_cols,
    uint8_t max_tx,
    int16_t r0_q3, int16_t c0_q3, int16_t ref0_r_q3, int16_t ref0_c_q3, bool has_ref0,
    int16_t r1_q3, int16_t c1_q3, int16_t ref1_r_q3, int16_t ref1_c_q3, bool has_ref1,
    uint8_t filt,
    int16_t dc_dequant, int16_t ac_dequant,
    uint16_t dc_round, uint16_t ac_round,
    float lambda,
    OracleCtaShared& sm)
{
    if (tid < 4) {
        sm.sse_tx[tid] = 0.0f;
        sm.rcoeff_tx[tid] = 0.0f;
        sm.nz_tx[tid] = 0u;
        sm.j_tx[tid] = 1e30f;
    }
    __syncthreads();

    int mv0_r_q4 = 0, mv0_c_q4 = 0, mv1_r_q4 = 0, mv1_c_q4 = 0;
    cuda_dsp::dev_clamp_mv_to_umv_border_sb(
        y0 >> 3, x0 >> 3, eff_mi_rows, eff_mi_cols,
        bw >> 3, bh >> 3, bw, bh, 0, 0,
        r0_q3, c0_q3, mv0_r_q4, mv0_c_q4);
    cuda_dsp::dev_clamp_mv_to_umv_border_sb(
        y0 >> 3, x0 >> 3, eff_mi_rows, eff_mi_cols,
        bw >> 3, bh >> 3, bw, bh, 0, 0,
        r1_q3, c1_q3, mv1_r_q4, mv1_c_q4);

    const int chunk_w = (bw < 32) ? bw : 32;
    const int chunk_h = (bh < 32) ? bh : 32;

    for (int cy0 = 0; cy0 < bh; cy0 += chunk_h) {
        for (int cx0 = 0; cx0 < bw; cx0 += chunk_w) {
            cuda_dsp::dev_convolve8_cta64(
                tid, last_ref_origin, last_stride,
                x0 + cx0, y0 + cy0, chunk_w, chunk_h,
                mv0_r_q4, mv0_c_q4, filt,
                sm.pred_last, 32, reinterpret_cast<uint8_t*>(sm.tbuf));

            cuda_dsp::dev_convolve8_cta64(
                tid, alt_ref_origin, alt_stride,
                x0 + cx0, y0 + cy0, chunk_w, chunk_h,
                mv1_r_q4, mv1_c_q4, filt,
                sm.pred_alt, 32, reinterpret_cast<uint8_t*>(sm.tbuf));

            const int n_px = chunk_w * chunk_h;
            for (int idx = tid; idx < n_px; idx += 64) {
                const int off = (idx / chunk_w) * 32 + (idx % chunk_w);
                sm.pred_work[off] = static_cast<uint8_t>(
                    (int(sm.pred_last[off]) + int(sm.pred_alt[off]) + 1) >> 1);
            }
            __syncthreads();

            for (uint8_t tx = 0; tx <= max_tx; ++tx) {
                const int ts = 4 << tx;
                for (int ty = 0; ty < chunk_h; ty += ts) {
                    for (int tx_off = 0; tx_off < chunk_w; tx_off += ts) {
                        dev_eval_closed_loop_tx_cta64(
                            tid, cur_y, y_stride, valid_w, valid_h,
                            x0 + cx0 + tx_off, y0 + cy0 + ty,
                            sm.pred_work + ty * 32 + tx_off, 32,
                            tx, dc_dequant, ac_dequant, dc_round, ac_round, sm);
                    }
                }
            }
        }
    }

    const float r_comp = dev_compound_mode_mv_filter_bits(
        r0_q3, c0_q3, ref0_r_q3, ref0_c_q3, has_ref0,
        r1_q3, c1_q3, ref1_r_q3, ref1_c_q3, has_ref1, filt);

    if (tid <= max_tx) {
        const float r_skip = (sm.nz_tx[tid] == 0u) ? 0.45f : 1.15f;
        const float r_tx   = (sm.nz_tx[tid] > 0u)  ? dev_tx_size_bits(max_tx, static_cast<uint8_t>(tid)) : 0.0f;
        sm.j_tx[tid] = sm.sse_tx[tid] + lambda * (r_comp + r_skip + r_tx + sm.rcoeff_tx[tid]);
    }
    __syncthreads();

    float best_j = sm.j_tx[0];
    for (uint8_t tx = 1; tx <= max_tx; ++tx) {
        if (sm.j_tx[tx] < best_j) best_j = sm.j_tx[tx];
    }
    return best_j;
}

// 1 CTA of 64 threads per (geometric_block g in [0..168], active_sb s_idx):
//   - POC-distance-scaled MV projection for LAST and ALTREF/GOLDEN (clamped [-8190, 8190])
//   - Dual-reference (LAST + ALTREF) & bidirectional COMPOUND (LAST + ALTREF) closed-loop RDO
//   - Trellis-calibrated deadzone (395/315 DC/AC normal, 430/345 boosted) + ~1.5% mi_cf tie-break
__global__ __launch_bounds__(64, 4) void kernel_eval_sb_geom_blocks(
    const uint8_t* __restrict__ cur_y,
    int y_stride,
    int valid_w,
    int valid_h,
    const uint8_t* __restrict__ last_ref_origin,
    int last_ext_stride,
    const uint8_t* __restrict__ alt_ref_origin,
    int alt_ext_stride,
    const SubBlock4x4Meta* __restrict__ blocks_4x4,
    const int8_t* __restrict__ b4_ref_dist_l0,
    const int8_t* __restrict__ b4_ref_dist_l1,
    int b4_cols,
    int sb_cols,
    int target_dist_last,
    int target_dist_alt,
    const LibvpxMiCounterfactual* __restrict__ d_mi_cf,
    int cf_cols,
    int cf_rows,
    uint8_t is_boosted_frame,
    uint8_t has_libvpx_cf,
    const int* __restrict__ active_sbs,
    int num_active_sbs,
    int qindex,
    float lambda,
    SuperblockOracleSample* __restrict__ out_samples)
{
    const int g = blockIdx.x;
    const int s_idx = blockIdx.y;
    if (g >= kNumSbGeomBlocks || s_idx >= num_active_sbs) return;

    __shared__ OracleCtaShared sm;

    const int tid = threadIdx.x;
    const int sb_idx = active_sbs[s_idx];
    const int sb_r = sb_idx / sb_cols;
    const int sb_c = sb_idx % sb_cols;

    int off_x = 0, off_y = 0, bw = 8, bh = 8;
    uint8_t max_tx = 1, g_bsize = cuda_dsp::VP9_BLOCK_8X8;
    dev_get_geom_block(g, off_x, off_y, bw, bh, max_tx, g_bsize);

    const int x0 = sb_c * 64 + off_x;
    const int y0 = sb_r * 64 + off_y;
    const int mi_r = y0 >> 3;
    const int mi_c = x0 >> 3;

    const int mi_cols = (valid_w + 7) >> 3;
    const int mi_rows = (valid_h + 7) >> 3;
    const int eff_mi_cols = mi_cols > (sb_c + 1) * 8 ? mi_cols : (sb_c + 1) * 8;
    const int eff_mi_rows = mi_rows > (sb_r + 1) * 8 ? mi_rows : (sb_r + 1) * 8;

    const bool has_cf_cell = (has_libvpx_cf != 0 && d_mi_cf != nullptr &&
                              mi_r < cf_rows && mi_c < cf_cols);
    LibvpxMiCounterfactual cf{};
    bool cf_bsize_match = false;
    if (has_cf_cell) {
        cf = d_mi_cf[mi_r * cf_cols + mi_c];
        const int r_end = cuda_dsp::clamp_int_dev(mi_r + (bh >> 3), 1, cf_rows);
        const int c_end = cuda_dsp::clamp_int_dev(mi_c + (bw >> 3), 1, cf_cols);
        bool all_match = (r_end > mi_r) && (c_end > mi_c);
        for (int rr = mi_r; rr < r_end && all_match; ++rr) {
            for (int cc = mi_c; cc < c_end; ++cc) {
                const uint8_t b = d_mi_cf[rr * cf_cols + cc].bsize;
                const bool cell_ok = (b == g_bsize) ||
                    (g_bsize == cuda_dsp::VP9_BLOCK_8X8 && b <= cuda_dsp::VP9_BLOCK_8X8);
                if (!cell_ok) {
                    all_match = false;
                    break;
                }
            }
        }
        cf_bsize_match = all_match;
    }

    // 1. Cooperative 64-thread POC-distance-scaled MV projection for LAST and ALTREF
    const int b4_r0 = y0 >> 2;
    const int b4_c0 = x0 >> 2;
    const int nb4_r = bh >> 2;
    const int nb4_c = bw >> 2;
    const int total_b4 = nb4_r * nb4_c;

    int loc_lx = 0, loc_ly = 0, loc_ax = 0, loc_ay = 0, loc_inter = 0;
    for (int k = tid; k < total_b4; k += 64) {
        const int lr = k / nb4_c;
        const int lc = k % nb4_c;
        const int b4_idx = (b4_r0 + lr) * b4_cols + (b4_c0 + lc);
        const SubBlock4x4Meta m = blocks_4x4[b4_idx];
        const int d0 = b4_ref_dist_l0 ? int(b4_ref_dist_l0[b4_idx]) : 0;
        const int d1 = b4_ref_dist_l1 ? int(b4_ref_dist_l1[b4_idx]) : 0;
        int vx0 = 0, vy0 = 0;
        if (dev_project_mv_poc(m, d0, d1, target_dist_last, vx0, vy0)) {
            loc_lx += vx0;
            loc_ly += vy0;
            loc_inter += 1;
            if (alt_ref_origin != nullptr) {
                int vx1 = 0, vy1 = 0;
                dev_project_mv_poc(m, d0, d1, target_dist_alt, vx1, vy1);
                loc_ax += vx1;
                loc_ay += vy1;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        loc_lx    += __shfl_down_sync(0xffffffffu, loc_lx, offset);
        loc_ly    += __shfl_down_sync(0xffffffffu, loc_ly, offset);
        loc_ax    += __shfl_down_sync(0xffffffffu, loc_ax, offset);
        loc_ay    += __shfl_down_sync(0xffffffffu, loc_ay, offset);
        loc_inter += __shfl_down_sync(0xffffffffu, loc_inter, offset);
    }
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sm.w_i32[w * 4 + 0] = loc_lx;
        sm.w_i32[w * 4 + 1] = loc_ly;
        sm.w_i32[w * 4 + 2] = loc_ax;
        sm.w_i32[w * 4 + 3] = loc_ay;
        sm.w_f32[w] = static_cast<float>(loc_inter);
    }
    __syncthreads();

    const int sum_lx    = sm.w_i32[0] + sm.w_i32[4];
    const int sum_ly    = sm.w_i32[1] + sm.w_i32[5];
    const int sum_ax    = sm.w_i32[2] + sm.w_i32[6];
    const int sum_ay    = sm.w_i32[3] + sm.w_i32[7];
    const int inter_cnt = static_cast<int>(sm.w_f32[0] + sm.w_f32[1]);
    __syncthreads();

    int proj_last_x_q8 = 0, proj_last_y_q8 = 0;
    int proj_alt_x_q8  = 0, proj_alt_y_q8  = 0;
    if (inter_cnt > 0) {
        const int half_cnt = inter_cnt >> 1;
        proj_last_x_q8 = cuda_dsp::clamp_int_dev(
            (sum_lx >= 0) ? ((sum_lx + half_cnt) / inter_cnt) : -((-sum_lx + half_cnt) / inter_cnt),
            -8190, 8190);
        proj_last_y_q8 = cuda_dsp::clamp_int_dev(
            (sum_ly >= 0) ? ((sum_ly + half_cnt) / inter_cnt) : -((-sum_ly + half_cnt) / inter_cnt),
            -8190, 8190);
        if (alt_ref_origin != nullptr) {
            proj_alt_x_q8 = cuda_dsp::clamp_int_dev(
                (sum_ax >= 0) ? ((sum_ax + half_cnt) / inter_cnt) : -((-sum_ax + half_cnt) / inter_cnt),
                -8190, 8190);
            proj_alt_y_q8 = cuda_dsp::clamp_int_dev(
                (sum_ay >= 0) ? ((sum_ay + half_cnt) / inter_cnt) : -((-sum_ay + half_cnt) / inter_cnt),
                -8190, 8190);
        }
    }

    // Scaled neighbor reference MVs for realistic VP9 NEARESTMV / NEWMV signaling
    int16_t pred_last_c_q3 = 0, pred_last_r_q3 = 0;
    int16_t pred_alt_c_q3  = 0, pred_alt_r_q3  = 0;
    bool has_last_ref_mv = false, has_alt_ref_mv = false;
    int nb_idx = -1;
    if (b4_c0 > 0 && !(blocks_4x4[b4_r0 * b4_cols + (b4_c0 - 1)].flags & SB4_FLAG_IS_INTRA)) {
        nb_idx = b4_r0 * b4_cols + (b4_c0 - 1);
    } else if (b4_r0 > 0 && !(blocks_4x4[(b4_r0 - 1) * b4_cols + b4_c0].flags & SB4_FLAG_IS_INTRA)) {
        nb_idx = (b4_r0 - 1) * b4_cols + b4_c0;
    }
    if (nb_idx >= 0) {
        const SubBlock4x4Meta mn = blocks_4x4[nb_idx];
        const int nd0 = b4_ref_dist_l0 ? int(b4_ref_dist_l0[nb_idx]) : 0;
        const int nd1 = b4_ref_dist_l1 ? int(b4_ref_dist_l1[nb_idx]) : 0;
        int nvx = 0, nvy = 0;
        if (dev_project_mv_poc(mn, nd0, nd1, target_dist_last, nvx, nvy)) {
            pred_last_c_q3 = static_cast<int16_t>(cuda_dsp::clamp_int_dev(nvx & ~1, -8190, 8190) & ~1);
            pred_last_r_q3 = static_cast<int16_t>(cuda_dsp::clamp_int_dev(nvy & ~1, -8190, 8190) & ~1);
            has_last_ref_mv = true;
        }
        if (alt_ref_origin != nullptr && dev_project_mv_poc(mn, nd0, nd1, target_dist_alt, nvx, nvy)) {
            pred_alt_c_q3 = static_cast<int16_t>(cuda_dsp::clamp_int_dev(nvx & ~1, -8190, 8190) & ~1);
            pred_alt_r_q3 = static_cast<int16_t>(cuda_dsp::clamp_int_dev(nvy & ~1, -8190, 8190) & ~1);
            has_alt_ref_mv = true;
        }
    }

    const int16_t dc_dequant = cuda_dsp::kVp9DcQlookup[qindex & 255];
    const int16_t ac_dequant = cuda_dsp::kVp9AcQlookup[qindex & 255];
    const uint16_t dc_round = is_boosted_frame ? 430u : 395u;
    const uint16_t ac_round = is_boosted_frame ? 345u : 315u;

    if (tid < 3) {
        sm.mb_filt[tid] = 1e30f;
        sm.mb_tx[tid] = 1e30f;
    }
    __syncthreads();

    float best_g = 1e30f;
    float best_tx32 = 1e30f;

    // 2. Single-LAST 9-pt qpel diamond (+ optional mi_cf anchor MV) proxy search
    const int base_last_c_q3 = cuda_dsp::clamp_int_dev(proj_last_x_q8 & ~1, -8190, 8190) & ~1;
    const int base_last_r_q3 = cuda_dsp::clamp_int_dev(proj_last_y_q8 & ~1, -8190, 8190) & ~1;

    if (tid < 9) {
        sm.cand_r[tid] = static_cast<int16_t>(
            cuda_dsp::clamp_int_dev(base_last_r_q3 + int(kDiamondDrQ3[tid]), -8190, 8190) & ~1);
        sm.cand_c[tid] = static_cast<int16_t>(
            cuda_dsp::clamp_int_dev(base_last_c_q3 + int(kDiamondDcQ3[tid]), -8190, 8190) & ~1);
    }
    if (tid == 0) {
        int n_pts = 9;
        if (has_cf_cell) {
            const int16_t cfr = static_cast<int16_t>(cuda_dsp::clamp_int_dev(int(cf.mv0_row_q3), -8190, 8190));
            const int16_t cfc = static_cast<int16_t>(cuda_dsp::clamp_int_dev(int(cf.mv0_col_q3), -8190, 8190));
            if (cfr != sm.cand_r[0] || cfc != sm.cand_c[0]) {
                sm.cand_r[n_pts] = cfr;
                sm.cand_c[n_pts] = cfc;
                ++n_pts;
            }
        }
        sm.w_i32[7] = n_pts;
    }
    __syncthreads();
    const int num_last_pts = sm.w_i32[7];

    for (int pt = 0; pt < num_last_pts; ++pt) {
        int mv_r_q4 = 0, mv_c_q4 = 0;
        cuda_dsp::dev_clamp_mv_to_umv_border_sb(
            mi_r, mi_c, eff_mi_rows, eff_mi_cols,
            bw >> 3, bh >> 3, bw, bh, 0, 0,
            sm.cand_r[pt], sm.cand_c[pt], mv_r_q4, mv_c_q4);
        const float sse_mc = dev_proxy_mc_sse_cta64(
            tid, cur_y, y_stride, valid_w, valid_h,
            last_ref_origin, last_ext_stride, x0, y0, bw, bh,
            mv_r_q4, mv_c_q4, sm.pred_last, sm);
        if (tid == 0) {
            const float r_mv0 = dev_inter_mode_mv_filter_bits(
                sm.cand_r[pt], sm.cand_c[pt], pred_last_r_q3, pred_last_c_q3, has_last_ref_mv, 0, 0.0f);
            sm.proxy_cost[pt] = sse_mc + lambda * r_mv0;
        }
        __syncthreads();
    }

    int best_pt_r1 = 0;
    for (int pt = 1; pt < 5; ++pt) {
        if (sm.proxy_cost[pt] < sm.proxy_cost[best_pt_r1]) best_pt_r1 = pt;
    }
    int best_pt_r2 = best_pt_r1;
    for (int pt = 5; pt < 9; ++pt) {
        if (sm.proxy_cost[pt] < sm.proxy_cost[best_pt_r2]) best_pt_r2 = pt;
    }
    int best_pt_last = best_pt_r2;
    for (int pt = 9; pt < num_last_pts; ++pt) {
        if (sm.proxy_cost[pt] < sm.proxy_cost[best_pt_last]) best_pt_last = pt;
    }

    const int16_t best_last_r_q3 = sm.cand_r[best_pt_last];
    const int16_t best_last_c_q3 = sm.cand_c[best_pt_last];
    uint8_t best_last_filt = 0;
    float best_last_cost = 1e30f;

    for (uint8_t filt = 0; filt < 3; ++filt) {
        const float cand_j = dev_eval_single_ref_cand_cta64(
            tid, cur_y, y_stride, valid_w, valid_h,
            last_ref_origin, last_ext_stride, x0, y0, bw, bh, eff_mi_rows, eff_mi_cols,
            max_tx, best_last_r_q3, best_last_c_q3,
            pred_last_r_q3, pred_last_c_q3, has_last_ref_mv, filt, 0.0f,
            dc_dequant, ac_dequant, dc_round, ac_round, lambda, sm.pred_last, sm);

        if (cand_j < best_last_cost) {
            best_last_cost = cand_j;
            best_last_filt = filt;
        }
        if (cand_j < best_g) best_g = cand_j;
        if (g >= 5 && g <= 8 && sm.j_tx[3] < best_tx32) best_tx32 = sm.j_tx[3];
        if (g >= 25 && g <= 40) {
            if (tid == 0) {
                if (cand_j < sm.mb_filt[filt]) sm.mb_filt[filt] = cand_j;
                for (int tx = 0; tx < 3; ++tx) {
                    if (sm.j_tx[tx] < sm.mb_tx[tx]) sm.mb_tx[tx] = sm.j_tx[tx];
                }
            }
            __syncthreads();
        }
    }

    if (tid < 3) sm.rad_cost[tid] = best_last_cost;
    __syncthreads();

    if (g >= 25 && g <= 40) {
        #pragma unroll 1
        for (int rk = 0; rk < 3; ++rk) {
            const int rpt  = (rk == 0) ? 0 : ((rk == 1) ? best_pt_r1 : best_pt_r2);
            const int prev = (rk == 1) ? 0 : best_pt_r1;
            float c_rk = best_last_cost;
            if (rk > 0 && rpt == prev) {
                c_rk = sm.rad_cost[rk - 1];
            } else if (rpt != best_pt_last) {
                c_rk = dev_eval_single_ref_cand_cta64(
                    tid, cur_y, y_stride, valid_w, valid_h,
                    last_ref_origin, last_ext_stride, x0, y0, bw, bh, eff_mi_rows, eff_mi_cols,
                    max_tx, sm.cand_r[rpt], sm.cand_c[rpt],
                    pred_last_r_q3, pred_last_c_q3, has_last_ref_mv, best_last_filt, 0.0f,
                    dc_dequant, ac_dequant, dc_round, ac_round, lambda, sm.pred_last, sm);
            }
            if (rk > 0 && sm.rad_cost[rk - 1] < c_rk) c_rk = sm.rad_cost[rk - 1];
            if (tid == 0) sm.rad_cost[rk] = c_rk;
            __syncthreads();
            if (c_rk < best_g) best_g = c_rk;
        }
    }

    // 3. Dual-Reference Single-ALTREF/GOLDEN & Bidirectional COMPOUND (LAST + ALTREF) RDO
    if (alt_ref_origin != nullptr) {
        const int base_alt_c_q3 = cuda_dsp::clamp_int_dev(proj_alt_x_q8 & ~1, -8190, 8190) & ~1;
        const int base_alt_r_q3 = cuda_dsp::clamp_int_dev(proj_alt_y_q8 & ~1, -8190, 8190) & ~1;

        if (tid < 9) {
            sm.cand_r[tid] = static_cast<int16_t>(
                cuda_dsp::clamp_int_dev(base_alt_r_q3 + int(kDiamondDrQ3[tid]), -8190, 8190) & ~1);
            sm.cand_c[tid] = static_cast<int16_t>(
                cuda_dsp::clamp_int_dev(base_alt_c_q3 + int(kDiamondDcQ3[tid]), -8190, 8190) & ~1);
        }
        if (tid == 0) {
            int n_alt = 9;
            if (base_alt_r_q3 > 4 || base_alt_r_q3 < -4 || base_alt_c_q3 > 4 || base_alt_c_q3 < -4) {
                sm.cand_r[n_alt] = 0;
                sm.cand_c[n_alt] = 0;
                ++n_alt;
            }
            if (has_cf_cell) {
                const bool use_mv1 = (cf.is_compound != 0 || cf.mv1_row_q3 != 0 || cf.mv1_col_q3 != 0);
                const int16_t cfr = static_cast<int16_t>(
                    cuda_dsp::clamp_int_dev(int(use_mv1 ? cf.mv1_row_q3 : cf.mv0_row_q3), -8190, 8190));
                const int16_t cfc = static_cast<int16_t>(
                    cuda_dsp::clamp_int_dev(int(use_mv1 ? cf.mv1_col_q3 : cf.mv0_col_q3), -8190, 8190));
                if (cfr != sm.cand_r[0] || cfc != sm.cand_c[0]) {
                    sm.cand_r[n_alt] = cfr;
                    sm.cand_c[n_alt] = cfc;
                    ++n_alt;
                }
            }
            sm.w_i32[7] = n_alt;
        }
        __syncthreads();
        const int num_alt_pts = sm.w_i32[7];

        #pragma unroll 1
        for (int pt = 0; pt < num_alt_pts; ++pt) {
            int mv_r_q4 = 0, mv_c_q4 = 0;
            cuda_dsp::dev_clamp_mv_to_umv_border_sb(
                mi_r, mi_c, eff_mi_rows, eff_mi_cols,
                bw >> 3, bh >> 3, bw, bh, 0, 0,
                sm.cand_r[pt], sm.cand_c[pt], mv_r_q4, mv_c_q4);
            const float sse_mc = dev_proxy_mc_sse_cta64(
                tid, cur_y, y_stride, valid_w, valid_h,
                alt_ref_origin, alt_ext_stride, x0, y0, bw, bh,
                mv_r_q4, mv_c_q4, sm.pred_alt, sm);
            if (tid == 0) {
                const float r_mv1 = dev_inter_mode_mv_filter_bits(
                    sm.cand_r[pt], sm.cand_c[pt], pred_alt_r_q3, pred_alt_c_q3, has_alt_ref_mv, 0, 0.85f);
                sm.proxy_cost[pt] = sse_mc + lambda * r_mv1;
            }
            __syncthreads();
        }

        int best_pt_alt = 0;
        for (int pt = 1; pt < num_alt_pts; ++pt) {
            if (sm.proxy_cost[pt] < sm.proxy_cost[best_pt_alt]) best_pt_alt = pt;
        }
        const int16_t best_alt_r_q3 = sm.cand_r[best_pt_alt];
        const int16_t best_alt_c_q3 = sm.cand_c[best_pt_alt];
        uint8_t best_alt_filt = 0;
        float best_alt_cost = 1e30f;

        #pragma unroll 1
        for (uint8_t filt = 0; filt < 3; ++filt) {
            const float cand_j = dev_eval_single_ref_cand_cta64(
                tid, cur_y, y_stride, valid_w, valid_h,
                alt_ref_origin, alt_ext_stride, x0, y0, bw, bh, eff_mi_rows, eff_mi_cols,
                max_tx, best_alt_r_q3, best_alt_c_q3,
                pred_alt_r_q3, pred_alt_c_q3, has_alt_ref_mv, filt, 0.85f,
                dc_dequant, ac_dequant, dc_round, ac_round, lambda, sm.pred_alt, sm);

            if (cand_j < best_alt_cost) {
                best_alt_cost = cand_j;
                best_alt_filt = filt;
            }
            if (cand_j < best_g) best_g = cand_j;
            if (g >= 5 && g <= 8 && sm.j_tx[3] < best_tx32) best_tx32 = sm.j_tx[3];
            if (g >= 25 && g <= 40) {
                if (tid == 0) {
                    if (cand_j < sm.mb_filt[filt]) sm.mb_filt[filt] = cand_j;
                    for (int tx = 0; tx < 3; ++tx) {
                        if (sm.j_tx[tx] < sm.mb_tx[tx]) sm.mb_tx[tx] = sm.j_tx[tx];
                    }
                }
                __syncthreads();
            }
        }

        // Bidirectional COMPOUND (LAST + ALTREF): (pred_last + pred_alt + 1) >> 1
        const int n_comp = (has_cf_cell && cf.is_compound != 0) ? 4 : 3;
        #pragma unroll 1
        for (int ck = 0; ck < n_comp; ++ck) {
            int16_t r0_c = best_last_r_q3, c0_c = best_last_c_q3;
            int16_t r1_c = best_alt_r_q3,  c1_c = best_alt_c_q3;
            uint8_t filt = static_cast<uint8_t>(ck);
            if (ck < 3) {
                const bool eval_f = (g >= 25 && g <= 40) ||
                                    (filt == best_last_filt) ||
                                    (filt == best_alt_filt);
                if (!eval_f) continue;
            } else {
                r0_c = static_cast<int16_t>(cuda_dsp::clamp_int_dev(int(cf.mv0_row_q3), -8190, 8190));
                c0_c = static_cast<int16_t>(cuda_dsp::clamp_int_dev(int(cf.mv0_col_q3), -8190, 8190));
                r1_c = static_cast<int16_t>(cuda_dsp::clamp_int_dev(int(cf.mv1_row_q3), -8190, 8190));
                c1_c = static_cast<int16_t>(cuda_dsp::clamp_int_dev(int(cf.mv1_col_q3), -8190, 8190));
                filt = (cf.interp_filter <= 2) ? cf.interp_filter : 0u;
                if (r0_c == best_last_r_q3 && c0_c == best_last_c_q3 &&
                    r1_c == best_alt_r_q3  && c1_c == best_alt_c_q3) continue;
            }

            const float comp_j = dev_eval_compound_cand_cta64(
                tid, cur_y, y_stride, valid_w, valid_h,
                last_ref_origin, last_ext_stride, alt_ref_origin, alt_ext_stride,
                x0, y0, bw, bh, eff_mi_rows, eff_mi_cols, max_tx,
                r0_c, c0_c, pred_last_r_q3, pred_last_c_q3, has_last_ref_mv,
                r1_c, c1_c, pred_alt_r_q3,  pred_alt_c_q3,  has_alt_ref_mv,
                filt, dc_dequant, ac_dequant, dc_round, ac_round, lambda, sm);

            if (comp_j < best_g) best_g = comp_j;
            if (g >= 5 && g <= 8 && sm.j_tx[3] < best_tx32) best_tx32 = sm.j_tx[3];
            if (g >= 25 && g <= 40) {
                if (tid == 0) {
                    if (comp_j < sm.mb_filt[filt]) sm.mb_filt[filt] = comp_j;
                    for (int tx = 0; tx < 3; ++tx) {
                        if (sm.j_tx[tx] < sm.mb_tx[tx]) sm.mb_tx[tx] = sm.j_tx[tx];
                    }
                }
                __syncthreads();
            }
        }
    }

    // 4. DC_PRED intra fallback across valid TX sizes
    if (tid < 4) {
        sm.sse_tx[tid] = 0.0f;
        sm.rcoeff_tx[tid] = 0.0f;
        sm.nz_tx[tid] = 0u;
        sm.j_tx[tid] = 1e30f;
    }
    __syncthreads();

    const int mb_to_right_edge  = ((eff_mi_cols * 8) - (x0 + bw)) * 8;
    const int mb_to_bottom_edge = ((eff_mi_rows * 8) - (y0 + bh)) * 8;

    for (uint8_t tx = 0; tx <= max_tx; ++tx) {
        const int ts = 4 << tx;
        for (int ty = 0; ty < bh; ty += ts) {
            for (int tx_off = 0; tx_off < bw; tx_off += ts) {
                dev_dc_pred_cta64(
                    tid, cur_y, y_stride, eff_mi_cols * 8, eff_mi_rows * 8,
                    mb_to_right_edge, mb_to_bottom_edge, x0 + tx_off, y0 + ty, ts, sm);
                dev_eval_closed_loop_tx_cta64(
                    tid, cur_y, y_stride, valid_w, valid_h,
                    x0 + tx_off, y0 + ty, sm.pred_work, 32,
                    tx, dc_dequant, ac_dequant, dc_round, ac_round, sm);
            }
        }
    }

    if (tid <= max_tx) {
        const float r_skip = (sm.nz_tx[tid] == 0u) ? 0.55f : 1.10f;
        const float r_tx   = (sm.nz_tx[tid] > 0u)  ? dev_tx_size_bits(max_tx, static_cast<uint8_t>(tid)) : 0.0f;
        sm.j_tx[tid] = sm.sse_tx[tid] + lambda * (4.50f + r_skip + r_tx + sm.rcoeff_tx[tid]);
    }
    __syncthreads();

    for (uint8_t tx = 0; tx <= max_tx; ++tx) {
        if (sm.j_tx[tx] < best_g) best_g = sm.j_tx[tx];
    }
    if (g >= 5 && g <= 8 && sm.j_tx[3] < best_tx32) best_tx32 = sm.j_tx[3];

    // 5. Commit closed-loop RD outputs + rate-scaled (~0.35 bit) counterfactual tie-break
    if (tid == 0) {
        SuperblockOracleSample& smp = out_samples[s_idx];

        if (has_cf_cell && cf_bsize_match) {
            best_g = fmaxf(0.0f, best_g - 0.35f * lambda);
        }
        smp.geom_best_rd_cost[g] = best_g;

        if (g >= 5 && g <= 8) {
            const int q = g - 5;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                float norm_tx32 = best_tx32 * 0.25f;
                if (has_libvpx_cf != 0 && d_mi_cf != nullptr) {
                    const int sr = sb_r * 8 + (q >> 1) * 4 + (sub >> 1) * 2;
                    const int sc = sb_c * 8 + (q & 1) * 4 + (sub & 1) * 2;
                    if (sr < cf_rows && sc < cf_cols &&
                        d_mi_cf[sr * cf_cols + sc].tx_size == cuda_dsp::VP9_TX_32X32) {
                        norm_tx32 = fmaxf(0.0f, norm_tx32 - 0.25f * lambda);
                    }
                }
                smp.mb_tx_rd_cost[q * 4 + sub][3] = norm_tx32;
            }
        }

        if (g >= 25 && g <= 40) {
            const int idx16 = g - 25;
            for (int tx = 0; tx < 3; ++tx) {
                if (sm.j_tx[tx] < sm.mb_tx[tx]) sm.mb_tx[tx] = sm.j_tx[tx];
            }
            if (has_cf_cell) {
                if (cf.interp_filter < 3) sm.mb_filt[cf.interp_filter] *= 0.985f;
                if (cf.tx_size < 3)       sm.mb_tx[cf.tx_size] *= 0.985f;
            }
            for (int f = 0; f < 3; ++f)  smp.mb_filter_rd_cost[idx16][f] = sm.mb_filt[f];
            for (int tx = 0; tx < 3; ++tx) smp.mb_tx_rd_cost[idx16][tx]  = sm.mb_tx[tx];

            smp.mb_radius_rd_cost[idx16][0] = sm.rad_cost[0];
            smp.mb_radius_rd_cost[idx16][1] = sm.rad_cost[1] + 0.15f * lambda;
            smp.mb_radius_rd_cost[idx16][2] = sm.rad_cost[2] + 0.35f * lambda;

            const int hf_u8 = cuda_dsp::clamp_int_dev(
                static_cast<int>(smp.feats.mb_aux_feats[idx16][7] * 255.0f + 0.5f), 0, 255);
            const int abs_px = (proj_last_x_q8 < 0) ? -proj_last_x_q8 : proj_last_x_q8;
            const int abs_py = (proj_last_y_q8 < 0) ? -proj_last_y_q8 : proj_last_y_q8;
            smp.mb_qpel_phase_x[idx16] = static_cast<uint8_t>((abs_px >> 1) & 3);
            smp.mb_qpel_phase_y[idx16] = static_cast<uint8_t>((abs_py >> 1) & 3);
            smp.mb_freq_band[idx16]    = static_cast<uint8_t>((hf_u8 >> 6) & 3);
            smp.mb_is_inter[idx16]     = (inter_cnt > 0) ? 1u : 0u;
        }
    }
}

// Populates VP9 partition tree signaling bit costs (scaled by lambda) and solves Exact
// Bottom-Up Tree Dynamic Programming (16x16 -> 32x32 -> 64x64) for globally optimal J*!
__global__ void kernel_finalize_sb_tree_dp(
    int num_active_sbs,
    float lambda,
    uint8_t is_boosted_frame,
    uint8_t has_libvpx_cf,
    uint8_t qp_band,
    SuperblockOracleSample* __restrict__ samples)
{
    const int s_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (s_idx >= num_active_sbs) return;

    SuperblockOracleSample& s = samples[s_idx];
    s.is_boosted_frame = is_boosted_frame;
    s.has_libvpx_cf = has_libvpx_cf;
    s.qp_band = qp_band;

    // VP9 partition tree (-NONE, 2, -HORZ, 4, -VERT, -SPLIT) bit costs derived from
    // vp9_entropymode.c default_partition_probs across 64x64 (lvl 0), 32x32 (lvl 1), 16x16 (lvl 2)
    constexpr float kPartBits[3][4] = {
        { 0.790f, 4.436f, 4.504f, 1.414f }, // 64x64 -> 32x32
        { 1.000f, 3.415f, 3.841f, 1.576f }, // 32x32 -> 16x16
        { 0.871f, 3.098f, 3.484f, 2.017f }  // 16x16 -> 8x8
    };

    #pragma unroll
    for (int lvl = 0; lvl < 3; ++lvl) {
        #pragma unroll
        for (int act = 0; act < 4; ++act) {
            s.part_signal_rd_cost[lvl][act] = lambda * kPartBits[lvl][act];
        }
    }

    // Level 2: 16x16 subblocks (idx16 = q * 4 + sub)
    float best_16_cost[16];
    #pragma unroll
    for (int idx16 = 0; idx16 < 16; ++idx16) {
        const float c_none  = s.part_signal_rd_cost[2][0] + s.geom_best_rd_cost[25 + idx16];
        const float c_horz  = s.part_signal_rd_cost[2][1] + s.geom_best_rd_cost[41 + idx16 * 2 + 0]
                                                          + s.geom_best_rd_cost[41 + idx16 * 2 + 1];
        const float c_vert  = s.part_signal_rd_cost[2][2] + s.geom_best_rd_cost[73 + idx16 * 2 + 0]
                                                          + s.geom_best_rd_cost[73 + idx16 * 2 + 1];
        const float c_split = s.part_signal_rd_cost[2][3] + s.geom_best_rd_cost[105 + idx16 * 4 + 0]
                                                          + s.geom_best_rd_cost[105 + idx16 * 4 + 1]
                                                          + s.geom_best_rd_cost[105 + idx16 * 4 + 2]
                                                          + s.geom_best_rd_cost[105 + idx16 * 4 + 3];

        float best = c_none;
        uint8_t best_p = 0;
        if (c_horz < best)  { best = c_horz;  best_p = 1; }
        if (c_vert < best)  { best = c_vert;  best_p = 2; }
        if (c_split < best) { best = c_split; best_p = 3; }

        best_16_cost[idx16] = best;
        s.oracle_part_16[idx16] = best_p;
    }

    // Level 1: 32x32 quadrants (q = 0..3)
    float best_32_cost[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float c_none  = s.part_signal_rd_cost[1][0] + s.geom_best_rd_cost[5 + q];
        const float c_horz  = s.part_signal_rd_cost[1][1] + s.geom_best_rd_cost[9 + q * 2 + 0]
                                                          + s.geom_best_rd_cost[9 + q * 2 + 1];
        const float c_vert  = s.part_signal_rd_cost[1][2] + s.geom_best_rd_cost[17 + q * 2 + 0]
                                                          + s.geom_best_rd_cost[17 + q * 2 + 1];
        const float c_split = s.part_signal_rd_cost[1][3] + best_16_cost[q * 4 + 0]
                                                          + best_16_cost[q * 4 + 1]
                                                          + best_16_cost[q * 4 + 2]
                                                          + best_16_cost[q * 4 + 3];

        float best = c_none;
        uint8_t best_p = 0;
        if (c_horz < best)  { best = c_horz;  best_p = 1; }
        if (c_vert < best)  { best = c_vert;  best_p = 2; }
        if (c_split < best) { best = c_split; best_p = 3; }

        best_32_cost[q] = best;
        s.oracle_part_32[q] = best_p;
    }

    // Level 0: 64x64 Superblock root
    const float c64_none  = s.part_signal_rd_cost[0][0] + s.geom_best_rd_cost[0];
    const float c64_horz  = s.part_signal_rd_cost[0][1] + s.geom_best_rd_cost[1]
                                                        + s.geom_best_rd_cost[2];
    const float c64_vert  = s.part_signal_rd_cost[0][2] + s.geom_best_rd_cost[3]
                                                        + s.geom_best_rd_cost[4];
    const float c64_split = s.part_signal_rd_cost[0][3] + best_32_cost[0]
                                                        + best_32_cost[1]
                                                        + best_32_cost[2]
                                                        + best_32_cost[3];

    float best64 = c64_none;
    uint8_t best64_p = 0;
    if (c64_horz < best64)  { best64 = c64_horz;  best64_p = 1; }
    if (c64_vert < best64)  { best64 = c64_vert;  best64_p = 2; }
    if (c64_split < best64) { best64 = c64_split; best64_p = 3; }

    s.oracle_optimal_tree_rd_cost = best64;
    s.oracle_part_64 = best64_p;
}

} // namespace

void gpu_compute_oracle_corpus_dual_gpu(
    const MultiGpuManager& gpu_mgr,
    const std::vector<FrameCompressedIR>& frames,
    const std::vector<OracleFrameTaskSpec>& tasks,
    std::vector<SuperblockOracleSample>& out_samples)
{
    out_samples.clear();

    const int total_frames = static_cast<int>(frames.size());
    std::vector<int> valid_task_ids;
    valid_task_ids.reserve(tasks.size());

    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        const OracleFrameTaskSpec& spec = tasks[ti];
        if (spec.frame_idx < 0 || spec.frame_idx >= total_frames) continue;
        if (spec.last_ref_idx < 0 || spec.last_ref_idx >= total_frames) continue;
        const FrameCompressedIR& cur = frames[spec.frame_idx];
        const FrameCompressedIR& last_ref = frames[spec.last_ref_idx];
        if (cur.width <= 0 || cur.height <= 0) continue;
        if (cur.width != last_ref.width || cur.height != last_ref.height) continue;
        if (cur.y_plane.empty() || last_ref.y_plane.empty() || cur.blocks_4x4.empty()) continue;
        valid_task_ids.push_back(static_cast<int>(ti));
    }

    if (valid_task_ids.empty()) {
        return;
    }

    const int num_tasks = static_cast<int>(valid_task_ids.size());
    const int num_gpus = std::max(1, gpu_mgr.num_gpus());
    std::vector<std::vector<SuperblockOracleSample>> task_samples(static_cast<size_t>(num_tasks));

    std::atomic<int> next_task{0};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;

    #pragma omp parallel num_threads(num_gpus)
    {
        int g = 0;
        #ifdef _OPENMP
        g = omp_get_thread_num();
        #endif

        if (g < num_gpus) {
            try {
                const int dev_id = gpu_mgr.device(g).device_id;
                cudaStream_t stream = gpu_mgr.stream(g);
                HCDT_CUDA_CHECK(cudaSetDevice(dev_id));

                ScopedDeviceBuffer<uint8_t> d_cur_y(dev_id);
                ScopedDeviceBuffer<uint8_t> d_last_y(dev_id);
                ScopedDeviceBuffer<uint8_t> d_last_ext(dev_id);
                ScopedDeviceBuffer<uint8_t> d_alt_y(dev_id);
                ScopedDeviceBuffer<uint8_t> d_alt_ext(dev_id);
                ScopedDeviceBuffer<SubBlock4x4Meta> d_b4(dev_id);
                ScopedDeviceBuffer<int8_t> d_dist_l0(dev_id);
                ScopedDeviceBuffer<int8_t> d_dist_l1(dev_id);
                ScopedDeviceBuffer<LibvpxMiCounterfactual> d_mi_cf(dev_id);
                ScopedDeviceBuffer<SuperblockExtractedFeatures> d_sb_feats(dev_id);
                ScopedDeviceBuffer<int> d_active_sbs(dev_id);
                ScopedDeviceBuffer<SuperblockOracleSample> d_samples(dev_id);

                std::vector<SuperblockExtractedFeatures> sb_feats;
                std::vector<int> active_sb_indices;

                while (true) {
                    const int t = next_task.fetch_add(1);
                    if (t >= num_tasks) break;

                    const OracleFrameTaskSpec& spec = tasks[valid_task_ids[t]];
                    const FrameCompressedIR& cur_frame = frames[spec.frame_idx];
                    const FrameCompressedIR& last_ref = frames[spec.last_ref_idx];
                    const int qindex = std::clamp(spec.qindex, 0, 255);
                    const uint8_t qp_band = (qindex <= 82) ? 0u
                                          : (qindex <= 117) ? 1u
                                          : (qindex <= 154) ? 2u : 3u;
                    const uint8_t is_boosted = spec.is_boosted_frame ? 1u : 0u;
                    const uint8_t has_cf_flag = spec.has_libvpx_cf ? 1u : 0u;

                    // Collect full interior 64x64 Superblocks (fallback to all SBs if frame < 64x64)
                    const int total_sb = cur_frame.sb_rows * cur_frame.sb_cols;
                    active_sb_indices.clear();
                    for (int sb_r = 0; sb_r < cur_frame.sb_rows; ++sb_r) {
                        for (int sb_c = 0; sb_c < cur_frame.sb_cols; ++sb_c) {
                            if ((sb_c + 1) * 64 <= cur_frame.width &&
                                (sb_r + 1) * 64 <= cur_frame.height) {
                                active_sb_indices.push_back(sb_r * cur_frame.sb_cols + sb_c);
                            }
                        }
                    }
                    if (active_sb_indices.empty()) {
                        for (int sb = 0; sb < total_sb; ++sb) {
                            active_sb_indices.push_back(sb);
                        }
                    }
                    const int num_active_sbs = static_cast<int>(active_sb_indices.size());
                    if (num_active_sbs <= 0) continue;

                    // 1 & 2. Reuse persistent VRAM buffers for zero-alloc feature extraction + 96-px borders
                    const int padded_w = last_ref.sb_cols * 64;
                    const int padded_h = last_ref.sb_rows * 64;
                    const int ext_w = padded_w + 2 * kOracleRefBorder;
                    const int ext_h = padded_h + 2 * kOracleRefBorder;
                    const int ext_stride = ext_w;

                    d_cur_y.ensure(cur_frame.y_plane.size());
                    d_last_y.ensure(last_ref.y_plane.size());
                    d_last_ext.ensure(static_cast<size_t>(ext_stride) * ext_h);
                    d_b4.ensure(cur_frame.blocks_4x4.size());
                    d_sb_feats.ensure(static_cast<size_t>(std::max(1, total_sb)));
                    d_active_sbs.ensure(static_cast<size_t>(num_active_sbs));
                    d_samples.ensure(static_cast<size_t>(num_active_sbs));

                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        d_cur_y.data(), cur_frame.y_plane.data(),
                        cur_frame.y_plane.size(), cudaMemcpyHostToDevice, stream));
                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        d_last_y.data(), last_ref.y_plane.data(),
                        last_ref.y_plane.size(), cudaMemcpyHostToDevice, stream));
                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        d_b4.data(), cur_frame.blocks_4x4.data(),
                        cur_frame.blocks_4x4.size() * sizeof(SubBlock4x4Meta),
                        cudaMemcpyHostToDevice, stream));
                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        d_active_sbs.data(), active_sb_indices.data(),
                        static_cast<size_t>(num_active_sbs) * sizeof(int),
                        cudaMemcpyHostToDevice, stream));

                    const int8_t* ptr_dist_l0 = nullptr;
                    if (cur_frame.b4_ref_dist_l0.size() == cur_frame.blocks_4x4.size()) {
                        d_dist_l0.ensure(cur_frame.b4_ref_dist_l0.size());
                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            d_dist_l0.data(), cur_frame.b4_ref_dist_l0.data(),
                            cur_frame.b4_ref_dist_l0.size(), cudaMemcpyHostToDevice, stream));
                        ptr_dist_l0 = d_dist_l0.data();
                    }
                    const int8_t* ptr_dist_l1 = nullptr;
                    if (cur_frame.b4_ref_dist_l1.size() == cur_frame.blocks_4x4.size()) {
                        d_dist_l1.ensure(cur_frame.b4_ref_dist_l1.size());
                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            d_dist_l1.data(), cur_frame.b4_ref_dist_l1.data(),
                            cur_frame.b4_ref_dist_l1.size(), cudaMemcpyHostToDevice, stream));
                        ptr_dist_l1 = d_dist_l1.data();
                    }

                    // Optional ALTREF / GOLDEN second reference buffer (override or frame index)
                    int alt_src_stride = spec.alt_ref_y_stride;
                    if (alt_src_stride <= 0 && !spec.alt_ref_y_override.empty()) {
                        if (spec.alt_ref_y_override.size() ==
                            static_cast<size_t>(padded_h) * static_cast<size_t>(padded_w)) {
                            alt_src_stride = padded_w;
                        } else if (cur_frame.height > 0 &&
                                   spec.alt_ref_y_override.size() % static_cast<size_t>(cur_frame.height) == 0 &&
                                   static_cast<int>(spec.alt_ref_y_override.size() / static_cast<size_t>(cur_frame.height)) >= cur_frame.width) {
                            alt_src_stride = static_cast<int>(spec.alt_ref_y_override.size() / static_cast<size_t>(cur_frame.height));
                        } else {
                            alt_src_stride = cur_frame.width;
                        }
                    }
                    const size_t min_alt_bytes = (alt_src_stride > 0 && cur_frame.height > 0)
                        ? (static_cast<size_t>(cur_frame.height - 1) * static_cast<size_t>(alt_src_stride) +
                           static_cast<size_t>(cur_frame.width))
                        : 0u;
                    const bool has_alt_override =
                        !spec.alt_ref_y_override.empty() &&
                        alt_src_stride >= cur_frame.width &&
                        spec.alt_ref_y_override.size() >= min_alt_bytes;
                    const bool has_alt_frame =
                        !has_alt_override &&
                        spec.alt_ref_idx >= 0 && spec.alt_ref_idx < total_frames &&
                        frames[spec.alt_ref_idx].width == cur_frame.width &&
                        frames[spec.alt_ref_idx].height == cur_frame.height &&
                        !frames[spec.alt_ref_idx].y_plane.empty();

                    // Calibrate POC units per display PTS step across H.264 (step=2) vs HEVC/AV1 (step=1)
                    int cur_pts = spec.cur_pts_idx;
                    int last_pts = spec.last_pts_idx;
                    if (cur_pts == 0 && last_pts == 0 && cur_frame.pts_idx != last_ref.pts_idx) {
                        cur_pts = cur_frame.pts_idx;
                        last_pts = last_ref.pts_idx;
                    }
                    int alt_pts = spec.alt_pts_idx;
                    if (alt_pts == 0 && spec.cur_pts_idx == 0 && has_alt_frame) {
                        alt_pts = frames[spec.alt_ref_idx].pts_idx;
                    }
                    const int d_pts_l = cur_pts - last_pts;
                    const int d_poc_l = cur_frame.poc - last_ref.poc;
                    int poc_per_pts = 1;
                    if (d_pts_l != 0 && d_poc_l != 0 && ((d_pts_l > 0) == (d_poc_l > 0))) {
                        poc_per_pts = std::clamp(
                            (std::abs(d_poc_l) + (std::abs(d_pts_l) >> 1)) / std::abs(d_pts_l), 1, 4);
                    } else if (cur_frame.poc != 0 || last_ref.poc != 0) {
                        poc_per_pts = (cur_frame.codec == SourceCodecKind::H264) ? 2 : 1;
                    }
                    int target_dist_last = std::clamp(d_pts_l * poc_per_pts, -256, 256);
                    if (target_dist_last == 0) target_dist_last = poc_per_pts;
                    int target_dist_alt = std::clamp((cur_pts - alt_pts) * poc_per_pts, -256, 256);
                    if (target_dist_alt == 0) target_dist_alt = -poc_per_pts;

                    // Optional libvpx counterfactual MI grid
                    const int raw_mi_cols = (cur_frame.width + 7) >> 3;
                    const int raw_mi_rows = (cur_frame.height + 7) >> 3;
                    const int pad_mi_cols = cur_frame.sb_cols * 8;
                    const int pad_mi_rows = cur_frame.sb_rows * 8;
                    int cf_cols = 0, cf_rows = 0;
                    const LibvpxMiCounterfactual* ptr_mi_cf = nullptr;
                    if (has_cf_flag && !spec.mi_cf.empty()) {
                        if (spec.mi_cf.size() == static_cast<size_t>(raw_mi_rows) * static_cast<size_t>(raw_mi_cols)) {
                            cf_cols = raw_mi_cols;
                            cf_rows = raw_mi_rows;
                        } else if (spec.mi_cf.size() == static_cast<size_t>(pad_mi_rows) * static_cast<size_t>(pad_mi_cols)) {
                            cf_cols = pad_mi_cols;
                            cf_rows = pad_mi_rows;
                        }
                        if (cf_cols > 0) {
                            d_mi_cf.ensure(spec.mi_cf.size());
                            HCDT_CUDA_CHECK(cudaMemcpyAsync(
                                d_mi_cf.data(), spec.mi_cf.data(),
                                spec.mi_cf.size() * sizeof(LibvpxMiCounterfactual),
                                cudaMemcpyHostToDevice, stream));
                            ptr_mi_cf = d_mi_cf.data();
                        }
                    }

                    gpu_extract_frame_sb_features_device(
                        dev_id, stream,
                        d_cur_y.data(), cur_frame.y_stride,
                        d_last_y.data(), last_ref.y_stride,
                        cur_frame.width, cur_frame.height,
                        cur_frame.b4_cols, cur_frame.b4_rows,
                        cur_frame.sb_cols, cur_frame.sb_rows,
                        qindex,
                        d_b4.data(),
                        d_sb_feats.data(),
                        ptr_dist_l0,
                        target_dist_last,
                        poc_per_pts,
                        static_cast<int>(cur_frame.codec));

                    sb_feats.resize(static_cast<size_t>(total_sb));
                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        sb_feats.data(), d_sb_feats.data(),
                        static_cast<size_t>(total_sb) * sizeof(SuperblockExtractedFeatures),
                        cudaMemcpyDeviceToHost, stream));
                    HCDT_CUDA_CHECK(cudaStreamSynchronize(stream));

                    std::vector<SuperblockOracleSample>& h_out = task_samples[t];
                    h_out.assign(static_cast<size_t>(num_active_sbs), SuperblockOracleSample{});
                    for (int s = 0; s < num_active_sbs; ++s) {
                        h_out[s].feats = sb_feats[active_sb_indices[s]];
                        h_out[s].is_boosted_frame = is_boosted;
                        h_out[s].has_libvpx_cf = has_cf_flag;
                        h_out[s].qp_band = qp_band;
                    }
                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        d_samples.data(), h_out.data(),
                        static_cast<size_t>(num_active_sbs) * sizeof(SuperblockOracleSample),
                        cudaMemcpyHostToDevice, stream));

                    const dim3 ext_block(32, 8);
                    const dim3 ext_grid((ext_w + ext_block.x - 1) / ext_block.x,
                                        (ext_h + ext_block.y - 1) / ext_block.y);
                    kernel_extend_luma_border_96<<<ext_grid, ext_block, 0, stream>>>(
                        d_last_y.data(), last_ref.y_stride,
                        last_ref.width, last_ref.height,
                        d_last_ext.data(), ext_stride, ext_w, ext_h,
                        kOracleRefBorder);

                    const uint8_t* d_alt_origin = nullptr;
                    if (has_alt_override || has_alt_frame) {
                        const std::vector<uint8_t>& alt_src = has_alt_override
                            ? spec.alt_ref_y_override
                            : frames[spec.alt_ref_idx].y_plane;
                        const int a_stride = has_alt_override
                            ? alt_src_stride
                            : frames[spec.alt_ref_idx].y_stride;
                        d_alt_y.ensure(alt_src.size());
                        d_alt_ext.ensure(static_cast<size_t>(ext_stride) * ext_h);
                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            d_alt_y.data(), alt_src.data(),
                            alt_src.size(), cudaMemcpyHostToDevice, stream));
                        kernel_extend_luma_border_96<<<ext_grid, ext_block, 0, stream>>>(
                            d_alt_y.data(), a_stride,
                            cur_frame.width, cur_frame.height,
                            d_alt_ext.data(), ext_stride, ext_w, ext_h,
                            kOracleRefBorder);
                        d_alt_origin = d_alt_ext.data() + kOracleRefBorder * ext_stride + kOracleRefBorder;
                    }

                    // 3 & 4. Closed-loop VP9 RD across all 169 geometric blocks + dual-ref + counterfactuals
                    const float lambda = static_cast<float>(compute_vp9_rd_lambda_bits(qindex));
                    const uint8_t* d_last_origin =
                        d_last_ext.data() + kOracleRefBorder * ext_stride + kOracleRefBorder;

                    const dim3 rdo_grid(kNumSbGeomBlocks, static_cast<unsigned int>(num_active_sbs));
                    kernel_eval_sb_geom_blocks<<<rdo_grid, 64, 0, stream>>>(
                        d_cur_y.data(), cur_frame.y_stride,
                        cur_frame.width, cur_frame.height,
                        d_last_origin, ext_stride,
                        d_alt_origin, ext_stride,
                        d_b4.data(), ptr_dist_l0, ptr_dist_l1,
                        cur_frame.b4_cols, cur_frame.sb_cols,
                        target_dist_last, target_dist_alt,
                        ptr_mi_cf, cf_cols, cf_rows,
                        is_boosted, has_cf_flag,
                        d_active_sbs.data(), num_active_sbs,
                        qindex, lambda,
                        d_samples.data());

                    // 5. Partition bit signaling + Exact Bottom-Up Tree DP
                    const int dp_threads = 128;
                    const int dp_blocks = (num_active_sbs + dp_threads - 1) / dp_threads;
                    kernel_finalize_sb_tree_dp<<<dp_blocks, dp_threads, 0, stream>>>(
                        num_active_sbs, lambda, is_boosted, has_cf_flag, qp_band, d_samples.data());

                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        h_out.data(), d_samples.data(),
                        static_cast<size_t>(num_active_sbs) * sizeof(SuperblockOracleSample),
                        cudaMemcpyDeviceToHost, stream));
                    HCDT_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) {
                    first_err = std::current_exception();
                }
            }
        }
    }

    HCDT_CUDA_CHECK(cudaSetDevice(0));
    if (first_err) {
        std::rethrow_exception(first_err);
    }

    size_t total_samples = 0;
    for (int t = 0; t < num_tasks; ++t) {
        total_samples += task_samples[t].size();
    }
    out_samples.reserve(total_samples);
    for (int t = 0; t < num_tasks; ++t) {
        out_samples.insert(out_samples.end(), task_samples[t].begin(), task_samples[t].end());
    }
}

void gpu_compute_oracle_corpus_dual_gpu(
    const MultiGpuManager& gpu_mgr,
    const std::vector<FrameCompressedIR>& frames,
    const std::vector<int>& ref_indices,
    const std::vector<int>& qindices,
    std::vector<SuperblockOracleSample>& out_samples)
{
    const int n_frames = static_cast<int>(std::min(frames.size(), ref_indices.size()));
    std::vector<OracleFrameTaskSpec> specs;
    specs.reserve(static_cast<size_t>(std::max(0, n_frames)));

    for (int i = 0; i < n_frames; ++i) {
        const int r = ref_indices[i];
        if (r < 0 || r >= static_cast<int>(frames.size())) continue;
        OracleFrameTaskSpec spec{};
        spec.frame_idx = i;
        spec.last_ref_idx = r;
        spec.alt_ref_idx = -1;
        spec.cur_pts_idx = frames[i].pts_idx;
        spec.last_pts_idx = frames[r].pts_idx;
        spec.alt_pts_idx = frames[r].pts_idx;
        spec.qindex = std::clamp(
            (i < static_cast<int>(qindices.size()))
                ? qindices[i]
                : h264_qp_to_nominal_vp9_qindex(frames[i].base_qp),
            0, 255);
        spec.is_boosted_frame = 0;
        spec.has_libvpx_cf = 0;
        spec.qp_band = (spec.qindex <= 72) ? 0u
                     : (spec.qindex <= 116) ? 1u
                     : (spec.qindex <= 160) ? 2u : 3u;
        specs.push_back(std::move(spec));
    }

    gpu_compute_oracle_corpus_dual_gpu(gpu_mgr, frames, specs, out_samples);
}

} // namespace hcdt
