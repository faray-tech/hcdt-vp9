#include "hcdt/cuda_pipeline.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hcdt {

namespace {

using PartCircuit   = BilinearCircuit<24, 4, 20>;
using FilterCircuit = BilinearCircuit<12, 3, 14>;
using RadiusCircuit = BilinearCircuit<12, 3, 12>;
using TxCircuit     = BilinearCircuit<12, 4, 14>;

static_assert(sizeof(PartCircuit)   % 4 == 0, "PartCircuit size must be 4-byte aligned");
static_assert(sizeof(FilterCircuit) % 4 == 0, "FilterCircuit size must be 4-byte aligned");
static_assert(sizeof(RadiusCircuit) % 4 == 0, "RadiusCircuit size must be 4-byte aligned");
static_assert(sizeof(TxCircuit)     % 4 == 0, "TxCircuit size must be 4-byte aligned");

constexpr int kEvalThreads   = 256;
constexpr int kEvalWarps     = kEvalThreads / 32;
constexpr int kMaxBatchSlice = 16384;

__device__ __forceinline__ void dev_copy_pod_u32(void* dst, const void* src, int num_bytes) {
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    const int words = num_bytes >> 2;
    for (int i = static_cast<int>(threadIdx.x); i < words; i += static_cast<int>(blockDim.x)) {
        d[i] = s[i];
    }
}

__device__ __forceinline__ void dev_atomic_add_double(double* address, double val) {
    if (val == 0.0) return;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

__device__ __forceinline__ double dev_warp_reduce_sum(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int NumIn, int MaxRank>
__device__ __forceinline__ void dev_eval_circuit4_scalar(
    const BilinearCircuit<NumIn, 4, MaxRank>& c,
    const float* __restrict__ x,
    int& top1,
    int& top2,
    float& norm_margin)
{
    float o0 = c.bias[0], o1 = c.bias[1], o2 = c.bias[2], o3 = c.bias[3];
    #pragma unroll
    for (int i = 0; i < NumIn; ++i) {
        const float xi = x[i];
        o0 += c.linear[0][i] * xi;
        o1 += c.linear[1][i] * xi;
        o2 += c.linear[2][i] * xi;
        o3 += c.linear[3][i] * xi;
    }

    const int R = (c.active_rank <= MaxRank) ? c.active_rank : MaxRank;
    #pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float u_dot = 0.0f;
        float v_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < NumIn; ++i) {
            const float xi = x[i];
            u_dot += static_cast<float>(c.U[r][i]) * xi;
            v_dot += static_cast<float>(c.V[r][i]) * xi;
        }
        const float prod = u_dot * v_dot;
        o0 += c.C[r][0] * prod;
        o1 += c.C[r][1] * prod;
        o2 += c.C[r][2] * prod;
        o3 += c.C[r][3] * prod;
    }

    int b1 = 0, b2 = 1;
    float v1 = o0, v2 = o1;
    if (o1 > o0) { b1 = 1; v1 = o1; b2 = 0; v2 = o0; }
    if (o2 > v1) { b2 = b1; v2 = v1; b1 = 2; v1 = o2; }
    else if (o2 > v2) { b2 = 2; v2 = o2; }
    if (o3 > v1) { b2 = b1; v2 = v1; b1 = 3; v1 = o3; }
    else if (o3 > v2) { b2 = 3; v2 = o3; }

    top1 = b1;
    top2 = b2;
    const float mean_sq = 0.25f * (o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
    norm_margin = (v1 - v2) / sqrtf(mean_sq + 1e-4f);
}

template <int NumIn, int MaxRank>
__device__ __forceinline__ void dev_eval_circuit3_scalar(
    const BilinearCircuit<NumIn, 3, MaxRank>& c,
    const float* __restrict__ x,
    int& top1,
    int& top2,
    float& norm_margin)
{
    float o0 = c.bias[0], o1 = c.bias[1], o2 = c.bias[2];
    #pragma unroll
    for (int i = 0; i < NumIn; ++i) {
        const float xi = x[i];
        o0 += c.linear[0][i] * xi;
        o1 += c.linear[1][i] * xi;
        o2 += c.linear[2][i] * xi;
    }

    const int R = (c.active_rank <= MaxRank) ? c.active_rank : MaxRank;
    #pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float u_dot = 0.0f;
        float v_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < NumIn; ++i) {
            const float xi = x[i];
            u_dot += static_cast<float>(c.U[r][i]) * xi;
            v_dot += static_cast<float>(c.V[r][i]) * xi;
        }
        const float prod = u_dot * v_dot;
        o0 += c.C[r][0] * prod;
        o1 += c.C[r][1] * prod;
        o2 += c.C[r][2] * prod;
    }

    int b1 = 0, b2 = 1;
    float v1 = o0, v2 = o1;
    if (o1 > o0) { b1 = 1; v1 = o1; b2 = 0; v2 = o0; }
    if (o2 > v1) { b2 = b1; v2 = v1; b1 = 2; v1 = o2; }
    else if (o2 > v2) { b2 = 2; v2 = o2; }

    top1 = b1;
    top2 = b2;
    const float mean_sq = (1.0f / 3.0f) * (o0 * o0 + o1 * o1 + o2 * o2);
    norm_margin = (v1 - v2) / sqrtf(mean_sq + 1e-4f);
}

__device__ __noinline__ void dev_eval_part_circuit(
    const PartCircuit& c,
    const float* __restrict__ x,
    int& top1,
    int& top2,
    float& norm_margin)
{
    dev_eval_circuit4_scalar<24, 20>(c, x, top1, top2, norm_margin);
}

// Asymmetric confidence-calibrated shortlist & margin objective (pure scalar registers):
//   - Clear NONE (best_idx==0) & SPLIT (best_idx==3) develop crisp norm_margin >= 0.45f..>tau_hard
//   - Narrow rectangular/boundary ambiguities approaching tau_hard are penalized
//   - False hard-locks (top1 != best_idx with reg_1 > 0) are strongly penalized
template <int NumOut, bool IsPartition>
__device__ __forceinline__ float dev_calibrated_shortlist_loss_scalar(
    float c0, float c1, float c2, float c3,
    int top1,
    int top2,
    float norm_margin,
    float tau_soft,
    float tau_hard)
{
    float c_best = c0;
    int best_idx = 0;
    if (c1 < c_best) { c_best = c1; best_idx = 1; }
    if (c2 < c_best) { c_best = c2; best_idx = 2; }
    if (NumOut == 4 && c3 < c_best) { c_best = c3; best_idx = 3; }

    float c_second = 1e30f;
    if (best_idx != 0 && c0 < c_second) c_second = c0;
    if (best_idx != 1 && c1 < c_second) c_second = c1;
    if (best_idx != 2 && c2 < c_second) c_second = c2;
    if (NumOut == 4 && best_idx != 3 && c3 < c_second) c_second = c3;

    const float c_top1 = (top1 == 0) ? c0 : ((top1 == 1) ? c1 : ((top1 == 2 || NumOut == 3) ? c2 : c3));
    const float c_top2 = (top2 == 0) ? c0 : ((top2 == 1) ? c1 : ((top2 == 2 || NumOut == 3) ? c2 : c3));

    const float scale  = fmaxf(16.0f, c_best);
    const float gap_12 = fmaxf(0.0f, c_second - c_best);
    const float rel_gap = gap_12 / scale;
    const float reg_1  = fmaxf(0.0f, c_top1 - c_best);
    const float reg_12 = fmaxf(0.0f, fminf(c_top1, c_top2) - c_best);

    const float z_hard = fminf(20.0f, fmaxf(-20.0f, 4.0f * (norm_margin - tau_hard)));
    const float z_soft = fminf(20.0f, fmaxf(-20.0f, 4.0f * (norm_margin - tau_soft)));
    const float z_mid  = fminf(20.0f, fmaxf(-20.0f, 5.0f * (norm_margin - 0.55f)));
    const float p_hard = 1.0f / (1.0f + __expf(-z_hard));
    const float p_soft = 1.0f / (1.0f + __expf(-z_soft));
    const float p_mid  = 1.0f / (1.0f + __expf(-z_mid));

    float loss = 0.0f;
    if (reg_1 <= 1e-4f * scale) {
        const float reg_rank2 = fmaxf(0.0f, c_top2 - c_second);
        float m_target = 0.16f;
        if (IsPartition) {
            if (best_idx == 0 || best_idx == 3) {
                m_target = 0.18f + (tau_hard + 0.35f) * (rel_gap / (rel_gap + 0.020f));
                const float clear_ex = fminf(fmaxf(0.0f, gap_12 - 0.015f * scale), 0.20f * scale);
                loss += (1.0f - p_hard) * 0.045f * clear_ex
                      + (1.0f - p_mid)  * 0.035f * clear_ex;
                if (rel_gap < 0.012f) {
                    loss += p_hard * (0.018f * scale);
                }
            } else {
                // Rectangular HORZ/VERT: calibrate into Top-2 shortlist band, penalize hard-lock ambiguity
                m_target = 0.15f + fmaxf(0.55f, tau_hard - 0.35f) * (rel_gap / (rel_gap + 0.025f));
                if (rel_gap < 0.025f) {
                    loss += p_hard * (0.020f * scale);
                }
            }
        } else {
            m_target = 0.16f + (tau_hard + 0.35f) * (rel_gap / (rel_gap + 0.022f));
            const float clear_ex = fminf(fmaxf(0.0f, gap_12 - 0.015f * scale), 0.20f * scale);
            loss += (1.0f - p_hard) * 0.040f * clear_ex
                  + (1.0f - p_mid)  * 0.030f * clear_ex;
            if (rel_gap < 0.012f) {
                loss += p_hard * (0.015f * scale);
            }
        }
        const float dm = norm_margin - m_target;
        loss += 0.05f * reg_rank2 + (0.0045f * scale) * (dm * dm);
    } else {
        // Wrong top-1: reward Top-2 shortlist rescue, strongly penalize high-confidence false hard-locks
        const float false_lock_mult = (IsPartition && (top1 == 0 || top1 == 3)) ? 0.65f : 0.45f;
        const float m_clamped = fminf(norm_margin, 3.0f);
        const float over_40   = fmaxf(0.0f, m_clamped - 0.35f);
        loss += 0.22f * reg_12
              + 0.14f * p_soft * reg_12
              + false_lock_mult * p_hard * reg_1
              + (0.12f * reg_1 + 0.004f * scale) * (m_clamped * m_clamped)
              + (0.28f * reg_1 + 0.008f * scale) * (over_40 * over_40);
    }
    return loss;
}

__device__ __forceinline__ float dev_compute_j16_branches_scalar(
    const SuperblockOracleSample& smp,
    int idx16,
    float& j0, float& j1, float& j2, float& j3)
{
    j0 = smp.part_signal_rd_cost[2][0] + smp.geom_best_rd_cost[25 + idx16];
    j1 = smp.part_signal_rd_cost[2][1] + smp.geom_best_rd_cost[41 + idx16 * 2 + 0]
                                       + smp.geom_best_rd_cost[41 + idx16 * 2 + 1];
    j2 = smp.part_signal_rd_cost[2][2] + smp.geom_best_rd_cost[73 + idx16 * 2 + 0]
                                       + smp.geom_best_rd_cost[73 + idx16 * 2 + 1];
    j3 = smp.part_signal_rd_cost[2][3] + smp.geom_best_rd_cost[105 + idx16 * 4 + 0]
                                       + smp.geom_best_rd_cost[105 + idx16 * 4 + 1]
                                       + smp.geom_best_rd_cost[105 + idx16 * 4 + 2]
                                       + smp.geom_best_rd_cost[105 + idx16 * 4 + 3];
    return fminf(fminf(j0, j1), fminf(j2, j3));
}

// Top-down SIMT evaluation of candidate (c64, c32, c16) circuit triples across a GPU's
// VRAM-resident SuperblockOracleSample shard, optimizing J_hard + J_shortlist_calibrated.
__global__ void kernel_eval_partition_batch(
    const SuperblockOracleSample* __restrict__ samples,
    int local_n,
    const PartCircuit* __restrict__ c64_batch,
    const PartCircuit* __restrict__ c32_batch,
    const PartCircuit* __restrict__ c16_batch,
    int batch_size,
    double* __restrict__ out_accum)
{
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch_size) return;

    __shared__ PartCircuit s_c64;
    __shared__ PartCircuit s_c32;
    __shared__ PartCircuit s_c16;
    __shared__ double s_warp_sums[kEvalWarps];

    dev_copy_pod_u32(&s_c64, &c64_batch[b], static_cast<int>(sizeof(PartCircuit)));
    dev_copy_pod_u32(&s_c32, &c32_batch[b], static_cast<int>(sizeof(PartCircuit)));
    dev_copy_pod_u32(&s_c16, &c16_batch[b], static_cast<int>(sizeof(PartCircuit)));
    __syncthreads();

    double thread_sum = 0.0;
    const int stride = static_cast<int>(gridDim.x) * kEvalThreads;
    for (int idx = static_cast<int>(blockIdx.x) * kEvalThreads + static_cast<int>(threadIdx.x);
         idx < local_n;
         idx += stride)
    {
        const SuperblockOracleSample& smp = samples[idx];
        const float boost_add_h = (smp.is_boosted_frame != 0) ? 0.25f : 0.0f;
        const float boost_add_s = (smp.is_boosted_frame != 0) ? 0.10f : 0.0f;

        // On-the-fly bottom-up exact branch RD costs purely in scalar registers (0B stack/spill)
        float j32_s0 = 0.0f, j32_s1 = 0.0f, j32_s2 = 0.0f, j32_s3 = 0.0f;
        float best32_sum = 0.0f;
        #pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            float split16_sum = 0.0f;
            #pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                float t0, t1, t2, t3;
                split16_sum += dev_compute_j16_branches_scalar(smp, q * 4 + sub, t0, t1, t2, t3);
            }
            const float js = smp.part_signal_rd_cost[1][3] + split16_sum;
            if (q == 0) j32_s0 = js;
            else if (q == 1) j32_s1 = js;
            else if (q == 2) j32_s2 = js;
            else j32_s3 = js;

            const float c32_0 = smp.part_signal_rd_cost[1][0] + smp.geom_best_rd_cost[5 + q];
            const float c32_1 = smp.part_signal_rd_cost[1][1] + smp.geom_best_rd_cost[9 + q * 2 + 0]
                                                              + smp.geom_best_rd_cost[9 + q * 2 + 1];
            const float c32_2 = smp.part_signal_rd_cost[1][2] + smp.geom_best_rd_cost[17 + q * 2 + 0]
                                                              + smp.geom_best_rd_cost[17 + q * 2 + 1];
            best32_sum += fminf(fminf(c32_0, c32_1), fminf(c32_2, js));
        }

        const float j64_0 = smp.part_signal_rd_cost[0][0] + smp.geom_best_rd_cost[0];
        const float j64_1 = smp.part_signal_rd_cost[0][1] + smp.geom_best_rd_cost[1] + smp.geom_best_rd_cost[2];
        const float j64_2 = smp.part_signal_rd_cost[0][2] + smp.geom_best_rd_cost[3] + smp.geom_best_rd_cost[4];
        const float j64_3 = smp.part_signal_rd_cost[0][3] + best32_sum;
        const float min_leaf64 = fminf(j64_0, fminf(j64_1, j64_2));
        const bool oracle_reaches_32 = (j64_3 <= min_leaf64 * 1.05f);

        int p64 = 0, p64_2 = 1;
        float m64 = 0.0f;
        dev_eval_part_circuit(s_c64, smp.feats.node_feats[0], p64, p64_2, m64);

        float cost = dev_calibrated_shortlist_loss_scalar<4, true>(
            j64_0, j64_1, j64_2, j64_3,
            p64, p64_2, m64, 0.55f + boost_add_s, 1.50f + boost_add_h);

        if (p64 == 0) {
            cost += j64_0;
        } else if (p64 == 1) {
            cost += j64_1;
        } else if (p64 == 2) {
            cost += j64_2;
        } else {
            cost += smp.part_signal_rd_cost[0][3];
        }

        if (p64 == 3 || oracle_reaches_32) {
            #pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const float j32_0 = smp.part_signal_rd_cost[1][0] + smp.geom_best_rd_cost[5 + q];
                const float j32_1 = smp.part_signal_rd_cost[1][1] + smp.geom_best_rd_cost[9 + q * 2 + 0]
                                                                  + smp.geom_best_rd_cost[9 + q * 2 + 1];
                const float j32_2 = smp.part_signal_rd_cost[1][2] + smp.geom_best_rd_cost[17 + q * 2 + 0]
                                                                  + smp.geom_best_rd_cost[17 + q * 2 + 1];
                const float j32_3 = (q == 0) ? j32_s0 : ((q == 1) ? j32_s1 : ((q == 2) ? j32_s2 : j32_s3));
                const float min_leaf32 = fminf(j32_0, fminf(j32_1, j32_2));
                const bool oracle_reaches_16 = oracle_reaches_32 && (j32_3 <= min_leaf32 * 1.05f);

                int p32 = 0, p32_2 = 1;
                float m32 = 0.0f;
                dev_eval_part_circuit(s_c32, smp.feats.node_feats[1 + q], p32, p32_2, m32);

                if (oracle_reaches_32) {
                    cost += dev_calibrated_shortlist_loss_scalar<4, true>(
                        j32_0, j32_1, j32_2, j32_3,
                        p32, p32_2, m32, 0.45f + boost_add_s, 1.40f + boost_add_h);
                }

                if (p64 == 3) {
                    if (p32 == 0) {
                        cost += j32_0;
                    } else if (p32 == 1) {
                        cost += j32_1;
                    } else if (p32 == 2) {
                        cost += j32_2;
                    } else {
                        cost += smp.part_signal_rd_cost[1][3];
                    }
                }

                if ((p64 == 3 && p32 == 3) || oracle_reaches_16) {
                    #pragma unroll 1
                    for (int sub = 0; sub < 4; ++sub) {
                        const int idx16 = q * 4 + sub;
                        float j16_0, j16_1, j16_2, j16_3;
                        dev_compute_j16_branches_scalar(smp, idx16, j16_0, j16_1, j16_2, j16_3);

                        int p16 = 0, p16_2 = 1;
                        float m16 = 0.0f;
                        dev_eval_part_circuit(
                            s_c16, smp.feats.node_feats[5 + idx16], p16, p16_2, m16);

                        if (p64 == 3 && p32 == 3) {
                            cost += (p16 == 0) ? j16_0 : ((p16 == 1) ? j16_1 : ((p16 == 2) ? j16_2 : j16_3));
                        }
                        if (oracle_reaches_16) {
                            cost += dev_calibrated_shortlist_loss_scalar<4, true>(
                                j16_0, j16_1, j16_2, j16_3,
                                p16, p16_2, m16, 0.35f + boost_add_s, 1.30f + boost_add_h);
                        }
                    }
                }
            }
        }

        thread_sum += static_cast<double>(cost);
    }

    const double warp_sum = dev_warp_reduce_sum(thread_sum);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        s_warp_sums[wid] = warp_sum;
    }
    __syncthreads();

    if (wid == 0) {
        double block_sum = (lane < kEvalWarps) ? s_warp_sums[lane] : 0.0;
        block_sum = dev_warp_reduce_sum(block_sum);
        if (lane == 0) {
            dev_atomic_add_double(&out_accum[b], block_sum);
        }
    }
}

// Fused SIMT evaluation of candidate (interp_filter, subpel_radius, tx_size) auxiliary
// circuits across all active inter macroblocks (mb_is_inter[idx16] != 0) in VRAM shard.
__global__ void kernel_eval_aux_batch(
    const SuperblockOracleSample* __restrict__ samples,
    int total_mbs,
    const FilterCircuit* __restrict__ filter_batch,
    const RadiusCircuit* __restrict__ radius_batch,
    const TxCircuit* __restrict__ tx_batch,
    bool eval_filter,
    bool eval_radius,
    bool eval_tx,
    int batch_size,
    double* __restrict__ out_accum)
{
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch_size) return;

    __shared__ FilterCircuit s_filter;
    __shared__ RadiusCircuit s_radius;
    __shared__ TxCircuit     s_tx;
    __shared__ double s_warp_f[kEvalWarps];
    __shared__ double s_warp_r[kEvalWarps];
    __shared__ double s_warp_t[kEvalWarps];

    if (eval_filter) {
        dev_copy_pod_u32(&s_filter, &filter_batch[b], static_cast<int>(sizeof(FilterCircuit)));
    }
    if (eval_radius) {
        dev_copy_pod_u32(&s_radius, &radius_batch[b], static_cast<int>(sizeof(RadiusCircuit)));
    }
    if (eval_tx) {
        dev_copy_pod_u32(&s_tx, &tx_batch[b], static_cast<int>(sizeof(TxCircuit)));
    }
    __syncthreads();

    double sum_f = 0.0;
    double sum_r = 0.0;
    double sum_t = 0.0;

    const int stride = static_cast<int>(gridDim.x) * kEvalThreads;
    for (int mb_global = static_cast<int>(blockIdx.x) * kEvalThreads + static_cast<int>(threadIdx.x);
         mb_global < total_mbs;
         mb_global += stride)
    {
        const int s_idx = mb_global >> 4;
        const int idx16 = mb_global & 15;
        const SuperblockOracleSample& smp = samples[s_idx];

        if (smp.mb_is_inter[idx16] == 0) continue;

        const float* __restrict__ x = smp.feats.mb_aux_feats[idx16];

        if (eval_filter) {
            int cf = 0, cf2 = 1;
            float mf = 0.0f;
            dev_eval_circuit3_scalar<12, 14>(s_filter, x, cf, cf2, mf);
            const float c0 = smp.mb_filter_rd_cost[idx16][0];
            const float c1 = smp.mb_filter_rd_cost[idx16][1];
            const float c2 = smp.mb_filter_rd_cost[idx16][2];
            const float j_hard = (cf == 0) ? c0 : ((cf == 1) ? c1 : c2);
            const float jf = j_hard
                           + dev_calibrated_shortlist_loss_scalar<3, false>(
                                 c0, c1, c2, 1e30f, cf, cf2, mf, 0.45f, 1.15f);
            sum_f += static_cast<double>(jf);
        }
        if (eval_radius) {
            int cr = 0, cr2 = 1;
            float mr = 0.0f;
            dev_eval_circuit3_scalar<12, 12>(s_radius, x, cr, cr2, mr);
            const float c0 = smp.mb_radius_rd_cost[idx16][0];
            const float c1 = smp.mb_radius_rd_cost[idx16][1];
            const float c2 = smp.mb_radius_rd_cost[idx16][2];
            const float j_hard = (cr == 0) ? c0 : ((cr == 1) ? c1 : c2);
            const float jr = j_hard
                           + dev_calibrated_shortlist_loss_scalar<3, false>(
                                 c0, c1, c2, 1e30f, cr, cr2, mr, 0.45f, 1.10f);
            sum_r += static_cast<double>(jr);
        }
        if (eval_tx) {
            int ct = 0, ct2 = 1;
            float mt = 0.0f;
            dev_eval_circuit4_scalar<12, 14>(s_tx, x, ct, ct2, mt);
            const float c0 = smp.mb_tx_rd_cost[idx16][0];
            const float c1 = smp.mb_tx_rd_cost[idx16][1];
            const float c2 = smp.mb_tx_rd_cost[idx16][2];
            const float c3 = smp.mb_tx_rd_cost[idx16][3];
            const float j_hard = (ct == 0) ? c0 : ((ct == 1) ? c1 : ((ct == 2) ? c2 : c3));
            const float jt = j_hard
                           + dev_calibrated_shortlist_loss_scalar<4, false>(
                                 c0, c1, c2, c3, ct, ct2, mt, 0.45f, 1.15f);
            sum_t += static_cast<double>(jt);
        }
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;

    if (eval_filter) {
        const double wf = dev_warp_reduce_sum(sum_f);
        if (lane == 0) s_warp_f[wid] = wf;
    }
    if (eval_radius) {
        const double wr = dev_warp_reduce_sum(sum_r);
        if (lane == 0) s_warp_r[wid] = wr;
    }
    if (eval_tx) {
        const double wt = dev_warp_reduce_sum(sum_t);
        if (lane == 0) s_warp_t[wid] = wt;
    }
    __syncthreads();

    if (wid == 0) {
        if (eval_filter) {
            double bf = (lane < kEvalWarps) ? s_warp_f[lane] : 0.0;
            bf = dev_warp_reduce_sum(bf);
            if (lane == 0) dev_atomic_add_double(&out_accum[0 * batch_size + b], bf);
        }
        if (eval_radius) {
            double br = (lane < kEvalWarps) ? s_warp_r[lane] : 0.0;
            br = dev_warp_reduce_sum(br);
            if (lane == 0) dev_atomic_add_double(&out_accum[1 * batch_size + b], br);
        }
        if (eval_tx) {
            double bt = (lane < kEvalWarps) ? s_warp_t[lane] : 0.0;
            bt = dev_warp_reduce_sum(bt);
            if (lane == 0) dev_atomic_add_double(&out_accum[2 * batch_size + b], bt);
        }
    }
}

} // namespace

struct GpuOracleEvaluator::Impl {
    struct GpuShard {
        int device_id = 0;
        cudaStream_t stream = nullptr;
        int local_n = 0;

        SuperblockOracleSample* d_samples = nullptr;

        int cap_batch = 0;
        PartCircuit*   d_c64    = nullptr;
        PartCircuit*   d_c32    = nullptr;
        PartCircuit*   d_c16    = nullptr;
        FilterCircuit* d_filter = nullptr;
        RadiusCircuit* d_radius = nullptr;
        TxCircuit*     d_tx     = nullptr;
        double*        d_acc    = nullptr; // 3 * cap_batch doubles
        std::vector<double> h_acc;

        void ensure_batch_capacity(int needed_batch) {
            if (needed_batch <= cap_batch) return;
            const int new_cap = std::max(needed_batch, std::max(512, cap_batch * 2));
            HCDT_CUDA_CHECK(cudaSetDevice(device_id));

            if (d_c64)    { HCDT_CUDA_CHECK(cudaFree(d_c64));    d_c64    = nullptr; }
            if (d_c32)    { HCDT_CUDA_CHECK(cudaFree(d_c32));    d_c32    = nullptr; }
            if (d_c16)    { HCDT_CUDA_CHECK(cudaFree(d_c16));    d_c16    = nullptr; }
            if (d_filter) { HCDT_CUDA_CHECK(cudaFree(d_filter)); d_filter = nullptr; }
            if (d_radius) { HCDT_CUDA_CHECK(cudaFree(d_radius)); d_radius = nullptr; }
            if (d_tx)     { HCDT_CUDA_CHECK(cudaFree(d_tx));     d_tx     = nullptr; }
            if (d_acc)    { HCDT_CUDA_CHECK(cudaFree(d_acc));    d_acc    = nullptr; }

            HCDT_CUDA_CHECK(cudaMalloc(&d_c64,    static_cast<size_t>(new_cap) * sizeof(PartCircuit)));
            HCDT_CUDA_CHECK(cudaMalloc(&d_c32,    static_cast<size_t>(new_cap) * sizeof(PartCircuit)));
            HCDT_CUDA_CHECK(cudaMalloc(&d_c16,    static_cast<size_t>(new_cap) * sizeof(PartCircuit)));
            HCDT_CUDA_CHECK(cudaMalloc(&d_filter, static_cast<size_t>(new_cap) * sizeof(FilterCircuit)));
            HCDT_CUDA_CHECK(cudaMalloc(&d_radius, static_cast<size_t>(new_cap) * sizeof(RadiusCircuit)));
            HCDT_CUDA_CHECK(cudaMalloc(&d_tx,     static_cast<size_t>(new_cap) * sizeof(TxCircuit)));
            HCDT_CUDA_CHECK(cudaMalloc(&d_acc,    static_cast<size_t>(new_cap) * 3u * sizeof(double)));

            h_acc.assign(static_cast<size_t>(new_cap) * 3u, 0.0);
            cap_batch = new_cap;
        }

        void release() {
            cudaSetDevice(device_id);
            if (d_acc)     { cudaFree(d_acc);     d_acc     = nullptr; }
            if (d_tx)      { cudaFree(d_tx);      d_tx      = nullptr; }
            if (d_radius)  { cudaFree(d_radius);  d_radius  = nullptr; }
            if (d_filter)  { cudaFree(d_filter);  d_filter  = nullptr; }
            if (d_c16)     { cudaFree(d_c16);     d_c16     = nullptr; }
            if (d_c32)     { cudaFree(d_c32);     d_c32     = nullptr; }
            if (d_c64)     { cudaFree(d_c64);     d_c64     = nullptr; }
            if (d_samples) { cudaFree(d_samples); d_samples = nullptr; }
            cap_batch = 0;
        }
    };

    int num_gpus = 0;
    size_t corpus_size = 0;
    uint64_t total_inter_mbs = 0;
    std::vector<GpuShard> shards;

    Impl(const MultiGpuManager& gpu_mgr,
         const std::vector<SuperblockOracleSample>& corpus)
        : num_gpus(std::max(1, gpu_mgr.num_gpus())),
          corpus_size(corpus.size()),
          shards(static_cast<size_t>(std::max(1, gpu_mgr.num_gpus())))
    {
        for (const auto& smp : corpus) {
            for (int m = 0; m < 16; ++m) {
                if (smp.mb_is_inter[m] != 0) {
                    ++total_inter_mbs;
                }
            }
        }

        try {
            for (int g = 0; g < num_gpus; ++g) {
                GpuShard& sh = shards[g];
                sh.device_id = gpu_mgr.device(g).device_id;
                sh.stream = gpu_mgr.stream(g);

                const size_t begin_idx = (corpus_size * static_cast<size_t>(g)) / static_cast<size_t>(num_gpus);
                const size_t end_idx   = (corpus_size * static_cast<size_t>(g + 1)) / static_cast<size_t>(num_gpus);
                sh.local_n = static_cast<int>(end_idx - begin_idx);

                HCDT_CUDA_CHECK(cudaSetDevice(sh.device_id));
                if (sh.local_n > 0) {
                    const size_t bytes = static_cast<size_t>(sh.local_n) * sizeof(SuperblockOracleSample);
                    HCDT_CUDA_CHECK(cudaMalloc(&sh.d_samples, bytes));
                    HCDT_CUDA_CHECK(cudaMemcpyAsync(
                        sh.d_samples, corpus.data() + begin_idx, bytes,
                        cudaMemcpyHostToDevice, sh.stream));
                    sh.ensure_batch_capacity(512);
                    HCDT_CUDA_CHECK(cudaStreamSynchronize(sh.stream));
                }
            }
            HCDT_CUDA_CHECK(cudaSetDevice(0));
        } catch (...) {
            for (auto& sh : shards) {
                sh.release();
            }
            cudaSetDevice(0);
            throw;
        }
    }

    ~Impl() {
        for (auto& sh : shards) {
            sh.release();
        }
        cudaSetDevice(0);
    }
};

GpuOracleEvaluator::GpuOracleEvaluator(
    const MultiGpuManager& gpu_mgr,
    const std::vector<SuperblockOracleSample>& corpus)
    : impl_(new Impl(gpu_mgr, corpus))
{}

GpuOracleEvaluator::~GpuOracleEvaluator() {
    delete impl_;
    impl_ = nullptr;
}

void GpuOracleEvaluator::evaluate_partition_batch(
    const BilinearCircuit<24, 4, 20>* c64_batch,
    const BilinearCircuit<24, 4, 20>* c32_batch,
    const BilinearCircuit<24, 4, 20>* c16_batch,
    int batch_size,
    double* out_mean_rd_costs)
{
    if (batch_size <= 0 || !out_mean_rd_costs) return;

    for (int b = 0; b < batch_size; ++b) {
        out_mean_rd_costs[b] = 0.0;
    }
    if (!impl_ || impl_->corpus_size == 0 || !c64_batch || !c32_batch || !c16_batch) {
        return;
    }

    const int num_gpus = impl_->num_gpus;
    const double inv_n = 1.0 / static_cast<double>(impl_->corpus_size);

    for (int b0 = 0; b0 < batch_size; b0 += kMaxBatchSlice) {
        const int cur_batch = std::min(kMaxBatchSlice, batch_size - b0);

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
                    Impl::GpuShard& sh = impl_->shards[g];
                    if (sh.local_n > 0) {
                        HCDT_CUDA_CHECK(cudaSetDevice(sh.device_id));
                        sh.ensure_batch_capacity(cur_batch);

                        const size_t c_bytes = static_cast<size_t>(cur_batch) * sizeof(PartCircuit);
                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            sh.d_c64, c64_batch + b0, c_bytes, cudaMemcpyHostToDevice, sh.stream));
                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            sh.d_c32, c32_batch + b0, c_bytes, cudaMemcpyHostToDevice, sh.stream));
                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            sh.d_c16, c16_batch + b0, c_bytes, cudaMemcpyHostToDevice, sh.stream));
                        HCDT_CUDA_CHECK(cudaMemsetAsync(
                            sh.d_acc, 0, static_cast<size_t>(cur_batch) * sizeof(double), sh.stream));

                        const int tiles_x = std::max(1, std::min(128, (sh.local_n + kEvalThreads - 1) / kEvalThreads));
                        const dim3 grid(static_cast<unsigned int>(tiles_x),
                                        static_cast<unsigned int>(cur_batch));
                        kernel_eval_partition_batch<<<grid, kEvalThreads, 0, sh.stream>>>(
                            sh.d_samples, sh.local_n,
                            sh.d_c64, sh.d_c32, sh.d_c16,
                            cur_batch, sh.d_acc);

                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            sh.h_acc.data(), sh.d_acc,
                            static_cast<size_t>(cur_batch) * sizeof(double),
                            cudaMemcpyDeviceToHost, sh.stream));
                        HCDT_CUDA_CHECK(cudaStreamSynchronize(sh.stream));
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) {
                        first_err = std::current_exception();
                    }
                }
            }
        }

        if (first_err) {
            cudaSetDevice(0);
            std::rethrow_exception(first_err);
        }

        for (int b = 0; b < cur_batch; ++b) {
            double total = 0.0;
            for (int g = 0; g < num_gpus; ++g) {
                const Impl::GpuShard& sh = impl_->shards[g];
                if (sh.local_n > 0) {
                    total += sh.h_acc[b];
                }
            }
            out_mean_rd_costs[b0 + b] = total * inv_n;
        }
    }

    HCDT_CUDA_CHECK(cudaSetDevice(0));
}

void GpuOracleEvaluator::evaluate_aux_circuits(
    const BilinearCircuit<12, 3, 14>* filter_batch,
    const BilinearCircuit<12, 3, 12>* radius_batch,
    const BilinearCircuit<12, 4, 14>* tx_batch,
    int batch_size,
    double* out_filter_costs,
    double* out_radius_costs,
    double* out_tx_costs)
{
    if (batch_size <= 0) return;

    const bool eval_filter = (filter_batch != nullptr && out_filter_costs != nullptr);
    const bool eval_radius = (radius_batch != nullptr && out_radius_costs != nullptr);
    const bool eval_tx     = (tx_batch     != nullptr && out_tx_costs     != nullptr);

    if (out_filter_costs) {
        for (int b = 0; b < batch_size; ++b) out_filter_costs[b] = 0.0;
    }
    if (out_radius_costs) {
        for (int b = 0; b < batch_size; ++b) out_radius_costs[b] = 0.0;
    }
    if (out_tx_costs) {
        for (int b = 0; b < batch_size; ++b) out_tx_costs[b] = 0.0;
    }

    if (!impl_ || impl_->corpus_size == 0 || impl_->total_inter_mbs == 0 ||
        (!eval_filter && !eval_radius && !eval_tx)) {
        return;
    }

    const int num_gpus = impl_->num_gpus;
    const double inv_mbs = 1.0 / static_cast<double>(impl_->total_inter_mbs);

    for (int b0 = 0; b0 < batch_size; b0 += kMaxBatchSlice) {
        const int cur_batch = std::min(kMaxBatchSlice, batch_size - b0);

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
                    Impl::GpuShard& sh = impl_->shards[g];
                    if (sh.local_n > 0) {
                        HCDT_CUDA_CHECK(cudaSetDevice(sh.device_id));
                        sh.ensure_batch_capacity(cur_batch);

                        if (eval_filter) {
                            HCDT_CUDA_CHECK(cudaMemcpyAsync(
                                sh.d_filter, filter_batch + b0,
                                static_cast<size_t>(cur_batch) * sizeof(FilterCircuit),
                                cudaMemcpyHostToDevice, sh.stream));
                        }
                        if (eval_radius) {
                            HCDT_CUDA_CHECK(cudaMemcpyAsync(
                                sh.d_radius, radius_batch + b0,
                                static_cast<size_t>(cur_batch) * sizeof(RadiusCircuit),
                                cudaMemcpyHostToDevice, sh.stream));
                        }
                        if (eval_tx) {
                            HCDT_CUDA_CHECK(cudaMemcpyAsync(
                                sh.d_tx, tx_batch + b0,
                                static_cast<size_t>(cur_batch) * sizeof(TxCircuit),
                                cudaMemcpyHostToDevice, sh.stream));
                        }

                        HCDT_CUDA_CHECK(cudaMemsetAsync(
                            sh.d_acc, 0, static_cast<size_t>(cur_batch) * 3u * sizeof(double), sh.stream));

                        const int total_mbs = sh.local_n * 16;
                        const int tiles_x = std::max(1, std::min(128, (total_mbs + kEvalThreads - 1) / kEvalThreads));
                        const dim3 grid(static_cast<unsigned int>(tiles_x),
                                        static_cast<unsigned int>(cur_batch));

                        kernel_eval_aux_batch<<<grid, kEvalThreads, 0, sh.stream>>>(
                            sh.d_samples, total_mbs,
                            eval_filter ? sh.d_filter : nullptr,
                            eval_radius ? sh.d_radius : nullptr,
                            eval_tx     ? sh.d_tx     : nullptr,
                            eval_filter, eval_radius, eval_tx,
                            cur_batch, sh.d_acc);

                        HCDT_CUDA_CHECK(cudaMemcpyAsync(
                            sh.h_acc.data(), sh.d_acc,
                            static_cast<size_t>(cur_batch) * 3u * sizeof(double),
                            cudaMemcpyDeviceToHost, sh.stream));
                        HCDT_CUDA_CHECK(cudaStreamSynchronize(sh.stream));
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) {
                        first_err = std::current_exception();
                    }
                }
            }
        }

        if (first_err) {
            cudaSetDevice(0);
            std::rethrow_exception(first_err);
        }

        for (int b = 0; b < cur_batch; ++b) {
            double sum_f = 0.0, sum_r = 0.0, sum_t = 0.0;
            for (int g = 0; g < num_gpus; ++g) {
                const Impl::GpuShard& sh = impl_->shards[g];
                if (sh.local_n > 0) {
                    sum_f += sh.h_acc[0 * cur_batch + b];
                    sum_r += sh.h_acc[1 * cur_batch + b];
                    sum_t += sh.h_acc[2 * cur_batch + b];
                }
            }
            if (eval_filter) out_filter_costs[b0 + b] = sum_f * inv_mbs;
            if (eval_radius) out_radius_costs[b0 + b] = sum_r * inv_mbs;
            if (eval_tx)     out_tx_costs[b0 + b]     = sum_t * inv_mbs;
        }
    }

    HCDT_CUDA_CHECK(cudaSetDevice(0));
}

} // namespace hcdt
