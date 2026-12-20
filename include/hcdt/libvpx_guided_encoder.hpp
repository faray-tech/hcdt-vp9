#pragma once

#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/common.hpp"
#include <cstdint>

namespace hcdt {

struct TranscodeOptions;
struct TranscodeStats;

enum class TranscodeBackend : uint8_t {
    CudaFast = 0,
    LibvpxStock = 1,
    LibvpxGuided = 2
};

enum class GuidanceAblationMask : uint8_t {
    AllNoAq = 0,
    PartitionOnly = 1,
    PartPlusMv = 2,
    PartMvFilter = 3,
    WithAq = 4,
    MvOnly = 5,
    FilterOnly = 6,
    TxOnly = 7
};

struct LibvpxTranscodeStatsExtras {
    double part_hard_lock_pct = 0.0;
    double part_soft_shortlist_pct = 0.0;
    double mv_local_refine_pct = 0.0;
    double filter_pruned_pct = 0.0;
    double tx_pruned_pct = 0.0;
    double intra_pruned_pct = 0.0;
    double skip_early_exit_pct = 0.0;
    double avg_qp_used = 0.0;
    uint64_t total_partition_nodes = 0;
    uint64_t part_hard_locked_nodes = 0;
    uint64_t part_soft_shortlist_nodes = 0;
    uint64_t total_mv_searches = 0;
    uint64_t mv_local_refined = 0;
    uint64_t mv_cand_injected = 0;
    uint64_t total_filter_evals = 0;
    uint64_t filter_pruned_evals = 0;
    uint64_t total_tx_evals = 0;
    uint64_t tx_pruned_evals = 0;
    uint64_t total_intra_evals = 0;
    uint64_t intra_pruned_evals = 0;
    uint64_t total_skip_checks = 0;
    uint64_t skip_early_exits = 0;
};

bool run_libvpx_transcode(
    const MultiGpuManager& gpu_mgr,
    const DiscoveredTranscodeModel& model,
    const TranscodeOptions& opts,
    TranscodeStats& out_stats,
    LibvpxTranscodeStatsExtras* out_extras = nullptr);

} // namespace hcdt
