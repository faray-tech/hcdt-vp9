#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/quant_segment_dp.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <algorithm>

namespace hcdt {

namespace {

const char* kNodeFeatNames[kNumNodeFeatures] = {
    "mv_var_log",           // 0
    "horz_bisect_mv_jump",  // 1
    "vert_bisect_mv_jump",  // 2
    "quad_diag_saddle",     // 3
    "horz_half_internal_v", // 4
    "vert_half_internal_v", // 5
    "affine_div_zoom",      // 6
    "affine_curl_rot",      // 7
    "max_cross_mv_shear",   // 8
    "src_part_density",     // 9
    "src_aspect_aniso",     // 10
    "intra_fraction",       // 11
    "skip_fraction",        // 12
    "bwd_ref_mismatch",     // 13
    "wiener_res_log",       // 14
    "res_horz_asym",        // 15
    "res_vert_asym",        // 16
    "res_high_freq_ratio",  // 17
    "spatial_tex_var_log",  // 18
    "horz_edge_contrast",   // 19
    "vert_edge_contrast",   // 20
    "h264_qp_norm",         // 21
    "vp9_lambda_log",       // 22
    "mvjump_over_lambda"    // 23
};

const char* kAuxFeatNames[kNumLeafAuxFeatures] = {
    "qpel_is_half_x",       // 0
    "qpel_is_quarter_x",    // 1
    "qpel_is_half_y",       // 2
    "qpel_is_quarter_y",    // 3
    "mv_mag_log",           // 4
    "local_mv_var_log",     // 5
    "wiener_res_log",       // 6
    "high_freq_ratio",      // 7
    "spatial_grad_log",     // 8
    "src_block_size_log",   // 9
    "h264_qp_norm",         // 10
    "vp9_lambda_log"        // 11
};

template <int NumIn, int NumOut, int MaxRank>
void dump_circuit_json(std::ostream& os,
                       const char* name,
                       const BilinearCircuit<NumIn, NumOut, MaxRank>& c,
                       const char* const* feat_names) {
    os << "    \"" << name << "\": {\n";
    os << "      \"num_inputs\": " << NumIn << ",\n";
    os << "      \"num_outputs\": " << NumOut << ",\n";
    os << "      \"active_rank\": " << c.active_rank << ",\n";
    os << "      \"nonzero_integer_factors\": " << c.count_nonzero_factors() << ",\n";
    os << "      \"bias\": [";
    for (int k = 0; k < NumOut; ++k) {
        if (k) os << ", ";
        os << std::fixed << std::setprecision(5) << c.bias[k];
    }
    os << "],\n";
    os << "      \"rank1_bilinear_terms\": [\n";
    for (int r = 0; r < c.active_rank; ++r) {
        std::ostringstream u_expr, v_expr;
        bool u_first = true, v_first = true;
        for (int i = 0; i < NumIn; ++i) {
            if (c.U[r][i] != 0) {
                if (!u_first) u_expr << (c.U[r][i] > 0 ? " + " : " - ");
                else if (c.U[r][i] < 0) u_expr << "-";
                int a = std::abs(static_cast<int>(c.U[r][i]));
                if (a != 1) u_expr << a << "*";
                u_expr << feat_names[i];
                u_first = false;
            }
            if (c.V[r][i] != 0) {
                if (!v_first) v_expr << (c.V[r][i] > 0 ? " + " : " - ");
                else if (c.V[r][i] < 0) v_expr << "-";
                int a = std::abs(static_cast<int>(c.V[r][i]));
                if (a != 1) v_expr << a << "*";
                v_expr << feat_names[i];
                v_first = false;
            }
        }
        if (u_first) u_expr << "0";
        if (v_first) v_expr << "0";

        os << "        {\"term\": " << r
           << ", \"U\": \"" << u_expr.str() << "\""
           << ", \"V\": \"" << v_expr.str() << "\""
           << ", \"C\": [";
        for (int k = 0; k < NumOut; ++k) {
            if (k) os << ", ";
            os << std::fixed << std::setprecision(5) << c.C[r][k];
        }
        os << "]}" << (r + 1 < c.active_rank ? "," : "") << "\n";
    }
    os << "      ]\n";
    os << "    }";
}

const char* codec_id_to_name(uint32_t sc) {
    switch (sc) {
        case 0: return "H.264/AVC";
        case 1: return "H.265/HEVC";
        case 2: return "AV1";
        case 3: return "VP9";
        case 4: return "VP8";
        default: return "Unknown";
    }
}

const char* codec_id_to_short_tag(uint32_t sc) {
    switch (sc) {
        case 0: return "h264";
        case 1: return "h265";
        case 2: return "av1";
        case 3: return "vp9";
        case 4: return "vp8";
        default: return "unknown";
    }
}

struct DiscoveryTelemetryV2 {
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
};

struct GuidanceThresholdsV2 {
    float part_tau_hard[3] = {1.35f, 1.25f, 1.15f};
    float part_tau_soft[3] = {0.55f, 0.50f, 0.45f};
    float mv_radius_tau_hard = 1.10f;
    float filter_tau_hard = 1.15f;
    float filter_tau_soft = 0.45f;
    float tx_tau_hard = 1.15f;
};

// Legacy version=1 binary layout for seamless backward compatibility
struct DiscoveredTranscodeModelV1 {
    uint32_t magic;
    uint32_t version;
    BilinearCircuit<24, 4, 20> part_64x64;
    BilinearCircuit<24, 4, 20> part_32x32;
    BilinearCircuit<24, 4, 20> part_16x16;
    BilinearCircuit<12, 3, 14> interp_filter;
    BilinearCircuit<12, 3, 12> subpel_radius;
    BilinearCircuit<12, 4, 14> tx_size;
    uint8_t wiener_phase_filter_lut[4][4][4];
    uint8_t h264_qp_to_vp9_qindex[52];
    uint16_t deadzone_round_dc_permille[4];
    uint16_t deadzone_round_ac_permille[4];
    float seg_spatial_var_weight;
    GopAltRefParams gop;
    DiscoveryTelemetryV2 telemetry;
};

// Legacy version=2 binary layout (7400 bytes) for seamless backward compatibility
struct DiscoveredTranscodeModelV2 {
    uint32_t magic;
    uint32_t version;
    uint32_t source_codec;
    BilinearCircuit<24, 4, 20> part_64x64;
    BilinearCircuit<24, 4, 20> part_32x32;
    BilinearCircuit<24, 4, 20> part_16x16;
    BilinearCircuit<12, 3, 14> interp_filter;
    BilinearCircuit<12, 3, 12> subpel_radius;
    BilinearCircuit<12, 4, 14> tx_size;
    uint8_t wiener_phase_filter_lut[4][4][4];
    uint8_t h264_qp_to_vp9_qindex[52];
    uint16_t deadzone_round_dc_permille[4];
    uint16_t deadzone_round_ac_permille[4];
    float seg_spatial_var_weight;
    GopAltRefParams gop;
    GuidanceThresholdsV2 thresholds;
    DiscoveryTelemetryV2 telemetry;
};

static_assert(sizeof(DiscoveredTranscodeModelV2) == 7400, "Exact v2 binary layout");

void copy_telemetry_v2(DiscoveryTelemetry& dst, const DiscoveryTelemetryV2& src) {
    dst = DiscoveryTelemetry{};
    dst.total_superblocks_evaluated = src.total_superblocks_evaluated;
    dst.total_circuit_evaluations = src.total_circuit_evaluations;
    dst.accepted_flips = src.accepted_flips;
    dst.accepted_plus_moves = src.accepted_plus_moves;
    dst.successful_rank_reductions = src.successful_rank_reductions;
    dst.initial_total_rank = src.initial_total_rank;
    dst.final_reduced_rank = src.final_reduced_rank;
    dst.oracle_mean_rd_cost = src.oracle_mean_rd_cost;
    dst.naive_1to1_mean_rd_cost = src.naive_1to1_mean_rd_cost;
    dst.heuristic_var_mean_rd_cost = src.heuristic_var_mean_rd_cost;
    dst.discovered_mean_rd_cost = src.discovered_mean_rd_cost;
    dst.regret_reduction_vs_naive_pct = src.regret_reduction_vs_naive_pct;
    dst.regret_reduction_vs_heuristic_pct = src.regret_reduction_vs_heuristic_pct;
    dst.search_wall_time_sec = src.search_wall_time_sec;
}

void mirror_normal_to_boosted_circuits(DiscoveredTranscodeModel& m) {
    m.boosted_part_64x64 = m.part_64x64;
    m.boosted_part_32x32 = m.part_32x32;
    m.boosted_part_16x16 = m.part_16x16;
    m.boosted_interp_filter = m.interp_filter;
    m.boosted_subpel_radius = m.subpel_radius;
    m.boosted_tx_size = m.tx_size;
}

void init_default_harmonic_tables(DiscoveredTranscodeModel& m) {
    m.magic = 0x48435639;
    m.version = 3;
    m.source_codec = 0;
    m.has_boosted_circuits = 0;
    m.thresholds = GuidanceThresholds{};
    for (int qp = 0; qp < 52; ++qp) {
        m.h264_qp_to_vp9_qindex[qp] = static_cast<uint8_t>(
            std::clamp(h264_qp_to_nominal_vp9_qindex(qp), 0, 255));
    }
    for (int tx = 0; tx < 4; ++tx) {
        m.deadzone_round_dc_permille[tx] = 450;
        m.deadzone_round_ac_permille[tx] = 375;
    }
    for (int py = 0; py < 4; ++py) {
        for (int px = 0; px < 4; ++px) {
            for (int fb = 0; fb < 4; ++fb) {
                m.wiener_phase_filter_lut[py][px][fb] = 0; // EIGHTTAP
            }
        }
    }
    m.seg_spatial_var_weight = 0.25f;
    m.gop.arf_interval = 8;
    m.gop.arf_qindex_boost = -22;
    m.gop.golden_qindex_boost = -14;
    m.gop.max_intra_ratio_for_arf = 0.28f;
    m.gop.max_mv_accel_for_arf = 28.0f;
    m.gop.steady_bonus_weight = 1.0f;
}

} // namespace

bool save_discovered_model_binary(const DiscoveredTranscodeModel& model, const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    DiscoveredTranscodeModel out_m = model;
    out_m.magic = 0x48435639;
    out_m.version = 3;
    ofs.write(reinterpret_cast<const char*>(&out_m), sizeof(DiscoveredTranscodeModel));
    return ofs.good();
}

bool load_discovered_model_binary(DiscoveredTranscodeModel& model, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    uint32_t hdr[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != 0x48435639) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);

    if (hdr[1] == 3) {
        DiscoveredTranscodeModel tmp{};
        ifs.read(reinterpret_cast<char*>(&tmp), sizeof(DiscoveredTranscodeModel));
        if (!ifs || tmp.magic != 0x48435639 || tmp.version != 3) {
            return false;
        }
        model = tmp;
        return true;
    }

    if (hdr[1] == 2) {
        DiscoveredTranscodeModelV2 v2{};
        ifs.read(reinterpret_cast<char*>(&v2), sizeof(DiscoveredTranscodeModelV2));
        if (!ifs || v2.magic != 0x48435639 || v2.version != 2) {
            return false;
        }
        DiscoveredTranscodeModel dst{};
        dst.magic = 0x48435639;
        dst.version = 3;
        dst.source_codec = v2.source_codec;
        dst.part_64x64 = v2.part_64x64;
        dst.part_32x32 = v2.part_32x32;
        dst.part_16x16 = v2.part_16x16;
        dst.interp_filter = v2.interp_filter;
        dst.subpel_radius = v2.subpel_radius;
        dst.tx_size = v2.tx_size;
        dst.has_boosted_circuits = 0;
        mirror_normal_to_boosted_circuits(dst);
        std::memcpy(dst.wiener_phase_filter_lut, v2.wiener_phase_filter_lut, sizeof(dst.wiener_phase_filter_lut));
        std::memcpy(dst.h264_qp_to_vp9_qindex, v2.h264_qp_to_vp9_qindex, sizeof(dst.h264_qp_to_vp9_qindex));
        std::memcpy(dst.deadzone_round_dc_permille, v2.deadzone_round_dc_permille, sizeof(dst.deadzone_round_dc_permille));
        std::memcpy(dst.deadzone_round_ac_permille, v2.deadzone_round_ac_permille, sizeof(dst.deadzone_round_ac_permille));
        dst.seg_spatial_var_weight = v2.seg_spatial_var_weight;
        dst.gop = v2.gop;
        dst.thresholds = GuidanceThresholds{};
        for (int i = 0; i < 3; ++i) {
            dst.thresholds.part_tau_hard[i] = v2.thresholds.part_tau_hard[i];
            dst.thresholds.part_tau_soft[i] = v2.thresholds.part_tau_soft[i];
            dst.thresholds.part_tau_hard_none[0][i] = v2.thresholds.part_tau_hard[i];
            dst.thresholds.part_tau_hard_split[0][i] = v2.thresholds.part_tau_hard[i];
            dst.thresholds.part_tau_soft_role[0][i] = v2.thresholds.part_tau_soft[i];
            dst.thresholds.part_tau_hard_none[1][i] =
                std::max(dst.thresholds.part_tau_hard_none[1][i], v2.thresholds.part_tau_hard[i] + 0.25f);
            dst.thresholds.part_tau_hard_split[1][i] =
                std::max(dst.thresholds.part_tau_hard_split[1][i], v2.thresholds.part_tau_hard[i] + 0.25f);
            dst.thresholds.part_tau_soft_role[1][i] =
                std::max(dst.thresholds.part_tau_soft_role[1][i], v2.thresholds.part_tau_soft[i] + 0.10f);
        }
        dst.thresholds.mv_radius_tau_hard = v2.thresholds.mv_radius_tau_hard;
        dst.thresholds.filter_tau_hard = v2.thresholds.filter_tau_hard;
        dst.thresholds.filter_tau_soft = v2.thresholds.filter_tau_soft;
        dst.thresholds.tx_tau_hard = v2.thresholds.tx_tau_hard;
        copy_telemetry_v2(dst.telemetry, v2.telemetry);
        model = dst;
        return true;
    }

    if (hdr[1] == 1) {
        DiscoveredTranscodeModelV1 v1{};
        ifs.read(reinterpret_cast<char*>(&v1), sizeof(DiscoveredTranscodeModelV1));
        if (!ifs || v1.magic != 0x48435639 || v1.version != 1) {
            return false;
        }
        DiscoveredTranscodeModel dst{};
        dst.magic = 0x48435639;
        dst.version = 3;
        dst.source_codec = 0; // H264
        dst.part_64x64 = v1.part_64x64;
        dst.part_32x32 = v1.part_32x32;
        dst.part_16x16 = v1.part_16x16;
        dst.interp_filter = v1.interp_filter;
        dst.subpel_radius = v1.subpel_radius;
        dst.tx_size = v1.tx_size;
        dst.has_boosted_circuits = 0;
        mirror_normal_to_boosted_circuits(dst);
        std::memcpy(dst.wiener_phase_filter_lut, v1.wiener_phase_filter_lut, sizeof(dst.wiener_phase_filter_lut));
        std::memcpy(dst.h264_qp_to_vp9_qindex, v1.h264_qp_to_vp9_qindex, sizeof(dst.h264_qp_to_vp9_qindex));
        std::memcpy(dst.deadzone_round_dc_permille, v1.deadzone_round_dc_permille, sizeof(dst.deadzone_round_dc_permille));
        std::memcpy(dst.deadzone_round_ac_permille, v1.deadzone_round_ac_permille, sizeof(dst.deadzone_round_ac_permille));
        dst.seg_spatial_var_weight = v1.seg_spatial_var_weight;
        dst.gop = v1.gop;
        dst.thresholds = GuidanceThresholds{};
        copy_telemetry_v2(dst.telemetry, v1.telemetry);
        model = dst;
        return true;
    }

    return false;
}

bool save_discovered_model_json(const DiscoveredTranscodeModel& m, const std::string& path) {
    std::ofstream os(path);
    if (!os) return false;

    auto write_vec3 = [&](const float v[3]) {
        os << "[" << v[0] << ", " << v[1] << ", " << v[2] << "]";
    };
    auto write_role_mat = [&](const float mat[2][3]) {
        os << "[";
        write_vec3(mat[0]);
        os << ", ";
        write_vec3(mat[1]);
        os << "]";
    };

    os << "{\n";
    os << "  \"format\": \"hcdt-vp9-discovered-model-v3\",\n";
    os << "  \"version\": " << m.version << ",\n";
    os << "  \"source_codec\": " << m.source_codec << ",\n";
    os << "  \"source_codec_name\": \"" << codec_id_to_short_tag(m.source_codec) << "\",\n";
    os << "  \"has_boosted_circuits\": " << m.has_boosted_circuits << ",\n";
    os << "  \"guidance_thresholds\": {\n";
    os << std::fixed << std::setprecision(4);
    os << "    \"part_tau_hard\": "; write_vec3(m.thresholds.part_tau_hard); os << ",\n";
    os << "    \"part_tau_soft\": "; write_vec3(m.thresholds.part_tau_soft); os << ",\n";
    os << "    \"part_tau_hard_none\": "; write_role_mat(m.thresholds.part_tau_hard_none); os << ",\n";
    os << "    \"part_tau_hard_split\": "; write_role_mat(m.thresholds.part_tau_hard_split); os << ",\n";
    os << "    \"part_tau_soft_role\": "; write_role_mat(m.thresholds.part_tau_soft_role); os << ",\n";
    os << "    \"none_max_mv_var\": "; write_vec3(m.thresholds.none_max_mv_var); os << ",\n";
    os << "    \"qp_band_tau_scale\": ["
       << m.thresholds.qp_band_tau_scale[0] << ", "
       << m.thresholds.qp_band_tau_scale[1] << ", "
       << m.thresholds.qp_band_tau_scale[2] << ", "
       << m.thresholds.qp_band_tau_scale[3] << "],\n";
    os << "    \"mv_radius_tau_hard\": " << m.thresholds.mv_radius_tau_hard << ",\n";
    os << "    \"filter_tau_hard\": " << m.thresholds.filter_tau_hard << ",\n";
    os << "    \"filter_tau_soft\": " << m.thresholds.filter_tau_soft << ",\n";
    os << "    \"tx_tau_hard\": " << m.thresholds.tx_tau_hard << "\n";
    os << "  },\n";
    os << "  \"telemetry\": {\n";
    os << "    \"superblocks_evaluated\": " << m.telemetry.total_superblocks_evaluated << ",\n";
    os << "    \"libvpx_counterfactual_sbs\": " << m.telemetry.libvpx_counterfactual_sbs << ",\n";
    os << "    \"boosted_role_sbs\": " << m.telemetry.boosted_role_sbs << ",\n";
    os << "    \"total_circuit_evaluations\": " << m.telemetry.total_circuit_evaluations << ",\n";
    os << "    \"accepted_flips\": " << m.telemetry.accepted_flips << ",\n";
    os << "    \"accepted_plus_moves\": " << m.telemetry.accepted_plus_moves << ",\n";
    os << "    \"successful_rank_reductions\": " << m.telemetry.successful_rank_reductions << ",\n";
    os << "    \"initial_total_rank\": " << m.telemetry.initial_total_rank << ",\n";
    os << "    \"final_reduced_rank\": " << m.telemetry.final_reduced_rank << ",\n";
    os << "    \"boosted_initial_rank\": " << m.telemetry.boosted_initial_rank << ",\n";
    os << "    \"boosted_final_rank\": " << m.telemetry.boosted_final_rank << ",\n";
    os << "    \"oracle_mean_rd_cost\": " << std::fixed << std::setprecision(3) << m.telemetry.oracle_mean_rd_cost << ",\n";
    os << "    \"naive_1to1_mean_rd_cost\": " << m.telemetry.naive_1to1_mean_rd_cost << ",\n";
    os << "    \"heuristic_var_mean_rd_cost\": " << m.telemetry.heuristic_var_mean_rd_cost << ",\n";
    os << "    \"discovered_mean_rd_cost\": " << m.telemetry.discovered_mean_rd_cost << ",\n";
    os << "    \"boosted_oracle_mean_rd\": " << m.telemetry.boosted_oracle_mean_rd << ",\n";
    os << "    \"boosted_discovered_mean_rd\": " << m.telemetry.boosted_discovered_mean_rd << ",\n";
    os << "    \"regret_reduction_vs_naive_pct\": " << std::setprecision(2) << m.telemetry.regret_reduction_vs_naive_pct << ",\n";
    os << "    \"regret_reduction_vs_heuristic_pct\": " << m.telemetry.regret_reduction_vs_heuristic_pct << ",\n";
    os << "    \"hil_calibrated_speedup\": " << std::setprecision(3) << m.telemetry.hil_calibrated_speedup << ",\n";
    os << "    \"hil_calibrated_bdrate_pct\": " << m.telemetry.hil_calibrated_bdrate_pct << ",\n";
    os << "    \"closed_loop_gpu_bdrate_gain_pct\": " << m.telemetry.closed_loop_gpu_bdrate_gain_pct << ",\n";
    os << "    \"search_wall_time_sec\": " << std::setprecision(3) << m.telemetry.search_wall_time_sec << "\n";
    os << "  },\n";

    os << "  \"gop_altref_params\": {\n";
    os << "    \"arf_interval\": " << m.gop.arf_interval << ",\n";
    os << "    \"arf_qindex_boost\": " << m.gop.arf_qindex_boost << ",\n";
    os << "    \"golden_qindex_boost\": " << m.gop.golden_qindex_boost << ",\n";
    os << "    \"max_intra_ratio_for_arf\": " << m.gop.max_intra_ratio_for_arf << ",\n";
    os << "    \"max_mv_accel_for_arf\": " << m.gop.max_mv_accel_for_arf << "\n";
    os << "  },\n";

    os << "  \"deadzone_permille\": {\n";
    os << "    \"dc\": [" << m.deadzone_round_dc_permille[0] << ", "
       << m.deadzone_round_dc_permille[1] << ", "
       << m.deadzone_round_dc_permille[2] << ", "
       << m.deadzone_round_dc_permille[3] << "],\n";
    os << "    \"ac\": [" << m.deadzone_round_ac_permille[0] << ", "
       << m.deadzone_round_ac_permille[1] << ", "
       << m.deadzone_round_ac_permille[2] << ", "
       << m.deadzone_round_ac_permille[3] << "]\n";
    os << "  },\n";

    os << "  \"wiener_to_vp9_phase_lut\": [\n";
    for (int py = 0; py < 4; ++py) {
        os << "    [";
        for (int px = 0; px < 4; ++px) {
            if (px) os << ", ";
            os << "[" << int(m.wiener_phase_filter_lut[py][px][0]) << ","
               << int(m.wiener_phase_filter_lut[py][px][1]) << ","
               << int(m.wiener_phase_filter_lut[py][px][2]) << ","
               << int(m.wiener_phase_filter_lut[py][px][3]) << "]";
        }
        os << "]" << (py < 3 ? "," : "") << "\n";
    }
    os << "  ],\n";

    os << "  \"circuits\": {\n";
    dump_circuit_json(os, "part_64x64", m.part_64x64, kNodeFeatNames); os << ",\n";
    dump_circuit_json(os, "part_32x32", m.part_32x32, kNodeFeatNames); os << ",\n";
    dump_circuit_json(os, "part_16x16", m.part_16x16, kNodeFeatNames); os << ",\n";
    dump_circuit_json(os, "interp_filter", m.interp_filter, kAuxFeatNames); os << ",\n";
    dump_circuit_json(os, "subpel_radius", m.subpel_radius, kAuxFeatNames); os << ",\n";
    dump_circuit_json(os, "tx_size", m.tx_size, kAuxFeatNames); os << "\n";
    os << "  },\n";

    os << "  \"boosted_circuits\": {\n";
    dump_circuit_json(os, "boosted_part_64x64", m.boosted_part_64x64, kNodeFeatNames); os << ",\n";
    dump_circuit_json(os, "boosted_part_32x32", m.boosted_part_32x32, kNodeFeatNames); os << ",\n";
    dump_circuit_json(os, "boosted_part_16x16", m.boosted_part_16x16, kNodeFeatNames); os << ",\n";
    dump_circuit_json(os, "boosted_interp_filter", m.boosted_interp_filter, kAuxFeatNames); os << ",\n";
    dump_circuit_json(os, "boosted_subpel_radius", m.boosted_subpel_radius, kAuxFeatNames); os << ",\n";
    dump_circuit_json(os, "boosted_tx_size", m.boosted_tx_size, kAuxFeatNames); os << "\n";
    os << "  }\n";
    os << "}\n";
    return os.good();
}

void print_discovered_model_report(const DiscoveredTranscodeModel& m) {
    printf("\n================================================================================\n");
    printf("  HCDT-VP9 DISCOVERED TRANSCODING CIRCUIT & LUT REPORT\n");
    printf("================================================================================\n");
    printf("  Model Version / Source Codec : v%u (%s [id=%u] -> VP9, boosted=%u)\n",
           m.version, codec_id_to_name(m.source_codec), m.source_codec, m.has_boosted_circuits);
    printf("  Corpus Superblocks Evaluated : %llu (libvpx_cf=%llu, boosted=%llu)\n",
           static_cast<unsigned long long>(m.telemetry.total_superblocks_evaluated),
           static_cast<unsigned long long>(m.telemetry.libvpx_counterfactual_sbs),
           static_cast<unsigned long long>(m.telemetry.boosted_role_sbs));
    printf("  Total Candidate Evaluations  : %llu (%.2f s wall time)\n",
           static_cast<unsigned long long>(m.telemetry.total_circuit_evaluations),
           m.telemetry.search_wall_time_sec);
    printf("  Flip-Graph Transitions       : %llu flips | %llu plus-moves | %llu rank reductions\n",
           static_cast<unsigned long long>(m.telemetry.accepted_flips),
           static_cast<unsigned long long>(m.telemetry.accepted_plus_moves),
           static_cast<unsigned long long>(m.telemetry.successful_rank_reductions));
    printf("  Normal Bilinear Tensor Rank  : %d -> %d (reduced by %d!)\n",
           m.telemetry.initial_total_rank,
           m.telemetry.final_reduced_rank,
           m.telemetry.initial_total_rank - m.telemetry.final_reduced_rank);
    printf("    - Partition 64/32/16 Rank  : %d (%d nnz) | %d (%d nnz) | %d (%d nnz)\n",
           m.part_64x64.active_rank, m.part_64x64.count_nonzero_factors(),
           m.part_32x32.active_rank, m.part_32x32.count_nonzero_factors(),
           m.part_16x16.active_rank, m.part_16x16.count_nonzero_factors());
    printf("    - Filter / Radius / TX     : %d | %d | %d\n",
           m.interp_filter.active_rank, m.subpel_radius.active_rank, m.tx_size.active_rank);
    if (m.has_boosted_circuits) {
        printf("  Boosted ARF/GF Tensor Rank   : %d -> %d (Oracle %.2f -> Discovered %.2f)\n",
               m.telemetry.boosted_initial_rank, m.telemetry.boosted_final_rank,
               m.telemetry.boosted_oracle_mean_rd, m.telemetry.boosted_discovered_mean_rd);
        printf("    - Boosted Part 64/32/16    : %d | %d | %d  (Filter/Rad/TX: %d | %d | %d)\n",
               m.boosted_part_64x64.active_rank, m.boosted_part_32x32.active_rank,
               m.boosted_part_16x16.active_rank, m.boosted_interp_filter.active_rank,
               m.boosted_subpel_radius.active_rank, m.boosted_tx_size.active_rank);
    }
    printf("--------------------------------------------------------------------------------\n");
    printf("  Exact Ground-Truth VP9 Superblock Rate-Distortion (J = SSE + lambda * Bits):\n");
    printf("    * Exhaustive Tree-DP Oracle*      : %10.2f  (0.00%% regret bound)\n",
           m.telemetry.oracle_mean_rd_cost);
    printf("    * Naive 1:1 H.264 MB Mapping      : %10.2f  (+%.2f regret)\n",
           m.telemetry.naive_1to1_mean_rd_cost,
           m.telemetry.naive_1to1_mean_rd_cost - m.telemetry.oracle_mean_rd_cost);
    printf("    * Hand-Tuned Variance Heuristic   : %10.2f  (+%.2f regret)\n",
           m.telemetry.heuristic_var_mean_rd_cost,
           m.telemetry.heuristic_var_mean_rd_cost - m.telemetry.oracle_mean_rd_cost);
    printf("    * Flip-Graph Discovered Circuits  : %10.2f  (+%.2f regret)\n",
           m.telemetry.discovered_mean_rd_cost,
           m.telemetry.discovered_mean_rd_cost - m.telemetry.oracle_mean_rd_cost);
    printf("    => Regret Reduction vs Naive 1:1  : %.2f%% | vs Heuristic: %.2f%%\n",
           m.telemetry.regret_reduction_vs_naive_pct,
           m.telemetry.regret_reduction_vs_heuristic_pct);
    if (m.telemetry.hil_calibrated_speedup > 0.0 || m.telemetry.closed_loop_gpu_bdrate_gain_pct != 0.0) {
        printf("    => HIL Calibrated Speedup / BD    : %.2fx / %+.2f%% | Closed-Loop GPU BD Gain: %+.2f%%\n",
               m.telemetry.hil_calibrated_speedup,
               m.telemetry.hil_calibrated_bdrate_pct,
               m.telemetry.closed_loop_gpu_bdrate_gain_pct);
    }
    printf("  Harmonic RDOQ Deadzones (permille)  : DC=[%u,%u,%u,%u] AC=[%u,%u,%u,%u]\n",
           m.deadzone_round_dc_permille[0], m.deadzone_round_dc_permille[1],
           m.deadzone_round_dc_permille[2], m.deadzone_round_dc_permille[3],
           m.deadzone_round_ac_permille[0], m.deadzone_round_ac_permille[1],
           m.deadzone_round_ac_permille[2], m.deadzone_round_ac_permille[3]);
    printf("  GOP AltRef Policy                   : interval=%d, arf_boost=%d, gld_boost=%d\n",
           m.gop.arf_interval, m.gop.arf_qindex_boost, m.gop.golden_qindex_boost);
    printf("  Guidance Thresholds (norm_margin)   :\n");
    printf("    * Normal Hard NONE / SPLIT        : [%.3f,%.3f,%.3f] / [%.3f,%.3f,%.3f]\n",
           m.thresholds.part_tau_hard_none[0][0], m.thresholds.part_tau_hard_none[0][1], m.thresholds.part_tau_hard_none[0][2],
           m.thresholds.part_tau_hard_split[0][0], m.thresholds.part_tau_hard_split[0][1], m.thresholds.part_tau_hard_split[0][2]);
    printf("    * Boosted Hard NONE / SPLIT       : [%.3f,%.3f,%.3f] / [%.3f,%.3f,%.3f]\n",
           m.thresholds.part_tau_hard_none[1][0], m.thresholds.part_tau_hard_none[1][1], m.thresholds.part_tau_hard_none[1][2],
           m.thresholds.part_tau_hard_split[1][0], m.thresholds.part_tau_hard_split[1][1], m.thresholds.part_tau_hard_split[1][2]);
    printf("    * Soft Role Normal / Boosted      : [%.3f,%.3f,%.3f] / [%.3f,%.3f,%.3f]\n",
           m.thresholds.part_tau_soft_role[0][0], m.thresholds.part_tau_soft_role[0][1], m.thresholds.part_tau_soft_role[0][2],
           m.thresholds.part_tau_soft_role[1][0], m.thresholds.part_tau_soft_role[1][1], m.thresholds.part_tau_soft_role[1][2]);
    printf("    * NONE Max MV Var | QP Band Scale : [%.2f,%.2f,%.2f] | [%.2f,%.2f,%.2f,%.2f]\n",
           m.thresholds.none_max_mv_var[0], m.thresholds.none_max_mv_var[1], m.thresholds.none_max_mv_var[2],
           m.thresholds.qp_band_tau_scale[0], m.thresholds.qp_band_tau_scale[1],
           m.thresholds.qp_band_tau_scale[2], m.thresholds.qp_band_tau_scale[3]);
    printf("    * Filter Hard/Soft | Rad | TX     : %.3f / %.3f | %.3f | %.3f\n",
           m.thresholds.filter_tau_hard, m.thresholds.filter_tau_soft,
           m.thresholds.mv_radius_tau_hard, m.thresholds.tx_tau_hard);
    printf("================================================================================\n\n");
}

// Baseline 1: Naive 1:1 H.264 Macroblock Mapping (splits 64->32->16 unconditionally, keeps 16x16)
DiscoveredTranscodeModel make_naive_1to1_baseline_model() {
    DiscoveredTranscodeModel m{};
    m.part_64x64.clear();
    m.part_32x32.clear();
    m.part_16x16.clear();
    m.interp_filter.clear();
    m.subpel_radius.clear();
    m.tx_size.clear();

    // Always SPLIT 64x64 -> 32x32 -> 16x16, then NONE at 16x16 (1:1 H.264 MB grid)
    m.part_64x64.bias[3] = 10.0f;
    m.part_32x32.bias[3] = 10.0f;
    m.part_16x16.bias[0] = 10.0f;

    // Default EIGHTTAP (0), radius 1 (qpel), TX_8X8 (1)
    m.interp_filter.bias[0] = 5.0f;
    m.subpel_radius.bias[1] = 5.0f;
    m.tx_size.bias[1] = 5.0f;

    init_default_harmonic_tables(m);
    mirror_normal_to_boosted_circuits(m);
    return m;
}

// Baseline 2: Conventional human hand-crafted variance & MV-jump heuristic
DiscoveredTranscodeModel make_handcrafted_heuristic_baseline_model() {
    DiscoveredTranscodeModel m = make_naive_1to1_baseline_model();
    m.part_64x64.clear();
    m.part_32x32.clear();
    m.part_16x16.clear();

    // Hand-written linear heuristic: merge if mv_var_log is small, HORZ if horz_jump > vert_jump, etc.
    auto setup_heur = [](BilinearCircuit<24, 4, 20>& c, float merge_bias, float split_thresh) {
        c.bias[0] = merge_bias;       // NONE
        c.linear[0][0] = -1.2f;       // penalize mv_var_log
        c.linear[0][9] = -0.8f;       // penalize src_part_density

        c.bias[1] = 0.2f;             // HORZ
        c.linear[1][1] = 1.1f;        // reward horz_bisect_mv_jump
        c.linear[1][4] = -0.9f;       // penalize internal var

        c.bias[2] = 0.2f;             // VERT
        c.linear[2][2] = 1.1f;        // reward vert_bisect_mv_jump
        c.linear[2][5] = -0.9f;       // penalize internal var

        c.bias[3] = -split_thresh;    // SPLIT
        c.linear[3][0] = 1.0f;        // mv_var_log
        c.linear[3][3] = 0.9f;        // quad_diag_saddle
        c.linear[3][9] = 0.7f;        // src_part_density
    };

    setup_heur(m.part_64x64, 2.2f, 1.4f);
    setup_heur(m.part_32x32, 2.0f, 1.6f);
    setup_heur(m.part_16x16, 2.5f, 2.2f);
    mirror_normal_to_boosted_circuits(m);
    return m;
}

} // namespace hcdt
