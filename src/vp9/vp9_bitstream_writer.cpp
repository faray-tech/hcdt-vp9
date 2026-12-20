#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "hcdt/common.hpp"
#include "hcdt/vp9_spec_wrapper.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
#include "./vpx_config.h"
#include "vpx_dsp/bitwriter.h"
#include "vpx_dsp/bitwriter_buffer.h"
#include "vpx_dsp/prob.h"
#include "vp9/common/vp9_alloccommon.h"
#include "vp9/common/vp9_blockd.h"
#include "vp9/common/vp9_common.h"
#include "vp9/common/vp9_common_data.h"
#include "vp9/common/vp9_entropy.h"
#include "vp9/common/vp9_entropymode.h"
#include "vp9/common/vp9_entropymv.h"
#include "vp9/common/vp9_mvref_common.h"
#include "vp9/common/vp9_onyxc_int.h"
#include "vp9/common/vp9_pred_common.h"
#include "vp9/common/vp9_quant_common.h"
#include "vp9/common/vp9_scan.h"
#include "vp9/common/vp9_seg_common.h"
#include "vp9/common/vp9_tile_common.h"
#include "vp9/encoder/vp9_cost.h"
#include "vp9/encoder/vp9_subexp.h"
#include "vp9/encoder/vp9_treewriter.h"
}

namespace hcdt {

namespace {

// -----------------------------------------------------------------------------
// Normative VP9 Token & Mode Encoding Tables
// (Defined locally so we only link against the pure-C vpx_vp9_spec target)
// -----------------------------------------------------------------------------

struct PackedCoefToken {
    const vpx_prob* context_tree;
    int16_t token;
    int16_t extra;
};

struct LocalExtraBitSpec {
    const vpx_prob* prob;
    int len;
    int base_val;
};

static const vpx_tree_index kVp9CoefTree[TREE_SIZE(ENTROPY_TOKENS)] = {
    -EOB_TOKEN, 2,
    -ZERO_TOKEN, 4,
    -ONE_TOKEN, 6,
    8, 12,
    -TWO_TOKEN, 10,
    -THREE_TOKEN, -FOUR_TOKEN,
    14, 16,
    -CATEGORY1_TOKEN, -CATEGORY2_TOKEN,
    18, 20,
    -CATEGORY3_TOKEN, -CATEGORY4_TOKEN,
    -CATEGORY5_TOKEN, -CATEGORY6_TOKEN
};

static const vp9_token kVp9CoefEncodings[ENTROPY_TOKENS] = {
    {2, 2},   {6, 3},   {28, 5},  {58, 6},  {59, 6},  {60, 6},
    {61, 6},  {124, 7}, {125, 7}, {126, 7}, {127, 7}, {0, 1}
};

static const LocalExtraBitSpec kVp9ExtraBits[ENTROPY_TOKENS] = {
    {nullptr, 0, 0},                        // ZERO_TOKEN
    {nullptr, 0, 1},                        // ONE_TOKEN
    {nullptr, 0, 2},                        // TWO_TOKEN
    {nullptr, 0, 3},                        // THREE_TOKEN
    {nullptr, 0, 4},                        // FOUR_TOKEN
    {vp9_cat1_prob, 1, CAT1_MIN_VAL},       // CATEGORY1_TOKEN
    {vp9_cat2_prob, 2, CAT2_MIN_VAL},       // CATEGORY2_TOKEN
    {vp9_cat3_prob, 3, CAT3_MIN_VAL},       // CATEGORY3_TOKEN
    {vp9_cat4_prob, 4, CAT4_MIN_VAL},       // CATEGORY4_TOKEN
    {vp9_cat5_prob, 5, CAT5_MIN_VAL},       // CATEGORY5_TOKEN
    {vp9_cat6_prob, 14, CAT6_MIN_VAL},      // CATEGORY6_TOKEN
    {nullptr, 0, 0}                         // EOB_TOKEN
};

static const vp9_token kIntraModeEncodings[INTRA_MODES] = {
    {0, 1},   {6, 3},   {28, 5},  {30, 5},  {58, 6},
    {59, 6},  {126, 7}, {127, 7}, {62, 6},  {2, 2}
};

static const vp9_token kSwitchableInterpEncodings[SWITCHABLE_FILTERS] = {
    {0, 1}, {2, 2}, {3, 2}
};

static const vp9_token kPartitionEncodings[PARTITION_TYPES] = {
    {0, 1}, {2, 2}, {6, 3}, {7, 3}
};

static const vp9_token kInterModeEncodings[INTER_MODES] = {
    {2, 2}, {6, 3}, {0, 1}, {7, 3}
};

inline void get_coef_token_extra(int v, int16_t* token, int16_t* extra) {
    const int sign = (v < 0) ? 1 : 0;
    const int mag = (v < 0) ? -v : v;
    if (mag == 0) {
        *token = ZERO_TOKEN;
        *extra = 0;
    } else if (mag == 1) {
        *token = ONE_TOKEN;
        *extra = static_cast<int16_t>(sign);
    } else if (mag == 2) {
        *token = TWO_TOKEN;
        *extra = static_cast<int16_t>(sign);
    } else if (mag == 3) {
        *token = THREE_TOKEN;
        *extra = static_cast<int16_t>(sign);
    } else if (mag == 4) {
        *token = FOUR_TOKEN;
        *extra = static_cast<int16_t>(sign);
    } else if (mag < CAT2_MIN_VAL) {
        *token = CATEGORY1_TOKEN;
        *extra = static_cast<int16_t>(((mag - CAT1_MIN_VAL) << 1) | sign);
    } else if (mag < CAT3_MIN_VAL) {
        *token = CATEGORY2_TOKEN;
        *extra = static_cast<int16_t>(((mag - CAT2_MIN_VAL) << 1) | sign);
    } else if (mag < CAT4_MIN_VAL) {
        *token = CATEGORY3_TOKEN;
        *extra = static_cast<int16_t>(((mag - CAT3_MIN_VAL) << 1) | sign);
    } else if (mag < CAT5_MIN_VAL) {
        *token = CATEGORY4_TOKEN;
        *extra = static_cast<int16_t>(((mag - CAT4_MIN_VAL) << 1) | sign);
    } else if (mag < CAT6_MIN_VAL) {
        *token = CATEGORY5_TOKEN;
        *extra = static_cast<int16_t>(((mag - CAT5_MIN_VAL) << 1) | sign);
    } else {
        const int clamped_mag = std::min(mag, CAT6_MIN_VAL + ((1 << 14) - 1));
        *token = CATEGORY6_TOKEN;
        *extra = static_cast<int16_t>(((clamped_mag - CAT6_MIN_VAL) << 1) | sign);
    }
}

inline void put_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) {
    put_u32_le(dst, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    put_u32_le(dst + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
}

inline void put_u32_be(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void prob_diff_update_tree(
    const vpx_tree_index* tree,
    vpx_prob* probs,
    const unsigned int* counts,
    int n,
    vpx_writer* w) {
    unsigned int branch_ct[32][2];
    vp9_tree_probs_from_distribution(tree, branch_ct, counts);
    for (int i = 0; i < n - 1; ++i) {
        vp9_cond_prob_diff_update(w, &probs[i], branch_ct[i]);
    }
}

inline int update_mv_prob(
    vpx_writer* w,
    const unsigned int ct[2],
    vpx_prob* cur_p,
    vpx_prob upd_p) {
    const vpx_prob new_p = static_cast<vpx_prob>(get_binary_prob(ct[0], ct[1]) | 1u);
    const uint64_t old_cost = cost_branch256(ct, *cur_p) + vp9_cost_zero(upd_p);
    const uint64_t new_cost = cost_branch256(ct, new_p) + vp9_cost_one(upd_p) +
                              (7ull << VP9_PROB_COST_SHIFT);
    const int update = (old_cost > new_cost) ? 1 : 0;
    vpx_write(w, update, upd_p);
    if (update) {
        *cur_p = new_p;
        vpx_write_literal(w, new_p >> 1, 7);
    }
    return update;
}

inline void write_mv_tree_update(
    const vpx_tree_index* tree,
    vpx_prob* probs,
    const unsigned int* counts,
    int n,
    vpx_writer* w) {
    unsigned int branch_ct[32][2];
    vp9_tree_probs_from_distribution(tree, branch_ct, counts);
    for (int i = 0; i < n - 1; ++i) {
        update_mv_prob(w, branch_ct[i], &probs[i], MV_UPDATE_PROB);
    }
}

inline void write_nmv_probs_header(
    VP9_COMMON* cm,
    int usehp,
    vpx_writer* w,
    nmv_context_counts* counts) {
    nmv_context* const mvc = &cm->fc->nmvc;
    write_mv_tree_update(vp9_mv_joint_tree, mvc->joints, counts->joints, MV_JOINTS, w);

    for (int i = 0; i < 2; ++i) {
        nmv_component* comp = &mvc->comps[i];
        nmv_component_counts* comp_counts = &counts->comps[i];

        update_mv_prob(w, comp_counts->sign, &comp->sign, MV_UPDATE_PROB);
        write_mv_tree_update(vp9_mv_class_tree, comp->classes, comp_counts->classes, MV_CLASSES, w);
        write_mv_tree_update(vp9_mv_class0_tree, comp->class0, comp_counts->class0, CLASS0_SIZE, w);
        for (int j = 0; j < MV_OFFSET_BITS; ++j) {
            update_mv_prob(w, comp_counts->bits[j], &comp->bits[j], MV_UPDATE_PROB);
        }
    }

    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < CLASS0_SIZE; ++j) {
            write_mv_tree_update(
                vp9_mv_fp_tree, mvc->comps[i].class0_fp[j],
                counts->comps[i].class0_fp[j], MV_FP_SIZE, w);
        }
        write_mv_tree_update(vp9_mv_fp_tree, mvc->comps[i].fp, counts->comps[i].fp, MV_FP_SIZE, w);
    }

    if (usehp) {
        for (int i = 0; i < 2; ++i) {
            update_mv_prob(w, counts->comps[i].class0_hp, &mvc->comps[i].class0_hp, MV_UPDATE_PROB);
            update_mv_prob(w, counts->comps[i].hp, &mvc->comps[i].hp, MV_UPDATE_PROB);
        }
    }
}

inline void write_delta_q_bits(vpx_write_bit_buffer* wb, int delta_q) {
    if (delta_q != 0) {
        vpx_wb_write_bit(wb, 1);
        vpx_wb_write_literal(wb, std::abs(delta_q) & 0x0F, 4);
        vpx_wb_write_bit(wb, delta_q < 0 ? 1 : 0);
    } else {
        vpx_wb_write_bit(wb, 0);
    }
}

inline void setup_dequant_tables(VP9_COMMON* cm, MACROBLOCKD* xd) {
    cm->dequant_bit_depth = cm->bit_depth;
    xd->lossless = (cm->base_qindex == 0 && cm->y_dc_delta_q == 0 &&
                    cm->uv_dc_delta_q == 0 && cm->uv_ac_delta_q == 0) ? 1 : 0;
    if (cm->seg.enabled) {
        for (int i = 0; i < MAX_SEGMENTS; ++i) {
            const int qindex = vp9_get_qindex(&cm->seg, i, cm->base_qindex);
            cm->y_dequant[i][0] = vp9_dc_quant(qindex, cm->y_dc_delta_q, cm->bit_depth);
            cm->y_dequant[i][1] = vp9_ac_quant(qindex, 0, cm->bit_depth);
            cm->uv_dequant[i][0] = vp9_dc_quant(qindex, cm->uv_dc_delta_q, cm->bit_depth);
            cm->uv_dequant[i][1] = vp9_ac_quant(qindex, cm->uv_ac_delta_q, cm->bit_depth);
        }
    } else {
        const int qindex = cm->base_qindex;
        cm->y_dequant[0][0] = vp9_dc_quant(qindex, cm->y_dc_delta_q, cm->bit_depth);
        cm->y_dequant[0][1] = vp9_ac_quant(qindex, 0, cm->bit_depth);
        cm->uv_dequant[0][0] = vp9_dc_quant(qindex, cm->uv_dc_delta_q, cm->bit_depth);
        cm->uv_dequant[0][1] = vp9_ac_quant(qindex, cm->uv_ac_delta_q, cm->bit_depth);
    }
}

inline void write_intra_mode_tok(vpx_writer* w, PREDICTION_MODE mode, const vpx_prob* probs) {
    vp9_write_token(w, vp9_intra_mode_tree, probs, &kIntraModeEncodings[mode]);
}

inline void write_inter_mode_tok(vpx_writer* w, PREDICTION_MODE mode, const vpx_prob* probs) {
    vp9_write_token(w, vp9_inter_mode_tree, probs, &kInterModeEncodings[INTER_OFFSET(mode)]);
}

inline void write_selected_tx_size_bits(
    const VP9_COMMON* cm,
    const MACROBLOCKD* xd,
    vpx_writer* w) {
    const TX_SIZE tx_size = xd->mi[0]->tx_size;
    const BLOCK_SIZE bsize = xd->mi[0]->sb_type;
    const TX_SIZE max_tx_size = max_txsize_lookup[bsize];
    const vpx_prob* const tx_probs =
        get_tx_probs(max_tx_size, get_tx_size_context(xd), &cm->fc->tx_probs);
    vpx_write(w, tx_size != TX_4X4, tx_probs[0]);
    if (tx_size != TX_4X4 && max_tx_size >= TX_16X16) {
        vpx_write(w, tx_size != TX_8X8, tx_probs[1]);
        if (tx_size != TX_8X8 && max_tx_size >= TX_32X32) {
            vpx_write(w, tx_size != TX_16X16, tx_probs[2]);
        }
    }
}

inline void pack_block_tokens(
    vpx_writer* w,
    const PackedCoefToken* begin_tok,
    const PackedCoefToken* end_tok) {
    for (const PackedCoefToken* p = begin_tok; p < end_tok; ++p) {
        if (p->token == EOB_TOKEN) {
            vpx_write(w, 0, p->context_tree[0]);
            continue;
        }
        vpx_write(w, 1, p->context_tree[0]);
        while (p->token == ZERO_TOKEN) {
            vpx_write(w, 0, p->context_tree[1]);
            ++p;
            if (p >= end_tok) {
                return;
            }
        }

        const int t = p->token;
        const vpx_prob* const context_tree = p->context_tree;
        vpx_write(w, 1, context_tree[1]);
        if (t == ONE_TOKEN) {
            vpx_write(w, 0, context_tree[2]);
            vpx_write_bit(w, p->extra & 1);
        } else {
            const vp9_token* const a = &kVp9CoefEncodings[t];
            int v = a->value;
            int n = a->len;
            const int e = p->extra;
            vpx_write(w, 1, context_tree[2]);
            vp9_write_tree(
                w,
                vp9_coef_con_tree,
                vp9_pareto8_full[context_tree[PIVOT_NODE] - 1],
                v,
                n - UNCONSTRAINED_NODES,
                0);
            if (t >= CATEGORY1_TOKEN) {
                const LocalExtraBitSpec* const b = &kVp9ExtraBits[t];
                const uint8_t* pb = b->prob;
                v = e >> 1;
                n = b->len;
                do {
                    const int bb = (v >> --n) & 1;
                    vpx_write(w, bb, *pb++);
                } while (n > 0);
            }
            vpx_write_bit(w, e & 1);
        }
    }
}

struct BlockPassAux {
    uint8_t mode_ctx = 0;
    int_mv ref_mv0{};
    uint32_t tok_begin = 0;
    uint32_t tok_end = 0;
};

} // namespace

// =============================================================================
// IvfFileWriter Implementation
// =============================================================================

bool IvfFileWriter::open(
    const std::string& path,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const char* fourcc) {
    close();
    if (width <= 0 || height <= 0) {
        return false;
    }

    try {
        std::filesystem::path p(path);
        if (p.has_parent_path() && !p.parent_path().empty()) {
            std::filesystem::create_directories(p.parent_path());
        }
    } catch (...) {
        // Ignore directory creation errors and let fopen report if invalid.
    }

    fp_ = std::fopen(path.c_str(), "wb");
    if (!fp_) {
        return false;
    }

    width_ = width;
    height_ = height;
    fps_num_ = (fps_num > 0) ? fps_num : 30;
    fps_den_ = (fps_den > 0) ? fps_den : 1;
    frame_count_ = 0;

    uint8_t hdr[32];
    std::memset(hdr, 0, sizeof(hdr));
    hdr[0] = 'D';
    hdr[1] = 'K';
    hdr[2] = 'I';
    hdr[3] = 'F';
    put_u16_le(hdr + 4, 0);   // IVF version 0
    put_u16_le(hdr + 6, 32);  // Header size 32 bytes
    const char* fcc = (fourcc && std::strlen(fourcc) >= 4) ? fourcc : "VP90";
    hdr[8]  = static_cast<uint8_t>(fcc[0]);
    hdr[9]  = static_cast<uint8_t>(fcc[1]);
    hdr[10] = static_cast<uint8_t>(fcc[2]);
    hdr[11] = static_cast<uint8_t>(fcc[3]);
    put_u16_le(hdr + 12, static_cast<uint16_t>(width_));
    put_u16_le(hdr + 14, static_cast<uint16_t>(height_));
    put_u32_le(hdr + 16, static_cast<uint32_t>(fps_num_));
    put_u32_le(hdr + 20, static_cast<uint32_t>(fps_den_));
    put_u32_le(hdr + 24, 0);  // Patched on close()
    put_u32_le(hdr + 28, 0);  // Unused

    if (std::fwrite(hdr, 1, sizeof(hdr), fp_) != sizeof(hdr)) {
        std::fclose(fp_);
        fp_ = nullptr;
        return false;
    }
    return true;
}

bool IvfFileWriter::write_packet(const uint8_t* data, size_t size, int64_t pts) {
    if (!fp_ || (!data && size > 0)) {
        return false;
    }

    uint8_t pkt_hdr[12];
    put_u32_le(pkt_hdr, static_cast<uint32_t>(size));
    put_u64_le(pkt_hdr + 4, static_cast<uint64_t>(pts));

    if (std::fwrite(pkt_hdr, 1, sizeof(pkt_hdr), fp_) != sizeof(pkt_hdr)) {
        return false;
    }
    if (size > 0 && std::fwrite(data, 1, size, fp_) != size) {
        return false;
    }
    ++frame_count_;
    return true;
}

void IvfFileWriter::close() {
    if (!fp_) {
        return;
    }
    if (std::fseek(fp_, 24, SEEK_SET) == 0) {
        uint8_t cnt_le[4];
        put_u32_le(cnt_le, frame_count_);
        (void)std::fwrite(cnt_le, 1, sizeof(cnt_le), fp_);
    }
    std::fclose(fp_);
    fp_ = nullptr;
}

// =============================================================================
// Vp9BitstreamPacker Implementation
// =============================================================================

struct Vp9BitstreamPacker::Impl {
    int init_width = 0;
    int init_height = 0;

    VP9_COMMON cm{};
    MACROBLOCKD xd{};
    FRAME_CONTEXT fc_work{};
    FRAME_CONTEXT frame_contexts_storage[FRAME_CONTEXTS]{};

    RefCntBuffer prev_fb{};
    std::vector<MV_REF> prev_mvs;
    std::vector<MV_REF> cur_mvs;
    std::vector<MV_REF> dpb_slot_mvs[REF_FRAMES];

    std::vector<MODE_INFO> mip_storage;
    std::vector<MODE_INFO*> mi_grid_storage;
    std::vector<uint64_t> above_ctx_u64;
    std::vector<PARTITION_CONTEXT> above_seg_ctx_storage;
    std::vector<uint8_t> seg_map_0;
    std::vector<uint8_t> seg_map_1;
    tran_low_t dummy_dqcoeff[1024]{};

    vp9_coeff_count rd_coef_counts[TX_SIZES][PLANE_TYPES]{};
    unsigned int tx_block_totals[TX_SIZES]{};
    int default_skip_seg = 0;
    INTERP_FILTER frame_dominant_interp_filter = EIGHTTAP_SMOOTH;

    struct TileWork {
        MACROBLOCKD xd{};
        tran_low_t dummy_dqcoeff[1024]{};
        FRAME_COUNTS counts{};
        vp9_coeff_count rd_coef_counts[TX_SIZES][PLANE_TYPES]{};
        unsigned int tx_block_totals[TX_SIZES]{};
        uint32_t seg_leaf_counts[MAX_SEGMENTS]{};
        std::vector<PackedCoefToken> tokens;
        std::vector<uint8_t> bitbuf;
        uint32_t bytes_written = 0;
        int err = 0;
    };

    std::vector<BlockPassAux> block_aux;
    std::vector<TileWork> tile_works;
    std::vector<uint8_t> out_buf;
    std::vector<uint8_t> tile_scratch;

    vp9_token mv_joint_enc[MV_JOINTS]{};
    vp9_token mv_class_enc[MV_CLASSES]{};
    vp9_token mv_fp_enc[MV_FP_SIZE]{};

    Impl(int width, int height)
        : init_width(width), init_height(height) {
        vp9_tokens_from_tree(mv_joint_enc, vp9_mv_joint_tree);
        vp9_tokens_from_tree(mv_class_enc, vp9_mv_class_tree);
        vp9_tokens_from_tree(mv_fp_enc, vp9_mv_fp_tree);
        reset_stream();
    }

    void ensure_dimensions(int width, int height) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("Vp9BitstreamPacker: invalid dimensions");
        }
        const bool same_dims = (cm.width == width && cm.height == height && !mip_storage.empty());
        if (same_dims) {
            return;
        }

        cm.width = width;
        cm.height = height;
        cm.render_width = width;
        cm.render_height = height;
        cm.profile = PROFILE_0;
        cm.bit_depth = VPX_BITS_8;
        cm.dequant_bit_depth = VPX_BITS_8;
        cm.subsampling_x = 1;
        cm.subsampling_y = 1;
        cm.color_space = VPX_CS_UNKNOWN;
        cm.color_range = VPX_CR_STUDIO_RANGE;

        vp9_set_mb_mi(&cm, width, height);

        const size_t mi_alloc =
            static_cast<size_t>(cm.mi_stride) * static_cast<size_t>(calc_mi_size(cm.mi_rows));
        mip_storage.assign(mi_alloc, MODE_INFO{});
        mi_grid_storage.assign(mi_alloc, nullptr);
        cm.mi_alloc_size = static_cast<int>(mi_alloc);
        cm.mip = mip_storage.data();
        cm.mi = cm.mip + cm.mi_stride + 1;
        cm.mi_grid_base = mi_grid_storage.data();
        cm.mi_grid_visible = cm.mi_grid_base + cm.mi_stride + 1;

        const size_t aligned_mi_cols = static_cast<size_t>(mi_cols_aligned_to_sb(cm.mi_cols));
        const size_t above_bytes = 2 * aligned_mi_cols * MAX_MB_PLANE * sizeof(ENTROPY_CONTEXT);
        above_ctx_u64.assign((above_bytes + 7) / 8, 0ull);
        cm.above_context = reinterpret_cast<ENTROPY_CONTEXT*>(above_ctx_u64.data());
        cm.above_context_alloc_cols = cm.mi_cols;

        above_seg_ctx_storage.assign(aligned_mi_cols, 0);
        cm.above_seg_context = above_seg_ctx_storage.data();

        const size_t mi_cells = static_cast<size_t>(cm.mi_rows) * static_cast<size_t>(cm.mi_cols);
        seg_map_0.assign(mi_cells, 0);
        seg_map_1.assign(mi_cells, 0);
        cm.seg_map_array[0] = seg_map_0.data();
        cm.seg_map_array[1] = seg_map_1.data();
        cm.seg_map_alloc_size = static_cast<int>(mi_cells);
        cm.seg_map_idx = 0;
        cm.prev_seg_map_idx = 1;
        cm.current_frame_seg_map = cm.seg_map_array[0];
        cm.last_frame_seg_map = cm.seg_map_array[1];

        prev_mvs.assign(mi_cells, MV_REF{});
        cur_mvs.assign(mi_cells, MV_REF{});
        for (int s = 0; s < REF_FRAMES; ++s) {
            dpb_slot_mvs[s].assign(mi_cells, MV_REF{});
        }
        prev_fb.mvs = prev_mvs.data();
        prev_fb.mi_rows = cm.mi_rows;
        prev_fb.mi_cols = cm.mi_cols;
        cm.prev_frame = &prev_fb;

        block_aux.resize(mi_cells);
        vp9_setup_block_planes(&xd, cm.subsampling_x, cm.subsampling_y);
    }

    void reset_stream() {
        std::memset(&cm, 0, sizeof(cm));
        std::memset(&xd, 0, sizeof(xd));
        std::memset(&fc_work, 0, sizeof(fc_work));
        std::memset(frame_contexts_storage, 0, sizeof(frame_contexts_storage));

        cm.fc = &fc_work;
        cm.frame_contexts = frame_contexts_storage;

        mip_storage.clear();
        ensure_dimensions(init_width, init_height);

        cm.frame_type = KEY_FRAME;
        cm.last_frame_type = KEY_FRAME;
        cm.show_frame = 1;
        cm.last_show_frame = 0;
        cm.show_existing_frame = 0;
        cm.intra_only = 0;
        cm.last_intra_only = 0;
        cm.last_width = 0;
        cm.last_height = 0;
        cm.use_prev_frame_mvs = 0;
        cm.error_resilient_mode = 0;
        cm.frame_parallel_decoding_mode = 1;
        cm.refresh_frame_context = 1;
        cm.reset_frame_context = 0;
        cm.frame_context_idx = 0;
        cm.tx_mode = TX_MODE_SELECT;
        cm.interp_filter = SWITCHABLE;
        cm.reference_mode = SINGLE_REFERENCE;

        vp9_setup_past_independence(&cm);
    }

    int mv_component_bit_cost(int comp, const nmv_component* mvcomp, int usehp) const {
        if (comp == 0) {
            return 0;
        }
        int offset = 0;
        const int sign = (comp < 0) ? 1 : 0;
        const int mag = sign ? -comp : comp;
        const int mv_class = vp9_get_mv_class(mag - 1, &offset);
        const int d = offset >> 3;
        const int fr = (offset >> 1) & 3;
        const int hp = offset & 1;

        int cost = vp9_cost_bit(mvcomp->sign, sign);
        cost += treed_cost(
            vp9_mv_class_tree,
            mvcomp->classes,
            mv_class_enc[mv_class].value,
            mv_class_enc[mv_class].len);

        if (mv_class == MV_CLASS_0) {
            cost += vp9_cost_bit(mvcomp->class0[0], d);
            cost += treed_cost(
                vp9_mv_fp_tree,
                mvcomp->class0_fp[d],
                mv_fp_enc[fr].value,
                mv_fp_enc[fr].len);
            if (usehp) {
                cost += vp9_cost_bit(mvcomp->class0_hp, hp);
            }
        } else {
            const int n = mv_class + CLASS0_BITS - 1;
            for (int i = 0; i < n; ++i) {
                cost += vp9_cost_bit(mvcomp->bits[i], (d >> i) & 1);
            }
            cost += treed_cost(
                vp9_mv_fp_tree,
                mvcomp->fp,
                mv_fp_enc[fr].value,
                mv_fp_enc[fr].len);
            if (usehp) {
                cost += vp9_cost_bit(mvcomp->hp, hp);
            }
        }
        return cost;
    }

    int mv_diff_bit_cost(const MV& diff, const nmv_context* nmvc, int usehp) const {
        const MV_JOINT_TYPE j = vp9_get_mv_joint(&diff);
        int cost = treed_cost(
            vp9_mv_joint_tree,
            nmvc->joints,
            mv_joint_enc[j].value,
            mv_joint_enc[j].len);
        if (mv_joint_vertical(j)) {
            cost += mv_component_bit_cost(diff.row, &nmvc->comps[0], usehp);
        }
        if (mv_joint_horizontal(j)) {
            cost += mv_component_bit_cost(diff.col, &nmvc->comps[1], usehp);
        }
        return cost;
    }

    void encode_mv_component_bits(
        vpx_writer* w,
        int comp,
        const nmv_component* mvcomp,
        int usehp) const {
        assert(comp != 0);
        int offset = 0;
        const int sign = (comp < 0) ? 1 : 0;
        const int mag = sign ? -comp : comp;
        const int mv_class = vp9_get_mv_class(mag - 1, &offset);
        const int d = offset >> 3;
        const int fr = (offset >> 1) & 3;
        const int hp = offset & 1;

        vpx_write(w, sign, mvcomp->sign);
        vp9_write_token(w, vp9_mv_class_tree, mvcomp->classes, &mv_class_enc[mv_class]);

        if (mv_class == MV_CLASS_0) {
            vpx_write(w, d, mvcomp->class0[0]);
        } else {
            const int n = mv_class + CLASS0_BITS - 1;
            for (int i = 0; i < n; ++i) {
                vpx_write(w, (d >> i) & 1, mvcomp->bits[i]);
            }
        }

        vp9_write_token(
            w,
            vp9_mv_fp_tree,
            (mv_class == MV_CLASS_0) ? mvcomp->class0_fp[d] : mvcomp->fp,
            &mv_fp_enc[fr]);

        if (usehp) {
            vpx_write(w, hp, (mv_class == MV_CLASS_0) ? mvcomp->class0_hp : mvcomp->hp);
        }
    }

    void encode_mv_bits(
        vpx_writer* w,
        const MV* mv,
        const MV* ref,
        const nmv_context* mvctx,
        int allow_hp) const {
        const MV diff = {
            static_cast<int16_t>(mv->row - ref->row),
            static_cast<int16_t>(mv->col - ref->col)
        };
        const MV_JOINT_TYPE j = vp9_get_mv_joint(&diff);
        const int usehp = (allow_hp && use_mv_hp(ref)) ? 1 : 0;

        vp9_write_token(w, vp9_mv_joint_tree, mvctx->joints, &mv_joint_enc[j]);
        if (mv_joint_vertical(j)) {
            encode_mv_component_bits(w, diff.row, &mvctx->comps[0], usehp);
        }
        if (mv_joint_horizontal(j)) {
            encode_mv_component_bits(w, diff.col, &mvctx->comps[1], usehp);
        }
    }

    const int16_t* get_morton_qcoeff_ptr(
        const EncodedVp9FrameData& frame,
        int plane,
        int mi_row,
        int mi_col,
        int r4,
        int c4) const {
        const size_t sb_idx =
            static_cast<size_t>(mi_row >> 3) * static_cast<size_t>(frame.sb_cols) +
            static_cast<size_t>(mi_col >> 3);
        size_t slot_idx = sb_idx;
        if (!frame.sb_qcoeff_slot.empty()) {
            const int32_t cslot = frame.sb_qcoeff_slot[sb_idx];
            if (cslot < 0) {
                return nullptr;
            }
            slot_idx = static_cast<size_t>(cslot);
        }
        if (plane == 0) {
            const uint32_t b4_r = static_cast<uint32_t>(((mi_row & 7) << 1) + r4);
            const uint32_t b4_c = static_cast<uint32_t>(((mi_col & 7) << 1) + c4);
            const uint32_t m = morton2d_u16(b4_r, b4_c);
            return &frame.qcoeff_y[slot_idx * 4096u + static_cast<size_t>(m) * 16u];
        } else if (plane == 1) {
            const uint32_t uv_r = static_cast<uint32_t>((mi_row & 7) + r4);
            const uint32_t uv_c = static_cast<uint32_t>((mi_col & 7) + c4);
            const uint32_t m_uv = morton2d_u16(uv_r, uv_c);
            return &frame.qcoeff_u[slot_idx * 1024u + static_cast<size_t>(m_uv) * 16u];
        } else {
            const uint32_t uv_r = static_cast<uint32_t>((mi_row & 7) + r4);
            const uint32_t uv_c = static_cast<uint32_t>((mi_col & 7) + c4);
            const uint32_t m_uv = morton2d_u16(uv_r, uv_c);
            return &frame.qcoeff_v[slot_idx * 1024u + static_cast<size_t>(m_uv) * 16u];
        }
    }

    static bool has_morton_eob(const EncodedVp9FrameData& frame, int plane) {
        if (plane == 0) return !frame.eob_y.empty();
        if (plane == 1) return !frame.eob_u.empty();
        return !frame.eob_v.empty();
    }

    uint16_t get_morton_eob(
        const EncodedVp9FrameData& frame,
        int plane,
        int mi_row,
        int mi_col,
        int r4,
        int c4) const {
        const size_t sb_idx =
            static_cast<size_t>(mi_row >> 3) * static_cast<size_t>(frame.sb_cols) +
            static_cast<size_t>(mi_col >> 3);
        if (plane == 0) {
            const uint32_t b4_r = static_cast<uint32_t>(((mi_row & 7) << 1) + r4);
            const uint32_t b4_c = static_cast<uint32_t>(((mi_col & 7) << 1) + c4);
            const uint32_t m = morton2d_u16(b4_r, b4_c);
            return frame.eob_y[sb_idx * 256u + static_cast<size_t>(m)];
        } else if (plane == 1) {
            const uint32_t uv_r = static_cast<uint32_t>((mi_row & 7) + r4);
            const uint32_t uv_c = static_cast<uint32_t>((mi_col & 7) + c4);
            const uint32_t m_uv = morton2d_u16(uv_r, uv_c);
            return frame.eob_u[sb_idx * 64u + static_cast<size_t>(m_uv)];
        } else {
            const uint32_t uv_r = static_cast<uint32_t>((mi_row & 7) + r4);
            const uint32_t uv_c = static_cast<uint32_t>((mi_col & 7) + c4);
            const uint32_t m_uv = morton2d_u16(uv_r, uv_c);
            return frame.eob_v[sb_idx * 64u + static_cast<size_t>(m_uv)];
        }
    }

    static int compute_scan_eob(const int16_t* qcoeff, const int16_t* scan, int tx_eob) {
        for (int c = tx_eob - 1; c >= 0; --c) {
            if (qcoeff[scan[c]] != 0) {
                return c + 1;
            }
        }
        return 0;
    }

    bool block_has_any_nonzero_coeff(
        const MACROBLOCKD& cur_xd,
        const EncodedVp9FrameData& frame,
        BLOCK_SIZE bsize,
        int mi_row,
        int mi_col) const {
        const MODE_INFO* mi = cur_xd.mi[0];
        for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
            const macroblockd_plane* pd = &cur_xd.plane[plane];
            const TX_SIZE tx_size = plane ? get_uv_tx_size(mi, pd) : mi->tx_size;
            const BLOCK_SIZE plane_bsize = get_plane_block_size(bsize, pd);
            const int num_4x4_w = num_4x4_blocks_wide_lookup[plane_bsize];
            const int num_4x4_h = num_4x4_blocks_high_lookup[plane_bsize];
            const int max_blocks_wide =
                num_4x4_w + (cur_xd.mb_to_right_edge >= 0
                                 ? 0
                                 : (cur_xd.mb_to_right_edge >> (5 + pd->subsampling_x)));
            const int max_blocks_high =
                num_4x4_h + (cur_xd.mb_to_bottom_edge >= 0
                                 ? 0
                                 : (cur_xd.mb_to_bottom_edge >> (5 + pd->subsampling_y)));
            const int step = 1 << tx_size;

            if (has_morton_eob(frame, plane)) {
                for (int r = 0; r < max_blocks_high; r += step) {
                    for (int c = 0; c < max_blocks_wide; c += step) {
                        if (get_morton_eob(frame, plane, mi_row, mi_col, r, c) > 0) {
                            return true;
                        }
                    }
                }
            } else {
                const int tx_eob = 16 << (tx_size << 1);
                const PLANE_TYPE type = get_plane_type(plane);
                const ScanOrder* so = get_scan(&cur_xd, tx_size, type, 0);
                for (int r = 0; r < max_blocks_high; r += step) {
                    for (int c = 0; c < max_blocks_wide; c += step) {
                        const int16_t* qcoeff =
                            get_morton_qcoeff_ptr(frame, plane, mi_row, mi_col, r, c);
                        if (!qcoeff) {
                            continue;
                        }
                        for (int k = 0; k < tx_eob; ++k) {
                            if (qcoeff[so->scan[k]] != 0) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    void tokenize_leaf_block(
        TileWork& tw,
        const EncodedVp9FrameData& frame,
        BLOCK_SIZE bsize,
        int mi_row,
        int mi_col) {
        MACROBLOCKD& cur_xd = tw.xd;
        MODE_INFO* const mi = cur_xd.mi[0];
        const PLANE_TYPE y_type = PLANE_TYPE_Y;
        (void)y_type;
        const int ref = is_inter_block(mi) ? 1 : 0;

        for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
            macroblockd_plane* const pd = &cur_xd.plane[plane];
            const TX_SIZE tx_size = plane ? get_uv_tx_size(mi, pd) : mi->tx_size;
            const BLOCK_SIZE plane_bsize = get_plane_block_size(bsize, pd);
            const int num_4x4_w = num_4x4_blocks_wide_lookup[plane_bsize];
            const int num_4x4_h = num_4x4_blocks_high_lookup[plane_bsize];
            const int max_blocks_wide =
                num_4x4_w + (cur_xd.mb_to_right_edge >= 0
                                 ? 0
                                 : (cur_xd.mb_to_right_edge >> (5 + pd->subsampling_x)));
            const int max_blocks_high =
                num_4x4_h + (cur_xd.mb_to_bottom_edge >= 0
                                 ? 0
                                 : (cur_xd.mb_to_bottom_edge >> (5 + pd->subsampling_y)));
            const int step = 1 << tx_size;
            const int tx_eob = 16 << (tx_size << 1);
            const PLANE_TYPE type = get_plane_type(plane);
            const ScanOrder* const so = get_scan(&cur_xd, tx_size, type, 0);
            const int16_t* const scan = so->scan;
            const int16_t* const nb = so->neighbors;
            const uint8_t* const band = get_band_translate(tx_size);

            unsigned int(*const counts)[COEFF_CONTEXTS][ENTROPY_TOKENS] =
                tw.rd_coef_counts[tx_size][type][ref];
            vpx_prob(*const coef_probs)[COEFF_CONTEXTS][UNCONSTRAINED_NODES] =
                cm.fc->coef_probs[tx_size][type][ref];
            unsigned int(*const eob_branch)[COEFF_CONTEXTS] =
                tw.counts.eob_branch[tx_size][type][ref];

            uint8_t token_cache[32 * 32];

            const bool plane_has_eob = has_morton_eob(frame, plane);

            for (int r = 0; r < max_blocks_high; r += step) {
                for (int c = 0; c < max_blocks_wide; c += step) {
                    const bool known_zero =
                        plane_has_eob && (get_morton_eob(frame, plane, mi_row, mi_col, r, c) == 0);
                    const int16_t* const qcoeff =
                        known_zero ? nullptr : get_morton_qcoeff_ptr(frame, plane, mi_row, mi_col, r, c);
                    const int eob = (known_zero || !qcoeff) ? 0 : compute_scan_eob(qcoeff, scan, tx_eob);
                    int pt = get_entropy_context(
                        tx_size, pd->above_context + c, pd->left_context + r);
                    int idx = 0;

                    while (idx < eob) {
                        int v = qcoeff[scan[idx]];
                        ++eob_branch[band[idx]][pt];

                        while (v == 0) {
                            tw.tokens.push_back(PackedCoefToken{
                                coef_probs[band[idx]][pt], ZERO_TOKEN, 0});
                            ++counts[band[idx]][pt][ZERO_TOKEN];
                            token_cache[scan[idx]] = 0;
                            ++idx;
                            pt = get_coef_context(nb, token_cache, idx);
                            v = qcoeff[scan[idx]];
                        }

                        int16_t tok = 0;
                        int16_t ext = 0;
                        get_coef_token_extra(v, &tok, &ext);
                        tw.tokens.push_back(PackedCoefToken{
                            coef_probs[band[idx]][pt], tok, ext});
                        ++counts[band[idx]][pt][tok];
                        token_cache[scan[idx]] = vp9_pt_energy_class[tok];
                        ++idx;
                        pt = get_coef_context(nb, token_cache, idx);
                    }

                    if (idx < tx_eob) {
                        ++eob_branch[band[idx]][pt];
                        tw.tokens.push_back(PackedCoefToken{
                            coef_probs[band[idx]][pt], EOB_TOKEN, 0});
                        ++counts[band[idx]][pt][EOB_TOKEN];
                    }

                    vp9_set_contexts(&cur_xd, pd, plane_bsize, tx_size, idx > 0 ? 1 : 0, c, r);
                    ++tw.tx_block_totals[tx_size];
                }
            }
        }
    }

    bool is_leaf_y_uv_phase_zero(int mi_row, int mi_col, BLOCK_SIZE bsize, MV target_mv) const {
        const int bw_mi = num_8x8_blocks_wide_lookup[bsize];
        const int bh_mi = num_8x8_blocks_high_lookup[bsize];
        auto clamp_plane_q4 = [&](int bw_px, int bh_px, int ss_x, int ss_y, int& out_r_q4, int& out_c_q4) {
            const int mb_to_top_edge    = -((mi_row * 8) * 8);
            const int mb_to_bottom_edge =  ((cm.mi_rows - bh_mi - mi_row) * 8) * 8;
            const int mb_to_left_edge   = -((mi_col * 8) * 8);
            const int mb_to_right_edge  =  ((cm.mi_cols - bw_mi - mi_col) * 8) * 8;
            const int spel_left   = (4 + bw_px) << 4;
            const int spel_right  = spel_left - 16;
            const int spel_top    = (4 + bh_px) << 4;
            const int spel_bottom = spel_top - 16;
            const int row_q4 = static_cast<int16_t>(target_mv.row * (1 << (1 - ss_y)));
            const int col_q4 = static_cast<int16_t>(target_mv.col * (1 << (1 - ss_x)));
            const int min_col = mb_to_left_edge   * (1 << (1 - ss_x)) - spel_left;
            const int max_col = mb_to_right_edge  * (1 << (1 - ss_x)) + spel_right;
            const int min_row = mb_to_top_edge    * (1 << (1 - ss_y)) - spel_top;
            const int max_row = mb_to_bottom_edge * (1 << (1 - ss_y)) + spel_bottom;
            out_c_q4 = std::clamp(col_q4, min_col, max_col);
            out_r_q4 = std::clamp(row_q4, min_row, max_row);
        };
        int y_r_q4 = 0, y_c_q4 = 0;
        int uv_r_q4 = 0, uv_c_q4 = 0;
        clamp_plane_q4(bw_mi * 8, bh_mi * 8, 0, 0, y_r_q4, y_c_q4);
        clamp_plane_q4(bw_mi * 4, bh_mi * 4, cm.subsampling_x, cm.subsampling_y, uv_r_q4, uv_c_q4);
        return ((y_r_q4 | y_c_q4 | uv_r_q4 | uv_c_q4) & 15) == 0;
    }

    void scan_leaf_interp_filter(
        const EncodedVp9FrameData& frame,
        int mi_row,
        int mi_col,
        BLOCK_SIZE bsize,
        uint32_t (&subpel_filt_counts)[SWITCHABLE_FILTERS],
        uint32_t& total_subpel_inter) const {
        const GpuEncodedMiCell& cell =
            frame.mi_grid[static_cast<size_t>(mi_row) * static_cast<size_t>(cm.mi_cols) +
                          static_cast<size_t>(mi_col)];
        if (cell.ref_frame0 <= INTRA_FRAME || cell.ref_frame0 > ALTREF_FRAME) return;
        MV tmv = {cell.mv_row_q3, cell.mv_col_q3};
        if (!cm.allow_high_precision_mv) {
            tmv.row = static_cast<int16_t>(tmv.row & ~1);
            tmv.col = static_cast<int16_t>(tmv.col & ~1);
        }
        if (!is_leaf_y_uv_phase_zero(mi_row, mi_col, bsize, tmv)) {
            const int f = std::clamp<int>(cell.interp_filter, 0, SWITCHABLE_FILTERS - 1);
            ++subpel_filt_counts[f];
            ++total_subpel_inter;
        }
    }

    void scan_sb_interp_filters(
        const EncodedVp9FrameData& frame,
        int mi_row,
        int mi_col,
        BLOCK_SIZE bsize,
        uint32_t (&subpel_filt_counts)[SWITCHABLE_FILTERS],
        uint32_t& total_subpel_inter) const {
        if (mi_row >= cm.mi_rows || mi_col >= cm.mi_cols) return;
        const int bsl = b_width_log2_lookup[bsize];
        const int hbs = (1 << bsl) / 4;
        const bool has_rows = (mi_row + hbs) < cm.mi_rows;
        const bool has_cols = (mi_col + hbs) < cm.mi_cols;
        const GpuEncodedMiCell& cell =
            frame.mi_grid[static_cast<size_t>(mi_row) * static_cast<size_t>(cm.mi_cols) +
                          static_cast<size_t>(mi_col)];
        const BLOCK_SIZE leaf_bsize =
            static_cast<BLOCK_SIZE>(std::clamp<int>(cell.bsize, BLOCK_8X8, BLOCK_64X64));
        PARTITION_TYPE partition = partition_lookup[bsl][leaf_bsize];
        if (!has_rows && !has_cols) {
            partition = (bsize == BLOCK_8X8) ? PARTITION_NONE : PARTITION_SPLIT;
        } else if (!has_rows && has_cols) {
            if (partition != PARTITION_HORZ && partition != PARTITION_SPLIT) {
                partition = (bsize == BLOCK_8X8) ? PARTITION_NONE : PARTITION_SPLIT;
            }
        } else if (has_rows && !has_cols) {
            if (partition != PARTITION_VERT && partition != PARTITION_SPLIT) {
                partition = (bsize == BLOCK_8X8) ? PARTITION_NONE : PARTITION_SPLIT;
            }
        }
        const BLOCK_SIZE subsize = get_subsize(bsize, partition);
        switch (partition) {
            case PARTITION_NONE:
                scan_leaf_interp_filter(frame, mi_row, mi_col, subsize, subpel_filt_counts, total_subpel_inter);
                break;
            case PARTITION_HORZ:
                scan_leaf_interp_filter(frame, mi_row, mi_col, subsize, subpel_filt_counts, total_subpel_inter);
                if (mi_row + hbs < cm.mi_rows) {
                    scan_leaf_interp_filter(frame, mi_row + hbs, mi_col, subsize, subpel_filt_counts, total_subpel_inter);
                }
                break;
            case PARTITION_VERT:
                scan_leaf_interp_filter(frame, mi_row, mi_col, subsize, subpel_filt_counts, total_subpel_inter);
                if (mi_col + hbs < cm.mi_cols) {
                    scan_leaf_interp_filter(frame, mi_row, mi_col + hbs, subsize, subpel_filt_counts, total_subpel_inter);
                }
                break;
            default:
                scan_sb_interp_filters(frame, mi_row, mi_col, subsize, subpel_filt_counts, total_subpel_inter);
                scan_sb_interp_filters(frame, mi_row, mi_col + hbs, subsize, subpel_filt_counts, total_subpel_inter);
                scan_sb_interp_filters(frame, mi_row + hbs, mi_col, subsize, subpel_filt_counts, total_subpel_inter);
                scan_sb_interp_filters(frame, mi_row + hbs, mi_col + hbs, subsize, subpel_filt_counts, total_subpel_inter);
                break;
        }
    }

    void pass1_leaf_block(
        TileWork& tw,
        const EncodedVp9FrameData& frame,
        const TileInfo& tile,
        int mi_row,
        int mi_col,
        BLOCK_SIZE bsize) {
        MACROBLOCKD& cur_xd = tw.xd;
        const GpuEncodedMiCell& cell =
            frame.mi_grid[static_cast<size_t>(mi_row) * static_cast<size_t>(cm.mi_cols) +
                          static_cast<size_t>(mi_col)];

        const int bw = num_8x8_blocks_wide_lookup[bsize];
        const int bh = num_8x8_blocks_high_lookup[bsize];
        const int x_mis = std::min(bw, cm.mi_cols - mi_col);
        const int y_mis = std::min(bh, cm.mi_rows - mi_row);
        const int grid_offset = mi_row * cm.mi_stride + mi_col;

        cur_xd.mi = cm.mi_grid_visible + grid_offset;
        MODE_INFO* const mi = &cm.mi[grid_offset];
        std::memset(mi, 0, sizeof(*mi));
        cur_xd.mi[0] = mi;
        for (int y = 0; y < y_mis; ++y) {
            for (int x = 0; x < x_mis; ++x) {
                cur_xd.mi[y * cm.mi_stride + x] = mi;
            }
        }

        set_skip_context(&cur_xd, mi_row, mi_col);
        set_mi_row_col(&cur_xd, &tile, mi_row, bh, mi_col, bw, cm.mi_rows, cm.mi_cols);

        mi->sb_type = bsize;
        mi->segment_id = cm.seg.enabled
                             ? static_cast<int8_t>(std::clamp<int>(cell.segment_id, 0, MAX_SEGMENTS - 1))
                             : 0;
        if (cm.seg.enabled) {
            for (int y = 0; y < y_mis; ++y) {
                for (int x = 0; x < x_mis; ++x) {
                    cm.current_frame_seg_map[(mi_row + y) * cm.mi_cols + (mi_col + x)] =
                        static_cast<uint8_t>(mi->segment_id);
                }
            }
        }

        const TX_SIZE max_tx = max_txsize_lookup[bsize];
        mi->tx_size = static_cast<TX_SIZE>(std::min<int>(cell.tx_size, max_tx));

        const bool intra_frame_only = (frame_is_intra_only(&cm) != 0);
        MV_REFERENCE_FRAME ref0 =
            intra_frame_only ? INTRA_FRAME : static_cast<MV_REFERENCE_FRAME>(cell.ref_frame0);
        if (ref0 < INTRA_FRAME || ref0 > ALTREF_FRAME) {
            ref0 = INTRA_FRAME;
        }
        mi->ref_frame[0] = ref0;
        mi->ref_frame[1] = NO_REF_FRAME;

        BlockPassAux& aux =
            block_aux[static_cast<size_t>(mi_row) * static_cast<size_t>(cm.mi_cols) +
                      static_cast<size_t>(mi_col)];
        aux = BlockPassAux{};

        const bool is_inter = (ref0 > INTRA_FRAME);
        if (!is_inter) {
            const PREDICTION_MODE y_mode =
                static_cast<PREDICTION_MODE>(std::clamp<int>(cell.mode, DC_PRED, TM_PRED));
            const PREDICTION_MODE uv_mode =
                static_cast<PREDICTION_MODE>(std::clamp<int>(cell.uv_mode, DC_PRED, TM_PRED));
            mi->mode = y_mode;
            mi->uv_mode = uv_mode;
            mi->interp_filter = SWITCHABLE_FILTERS;
            mi->mv[0].as_int = 0;
            mi->mv[1].as_int = 0;
            for (int k = 0; k < 4; ++k) {
                mi->bmi[k].as_mode = y_mode;
                mi->bmi[k].as_mv[0].as_int = 0;
                mi->bmi[k].as_mv[1].as_int = 0;
            }
        } else {
            int_mv mv_ref_list[MAX_MV_REF_CANDIDATES]{};
            int_mv nearest_mv{};
            int_mv near_mv{};
            uint8_t mode_context[MAX_REF_FRAMES]{};

            vp9_find_mv_refs(&cm, &cur_xd, mi, ref0, mv_ref_list, mi_row, mi_col, mode_context);
            vp9_find_best_ref_mvs(&cur_xd, cm.allow_high_precision_mv, mv_ref_list, &nearest_mv, &near_mv);

            const uint8_t mctx = mode_context[ref0];
            aux.mode_ctx = mctx;
            aux.ref_mv0 = nearest_mv;

            MV target_mv = {cell.mv_row_q3, cell.mv_col_q3};
            if (!cm.allow_high_precision_mv) {
                target_mv.row = static_cast<int16_t>(target_mv.row & ~1);
                target_mv.col = static_cast<int16_t>(target_mv.col & ~1);
            }

            const vpx_prob* const inter_probs = cm.fc->inter_mode_probs[mctx];
            auto mode_cost_fn = [&](PREDICTION_MODE m) -> int {
                const vp9_token& tok = kInterModeEncodings[INTER_OFFSET(m)];
                return treed_cost(vp9_inter_mode_tree, inter_probs, tok.value, tok.len);
            };

            const MV diff = {
                static_cast<int16_t>(target_mv.row - nearest_mv.as_mv.row),
                static_cast<int16_t>(target_mv.col - nearest_mv.as_mv.col)
            };
            const int usehp =
                (cm.allow_high_precision_mv && use_mv_hp(&nearest_mv.as_mv)) ? 1 : 0;

            PREDICTION_MODE best_mode = NEWMV;
            int best_cost = mode_cost_fn(NEWMV) + mv_diff_bit_cost(diff, &cm.fc->nmvc, usehp);

            if (target_mv.row == 0 && target_mv.col == 0) {
                const int c_zero = mode_cost_fn(ZEROMV);
                if (c_zero <= best_cost) {
                    best_cost = c_zero;
                    best_mode = ZEROMV;
                }
            }
            if (target_mv.row == nearest_mv.as_mv.row &&
                target_mv.col == nearest_mv.as_mv.col) {
                const int c_nearest = mode_cost_fn(NEARESTMV);
                if (c_nearest <= best_cost) {
                    best_cost = c_nearest;
                    best_mode = NEARESTMV;
                }
            }
            if (target_mv.row == near_mv.as_mv.row &&
                target_mv.col == near_mv.as_mv.col) {
                const int c_near = mode_cost_fn(NEARMV);
                if (c_near <= best_cost) {
                    best_cost = c_near;
                    best_mode = NEARMV;
                }
            }

            mi->mode = best_mode;
            mi->uv_mode = DC_PRED;
            if (cm.interp_filter != SWITCHABLE) {
                mi->interp_filter = cm.interp_filter;
            } else if (is_leaf_y_uv_phase_zero(mi_row, mi_col, bsize, target_mv)) {
                mi->interp_filter = frame_dominant_interp_filter;
            } else {
                mi->interp_filter =
                    static_cast<INTERP_FILTER>(std::clamp<int>(cell.interp_filter, 0, SWITCHABLE_FILTERS - 1));
            }
            mi->mv[0].as_mv = target_mv;
            mi->mv[1].as_int = 0;
            for (int k = 0; k < 4; ++k) {
                mi->bmi[k].as_mode = best_mode;
                mi->bmi[k].as_mv[0].as_mv = target_mv;
                mi->bmi[k].as_mv[1].as_int = 0;
            }
        }

        // Exact skip check from actual quantized sub-transform scan EOBs
        const bool has_nonzero = block_has_any_nonzero_coeff(cur_xd, frame, bsize, mi_row, mi_col);
        mi->skip = has_nonzero ? 0 : 1;
        if (is_inter && mi->skip) {
            mi->tx_size = max_tx;
        }
        if (cm.seg.enabled) {
            // Skipped blocks decode zero transform tokens; when loop filter is off and non-lossless,
            // collapsing skipped blocks to the zero-delta modal segment is 100% 0-LSB identical and
            // concentrates segment tree probabilities for minimal map signaling bits.
            if (mi->skip && !cur_xd.lossless && cm.lf.filter_level == 0) {
                mi->segment_id = static_cast<int8_t>(default_skip_seg);
                for (int y = 0; y < y_mis; ++y) {
                    for (int x = 0; x < x_mis; ++x) {
                        cm.current_frame_seg_map[(mi_row + y) * cm.mi_cols + (mi_col + x)] =
                            static_cast<uint8_t>(mi->segment_id);
                    }
                }
            }
            ++tw.seg_leaf_counts[mi->segment_id & 7];
        }

        // Populate current frame MV buffer for inter frames (vp9_decodemv.c:835-842)
        if (!intra_frame_only) {
            for (int y = 0; y < y_mis; ++y) {
                MV_REF* row_mvs =
                    &cur_mvs[static_cast<size_t>(mi_row + y) * static_cast<size_t>(cm.mi_cols) +
                             static_cast<size_t>(mi_col)];
                for (int x = 0; x < x_mis; ++x) {
                    row_mvs[x].ref_frame[0] = mi->ref_frame[0];
                    row_mvs[x].ref_frame[1] = mi->ref_frame[1];
                    row_mvs[x].mv[0] = mi->mv[0];
                    row_mvs[x].mv[1] = mi->mv[1];
                }
            }
        }

        // Accumulate mode / ref / tx / skip / MV counts
        const int skip_ctx = vp9_get_skip_context(&cur_xd);
        ++tw.counts.skip[skip_ctx][mi->skip];

        const bool write_tx =
            (bsize >= BLOCK_8X8 && cm.tx_mode == TX_MODE_SELECT && !(is_inter && mi->skip));
        if (write_tx) {
            const int tx_ctx = get_tx_size_context(&cur_xd);
            ++get_tx_counts(max_tx, tx_ctx, &tw.counts.tx)[mi->tx_size];
        }

        if (!intra_frame_only) {
            const int ii_ctx = get_intra_inter_context(&cur_xd);
            ++tw.counts.intra_inter[ii_ctx][is_inter ? 1 : 0];

            if (!is_inter) {
                ++tw.counts.y_mode[size_group_lookup[bsize]][mi->mode];
                ++tw.counts.uv_mode[mi->mode][mi->uv_mode];
            } else {
                const int p1_ctx = vp9_get_pred_context_single_ref_p1(&cur_xd);
                const int bit0 = (mi->ref_frame[0] != LAST_FRAME) ? 1 : 0;
                ++tw.counts.single_ref[p1_ctx][0][bit0];
                if (bit0) {
                    const int p2_ctx = vp9_get_pred_context_single_ref_p2(&cur_xd);
                    const int bit1 = (mi->ref_frame[0] != GOLDEN_FRAME) ? 1 : 0;
                    ++tw.counts.single_ref[p2_ctx][1][bit1];
                }

                ++tw.counts.inter_mode[aux.mode_ctx][INTER_OFFSET(mi->mode)];

                if (cm.interp_filter == SWITCHABLE) {
                    const int fctx = get_pred_context_switchable_interp(&cur_xd);
                    ++tw.counts.switchable_interp[fctx][mi->interp_filter];
                }

                if (mi->mode == NEWMV) {
                    const MV diff = {
                        static_cast<int16_t>(mi->mv[0].as_mv.row - aux.ref_mv0.as_mv.row),
                        static_cast<int16_t>(mi->mv[0].as_mv.col - aux.ref_mv0.as_mv.col)
                    };
                    vp9_inc_mv(&diff, &tw.counts.mv);
                }
            }
        }

        aux.tok_begin = static_cast<uint32_t>(tw.tokens.size());
        if (mi->skip) {
            reset_skip_context(&cur_xd, bsize);
        } else {
            tokenize_leaf_block(tw, frame, bsize, mi_row, mi_col);
        }
        aux.tok_end = static_cast<uint32_t>(tw.tokens.size());
    }

    void pass1_sb(
        TileWork& tw,
        const EncodedVp9FrameData& frame,
        const TileInfo& tile,
        int mi_row,
        int mi_col,
        BLOCK_SIZE bsize) {
        if (mi_row >= cm.mi_rows || mi_col >= cm.mi_cols) {
            return;
        }

        const int bsl = b_width_log2_lookup[bsize];
        const int hbs = (1 << bsl) / 4;
        const bool has_rows = (mi_row + hbs) < cm.mi_rows;
        const bool has_cols = (mi_col + hbs) < cm.mi_cols;

        const GpuEncodedMiCell& cell =
            frame.mi_grid[static_cast<size_t>(mi_row) * static_cast<size_t>(cm.mi_cols) +
                          static_cast<size_t>(mi_col)];
        const BLOCK_SIZE leaf_bsize =
            static_cast<BLOCK_SIZE>(std::clamp<int>(cell.bsize, BLOCK_8X8, BLOCK_64X64));

        PARTITION_TYPE partition = partition_lookup[bsl][leaf_bsize];
        if (!has_rows && !has_cols) {
            partition = (bsize == BLOCK_8X8) ? PARTITION_NONE : PARTITION_SPLIT;
        } else if (!has_rows && has_cols) {
            if (partition != PARTITION_HORZ && partition != PARTITION_SPLIT) {
                partition = (bsize == BLOCK_8X8) ? PARTITION_NONE : PARTITION_SPLIT;
            }
        } else if (has_rows && !has_cols) {
            if (partition != PARTITION_VERT && partition != PARTITION_SPLIT) {
                partition = (bsize == BLOCK_8X8) ? PARTITION_NONE : PARTITION_SPLIT;
            }
        }

        if (bsize > BLOCK_8X8) {
            const int pctx = partition_plane_context(&tw.xd, mi_row, mi_col, bsize);
            ++tw.counts.partition[pctx][partition];
        } else {
            const int pctx = partition_plane_context(&tw.xd, mi_row, mi_col, BLOCK_8X8);
            ++tw.counts.partition[pctx][PARTITION_NONE];
        }

        const BLOCK_SIZE subsize = get_subsize(bsize, partition);
        switch (partition) {
            case PARTITION_NONE:
                pass1_leaf_block(tw, frame, tile, mi_row, mi_col, subsize);
                break;
            case PARTITION_HORZ:
                pass1_leaf_block(tw, frame, tile, mi_row, mi_col, subsize);
                if (mi_row + hbs < cm.mi_rows) {
                    pass1_leaf_block(tw, frame, tile, mi_row + hbs, mi_col, subsize);
                }
                break;
            case PARTITION_VERT:
                pass1_leaf_block(tw, frame, tile, mi_row, mi_col, subsize);
                if (mi_col + hbs < cm.mi_cols) {
                    pass1_leaf_block(tw, frame, tile, mi_row, mi_col + hbs, subsize);
                }
                break;
            default:
                assert(partition == PARTITION_SPLIT);
                pass1_sb(tw, frame, tile, mi_row, mi_col, subsize);
                pass1_sb(tw, frame, tile, mi_row, mi_col + hbs, subsize);
                pass1_sb(tw, frame, tile, mi_row + hbs, mi_col, subsize);
                pass1_sb(tw, frame, tile, mi_row + hbs, mi_col + hbs, subsize);
                break;
        }

        if (bsize >= BLOCK_8X8 && (bsize == BLOCK_8X8 || partition != PARTITION_SPLIT)) {
            update_partition_context(&tw.xd, mi_row, mi_col, subsize, bsize);
        }
    }

    void update_coef_probs_tx(vpx_writer* bc, TX_SIZE tx_size) {
        if (tx_block_totals[tx_size] <= 20) {
            vpx_write_bit(bc, 0);
            return;
        }

        vp9_coeff_stats branch_ct[PLANE_TYPES]{};
        vp9_coeff_probs_model new_probs[PLANE_TYPES]{};

        for (int i = 0; i < PLANE_TYPES; ++i) {
            for (int j = 0; j < REF_TYPES; ++j) {
                for (int k = 0; k < COEF_BANDS; ++k) {
                    for (int l = 0; l < BAND_COEFF_CONTEXTS(k); ++l) {
                        vp9_tree_probs_from_distribution(
                            kVp9CoefTree,
                            branch_ct[i][j][k][l],
                            rd_coef_counts[tx_size][i][j][k][l]);
                        branch_ct[i][j][k][l][0][1] =
                            cm.counts.eob_branch[tx_size][i][j][k][l] -
                            branch_ct[i][j][k][l][0][0];
                        for (int m = 0; m < UNCONSTRAINED_NODES; ++m) {
                            new_probs[i][j][k][l][m] = get_binary_prob(
                                branch_ct[i][j][k][l][m][0],
                                branch_ct[i][j][k][l][m][1]);
                        }
                    }
                }
            }
        }

        vp9_coeff_probs_model* const old_probs = cm.fc->coef_probs[tx_size];
        const vpx_prob upd = DIFF_UPDATE_PROB;
        const int stepsize = 1;
        int64_t savings = 0;
        int update_cnt = 0;

        for (int i = 0; i < PLANE_TYPES; ++i) {
            for (int j = 0; j < REF_TYPES; ++j) {
                for (int k = 0; k < COEF_BANDS; ++k) {
                    for (int l = 0; l < BAND_COEFF_CONTEXTS(k); ++l) {
                        for (int t = 0; t < UNCONSTRAINED_NODES; ++t) {
                            vpx_prob newp = new_probs[i][j][k][l][t];
                            const vpx_prob oldp = old_probs[i][j][k][l][t];
                            int64_t s = 0;
                            if (t == PIVOT_NODE) {
                                s = vp9_prob_diff_update_savings_search_model(
                                    branch_ct[i][j][k][l][0], oldp, &newp, upd, stepsize);
                            } else {
                                s = vp9_prob_diff_update_savings_search(
                                    branch_ct[i][j][k][l][t], oldp, &newp, upd);
                            }
                            if (s > 0 && newp != oldp) {
                                savings += s - static_cast<int64_t>(vp9_cost_zero(upd));
                                ++update_cnt;
                            } else {
                                savings -= static_cast<int64_t>(vp9_cost_zero(upd));
                            }
                        }
                    }
                }
            }
        }

        if (update_cnt == 0 || savings <= 0) {
            vpx_write_bit(bc, 0);
            return;
        }

        vpx_write_bit(bc, 1);
        for (int i = 0; i < PLANE_TYPES; ++i) {
            for (int j = 0; j < REF_TYPES; ++j) {
                for (int k = 0; k < COEF_BANDS; ++k) {
                    for (int l = 0; l < BAND_COEFF_CONTEXTS(k); ++l) {
                        for (int t = 0; t < UNCONSTRAINED_NODES; ++t) {
                            vpx_prob newp = new_probs[i][j][k][l][t];
                            vpx_prob* const oldp = &old_probs[i][j][k][l][t];
                            int64_t s = 0;
                            if (t == PIVOT_NODE) {
                                s = vp9_prob_diff_update_savings_search_model(
                                    branch_ct[i][j][k][l][0], *oldp, &newp, upd, stepsize);
                            } else {
                                s = vp9_prob_diff_update_savings_search(
                                    branch_ct[i][j][k][l][t], *oldp, &newp, upd);
                            }
                            const int u = (s > 0 && newp != *oldp) ? 1 : 0;
                            vpx_write(bc, u, upd);
                            if (u) {
                                vp9_write_prob_diff_update(bc, newp, *oldp);
                                *oldp = newp;
                            }
                        }
                    }
                }
            }
        }
    }

    size_t write_compressed_header_bytes(uint8_t* dst, size_t dst_cap) {
        vpx_writer header_bc{};
        vpx_start_encode(&header_bc, dst, dst_cap);

        if (xd.lossless) {
            cm.tx_mode = ONLY_4X4;
        } else {
            vpx_write_literal(&header_bc, std::min<int>(cm.tx_mode, ALLOW_32X32), 2);
            if (cm.tx_mode >= ALLOW_32X32) {
                vpx_write_bit(&header_bc, cm.tx_mode == TX_MODE_SELECT ? 1 : 0);
            }
            if (cm.tx_mode == TX_MODE_SELECT) {
                unsigned int ct_8x8p[TX_SIZES - 3][2];
                unsigned int ct_16x16p[TX_SIZES - 2][2];
                unsigned int ct_32x32p[TX_SIZES - 1][2];

                for (int i = 0; i < TX_SIZE_CONTEXTS; ++i) {
                    tx_counts_to_branch_counts_8x8(cm.counts.tx.p8x8[i], ct_8x8p);
                    for (int j = 0; j < TX_SIZES - 3; ++j) {
                        vp9_cond_prob_diff_update(&header_bc, &cm.fc->tx_probs.p8x8[i][j], ct_8x8p[j]);
                    }
                }
                for (int i = 0; i < TX_SIZE_CONTEXTS; ++i) {
                    tx_counts_to_branch_counts_16x16(cm.counts.tx.p16x16[i], ct_16x16p);
                    for (int j = 0; j < TX_SIZES - 2; ++j) {
                        vp9_cond_prob_diff_update(&header_bc, &cm.fc->tx_probs.p16x16[i][j], ct_16x16p[j]);
                    }
                }
                for (int i = 0; i < TX_SIZE_CONTEXTS; ++i) {
                    tx_counts_to_branch_counts_32x32(cm.counts.tx.p32x32[i], ct_32x32p);
                    for (int j = 0; j < TX_SIZES - 1; ++j) {
                        vp9_cond_prob_diff_update(&header_bc, &cm.fc->tx_probs.p32x32[i][j], ct_32x32p[j]);
                    }
                }
            }
        }

        const TX_SIZE max_tx_size = tx_mode_to_biggest_tx_size[cm.tx_mode];
        for (int tx = TX_4X4; tx <= max_tx_size; ++tx) {
            update_coef_probs_tx(&header_bc, static_cast<TX_SIZE>(tx));
        }

        for (int k = 0; k < SKIP_CONTEXTS; ++k) {
            vp9_cond_prob_diff_update(&header_bc, &cm.fc->skip_probs[k], cm.counts.skip[k]);
        }

        if (!frame_is_intra_only(&cm)) {
            for (int i = 0; i < INTER_MODE_CONTEXTS; ++i) {
                prob_diff_update_tree(
                    vp9_inter_mode_tree,
                    cm.fc->inter_mode_probs[i],
                    cm.counts.inter_mode[i],
                    INTER_MODES,
                    &header_bc);
            }

            if (cm.interp_filter == SWITCHABLE) {
                for (int j = 0; j < SWITCHABLE_FILTER_CONTEXTS; ++j) {
                    prob_diff_update_tree(
                        vp9_switchable_interp_tree,
                        cm.fc->switchable_interp_prob[j],
                        cm.counts.switchable_interp[j],
                        SWITCHABLE_FILTERS,
                        &header_bc);
                }
            }

            for (int i = 0; i < INTRA_INTER_CONTEXTS; ++i) {
                vp9_cond_prob_diff_update(
                    &header_bc, &cm.fc->intra_inter_prob[i], cm.counts.intra_inter[i]);
            }

            if (vp9_compound_reference_allowed(&cm)) {
                const int use_compound_pred = (cm.reference_mode != SINGLE_REFERENCE) ? 1 : 0;
                vpx_write_bit(&header_bc, use_compound_pred);
                if (use_compound_pred) {
                    const int use_hybrid_pred = (cm.reference_mode == REFERENCE_MODE_SELECT) ? 1 : 0;
                    vpx_write_bit(&header_bc, use_hybrid_pred);
                    if (use_hybrid_pred) {
                        for (int i = 0; i < COMP_INTER_CONTEXTS; ++i) {
                            vp9_cond_prob_diff_update(
                                &header_bc, &cm.fc->comp_inter_prob[i], cm.counts.comp_inter[i]);
                        }
                    }
                }
            }

            if (cm.reference_mode != COMPOUND_REFERENCE) {
                for (int i = 0; i < REF_CONTEXTS; ++i) {
                    vp9_cond_prob_diff_update(
                        &header_bc, &cm.fc->single_ref_prob[i][0], cm.counts.single_ref[i][0]);
                    vp9_cond_prob_diff_update(
                        &header_bc, &cm.fc->single_ref_prob[i][1], cm.counts.single_ref[i][1]);
                }
            }

            if (cm.reference_mode != SINGLE_REFERENCE) {
                for (int i = 0; i < REF_CONTEXTS; ++i) {
                    vp9_cond_prob_diff_update(
                        &header_bc, &cm.fc->comp_ref_prob[i], cm.counts.comp_ref[i]);
                }
            }

            for (int i = 0; i < BLOCK_SIZE_GROUPS; ++i) {
                prob_diff_update_tree(
                    vp9_intra_mode_tree,
                    cm.fc->y_mode_prob[i],
                    cm.counts.y_mode[i],
                    INTRA_MODES,
                    &header_bc);
            }

            for (int i = 0; i < PARTITION_CONTEXTS; ++i) {
                prob_diff_update_tree(
                    vp9_partition_tree,
                    cm.fc->partition_prob[i],
                    cm.counts.partition[i],
                    PARTITION_TYPES,
                    &header_bc);
            }

            write_nmv_probs_header(&cm, cm.allow_high_precision_mv, &header_bc, &cm.counts.mv);
        }

        if (vpx_stop_encode(&header_bc) != 0) {
            throw std::runtime_error("Vp9BitstreamPacker: compressed header overflow");
        }
        return static_cast<size_t>(header_bc.pos);
    }

    void write_uncompressed_header_bits(
        const EncodedVp9FrameData& frame,
        vpx_write_bit_buffer* wb) {
        vpx_wb_write_literal(wb, VP9_FRAME_MARKER, 2);
        vpx_wb_write_literal(wb, 0, 2); // PROFILE_0
        vpx_wb_write_bit(wb, 0);        // show_existing_frame = 0
        vpx_wb_write_bit(wb, cm.frame_type);
        vpx_wb_write_bit(wb, cm.show_frame);
        vpx_wb_write_bit(wb, cm.error_resilient_mode);

        if (cm.frame_type == KEY_FRAME) {
            vpx_wb_write_literal(wb, VP9_SYNC_CODE_0, 8);
            vpx_wb_write_literal(wb, VP9_SYNC_CODE_1, 8);
            vpx_wb_write_literal(wb, VP9_SYNC_CODE_2, 8);

            // Profile 0: 3-bit color_space (CS_UNKNOWN = 0) + 1-bit color_range (0)
            vpx_wb_write_literal(wb, cm.color_space, 3);
            vpx_wb_write_bit(wb, cm.color_range);

            // Explicit frame size + render_size = 0
            vpx_wb_write_literal(wb, cm.width - 1, 16);
            vpx_wb_write_literal(wb, cm.height - 1, 16);
            vpx_wb_write_bit(wb, 0);
        } else {
            if (!cm.show_frame) {
                vpx_wb_write_bit(wb, cm.intra_only);
            }
            if (!cm.error_resilient_mode) {
                vpx_wb_write_literal(wb, cm.reset_frame_context, 2);
            }

            vpx_wb_write_literal(wb, frame.sched.refresh_frame_flags, REF_FRAMES);

            const uint8_t ref_slots[3] = {
                static_cast<uint8_t>(frame.sched.lst_fb_idx & 7u),
                static_cast<uint8_t>(frame.sched.gld_fb_idx & 7u),
                static_cast<uint8_t>(frame.sched.alt_fb_idx & 7u)
            };
            for (int r = 0; r < 3; ++r) {
                vpx_wb_write_literal(wb, ref_slots[r], REF_FRAMES_LOG2);
                vpx_wb_write_bit(wb, cm.ref_frame_sign_bias[LAST_FRAME + r]);
            }

            // Write found_ref = 0 across all 3 refs, then explicit 16-bit (width-1, height-1) + render_size=0
            vpx_wb_write_bit(wb, 0);
            vpx_wb_write_bit(wb, 0);
            vpx_wb_write_bit(wb, 0);
            vpx_wb_write_literal(wb, cm.width - 1, 16);
            vpx_wb_write_literal(wb, cm.height - 1, 16);
            vpx_wb_write_bit(wb, 0);

            vpx_wb_write_bit(wb, cm.allow_high_precision_mv);

            // interp_filter == SWITCHABLE -> single bit 1
            if (cm.interp_filter == SWITCHABLE) {
                vpx_wb_write_bit(wb, 1);
            } else {
                static const int kFilterToLiteral[4] = {1, 0, 2, 3};
                vpx_wb_write_bit(wb, 0);
                vpx_wb_write_literal(wb, kFilterToLiteral[cm.interp_filter & 3], 2);
            }
        }

        if (!cm.error_resilient_mode) {
            vpx_wb_write_bit(wb, cm.refresh_frame_context);
            vpx_wb_write_bit(wb, cm.frame_parallel_decoding_mode);
        }
        vpx_wb_write_literal(wb, cm.frame_context_idx, FRAME_CONTEXTS_LOG2);

        // Loop filter
        vpx_wb_write_literal(wb, cm.lf.filter_level & 0x3F, 6);
        vpx_wb_write_literal(wb, cm.lf.sharpness_level & 0x07, 3);
        vpx_wb_write_bit(wb, 0); // mode_ref_delta_enabled = 0

        // Quantization
        vpx_wb_write_literal(wb, cm.base_qindex & 0xFF, QINDEX_BITS);
        write_delta_q_bits(wb, cm.y_dc_delta_q);
        write_delta_q_bits(wb, cm.uv_dc_delta_q);
        write_delta_q_bits(wb, cm.uv_ac_delta_q);

        // Segmentation
        vpx_wb_write_bit(wb, cm.seg.enabled);
        if (cm.seg.enabled) {
            vpx_wb_write_bit(wb, cm.seg.update_map);
            if (cm.seg.update_map) {
                for (int i = 0; i < SEG_TREE_PROBS; ++i) {
                    const int prob = cm.seg.tree_probs[i];
                    const int update = (prob != MAX_PROB) ? 1 : 0;
                    vpx_wb_write_bit(wb, update);
                    if (update) {
                        vpx_wb_write_literal(wb, prob, 8);
                    }
                }
                vpx_wb_write_bit(wb, 0); // temporal_update = 0
            }
            vpx_wb_write_bit(wb, cm.seg.update_data);
            if (cm.seg.update_data) {
                vpx_wb_write_bit(wb, cm.seg.abs_delta);
                for (int i = 0; i < MAX_SEGMENTS; ++i) {
                    for (int j = 0; j < SEG_LVL_MAX; ++j) {
                        const int active =
                            segfeature_active(&cm.seg, i, static_cast<SEG_LVL_FEATURES>(j));
                        vpx_wb_write_bit(wb, active);
                        if (active) {
                            const int data =
                                get_segdata(&cm.seg, i, static_cast<SEG_LVL_FEATURES>(j));
                            const int data_max =
                                vp9_seg_feature_data_max(static_cast<SEG_LVL_FEATURES>(j));
                            const int nbits = get_unsigned_bits(static_cast<unsigned int>(data_max));
                            if (vp9_is_segfeature_signed(static_cast<SEG_LVL_FEATURES>(j))) {
                                vpx_wb_write_literal(wb, std::min(std::abs(data), data_max), nbits);
                                vpx_wb_write_bit(wb, data < 0 ? 1 : 0);
                            } else {
                                vpx_wb_write_literal(wb, std::clamp(data, 0, data_max), nbits);
                            }
                        }
                    }
                }
            }
        }

        // Tile info: log2_tile_cols in [min_log2_tile_cols, max_log2_tile_cols], log2_tile_rows = 0
        int min_log2_tile_cols = 0;
        int max_log2_tile_cols = 0;
        vp9_get_tile_n_bits(cm.mi_cols, &min_log2_tile_cols, &max_log2_tile_cols);
        int ones = cm.log2_tile_cols - min_log2_tile_cols;
        while (ones-- > 0) {
            vpx_wb_write_bit(wb, 1);
        }
        if (cm.log2_tile_cols < max_log2_tile_cols) {
            vpx_wb_write_bit(wb, 0);
        }
        vpx_wb_write_bit(wb, cm.log2_tile_rows != 0 ? 1 : 0);
        if (cm.log2_tile_rows != 0) {
            vpx_wb_write_bit(wb, cm.log2_tile_rows != 1 ? 1 : 0);
        }
    }

    void pass2_write_leaf_block(
        TileWork& tw,
        const TileInfo& tile,
        vpx_writer* w,
        int mi_row,
        int mi_col) {
        MACROBLOCKD& cur_xd = tw.xd;
        const int grid_offset = mi_row * cm.mi_stride + mi_col;
        cur_xd.mi = cm.mi_grid_visible + grid_offset;
        const MODE_INFO* const mi = cur_xd.mi[0];
        const BLOCK_SIZE bsize = mi->sb_type;

        set_mi_row_col(
            &cur_xd, &tile,
            mi_row, num_8x8_blocks_high_lookup[bsize],
            mi_col, num_8x8_blocks_wide_lookup[bsize],
            cm.mi_rows, cm.mi_cols);

        const BlockPassAux& aux =
            block_aux[static_cast<size_t>(mi_row) * static_cast<size_t>(cm.mi_cols) +
                      static_cast<size_t>(mi_col)];

        if (frame_is_intra_only(&cm)) {
            if (cm.seg.enabled && cm.seg.update_map) {
                vp9_write_tree(w, vp9_segment_tree, cm.seg.tree_probs, mi->segment_id, 3, 0);
            }
            if (!segfeature_active(&cm.seg, mi->segment_id, SEG_LVL_SKIP)) {
                vpx_write(w, mi->skip, vp9_get_skip_prob(&cm, &cur_xd));
            }
            if (bsize >= BLOCK_8X8 && cm.tx_mode == TX_MODE_SELECT) {
                write_selected_tx_size_bits(&cm, &cur_xd, w);
            }
            write_intra_mode_tok(
                w, mi->mode, get_y_mode_probs(mi, cur_xd.above_mi, cur_xd.left_mi, 0));
            write_intra_mode_tok(w, mi->uv_mode, vp9_kf_uv_mode_prob[mi->mode]);
        } else {
            if (cm.seg.enabled && cm.seg.update_map) {
                vp9_write_tree(w, vp9_segment_tree, cm.seg.tree_probs, mi->segment_id, 3, 0);
            }

            int skip = 1;
            if (!segfeature_active(&cm.seg, mi->segment_id, SEG_LVL_SKIP)) {
                skip = mi->skip;
                vpx_write(w, skip, vp9_get_skip_prob(&cm, &cur_xd));
            }

            const int is_inter = is_inter_block(mi);
            if (!segfeature_active(&cm.seg, mi->segment_id, SEG_LVL_REF_FRAME)) {
                vpx_write(w, is_inter, vp9_get_intra_inter_prob(&cm, &cur_xd));
            }

            if (bsize >= BLOCK_8X8 && cm.tx_mode == TX_MODE_SELECT && !(is_inter && skip)) {
                write_selected_tx_size_bits(&cm, &cur_xd, w);
            }

            if (!is_inter) {
                write_intra_mode_tok(
                    w, mi->mode, cm.fc->y_mode_prob[size_group_lookup[bsize]]);
                write_intra_mode_tok(w, mi->uv_mode, cm.fc->uv_mode_prob[mi->mode]);
            } else {
                if (!segfeature_active(&cm.seg, mi->segment_id, SEG_LVL_REF_FRAME)) {
                    const int bit0 = (mi->ref_frame[0] != LAST_FRAME) ? 1 : 0;
                    vpx_write(w, bit0, vp9_get_pred_prob_single_ref_p1(&cm, &cur_xd));
                    if (bit0) {
                        const int bit1 = (mi->ref_frame[0] != GOLDEN_FRAME) ? 1 : 0;
                        vpx_write(w, bit1, vp9_get_pred_prob_single_ref_p2(&cm, &cur_xd));
                    }
                }

                if (!segfeature_active(&cm.seg, mi->segment_id, SEG_LVL_SKIP)) {
                    write_inter_mode_tok(
                        w, mi->mode, cm.fc->inter_mode_probs[aux.mode_ctx]);
                }

                if (cm.interp_filter == SWITCHABLE) {
                    const int fctx = get_pred_context_switchable_interp(&cur_xd);
                    vp9_write_token(
                        w,
                        vp9_switchable_interp_tree,
                        cm.fc->switchable_interp_prob[fctx],
                        &kSwitchableInterpEncodings[mi->interp_filter]);
                }

                if (mi->mode == NEWMV) {
                    encode_mv_bits(
                        w,
                        &mi->mv[0].as_mv,
                        &aux.ref_mv0.as_mv,
                        &cm.fc->nmvc,
                        cm.allow_high_precision_mv);
                }
            }
        }

        if (aux.tok_end > aux.tok_begin) {
            pack_block_tokens(
                w, tw.tokens.data() + aux.tok_begin, tw.tokens.data() + aux.tok_end);
        }
    }

    void pass2_write_sb(
        TileWork& tw,
        const TileInfo& tile,
        vpx_writer* w,
        int mi_row,
        int mi_col,
        BLOCK_SIZE bsize) {
        if (mi_row >= cm.mi_rows || mi_col >= cm.mi_cols) {
            return;
        }

        const MODE_INFO* const m = cm.mi_grid_visible[mi_row * cm.mi_stride + mi_col];
        const int bsl = b_width_log2_lookup[bsize];
        const int bs = (1 << bsl) / 4;
        const PARTITION_TYPE partition = partition_lookup[bsl][m->sb_type];

        // Write partition symbol
        const int ctx = partition_plane_context(&tw.xd, mi_row, mi_col, bsize);
        const vpx_prob* const probs = tw.xd.partition_probs[ctx];
        const bool has_rows = (mi_row + bs) < cm.mi_rows;
        const bool has_cols = (mi_col + bs) < cm.mi_cols;

        if (has_rows && has_cols) {
            vp9_write_token(w, vp9_partition_tree, probs, &kPartitionEncodings[partition]);
        } else if (!has_rows && has_cols) {
            assert(partition == PARTITION_SPLIT || partition == PARTITION_HORZ);
            vpx_write(w, partition == PARTITION_SPLIT ? 1 : 0, probs[1]);
        } else if (has_rows && !has_cols) {
            assert(partition == PARTITION_SPLIT || partition == PARTITION_VERT);
            vpx_write(w, partition == PARTITION_SPLIT ? 1 : 0, probs[2]);
        } else {
            assert(partition == PARTITION_SPLIT);
        }

        const BLOCK_SIZE subsize = get_subsize(bsize, partition);
        switch (partition) {
            case PARTITION_NONE:
                pass2_write_leaf_block(tw, tile, w, mi_row, mi_col);
                break;
            case PARTITION_HORZ:
                pass2_write_leaf_block(tw, tile, w, mi_row, mi_col);
                if (mi_row + bs < cm.mi_rows) {
                    pass2_write_leaf_block(tw, tile, w, mi_row + bs, mi_col);
                }
                break;
            case PARTITION_VERT:
                pass2_write_leaf_block(tw, tile, w, mi_row, mi_col);
                if (mi_col + bs < cm.mi_cols) {
                    pass2_write_leaf_block(tw, tile, w, mi_row, mi_col + bs);
                }
                break;
            default:
                assert(partition == PARTITION_SPLIT);
                pass2_write_sb(tw, tile, w, mi_row, mi_col, subsize);
                pass2_write_sb(tw, tile, w, mi_row, mi_col + bs, subsize);
                pass2_write_sb(tw, tile, w, mi_row + bs, mi_col, subsize);
                pass2_write_sb(tw, tile, w, mi_row + bs, mi_col + bs, subsize);
                break;
        }

        if (bsize >= BLOCK_8X8 && (bsize == BLOCK_8X8 || partition != PARTITION_SPLIT)) {
            update_partition_context(&tw.xd, mi_row, mi_col, subsize, bsize);
        }
    }

    std::vector<uint8_t> pack_frame(const EncodedVp9FrameData& frame) {
        if (frame.sched.role == Vp9FrameRole::ShowExistingAltRef) {
            return pack_show_existing_frame(frame.sched.show_existing_idx);
        }

        cm.last_frame_type = cm.frame_type;
        cm.last_intra_only = cm.intra_only;
        ensure_dimensions(frame.width, frame.height);

        const bool is_kf = (frame.sched.role == Vp9FrameRole::KeyFrame);
        cm.show_existing_frame = 0;
        cm.frame_type = is_kf ? KEY_FRAME : INTER_FRAME;
        cm.show_frame = (frame.sched.role != Vp9FrameRole::InvisibleAltRef) ? 1 : 0;
        cm.error_resilient_mode = 0;
        cm.intra_only = 0;
        cm.reset_frame_context = 0;
        cm.allow_high_precision_mv = frame.allow_high_precision_mv ? 1 : 0;
        frame_dominant_interp_filter = EIGHTTAP_SMOOTH;
        if (!is_kf && frame.mi_grid.size() >= static_cast<size_t>(cm.mi_rows) * static_cast<size_t>(cm.mi_cols)) {
            uint32_t subpel_filt_counts[SWITCHABLE_FILTERS] = {0, 0, 0};
            uint32_t total_subpel_inter = 0;
            for (int r = 0; r < cm.mi_rows; r += MI_BLOCK_SIZE) {
                for (int c = 0; c < cm.mi_cols; c += MI_BLOCK_SIZE) {
                    scan_sb_interp_filters(frame, r, c, BLOCK_64X64, subpel_filt_counts, total_subpel_inter);
                }
            }
            int best_f = EIGHTTAP_SMOOTH;
            uint32_t best_cnt = subpel_filt_counts[EIGHTTAP_SMOOTH];
            for (int f = 0; f < SWITCHABLE_FILTERS; ++f) {
                if (subpel_filt_counts[f] > best_cnt) {
                    best_cnt = subpel_filt_counts[f];
                    best_f = f;
                }
            }
            frame_dominant_interp_filter = static_cast<INTERP_FILTER>(best_f);
            cm.interp_filter = (total_subpel_inter == 0 || best_cnt == total_subpel_inter)
                ? frame_dominant_interp_filter
                : SWITCHABLE;
        } else {
            cm.interp_filter = SWITCHABLE;
        }
        cm.refresh_frame_context = 1;
        cm.frame_parallel_decoding_mode = 1;
        cm.frame_context_idx = 0;
        cm.tx_mode = TX_MODE_SELECT;
        cm.reference_mode = SINGLE_REFERENCE;
        std::memset(cm.ref_frame_sign_bias, 0, sizeof(cm.ref_frame_sign_bias));

        if (is_kf) {
            vp9_setup_past_independence(&cm);
            cm.use_prev_frame_mvs = 0;
        } else {
            *cm.fc = cm.frame_contexts[cm.frame_context_idx];
            cm.use_prev_frame_mvs =
                (!cm.error_resilient_mode &&
                 cm.width == cm.last_width &&
                 cm.height == cm.last_height &&
                 !cm.last_intra_only &&
                 cm.last_show_frame &&
                 (cm.last_frame_type != KEY_FRAME))
                    ? 1
                    : 0;
        }

        prev_fb.mvs = prev_mvs.data();
        prev_fb.mi_rows = cm.mi_rows;
        prev_fb.mi_cols = cm.mi_cols;
        cm.prev_frame = &prev_fb;

        cm.lf.filter_level = frame.loop_filter_level;
        cm.lf.sharpness_level = frame.loop_filter_sharpness;
        cm.lf.mode_ref_delta_enabled = 0;
        cm.lf.mode_ref_delta_update = 0;

        cm.base_qindex = std::clamp(frame.seg.base_qindex, 0, 255);
        cm.y_dc_delta_q = frame.seg.y_dc_delta_q;
        cm.uv_dc_delta_q = frame.seg.uv_dc_delta_q;
        cm.uv_ac_delta_q = frame.seg.uv_ac_delta_q;

        vp9_clearall_segfeatures(&cm.seg);
        cm.seg.abs_delta = SEGMENT_DELTADATA;
        default_skip_seg = 0;
        if (frame.seg.enabled) {
            cm.seg.enabled = 1;
            cm.seg.update_map = 1;
            cm.seg.temporal_update = 0;
            for (int i = 0; i < SEG_TREE_PROBS; ++i) {
                cm.seg.tree_probs[i] = frame.seg.seg_tree_probs[i];
            }
            cm.seg.update_data = 1;
            const int n_seg = std::clamp(frame.seg.num_active_segments, 1, MAX_SEGMENTS);
            bool found_zero_delta = false;
            for (int s = 0; s < n_seg; ++s) {
                vp9_enable_segfeature(&cm.seg, s, SEG_LVL_ALT_Q);
                vp9_set_segdata(&cm.seg, s, SEG_LVL_ALT_Q, frame.seg.seg_qindex_delta[s]);
                if (!found_zero_delta && frame.seg.seg_qindex_delta[s] == 0) {
                    default_skip_seg = s;
                    found_zero_delta = true;
                }
            }
        } else {
            cm.seg.enabled = 0;
            cm.seg.update_map = 0;
            cm.seg.temporal_update = 0;
            cm.seg.update_data = 0;
        }

        setup_dequant_tables(&cm, &xd);

        int min_log2_tile_cols = 0;
        int max_log2_tile_cols = 0;
        vp9_get_tile_n_bits(cm.mi_cols, &min_log2_tile_cols, &max_log2_tile_cols);
        cm.log2_tile_cols = std::clamp(
            choose_vp9_log2_tile_cols(cm.mi_cols), min_log2_tile_cols, max_log2_tile_cols);
        cm.log2_tile_rows = 0;

        // ---------------------------------------------------------------------
        // Pass 1: Populate MODE_INFO grid, choose exact MV modes, count & tokenize
        // ---------------------------------------------------------------------
        std::memset(&cm.counts, 0, sizeof(cm.counts));
        std::memset(rd_coef_counts, 0, sizeof(rd_coef_counts));
        std::memset(tx_block_totals, 0, sizeof(tx_block_totals));
        std::fill(mip_storage.begin(), mip_storage.end(), MODE_INFO{});
        std::fill(mi_grid_storage.begin(), mi_grid_storage.end(), nullptr);
        std::fill(above_ctx_u64.begin(), above_ctx_u64.end(), 0ull);
        std::fill(above_seg_ctx_storage.begin(), above_seg_ctx_storage.end(), 0);
        std::fill(cur_mvs.begin(), cur_mvs.end(), MV_REF{});

        vp9_init_macroblockd(&cm, &xd, dummy_dqcoeff);
        xd.counts = &cm.counts;

        const int tile_cols = 1 << cm.log2_tile_cols;
        const int omp_tc_threads = std::min(tile_cols, 8);
        (void)omp_tc_threads;

        if (tile_works.size() < static_cast<size_t>(tile_cols)) {
            tile_works.resize(static_cast<size_t>(tile_cols));
        }
        const size_t est_tile_toks =
            (static_cast<size_t>(cm.mi_rows) * static_cast<size_t>(cm.mi_cols) * 24u) /
                static_cast<size_t>(std::max(1, tile_cols)) +
            4096u;
        for (int tc = 0; tc < tile_cols; ++tc) {
            TileWork& tw = tile_works[static_cast<size_t>(tc)];
            tw.tokens.clear();
            if (tw.tokens.capacity() < est_tile_toks) {
                tw.tokens.reserve(est_tile_toks);
            }
            tw.err = 0;
        }

        #pragma omp parallel for schedule(static) num_threads(omp_tc_threads) if(tile_cols >= 2)
        for (int tc = 0; tc < tile_cols; ++tc) {
            TileWork& tw = tile_works[static_cast<size_t>(tc)];
            try {
                std::memset(&tw.counts, 0, sizeof(tw.counts));
                std::memset(tw.rd_coef_counts, 0, sizeof(tw.rd_coef_counts));
                std::memset(tw.tx_block_totals, 0, sizeof(tw.tx_block_totals));
                std::memset(tw.seg_leaf_counts, 0, sizeof(tw.seg_leaf_counts));

                TileInfo tile{};
                vp9_tile_init(&tile, &cm, 0, tc);
                vp9_setup_block_planes(&tw.xd, cm.subsampling_x, cm.subsampling_y);
                vp9_init_macroblockd(&cm, &tw.xd, tw.dummy_dqcoeff);
                tw.xd.lossless = xd.lossless;
                tw.xd.counts = &tw.counts;
                tw.xd.tile = tile;

                for (int mi_row = tile.mi_row_start; mi_row < tile.mi_row_end; mi_row += MI_BLOCK_SIZE) {
                    std::memset(tw.xd.left_context, 0, sizeof(tw.xd.left_context));
                    std::memset(tw.xd.left_seg_context, 0, sizeof(tw.xd.left_seg_context));
                    for (int mi_col = tile.mi_col_start; mi_col < tile.mi_col_end; mi_col += MI_BLOCK_SIZE) {
                        pass1_sb(tw, frame, tile, mi_row, mi_col, BLOCK_64X64);
                    }
                }
            } catch (...) {
                tw.err = -1;
            }
        }

        static_assert(sizeof(FRAME_COUNTS) % sizeof(unsigned int) == 0, "FRAME_COUNTS layout");
        static_assert(alignof(FRAME_COUNTS) == alignof(unsigned int), "FRAME_COUNTS align");
        static_assert(sizeof(rd_coef_counts) % sizeof(unsigned int) == 0, "rd_coef_counts layout");

        unsigned int* const dst_fc = reinterpret_cast<unsigned int*>(&cm.counts);
        constexpr size_t kFcWords = sizeof(FRAME_COUNTS) / sizeof(unsigned int);
        unsigned int* const dst_rc = reinterpret_cast<unsigned int*>(rd_coef_counts);
        constexpr size_t kRcWords = sizeof(rd_coef_counts) / sizeof(unsigned int);

        uint32_t seg_leaf_totals[MAX_SEGMENTS]{};
        for (int tc = 0; tc < tile_cols; ++tc) {
            const TileWork& tw = tile_works[static_cast<size_t>(tc)];
            if (tw.err != 0) {
                throw std::runtime_error("Vp9BitstreamPacker: tile Pass 1 failed");
            }
            const unsigned int* const src_fc = reinterpret_cast<const unsigned int*>(&tw.counts);
            for (size_t i = 0; i < kFcWords; ++i) {
                dst_fc[i] += src_fc[i];
            }
            const unsigned int* const src_rc = reinterpret_cast<const unsigned int*>(tw.rd_coef_counts);
            for (size_t i = 0; i < kRcWords; ++i) {
                dst_rc[i] += src_rc[i];
            }
            for (int t = 0; t < TX_SIZES; ++t) {
                tx_block_totals[t] += tw.tx_block_totals[t];
            }
            for (int s = 0; s < MAX_SEGMENTS; ++s) {
                seg_leaf_totals[s] += tw.seg_leaf_counts[s];
            }
        }

        if (cm.seg.enabled) {
            uint32_t total_seg_leaves = 0;
            for (int s = 0; s < MAX_SEGMENTS; ++s) {
                total_seg_leaves += seg_leaf_totals[s];
            }
            if (total_seg_leaves > 0 &&
                seg_leaf_totals[default_skip_seg & 7] == total_seg_leaves &&
                frame.seg.seg_qindex_delta[default_skip_seg & 7] == 0) {
                // Every leaf block in the frame uses the zero-delta modal segment -> disable seg overhead completely!
                cm.seg.enabled = 0;
                cm.seg.update_map = 0;
                cm.seg.temporal_update = 0;
                cm.seg.update_data = 0;
            } else if (total_seg_leaves > 0) {
                auto calc_seg_prob = [](uint32_t lc, uint32_t rc) -> vpx_prob {
                    const uint32_t tot = lc + rc;
                    if (tot == 0) return MAX_PROB;
                    const int p = static_cast<int>((static_cast<uint64_t>(lc) * 256u + tot / 2u) / tot);
                    return static_cast<vpx_prob>(std::clamp(p, 1, 255));
                };
                const uint32_t c01 = seg_leaf_totals[0] + seg_leaf_totals[1];
                const uint32_t c23 = seg_leaf_totals[2] + seg_leaf_totals[3];
                const uint32_t c45 = seg_leaf_totals[4] + seg_leaf_totals[5];
                const uint32_t c67 = seg_leaf_totals[6] + seg_leaf_totals[7];
                cm.seg.tree_probs[0] = calc_seg_prob(c01 + c23, c45 + c67);
                cm.seg.tree_probs[1] = calc_seg_prob(c01, c23);
                cm.seg.tree_probs[2] = calc_seg_prob(c45, c67);
                cm.seg.tree_probs[3] = calc_seg_prob(seg_leaf_totals[0], seg_leaf_totals[1]);
                cm.seg.tree_probs[4] = calc_seg_prob(seg_leaf_totals[2], seg_leaf_totals[3]);
                cm.seg.tree_probs[5] = calc_seg_prob(seg_leaf_totals[4], seg_leaf_totals[5]);
                cm.seg.tree_probs[6] = calc_seg_prob(seg_leaf_totals[6], seg_leaf_totals[7]);
            }
        }

        // ---------------------------------------------------------------------
        // Pass 2: Uncompressed Header + Forward Compressed Header + Tile Coding
        // ---------------------------------------------------------------------
        const size_t max_bytes =
            std::max<size_t>(65536u, static_cast<size_t>(cm.width) * static_cast<size_t>(cm.height) * 4u + 16384u);
        if (out_buf.size() < max_bytes) {
            out_buf.resize(max_bytes);
        }
        std::memset(out_buf.data(), 0, std::min<size_t>(out_buf.size(), 1024u));

        vpx_write_bit_buffer wb{};
        vpx_wb_init(&wb, out_buf.data(), out_buf.size());
        write_uncompressed_header_bits(frame, &wb);

        vpx_write_bit_buffer saved_wb = wb;
        vpx_wb_write_literal(&wb, 0, 16); // Placeholder for 16-bit first_partition_size
        if (vpx_wb_has_error(&wb)) {
            throw std::runtime_error("Vp9BitstreamPacker: uncompressed header overflow");
        }

        const size_t uncomp_size = vpx_wb_bytes_written(&wb);
        const size_t comp_size =
            write_compressed_header_bytes(out_buf.data() + uncomp_size, out_buf.size() - uncomp_size);
        if (comp_size == 0 || comp_size > UINT16_MAX) {
            throw std::runtime_error("Vp9BitstreamPacker: invalid compressed header size");
        }
        vpx_wb_write_literal(&saved_wb, static_cast<int>(comp_size), 16);

        // Persist forward-adapted probabilities (frame_parallel_decoding_mode = 1)
        if (cm.refresh_frame_context) {
            cm.frame_contexts[cm.frame_context_idx] = *cm.fc;
        }

        // Encode tile(s) using exact post-compressed-header *cm.fc
        std::fill(above_seg_ctx_storage.begin(), above_seg_ctx_storage.end(), 0);
        set_partition_probs(&cm, &xd);

        size_t write_pos = uncomp_size + comp_size;
        if (tile_cols == 1) {
            TileWork& tw = tile_works[0];
            TileInfo tile{};
            vp9_tile_init(&tile, &cm, 0, 0);
            vp9_setup_block_planes(&tw.xd, cm.subsampling_x, cm.subsampling_y);
            vp9_init_macroblockd(&cm, &tw.xd, tw.dummy_dqcoeff);
            tw.xd.lossless = xd.lossless;
            set_partition_probs(&cm, &tw.xd);
            tw.xd.tile = tile;

            vpx_writer tile_bc{};
            vpx_start_encode(
                &tile_bc,
                out_buf.data() + write_pos,
                out_buf.size() - write_pos);

            for (int mi_row = tile.mi_row_start; mi_row < tile.mi_row_end; mi_row += MI_BLOCK_SIZE) {
                std::memset(tw.xd.left_seg_context, 0, sizeof(tw.xd.left_seg_context));
                for (int mi_col = tile.mi_col_start; mi_col < tile.mi_col_end; mi_col += MI_BLOCK_SIZE) {
                    pass2_write_sb(tw, tile, &tile_bc, mi_row, mi_col, BLOCK_64X64);
                }
            }

            if (vpx_stop_encode(&tile_bc) != 0) {
                throw std::runtime_error("Vp9BitstreamPacker: tile bitwriter overflow");
            }
            write_pos += static_cast<size_t>(tile_bc.pos);
        } else {
            const size_t per_tile_cap =
                std::max<size_t>(65536u, max_bytes / static_cast<size_t>(tile_cols) + 65536u);
            for (int tc = 0; tc < tile_cols; ++tc) {
                TileWork& tw = tile_works[static_cast<size_t>(tc)];
                if (tw.bitbuf.size() < per_tile_cap) {
                    tw.bitbuf.resize(per_tile_cap);
                }
                tw.bytes_written = 0;
                tw.err = 0;
            }

            #pragma omp parallel for schedule(static) num_threads(omp_tc_threads)
            for (int tc = 0; tc < tile_cols; ++tc) {
                TileWork& tw = tile_works[static_cast<size_t>(tc)];
                TileInfo tile{};
                vp9_tile_init(&tile, &cm, 0, tc);
                vp9_setup_block_planes(&tw.xd, cm.subsampling_x, cm.subsampling_y);
                vp9_init_macroblockd(&cm, &tw.xd, tw.dummy_dqcoeff);
                tw.xd.lossless = xd.lossless;
                set_partition_probs(&cm, &tw.xd);
                tw.xd.tile = tile;

                vpx_writer tile_bc{};
                vpx_start_encode(&tile_bc, tw.bitbuf.data(), tw.bitbuf.size());

                for (int mi_row = tile.mi_row_start; mi_row < tile.mi_row_end; mi_row += MI_BLOCK_SIZE) {
                    std::memset(tw.xd.left_seg_context, 0, sizeof(tw.xd.left_seg_context));
                    for (int mi_col = tile.mi_col_start; mi_col < tile.mi_col_end; mi_col += MI_BLOCK_SIZE) {
                        pass2_write_sb(tw, tile, &tile_bc, mi_row, mi_col, BLOCK_64X64);
                    }
                }

                tw.err = vpx_stop_encode(&tile_bc);
                tw.bytes_written = tile_bc.pos;
            }

            for (int tc = 0; tc < tile_cols; ++tc) {
                const TileWork& tw = tile_works[static_cast<size_t>(tc)];
                if (tw.err != 0) {
                    throw std::runtime_error("Vp9BitstreamPacker: tile bitwriter overflow");
                }
                const bool is_last_tile = (tc == tile_cols - 1);
                const size_t len_prefix = is_last_tile ? 0u : 4u;
                const size_t needed = write_pos + len_prefix + static_cast<size_t>(tw.bytes_written);
                if (needed > out_buf.size()) {
                    out_buf.resize(needed + 65536u);
                }
                if (!is_last_tile) {
                    put_u32_be(out_buf.data() + write_pos, tw.bytes_written);
                    write_pos += 4u;
                }
                if (tw.bytes_written > 0) {
                    std::memcpy(out_buf.data() + write_pos, tw.bitbuf.data(), tw.bytes_written);
                    write_pos += static_cast<size_t>(tw.bytes_written);
                }
            }
        }

        // Post-frame state transition matching vp9_decoder.c:483-493
        cm.last_show_frame = cm.show_frame;
        prev_mvs = cur_mvs;
        prev_fb.mvs = prev_mvs.data();
        cm.prev_frame = &prev_fb;

        const uint8_t refresh_mask = is_kf ? 0xFFu : frame.sched.refresh_frame_flags;
        for (int s = 0; s < REF_FRAMES; ++s) {
            if ((refresh_mask >> s) & 1u) {
                dpb_slot_mvs[s] = cur_mvs;
            }
        }

        if (cm.seg.enabled) {
            vp9_swap_current_and_last_seg_map(&cm);
        }
        cm.last_width = cm.width;
        cm.last_height = cm.height;

        return std::vector<uint8_t>(out_buf.begin(), out_buf.begin() + static_cast<std::ptrdiff_t>(write_pos));
    }

    std::vector<uint8_t> pack_show_existing_frame(uint8_t fb_idx) {
        // Exact match to vp9_decodeframe.c:2646-2679 + vp9_decoder.c:483-493:
        // Do NOT overwrite cm.last_show_frame or prev_mvs!
        cm.last_frame_type = cm.frame_type;
        cm.last_intra_only = cm.intra_only;
        cm.frame_type = INTER_FRAME;
        cm.intra_only = 0;
        cm.show_existing_frame = 1;
        cm.show_frame = 1;
        cm.last_width = cm.width;
        cm.last_height = cm.height;

        const uint8_t pkt_byte =
            static_cast<uint8_t>((VP9_FRAME_MARKER << 6) | (0u << 4) | (1u << 3) | (fb_idx & 0x07u));
        return std::vector<uint8_t>{pkt_byte};
    }
};

Vp9BitstreamPacker::Vp9BitstreamPacker(int width, int height)
    : impl_(new Impl(width, height)) {}

Vp9BitstreamPacker::~Vp9BitstreamPacker() {
    delete impl_;
    impl_ = nullptr;
}

void Vp9BitstreamPacker::reset_stream() {
    impl_->reset_stream();
}

std::vector<uint8_t> Vp9BitstreamPacker::pack_frame(const EncodedVp9FrameData& frame) {
    return impl_->pack_frame(frame);
}

std::vector<uint8_t> Vp9BitstreamPacker::pack_show_existing_frame(uint8_t fb_idx) {
    return impl_->pack_show_existing_frame(fb_idx);
}

} // namespace hcdt
