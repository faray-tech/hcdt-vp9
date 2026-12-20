#pragma once

#include <cstdint>
#include <vector>
#include <string>

namespace hcdt {

enum class SourceCodecKind : uint8_t {
    H264 = 0,
    H265 = 1, // Extensible target: 64x64 CTU -> 64x64 VP9 Superblock
    AV1  = 2, // Extensible target: 128x128 SB -> 4x 64x64 VP9 Superblocks
    VP9  = 3, // 1:1 64x64 Superblock -> 64x64 VP9 Superblock transrating
    VP8  = 4  // 16x16 MB -> 64x64 VP9 Superblock with 6-tap/bilinear & Golden/AltRef
};

// Bit-flags for SubBlock4x4Meta::flags
enum SubBlockFlags : uint8_t {
    SB4_FLAG_IS_INTRA        = 1 << 0,
    SB4_FLAG_IS_SKIP         = 1 << 1,
    SB4_FLAG_HAS_L0          = 1 << 2,
    SB4_FLAG_HAS_L1          = 1 << 3,
    SB4_FLAG_WIENER6_SUBPEL  = 1 << 4, // Source used 6-tap + bilinear/bicubic subpel
    SB4_FLAG_VP8_BILINEAR    = 1 << 5, // Source VP8 frame used 2-tap bilinear subpel filter
    SB4_FLAG_DC_ONLY_EOB     = 1 << 6, // Source 4x4 block had eob <= 1 (no AC tokens)
};

// GPU-aligned 16-byte normalized 4x4 block metadata across H.264 / H.265 / AV1
struct alignas(16) SubBlock4x4Meta {
    int16_t mv_x_q8;          // L0 forward motion vector X in 1/8-pel luma units
    int16_t mv_y_q8;          // L0 forward motion vector Y in 1/8-pel luma units
    int16_t bwd_mv_x_q8;      // L1 backward motion vector X in 1/8-pel luma units
    int16_t bwd_mv_y_q8;      // L1 backward motion vector Y in 1/8-pel luma units
    uint8_t part_w_px;        // Source partition width in luma pixels (4..128)
    uint8_t part_h_px;        // Source partition height in luma pixels (4..128)
    uint8_t flags;            // SubBlockFlags bitmask
    uint8_t qp_y;             // Equivalent H.264-scale luma QP [0..51]
    uint16_t residual_sad;    // Motion-compensated source predictor SAD (filled on GPU)
    uint8_t high_freq_ratio;  // [0..255] ratio of high-freq AC energy in 4x4 DCT
    uint8_t intra_mode_hint;  // [0..9] directional predictor hint (VP9 DC_PRED..TM_PRED)
};
static_assert(sizeof(SubBlock4x4Meta) == 16, "SubBlock4x4Meta must be 16 bytes");

struct FrameCompressedIR {
    int decode_idx = 0;
    int pts_idx = 0;
    int64_t pts = 0;
    SourceCodecKind codec = SourceCodecKind::H264;

    int width = 0;
    int height = 0;
    int sb_cols = 0;          // ceil(width / 64.0)
    int sb_rows = 0;          // ceil(height / 64.0)
    int b4_cols = 0;          // sb_cols * 16
    int b4_rows = 0;          // sb_rows * 16
    int mb16_cols = 0;        // sb_cols * 4
    int mb16_rows = 0;        // sb_rows * 4

    uint8_t slice_type = 0;   // 0 = Key/Intra, 1 = P, 2 = B
    uint8_t is_keyframe = 0;
    uint8_t base_qp = 26;
    int8_t chroma_qp_delta = 0;
    int32_t poc = 0;
    uint32_t packet_bytes = 0;

    // Frame-level compressed-domain summary statistics for GOP / AltRef scheduling
    float mean_mv_mag_q8 = 0.0f;
    float mv_temporal_accel = 0.0f;
    float intra_fraction = 0.0f;
    float skip_fraction = 0.0f;
    float qp_mean = 26.0f;
    float qp_std = 0.0f;

    // Dense 8-bit YUV 4:2:0 decoded planes (padded to 64x64 Superblock multiple)
    int y_stride = 0;
    int uv_stride = 0;
    std::vector<uint8_t> y_plane;
    std::vector<uint8_t> u_plane;
    std::vector<uint8_t> v_plane;

    // Dense 4x4 compressed-domain metadata grid (b4_rows * b4_cols)
    std::vector<SubBlock4x4Meta> blocks_4x4;
    // Signed temporal distance cur_order - ref_order per 4x4 block (clamped [-127, 127], 0 if intra/none)
    std::vector<int8_t> b4_ref_dist_l0;
    std::vector<int8_t> b4_ref_dist_l1;
    // Per-16x16 macroblock QP grid (mb16_rows * mb16_cols)
    std::vector<uint8_t> mb_qps;
    // Optional exact source EOB & chroma intra metadata (populated by VP8 frontend)
    std::vector<uint8_t> b4_luma_eob;      // [0..16] per 4x4 block (empty if unavailable)
    std::vector<uint8_t> mb_aux_eob_max;   // max(UV, Y2) EOB per 16x16 MB (empty if unavailable)
    std::vector<uint8_t> mb_uv_intra_hint; // [0..9] chroma intra hint per 16x16 MB (0xFF if inter/unset)
};

// 21 internal decision nodes per 64x64 Superblock:
//   node 0       : 64x64 root
//   nodes 1..4   : four 32x32 quadrants (TL, TR, BL, BR)
//   nodes 5..20  : sixteen 16x16 subblocks (row-major 4x4 inside 64x64 SB)
constexpr int kNumTreeInternalNodes = 21;
constexpr int kNumNodeFeatures = 24;
constexpr int kNumLeafAuxFeatures = 12;

// All 85 geometric blocks inside one 64x64 Superblock for Exact Oracle RDO:
//   [0]       : 1x  64x64
//   [1..2]    : 2x  64x32 (top, bottom)
//   [3..4]    : 2x  32x64 (left, right)
//   [5..8]    : 4x  32x32 (q0..q3)
//   [9..16]   : 8x  32x16 (2 per q0..q3)
//   [17..24]  : 8x  16x32 (2 per q0..q3)
//   [25..40]  : 16x 16x16 (4 per q0..q3, indexed q*4 + sub)
//   [41..72]  : 32x 16x8  (2 per 16x16)
//   [73..104] : 32x 8x16  (2 per 16x16)
//   [105..168]: 64x 8x8   (4 per 16x16)
constexpr int kNumSbGeomBlocks = 169;

struct SuperblockExtractedFeatures {
    // 21 internal split nodes x 24 scale-invariant compressed-domain features
    float node_feats[kNumTreeInternalNodes][kNumNodeFeatures];
    // Representative 16x16 macroblock auxiliary features (4x4 = 16 MBs x 12 features)
    // Used by InterpFilterCircuit, SubpelRadiusCircuit, and TxSizeCircuit
    float mb_aux_feats[16][kNumLeafAuxFeatures];
};

} // namespace hcdt
