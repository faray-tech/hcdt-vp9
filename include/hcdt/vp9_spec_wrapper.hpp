#pragma once

#include "hcdt/gop_altref_scheduler.hpp"
#include "hcdt/quant_segment_dp.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace hcdt {

// Morton Z-order helper inside a 64x64 Superblock (16x16 grid of 4x4 blocks, or 8x8 grid of 4x4 chroma blocks)
HCDT_HD inline uint32_t morton2d_u16(uint32_t row, uint32_t col) {
    uint32_t x = col & 0xFFu;
    uint32_t y = row & 0xFFu;
    x = (x | (x << 4)) & 0x0F0Fu;
    x = (x | (x << 2)) & 0x3333u;
    x = (x | (x << 1)) & 0x5555u;
    y = (y | (y << 4)) & 0x0F0Fu;
    y = (y | (y << 2)) & 0x3333u;
    y = (y | (y << 1)) & 0x5555u;
    return x | (y << 1);
}

// Per-8x8 ModeInfo cell output produced by the GPU VP9 Encoder Kernels (32 bytes aligned)
struct alignas(16) GpuEncodedMiCell {
    uint8_t bsize;          // VP9 BLOCK_SIZE enum (BLOCK_8X8=3 .. BLOCK_64X64=12)
    uint8_t is_block_head;  // 1 if top-left 8x8 cell of its partition block, 0 otherwise
    uint8_t segment_id;     // 0..7
    uint8_t skip;           // 1 if all Y/U/V eobs == 0 in this block
    uint8_t tx_size;        // TX_4X4=0, TX_8X8=1, TX_16X16=2, TX_32X32=3
    uint8_t mode;           // VP9 PREDICTION_MODE (DC_PRED=0..TM_PRED=9, NEARESTMV=10..NEWMV=13)
    uint8_t uv_mode;        // VP9 chroma intra mode (DC_PRED..TM_PRED)
    uint8_t ref_frame0;     // INTRA_FRAME=0, LAST_FRAME=1, GOLDEN_FRAME=2, ALTREF_FRAME=3
    uint8_t interp_filter;  // EIGHTTAP=0, EIGHTTAP_SMOOTH=1, EIGHTTAP_SHARP=2, BILINEAR=3
    uint8_t pad0;
    int16_t mv_row_q3;      // Motion vector row (Y) in 1/8-pel luma units
    int16_t mv_col_q3;      // Motion vector col (X) in 1/8-pel luma units
    uint16_t pad1;
};
static_assert(sizeof(GpuEncodedMiCell) == 16, "GpuEncodedMiCell must be 16 bytes");

// Complete GPU->CPU handoff of an encoded VP9 frame ready for Stage 4 Range Coding
struct EncodedVp9FrameData {
    int width = 0;
    int height = 0;
    int mi_cols = 0;
    int mi_rows = 0;
    int sb_cols = 0;
    int sb_rows = 0;

    ScheduledVp9Cmd sched;
    FrameQuantSegmentation seg;
    int loop_filter_level = 0;
    int loop_filter_sharpness = 0;
    bool allow_high_precision_mv = true;

    // mi_rows * mi_cols ModeInfo grid
    std::vector<GpuEncodedMiCell> mi_grid;

    // Quantized scan/raster coefficients per Superblock in Morton Z-order:
    //   Y: sb_rows * sb_cols * 4096 int16_t  (256 Morton 4x4 blocks x 16 coeffs)
    //   U: sb_rows * sb_cols * 1024 int16_t  (64  Morton 4x4 blocks x 16 coeffs)
    //   V: sb_rows * sb_cols * 1024 int16_t
    std::vector<int16_t> qcoeff_y;
    std::vector<int16_t> qcoeff_u;
    std::vector<int16_t> qcoeff_v;

    // EOB counts per Morton 4x4 block start:
    //   Y: sb_rows * sb_cols * 256 uint16_t
    //   U: sb_rows * sb_cols * 64  uint16_t
    //   V: sb_rows * sb_cols * 64  uint16_t
    std::vector<uint16_t> eob_y;
    std::vector<uint16_t> eob_u;
    std::vector<uint16_t> eob_v;

    // Optional sparse/compact SB mapping: when non-empty, sb_qcoeff_slot[sb_idx] is -1 if the
    // entire 64x64 SB has zero nonzero coefficients, or [0 .. active_sbs - 1] indexing into
    // compact qcoeff_{y,u,v}. When empty, dense sb_idx indexing is used.
    std::vector<int32_t> sb_qcoeff_slot;
};

// Normative VP9 multi-tile column selector matching vp9_get_tile_n_bits(mi_cols, &min, &max):
// chooses 1 tile (<512px), 2 tiles (512..1279px incl. portrait 720x1280), 4 tiles (1280..3839px), 8 tiles (4K), 16 tiles (8K).
inline int choose_vp9_log2_tile_cols(int mi_cols) {
    const int sb_cols = (mi_cols + 7) >> 3;
    int min_log2 = 0;
    while ((64 << min_log2) < sb_cols) {
        ++min_log2;
    }
    int max_log2 = 1;
    while ((sb_cols >> max_log2) >= 4) {
        ++max_log2;
    }
    --max_log2;
    if (max_log2 < min_log2) {
        max_log2 = min_log2;
    }
    int desired = 0;
    if (mi_cols >= 960) {
        desired = 4;
    } else if (mi_cols >= 480) {
        desired = 3;
    } else if (mi_cols >= 160) {
        desired = 2;
    } else if (mi_cols >= 64) {
        desired = 1;
    }
    if (desired < min_log2) desired = min_log2;
    if (desired > max_log2) desired = max_log2;
    return desired;
}

// Stateful VP9 Bitstream Writer (maintains persistent 4 VP9 FRAME_CONTEXT slots & prev_frame MVs)
class Vp9BitstreamPacker {
public:
    Vp9BitstreamPacker(int width, int height);
    ~Vp9BitstreamPacker();

    Vp9BitstreamPacker(const Vp9BitstreamPacker&) = delete;
    Vp9BitstreamPacker& operator=(const Vp9BitstreamPacker&) = delete;

    void reset_stream();

    // Encodes Uncompressed Header + Adaptive-Prob Compressed Header + Tile Range-Coded SBs
    std::vector<uint8_t> pack_frame(const EncodedVp9FrameData& frame);

    // Emits a 1-byte show_existing_frame VP9 packet
    std::vector<uint8_t> pack_show_existing_frame(uint8_t fb_idx);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Simple spec-compliant IVF container writer (default VP9 "VP90", or e.g. "VP80")
class IvfFileWriter {
public:
    IvfFileWriter() = default;
    ~IvfFileWriter() { close(); }

    bool open(const std::string& path, int width, int height, int fps_num, int fps_den,
              const char* fourcc = "VP90");
    bool write_packet(const uint8_t* data, size_t size, int64_t pts);
    void close();
    uint32_t frames_written() const { return frame_count_; }

private:
    FILE* fp_ = nullptr;
    uint32_t frame_count_ = 0;
    int width_ = 0;
    int height_ = 0;
    int fps_num_ = 30;
    int fps_den_ = 1;
};

} // namespace hcdt
