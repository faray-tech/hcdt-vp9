#pragma once

#include "hcdt/bilinear_circuit.hpp"
#include "hcdt/ir_compressed.hpp"
#include <cstdint>
#include <vector>

namespace hcdt {

enum class Vp9FrameRole : uint8_t {
    KeyFrame = 0,          // Intra-only keyframe; refreshes all 8 DPB slots
    NormalInter = 1,       // Standard visible inter frame (predicts LAST / GOLDEN / ALTREF)
    InvisibleAltRef = 2,   // Promoted future steady frame (show_frame = 0, updates ALTREF slot)
    ShowExistingAltRef = 3,// 1-byte zero-compute frame displaying already-coded ALTREF slot!
    GoldenRefresh = 4      // Visible inter frame that refreshes GOLDEN + LAST slots
};

struct ScheduledVp9Cmd {
    Vp9FrameRole role = Vp9FrameRole::NormalInter;
    int source_frame_idx = 0;      // Index into GOP window of FrameCompressedIR
    int output_pts_idx = 0;        // Display timestamp index for IVF packet
    bool pack_with_next = false;   // True on InvisibleAltRef -> packs into VP9 Superframe with next cmd!
    uint8_t refresh_frame_flags = 0; // 8-bit DPB slot refresh mask
    uint8_t lst_fb_idx = 0;
    uint8_t gld_fb_idx = 1;
    uint8_t alt_fb_idx = 2;
    uint8_t show_existing_idx = 2;
    int qindex_delta = 0;          // Boost (<0) for Key / Golden / AltRef frames
};

// Inspects pure compressed-domain H.264 GOP metadata (MV steadiness, MV acceleration,
// intra burst / scene-cut detection, skip ratio) to schedule Keyframes, Golden anchors,
// and Invisible AltRef frames + 1-byte show_existing_frame packets without pixel lookahead.
std::vector<ScheduledVp9Cmd> schedule_gop_compressed_domain(
    const std::vector<FrameCompressedIR>& gop_frames,
    const GopAltRefParams& params,
    bool force_first_keyframe,
    bool allow_altref_superframes = true);

// Appends normative VP9 Superframe Index (marker 0xc0..0xdf) combining an invisible
// AltRef frame and the immediately following visible frame into one IVF/WebM packet.
std::vector<uint8_t> build_vp9_superframe(
    const std::vector<uint8_t>& invisible_arf_bytes,
    const std::vector<uint8_t>& visible_frame_bytes);

} // namespace hcdt
