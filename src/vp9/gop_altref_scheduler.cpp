#include "hcdt/gop_altref_scheduler.hpp"
#include <algorithm>
#include <cmath>

namespace hcdt {

std::vector<ScheduledVp9Cmd> schedule_gop_compressed_domain(
    const std::vector<FrameCompressedIR>& gop_frames,
    const GopAltRefParams& params,
    bool force_first_keyframe,
    bool allow_altref_superframes) {

    std::vector<ScheduledVp9Cmd> cmds;
    const int n = static_cast<int>(gop_frames.size());
    if (n == 0) return cmds;

    // DPB slot convention across 8 VP9 frame buffers:
    //   last_slot   : tracks most recently displayed frame (initially 0)
    //   golden_slot : tracks long-term GOP / Golden anchor (initially 1)
    //   arf_slot    : holds promoted future AltRef frame (slot 2)
    uint8_t last_slot = 0;
    uint8_t golden_slot = 1;
    const uint8_t arf_slot = 2;
    const uint8_t scratch_slot = 3;

    int i = 0;
    while (i < n) {
        const FrameCompressedIR& f = gop_frames[i];
        const bool is_scene_cut = (i == 0 && force_first_keyframe) ||
                                  (f.is_keyframe != 0) ||
                                  (i >= 12 && f.intra_fraction > 0.985f && f.skip_fraction < 0.005f);

        if (is_scene_cut) {
            ScheduledVp9Cmd kf{};
            kf.role = Vp9FrameRole::KeyFrame;
            kf.source_frame_idx = i;
            kf.output_pts_idx = i;
            kf.refresh_frame_flags = 0xFF; // Refreshes all 8 DPB slots
            kf.lst_fb_idx = 0;
            kf.gld_fb_idx = 1;
            kf.alt_fb_idx = 2;
            kf.qindex_delta = std::clamp<int>(params.golden_qindex_boost, -12, 0);
            cmds.push_back(kf);

            last_slot = 0;
            golden_slot = 1;
            ++i;
            continue;
        }

        // Compressed-domain AltRef group lookahead across [i .. arf_cand]
        const int max_interval = std::clamp(params.arf_interval, 4, 16);
        int max_end = std::min(n - 1, i + max_interval - 1);

        // Truncate lookahead window if a scene cut / high-intra burst appears inside [i .. max_end]
        for (int k = i; k <= max_end; ++k) {
            if (gop_frames[k].intra_fraction > params.max_intra_ratio_for_arf) {
                max_end = k - 1;
                break;
            }
        }

        // Score candidate future AltRef anchor frames in [i + 3 .. max_end] using ONLY H.264 metadata!
        int best_arf_idx = -1;
        float best_arf_score = -1e9f;
        if (allow_altref_superframes && (max_end - i >= 3)) {
            for (int cand = std::max(i + 3, max_end - 2); cand <= max_end; ++cand) {
                const FrameCompressedIR& cf = gop_frames[cand];
                if (cf.mv_temporal_accel > params.max_mv_accel_for_arf) continue;
                if (cf.intra_fraction > params.max_intra_ratio_for_arf) continue;

                // Prefer further lookahead span + low temporal MV acceleration + high skip steadiness
                const float span_score = 1.5f * static_cast<float>(cand - i);
                const float steady_score = params.steady_bonus_weight *
                    (8.0f * cf.skip_fraction - 0.15f * cf.mv_temporal_accel - 4.0f * cf.intra_fraction);
                const float score = span_score + steady_score;
                if (score > best_arf_score) {
                    best_arf_score = score;
                    best_arf_idx = cand;
                }
            }
        }

        if (best_arf_idx > i + 1) {
            // 1. Emit Invisible AltRef frame (`show_frame = 0`) packed into a Superframe with frame `i`!
            ScheduledVp9Cmd arf{};
            arf.role = Vp9FrameRole::InvisibleAltRef;
            arf.source_frame_idx = best_arf_idx;
            arf.output_pts_idx = i;
            arf.pack_with_next = true;
            arf.lst_fb_idx = last_slot;
            arf.gld_fb_idx = golden_slot;
            arf.alt_fb_idx = last_slot; // Predicts cleanly from past LAST/GOLDEN before refreshing arf_slot
            arf.refresh_frame_flags = static_cast<uint8_t>(1u << arf_slot);
            arf.qindex_delta = std::clamp<int>(params.arf_qindex_boost, -16, 0);
            cmds.push_back(arf);

            // 2. Emit intermediate visible frames [i .. best_arf_idx - 1] with bidirectional LAST + ALTREF!
            for (int k = i; k < best_arf_idx; ++k) {
                ScheduledVp9Cmd inter{};
                inter.role = Vp9FrameRole::NormalInter;
                inter.source_frame_idx = k;
                inter.output_pts_idx = k;
                inter.lst_fb_idx = last_slot;
                inter.gld_fb_idx = golden_slot;
                inter.alt_fb_idx = arf_slot; // Future steady AltRef frame!
                // Write reconstructed frame into slot 0 (or scratch_slot if last_slot == arf_slot)
                const uint8_t target_slot = (last_slot == arf_slot) ? scratch_slot : 0;
                inter.refresh_frame_flags = static_cast<uint8_t>(1u << target_slot);
                inter.qindex_delta = 2; // Slight positive offset on non-anchor leaf frames saves bits!
                cmds.push_back(inter);
                last_slot = target_slot;
            }

            // 3. Emit 1-byte zero-compute `show_existing_frame = 1` displaying `arf_slot` at `best_arf_idx`!
            ScheduledVp9Cmd show_arf{};
            show_arf.role = Vp9FrameRole::ShowExistingAltRef;
            show_arf.source_frame_idx = best_arf_idx;
            show_arf.output_pts_idx = best_arf_idx;
            show_arf.show_existing_idx = arf_slot;
            cmds.push_back(show_arf);

            // Now `arf_slot` IS the most recently displayed frame for frame `best_arf_idx + 1`!
            last_slot = arf_slot;
            i = best_arf_idx + 1;
        } else {
            // Standard visible inter frame (or periodic Golden refresh)
            ScheduledVp9Cmd inter{};
            const bool refresh_gld = ((i % std::max(8, max_interval)) == 0);
            inter.role = refresh_gld ? Vp9FrameRole::GoldenRefresh : Vp9FrameRole::NormalInter;
            inter.source_frame_idx = i;
            inter.output_pts_idx = i;
            inter.lst_fb_idx = last_slot;
            inter.gld_fb_idx = golden_slot;
            inter.alt_fb_idx = golden_slot;
            const uint8_t next_last = (last_slot == 0) ? 0 : 0;
            inter.refresh_frame_flags = static_cast<uint8_t>(
                (1u << next_last) | (refresh_gld ? (1u << golden_slot) : 0u));
            inter.qindex_delta = refresh_gld ? params.golden_qindex_boost : 0;
            cmds.push_back(inter);
            last_slot = next_last;
            ++i;
        }
    }

    return cmds;
}

std::vector<uint8_t> build_vp9_superframe(
    const std::vector<uint8_t>& invisible_arf_bytes,
    const std::vector<uint8_t>& visible_frame_bytes) {

    const uint32_t sz0 = static_cast<uint32_t>(invisible_arf_bytes.size());
    const uint32_t sz1 = static_cast<uint32_t>(visible_frame_bytes.size());
    const uint32_t max_sz = std::max(sz0, sz1);

    uint32_t mag = 1;
    if (max_sz > 0xFFFFFFu) mag = 4;
    else if (max_sz > 0xFFFFu) mag = 3;
    else if (max_sz > 0xFFu) mag = 2;

    // VP9 Superframe marker: 0xc0 | ((mag - 1) << 3) | ((frames - 1) & 0x7), here frames = 2
    const uint8_t marker = static_cast<uint8_t>(0xc0u | ((mag - 1u) << 3) | 1u);
    const size_t index_sz = 2 + mag * 2;

    std::vector<uint8_t> out;
    out.reserve(invisible_arf_bytes.size() + visible_frame_bytes.size() + index_sz);
    out.insert(out.end(), invisible_arf_bytes.begin(), invisible_arf_bytes.end());
    out.insert(out.end(), visible_frame_bytes.begin(), visible_frame_bytes.end());

    out.push_back(marker);
    for (uint32_t b = 0; b < mag; ++b) {
        out.push_back(static_cast<uint8_t>((sz0 >> (b * 8)) & 0xFFu));
    }
    for (uint32_t b = 0; b < mag; ++b) {
        out.push_back(static_cast<uint8_t>((sz1 >> (b * 8)) & 0xFFu));
    }
    out.push_back(marker);
    return out;
}

} // namespace hcdt
