#include "libvpx_cf_probe.h"

#include <setjmp.h>
#include <stdlib.h>
#include <string.h>

#include "./vpx_config.h"
#include "./vpx_dsp_rtcd.h"
#include "./vpx_scale_rtcd.h"
#include "./vp9_rtcd.h"
#include "vpx/vpx_encoder.h"
#include "vpx/vp8cx.h"
#include "vpx_mem/vpx_mem.h"
#include "vp9/vp9_iface_common.h"
#include "vp9/encoder/vp9_encoder.h"

void hcdt_init_libvpx_cf_probe_once(void) {
    uint8_t y0[64 * 64], y1[64 * 64];
    uint8_t uv0[32 * 32], uv1[32 * 32];
    const uint8_t* ys[2];
    const uint8_t* us[2];
    const uint8_t* vs[2];
    HcdtCfFrameRecord* warm_recs = NULL;
    int warm_cnt = 0;
    int i;

    vp9_rtcd();
    vpx_dsp_rtcd();
    vpx_scale_rtcd();
    vp9_initialize_enc();

    for (i = 0; i < 64 * 64; ++i) {
        y0[i] = (uint8_t)((i * 7 + 19) & 255);
        y1[i] = (uint8_t)((i * 7 + 23) & 255);
    }
    memset(uv0, 128, sizeof(uv0));
    memset(uv1, 128, sizeof(uv1));
    ys[0] = y0; ys[1] = y1;
    us[0] = uv0; us[1] = uv1;
    vs[0] = uv0; vs[1] = uv1;
    if (hcdt_probe_libvpx_clip(64, 64, 2, ys, 64, us, vs, 32, 32, 0, 30, &warm_recs, &warm_cnt)) {
        hcdt_free_cf_records(warm_recs, warm_cnt);
    }
}

void hcdt_free_cf_records(HcdtCfFrameRecord* records, int num_records) {
    int i;
    if (records == NULL) return;
    for (i = 0; i < num_records; ++i) {
        free(records[i].alt_recon_y);
        free(records[i].mi_grid);
    }
    free(records);
}

static void extract_encoded_frame_record(
    const VP9_COMP* cpi,
    int width,
    int height,
    HcdtCfFrameRecord* out_rec) {
    const VP9_COMMON* const cm = &cpi->common;
    const int mi_rows = cm->mi_rows;
    const int mi_cols = cm->mi_cols;
    const int fb_last = cm->frame_refs[LAST_FRAME - 1].idx;
    const int fb_gld  = cm->frame_refs[GOLDEN_FRAME - 1].idx;
    const int fb_alt  = cm->frame_refs[ALTREF_FRAME - 1].idx;
    const int last_src = (fb_last >= 0 && fb_last < FRAME_BUFFERS) ? cpi->hcdt_fb_src_idx[fb_last] : -1;
    const int gld_src  = (fb_gld  >= 0 && fb_gld  < FRAME_BUFFERS) ? cpi->hcdt_fb_src_idx[fb_gld]  : -1;
    const int alt_raw  = (fb_alt  >= 0 && fb_alt  < FRAME_BUFFERS) ? cpi->hcdt_fb_src_idx[fb_alt]  : -1;
    const int use_alt  = (alt_raw >= 0 && alt_raw != last_src) ? 1 : 0;
    const int use_gld  = (!use_alt && gld_src >= 0 && gld_src != last_src) ? 1 : 0;
    const int sec_fb   = use_alt ? fb_alt : (use_gld ? fb_gld : -1);
    const MV_REFERENCE_FRAME sec_ref_enum = use_alt ? ALTREF_FRAME : GOLDEN_FRAME;
    int mr, mc, r;

    memset(out_rec, 0, sizeof(*out_rec));
    out_rec->cur_src_idx  = cpi->hcdt_cur_src_idx;
    out_rec->last_src_idx = last_src;
    out_rec->gld_src_idx  = gld_src;
    out_rec->alt_src_idx  = use_alt ? alt_raw : (use_gld ? gld_src : -1);
    out_rec->base_qindex  = cm->base_qindex;
    out_rec->mi_rows      = mi_rows;
    out_rec->mi_cols      = mi_cols;
    out_rec->show_frame   = (uint8_t)(cm->show_frame ? 1 : 0);
    out_rec->is_boosted   = (uint8_t)(
        (cpi->refresh_alt_ref_frame ||
         (cpi->refresh_golden_frame && !cpi->rc.is_src_frame_alt_ref)) ? 1 : 0);

    if (out_rec->alt_src_idx >= 0 && sec_fb >= 0 && sec_fb < FRAME_BUFFERS &&
        cm->buffer_pool != NULL) {
        const YV12_BUFFER_CONFIG* sec_buf = &cm->buffer_pool->frame_bufs[sec_fb].buf;
        if (sec_buf->y_buffer != NULL &&
            sec_buf->y_crop_width >= width && sec_buf->y_crop_height >= height) {
            const size_t y_bytes = (size_t)width * (size_t)height;
            out_rec->alt_recon_y = (uint8_t*)malloc(y_bytes);
            if (out_rec->alt_recon_y != NULL) {
                for (r = 0; r < height; ++r) {
                    memcpy(out_rec->alt_recon_y + (size_t)r * (size_t)width,
                           sec_buf->y_buffer + (size_t)r * (size_t)sec_buf->y_stride,
                           (size_t)width);
                }
                out_rec->has_alt_recon = 1;
            }
        }
    }

    if (mi_rows > 0 && mi_cols > 0 && cm->mi_grid_visible != NULL) {
        out_rec->mi_grid = (HcdtCfMiCell*)malloc(
            (size_t)mi_rows * (size_t)mi_cols * sizeof(HcdtCfMiCell));
        if (out_rec->mi_grid != NULL) {
            for (mr = 0; mr < mi_rows; ++mr) {
                for (mc = 0; mc < mi_cols; ++mc) {
                    const MODE_INFO* const mi = cm->mi_grid_visible[mr * cm->mi_stride + mc];
                    HcdtCfMiCell cell;
                    memset(&cell, 0, sizeof(cell));
                    cell.bsize = 6;
                    cell.tx_size = 1;
                    if (mi != NULL) {
                        const INTERP_FILTER flt =
                            (mi->interp_filter == SWITCHABLE) ? EIGHTTAP : mi->interp_filter;
                        cell.bsize = (uint8_t)mi->sb_type;
                        cell.tx_size = (uint8_t)(mi->tx_size <= TX_32X32 ? mi->tx_size : TX_32X32);
                        cell.interp_filter = (uint8_t)(flt <= BILINEAR ? flt : EIGHTTAP);
                        if (is_inter_block(mi)) {
                            const int_mv m0 = (mi->sb_type < BLOCK_8X8) ? mi->bmi[0].as_mv[0] : mi->mv[0];
                            const int_mv m1 = (mi->sb_type < BLOCK_8X8) ? mi->bmi[0].as_mv[1] : mi->mv[1];
                            if (has_second_ref(mi)) {
                                cell.is_compound = 1;
                                if (mi->ref_frame[1] == sec_ref_enum || mi->ref_frame[0] == LAST_FRAME) {
                                    cell.mv0_row_q3 = m0.as_mv.row;
                                    cell.mv0_col_q3 = m0.as_mv.col;
                                    cell.mv1_row_q3 = m1.as_mv.row;
                                    cell.mv1_col_q3 = m1.as_mv.col;
                                } else {
                                    cell.mv0_row_q3 = m1.as_mv.row;
                                    cell.mv0_col_q3 = m1.as_mv.col;
                                    cell.mv1_row_q3 = m0.as_mv.row;
                                    cell.mv1_col_q3 = m0.as_mv.col;
                                }
                            } else if (mi->ref_frame[0] == sec_ref_enum && out_rec->alt_src_idx >= 0) {
                                cell.mv1_row_q3 = m0.as_mv.row;
                                cell.mv1_col_q3 = m0.as_mv.col;
                            } else {
                                cell.mv0_row_q3 = m0.as_mv.row;
                                cell.mv0_col_q3 = m0.as_mv.col;
                            }
                        }
                    }
                    out_rec->mi_grid[mr * mi_cols + mc] = cell;
                }
            }
        }
    }
}

int hcdt_probe_libvpx_clip(
    int width,
    int height,
    int num_frames,
    const uint8_t* const* y_planes,
    int y_stride,
    const uint8_t* const* u_planes,
    const uint8_t* const* v_planes,
    int uv_stride,
    int cq_level,
    int cpu_used,
    int keyint,
    HcdtCfFrameRecord** out_records,
    int* out_num_records) {
    BufferPool* pool = NULL;
    VP9EncoderConfig oxcf;
    VP9_COMP* cpi = NULL;
    vpx_image_t raw_img;
    uint8_t* cx_buf = NULL;
    HcdtCfFrameRecord* recs = NULL;
    int rec_cap = 0, rec_cnt = 0;
    size_t cx_cap;
    int f, r;
    const int64_t step_ticks = TICKS_PER_SEC / 30;

    if (out_records == NULL || out_num_records == NULL) return 0;
    *out_records = NULL;
    *out_num_records = 0;
    if (width <= 0 || height <= 0 || num_frames < 2) return 0;

    memset(&oxcf, 0, sizeof(oxcf));
    oxcf.profile = PROFILE_0;
    oxcf.bit_depth = VPX_BITS_8;
    oxcf.input_bit_depth = 8;
    oxcf.width = width;
    oxcf.height = height;
    oxcf.init_framerate = 30.0;
    oxcf.g_timebase.num = 1;
    oxcf.g_timebase.den = 30;
    oxcf.g_timebase_in_ts.num = step_ticks;
    oxcf.g_timebase_in_ts.den = 1;
    oxcf.mode = GOOD;
    oxcf.pass = 0;
    oxcf.lag_in_frames = 16;
    oxcf.rc_mode = VPX_Q;
    oxcf.target_bandwidth = (int64_t)width * height * 24 * 30 / 20;
    oxcf.best_allowed_q = vp9_quantizer_to_qindex(0);
    oxcf.worst_allowed_q = vp9_quantizer_to_qindex(63);
    oxcf.cq_level = vp9_quantizer_to_qindex(cq_level < 0 ? 0 : (cq_level > 63 ? 63 : cq_level));
    oxcf.fixed_q = -1;
    oxcf.under_shoot_pct = 25;
    oxcf.over_shoot_pct = 25;
    oxcf.maximum_buffer_size_ms = 6000;
    oxcf.starting_buffer_level_ms = 4000;
    oxcf.optimal_buffer_level_ms = 5000;
    oxcf.two_pass_vbrbias = 50;
    oxcf.two_pass_vbrmax_section = 2000;
    oxcf.auto_key = 1;
    oxcf.key_freq = (keyint > 4) ? keyint : 60;
    oxcf.speed = (cpu_used < 0) ? 0 : (cpu_used > 8 ? 8 : cpu_used);
    oxcf.enable_auto_arf = 1;
    oxcf.arnr_max_frames = 7;
    oxcf.arnr_strength = 5;
    oxcf.tuning = VP8_TUNE_PSNR;
    oxcf.content = VP9E_CONTENT_DEFAULT;
    oxcf.tile_columns = 2;
    oxcf.tile_rows = 0;
    oxcf.enable_tpl_model = 1;
    oxcf.max_threads = 1;
    oxcf.frame_parallel_decoding_mode = 1;
    oxcf.aq_mode = NO_AQ;
    oxcf.ss_number_layers = 1;
    oxcf.ts_number_layers = 1;
    oxcf.ts_rate_decimator[0] = 1;
    oxcf.target_level = 255;
    oxcf.row_mt = 0;

    pool = (BufferPool*)vpx_calloc(1, sizeof(BufferPool));
    if (pool == NULL) return 0;
    cpi = vp9_create_compressor(&oxcf, pool);
    if (cpi == NULL) {
        vpx_free(pool);
        return 0;
    }
    cpi->last_coded_width = width;
    cpi->last_coded_height = height;

    memset(&raw_img, 0, sizeof(raw_img));
    if (!vpx_img_alloc(&raw_img, VPX_IMG_FMT_I420, (unsigned int)width, (unsigned int)height, 16)) {
        vp9_remove_compressor(cpi);
        vpx_free(pool);
        return 0;
    }

    cx_cap = (size_t)width * (size_t)height * 3u + 16384u;
    cx_buf = (uint8_t*)malloc(cx_cap);
    rec_cap = num_frames * 2 + 16;
    recs = (HcdtCfFrameRecord*)calloc((size_t)rec_cap, sizeof(HcdtCfFrameRecord));
    if (cx_buf == NULL || recs == NULL) {
        free(cx_buf);
        hcdt_free_cf_records(recs, 0);
        vpx_img_free(&raw_img);
        vp9_remove_compressor(cpi);
        vpx_free(pool);
        return 0;
    }

    if (setjmp(cpi->common.error.jmp)) {
        cpi->common.error.setjmp = 0;
        free(cx_buf);
        hcdt_free_cf_records(recs, rec_cnt);
        vpx_img_free(&raw_img);
        vp9_remove_compressor(cpi);
        vpx_free(pool);
        return 0;
    }
    cpi->common.error.setjmp = 1;

    for (f = 0; f <= num_frames; ++f) {
        const int flush = (f == num_frames) ? 1 : 0;
        if (!flush) {
            YV12_BUFFER_CONFIG sd;
            const int w2 = (width + 1) / 2;
            const int h2 = (height + 1) / 2;
            for (r = 0; r < height; ++r) {
                memcpy(raw_img.planes[VPX_PLANE_Y] + (size_t)r * raw_img.stride[VPX_PLANE_Y],
                       y_planes[f] + (size_t)r * y_stride, (size_t)width);
            }
            for (r = 0; r < h2; ++r) {
                memcpy(raw_img.planes[VPX_PLANE_U] + (size_t)r * raw_img.stride[VPX_PLANE_U],
                       u_planes[f] + (size_t)r * uv_stride, (size_t)w2);
                memcpy(raw_img.planes[VPX_PLANE_V] + (size_t)r * raw_img.stride[VPX_PLANE_V],
                       v_planes[f] + (size_t)r * uv_stride, (size_t)w2);
            }
            image2yuvconfig(&raw_img, &sd);
            if (vp9_receive_raw_frame(cpi, 0, &sd, (int64_t)f * step_ticks, (int64_t)(f + 1) * step_ticks) != 0) {
                break;
            }
        }

        for (;;) {
            unsigned int lib_flags = 0;
            size_t pkt_sz = 0;
            int64_t ts0 = 0, ts1 = 0;
            ENCODE_FRAME_RESULT enc_res;
            vp9_init_encode_frame_result(&enc_res);
            if (vp9_get_compressed_data(cpi, &lib_flags, &pkt_sz, cx_buf, cx_cap, &ts0, &ts1, flush, &enc_res) == -1) {
                break;
            }
            if (pkt_sz > 0 && !cpi->common.show_existing_frame &&
                cpi->common.frame_type != KEY_FRAME && !cpi->common.intra_only &&
                rec_cnt < rec_cap) {
                extract_encoded_frame_record(cpi, width, height, &recs[rec_cnt]);
                if (recs[rec_cnt].mi_grid != NULL) {
                    ++rec_cnt;
                }
            }
        }
    }

    cpi->common.error.setjmp = 0;
    free(cx_buf);
    vpx_img_free(&raw_img);
    vp9_remove_compressor(cpi);
    vpx_free(pool);

    *out_records = recs;
    *out_num_records = rec_cnt;
    return 1;
}
