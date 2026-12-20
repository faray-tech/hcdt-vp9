#ifndef HCDT_DISCOVERY_LIBVPX_CF_PROBE_H_
#define HCDT_DISCOVERY_LIBVPX_CF_PROBE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HcdtCfMiCell {
    uint8_t bsize;
    uint8_t interp_filter;
    uint8_t tx_size;
    uint8_t is_compound;
    int16_t mv0_row_q3;
    int16_t mv0_col_q3;
    int16_t mv1_row_q3;
    int16_t mv1_col_q3;
} HcdtCfMiCell;

typedef struct HcdtCfFrameRecord {
    int cur_src_idx;
    int last_src_idx;
    int gld_src_idx;
    int alt_src_idx;
    int base_qindex;
    int mi_rows;
    int mi_cols;
    uint8_t is_boosted;
    uint8_t show_frame;
    uint8_t has_alt_recon;
    uint8_t reserved;
    uint8_t* alt_recon_y;
    HcdtCfMiCell* mi_grid;
} HcdtCfFrameRecord;

/* Call once from main thread before launching OpenMP parallel probe jobs. */
void hcdt_init_libvpx_cf_probe_once(void);

/* Runs stock single-thread libvpx (lag=16, auto-alt-ref=1, ARNR 7/5, VPX_Q)
 * on an I420 frame sequence and captures per-encoded-frame MI counterfactuals
 * plus reconstructed ARNR-filtered ALTREF luma planes.
 * Caller frees returned records via hcdt_free_cf_records(). */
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
    int* out_num_records);

void hcdt_free_cf_records(HcdtCfFrameRecord* records, int num_records);

#ifdef __cplusplus
}
#endif

#endif /* HCDT_DISCOVERY_LIBVPX_CF_PROBE_H_ */
