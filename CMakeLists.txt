cmake_minimum_required(VERSION 3.22)

# Default to Turing (75), Ampere (86), and Ada (89) — supported natively by CUDA 11.8+
# while respecting any user-supplied -DCMAKE_CUDA_ARCHITECTURES=... (e.g. native or 75).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "75;86;89" CACHE STRING "CUDA architectures to compile for" FORCE)
endif()

project(hcdt-vp9 LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Ensure CUDA 11.8+ compatibility across MSVC and GCC/Clang toolchains
if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/EHsc;/O2;/openmp>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/W0;/O2>")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler --expt-relaxed-constexpr -Xcompiler=/EHsc -Xcompiler=/O2 -Xcompiler=/openmp")
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-O3;-fopenmp>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:-w;-O3>")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -O3")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)
find_package(Threads REQUIRED)

# ------------------------------------------------------------------------------
# 1. Full VP9 Encoder + x86_64 C-Intrinsics from ./libvpx-src (zero yasm/nasm)
# ------------------------------------------------------------------------------
set(VPX_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libvpx-src")
set(VPX_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/vpx_gen")
file(MAKE_DIRECTORY "${VPX_GEN_DIR}")

set(VPX_CFG_MK "${VPX_GEN_DIR}/vpx_rtcd_cfg.mk")
file(WRITE "${VPX_CFG_MK}.in"
"ARCH_X86_64=yes
VPX_ARCH_X86_64=yes
HAVE_SSE2=yes
HAVE_SSE3=yes
HAVE_SSSE3=yes
HAVE_SSE4_1=yes
HAVE_AVX=yes
HAVE_AVX2=yes
HAVE_AVX512=no
HAVE_X86_ASM=no
CONFIG_RUNTIME_CPU_DETECT=yes
CONFIG_VP8=yes
CONFIG_VP8_ENCODER=yes
CONFIG_VP8_DECODER=yes
CONFIG_VP9=yes
CONFIG_VP9_ENCODER=yes
CONFIG_VP9_DECODER=yes
CONFIG_ENCODERS=yes
CONFIG_DECODERS=yes
CONFIG_MULTITHREAD=yes
CONFIG_SPATIAL_RESAMPLING=yes
CONFIG_VP9_HIGHBITDEPTH=no
CONFIG_VP9_POSTPROC=no
CONFIG_POSTPROC=no
CONFIG_VP9_TEMPORAL_DENOISING=no
CONFIG_TEMPORAL_DENOISING=no
CONFIG_MULTI_RES_ENCODING=no
CONFIG_ERROR_CONCEALMENT=no
CONFIG_INTERNAL_STATS=no
CONFIG_REALTIME_ONLY=no
CONFIG_EMULATE_HARDWARE=no
")
configure_file("${VPX_CFG_MK}.in" "${VPX_CFG_MK}" NEWLINE_STYLE LF)

if(MSVC)
    set(_VPX_CONFIG_MSVS 1)
    set(_VPX_CONFIG_GCC  0)
else()
    set(_VPX_CONFIG_MSVS 0)
    set(_VPX_CONFIG_GCC  1)
endif()

if(WIN32)
    set(_VPX_HAVE_PTHREAD_H 0)
    set(_VPX_HAVE_UNISTD_H  0)
else()
    set(_VPX_HAVE_PTHREAD_H 1)
    set(_VPX_HAVE_UNISTD_H  1)
endif()

file(WRITE "${VPX_GEN_DIR}/vpx_config.h"
"#ifndef VPX_CONFIG_H
#define VPX_CONFIG_H
#define RESTRICT
#ifdef _MSC_VER
#define INLINE __inline
#else
#define INLINE inline
#endif
#define ARCH_ARM 0
#define ARCH_MIPS 0
#define ARCH_X86 0
#define ARCH_X86_64 1
#define ARCH_PPC 0
#define ARCH_LOONGARCH 0
#define VPX_ARCH_ARM 0
#define VPX_ARCH_AARCH64 0
#define VPX_ARCH_MIPS 0
#define VPX_ARCH_X86 0
#define VPX_ARCH_X86_64 1
#define VPX_ARCH_PPC 0
#define VPX_ARCH_LOONGARCH 0
#define HAVE_NEON 0
#define HAVE_NEON_ASM 0
#define HAVE_MMX 0
#define HAVE_SSE 0
#define HAVE_SSE2 1
#define HAVE_SSE3 1
#define HAVE_SSSE3 1
#define HAVE_SSE4_1 1
#define HAVE_AVX 1
#define HAVE_AVX2 1
#define HAVE_AVX512 0
#define HAVE_X86_ASM 0
#define HAVE_VSX 0
#define HAVE_MMI 0
#define HAVE_MSA 0
#define HAVE_VPX_PORTS 1
#define HAVE_PTHREAD_H ${_VPX_HAVE_PTHREAD_H}
#define HAVE_UNISTD_H ${_VPX_HAVE_UNISTD_H}
#define CONFIG_DEPENDENCY_TRACKING 0
#define CONFIG_EXTERNAL_BUILD 1
#define CONFIG_INSTALL_DOCS 0
#define CONFIG_INSTALL_BINS 0
#define CONFIG_INSTALL_LIBS 0
#define CONFIG_INSTALL_SRCS 0
#define CONFIG_DEBUG 0
#define CONFIG_GPROF 0
#define CONFIG_GCOV 0
#define CONFIG_RVCT 0
#define CONFIG_GCC ${_VPX_CONFIG_GCC}
#define CONFIG_MSVS ${_VPX_CONFIG_MSVS}
#define CONFIG_PIC 0
#define CONFIG_BIG_ENDIAN 0
#define CONFIG_CODEC_SRCS 0
#define CONFIG_DEBUG_LIBS 0
#define CONFIG_DEQUANT_TOKENS 0
#define CONFIG_DC_RECON 0
#define CONFIG_RUNTIME_CPU_DETECT 1
#define CONFIG_POSTPROC 0
#define CONFIG_VP9_POSTPROC 0
#define CONFIG_MULTITHREAD 1
#define CONFIG_INTERNAL_STATS 0
#define CONFIG_VP8_ENCODER 1
#define CONFIG_VP8_DECODER 1
#define CONFIG_VP9_ENCODER 1
#define CONFIG_VP9_DECODER 1
#define CONFIG_VP8 1
#define CONFIG_VP9 1
#define CONFIG_ENCODERS 1
#define CONFIG_DECODERS 1
#define CONFIG_STATIC_MSVCRT 0
#define CONFIG_SPATIAL_RESAMPLING 1
#define CONFIG_REALTIME_ONLY 0
#define CONFIG_ONTHEFLY_BITPACKING 0
#define CONFIG_ERROR_CONCEALMENT 0
#define CONFIG_SHARED 0
#define CONFIG_STATIC 1
#define CONFIG_SMALL 0
#define CONFIG_POSTPROC_VISUALIZER 0
#define CONFIG_OS_SUPPORT 1
#define CONFIG_UNIT_TESTS 0
#define CONFIG_WEBM_IO 0
#define CONFIG_LIBYUV 0
#define CONFIG_DECODE_PERF_TESTS 0
#define CONFIG_ENCODE_PERF_TESTS 0
#define CONFIG_MULTI_RES_ENCODING 0
#define CONFIG_TEMPORAL_DENOISING 0
#define CONFIG_VP9_TEMPORAL_DENOISING 0
#define CONFIG_COEFFICIENT_RANGE_CHECKING 0
#define CONFIG_VP9_HIGHBITDEPTH 0
#define CONFIG_BETTER_HW_COMPATIBILITY 0
#define CONFIG_EXPERIMENTAL 0
#define CONFIG_SIZE_LIMIT 0
#define CONFIG_ALWAYS_ADJUST_BPM 0
#define CONFIG_BITSTREAM_DEBUG 0
#define CONFIG_MISMATCH_DEBUG 0
#define CONFIG_FP_MB_STATS 0
#define CONFIG_EMULATE_HARDWARE 0
#define CONFIG_NON_GREEDY_MV 0
#define CONFIG_RATE_CTRL 0
#define CONFIG_COLLECT_COMPONENT_TIMING 0
#endif
")

file(WRITE "${VPX_GEN_DIR}/vpx_version.h"
"#define VERSION_MAJOR 1
#define VERSION_MINOR 17
#define VERSION_PATCH 0
#define VERSION_EXTRA \"\"
#define VERSION_PACKED ((VERSION_MAJOR<<16)|(VERSION_MINOR<<8)|(VERSION_PATCH))
#define VERSION_STRING_NOSP \"v1.17.0\"
#define VERSION_STRING \" v1.17.0\"
")

find_program(PERL_EXECUTABLE NAMES perl REQUIRED)

# Filter out the 3 .asm-only RTCD specializations that lack HAVE_X86_ASM guards upstream
file(READ "${VPX_SRC_DIR}/vp9/common/vp9_rtcd_defs.pl" _VP9_RTCD_PL)
string(REPLACE "specialize qw/vp9_block_error neon sve avx2 msa sse2/;"
               "specialize qw/vp9_block_error neon sve avx2 msa/;"
               _VP9_RTCD_PL "${_VP9_RTCD_PL}")
file(WRITE "${VPX_GEN_DIR}/vp9_rtcd_defs_noasm.pl" "${_VP9_RTCD_PL}")

file(READ "${VPX_SRC_DIR}/vpx_dsp/vpx_dsp_rtcd_defs.pl" _DSP_RTCD_PL)
string(REPLACE "specialize qw/vpx_fdct8x8 sse2 neon msa lsx/, \"\$ssse3_x86_64\";"
               "specialize qw/vpx_fdct8x8 sse2 neon msa lsx/;"
               _DSP_RTCD_PL "${_DSP_RTCD_PL}")
string(REPLACE "specialize qw/vpx_hadamard_8x8 sse2 neon msa vsx lsx/, \"\$ssse3_x86_64\";"
               "specialize qw/vpx_hadamard_8x8 sse2 neon msa vsx lsx/;"
               _DSP_RTCD_PL "${_DSP_RTCD_PL}")
file(WRITE "${VPX_GEN_DIR}/vpx_dsp_rtcd_defs_noasm.pl" "${_DSP_RTCD_PL}")

execute_process(
    COMMAND "${PERL_EXECUTABLE}" "${VPX_SRC_DIR}/build/make/rtcd.pl"
            --arch=x86_64 --disable-avx512 --sym=vp9_rtcd "--config=${VPX_CFG_MK}"
            "${VPX_GEN_DIR}/vp9_rtcd_defs_noasm.pl"
    OUTPUT_FILE "${VPX_GEN_DIR}/vp9_rtcd.h"
    RESULT_VARIABLE RTCD_VP9_RES
)
execute_process(
    COMMAND "${PERL_EXECUTABLE}" "${VPX_SRC_DIR}/build/make/rtcd.pl"
            --arch=x86_64 --disable-avx512 --sym=vpx_dsp_rtcd "--config=${VPX_CFG_MK}"
            "${VPX_GEN_DIR}/vpx_dsp_rtcd_defs_noasm.pl"
    OUTPUT_FILE "${VPX_GEN_DIR}/vpx_dsp_rtcd.h"
    RESULT_VARIABLE RTCD_DSP_RES
)
execute_process(
    COMMAND "${PERL_EXECUTABLE}" "${VPX_SRC_DIR}/build/make/rtcd.pl"
            --arch=x86_64 --disable-avx512 --sym=vp8_rtcd "--config=${VPX_CFG_MK}"
            "${VPX_SRC_DIR}/vp8/common/rtcd_defs.pl"
    OUTPUT_FILE "${VPX_GEN_DIR}/vp8_rtcd.h"
    RESULT_VARIABLE RTCD_VP8_RES
)
execute_process(
    COMMAND "${PERL_EXECUTABLE}" "${VPX_SRC_DIR}/build/make/rtcd.pl"
            --arch=x86_64 --disable-avx512 --sym=vpx_scale_rtcd "--config=${VPX_CFG_MK}"
            "${VPX_SRC_DIR}/vpx_scale/vpx_scale_rtcd.pl"
    OUTPUT_FILE "${VPX_GEN_DIR}/vpx_scale_rtcd.h"
    RESULT_VARIABLE RTCD_SCALE_RES
)

if(NOT RTCD_VP8_RES EQUAL 0 OR NOT RTCD_VP9_RES EQUAL 0 OR NOT RTCD_DSP_RES EQUAL 0 OR NOT RTCD_SCALE_RES EQUAL 0)
    message(FATAL_ERROR "Failed to generate VP8/VP9 x86_64 RTCD headers via perl")
endif()

set(VPX_AVX2_SRCS
    "${VPX_SRC_DIR}/vpx_dsp/x86/avg_intrin_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/avg_pred_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/fwd_txfm_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/inv_txfm_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/loopfilter_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/quantize_avx.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/quantize_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/sad4d_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/sad_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/sse_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/subtract_avx2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/variance_avx2.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/temporal_filter_avx2.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/vp9_error_avx2.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/vp9_quantize_avx2.c"
)

if(MSVC)
    set_source_files_properties(${VPX_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties(${VPX_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "-mavx2")
endif()

if(WIN32)
    file(WRITE "${VPX_GEN_DIR}/vpx_winx64_fpu_stub.c"
    "void vpx_winx64_fldcw(unsigned short mode) { (void)mode; }
unsigned short vpx_winx64_fstcw(void) { return 0x027Fu; }
")
endif()

add_library(vpx_vp9_spec STATIC
    $<$<PLATFORM_ID:Windows>:${VPX_GEN_DIR}/vpx_winx64_fpu_stub.c>
    "${VPX_SRC_DIR}/vpx/src/vpx_codec.c"
    "${VPX_SRC_DIR}/vpx/src/vpx_decoder.c"
    "${VPX_SRC_DIR}/vpx/src/vpx_encoder.c"
    "${VPX_SRC_DIR}/vpx/src/vpx_image.c"
    "${VPX_SRC_DIR}/vpx_mem/vpx_mem.c"
    "${VPX_SRC_DIR}/vpx_util/vpx_thread.c"
    "${VPX_SRC_DIR}/vpx_util/vpx_write_yuv_frame.c"
    "${VPX_SRC_DIR}/vpx_scale/generic/yv12config.c"
    "${VPX_SRC_DIR}/vpx_scale/generic/yv12extend.c"
    "${VPX_SRC_DIR}/vpx_scale/generic/vpx_scale.c"
    "${VPX_SRC_DIR}/vpx_scale/generic/gen_scalers.c"
    "${VPX_SRC_DIR}/vpx_scale/vpx_scale_rtcd.c"
    "${VPX_SRC_DIR}/vpx_dsp/bitreader.c"
    "${VPX_SRC_DIR}/vpx_dsp/bitreader_buffer.c"
    "${VPX_SRC_DIR}/vpx_dsp/bitwriter.c"
    "${VPX_SRC_DIR}/vpx_dsp/bitwriter_buffer.c"
    "${VPX_SRC_DIR}/vpx_dsp/prob.c"
    "${VPX_SRC_DIR}/vpx_dsp/fwd_txfm.c"
    "${VPX_SRC_DIR}/vpx_dsp/inv_txfm.c"
    "${VPX_SRC_DIR}/vpx_dsp/intrapred.c"
    "${VPX_SRC_DIR}/vpx_dsp/loopfilter.c"
    "${VPX_SRC_DIR}/vpx_dsp/vpx_convolve.c"
    "${VPX_SRC_DIR}/vpx_dsp/quantize.c"
    "${VPX_SRC_DIR}/vpx_dsp/skin_detection.c"
    "${VPX_SRC_DIR}/vpx_dsp/subtract.c"
    "${VPX_SRC_DIR}/vpx_dsp/avg.c"
    "${VPX_SRC_DIR}/vpx_dsp/sad.c"
    "${VPX_SRC_DIR}/vpx_dsp/variance.c"
    "${VPX_SRC_DIR}/vpx_dsp/sse.c"
    "${VPX_SRC_DIR}/vpx_dsp/sum_squares.c"
    "${VPX_SRC_DIR}/vpx_dsp/psnr.c"
    "${VPX_SRC_DIR}/vpx_dsp/vpx_dsp_rtcd.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/avg_intrin_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/avg_pred_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/fwd_txfm_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/inv_txfm_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/inv_txfm_ssse3.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/loopfilter_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/quantize_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/quantize_ssse3.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/sse_sse4.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/sum_squares_sse2.c"
    "${VPX_SRC_DIR}/vpx_dsp/x86/variance_sse2.c"
    "${VPX_SRC_DIR}/vp8/vp8_cx_iface.c"
    "${VPX_SRC_DIR}/vp8/vp8_dx_iface.c"
    "${VPX_SRC_DIR}/vp8/common/alloccommon.c"
    "${VPX_SRC_DIR}/vp8/common/blockd.c"
    "${VPX_SRC_DIR}/vp8/common/dequantize.c"
    "${VPX_SRC_DIR}/vp8/common/entropy.c"
    "${VPX_SRC_DIR}/vp8/common/entropymode.c"
    "${VPX_SRC_DIR}/vp8/common/entropymv.c"
    "${VPX_SRC_DIR}/vp8/common/extend.c"
    "${VPX_SRC_DIR}/vp8/common/filter.c"
    "${VPX_SRC_DIR}/vp8/common/findnearmv.c"
    "${VPX_SRC_DIR}/vp8/common/generic/systemdependent.c"
    "${VPX_SRC_DIR}/vp8/common/idct_blk.c"
    "${VPX_SRC_DIR}/vp8/common/idctllm.c"
    "${VPX_SRC_DIR}/vp8/common/vp8_loopfilter.c"
    "${VPX_SRC_DIR}/vp8/common/loopfilter_filters.c"
    "${VPX_SRC_DIR}/vp8/common/mbpitch.c"
    "${VPX_SRC_DIR}/vp8/common/modecont.c"
    "${VPX_SRC_DIR}/vp8/common/quant_common.c"
    "${VPX_SRC_DIR}/vp8/common/reconinter.c"
    "${VPX_SRC_DIR}/vp8/common/reconintra.c"
    "${VPX_SRC_DIR}/vp8/common/reconintra4x4.c"
    "${VPX_SRC_DIR}/vp8/common/rtcd.c"
    "${VPX_SRC_DIR}/vp8/common/setupintrarecon.c"
    "${VPX_SRC_DIR}/vp8/common/swapyv12buffer.c"
    "${VPX_SRC_DIR}/vp8/common/treecoder.c"
    "${VPX_SRC_DIR}/vp8/common/vp8_skin_detection.c"
    "${VPX_SRC_DIR}/vp8/common/x86/bilinear_filter_sse2.c"
    "${VPX_SRC_DIR}/vp8/decoder/dboolhuff.c"
    "${VPX_SRC_DIR}/vp8/decoder/decodemv.c"
    "${VPX_SRC_DIR}/vp8/decoder/decodeframe.c"
    "${VPX_SRC_DIR}/vp8/decoder/detokenize.c"
    "${VPX_SRC_DIR}/vp8/decoder/onyxd_if.c"
    "${VPX_SRC_DIR}/vp8/decoder/threading.c"
    "${VPX_SRC_DIR}/vp8/encoder/bitstream.c"
    "${VPX_SRC_DIR}/vp8/encoder/boolhuff.c"
    "${VPX_SRC_DIR}/vp8/encoder/copy_c.c"
    "${VPX_SRC_DIR}/vp8/encoder/dct.c"
    "${VPX_SRC_DIR}/vp8/encoder/encodeframe.c"
    "${VPX_SRC_DIR}/vp8/encoder/encodeintra.c"
    "${VPX_SRC_DIR}/vp8/encoder/encodemb.c"
    "${VPX_SRC_DIR}/vp8/encoder/encodemv.c"
    "${VPX_SRC_DIR}/vp8/encoder/ethreading.c"
    "${VPX_SRC_DIR}/vp8/encoder/firstpass.c"
    "${VPX_SRC_DIR}/vp8/encoder/lookahead.c"
    "${VPX_SRC_DIR}/vp8/encoder/mcomp.c"
    "${VPX_SRC_DIR}/vp8/encoder/modecosts.c"
    "${VPX_SRC_DIR}/vp8/encoder/onyx_if.c"
    "${VPX_SRC_DIR}/vp8/encoder/pickinter.c"
    "${VPX_SRC_DIR}/vp8/encoder/picklpf.c"
    "${VPX_SRC_DIR}/vp8/encoder/vp8_quantize.c"
    "${VPX_SRC_DIR}/vp8/encoder/ratectrl.c"
    "${VPX_SRC_DIR}/vp8/encoder/rdopt.c"
    "${VPX_SRC_DIR}/vp8/encoder/segmentation.c"
    "${VPX_SRC_DIR}/vp8/encoder/temporal_filter.c"
    "${VPX_SRC_DIR}/vp8/encoder/tokenize.c"
    "${VPX_SRC_DIR}/vp8/encoder/treewriter.c"
    "${VPX_SRC_DIR}/vp8/encoder/x86/vp8_quantize_sse2.c"
    "${VPX_SRC_DIR}/vp8/encoder/x86/vp8_quantize_ssse3.c"
    "${VPX_SRC_DIR}/vp8/encoder/x86/quantize_sse4.c"
    "${VPX_SRC_DIR}/vp9/vp9_iface_common.c"
    "${VPX_SRC_DIR}/vp9/vp9_cx_iface.c"
    "${VPX_SRC_DIR}/vp9/vp9_dx_iface.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_alloccommon.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_blockd.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_common_data.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_entropy.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_entropymode.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_entropymv.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_filter.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_frame_buffers.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_idct.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_loopfilter.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_mvref_common.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_pred_common.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_quant_common.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_reconinter.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_reconintra.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_rtcd.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_scale.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_scan.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_seg_common.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_thread_common.c"
    "${VPX_SRC_DIR}/vp9/common/vp9_tile_common.c"
    "${VPX_SRC_DIR}/vp9/common/x86/vp9_idct_intrin_sse2.c"
    "${VPX_SRC_DIR}/vp9/decoder/vp9_decodeframe.c"
    "${VPX_SRC_DIR}/vp9/decoder/vp9_decodemv.c"
    "${VPX_SRC_DIR}/vp9/decoder/vp9_decoder.c"
    "${VPX_SRC_DIR}/vp9/decoder/vp9_detokenize.c"
    "${VPX_SRC_DIR}/vp9/decoder/vp9_dsubexp.c"
    "${VPX_SRC_DIR}/vp9/decoder/vp9_job_queue.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_alt_ref_aq.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_aq_360.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_aq_complexity.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_aq_cyclicrefresh.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_aq_variance.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_bitstream.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_context_tree.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_cost.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_dct.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_encodeframe.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_encodemb.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_encodemv.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_encoder.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_ethread.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_ext_ratectrl.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_extend.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_firstpass.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_frame_scale.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_lookahead.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_mbgraph.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_mcomp.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_multi_thread.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_noise_estimate.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_picklpf.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_pickmode.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_quantize.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_ratectrl.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_rd.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_rdopt.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_resize.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_segmentation.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_skin_detection.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_speed_features.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_subexp.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_svc_layercontext.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_temporal_filter.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_tokenize.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_tpl_model.c"
    "${VPX_SRC_DIR}/vp9/encoder/vp9_treewriter.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/temporal_filter_ssse3.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/temporal_filter_sse4.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/vp9_dct_intrin_sse2.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/vp9_frame_scale_ssse3.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/vp9_quantize_sse2.c"
    "${VPX_SRC_DIR}/vp9/encoder/x86/vp9_quantize_ssse3.c"
    ${VPX_AVX2_SRCS}
)
target_include_directories(vpx_vp9_spec PUBLIC
    "${VPX_GEN_DIR}"
    "${VPX_SRC_DIR}"
)
if(UNIX)
    target_link_libraries(vpx_vp9_spec PUBLIC Threads::Threads m)
endif()

# ------------------------------------------------------------------------------
# 2. Permissive BSD Codecs (STATIC): OpenH264 (Dec + Enc), Kvazaar (Enc), dav1d (Dec)
#    + LGPL-2.1 OpenHEVC (SHARED .dll/.so)
# ------------------------------------------------------------------------------
set(OPENH264_DIR "${CMAKE_CURRENT_SOURCE_DIR}/openh264-src")
file(GLOB OPENH264_COMMON_SRCS "${OPENH264_DIR}/codec/common/src/*.cpp")
file(GLOB OPENH264_DEC_CORE_SRCS "${OPENH264_DIR}/codec/decoder/core/src/*.cpp")
file(GLOB OPENH264_ENC_CORE_SRCS "${OPENH264_DIR}/codec/encoder/core/src/*.cpp")

set(OPENH264_PROC_SRCS
    "${OPENH264_DIR}/codec/processing/src/adaptivequantization/AdaptiveQuantization.cpp"
    "${OPENH264_DIR}/codec/processing/src/backgrounddetection/BackgroundDetection.cpp"
    "${OPENH264_DIR}/codec/processing/src/common/memory.cpp"
    "${OPENH264_DIR}/codec/processing/src/common/WelsFrameWork.cpp"
    "${OPENH264_DIR}/codec/processing/src/common/WelsFrameWorkEx.cpp"
    "${OPENH264_DIR}/codec/processing/src/complexityanalysis/ComplexityAnalysis.cpp"
    "${OPENH264_DIR}/codec/processing/src/denoise/denoise.cpp"
    "${OPENH264_DIR}/codec/processing/src/denoise/denoise_filter.cpp"
    "${OPENH264_DIR}/codec/processing/src/downsample/downsample.cpp"
    "${OPENH264_DIR}/codec/processing/src/downsample/downsamplefuncs.cpp"
    "${OPENH264_DIR}/codec/processing/src/imagerotate/imagerotate.cpp"
    "${OPENH264_DIR}/codec/processing/src/imagerotate/imagerotatefuncs.cpp"
    "${OPENH264_DIR}/codec/processing/src/scenechangedetection/SceneChangeDetection.cpp"
    "${OPENH264_DIR}/codec/processing/src/scrolldetection/ScrollDetection.cpp"
    "${OPENH264_DIR}/codec/processing/src/scrolldetection/ScrollDetectionFuncs.cpp"
    "${OPENH264_DIR}/codec/processing/src/vaacalc/vaacalcfuncs.cpp"
    "${OPENH264_DIR}/codec/processing/src/vaacalc/vaacalculation.cpp"
)

set(OPENH264_PROC_INC_DIRS
    "${OPENH264_DIR}/codec/processing/interface"
    "${OPENH264_DIR}/codec/processing/src/common"
    "${OPENH264_DIR}/codec/processing/src/adaptivequantization"
    "${OPENH264_DIR}/codec/processing/src/downsample"
    "${OPENH264_DIR}/codec/processing/src/scrolldetection"
    "${OPENH264_DIR}/codec/processing/src/vaacalc"
)

add_library(openh264_common STATIC ${OPENH264_COMMON_SRCS})
target_include_directories(openh264_common PUBLIC
    "${OPENH264_DIR}/codec/api/wels"
    "${OPENH264_DIR}/codec/common/inc"
)
if(UNIX)
    target_link_libraries(openh264_common PUBLIC Threads::Threads m)
endif()

add_library(openh264_processing STATIC ${OPENH264_PROC_SRCS})
target_include_directories(openh264_processing PRIVATE
    "${OPENH264_DIR}/codec/api/wels"
    "${OPENH264_DIR}/codec/common/inc"
    ${OPENH264_PROC_INC_DIRS}
)
target_link_libraries(openh264_processing PUBLIC openh264_common)

add_library(openh264_dec STATIC
    ${OPENH264_DEC_CORE_SRCS}
    "${OPENH264_DIR}/codec/decoder/plus/src/welsDecoderExt.cpp"
)
target_include_directories(openh264_dec PUBLIC
    "${OPENH264_DIR}/codec/api/wels"
    "${OPENH264_DIR}/codec/common/inc"
    "${OPENH264_DIR}/codec/decoder/core/inc"
    "${OPENH264_DIR}/codec/decoder/plus/inc"
)
target_link_libraries(openh264_dec PUBLIC openh264_common)

add_library(openh264_enc STATIC
    ${OPENH264_ENC_CORE_SRCS}
    "${OPENH264_DIR}/codec/encoder/plus/src/welsEncoderExt.cpp"
)
target_include_directories(openh264_enc
    PUBLIC "${OPENH264_DIR}/codec/api/wels"
    PRIVATE
        "${OPENH264_DIR}/codec/common/inc"
        "${OPENH264_DIR}/codec/encoder/core/inc"
        "${OPENH264_DIR}/codec/encoder/plus/inc"
        ${OPENH264_PROC_INC_DIRS}
)
target_link_libraries(openh264_enc PUBLIC openh264_common openh264_processing)

foreach(_oh_tgt IN ITEMS openh264_common openh264_processing openh264_dec openh264_enc)
    if(MSVC)
        target_compile_options(${_oh_tgt} PRIVATE /W0 /O2 /EHsc)
    else()
        target_compile_options(${_oh_tgt} PRIVATE -w -O3)
    endif()
endforeach()

# Kvazaar HEVC Encoder (BSD-3-Clause, STATIC)
set(KVZ_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kvazaar-src")
file(GLOB KVZ_BASE_SRCS "${KVZ_SRC_DIR}/src/*.c")
list(REMOVE_ITEM KVZ_BASE_SRCS
    "${KVZ_SRC_DIR}/src/encmain.c"
    "${KVZ_SRC_DIR}/src/cli.c"
    "${KVZ_SRC_DIR}/src/yuv_io.c"
)
file(GLOB_RECURSE KVZ_STRAT_SRCS "${KVZ_SRC_DIR}/src/strategies/*.c")
file(GLOB KVZ_AVX2_SRCS "${KVZ_SRC_DIR}/src/strategies/avx2/*.c")
file(GLOB KVZ_SSE41_SRCS "${KVZ_SRC_DIR}/src/strategies/sse41/*.c")

set(KVZ_EXTRA_SRCS "${KVZ_SRC_DIR}/src/extras/libmd5.c")
if(MSVC)
    list(APPEND KVZ_EXTRA_SRCS
        "${KVZ_SRC_DIR}/src/extras/getopt.c"
        "${KVZ_SRC_DIR}/src/threadwrapper/src/pthread.cpp"
        "${KVZ_SRC_DIR}/src/threadwrapper/src/semaphore.cpp"
    )
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    if(MSVC)
        set_source_files_properties(${KVZ_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(${KVZ_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "-mavx2;-mbmi;-mpopcnt;-mlzcnt;-mbmi2")
        set_source_files_properties(${KVZ_SSE41_SRCS} PROPERTIES COMPILE_OPTIONS "-msse4.1")
    endif()
endif()

add_library(kvazaar_enc STATIC
    ${KVZ_BASE_SRCS}
    ${KVZ_STRAT_SRCS}
    ${KVZ_EXTRA_SRCS}
)
target_include_directories(kvazaar_enc
    PUBLIC "${KVZ_SRC_DIR}/src"
    PRIVATE
        "${KVZ_SRC_DIR}/src/extras"
        "${KVZ_SRC_DIR}/src/strategies"
)
target_compile_definitions(kvazaar_enc
    PUBLIC KVZ_STATIC_LIB
    PRIVATE NDEBUG $<$<BOOL:${MSVC}>:_CRT_SECURE_NO_WARNINGS> $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN>
)
if(MSVC)
    target_include_directories(kvazaar_enc PRIVATE "${KVZ_SRC_DIR}/src/threadwrapper/include")
    target_compile_definitions(kvazaar_enc PRIVATE _WIN32 WIN32 WIN64)
    target_compile_options(kvazaar_enc PRIVATE "$<$<COMPILE_LANGUAGE:C>:/W0;/O2>" "$<$<COMPILE_LANGUAGE:CXX>:/W0;/O2;/EHsc>")
else()
    target_compile_options(kvazaar_enc PRIVATE -w -O3)
    target_link_libraries(kvazaar_enc PUBLIC Threads::Threads $<$<NOT:$<PLATFORM_ID:Windows>>:m>)
endif()

# OpenHEVC HEVC Decoder (LGPL-2.1, SHARED .dll/.so — exports only libOpenHevc* C API)
set(OPENHEVC_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/openhevc-src")
set(OPENHEVC_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/openhevc_gen")
file(MAKE_DIRECTORY "${OPENHEVC_GEN_DIR}")

set(USE_YASM 0)
set(USE_SSE2 1)
set(USE_SSE3 1)
set(USE_SSSE3 1)
set(USE_SSE4_1 1)
set(USE_SSE4_2 1)
set(USE_AVX 0)
set(USE_AVX2 0)
set(USE_FMA4 0)
if(WIN32)
    set(PTHREADS_FOUND 0)
    set(GMTIME_R_FOUND 0)
    set(FCNTL_H_FOUND 0)
    set(GETPROCESSAFFINITYMASK_FOUND 1)
    set(GETTIMEOFDAY_FOUND 0)
    set(LOCALTIME_R_FOUND 0)
    set(SCHED_GETAFFINITY_FOUND 0)
    set(STRERROR_R_FOUND 0)
    set(SYSCONF_FOUND 0)
    set(UNISTD_H_FOUND 0)
    set(USLEEP_FOUND 0)
    set(WINDOWS_H_FOUND 1)
else()
    set(PTHREADS_FOUND 1)
    set(GMTIME_R_FOUND 1)
    set(FCNTL_H_FOUND 1)
    set(GETPROCESSAFFINITYMASK_FOUND 0)
    set(GETTIMEOFDAY_FOUND 1)
    set(LOCALTIME_R_FOUND 1)
    set(SCHED_GETAFFINITY_FOUND 1)
    set(STRERROR_R_FOUND 1)
    set(SYSCONF_FOUND 1)
    set(UNISTD_H_FOUND 1)
    set(USLEEP_FOUND 1)
    set(WINDOWS_H_FOUND 0)
endif()
configure_file("${OPENHEVC_SRC_DIR}/platform/x86/config.h.in" "${OPENHEVC_GEN_DIR}/config.h" @ONLY)

set(OPENHEVC_SSE4_SRCS
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevc_idct_sse.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevc_il_pred_sse.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevc_mc_sse.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevc_sao_sse.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevc_intra_pred_sse.c"
)
if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set_source_files_properties(${OPENHEVC_SSE4_SRCS} PROPERTIES COMPILE_OPTIONS "-msse4.1")
endif()

add_library(openhevc_dec SHARED
    "${OPENHEVC_SRC_DIR}/gpac/modules/openhevc_dec/openHevcWrapper.c"
    "${OPENHEVC_SRC_DIR}/libavutil/avstring.c"
    "${OPENHEVC_SRC_DIR}/libavutil/atomic.c"
    "${OPENHEVC_SRC_DIR}/libavutil/base64.c"
    "${OPENHEVC_SRC_DIR}/libavutil/bprint.c"
    "${OPENHEVC_SRC_DIR}/libavutil/buffer.c"
    "${OPENHEVC_SRC_DIR}/libavutil/channel_layout.c"
    "${OPENHEVC_SRC_DIR}/libavutil/cpu.c"
    "${OPENHEVC_SRC_DIR}/libavutil/crc.c"
    "${OPENHEVC_SRC_DIR}/libavutil/des.c"
    "${OPENHEVC_SRC_DIR}/libavutil/dict.c"
    "${OPENHEVC_SRC_DIR}/libavutil/display.c"
    "${OPENHEVC_SRC_DIR}/libavutil/error.c"
    "${OPENHEVC_SRC_DIR}/libavutil/eval.c"
    "${OPENHEVC_SRC_DIR}/libavutil/file_open.c"
    "${OPENHEVC_SRC_DIR}/libavutil/frame.c"
    "${OPENHEVC_SRC_DIR}/libavutil/imgutils.c"
    "${OPENHEVC_SRC_DIR}/libavutil/intmath.c"
    "${OPENHEVC_SRC_DIR}/libavutil/log.c"
    "${OPENHEVC_SRC_DIR}/libavutil/log2_tab.c"
    "${OPENHEVC_SRC_DIR}/libavutil/mathematics.c"
    "${OPENHEVC_SRC_DIR}/libavutil/md5.c"
    "${OPENHEVC_SRC_DIR}/libavutil/mem.c"
    "${OPENHEVC_SRC_DIR}/libavutil/opt.c"
    "${OPENHEVC_SRC_DIR}/libavutil/parseutils.c"
    "${OPENHEVC_SRC_DIR}/libavutil/pixdesc.c"
    "${OPENHEVC_SRC_DIR}/libavutil/rational.c"
    "${OPENHEVC_SRC_DIR}/libavutil/random_seed.c"
    "${OPENHEVC_SRC_DIR}/libavutil/rc4.c"
    "${OPENHEVC_SRC_DIR}/libavutil/samplefmt.c"
    "${OPENHEVC_SRC_DIR}/libavutil/sha.c"
    "${OPENHEVC_SRC_DIR}/libavutil/stereo3d.c"
    "${OPENHEVC_SRC_DIR}/libavutil/time.c"
    "${OPENHEVC_SRC_DIR}/libavutil/timecode.c"
    "${OPENHEVC_SRC_DIR}/libavutil/utils.c"
    "${OPENHEVC_SRC_DIR}/libavutil/x86/cpu.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/allcodecs.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/avpacket.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/avpicture.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/bitstream.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/bitstream_filter.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/bswapdsp.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/cabac.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/codec_desc.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/golomb.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_cabac.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_filter.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_mvs.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_parser.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_ps.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_refs.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevc_sei.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevcdsp.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/hevcpred.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/imgconvert.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/mathtables.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/me_cmp.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/options.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/parser.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/pthread.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/pthread_frame.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/pthread_slice.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/raw.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/simple_idct.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/utils.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/videodsp.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/constants.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevcdsp_init.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/hevcpred_init.c"
    "${OPENHEVC_SRC_DIR}/libavcodec/x86/videodsp_init.c"
    ${OPENHEVC_SSE4_SRCS}
    $<$<PLATFORM_ID:Windows>:${OPENHEVC_SRC_DIR}/compat/strtod.c>
    $<$<PLATFORM_ID:Windows>:${OPENHEVC_SRC_DIR}/compat/msvcrt/snprintf.c>
)
set_target_properties(openhevc_dec PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
    C_VISIBILITY_PRESET hidden
)
target_include_directories(openhevc_dec
    PUBLIC  "${OPENHEVC_SRC_DIR}/gpac/modules/openhevc_dec"
    PRIVATE "${OPENHEVC_GEN_DIR}" "${OPENHEVC_SRC_DIR}" "${OPENHEVC_SRC_DIR}/platform/x86"
)
target_compile_definitions(openhevc_dec PRIVATE
    OPENHEVC_BUILDING_DLL
    HAVE_AV_CONFIG_H
    PIC
    $<$<PLATFORM_ID:Windows>:WIN32 _CRT_SECURE_NO_WARNINGS inline=__inline restrict=__restrict>
    $<$<NOT:$<PLATFORM_ID:Windows>>:_GNU_SOURCE>
)
target_link_libraries(openhevc_dec PRIVATE Threads::Threads $<$<NOT:$<PLATFORM_ID:Windows>>:m>)
if(MSVC)
    target_compile_options(openhevc_dec PRIVATE /W0 /O2)
else()
    target_compile_options(openhevc_dec PRIVATE -w -O3 -fno-tree-vectorize)
    if(NOT APPLE)
        target_link_options(openhevc_dec PRIVATE "-Wl,-Bsymbolic")
    endif()
endif()

# dav1d AV1 Decoder (BSD-2-Clause, STATIC)
set(DAV1D_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/dav1d-src")
set(DAV1D_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/dav1d_gen")
file(MAKE_DIRECTORY "${DAV1D_GEN_DIR}")
file(WRITE "${DAV1D_GEN_DIR}/vcs_version.h" "#define DAV1D_VERSION \"1.5.5\"\n")

if(WIN32)
    set(_DAV1D_OS_CONFIG
"#define _WIN32_WINNT 0x0601
#define _CRT_DECLARE_NONSTDC_NAMES 1
#define fseeko _fseeki64
#define ftello _ftelli64
#define HAVE_CLOCK_GETTIME 0
#define HAVE_POSIX_MEMALIGN 0
#define HAVE_DLSYM 0
#define HAVE_UNISTD_H 0
#define HAVE_IO_H 1")
else()
    set(_DAV1D_OS_CONFIG
"#define HAVE_CLOCK_GETTIME 1
#define HAVE_POSIX_MEMALIGN 1
#define HAVE_DLSYM 1
#define HAVE_UNISTD_H 1
#define HAVE_IO_H 0")
endif()

file(WRITE "${DAV1D_GEN_DIR}/config.h"
"#ifndef DAV1D_CONFIG_H
#define DAV1D_CONFIG_H
#define CONFIG_8BPC 1
#define CONFIG_16BPC 1
#define HAVE_ASM 0
#define CONFIG_ASM_DEBUG 0
#define TRIM_DSP_FUNCTIONS 0
#define CONFIG_LOG 0
${_DAV1D_OS_CONFIG}
#define HAVE_SIGACTION 0
#define HAVE_MEMALIGN 0
#define HAVE_ALIGNED_ALLOC 0
#define HAVE_SYS_TYPES_H 1
#define HAVE_PTHREAD_NP_H 0
#define HAVE_GETAUXVAL 0
#define HAVE_ELF_AUX_INFO 0
#define HAVE_PTHREAD_GETAFFINITY_NP 0
#define HAVE_PTHREAD_SETAFFINITY_NP 0
#define HAVE_PTHREAD_SETNAME_NP 0
#define HAVE_PTHREAD_SET_NAME_NP 0
#define HAVE_C11_GENERIC 1
#define ENDIANNESS_BIG 0
#define HAVE_AS_FUNC 0
#define HAVE_AS_ARCH_DIRECTIVE 0
#define ARCH_AARCH64 0
#define ARCH_ARM 0
#define ARCH_X86 1
#define ARCH_X86_64 1
#define ARCH_X86_32 0
#define ARCH_PPC64LE 0
#define ARCH_RISCV 0
#define ARCH_RV32 0
#define ARCH_RV64 0
#define ARCH_LOONGARCH 0
#define ARCH_LOONGARCH32 0
#define ARCH_LOONGARCH64 0
#endif
")

set(DAV1D_INC_DIRS
    "${DAV1D_GEN_DIR}"
    "${DAV1D_SRC_DIR}"
    "${DAV1D_SRC_DIR}/include"
    "${DAV1D_SRC_DIR}/include/dav1d"
)
if(MSVC)
    list(APPEND DAV1D_INC_DIRS "${DAV1D_SRC_DIR}/include/compat/msvc")
endif()

set(DAV1D_TMPL_SRCS
    "${DAV1D_SRC_DIR}/src/cdef_apply_tmpl.c"
    "${DAV1D_SRC_DIR}/src/cdef_tmpl.c"
    "${DAV1D_SRC_DIR}/src/fg_apply_tmpl.c"
    "${DAV1D_SRC_DIR}/src/filmgrain_tmpl.c"
    "${DAV1D_SRC_DIR}/src/ipred_prepare_tmpl.c"
    "${DAV1D_SRC_DIR}/src/ipred_tmpl.c"
    "${DAV1D_SRC_DIR}/src/itx_tmpl.c"
    "${DAV1D_SRC_DIR}/src/lf_apply_tmpl.c"
    "${DAV1D_SRC_DIR}/src/loopfilter_tmpl.c"
    "${DAV1D_SRC_DIR}/src/looprestoration_tmpl.c"
    "${DAV1D_SRC_DIR}/src/lr_apply_tmpl.c"
    "${DAV1D_SRC_DIR}/src/mc_tmpl.c"
    "${DAV1D_SRC_DIR}/src/recon_tmpl.c"
)

add_library(dav1d_bitdepth_8 OBJECT ${DAV1D_TMPL_SRCS})
target_include_directories(dav1d_bitdepth_8 PRIVATE ${DAV1D_INC_DIRS})
target_compile_definitions(dav1d_bitdepth_8 PRIVATE BITDEPTH=8 $<$<BOOL:${MSVC}>:_CRT_SECURE_NO_WARNINGS> $<$<NOT:$<BOOL:${WIN32}>>:_GNU_SOURCE>)

add_library(dav1d_bitdepth_16 OBJECT ${DAV1D_TMPL_SRCS})
target_include_directories(dav1d_bitdepth_16 PRIVATE ${DAV1D_INC_DIRS})
target_compile_definitions(dav1d_bitdepth_16 PRIVATE BITDEPTH=16 $<$<BOOL:${MSVC}>:_CRT_SECURE_NO_WARNINGS> $<$<NOT:$<BOOL:${WIN32}>>:_GNU_SOURCE>)

add_library(dav1d_dec STATIC
    "${DAV1D_SRC_DIR}/src/cdf.c"
    "${DAV1D_SRC_DIR}/src/cpu.c"
    "${DAV1D_SRC_DIR}/src/ctx.c"
    "${DAV1D_SRC_DIR}/src/data.c"
    "${DAV1D_SRC_DIR}/src/decode.c"
    "${DAV1D_SRC_DIR}/src/dequant_tables.c"
    "${DAV1D_SRC_DIR}/src/getbits.c"
    "${DAV1D_SRC_DIR}/src/intra_edge.c"
    "${DAV1D_SRC_DIR}/src/itx_1d.c"
    "${DAV1D_SRC_DIR}/src/lf_mask.c"
    "${DAV1D_SRC_DIR}/src/lib.c"
    "${DAV1D_SRC_DIR}/src/log.c"
    "${DAV1D_SRC_DIR}/src/mem.c"
    "${DAV1D_SRC_DIR}/src/msac.c"
    "${DAV1D_SRC_DIR}/src/obu.c"
    "${DAV1D_SRC_DIR}/src/pal.c"
    "${DAV1D_SRC_DIR}/src/picture.c"
    "${DAV1D_SRC_DIR}/src/qm.c"
    "${DAV1D_SRC_DIR}/src/ref.c"
    "${DAV1D_SRC_DIR}/src/refmvs.c"
    "${DAV1D_SRC_DIR}/src/scan.c"
    "${DAV1D_SRC_DIR}/src/tables.c"
    "${DAV1D_SRC_DIR}/src/thread_task.c"
    "${DAV1D_SRC_DIR}/src/warpmv.c"
    "${DAV1D_SRC_DIR}/src/wedge.c"
    $<$<PLATFORM_ID:Windows>:${DAV1D_SRC_DIR}/src/win32/thread.c>
    $<TARGET_OBJECTS:dav1d_bitdepth_8>
    $<TARGET_OBJECTS:dav1d_bitdepth_16>
)
target_include_directories(dav1d_dec
    PUBLIC "${DAV1D_SRC_DIR}/include"
    PRIVATE ${DAV1D_INC_DIRS}
)
target_compile_definitions(dav1d_dec PRIVATE $<$<BOOL:${MSVC}>:_CRT_SECURE_NO_WARNINGS> $<$<NOT:$<BOOL:${WIN32}>>:_GNU_SOURCE>)
if(NOT WIN32)
    target_link_libraries(dav1d_dec PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

# SVT-AV1 Encoder v4.3.1 (BSD-3-Clause Clear + AOM Patent License 1.0, STATIC, optional for self-contained AV1 test corpus synthesis)
set(SVT_AV1_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/SVT-AV1-src")
set(HCDT_WITH_SVT_AV1 OFF)
if(EXISTS "${SVT_AV1_SRC_DIR}/CMakeLists.txt")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build SVT-AV1 statically" FORCE)
    set(BUILD_APPS OFF CACHE BOOL "Disable SVT-AV1 CLI apps" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "Disable SVT-AV1 unit tests" FORCE)
    set(LOG_QUIET OFF CACHE BOOL "Keep SVT-AV1 default log macros for MSVC C preprocessor compatibility" FORCE)
    set(EXCLUDE_HASH ON CACHE BOOL "Reproducible SVT-AV1 version header without git" FORCE)
    find_program(_SVT_NASM_EXE NAMES nasm yasm)
    if(NOT _SVT_NASM_EXE)
        set(COMPILE_C_ONLY ON CACHE BOOL "Compile SVT-AV1 pure C when NASM/YASM is absent" FORCE)
        set(ENABLE_AVX512 OFF CACHE BOOL "Disable AVX512 ASM when NASM/YASM is absent" FORCE)
    endif()
    add_subdirectory("${SVT_AV1_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/svt_av1_build" EXCLUDE_FROM_ALL)
    if(MSVC)
        target_compile_options(SvtAv1Enc PRIVATE /W0)
    else()
        target_compile_options(SvtAv1Enc PRIVATE -w)
    endif()
    set(HCDT_WITH_SVT_AV1 ON)
endif()

# ------------------------------------------------------------------------------
# 3. FFmpeg (libavformat / libavcodec / libavutil) for Container & BSF Demuxing
# ------------------------------------------------------------------------------
set(_FFMPEG_ROOT_DEFAULT "")
if(DEFINED ENV{FFMPEG_ROOT} AND NOT "$ENV{FFMPEG_ROOT}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{FFMPEG_ROOT}" _FFMPEG_ROOT_DEFAULT)
endif()
set(FFMPEG_ROOT "${_FFMPEG_ROOT_DEFAULT}" CACHE PATH "Path to FFmpeg development root (include/ and lib/)")

set(_FFMPEG_INC_HINTS "")
set(_FFMPEG_LIB_HINTS "")
if(NOT "${FFMPEG_ROOT}" STREQUAL "")
    list(APPEND _FFMPEG_INC_HINTS "${FFMPEG_ROOT}/include")
    list(APPEND _FFMPEG_LIB_HINTS "${FFMPEG_ROOT}/lib" "${FFMPEG_ROOT}/lib64")
endif()

if(NOT WIN32 AND "${FFMPEG_ROOT}" STREQUAL "")
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(PC_FFMPEG QUIET libavformat libavcodec libavutil)
        if(PC_FFMPEG_FOUND)
            list(APPEND _FFMPEG_INC_HINTS ${PC_FFMPEG_INCLUDE_DIRS})
            list(APPEND _FFMPEG_LIB_HINTS ${PC_FFMPEG_LIBRARY_DIRS})
        endif()
    endif()
endif()

find_path(FFMPEG_INCLUDE_DIR NAMES libavcodec/avcodec.h HINTS ${_FFMPEG_INC_HINTS} REQUIRED)
find_library(AVFORMAT_LIB NAMES avformat HINTS ${_FFMPEG_LIB_HINTS} REQUIRED)
find_library(AVCODEC_LIB  NAMES avcodec  HINTS ${_FFMPEG_LIB_HINTS} REQUIRED)
find_library(AVUTIL_LIB   NAMES avutil   HINTS ${_FFMPEG_LIB_HINTS} REQUIRED)

# ------------------------------------------------------------------------------
# 4. hcdt-vp9 Core + CUDA 11.8+ Library & CLI Executable
# ------------------------------------------------------------------------------
set(HCDT_SOURCES
    src/core/gpu_manager.cpp
    src/core/bilinear_circuit.cpp
    src/frontend/h264_frontend.cpp
    src/frontend/hevc_frontend.cpp
    src/frontend/av1_frontend.cpp
    src/frontend/vp9_frontend.cpp
    src/frontend/vp8_frontend.cpp
    src/cuda/h264_invariants.cu
    src/cuda/vp9_oracle_rdo.cu
    src/cuda/flip_graph_eval.cu
    src/cuda/vp9_gpu_encoder.cu
    src/discovery/libvpx_cf_probe.c
    src/discovery/corpus_builder.cpp
    src/discovery/flip_graph_search.cpp
    src/vp9/quant_segment_dp.cpp
    src/vp9/gop_altref_scheduler.cpp
    src/vp9/vp9_bitstream_writer.cpp
    src/vp9/libvpx_guided_encoder.cpp
    src/vp9/transcoder.cpp
    tests/selftest.cpp
    src/main.cpp
)

add_executable(hcdt-vp9 ${HCDT_SOURCES})

target_compile_definitions(hcdt-vp9 PRIVATE
    $<$<PLATFORM_ID:Windows>:NOMINMAX>
    $<$<BOOL:${MSVC}>:_CRT_SECURE_NO_WARNINGS>
)
if(MSVC)
    target_compile_options(hcdt-vp9 PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W3>")
else()
    target_compile_options(hcdt-vp9 PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall>")
endif()

target_include_directories(hcdt-vp9 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${DAV1D_SRC_DIR}/include"
    "${VPX_GEN_DIR}"
    "${VPX_SRC_DIR}"
)
target_include_directories(hcdt-vp9 SYSTEM AFTER PRIVATE
    "${FFMPEG_INCLUDE_DIR}"
)

target_link_libraries(hcdt-vp9 PRIVATE
    vpx_vp9_spec
    openh264_enc
    openh264_dec
    kvazaar_enc
    openhevc_dec
    dav1d_dec
    CUDA::cudart
    Threads::Threads
    "${AVFORMAT_LIB}"
    "${AVCODEC_LIB}"
    "${AVUTIL_LIB}"
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(hcdt-vp9 PRIVATE OpenMP::OpenMP_CXX)
endif()

if(HCDT_WITH_SVT_AV1)
    target_compile_definitions(hcdt-vp9 PRIVATE HCDT_HAS_SVT_AV1=1)
    target_link_libraries(hcdt-vp9 PRIVATE SvtAv1Enc)
endif()

if(MSVC)
    target_link_options(hcdt-vp9 PRIVATE "/STACK:16777216")
endif()

if(WIN32)
    add_custom_command(TARGET hcdt-vp9 POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:openhevc_dec>
            $<TARGET_FILE_DIR:hcdt-vp9>
    )
endif()

set_target_properties(hcdt-vp9 PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
