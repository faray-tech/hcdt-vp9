#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace hcdt {
namespace cuda_dsp {

// ============================================================================
// Normative VP9 14-bit Transform Trigonometry Constants (libvpx txfm_common.h)
// ============================================================================
constexpr int kDctConstBits = 14;
constexpr int32_t cospi_1_64  = 16364;
constexpr int32_t cospi_2_64  = 16305;
constexpr int32_t cospi_3_64  = 16207;
constexpr int32_t cospi_4_64  = 16069;
constexpr int32_t cospi_5_64  = 15893;
constexpr int32_t cospi_6_64  = 15679;
constexpr int32_t cospi_7_64  = 15426;
constexpr int32_t cospi_8_64  = 15137;
constexpr int32_t cospi_9_64  = 14811;
constexpr int32_t cospi_10_64 = 14449;
constexpr int32_t cospi_11_64 = 14053;
constexpr int32_t cospi_12_64 = 13623;
constexpr int32_t cospi_13_64 = 13160;
constexpr int32_t cospi_14_64 = 12665;
constexpr int32_t cospi_15_64 = 12140;
constexpr int32_t cospi_16_64 = 11585;
constexpr int32_t cospi_17_64 = 11003;
constexpr int32_t cospi_18_64 = 10394;
constexpr int32_t cospi_19_64 = 9760;
constexpr int32_t cospi_20_64 = 9102;
constexpr int32_t cospi_21_64 = 8423;
constexpr int32_t cospi_22_64 = 7723;
constexpr int32_t cospi_23_64 = 7005;
constexpr int32_t cospi_24_64 = 6270;
constexpr int32_t cospi_25_64 = 5520;
constexpr int32_t cospi_26_64 = 4756;
constexpr int32_t cospi_27_64 = 3981;
constexpr int32_t cospi_28_64 = 3196;
constexpr int32_t cospi_29_64 = 2404;
constexpr int32_t cospi_30_64 = 1606;
constexpr int32_t cospi_31_64 = 804;

constexpr int32_t sinpi_1_9 = 5283;
constexpr int32_t sinpi_2_9 = 9929;
constexpr int32_t sinpi_3_9 = 13377;
constexpr int32_t sinpi_4_9 = 15212;

// VP9 Enums for Device Kernels (matching libvpx vp9_enums.h)
enum Vp9TxSize : uint8_t {
    VP9_TX_4X4   = 0,
    VP9_TX_8X8   = 1,
    VP9_TX_16X16 = 2,
    VP9_TX_32X32 = 3
};

enum Vp9TxType : uint8_t {
    VP9_DCT_DCT   = 0,
    VP9_ADST_DCT  = 1,
    VP9_DCT_ADST  = 2,
    VP9_ADST_ADST = 3
};

enum Vp9PredMode : uint8_t {
    VP9_DC_PRED      = 0,
    VP9_V_PRED       = 1,
    VP9_H_PRED       = 2,
    VP9_D45_PRED     = 3,
    VP9_D135_PRED    = 4,
    VP9_D117_PRED    = 5,
    VP9_D153_PRED    = 6,
    VP9_D207_PRED    = 7,
    VP9_D63_PRED     = 8,
    VP9_TM_PRED      = 9,
    VP9_NEARESTMV    = 10,
    VP9_NEARMV       = 11,
    VP9_ZEROMV       = 12,
    VP9_NEWMV        = 13
};

enum Vp9BlockSize : uint8_t {
    VP9_BLOCK_4X4   = 0,
    VP9_BLOCK_4X8   = 1,
    VP9_BLOCK_8X4   = 2,
    VP9_BLOCK_8X8   = 3,
    VP9_BLOCK_8X16  = 4,
    VP9_BLOCK_16X8  = 5,
    VP9_BLOCK_16X16 = 6,
    VP9_BLOCK_16X32 = 7,
    VP9_BLOCK_32X16 = 8,
    VP9_BLOCK_32X32 = 9,
    VP9_BLOCK_32X64 = 10,
    VP9_BLOCK_64X32 = 11,
    VP9_BLOCK_64X64 = 12
};

__host__ __device__ __forceinline__ int32_t round_power_of_two(int32_t val, int n) {
    return (val + (1 << (n - 1))) >> n;
}

__host__ __device__ __forceinline__ int32_t dct_const_round_shift_dev(int32_t val) {
    return (val + (1 << (kDctConstBits - 1))) >> kDctConstBits;
}

__host__ __device__ __forceinline__ uint8_t clip_pixel_dev(int32_t val) {
    return val > 255 ? 255 : (val < 0 ? 0 : static_cast<uint8_t>(val));
}

__host__ __device__ __forceinline__ uint8_t clip_pixel_add_dev(uint8_t dest, int32_t trans) {
    return clip_pixel_dev(static_cast<int32_t>(dest) + trans);
}

__host__ __device__ __forceinline__ int clamp_int_dev(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ constexpr uint8_t kIntraModeToTxTypeDev[10] = {
    VP9_DCT_DCT,   // DC_PRED
    VP9_ADST_DCT,  // V_PRED
    VP9_DCT_ADST,  // H_PRED
    VP9_DCT_DCT,   // D45_PRED
    VP9_ADST_ADST, // D135_PRED
    VP9_ADST_DCT,  // D117_PRED
    VP9_DCT_ADST,  // D153_PRED
    VP9_DCT_ADST,  // D207_PRED
    VP9_ADST_DCT,  // D63_PRED
    VP9_ADST_ADST  // TM_PRED
};

// Normative VP9 8-bit Quantizer Lookup Tables (vp9_quant_common.c)
__device__ constexpr int16_t kVp9DcQlookup[256] = {
    4,    8,    8,    9,    10,  11,  12,  12,  13,  14,  15,   16,   17,   18,
    19,   19,   20,   21,   22,  23,  24,  25,  26,  26,  27,   28,   29,   30,
    31,   32,   32,   33,   34,  35,  36,  37,  38,  38,  39,   40,   41,   42,
    43,   43,   44,   45,   46,  47,  48,  48,  49,  50,  51,   52,   53,   53,
    54,   55,   56,   57,   57,  58,  59,  60,  61,  62,  62,   63,   64,   65,
    66,   66,   67,   68,   69,  70,  70,  71,  72,  73,  74,   74,   75,   76,
    77,   78,   78,   79,   80,  81,  81,  82,  83,  84,  85,   85,   87,   88,
    90,   92,   93,   95,   96,  98,  99,  101, 102, 104, 105,  107,  108,  110,
    111,  113,  114,  116,  117, 118, 120, 121, 123, 125, 127,  129,  131,  134,
    136,  138,  140,  142,  144,  146,  148, 150, 152, 154, 156,  158,  161,  164,
    166,  169,  172,  174,  177, 180, 182, 185, 187, 190, 192,  195,  199,  202,
    205,  208,  211,  214,  217, 220, 223, 226, 230, 233, 237,  240,  243,  247,
    250,  253,  257,  261,  265, 269, 272, 276, 280, 284, 288,  292,  296,  300,
    304,  309,  313,  317,  322, 326, 330, 335, 340, 344, 349,  354,  359,  364,
    369,  374,  379,  384,  389, 395, 400, 406, 411, 417, 423,  429,  435,  441,
    447,  454,  461,  467,  475, 482, 489, 497, 505, 513, 522,  530,  539,  549,
    559,  569,  579,  590,  602, 614, 626, 640, 654, 668, 684,  700,  717,  736,
    755,  775,  796,  819,  843, 869, 896, 925, 955, 988, 1022, 1058, 1098, 1139,
    1184, 1232, 1282, 1336
};

__device__ constexpr int16_t kVp9AcQlookup[256] = {
    4,    8,    9,    10,   11,   12,   13,   14,   15,   16,   17,   18,   19,
    20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,   31,   32,
    33,   34,   35,   36,   37,   38,   39,   40,   41,   42,   43,   44,   45,
    46,   47,   48,   49,   50,   51,   52,   53,   54,   55,   56,   57,   58,
    59,   60,   61,   62,   63,   64,   65,   66,   67,   68,   69,   70,   71,
    72,   73,   74,   75,   76,   77,   78,   79,   80,   81,   82,   83,   84,
    85,   86,   87,   88,   89,   90,   91,   92,   93,   94,   95,   96,   97,
    98,   99,   100,  101,  102,  104,  106,  108,  110,  112,  114,  116,  118,
    120,  122,  124,  126,  128,  130,  132,  134,  136,  138,  140,  142,  144,
    146,  148,  150,  152,  155,  158,  161,  164,  167,  170,  173,  176,  179,
    182,  185,  188,  191,  194,  197,  200,  203,  207,  211,  215,  219,  223,
    227,  231,  235,  239,  243,  247,  251,  255,  260,  265,  270,  275,  280,
    285,  290,  295,  300,  305,  311,  317,  323,  329,  335,  341,  347,  353,
    359,  366,  373,  380,  387,  394,  401,  408,  416,  424,  432,  440,  448,
    456,  465,  474,  483,  492,  501,  510,  520,  530,  540,  550,  560,  571,
    582,  593,  604,  615,  627,  639,  651,  663,  676,  689,  702,  715,  729,
    743,  757,  771,  786,  801,  816,  832,  848,  864,  881,  898,  915,  933,
    951,  969,  988,  1007, 1026, 1046, 1066, 1087, 1108, 1129, 1151, 1173, 1196,
    1219, 1243, 1267, 1292, 1317, 1343, 1369, 1396, 1423, 1451, 1479, 1508, 1537,
    1567, 1597, 1628, 1660, 1692, 1725, 1759, 1793, 1828
};

// Normative VP9 8-Tap Subpixel Interpolation Kernels: [filter 0..3][phase 0..15][tap 0..7]
//   0 = EIGHTTAP (Regular), 1 = EIGHTTAP_SMOOTH, 2 = EIGHTTAP_SHARP, 3 = BILINEAR
__device__ constexpr int16_t kVp9InterpKernels[4][16][8] = {
    // 0: EIGHTTAP
    {
        {  0, 0,   0, 128,   0,   0, 0,  0 }, {  0, 1,  -5, 126,   8,  -3, 1,  0 },
        { -1, 3, -10, 122,  18,  -6, 2,  0 }, { -1, 4, -13, 118,  27,  -9, 3, -1 },
        { -1, 4, -16, 112,  37, -11, 4, -1 }, { -1, 5, -18, 105,  48, -14, 4, -1 },
        { -1, 5, -19,  97,  58, -16, 5, -1 }, { -1, 6, -19,  88,  68, -18, 5, -1 },
        { -1, 6, -19,  78,  78, -19, 6, -1 }, { -1, 5, -18,  68,  88, -19, 6, -1 },
        { -1, 5, -16,  58,  97, -19, 5, -1 }, { -1, 4, -14,  48, 105, -18, 5, -1 },
        { -1, 4, -11,  37, 112, -16, 4, -1 }, { -1, 3,  -9,  27, 118, -13, 4, -1 },
        {  0, 2,  -6,  18, 122, -10, 3, -1 }, {  0, 1,  -3,   8, 126,  -5, 1,  0 }
    },
    // 1: EIGHTTAP_SMOOTH (8lp)
    {
        {  0,  0,  0, 128,  0,  0,  0,  0 }, { -3, -1, 32,  64, 38,  1, -3,  0 },
        { -2, -2, 29,  63, 41,  2, -3,  0 }, { -2, -2, 26,  63, 43,  4, -4,  0 },
        { -2, -3, 24,  62, 46,  5, -4,  0 }, { -2, -3, 21,  60, 49,  7, -4,  0 },
        { -1, -4, 18,  59, 51,  9, -4,  0 }, { -1, -4, 16,  57, 53, 12, -4, -1 },
        { -1, -4, 14,  55, 55, 14, -4, -1 }, { -1, -4, 12,  53, 57, 16, -4, -1 },
        {  0, -4,  9,  51, 59, 18, -4, -1 }, {  0, -4,  7,  49, 60, 21, -3, -2 },
        {  0, -4,  5,  46, 62, 24, -3, -2 }, {  0, -4,  4,  43, 63, 26, -2, -2 },
        {  0, -3,  2,  41, 63, 29, -2, -2 }, {  0, -3,  1,  38, 64, 32, -1, -3 }
    },
    // 2: EIGHTTAP_SHARP (8s)
    {
        {  0,  0,   0, 128,   0,   0,  0,  0 }, { -1,  3,  -7, 127,   8,  -3,  1,  0 },
        { -2,  5, -13, 125,  17,  -6,  3, -1 }, { -3,  7, -17, 121,  27, -10,  5, -2 },
        { -4,  9, -20, 115,  37, -13,  6, -2 }, { -4, 10, -23, 108,  48, -16,  8, -3 },
        { -4, 10, -24, 100,  59, -19,  9, -3 }, { -4, 11, -24,  90,  70, -21, 10, -4 },
        { -4, 11, -23,  80,  80, -23, 11, -4 }, { -4, 10, -21,  70,  90, -24, 11, -4 },
        { -3,  9, -19,  59, 100, -24, 10, -4 }, { -3,  8, -16,  48, 108, -23, 10, -4 },
        { -2,  6, -13,  37, 115, -20,  9, -4 }, { -2,  5, -10,  27, 121, -17,  7, -3 },
        { -1,  3,  -6,  17, 125, -13,  5, -2 }, {  0,  1,  -3,   8, 127,  -7,  3, -1 }
    },
    // 3: BILINEAR
    {
        { 0, 0, 0, 128,   0, 0, 0, 0 }, { 0, 0, 0, 120,   8, 0, 0, 0 },
        { 0, 0, 0, 112,  16, 0, 0, 0 }, { 0, 0, 0, 104,  24, 0, 0, 0 },
        { 0, 0, 0,  96,  32, 0, 0, 0 }, { 0, 0, 0,  88,  40, 0, 0, 0 },
        { 0, 0, 0,  80,  48, 0, 0, 0 }, { 0, 0, 0,  72,  56, 0, 0, 0 },
        { 0, 0, 0,  64,  64, 0, 0, 0 }, { 0, 0, 0,  56,  72, 0, 0, 0 },
        { 0, 0, 0,  48,  80, 0, 0, 0 }, { 0, 0, 0,  40,  88, 0, 0, 0 },
        { 0, 0, 0,  32,  96, 0, 0, 0 }, { 0, 0, 0,  24, 104, 0, 0, 0 },
        { 0, 0, 0,  16, 112, 0, 0, 0 }, { 0, 0, 0,   8, 120, 0, 0, 0 }
    }
};

// ============================================================================
// 1. Bit-Exact VP9 1D Inverse Transforms (matching libvpx vpx_dsp/inv_txfm.c)
// ============================================================================

__device__ inline void dev_idct4(const int16_t* input, int16_t* output) {
    int16_t step[4];
    int32_t temp1 = (int32_t(input[0]) + int32_t(input[2])) * cospi_16_64;
    int32_t temp2 = (int32_t(input[0]) - int32_t(input[2])) * cospi_16_64;
    step[0] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step[1] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = int32_t(input[1]) * cospi_24_64 - int32_t(input[3]) * cospi_8_64;
    temp2 = int32_t(input[1]) * cospi_8_64  + int32_t(input[3]) * cospi_24_64;
    step[2] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step[3] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    output[0] = static_cast<int16_t>(int32_t(step[0]) + int32_t(step[3]));
    output[1] = static_cast<int16_t>(int32_t(step[1]) + int32_t(step[2]));
    output[2] = static_cast<int16_t>(int32_t(step[1]) - int32_t(step[2]));
    output[3] = static_cast<int16_t>(int32_t(step[0]) - int32_t(step[3]));
}

__device__ inline void dev_iadst4(const int16_t* input, int16_t* output) {
    int32_t x0 = input[0], x1 = input[1], x2 = input[2], x3 = input[3];
    if (!(x0 | x1 | x2 | x3)) {
        output[0] = output[1] = output[2] = output[3] = 0;
        return;
    }
    int32_t s0 = sinpi_1_9 * x0;
    int32_t s1 = sinpi_2_9 * x0;
    int32_t s2 = sinpi_3_9 * x1;
    int32_t s3 = sinpi_4_9 * x2;
    int32_t s4 = sinpi_1_9 * x2;
    int32_t s5 = sinpi_2_9 * x3;
    int32_t s6 = sinpi_4_9 * x3;
    int32_t s7 = x0 - x2 + x3;

    s0 = s0 + s3 + s5;
    s1 = s1 - s4 - s6;
    s3 = s2;
    s2 = sinpi_3_9 * s7;

    output[0] = static_cast<int16_t>(dct_const_round_shift_dev(s0 + s3));
    output[1] = static_cast<int16_t>(dct_const_round_shift_dev(s1 + s3));
    output[2] = static_cast<int16_t>(dct_const_round_shift_dev(s2));
    output[3] = static_cast<int16_t>(dct_const_round_shift_dev(s0 + s1 - s3));
}

__device__ inline void dev_idct8(const int16_t* input, int16_t* output) {
    int16_t step1[8], step2[8];
    int32_t temp1, temp2;

    step1[0] = input[0];
    step1[2] = input[4];
    step1[1] = input[2];
    step1[3] = input[6];
    temp1 = int32_t(input[1]) * cospi_28_64 - int32_t(input[7]) * cospi_4_64;
    temp2 = int32_t(input[1]) * cospi_4_64  + int32_t(input[7]) * cospi_28_64;
    step1[4] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[7] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = int32_t(input[5]) * cospi_12_64 - int32_t(input[3]) * cospi_20_64;
    temp2 = int32_t(input[5]) * cospi_20_64 + int32_t(input[3]) * cospi_12_64;
    step1[5] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[6] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    temp1 = (int32_t(step1[0]) + int32_t(step1[2])) * cospi_16_64;
    temp2 = (int32_t(step1[0]) - int32_t(step1[2])) * cospi_16_64;
    step2[0] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[1] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = int32_t(step1[1]) * cospi_24_64 - int32_t(step1[3]) * cospi_8_64;
    temp2 = int32_t(step1[1]) * cospi_8_64  + int32_t(step1[3]) * cospi_24_64;
    step2[2] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[3] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step2[4] = static_cast<int16_t>(int32_t(step1[4]) + int32_t(step1[5]));
    step2[5] = static_cast<int16_t>(int32_t(step1[4]) - int32_t(step1[5]));
    step2[6] = static_cast<int16_t>(-int32_t(step1[6]) + int32_t(step1[7]));
    step2[7] = static_cast<int16_t>(int32_t(step1[6]) + int32_t(step1[7]));

    step1[0] = static_cast<int16_t>(int32_t(step2[0]) + int32_t(step2[3]));
    step1[1] = static_cast<int16_t>(int32_t(step2[1]) + int32_t(step2[2]));
    step1[2] = static_cast<int16_t>(int32_t(step2[1]) - int32_t(step2[2]));
    step1[3] = static_cast<int16_t>(int32_t(step2[0]) - int32_t(step2[3]));
    step1[4] = step2[4];
    temp1 = (int32_t(step2[6]) - int32_t(step2[5])) * cospi_16_64;
    temp2 = (int32_t(step2[5]) + int32_t(step2[6])) * cospi_16_64;
    step1[5] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[6] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step1[7] = step2[7];

    output[0] = static_cast<int16_t>(int32_t(step1[0]) + int32_t(step1[7]));
    output[1] = static_cast<int16_t>(int32_t(step1[1]) + int32_t(step1[6]));
    output[2] = static_cast<int16_t>(int32_t(step1[2]) + int32_t(step1[5]));
    output[3] = static_cast<int16_t>(int32_t(step1[3]) + int32_t(step1[4]));
    output[4] = static_cast<int16_t>(int32_t(step1[3]) - int32_t(step1[4]));
    output[5] = static_cast<int16_t>(int32_t(step1[2]) - int32_t(step1[5]));
    output[6] = static_cast<int16_t>(int32_t(step1[1]) - int32_t(step1[6]));
    output[7] = static_cast<int16_t>(int32_t(step1[0]) - int32_t(step1[7]));
}

__device__ inline void dev_iadst8(const int16_t* input, int16_t* output) {
    int32_t x0 = input[7], x1 = input[0], x2 = input[5], x3 = input[2];
    int32_t x4 = input[3], x5 = input[4], x6 = input[1], x7 = input[6];
    if (!(x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7)) {
        for (int i = 0; i < 8; ++i) output[i] = 0;
        return;
    }
    int32_t s0 = cospi_2_64  * x0 + cospi_30_64 * x1;
    int32_t s1 = cospi_30_64 * x0 - cospi_2_64  * x1;
    int32_t s2 = cospi_10_64 * x2 + cospi_22_64 * x3;
    int32_t s3 = cospi_22_64 * x2 - cospi_10_64 * x3;
    int32_t s4 = cospi_18_64 * x4 + cospi_14_64 * x5;
    int32_t s5 = cospi_14_64 * x4 - cospi_18_64 * x5;
    int32_t s6 = cospi_26_64 * x6 + cospi_6_64  * x7;
    int32_t s7 = cospi_6_64  * x6 - cospi_26_64 * x7;

    x0 = dct_const_round_shift_dev(s0 + s4);
    x1 = dct_const_round_shift_dev(s1 + s5);
    x2 = dct_const_round_shift_dev(s2 + s6);
    x3 = dct_const_round_shift_dev(s3 + s7);
    x4 = dct_const_round_shift_dev(s0 - s4);
    x5 = dct_const_round_shift_dev(s1 - s5);
    x6 = dct_const_round_shift_dev(s2 - s6);
    x7 = dct_const_round_shift_dev(s3 - s7);

    s0 = x0; s1 = x1; s2 = x2; s3 = x3;
    s4 =  cospi_8_64  * x4 + cospi_24_64 * x5;
    s5 =  cospi_24_64 * x4 - cospi_8_64  * x5;
    s6 = -cospi_24_64 * x6 + cospi_8_64  * x7;
    s7 =  cospi_8_64  * x6 + cospi_24_64 * x7;

    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = dct_const_round_shift_dev(s4 + s6);
    x5 = dct_const_round_shift_dev(s5 + s7);
    x6 = dct_const_round_shift_dev(s4 - s6);
    x7 = dct_const_round_shift_dev(s5 - s7);

    s2 = cospi_16_64 * (x2 + x3);
    s3 = cospi_16_64 * (x2 - x3);
    s6 = cospi_16_64 * (x6 + x7);
    s7 = cospi_16_64 * (x6 - x7);

    x2 = dct_const_round_shift_dev(s2);
    x3 = dct_const_round_shift_dev(s3);
    x6 = dct_const_round_shift_dev(s6);
    x7 = dct_const_round_shift_dev(s7);

    output[0] = static_cast<int16_t>(x0);
    output[1] = static_cast<int16_t>(-x4);
    output[2] = static_cast<int16_t>(x6);
    output[3] = static_cast<int16_t>(-x2);
    output[4] = static_cast<int16_t>(x3);
    output[5] = static_cast<int16_t>(-x7);
    output[6] = static_cast<int16_t>(x5);
    output[7] = static_cast<int16_t>(-x1);
}

__device__ inline void dev_idct16(const int16_t* input, int16_t* output) {
    int16_t step1[16], step2[16];
    int32_t temp1, temp2;

    step1[0] = input[0];   step1[1] = input[8];   step1[2] = input[4];   step1[3] = input[12];
    step1[4] = input[2];   step1[5] = input[10];  step1[6] = input[6];   step1[7] = input[14];
    step1[8] = input[1];   step1[9] = input[9];   step1[10] = input[5];  step1[11] = input[13];
    step1[12] = input[3];  step1[13] = input[11]; step1[14] = input[7];  step1[15] = input[15];

    for (int i = 0; i < 8; ++i) step2[i] = step1[i];
    temp1 = int32_t(step1[8])  * cospi_30_64 - int32_t(step1[15]) * cospi_2_64;
    temp2 = int32_t(step1[8])  * cospi_2_64  + int32_t(step1[15]) * cospi_30_64;
    step2[8]  = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[15] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    temp1 = int32_t(step1[9])  * cospi_14_64 - int32_t(step1[14]) * cospi_18_64;
    temp2 = int32_t(step1[9])  * cospi_18_64 + int32_t(step1[14]) * cospi_14_64;
    step2[9]  = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[14] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    temp1 = int32_t(step1[10]) * cospi_22_64 - int32_t(step1[13]) * cospi_10_64;
    temp2 = int32_t(step1[10]) * cospi_10_64 + int32_t(step1[13]) * cospi_22_64;
    step2[10] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[13] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    temp1 = int32_t(step1[11]) * cospi_6_64  - int32_t(step1[12]) * cospi_26_64;
    temp2 = int32_t(step1[11]) * cospi_26_64 + int32_t(step1[12]) * cospi_6_64;
    step2[11] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[12] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    // stage 3
    for (int i = 0; i < 4; ++i) step1[i] = step2[i];
    temp1 = int32_t(step2[4]) * cospi_28_64 - int32_t(step2[7]) * cospi_4_64;
    temp2 = int32_t(step2[4]) * cospi_4_64  + int32_t(step2[7]) * cospi_28_64;
    step1[4] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[7] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = int32_t(step2[5]) * cospi_12_64 - int32_t(step2[6]) * cospi_20_64;
    temp2 = int32_t(step2[5]) * cospi_20_64 + int32_t(step2[6]) * cospi_12_64;
    step1[5] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[6] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));

    step1[8]  = static_cast<int16_t>(int32_t(step2[8])  + int32_t(step2[9]));
    step1[9]  = static_cast<int16_t>(int32_t(step2[8])  - int32_t(step2[9]));
    step1[10] = static_cast<int16_t>(-int32_t(step2[10]) + int32_t(step2[11]));
    step1[11] = static_cast<int16_t>(int32_t(step2[10]) + int32_t(step2[11]));
    step1[12] = static_cast<int16_t>(int32_t(step2[12]) + int32_t(step2[13]));
    step1[13] = static_cast<int16_t>(int32_t(step2[12]) - int32_t(step2[13]));
    step1[14] = static_cast<int16_t>(-int32_t(step2[14]) + int32_t(step2[15]));
    step1[15] = static_cast<int16_t>(int32_t(step2[14]) + int32_t(step2[15]));

    // stage 4
    temp1 = (int32_t(step1[0]) + int32_t(step1[1])) * cospi_16_64;
    temp2 = (int32_t(step1[0]) - int32_t(step1[1])) * cospi_16_64;
    step2[0] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[1] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = int32_t(step1[2]) * cospi_24_64 - int32_t(step1[3]) * cospi_8_64;
    temp2 = int32_t(step1[2]) * cospi_8_64  + int32_t(step1[3]) * cospi_24_64;
    step2[2] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[3] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step2[4] = static_cast<int16_t>(int32_t(step1[4]) + int32_t(step1[5]));
    step2[5] = static_cast<int16_t>(int32_t(step1[4]) - int32_t(step1[5]));
    step2[6] = static_cast<int16_t>(-int32_t(step1[6]) + int32_t(step1[7]));
    step2[7] = static_cast<int16_t>(int32_t(step1[6]) + int32_t(step1[7]));

    step2[8]  = step1[8];
    step2[15] = step1[15];
    temp1 = -int32_t(step1[9])  * cospi_8_64  + int32_t(step1[14]) * cospi_24_64;
    temp2 =  int32_t(step1[9])  * cospi_24_64 + int32_t(step1[14]) * cospi_8_64;
    step2[9]  = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[14] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step1[10]) * cospi_24_64 - int32_t(step1[13]) * cospi_8_64;
    temp2 = -int32_t(step1[10]) * cospi_8_64  + int32_t(step1[13]) * cospi_24_64;
    step2[10] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[13] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step2[11] = step1[11];
    step2[12] = step1[12];

    // stage 5
    step1[0] = static_cast<int16_t>(int32_t(step2[0]) + int32_t(step2[3]));
    step1[1] = static_cast<int16_t>(int32_t(step2[1]) + int32_t(step2[2]));
    step1[2] = static_cast<int16_t>(int32_t(step2[1]) - int32_t(step2[2]));
    step1[3] = static_cast<int16_t>(int32_t(step2[0]) - int32_t(step2[3]));
    step1[4] = step2[4];
    temp1 = (int32_t(step2[6]) - int32_t(step2[5])) * cospi_16_64;
    temp2 = (int32_t(step2[5]) + int32_t(step2[6])) * cospi_16_64;
    step1[5] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[6] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step1[7] = step2[7];

    step1[8]  = static_cast<int16_t>(int32_t(step2[8])  + int32_t(step2[11]));
    step1[9]  = static_cast<int16_t>(int32_t(step2[9])  + int32_t(step2[10]));
    step1[10] = static_cast<int16_t>(int32_t(step2[9])  - int32_t(step2[10]));
    step1[11] = static_cast<int16_t>(int32_t(step2[8])  - int32_t(step2[11]));
    step1[12] = static_cast<int16_t>(-int32_t(step2[12]) + int32_t(step2[15]));
    step1[13] = static_cast<int16_t>(-int32_t(step2[13]) + int32_t(step2[14]));
    step1[14] = static_cast<int16_t>(int32_t(step2[13]) + int32_t(step2[14]));
    step1[15] = static_cast<int16_t>(int32_t(step2[12]) + int32_t(step2[15]));

    // stage 6
    step2[0] = static_cast<int16_t>(int32_t(step1[0]) + int32_t(step1[7]));
    step2[1] = static_cast<int16_t>(int32_t(step1[1]) + int32_t(step1[6]));
    step2[2] = static_cast<int16_t>(int32_t(step1[2]) + int32_t(step1[5]));
    step2[3] = static_cast<int16_t>(int32_t(step1[3]) + int32_t(step1[4]));
    step2[4] = static_cast<int16_t>(int32_t(step1[3]) - int32_t(step1[4]));
    step2[5] = static_cast<int16_t>(int32_t(step1[2]) - int32_t(step1[5]));
    step2[6] = static_cast<int16_t>(int32_t(step1[1]) - int32_t(step1[6]));
    step2[7] = static_cast<int16_t>(int32_t(step1[0]) - int32_t(step1[7]));
    step2[8] = step1[8];
    step2[9] = step1[9];
    temp1 = (-int32_t(step1[10]) + int32_t(step1[13])) * cospi_16_64;
    temp2 = ( int32_t(step1[10]) + int32_t(step1[13])) * cospi_16_64;
    step2[10] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[13] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = (-int32_t(step1[11]) + int32_t(step1[12])) * cospi_16_64;
    temp2 = ( int32_t(step1[11]) + int32_t(step1[12])) * cospi_16_64;
    step2[11] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[12] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step2[14] = step1[14];
    step2[15] = step1[15];

    // stage 7
    for (int i = 0; i < 8; ++i) {
        output[i]      = static_cast<int16_t>(int32_t(step2[i]) + int32_t(step2[15 - i]));
        output[15 - i] = static_cast<int16_t>(int32_t(step2[i]) - int32_t(step2[15 - i]));
    }
}

__device__ inline void dev_iadst16(const int16_t* input, int16_t* output) {
    int32_t x0 = input[15], x1 = input[0],  x2 = input[13], x3 = input[2];
    int32_t x4 = input[11], x5 = input[4],  x6 = input[9],  x7 = input[6];
    int32_t x8 = input[7],  x9 = input[8],  x10 = input[5], x11 = input[10];
    int32_t x12 = input[3], x13 = input[12], x14 = input[1], x15 = input[14];

    if (!(x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 | x9 | x10 | x11 | x12 | x13 | x14 | x15)) {
        for (int i = 0; i < 16; ++i) output[i] = 0;
        return;
    }

    int32_t s0  = x0  * cospi_1_64  + x1  * cospi_31_64;
    int32_t s1  = x0  * cospi_31_64 - x1  * cospi_1_64;
    int32_t s2  = x2  * cospi_5_64  + x3  * cospi_27_64;
    int32_t s3  = x2  * cospi_27_64 - x3  * cospi_5_64;
    int32_t s4  = x4  * cospi_9_64  + x5  * cospi_23_64;
    int32_t s5  = x4  * cospi_23_64 - x5  * cospi_9_64;
    int32_t s6  = x6  * cospi_13_64 + x7  * cospi_19_64;
    int32_t s7  = x6  * cospi_19_64 - x7  * cospi_13_64;
    int32_t s8  = x8  * cospi_17_64 + x9  * cospi_15_64;
    int32_t s9  = x8  * cospi_15_64 - x9  * cospi_17_64;
    int32_t s10 = x10 * cospi_21_64 + x11 * cospi_11_64;
    int32_t s11 = x10 * cospi_11_64 - x11 * cospi_21_64;
    int32_t s12 = x12 * cospi_25_64 + x13 * cospi_7_64;
    int32_t s13 = x12 * cospi_7_64  - x13 * cospi_25_64;
    int32_t s14 = x14 * cospi_29_64 + x15 * cospi_3_64;
    int32_t s15 = x14 * cospi_3_64  - x15 * cospi_29_64;

    x0  = dct_const_round_shift_dev(s0 + s8);
    x1  = dct_const_round_shift_dev(s1 + s9);
    x2  = dct_const_round_shift_dev(s2 + s10);
    x3  = dct_const_round_shift_dev(s3 + s11);
    x4  = dct_const_round_shift_dev(s4 + s12);
    x5  = dct_const_round_shift_dev(s5 + s13);
    x6  = dct_const_round_shift_dev(s6 + s14);
    x7  = dct_const_round_shift_dev(s7 + s15);
    x8  = dct_const_round_shift_dev(s0 - s8);
    x9  = dct_const_round_shift_dev(s1 - s9);
    x10 = dct_const_round_shift_dev(s2 - s10);
    x11 = dct_const_round_shift_dev(s3 - s11);
    x12 = dct_const_round_shift_dev(s4 - s12);
    x13 = dct_const_round_shift_dev(s5 - s13);
    x14 = dct_const_round_shift_dev(s6 - s14);
    x15 = dct_const_round_shift_dev(s7 - s15);

    s0 = x0; s1 = x1; s2 = x2; s3 = x3; s4 = x4; s5 = x5; s6 = x6; s7 = x7;
    s8  =  x8  * cospi_4_64  + x9  * cospi_28_64;
    s9  =  x8  * cospi_28_64 - x9  * cospi_4_64;
    s10 =  x10 * cospi_20_64 + x11 * cospi_12_64;
    s11 =  x10 * cospi_12_64 - x11 * cospi_20_64;
    s12 = -x12 * cospi_28_64 + x13 * cospi_4_64;
    s13 =  x12 * cospi_4_64  + x13 * cospi_28_64;
    s14 = -x14 * cospi_12_64 + x15 * cospi_20_64;
    s15 =  x14 * cospi_20_64 + x15 * cospi_12_64;

    x0  = s0 + s4;  x1 = s1 + s5;  x2 = s2 + s6;  x3 = s3 + s7;
    x4  = s0 - s4;  x5 = s1 - s5;  x6 = s2 - s6;  x7 = s3 - s7;
    x8  = dct_const_round_shift_dev(s8 + s12);
    x9  = dct_const_round_shift_dev(s9 + s13);
    x10 = dct_const_round_shift_dev(s10 + s14);
    x11 = dct_const_round_shift_dev(s11 + s15);
    x12 = dct_const_round_shift_dev(s8 - s12);
    x13 = dct_const_round_shift_dev(s9 - s13);
    x14 = dct_const_round_shift_dev(s10 - s14);
    x15 = dct_const_round_shift_dev(s11 - s15);

    s0 = x0; s1 = x1; s2 = x2; s3 = x3;
    s4 =  x4 * cospi_8_64  + x5 * cospi_24_64;
    s5 =  x4 * cospi_24_64 - x5 * cospi_8_64;
    s6 = -x6 * cospi_24_64 + x7 * cospi_8_64;
    s7 =  x6 * cospi_8_64  + x7 * cospi_24_64;
    s8 = x8; s9 = x9; s10 = x10; s11 = x11;
    s12 =  x12 * cospi_8_64  + x13 * cospi_24_64;
    s13 =  x12 * cospi_24_64 - x13 * cospi_8_64;
    s14 = -x14 * cospi_24_64 + x15 * cospi_8_64;
    s15 =  x14 * cospi_8_64  + x15 * cospi_24_64;

    x0  = s0 + s2;   x1  = s1 + s3;   x2  = s0 - s2;   x3  = s1 - s3;
    x4  = dct_const_round_shift_dev(s4 + s6);
    x5  = dct_const_round_shift_dev(s5 + s7);
    x6  = dct_const_round_shift_dev(s4 - s6);
    x7  = dct_const_round_shift_dev(s5 - s7);
    x8  = s8 + s10;  x9  = s9 + s11;  x10 = s8 - s10;  x11 = s9 - s11;
    x12 = dct_const_round_shift_dev(s12 + s14);
    x13 = dct_const_round_shift_dev(s13 + s15);
    x14 = dct_const_round_shift_dev(s12 - s14);
    x15 = dct_const_round_shift_dev(s13 - s15);

    s2  = (-cospi_16_64) * (x2 + x3);
    s3  =   cospi_16_64  * (x2 - x3);
    s6  =   cospi_16_64  * (x6 + x7);
    s7  =   cospi_16_64  * (-x6 + x7);
    s10 =   cospi_16_64  * (x10 + x11);
    s11 =   cospi_16_64  * (-x10 + x11);
    s14 = (-cospi_16_64) * (x14 + x15);
    s15 =   cospi_16_64  * (x14 - x15);

    x2  = dct_const_round_shift_dev(s2);
    x3  = dct_const_round_shift_dev(s3);
    x6  = dct_const_round_shift_dev(s6);
    x7  = dct_const_round_shift_dev(s7);
    x10 = dct_const_round_shift_dev(s10);
    x11 = dct_const_round_shift_dev(s11);
    x14 = dct_const_round_shift_dev(s14);
    x15 = dct_const_round_shift_dev(s15);

    output[0]  = static_cast<int16_t>(x0);
    output[1]  = static_cast<int16_t>(-x8);
    output[2]  = static_cast<int16_t>(x12);
    output[3]  = static_cast<int16_t>(-x4);
    output[4]  = static_cast<int16_t>(x6);
    output[5]  = static_cast<int16_t>(x14);
    output[6]  = static_cast<int16_t>(x10);
    output[7]  = static_cast<int16_t>(x2);
    output[8]  = static_cast<int16_t>(x3);
    output[9]  = static_cast<int16_t>(x11);
    output[10] = static_cast<int16_t>(x15);
    output[11] = static_cast<int16_t>(x7);
    output[12] = static_cast<int16_t>(x5);
    output[13] = static_cast<int16_t>(-x13);
    output[14] = static_cast<int16_t>(x9);
    output[15] = static_cast<int16_t>(-x1);
}

__device__ inline void dev_idct32(const int16_t* input, int16_t* output) {
    int16_t step1[32], step2[32];
    int32_t temp1, temp2;

    step1[0] = input[0];   step1[1] = input[16];  step1[2] = input[8];   step1[3] = input[24];
    step1[4] = input[4];   step1[5] = input[20];  step1[6] = input[12];  step1[7] = input[28];
    step1[8] = input[2];   step1[9] = input[18];  step1[10] = input[10]; step1[11] = input[26];
    step1[12] = input[6];  step1[13] = input[22]; step1[14] = input[14]; step1[15] = input[30];

    auto rot = [](int16_t a, int16_t b, int32_t c1, int32_t c2, int16_t& o1, int16_t& o2) {
        int32_t t1 = int32_t(a) * c1 - int32_t(b) * c2;
        int32_t t2 = int32_t(a) * c2 + int32_t(b) * c1;
        o1 = static_cast<int16_t>(dct_const_round_shift_dev(t1));
        o2 = static_cast<int16_t>(dct_const_round_shift_dev(t2));
    };

    rot(input[1],  input[31], cospi_31_64, cospi_1_64,  step1[16], step1[31]);
    rot(input[17], input[15], cospi_15_64, cospi_17_64, step1[17], step1[30]);
    rot(input[9],  input[23], cospi_23_64, cospi_9_64,  step1[18], step1[29]);
    rot(input[25], input[7],  cospi_7_64,  cospi_25_64, step1[19], step1[28]);
    rot(input[5],  input[27], cospi_27_64, cospi_5_64,  step1[20], step1[27]);
    rot(input[21], input[11], cospi_11_64, cospi_21_64, step1[21], step1[26]);
    rot(input[13], input[19], cospi_19_64, cospi_13_64, step1[22], step1[25]);
    rot(input[29], input[3],  cospi_3_64,  cospi_29_64, step1[23], step1[24]);

    // stage 2
    for (int i = 0; i < 8; ++i) step2[i] = step1[i];
    rot(step1[8],  step1[15], cospi_30_64, cospi_2_64,  step2[8],  step2[15]);
    rot(step1[9],  step1[14], cospi_14_64, cospi_18_64, step2[9],  step2[14]);
    rot(step1[10], step1[13], cospi_22_64, cospi_10_64, step2[10], step2[13]);
    rot(step1[11], step1[12], cospi_6_64,  cospi_26_64, step2[11], step2[12]);

    for (int k = 16; k < 32; k += 4) {
        step2[k + 0] = static_cast<int16_t>( int32_t(step1[k + 0]) + int32_t(step1[k + 1]));
        step2[k + 1] = static_cast<int16_t>( int32_t(step1[k + 0]) - int32_t(step1[k + 1]));
        step2[k + 2] = static_cast<int16_t>(-int32_t(step1[k + 2]) + int32_t(step1[k + 3]));
        step2[k + 3] = static_cast<int16_t>( int32_t(step1[k + 2]) + int32_t(step1[k + 3]));
    }

    // stage 3
    for (int i = 0; i < 4; ++i) step1[i] = step2[i];
    rot(step2[4], step2[7], cospi_28_64, cospi_4_64,  step1[4], step1[7]);
    rot(step2[5], step2[6], cospi_12_64, cospi_20_64, step1[5], step1[6]);

    for (int k = 8; k < 16; k += 4) {
        step1[k + 0] = static_cast<int16_t>( int32_t(step2[k + 0]) + int32_t(step2[k + 1]));
        step1[k + 1] = static_cast<int16_t>( int32_t(step2[k + 0]) - int32_t(step2[k + 1]));
        step1[k + 2] = static_cast<int16_t>(-int32_t(step2[k + 2]) + int32_t(step2[k + 3]));
        step1[k + 3] = static_cast<int16_t>( int32_t(step2[k + 2]) + int32_t(step2[k + 3]));
    }

    step1[16] = step2[16]; step1[31] = step2[31];
    temp1 = -int32_t(step2[17]) * cospi_4_64  + int32_t(step2[30]) * cospi_28_64;
    temp2 =  int32_t(step2[17]) * cospi_28_64 + int32_t(step2[30]) * cospi_4_64;
    step1[17] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[30] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step2[18]) * cospi_28_64 - int32_t(step2[29]) * cospi_4_64;
    temp2 = -int32_t(step2[18]) * cospi_4_64  + int32_t(step2[29]) * cospi_28_64;
    step1[18] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[29] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step1[19] = step2[19]; step1[20] = step2[20];
    temp1 = -int32_t(step2[21]) * cospi_20_64 + int32_t(step2[26]) * cospi_12_64;
    temp2 =  int32_t(step2[21]) * cospi_12_64 + int32_t(step2[26]) * cospi_20_64;
    step1[21] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[26] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step2[22]) * cospi_12_64 - int32_t(step2[25]) * cospi_20_64;
    temp2 = -int32_t(step2[22]) * cospi_20_64 + int32_t(step2[25]) * cospi_12_64;
    step1[22] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[25] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step1[23] = step2[23]; step1[24] = step2[24];
    step1[27] = step2[27]; step1[28] = step2[28];

    // stage 4
    temp1 = (int32_t(step1[0]) + int32_t(step1[1])) * cospi_16_64;
    temp2 = (int32_t(step1[0]) - int32_t(step1[1])) * cospi_16_64;
    step2[0] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[1] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    rot(step1[2], step1[3], cospi_24_64, cospi_8_64, step2[2], step2[3]);
    step2[4] = static_cast<int16_t>( int32_t(step1[4]) + int32_t(step1[5]));
    step2[5] = static_cast<int16_t>( int32_t(step1[4]) - int32_t(step1[5]));
    step2[6] = static_cast<int16_t>(-int32_t(step1[6]) + int32_t(step1[7]));
    step2[7] = static_cast<int16_t>( int32_t(step1[6]) + int32_t(step1[7]));

    step2[8] = step1[8]; step2[15] = step1[15];
    temp1 = -int32_t(step1[9])  * cospi_8_64  + int32_t(step1[14]) * cospi_24_64;
    temp2 =  int32_t(step1[9])  * cospi_24_64 + int32_t(step1[14]) * cospi_8_64;
    step2[9]  = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[14] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step1[10]) * cospi_24_64 - int32_t(step1[13]) * cospi_8_64;
    temp2 = -int32_t(step1[10]) * cospi_8_64  + int32_t(step1[13]) * cospi_24_64;
    step2[10] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[13] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step2[11] = step1[11]; step2[12] = step1[12];

    for (int k = 16; k < 32; k += 8) {
        step2[k + 0] = static_cast<int16_t>( int32_t(step1[k + 0]) + int32_t(step1[k + 3]));
        step2[k + 1] = static_cast<int16_t>( int32_t(step1[k + 1]) + int32_t(step1[k + 2]));
        step2[k + 2] = static_cast<int16_t>( int32_t(step1[k + 1]) - int32_t(step1[k + 2]));
        step2[k + 3] = static_cast<int16_t>( int32_t(step1[k + 0]) - int32_t(step1[k + 3]));
        step2[k + 4] = static_cast<int16_t>(-int32_t(step1[k + 4]) + int32_t(step1[k + 7]));
        step2[k + 5] = static_cast<int16_t>(-int32_t(step1[k + 5]) + int32_t(step1[k + 6]));
        step2[k + 6] = static_cast<int16_t>( int32_t(step1[k + 5]) + int32_t(step1[k + 6]));
        step2[k + 7] = static_cast<int16_t>( int32_t(step1[k + 4]) + int32_t(step1[k + 7]));
    }

    // stage 5
    step1[0] = static_cast<int16_t>(int32_t(step2[0]) + int32_t(step2[3]));
    step1[1] = static_cast<int16_t>(int32_t(step2[1]) + int32_t(step2[2]));
    step1[2] = static_cast<int16_t>(int32_t(step2[1]) - int32_t(step2[2]));
    step1[3] = static_cast<int16_t>(int32_t(step2[0]) - int32_t(step2[3]));
    step1[4] = step2[4];
    temp1 = (int32_t(step2[6]) - int32_t(step2[5])) * cospi_16_64;
    temp2 = (int32_t(step2[5]) + int32_t(step2[6])) * cospi_16_64;
    step1[5] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[6] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step1[7] = step2[7];

    step1[8]  = static_cast<int16_t>( int32_t(step2[8])  + int32_t(step2[11]));
    step1[9]  = static_cast<int16_t>( int32_t(step2[9])  + int32_t(step2[10]));
    step1[10] = static_cast<int16_t>( int32_t(step2[9])  - int32_t(step2[10]));
    step1[11] = static_cast<int16_t>( int32_t(step2[8])  - int32_t(step2[11]));
    step1[12] = static_cast<int16_t>(-int32_t(step2[12]) + int32_t(step2[15]));
    step1[13] = static_cast<int16_t>(-int32_t(step2[13]) + int32_t(step2[14]));
    step1[14] = static_cast<int16_t>( int32_t(step2[13]) + int32_t(step2[14]));
    step1[15] = static_cast<int16_t>( int32_t(step2[12]) + int32_t(step2[15]));

    step1[16] = step2[16]; step1[17] = step2[17];
    temp1 = -int32_t(step2[18]) * cospi_8_64  + int32_t(step2[29]) * cospi_24_64;
    temp2 =  int32_t(step2[18]) * cospi_24_64 + int32_t(step2[29]) * cospi_8_64;
    step1[18] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[29] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step2[19]) * cospi_8_64  + int32_t(step2[28]) * cospi_24_64;
    temp2 =  int32_t(step2[19]) * cospi_24_64 + int32_t(step2[28]) * cospi_8_64;
    step1[19] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[28] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step2[20]) * cospi_24_64 - int32_t(step2[27]) * cospi_8_64;
    temp2 = -int32_t(step2[20]) * cospi_8_64  + int32_t(step2[27]) * cospi_24_64;
    step1[20] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[27] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = -int32_t(step2[21]) * cospi_24_64 - int32_t(step2[26]) * cospi_8_64;
    temp2 = -int32_t(step2[21]) * cospi_8_64  + int32_t(step2[26]) * cospi_24_64;
    step1[21] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step1[26] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step1[22] = step2[22]; step1[23] = step2[23];
    step1[24] = step2[24]; step1[25] = step2[25];
    step1[30] = step2[30]; step1[31] = step2[31];

    // stage 6
    for (int i = 0; i < 4; ++i) {
        step2[i]     = static_cast<int16_t>(int32_t(step1[i]) + int32_t(step1[7 - i]));
        step2[7 - i] = static_cast<int16_t>(int32_t(step1[i]) - int32_t(step1[7 - i]));
    }
    step2[8] = step1[8]; step2[9] = step1[9];
    temp1 = (-int32_t(step1[10]) + int32_t(step1[13])) * cospi_16_64;
    temp2 = ( int32_t(step1[10]) + int32_t(step1[13])) * cospi_16_64;
    step2[10] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[13] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    temp1 = (-int32_t(step1[11]) + int32_t(step1[12])) * cospi_16_64;
    temp2 = ( int32_t(step1[11]) + int32_t(step1[12])) * cospi_16_64;
    step2[11] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
    step2[12] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    step2[14] = step1[14]; step2[15] = step1[15];

    for (int i = 0; i < 4; ++i) {
        step2[16 + i] = static_cast<int16_t>(int32_t(step1[16 + i]) + int32_t(step1[23 - i]));
        step2[23 - i] = static_cast<int16_t>(int32_t(step1[16 + i]) - int32_t(step1[23 - i]));
        step2[24 + i] = static_cast<int16_t>(-int32_t(step1[24 + i]) + int32_t(step1[31 - i]));
        step2[31 - i] = static_cast<int16_t>( int32_t(step1[24 + i]) + int32_t(step1[31 - i]));
    }

    // stage 7
    for (int i = 0; i < 8; ++i) {
        step1[i]      = static_cast<int16_t>(int32_t(step2[i]) + int32_t(step2[15 - i]));
        step1[15 - i] = static_cast<int16_t>(int32_t(step2[i]) - int32_t(step2[15 - i]));
    }
    step1[16] = step2[16]; step1[17] = step2[17]; step1[18] = step2[18]; step1[19] = step2[19];
    for (int i = 0; i < 4; ++i) {
        temp1 = (-int32_t(step2[20 + i]) + int32_t(step2[27 - i])) * cospi_16_64;
        temp2 = ( int32_t(step2[20 + i]) + int32_t(step2[27 - i])) * cospi_16_64;
        step1[20 + i] = static_cast<int16_t>(dct_const_round_shift_dev(temp1));
        step1[27 - i] = static_cast<int16_t>(dct_const_round_shift_dev(temp2));
    }
    step1[28] = step2[28]; step1[29] = step2[29]; step1[30] = step2[30]; step1[31] = step2[31];

    // final stage
    for (int i = 0; i < 16; ++i) {
        output[i]      = static_cast<int16_t>(int32_t(step1[i]) + int32_t(step1[31 - i]));
        output[31 - i] = static_cast<int16_t>(int32_t(step1[i]) - int32_t(step1[31 - i]));
    }
}

// 2D Inverse Transform + Clip-Add Reconstruction (exact match to vp9_iht* / vp9_idct*)
__device__ inline void dev_iht4x4_add(const int16_t* dqcoeff, uint8_t* dest, int stride, uint8_t tx_type) {
    int16_t out[16], temp_in[4], temp_out[4];
    for (int i = 0; i < 4; ++i) {
        if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST)
            dev_iadst4(dqcoeff + i * 4, out + i * 4);
        else
            dev_idct4(dqcoeff + i * 4, out + i * 4);
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) temp_in[j] = out[j * 4 + i];
        if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST)
            dev_iadst4(temp_in, temp_out);
        else
            dev_idct4(temp_in, temp_out);
        for (int j = 0; j < 4; ++j) {
            dest[j * stride + i] = clip_pixel_add_dev(dest[j * stride + i], round_power_of_two(temp_out[j], 4));
        }
    }
}

__device__ inline void dev_iht8x8_add(const int16_t* dqcoeff, uint8_t* dest, int stride, uint8_t tx_type) {
    int16_t out[64], temp_in[8], temp_out[8];
    for (int i = 0; i < 8; ++i) {
        if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST)
            dev_iadst8(dqcoeff + i * 8, out + i * 8);
        else
            dev_idct8(dqcoeff + i * 8, out + i * 8);
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) temp_in[j] = out[j * 8 + i];
        if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST)
            dev_iadst8(temp_in, temp_out);
        else
            dev_idct8(temp_in, temp_out);
        for (int j = 0; j < 8; ++j) {
            dest[j * stride + i] = clip_pixel_add_dev(dest[j * stride + i], round_power_of_two(temp_out[j], 5));
        }
    }
}

__device__ inline void dev_iht16x16_add(const int16_t* dqcoeff, uint8_t* dest, int stride, uint8_t tx_type) {
    int16_t out[256], temp_in[16], temp_out[16];
    for (int i = 0; i < 16; ++i) {
        if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST)
            dev_iadst16(dqcoeff + i * 16, out + i * 16);
        else
            dev_idct16(dqcoeff + i * 16, out + i * 16);
    }
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) temp_in[j] = out[j * 16 + i];
        if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST)
            dev_iadst16(temp_in, temp_out);
        else
            dev_idct16(temp_in, temp_out);
        for (int j = 0; j < 16; ++j) {
            dest[j * stride + i] = clip_pixel_add_dev(dest[j * stride + i], round_power_of_two(temp_out[j], 6));
        }
    }
}

__device__ inline void dev_idct32x32_add(const int16_t* dqcoeff, uint8_t* dest, int stride) {
    int16_t out[1024], temp_in[32], temp_out[32];
    for (int i = 0; i < 32; ++i) {
        int16_t nz = 0;
        for (int j = 0; j < 32; ++j) nz |= dqcoeff[i * 32 + j];
        if (nz) dev_idct32(dqcoeff + i * 32, out + i * 32);
        else for (int j = 0; j < 32; ++j) out[i * 32 + j] = 0;
    }
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) temp_in[j] = out[j * 32 + i];
        dev_idct32(temp_in, temp_out);
        for (int j = 0; j < 32; ++j) {
            dest[j * stride + i] = clip_pixel_add_dev(dest[j * stride + i], round_power_of_two(temp_out[j], 6));
        }
    }
}

// ============================================================================
// 2. Bit-Exact VP9 Forward Transforms (matching vpx_dsp/fwd_txfm.c & vp9_dct.c)
// ============================================================================

__device__ inline void dev_fdct4_1d(const int32_t* input, int32_t* output) {
    int32_t s0 = input[0] + input[3];
    int32_t s1 = input[1] + input[2];
    int32_t s2 = input[1] - input[2];
    int32_t s3 = input[0] - input[3];
    output[0] = static_cast<int16_t>(dct_const_round_shift_dev((s0 + s1) * cospi_16_64));
    output[2] = static_cast<int16_t>(dct_const_round_shift_dev((s0 - s1) * cospi_16_64));
    output[1] = static_cast<int16_t>(dct_const_round_shift_dev(s2 * cospi_24_64 + s3 * cospi_8_64));
    output[3] = static_cast<int16_t>(dct_const_round_shift_dev(-s2 * cospi_8_64 + s3 * cospi_24_64));
}

__device__ inline void dev_fadst4_1d(const int32_t* input, int32_t* output) {
    int32_t x0 = input[0], x1 = input[1], x2 = input[2], x3 = input[3];
    if (!(x0 | x1 | x2 | x3)) {
        output[0] = output[1] = output[2] = output[3] = 0;
        return;
    }
    int32_t s0 = sinpi_1_9 * x0;
    int32_t s1 = sinpi_4_9 * x0;
    int32_t s2 = sinpi_2_9 * x1;
    int32_t s3 = sinpi_1_9 * x1;
    int32_t s4 = sinpi_3_9 * x2;
    int32_t s5 = sinpi_4_9 * x3;
    int32_t s6 = sinpi_2_9 * x3;
    int32_t s7 = x0 + x1 - x3;

    int32_t t0 = s0 + s2 + s5;
    int32_t t1 = sinpi_3_9 * s7;
    int32_t t2 = s1 - s3 + s6;
    int32_t t3 = s4;

    output[0] = static_cast<int16_t>(dct_const_round_shift_dev(t0 + t3));
    output[1] = static_cast<int16_t>(dct_const_round_shift_dev(t1));
    output[2] = static_cast<int16_t>(dct_const_round_shift_dev(t2 - t3));
    output[3] = static_cast<int16_t>(dct_const_round_shift_dev(t2 - t0 + t3));
}

__device__ inline void dev_fht4x4(const int16_t* diff, int16_t* coeff, int stride, uint8_t tx_type) {
    int32_t out[16], tin[4], tout[4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) tin[j] = int32_t(diff[j * stride + i]) * 16;
        if (i == 0 && tin[0]) tin[0] += 1;
        if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST) dev_fadst4_1d(tin, tout);
        else dev_fdct4_1d(tin, tout);
        for (int j = 0; j < 4; ++j) out[j * 4 + i] = tout[j];
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) tin[j] = out[i * 4 + j];
        if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST) dev_fadst4_1d(tin, tout);
        else dev_fdct4_1d(tin, tout);
        for (int j = 0; j < 4; ++j) coeff[i * 4 + j] = static_cast<int16_t>((tout[j] + 1) >> 2);
    }
}

__device__ inline void dev_fdct8_1d(const int32_t* input, int32_t* output) {
    int32_t s0 = input[0] + input[7], s1 = input[1] + input[6];
    int32_t s2 = input[2] + input[5], s3 = input[3] + input[4];
    int32_t s4 = input[3] - input[4], s5 = input[2] - input[5];
    int32_t s6 = input[1] - input[6], s7 = input[0] - input[7];

    int32_t x0 = s0 + s3, x1 = s1 + s2, x2 = s1 - s2, x3 = s0 - s3;
    output[0] = static_cast<int16_t>(dct_const_round_shift_dev((x0 + x1) * cospi_16_64));
    output[4] = static_cast<int16_t>(dct_const_round_shift_dev((x0 - x1) * cospi_16_64));
    output[2] = static_cast<int16_t>(dct_const_round_shift_dev(x2 * cospi_24_64 + x3 * cospi_8_64));
    output[6] = static_cast<int16_t>(dct_const_round_shift_dev(-x2 * cospi_8_64 + x3 * cospi_24_64));

    int32_t t2 = dct_const_round_shift_dev((s6 - s5) * cospi_16_64);
    int32_t t3 = dct_const_round_shift_dev((s6 + s5) * cospi_16_64);
    x0 = s4 + t2; x1 = s4 - t2; x2 = s7 - t3; x3 = s7 + t3;

    output[1] = static_cast<int16_t>(dct_const_round_shift_dev(x0 * cospi_28_64 + x3 * cospi_4_64));
    output[5] = static_cast<int16_t>(dct_const_round_shift_dev(x1 * cospi_12_64 + x2 * cospi_20_64));
    output[3] = static_cast<int16_t>(dct_const_round_shift_dev(x2 * cospi_12_64 - x1 * cospi_20_64));
    output[7] = static_cast<int16_t>(dct_const_round_shift_dev(x3 * cospi_28_64 - x0 * cospi_4_64));
}

// Clean bug-free fadst8 without variable aliasing:
__device__ inline void dev_fadst8_1d_exact(const int32_t* input, int32_t* output) {
    int32_t x0 = input[7], x1 = input[0], x2 = input[5], x3 = input[2];
    int32_t x4 = input[3], x5 = input[4], x6 = input[1], x7 = input[6];

    int32_t s0 = cospi_2_64  * x0 + cospi_30_64 * x1;
    int32_t s1 = cospi_30_64 * x0 - cospi_2_64  * x1;
    int32_t s2 = cospi_10_64 * x2 + cospi_22_64 * x3;
    int32_t s3 = cospi_22_64 * x2 - cospi_10_64 * x3;
    int32_t s4 = cospi_18_64 * x4 + cospi_14_64 * x5;
    int32_t s5 = cospi_14_64 * x4 - cospi_18_64 * x5;
    int32_t s6 = cospi_26_64 * x6 + cospi_6_64  * x7;
    int32_t s7 = cospi_6_64  * x6 - cospi_26_64 * x7;

    x0 = dct_const_round_shift_dev(s0 + s4); x1 = dct_const_round_shift_dev(s1 + s5);
    x2 = dct_const_round_shift_dev(s2 + s6); x3 = dct_const_round_shift_dev(s3 + s7);
    x4 = dct_const_round_shift_dev(s0 - s4); x5 = dct_const_round_shift_dev(s1 - s5);
    x6 = dct_const_round_shift_dev(s2 - s6); x7 = dct_const_round_shift_dev(s3 - s7);

    s0 = x0; s1 = x1; s2 = x2; s3 = x3;
    s4 =  cospi_8_64  * x4 + cospi_24_64 * x5;
    s5 =  cospi_24_64 * x4 - cospi_8_64  * x5;
    s6 = -cospi_24_64 * x6 + cospi_8_64  * x7;
    s7 =  cospi_8_64  * x6 + cospi_24_64 * x7;

    x0 = s0 + s2; x1 = s1 + s3; x2 = s0 - s2; x3 = s1 - s3;
    x4 = dct_const_round_shift_dev(s4 + s6); x5 = dct_const_round_shift_dev(s5 + s7);
    x6 = dct_const_round_shift_dev(s4 - s6); x7 = dct_const_round_shift_dev(s5 - s7);

    s2 = cospi_16_64 * (x2 + x3);
    s3 = cospi_16_64 * (x2 - x3);
    s6 = cospi_16_64 * (x6 + x7);
    s7 = cospi_16_64 * (x6 - x7);

    x2 = dct_const_round_shift_dev(s2);
    x3 = dct_const_round_shift_dev(s3);
    x6 = dct_const_round_shift_dev(s6);
    x7 = dct_const_round_shift_dev(s7);

    output[0] = static_cast<int16_t>(x0);
    output[1] = static_cast<int16_t>(-x4);
    output[2] = static_cast<int16_t>(x6);
    output[3] = static_cast<int16_t>(-x2);
    output[4] = static_cast<int16_t>(x3);
    output[5] = static_cast<int16_t>(-x7);
    output[6] = static_cast<int16_t>(x5);
    output[7] = static_cast<int16_t>(-x1);
}

__device__ inline void dev_fht8x8(const int16_t* diff, int16_t* coeff, int stride, uint8_t tx_type) {
    int32_t out[64], tin[8], tout[8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) tin[j] = int32_t(diff[j * stride + i]) * 4;
        if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST) dev_fadst8_1d_exact(tin, tout);
        else dev_fdct8_1d(tin, tout);
        for (int j = 0; j < 8; ++j) out[j * 8 + i] = tout[j];
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) tin[j] = out[i * 8 + j];
        if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST) dev_fadst8_1d_exact(tin, tout);
        else dev_fdct8_1d(tin, tout);
        if (tx_type == VP9_DCT_DCT) {
            for (int j = 0; j < 8; ++j) coeff[i * 8 + j] = static_cast<int16_t>(tout[j] / 2);
        } else {
            for (int j = 0; j < 8; ++j) coeff[i * 8 + j] = static_cast<int16_t>((tout[j] + (tout[j] < 0)) >> 1);
        }
    }
}

__device__ inline void dev_fdct16_1d(const int32_t* in, int32_t* out) {
    int32_t input[8], step1[8], step2[8], step3[8];
    for (int k = 0; k < 8; ++k) {
        input[k] = in[k] + in[15 - k];
        step1[k] = in[7 - k] - in[8 + k];
    }
    {
        int32_t s0 = input[0] + input[7], s1 = input[1] + input[6];
        int32_t s2 = input[2] + input[5], s3 = input[3] + input[4];
        int32_t s4 = input[3] - input[4], s5 = input[2] - input[5];
        int32_t s6 = input[1] - input[6], s7 = input[0] - input[7];

        int32_t x0 = s0 + s3, x1 = s1 + s2, x2 = s1 - s2, x3 = s0 - s3;
        out[0]  = static_cast<int16_t>(dct_const_round_shift_dev((x0 + x1) * cospi_16_64));
        out[8]  = static_cast<int16_t>(dct_const_round_shift_dev((x0 - x1) * cospi_16_64));
        out[4]  = static_cast<int16_t>(dct_const_round_shift_dev(x3 * cospi_8_64 + x2 * cospi_24_64));
        out[12] = static_cast<int16_t>(dct_const_round_shift_dev(x3 * cospi_24_64 - x2 * cospi_8_64));

        int32_t t2 = dct_const_round_shift_dev((s6 - s5) * cospi_16_64);
        int32_t t3 = dct_const_round_shift_dev((s6 + s5) * cospi_16_64);
        x0 = s4 + t2; x1 = s4 - t2; x2 = s7 - t3; x3 = s7 + t3;
        out[2]  = static_cast<int16_t>(dct_const_round_shift_dev(x0 * cospi_28_64 + x3 * cospi_4_64));
        out[10] = static_cast<int16_t>(dct_const_round_shift_dev(x1 * cospi_12_64 + x2 * cospi_20_64));
        out[6]  = static_cast<int16_t>(dct_const_round_shift_dev(x2 * cospi_12_64 - x1 * cospi_20_64));
        out[14] = static_cast<int16_t>(dct_const_round_shift_dev(x3 * cospi_28_64 - x0 * cospi_4_64));
    }

    step2[2] = dct_const_round_shift_dev((step1[5] - step1[2]) * cospi_16_64);
    step2[3] = dct_const_round_shift_dev((step1[4] - step1[3]) * cospi_16_64);
    step2[4] = dct_const_round_shift_dev((step1[4] + step1[3]) * cospi_16_64);
    step2[5] = dct_const_round_shift_dev((step1[5] + step1[2]) * cospi_16_64);

    step3[0] = step1[0] + step2[3]; step3[1] = step1[1] + step2[2];
    step3[2] = step1[1] - step2[2]; step3[3] = step1[0] - step2[3];
    step3[4] = step1[7] - step2[4]; step3[5] = step1[6] - step2[5];
    step3[6] = step1[6] + step2[5]; step3[7] = step1[7] + step2[4];

    step2[1] = dct_const_round_shift_dev(step3[1] * -cospi_8_64 + step3[6] * cospi_24_64);
    step2[2] = dct_const_round_shift_dev(step3[2] * cospi_24_64 + step3[5] * cospi_8_64);
    step2[5] = dct_const_round_shift_dev(step3[2] * cospi_8_64  - step3[5] * cospi_24_64);
    step2[6] = dct_const_round_shift_dev(step3[1] * cospi_24_64 + step3[6] * cospi_8_64);

    step1[0] = step3[0] + step2[1]; step1[1] = step3[0] - step2[1];
    step1[2] = step3[3] + step2[2]; step1[3] = step3[3] - step2[2];
    step1[4] = step3[4] - step2[5]; step1[5] = step3[4] + step2[5];
    step1[6] = step3[7] - step2[6]; step1[7] = step3[7] + step2[6];

    out[1]  = static_cast<int16_t>(dct_const_round_shift_dev(step1[0] * cospi_30_64 + step1[7] * cospi_2_64));
    out[9]  = static_cast<int16_t>(dct_const_round_shift_dev(step1[1] * cospi_14_64 + step1[6] * cospi_18_64));
    out[5]  = static_cast<int16_t>(dct_const_round_shift_dev(step1[2] * cospi_22_64 + step1[5] * cospi_10_64));
    out[13] = static_cast<int16_t>(dct_const_round_shift_dev(step1[3] * cospi_6_64  + step1[4] * cospi_26_64));
    out[3]  = static_cast<int16_t>(dct_const_round_shift_dev(step1[3] * -cospi_26_64 + step1[4] * cospi_6_64));
    out[11] = static_cast<int16_t>(dct_const_round_shift_dev(step1[2] * -cospi_10_64 + step1[5] * cospi_22_64));
    out[7]  = static_cast<int16_t>(dct_const_round_shift_dev(step1[1] * -cospi_18_64 + step1[6] * cospi_14_64));
    out[15] = static_cast<int16_t>(dct_const_round_shift_dev(step1[0] * -cospi_2_64  + step1[7] * cospi_30_64));
}

__device__ inline void dev_fadst16_1d(const int32_t* input, int32_t* output) {
    // Note: identical 1D orthonormal butterfly to iadst16 in VP9 (vp9_dct.c:346)
    int16_t in16[16], out16[16];
    for (int i = 0; i < 16; ++i) in16[i] = static_cast<int16_t>(input[i]);
    dev_iadst16(in16, out16);
    for (int i = 0; i < 16; ++i) output[i] = out16[i];
}

__device__ inline void dev_fht16x16(const int16_t* diff, int16_t* coeff, int stride, uint8_t tx_type) {
    if (tx_type == VP9_DCT_DCT) {
        // Exact vpx_fdct16x16_c (note (in_low + 1) >> 2 between passes!)
        int16_t inter[256];
        int32_t tin[16], tout[16];
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) tin[j] = int32_t(diff[j * stride + i]) * 4;
            dev_fdct16_1d(tin, tout);
            for (int j = 0; j < 16; ++j) inter[i * 16 + j] = static_cast<int16_t>(tout[j]);
        }
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) tin[j] = (int32_t(inter[j * 16 + i]) + 1) >> 2;
            dev_fdct16_1d(tin, tout);
            for (int j = 0; j < 16; ++j) coeff[i * 16 + j] = static_cast<int16_t>(tout[j]);
        }
    } else {
        int32_t out[256], tin[16], tout[16];
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) tin[j] = int32_t(diff[j * stride + i]) * 4;
            if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST) dev_fadst16_1d(tin, tout);
            else dev_fdct16_1d(tin, tout);
            for (int j = 0; j < 16; ++j) out[j * 16 + i] = (tout[j] + 1 + (tout[j] < 0)) >> 2;
        }
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) tin[j] = out[i * 16 + j];
            if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST) dev_fadst16_1d(tin, tout);
            else dev_fdct16_1d(tin, tout);
            for (int j = 0; j < 16; ++j) coeff[i * 16 + j] = static_cast<int16_t>(tout[j]);
        }
    }
}

__device__ inline void dev_fdct32_1d(const int32_t* input, int32_t* output) {
    int32_t step[32];
    for (int i = 0; i < 16; ++i) {
        step[i]      = input[i] + input[31 - i];
        step[16 + i] = -input[16 + i] + input[15 - i];
    }
    for (int i = 0; i < 8; ++i) {
        output[i]     = step[i] + step[15 - i];
        output[8 + i] = -step[8 + i] + step[7 - i];
    }
    for (int i = 16; i < 20; ++i) output[i] = step[i];
    for (int i = 0; i < 4; ++i) {
        output[20 + i] = dct_const_round_shift_dev((-step[20 + i] + step[27 - i]) * cospi_16_64);
        output[24 + i] = dct_const_round_shift_dev(( step[24 + i] + step[23 - i]) * cospi_16_64);
    }
    for (int i = 28; i < 32; ++i) output[i] = step[i];

    // Stage 3
    for (int i = 0; i < 4; ++i) {
        step[i]     = output[i] + output[7 - i];
        step[4 + i] = -output[4 + i] + output[3 - i];
    }
    step[8] = output[8]; step[9] = output[9];
    step[10] = dct_const_round_shift_dev((-output[10] + output[13]) * cospi_16_64);
    step[11] = dct_const_round_shift_dev((-output[11] + output[12]) * cospi_16_64);
    step[12] = dct_const_round_shift_dev(( output[12] + output[11]) * cospi_16_64);
    step[13] = dct_const_round_shift_dev(( output[13] + output[10]) * cospi_16_64);
    step[14] = output[14]; step[15] = output[15];

    for (int i = 0; i < 4; ++i) {
        step[16 + i] = output[16 + i] + output[23 - i];
        step[20 + i] = -output[20 + i] + output[19 - i];
        step[24 + i] = -output[24 + i] + output[31 - i];
        step[28 + i] = output[28 + i] + output[27 - i];
    }

    // Stage 4
    output[0] = step[0] + step[3]; output[1] = step[1] + step[2];
    output[2] = -step[2] + step[1]; output[3] = -step[3] + step[0];
    output[4] = step[4];
    output[5] = dct_const_round_shift_dev((-step[5] + step[6]) * cospi_16_64);
    output[6] = dct_const_round_shift_dev(( step[6] + step[5]) * cospi_16_64);
    output[7] = step[7];
    output[8] = step[8] + step[11]; output[9] = step[9] + step[10];
    output[10] = -step[10] + step[9]; output[11] = -step[11] + step[8];
    output[12] = -step[12] + step[15]; output[13] = -step[13] + step[14];
    output[14] = step[14] + step[13]; output[15] = step[15] + step[12];

    output[16] = step[16]; output[17] = step[17];
    output[18] = dct_const_round_shift_dev(step[18] * -cospi_8_64  + step[29] * cospi_24_64);
    output[19] = dct_const_round_shift_dev(step[19] * -cospi_8_64  + step[28] * cospi_24_64);
    output[20] = dct_const_round_shift_dev(step[20] * -cospi_24_64 + step[27] * -cospi_8_64);
    output[21] = dct_const_round_shift_dev(step[21] * -cospi_24_64 + step[26] * -cospi_8_64);
    output[22] = step[22]; output[23] = step[23];
    output[24] = step[24]; output[25] = step[25];
    output[26] = dct_const_round_shift_dev(step[26] * cospi_24_64 + step[21] * -cospi_8_64);
    output[27] = dct_const_round_shift_dev(step[27] * cospi_24_64 + step[20] * -cospi_8_64);
    output[28] = dct_const_round_shift_dev(step[28] * cospi_8_64  + step[19] * cospi_24_64);
    output[29] = dct_const_round_shift_dev(step[29] * cospi_8_64  + step[18] * cospi_24_64);
    output[30] = step[30]; output[31] = step[31];

    // Stage 5
    step[0] = dct_const_round_shift_dev(( output[0] + output[1]) * cospi_16_64);
    step[1] = dct_const_round_shift_dev((-output[1] + output[0]) * cospi_16_64);
    step[2] = dct_const_round_shift_dev(output[2] * cospi_24_64 + output[3] * cospi_8_64);
    step[3] = dct_const_round_shift_dev(output[3] * cospi_24_64 - output[2] * cospi_8_64);
    step[4] = output[4] + output[5]; step[5] = -output[5] + output[4];
    step[6] = -output[6] + output[7]; step[7] = output[7] + output[6];
    step[8] = output[8];
    step[9]  = dct_const_round_shift_dev(output[9]  * -cospi_8_64  + output[14] * cospi_24_64);
    step[10] = dct_const_round_shift_dev(output[10] * -cospi_24_64 + output[13] * -cospi_8_64);
    step[11] = output[11]; step[12] = output[12];
    step[13] = dct_const_round_shift_dev(output[13] * cospi_24_64 + output[10] * -cospi_8_64);
    step[14] = dct_const_round_shift_dev(output[14] * cospi_8_64  + output[9]  * cospi_24_64);
    step[15] = output[15];

    for (int k = 16; k < 32; k += 8) {
        step[k + 0] = output[k + 0] + output[k + 3];
        step[k + 1] = output[k + 1] + output[k + 2];
        step[k + 2] = -output[k + 2] + output[k + 1];
        step[k + 3] = -output[k + 3] + output[k + 0];
        step[k + 4] = -output[k + 4] + output[k + 7];
        step[k + 5] = -output[k + 5] + output[k + 6];
        step[k + 6] = output[k + 6] + output[k + 5];
        step[k + 7] = output[k + 7] + output[k + 4];
    }

    // Stage 6
    output[0] = step[0]; output[1] = step[1]; output[2] = step[2]; output[3] = step[3];
    output[4] = dct_const_round_shift_dev(step[4] * cospi_28_64 + step[7] * cospi_4_64);
    output[5] = dct_const_round_shift_dev(step[5] * cospi_12_64 + step[6] * cospi_20_64);
    output[6] = dct_const_round_shift_dev(step[6] * cospi_12_64 + step[5] * -cospi_20_64);
    output[7] = dct_const_round_shift_dev(step[7] * cospi_28_64 + step[4] * -cospi_4_64);
    for (int k = 8; k < 16; k += 4) {
        output[k + 0] = step[k + 0] + step[k + 1];
        output[k + 1] = -step[k + 1] + step[k + 0];
        output[k + 2] = -step[k + 2] + step[k + 3];
        output[k + 3] = step[k + 3] + step[k + 2];
    }
    output[16] = step[16];
    output[17] = dct_const_round_shift_dev(step[17] * -cospi_4_64  + step[30] * cospi_28_64);
    output[18] = dct_const_round_shift_dev(step[18] * -cospi_28_64 + step[29] * -cospi_4_64);
    output[19] = step[19]; output[20] = step[20];
    output[21] = dct_const_round_shift_dev(step[21] * -cospi_20_64 + step[26] * cospi_12_64);
    output[22] = dct_const_round_shift_dev(step[22] * -cospi_12_64 + step[25] * -cospi_20_64);
    output[23] = step[23]; output[24] = step[24];
    output[25] = dct_const_round_shift_dev(step[25] * cospi_12_64 + step[22] * -cospi_20_64);
    output[26] = dct_const_round_shift_dev(step[26] * cospi_20_64 + step[21] * cospi_12_64);
    output[27] = step[27]; output[28] = step[28];
    output[29] = dct_const_round_shift_dev(step[29] * cospi_28_64 + step[18] * -cospi_4_64);
    output[30] = dct_const_round_shift_dev(step[30] * cospi_4_64  + step[17] * cospi_28_64);
    output[31] = step[31];

    // Stage 7
    for (int i = 0; i < 8; ++i) step[i] = output[i];
    step[8]  = dct_const_round_shift_dev(output[8]  * cospi_30_64 + output[15] * cospi_2_64);
    step[9]  = dct_const_round_shift_dev(output[9]  * cospi_14_64 + output[14] * cospi_18_64);
    step[10] = dct_const_round_shift_dev(output[10] * cospi_22_64 + output[13] * cospi_10_64);
    step[11] = dct_const_round_shift_dev(output[11] * cospi_6_64  + output[12] * cospi_26_64);
    step[12] = dct_const_round_shift_dev(output[12] * cospi_6_64  + output[11] * -cospi_26_64);
    step[13] = dct_const_round_shift_dev(output[13] * cospi_22_64 + output[10] * -cospi_10_64);
    step[14] = dct_const_round_shift_dev(output[14] * cospi_14_64 + output[9]  * -cospi_18_64);
    step[15] = dct_const_round_shift_dev(output[15] * cospi_30_64 + output[8]  * -cospi_2_64);

    for (int k = 16; k < 32; k += 4) {
        step[k + 0] = output[k + 0] + output[k + 1];
        step[k + 1] = -output[k + 1] + output[k + 0];
        step[k + 2] = -output[k + 2] + output[k + 3];
        step[k + 3] = output[k + 3] + output[k + 2];
    }

    // Final bit-reversed stage
    output[0]  = step[0];  output[16] = step[1];  output[8]  = step[2];  output[24] = step[3];
    output[4]  = step[4];  output[20] = step[5];  output[12] = step[6];  output[28] = step[7];
    output[2]  = step[8];  output[18] = step[9];  output[10] = step[10]; output[26] = step[11];
    output[6]  = step[12]; output[22] = step[13]; output[14] = step[14]; output[30] = step[15];

    output[1]  = dct_const_round_shift_dev(step[16] * cospi_31_64 + step[31] * cospi_1_64);
    output[17] = dct_const_round_shift_dev(step[17] * cospi_15_64 + step[30] * cospi_17_64);
    output[9]  = dct_const_round_shift_dev(step[18] * cospi_23_64 + step[29] * cospi_9_64);
    output[25] = dct_const_round_shift_dev(step[19] * cospi_7_64  + step[28] * cospi_25_64);
    output[5]  = dct_const_round_shift_dev(step[20] * cospi_27_64 + step[27] * cospi_5_64);
    output[21] = dct_const_round_shift_dev(step[21] * cospi_11_64 + step[26] * cospi_21_64);
    output[13] = dct_const_round_shift_dev(step[22] * cospi_19_64 + step[25] * cospi_13_64);
    output[29] = dct_const_round_shift_dev(step[23] * cospi_3_64  + step[24] * cospi_29_64);
    output[3]  = dct_const_round_shift_dev(step[24] * cospi_3_64  + step[23] * -cospi_29_64);
    output[19] = dct_const_round_shift_dev(step[25] * cospi_19_64 + step[22] * -cospi_13_64);
    output[11] = dct_const_round_shift_dev(step[26] * cospi_11_64 + step[21] * -cospi_21_64);
    output[27] = dct_const_round_shift_dev(step[27] * cospi_27_64 + step[20] * -cospi_5_64);
    output[7]  = dct_const_round_shift_dev(step[28] * cospi_7_64  + step[19] * -cospi_25_64);
    output[23] = dct_const_round_shift_dev(step[29] * cospi_23_64 + step[18] * -cospi_9_64);
    output[15] = dct_const_round_shift_dev(step[30] * cospi_15_64 + step[17] * -cospi_17_64);
    output[31] = dct_const_round_shift_dev(step[31] * cospi_31_64 + step[16] * -cospi_1_64);
}

__device__ inline void dev_fdct32x32(const int16_t* diff, int16_t* coeff, int stride) {
    int32_t out[1024], tin[32], tout[32];
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) tin[j] = int32_t(diff[j * stride + i]) * 4;
        dev_fdct32_1d(tin, tout);
        for (int j = 0; j < 32; ++j) out[j * 32 + i] = (tout[j] + 1 + (tout[j] > 0)) >> 2;
    }
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) tin[j] = out[i * 32 + j];
        dev_fdct32_1d(tin, tout);
        for (int j = 0; j < 32; ++j) coeff[i * 32 + j] = static_cast<int16_t>((tout[j] + 1 + (tout[j] < 0)) >> 2);
    }
}

// ============================================================================
// 3. Bit-Exact VP9 8-Tap Subpixel Motion Compensation (vpx_convolve.c + reconinter.c)
// ============================================================================

// Clamps 1/8-pel luma MV to VP9 UMV border and converts to 1/16-pel (q4) plane MV
__device__ inline void dev_clamp_mv_to_umv_border_sb(
    int mi_row, int mi_col, int mi_rows, int mi_cols,
    int bw_mi, int bh_mi,
    int bw_px, int bh_px,
    int ss_x, int ss_y,
    int16_t src_mv_row_q3, int16_t src_mv_col_q3,
    int& out_mv_row_q4, int& out_mv_col_q4)
{
    const int mb_to_top_edge    = -((mi_row * 8) * 8);
    const int mb_to_bottom_edge =  ((mi_rows - bh_mi - mi_row) * 8) * 8;
    const int mb_to_left_edge   = -((mi_col * 8) * 8);
    const int mb_to_right_edge  =  ((mi_cols - bw_mi - mi_col) * 8) * 8;

    const int spel_left   = (4 + bw_px) << 4;
    const int spel_right  = spel_left - 16;
    const int spel_top    = (4 + bh_px) << 4;
    const int spel_bottom = spel_top - 16;

    int row_q4 = static_cast<int16_t>(src_mv_row_q3 * (1 << (1 - ss_y)));
    int col_q4 = static_cast<int16_t>(src_mv_col_q3 * (1 << (1 - ss_x)));

    const int min_col = mb_to_left_edge   * (1 << (1 - ss_x)) - spel_left;
    const int max_col = mb_to_right_edge  * (1 << (1 - ss_x)) + spel_right;
    const int min_row = mb_to_top_edge    * (1 << (1 - ss_y)) - spel_top;
    const int max_row = mb_to_bottom_edge * (1 << (1 - ss_y)) + spel_bottom;

    out_mv_col_q4 = clamp_int_dev(col_q4, min_col, max_col);
    out_mv_row_q4 = clamp_int_dev(row_q4, min_row, max_row);
}

// Bit-exact 2D 8-tap subpixel convolution with intermediate uint8_t horizontal rounding!
// Note: max block size is 64x64; horiz_tmp requires (h + 7) * w bytes (max 71 * 64 = 4544 B)
__device__ inline void dev_convolve8_block(
    const uint8_t* ref_plane_origin, int ref_stride,
    int block_x, int block_y,
    int w, int h,
    int mv_row_q4, int mv_col_q4,
    uint8_t filter_idx,
    uint8_t* dst, int dst_stride)
{
    const int subpel_x = mv_col_q4 & 15;
    const int subpel_y = mv_row_q4 & 15;
    const uint8_t* pre = ref_plane_origin
        + (block_y + (mv_row_q4 >> 4)) * ref_stride
        + (block_x + (mv_col_q4 >> 4));

    if (subpel_x == 0 && subpel_y == 0) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                dst[y * dst_stride + x] = pre[y * ref_stride + x];
            }
        }
        return;
    }

    const int16_t* fx = kVp9InterpKernels[filter_idx & 3][subpel_x];
    const int16_t* fy = kVp9InterpKernels[filter_idx & 3][subpel_y];

    if (subpel_y == 0) {
        for (int y = 0; y < h; ++y) {
            const uint8_t* srow = pre + y * ref_stride;
            for (int x = 0; x < w; ++x) {
                int32_t sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum += int32_t(srow[x - 3 + k]) * fx[k];
                }
                dst[y * dst_stride + x] = clip_pixel_dev(round_power_of_two(sum, 7));
            }
        }
        return;
    }

    if (subpel_x == 0) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int32_t sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum += int32_t(pre[(y - 3 + k) * ref_stride + x]) * fy[k];
                }
                dst[y * dst_stride + x] = clip_pixel_dev(round_power_of_two(sum, 7));
            }
        }
        return;
    }

    // Separable 2D pass: process in 16-wide strips so intermediate buffer stays tiny in registers/L1!
    uint8_t temp[(64 + 7) * 16];
    const int inter_h = h + 7;
    for (int x0 = 0; x0 < w; x0 += 16) {
        const int sw = (w - x0 < 16) ? (w - x0) : 16;
        for (int y = 0; y < inter_h; ++y) {
            const uint8_t* srow = pre + (y - 3) * ref_stride + x0;
            for (int x = 0; x < sw; ++x) {
                int32_t sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum += int32_t(srow[x - 3 + k]) * fx[k];
                }
                temp[y * 16 + x] = clip_pixel_dev(round_power_of_two(sum, 7));
            }
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < sw; ++x) {
                int32_t sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum += int32_t(temp[(y + k) * 16 + x]) * fy[k];
                }
                dst[y * dst_stride + x0 + x] = clip_pixel_dev(round_power_of_two(sum, 7));
            }
        }
    }
}

// ============================================================================
// 4. Bit-Exact VP9 Intra Prediction (matching vp9_reconintra.c & intrapred.c)
// ============================================================================

__device__ __forceinline__ uint8_t avg2_u8(int a, int b) {
    return static_cast<uint8_t>((a + b + 1) >> 1);
}

__device__ __forceinline__ uint8_t avg3_u8(int a, int b, int c) {
    return static_cast<uint8_t>((a + 2 * b + c + 2) >> 2);
}

// Normative VP9 intra prediction for one TX block at plane pixel coordinates (x0, y0)
__device__ inline void dev_predict_intra_block(
    const uint8_t* recon_plane, int recon_stride,
    uint8_t* dst, int dst_stride,
    int frame_width, int frame_height, // Note: aligned y_width (mi_cols*8) or uv_width (mi_cols*4)!
    int mb_to_right_edge, int mb_to_bottom_edge,
    bool up_available, bool left_available, bool right_available,
    int x0, int y0,
    uint8_t tx_size, uint8_t mode)
{
    const int bs = 4 << tx_size;
    const uint8_t* ref = recon_plane + y0 * recon_stride + x0;

    uint8_t left_col[32];
    uint8_t above_buf[80];
    uint8_t* above = above_buf + 16;

    // 1. Border extension flags matching extend_modes[] in vp9_reconintra.c
    const bool need_left = (mode == VP9_DC_PRED || mode == VP9_H_PRED || mode == VP9_D135_PRED ||
                            mode == VP9_D117_PRED || mode == VP9_D153_PRED || mode == VP9_D207_PRED ||
                            mode == VP9_TM_PRED);
    const bool need_above = (mode == VP9_DC_PRED || mode == VP9_V_PRED || mode == VP9_D135_PRED ||
                             mode == VP9_D117_PRED || mode == VP9_D153_PRED || mode == VP9_TM_PRED);
    const bool need_aboveright = (mode == VP9_D45_PRED || mode == VP9_D63_PRED);

    if (need_left) {
        if (left_available) {
            if (mb_to_bottom_edge < 0 && y0 + bs > frame_height) {
                const int ext_b = clamp_int_dev(frame_height - y0, 1, bs);
                for (int i = 0; i < ext_b; ++i) left_col[i] = ref[i * recon_stride - 1];
                for (int i = ext_b; i < bs; ++i) left_col[i] = ref[(ext_b - 1) * recon_stride - 1];
            } else {
                for (int i = 0; i < bs; ++i) left_col[i] = ref[i * recon_stride - 1];
            }
        } else {
            for (int i = 0; i < bs; ++i) left_col[i] = 129;
        }
    }

    if (need_above) {
        if (up_available) {
            const uint8_t* above_ref = ref - recon_stride;
            if (mb_to_right_edge < 0 && x0 + bs > frame_width) {
                const int r = clamp_int_dev(frame_width - x0, 1, bs);
                for (int i = 0; i < r; ++i) above[i] = above_ref[i];
                for (int i = r; i < bs; ++i) above[i] = above[r - 1];
            } else {
                for (int i = 0; i < bs; ++i) above[i] = above_ref[i];
            }
            above[-1] = left_available ? above_ref[-1] : 129;
        } else {
            for (int i = 0; i < bs; ++i) above[i] = 127;
            above[-1] = 127;
        }
    }

    if (need_aboveright) {
        if (up_available) {
            const uint8_t* above_ref = ref - recon_stride;
            if (mb_to_right_edge < 0) {
                if (x0 + 2 * bs <= frame_width) {
                    if (right_available && bs == 4) {
                        for (int i = 0; i < 2 * bs; ++i) above[i] = above_ref[i];
                    } else {
                        for (int i = 0; i < bs; ++i) above[i] = above_ref[i];
                        for (int i = bs; i < 2 * bs; ++i) above[i] = above[bs - 1];
                    }
                } else if (x0 + bs <= frame_width) {
                    if (right_available && bs == 4) {
                        const int r = frame_width - x0;
                        for (int i = 0; i < r; ++i) above[i] = above_ref[i];
                        for (int i = r; i < 2 * bs; ++i) above[i] = above[r - 1];
                    } else {
                        for (int i = 0; i < bs; ++i) above[i] = above_ref[i];
                        for (int i = bs; i < 2 * bs; ++i) above[i] = above[bs - 1];
                    }
                } else {
                    const int r = clamp_int_dev(frame_width - x0, 1, 2 * bs);
                    for (int i = 0; i < r; ++i) above[i] = above_ref[i];
                    for (int i = r; i < 2 * bs; ++i) above[i] = above[r - 1];
                }
            } else {
                for (int i = 0; i < bs; ++i) above[i] = above_ref[i];
                if (bs == 4 && right_available) {
                    for (int i = bs; i < 2 * bs; ++i) above[i] = above_ref[i];
                } else {
                    for (int i = bs; i < 2 * bs; ++i) above[i] = above[bs - 1];
                }
            }
            above[-1] = left_available ? above_ref[-1] : 129;
        } else {
            for (int i = 0; i < 2 * bs; ++i) above[i] = 127;
            above[-1] = 127;
        }
    }

    // 2. Execute exact VP9 predictor
    switch (mode) {
        case VP9_DC_PRED: {
            uint8_t dc_val = 128;
            if (left_available && up_available) {
                int sum = 0;
                for (int i = 0; i < bs; ++i) sum += int(above[i]) + int(left_col[i]);
                dc_val = static_cast<uint8_t>((sum + bs) / (2 * bs));
            } else if (left_available) {
                int sum = 0;
                for (int i = 0; i < bs; ++i) sum += int(left_col[i]);
                dc_val = static_cast<uint8_t>((sum + (bs >> 1)) / bs);
            } else if (up_available) {
                int sum = 0;
                for (int i = 0; i < bs; ++i) sum += int(above[i]);
                dc_val = static_cast<uint8_t>((sum + (bs >> 1)) / bs);
            }
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c) dst[r * dst_stride + c] = dc_val;
            break;
        }
        case VP9_V_PRED:
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c) dst[r * dst_stride + c] = above[c];
            break;
        case VP9_H_PRED:
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c) dst[r * dst_stride + c] = left_col[r];
            break;
        case VP9_TM_PRED: {
            const int tl = above[-1];
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c)
                    dst[r * dst_stride + c] = clip_pixel_dev(int(left_col[r]) + int(above[c]) - tl);
            break;
        }
        case VP9_D45_PRED: {
            if (bs == 4) {
                const int A = above[0], B = above[1], C = above[2], D = above[3];
                const int E = above[4], F = above[5], G = above[6], H = above[7];
                dst[0 * dst_stride + 0] = avg3_u8(A, B, C);
                dst[0 * dst_stride + 1] = dst[1 * dst_stride + 0] = avg3_u8(B, C, D);
                dst[0 * dst_stride + 2] = dst[1 * dst_stride + 1] = dst[2 * dst_stride + 0] = avg3_u8(C, D, E);
                dst[0 * dst_stride + 3] = dst[1 * dst_stride + 2] = dst[2 * dst_stride + 1] = dst[3 * dst_stride + 0] = avg3_u8(D, E, F);
                dst[1 * dst_stride + 3] = dst[2 * dst_stride + 2] = dst[3 * dst_stride + 1] = avg3_u8(E, F, G);
                dst[2 * dst_stride + 3] = dst[3 * dst_stride + 2] = avg3_u8(F, G, H);
                dst[3 * dst_stride + 3] = static_cast<uint8_t>(H);
            } else {
                const uint8_t ar = above[bs - 1];
                for (int x = 0; x < bs - 1; ++x) dst[x] = avg3_u8(above[x], above[x + 1], above[x + 2]);
                dst[bs - 1] = ar;
                for (int r = 1; r < bs; ++r) {
                    int size = bs - 1 - r;
                    for (int c = 0; c < size; ++c) dst[r * dst_stride + c] = dst[r + c];
                    for (int c = size; c < bs; ++c) dst[r * dst_stride + c] = ar;
                }
            }
            break;
        }
        case VP9_D63_PRED: {
            if (bs == 4) {
                const int A = above[0], B = above[1], C = above[2], D = above[3];
                const int E = above[4], F = above[5], G = above[6];
                dst[0 * dst_stride + 0] = avg2_u8(A, B);
                dst[0 * dst_stride + 1] = dst[2 * dst_stride + 0] = avg2_u8(B, C);
                dst[0 * dst_stride + 2] = dst[2 * dst_stride + 1] = avg2_u8(C, D);
                dst[0 * dst_stride + 3] = dst[2 * dst_stride + 2] = avg2_u8(D, E);
                dst[2 * dst_stride + 3] = avg2_u8(E, F);
                dst[1 * dst_stride + 0] = avg3_u8(A, B, C);
                dst[1 * dst_stride + 1] = dst[3 * dst_stride + 0] = avg3_u8(B, C, D);
                dst[1 * dst_stride + 2] = dst[3 * dst_stride + 1] = avg3_u8(C, D, E);
                dst[1 * dst_stride + 3] = dst[3 * dst_stride + 2] = avg3_u8(D, E, F);
                dst[3 * dst_stride + 3] = avg3_u8(E, F, G);
            } else {
                for (int c = 0; c < bs; ++c) {
                    dst[c]              = avg2_u8(above[c], above[c + 1]);
                    dst[dst_stride + c] = avg3_u8(above[c], above[c + 1], above[c + 2]);
                }
                for (int r = 2, size = bs - 2; r < bs; r += 2, --size) {
                    for (int c = 0; c < size; ++c) {
                        dst[(r + 0) * dst_stride + c] = dst[(r >> 1) + c];
                        dst[(r + 1) * dst_stride + c] = dst[dst_stride + (r >> 1) + c];
                    }
                    for (int c = size; c < bs; ++c) {
                        dst[(r + 0) * dst_stride + c] = above[bs - 1];
                        dst[(r + 1) * dst_stride + c] = above[bs - 1];
                    }
                }
            }
            break;
        }
        case VP9_D135_PRED: {
            uint8_t border[63];
            for (int i = 0; i < bs - 2; ++i)
                border[i] = avg3_u8(left_col[bs - 3 - i], left_col[bs - 2 - i], left_col[bs - 1 - i]);
            border[bs - 2] = avg3_u8(above[-1], left_col[0], left_col[1]);
            border[bs - 1] = avg3_u8(left_col[0], above[-1], above[0]);
            border[bs + 0] = avg3_u8(above[-1], above[0], above[1]);
            for (int i = 0; i < bs - 2; ++i)
                border[bs + 1 + i] = avg3_u8(above[i], above[i + 1], above[i + 2]);
            for (int r = 0; r < bs; ++r)
                for (int c = 0; c < bs; ++c)
                    dst[r * dst_stride + c] = border[bs - 1 - r + c];
            break;
        }
        case VP9_D117_PRED: {
            for (int c = 0; c < bs; ++c) dst[c] = avg2_u8(above[c - 1], above[c]);
            dst[dst_stride + 0] = avg3_u8(left_col[0], above[-1], above[0]);
            for (int c = 1; c < bs; ++c) dst[dst_stride + c] = avg3_u8(above[c - 2], above[c - 1], above[c]);
            dst[2 * dst_stride + 0] = avg3_u8(above[-1], left_col[0], left_col[1]);
            for (int r = 3; r < bs; ++r) dst[r * dst_stride + 0] = avg3_u8(left_col[r - 3], left_col[r - 2], left_col[r - 1]);
            for (int r = 2; r < bs; ++r)
                for (int c = 1; c < bs; ++c)
                    dst[r * dst_stride + c] = dst[(r - 2) * dst_stride + c - 1];
            break;
        }
        case VP9_D153_PRED: {
            dst[0] = avg2_u8(above[-1], left_col[0]);
            for (int r = 1; r < bs; ++r) dst[r * dst_stride + 0] = avg2_u8(left_col[r - 1], left_col[r]);
            dst[1] = avg3_u8(left_col[0], above[-1], above[0]);
            dst[dst_stride + 1] = avg3_u8(above[-1], left_col[0], left_col[1]);
            for (int r = 2; r < bs; ++r) dst[r * dst_stride + 1] = avg3_u8(left_col[r - 2], left_col[r - 1], left_col[r]);
            for (int c = 2; c < bs; ++c) dst[c] = avg3_u8(above[c - 3], above[c - 2], above[c - 1]);
            for (int r = 1; r < bs; ++r)
                for (int c = 2; c < bs; ++c)
                    dst[r * dst_stride + c] = dst[(r - 1) * dst_stride + c - 2];
            break;
        }
        case VP9_D207_PRED:
        default: {
            for (int r = 0; r < bs - 1; ++r) dst[r * dst_stride + 0] = avg2_u8(left_col[r], left_col[r + 1]);
            dst[(bs - 1) * dst_stride + 0] = left_col[bs - 1];
            for (int r = 0; r < bs - 2; ++r) dst[r * dst_stride + 1] = avg3_u8(left_col[r], left_col[r + 1], left_col[r + 2]);
            dst[(bs - 2) * dst_stride + 1] = avg3_u8(left_col[bs - 2], left_col[bs - 1], left_col[bs - 1]);
            dst[(bs - 1) * dst_stride + 1] = left_col[bs - 1];
            for (int c = 2; c < bs; ++c) dst[(bs - 1) * dst_stride + c] = left_col[bs - 1];
            for (int r = bs - 2; r >= 0; --r)
                for (int c = 2; c < bs; ++c)
                    dst[r * dst_stride + c] = dst[(r + 1) * dst_stride + c - 2];
            break;
        }
    }
}

// ============================================================================
// 5. Harmonic Deadzone Quantization + Exact VP9 Dequantization + Rate Proxy
// ============================================================================

// Quantizes N_coeffs (16, 64, 256, 1024), computes exact VP9 dqcoeff (including
// TX_32X32 half-step!), counts nonzeros, and estimates VP9 entropy bits!
__device__ inline float dev_quantize_and_dequant(
    const int16_t* coeff,
    int n_coeffs,
    uint8_t tx_size,
    int16_t dc_dequant,
    int16_t ac_dequant,
    uint16_t dc_round_permille,
    uint16_t ac_round_permille,
    int16_t* out_qcoeff,
    int16_t* out_dqcoeff,
    uint16_t& out_nonzero_cnt)
{
    // Note: For TX_32X32 ONLY, VP9 dequantizes via (qcoeff * dequant) / 2!
    const bool is_32x32 = (tx_size == VP9_TX_32X32);
    const int32_t qstep_dc = is_32x32 ? max(1, int32_t(dc_dequant) / 2) : max(1, int32_t(dc_dequant));
    const int32_t qstep_ac = is_32x32 ? max(1, int32_t(ac_dequant) / 2) : max(1, int32_t(ac_dequant));

    const int32_t bias_dc = (qstep_dc * int32_t(dc_round_permille) + 500) / 1000;
    const int32_t bias_ac = (qstep_ac * int32_t(ac_round_permille) + 500) / 1000;

    uint16_t nz = 0;
    int last_nz = -1;
    float est_bits = 0.75f; // base EOB token cost

    for (int i = 0; i < n_coeffs; ++i) {
        const int32_t c = coeff[i];
        const int32_t abs_c = c < 0 ? -c : c;
        const int32_t qs = (i == 0) ? qstep_dc : qstep_ac;
        const int32_t rb = (i == 0) ? bias_dc  : bias_ac;

        int32_t q = (abs_c + rb) / qs;
        if (q > 32767) q = 32767;
        const int16_t signed_q = static_cast<int16_t>(c < 0 ? -q : q);

        if (out_qcoeff) out_qcoeff[i] = signed_q;
        if (out_dqcoeff) {
            const int32_t dq_raw = int32_t(signed_q) * int32_t(i == 0 ? dc_dequant : ac_dequant);
            out_dqcoeff[i] = static_cast<int16_t>(is_32x32 ? (dq_raw / 2) : dq_raw);
        }

        if (q != 0) {
            ++nz;
            last_nz = i;
            // Accurate VP9 Pareto token bit-rate estimator:
            //   sign bit (1.0) + level magnitude bits (1.65 + 2.0 * log2(|q|))
            const float mag_bits = (q == 1) ? 2.4f : (3.5f + 1.85f * __log2f(static_cast<float>(q)));
            est_bits += mag_bits;
        }
    }

    out_nonzero_cnt = nz;
    if (nz == 0) return 0.35f; // skip / immediate EOB_TOKEN
    // Add zero-run cost proportional to sparsity up to last_nz
    const int zero_cnt = (last_nz + 1) - int(nz);
    est_bits += 0.52f * static_cast<float>(zero_cnt);
    return est_bits;
}

// ============================================================================
// 6. Cooperative 64-Thread CTA Zero-Local-Spill VP9 DSP Helpers (blockDim.x == 64)
// ============================================================================

__device__ inline void dev_convolve8_cta64(
    int tid,
    const uint8_t* ref_plane_origin, int ref_stride,
    int block_x, int block_y,
    int w, int h,
    int mv_row_q4, int mv_col_q4,
    uint8_t filter_idx,
    uint8_t* dst, int dst_stride,
    uint8_t* smem_horiz /* >= 71 * 64 = 4544 B in __shared__ */)
{
    const int subpel_x = mv_col_q4 & 15;
    const int subpel_y = mv_row_q4 & 15;
    const uint8_t* pre = ref_plane_origin
        + (block_y + (mv_row_q4 >> 4)) * ref_stride
        + (block_x + (mv_col_q4 >> 4));

    if (subpel_x == 0 && subpel_y == 0) {
        const int count = h * w;
        for (int idx = tid; idx < count; idx += 64) {
            const int y = idx / w;
            const int x = idx % w;
            dst[y * dst_stride + x] = pre[y * ref_stride + x];
        }
        __syncthreads();
        return;
    }

    const int16_t* fx = kVp9InterpKernels[filter_idx & 3][subpel_x];
    const int16_t* fy = kVp9InterpKernels[filter_idx & 3][subpel_y];

    if (subpel_y == 0) {
        const int count = h * w;
        for (int idx = tid; idx < count; idx += 64) {
            const int y = idx / w;
            const int x = idx % w;
            const uint8_t* srow = pre + y * ref_stride;
            int32_t sum = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum += int32_t(srow[x - 3 + k]) * fx[k];
            }
            dst[y * dst_stride + x] = clip_pixel_dev(round_power_of_two(sum, 7));
        }
        __syncthreads();
        return;
    }

    if (subpel_x == 0) {
        const int count = h * w;
        for (int idx = tid; idx < count; idx += 64) {
            const int y = idx / w;
            const int x = idx % w;
            int32_t sum = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum += int32_t(pre[(y - 3 + k) * ref_stride + x]) * fy[k];
            }
            dst[y * dst_stride + x] = clip_pixel_dev(round_power_of_two(sum, 7));
        }
        __syncthreads();
        return;
    }

    const int inter_h = h + 7;
    const int h_count = inter_h * w;
    for (int idx = tid; idx < h_count; idx += 64) {
        const int y = idx / w;
        const int x = idx % w;
        const uint8_t* srow = pre + (y - 3) * ref_stride + x;
        int32_t sum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum += int32_t(srow[k - 3]) * fx[k];
        }
        smem_horiz[y * 64 + x] = clip_pixel_dev(round_power_of_two(sum, 7));
    }
    __syncthreads();

    const int v_count = h * w;
    for (int idx = tid; idx < v_count; idx += 64) {
        const int y = idx / w;
        const int x = idx % w;
        int32_t sum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum += int32_t(smem_horiz[(y + k) * 64 + x]) * fy[k];
        }
        dst[y * dst_stride + x] = clip_pixel_dev(round_power_of_two(sum, 7));
    }
    __syncthreads();
}

__device__ inline void dev_fht_cta64(
    int tid,
    const int16_t* diff, int diff_stride,
    int16_t* coeff,
    uint8_t tx_size, uint8_t tx_type,
    int32_t* smem_i32 /* >= 1024 int32_t = 4096 B in __shared__ */)
{
    switch (tx_size) {
        case VP9_TX_4X4: {
            if (tid < 4) {
                int32_t tin[4], tout[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) tin[j] = int32_t(diff[j * diff_stride + tid]) * 16;
                if (tid == 0 && tin[0]) tin[0] += 1;
                if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST) dev_fadst4_1d(tin, tout);
                else dev_fdct4_1d(tin, tout);
                #pragma unroll
                for (int j = 0; j < 4; ++j) smem_i32[j * 4 + tid] = tout[j];
            }
            __syncthreads();
            if (tid < 4) {
                int32_t tin[4], tout[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) tin[j] = smem_i32[tid * 4 + j];
                if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST) dev_fadst4_1d(tin, tout);
                else dev_fdct4_1d(tin, tout);
                #pragma unroll
                for (int j = 0; j < 4; ++j) coeff[tid * 4 + j] = static_cast<int16_t>((tout[j] + 1) >> 2);
            }
            __syncthreads();
            break;
        }
        case VP9_TX_8X8: {
            if (tid < 8) {
                int32_t tin[8], tout[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) tin[j] = int32_t(diff[j * diff_stride + tid]) * 4;
                if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST) dev_fadst8_1d_exact(tin, tout);
                else dev_fdct8_1d(tin, tout);
                #pragma unroll
                for (int j = 0; j < 8; ++j) smem_i32[j * 8 + tid] = tout[j];
            }
            __syncthreads();
            if (tid < 8) {
                int32_t tin[8], tout[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) tin[j] = smem_i32[tid * 8 + j];
                if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST) dev_fadst8_1d_exact(tin, tout);
                else dev_fdct8_1d(tin, tout);
                if (tx_type == VP9_DCT_DCT) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) coeff[tid * 8 + j] = static_cast<int16_t>(tout[j] / 2);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) coeff[tid * 8 + j] = static_cast<int16_t>((tout[j] + (tout[j] < 0)) >> 1);
                }
            }
            __syncthreads();
            break;
        }
        case VP9_TX_16X16: {
            if (tid < 16) {
                int32_t tin[16], tout[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) tin[j] = int32_t(diff[j * diff_stride + tid]) * 4;
                if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST) dev_fadst16_1d(tin, tout);
                else dev_fdct16_1d(tin, tout);
                if (tx_type == VP9_DCT_DCT) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) smem_i32[j * 16 + tid] = (int32_t(static_cast<int16_t>(tout[j])) + 1) >> 2;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) smem_i32[j * 16 + tid] = (tout[j] + 1 + (tout[j] < 0)) >> 2;
                }
            }
            __syncthreads();
            if (tid < 16) {
                int32_t tin[16], tout[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) tin[j] = smem_i32[tid * 16 + j];
                if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST) dev_fadst16_1d(tin, tout);
                else dev_fdct16_1d(tin, tout);
                #pragma unroll
                for (int j = 0; j < 16; ++j) coeff[tid * 16 + j] = static_cast<int16_t>(tout[j]);
            }
            __syncthreads();
            break;
        }
        default: { // VP9_TX_32X32
            if (tid < 32) {
                int32_t tin[32], tout[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) tin[j] = int32_t(diff[j * diff_stride + tid]) * 4;
                dev_fdct32_1d(tin, tout);
                #pragma unroll
                for (int j = 0; j < 32; ++j) smem_i32[j * 32 + tid] = (tout[j] + 1 + (tout[j] > 0)) >> 2;
            }
            __syncthreads();
            if (tid < 32) {
                int32_t tin[32], tout[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) tin[j] = smem_i32[tid * 32 + j];
                dev_fdct32_1d(tin, tout);
                #pragma unroll
                for (int j = 0; j < 32; ++j) coeff[tid * 32 + j] = static_cast<int16_t>((tout[j] + 1 + (tout[j] < 0)) >> 2);
            }
            __syncthreads();
            break;
        }
    }
}

__device__ inline void dev_iht_add_cta64(
    int tid,
    const int16_t* dqcoeff,
    uint8_t* dest, int dest_stride,
    uint8_t tx_size, uint8_t tx_type,
    int16_t* smem_i16 /* >= 1024 int16_t = 2048 B in __shared__ */)
{
    switch (tx_size) {
        case VP9_TX_4X4: {
            if (tid < 4) {
                if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST)
                    dev_iadst4(dqcoeff + tid * 4, smem_i16 + tid * 4);
                else
                    dev_idct4(dqcoeff + tid * 4, smem_i16 + tid * 4);
            }
            __syncthreads();
            if (tid < 4) {
                int16_t temp_in[4], temp_out[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) temp_in[j] = smem_i16[j * 4 + tid];
                if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST)
                    dev_iadst4(temp_in, temp_out);
                else
                    dev_idct4(temp_in, temp_out);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dest[j * dest_stride + tid] = clip_pixel_add_dev(dest[j * dest_stride + tid], round_power_of_two(temp_out[j], 4));
                }
            }
            __syncthreads();
            break;
        }
        case VP9_TX_8X8: {
            if (tid < 8) {
                if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST)
                    dev_iadst8(dqcoeff + tid * 8, smem_i16 + tid * 8);
                else
                    dev_idct8(dqcoeff + tid * 8, smem_i16 + tid * 8);
            }
            __syncthreads();
            if (tid < 8) {
                int16_t temp_in[8], temp_out[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) temp_in[j] = smem_i16[j * 8 + tid];
                if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST)
                    dev_iadst8(temp_in, temp_out);
                else
                    dev_idct8(temp_in, temp_out);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dest[j * dest_stride + tid] = clip_pixel_add_dev(dest[j * dest_stride + tid], round_power_of_two(temp_out[j], 5));
                }
            }
            __syncthreads();
            break;
        }
        case VP9_TX_16X16: {
            if (tid < 16) {
                if (tx_type == VP9_DCT_ADST || tx_type == VP9_ADST_ADST)
                    dev_iadst16(dqcoeff + tid * 16, smem_i16 + tid * 16);
                else
                    dev_idct16(dqcoeff + tid * 16, smem_i16 + tid * 16);
            }
            __syncthreads();
            if (tid < 16) {
                int16_t temp_in[16], temp_out[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) temp_in[j] = smem_i16[j * 16 + tid];
                if (tx_type == VP9_ADST_DCT || tx_type == VP9_ADST_ADST)
                    dev_iadst16(temp_in, temp_out);
                else
                    dev_idct16(temp_in, temp_out);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    dest[j * dest_stride + tid] = clip_pixel_add_dev(dest[j * dest_stride + tid], round_power_of_two(temp_out[j], 6));
                }
            }
            __syncthreads();
            break;
        }
        default: { // VP9_TX_32X32
            if (tid < 32) {
                int16_t nz = 0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) nz |= dqcoeff[tid * 32 + j];
                if (nz) {
                    dev_idct32(dqcoeff + tid * 32, smem_i16 + tid * 32);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) smem_i16[tid * 32 + j] = 0;
                }
            }
            __syncthreads();
            if (tid < 32) {
                int16_t temp_in[32], temp_out[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) temp_in[j] = smem_i16[j * 32 + tid];
                dev_idct32(temp_in, temp_out);
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    dest[j * dest_stride + tid] = clip_pixel_add_dev(dest[j * dest_stride + tid], round_power_of_two(temp_out[j], 6));
                }
            }
            __syncthreads();
            break;
        }
    }
}

__device__ inline uint16_t dev_quantize_dequant_cta64(
    int tid,
    const int16_t* coeff,
    int n_coeffs,
    uint8_t tx_size,
    int16_t dc_dequant,
    int16_t ac_dequant,
    uint16_t dc_round_permille,
    uint16_t ac_round_permille,
    int16_t* out_qcoeff,
    int16_t* out_dqcoeff,
    uint32_t* smem_warp_sums /* >= 2 uint32_t in __shared__ */)
{
    const bool is_32x32 = (tx_size == VP9_TX_32X32);
    const int32_t qstep_dc = is_32x32 ? max(1, int32_t(dc_dequant) / 2) : max(1, int32_t(dc_dequant));
    const int32_t qstep_ac = is_32x32 ? max(1, int32_t(ac_dequant) / 2) : max(1, int32_t(ac_dequant));

    const int32_t bias_dc = (qstep_dc * int32_t(dc_round_permille) + 500) / 1000;
    const int32_t bias_ac = (qstep_ac * int32_t(ac_round_permille) + 500) / 1000;

    uint32_t local_nz = 0;
    for (int i = tid; i < n_coeffs; i += 64) {
        const int32_t c = coeff[i];
        const int32_t abs_c = c < 0 ? -c : c;
        const int32_t qs = (i == 0) ? qstep_dc : qstep_ac;
        const int32_t rb = (i == 0) ? bias_dc  : bias_ac;

        int32_t q = (abs_c + rb) / qs;
        if (q > 32767) q = 32767;
        const int16_t signed_q = static_cast<int16_t>(c < 0 ? -q : q);

        if (out_qcoeff) out_qcoeff[i] = signed_q;
        if (out_dqcoeff) {
            const int32_t dq_raw = int32_t(signed_q) * int32_t(i == 0 ? dc_dequant : ac_dequant);
            out_dqcoeff[i] = static_cast<int16_t>(is_32x32 ? (dq_raw / 2) : dq_raw);
        }

        if (q != 0) {
            ++local_nz;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_nz += __shfl_down_sync(0xffffffffu, local_nz, offset);
    }
    if ((tid & 31) == 0) {
        smem_warp_sums[tid >> 5] = local_nz;
    }
    __syncthreads();
    const uint16_t total_nz = static_cast<uint16_t>(smem_warp_sums[0] + smem_warp_sums[1]);
    __syncthreads();
    return total_nz;
}

} // namespace cuda_dsp
} // namespace hcdt
