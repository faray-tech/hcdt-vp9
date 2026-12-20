#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4068)
#endif
#include "hcdt/common.hpp"
#include "hcdt/flip_graph_search.hpp"
#include "hcdt/codec_frontend.hpp"
#include "hcdt/quant_segment_dp.hpp"
#include "hcdt/cuda_pipeline.cuh"
#include "hcdt/libvpx_guided_encoder.hpp"
#include "hcdt/transcoder.hpp"
#include "hcdt/vp9_spec_wrapper.hpp"
#include "libvpx_cf_probe.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include "codec_api.h"
#include "codec_app_def.h"
#include "kvazaar.h"
#include "vpx/vpx_encoder.h"
#include "vpx/vp8cx.h"
#if defined(HCDT_HAS_SVT_AV1)
#include "EbSvtAv1Enc.h"
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/opt.h>
}

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace hcdt {

namespace {

static_assert(sizeof(HcdtCfMiCell) == sizeof(LibvpxMiCounterfactual),
              "HcdtCfMiCell must match LibvpxMiCounterfactual binary layout");

std::once_flag g_libvpx_probe_init_once;
std::mutex g_kvazaar_global_mtx;

const char* codec_cache_subdir(SourceCodecKind codec) {
    switch (codec) {
        case SourceCodecKind::H264: return "h264";
        case SourceCodecKind::H265: return "h265";
        case SourceCodecKind::AV1:  return "av1";
        case SourceCodecKind::VP9:  return "vp9";
        case SourceCodecKind::VP8:  return "vp8";
        default:                    return "h264";
    }
}

const char* codec_display_label(SourceCodecKind codec) {
    switch (codec) {
        case SourceCodecKind::H264: return "H.264 (openh264 -> openh264)";
        case SourceCodecKind::H265: return "H.265 (kvazaar -> openhevc)";
        case SourceCodecKind::AV1:  return "AV1 (libsvtav1 -> dav1d)";
        case SourceCodecKind::VP9:  return "VP9 Transrating (libvpx-vp9 -> libvpx)";
        case SourceCodecKind::VP8:  return "VP8 (libvpx-vp8 -> libvpx)";
        default:                    return "H.264 (openh264 -> openh264)";
    }
}

const char* codec_container_ext(SourceCodecKind codec) {
    if (codec == SourceCodecKind::AV1) return ".ivf";
    if (codec == SourceCodecKind::VP9 || codec == SourceCodecKind::VP8) return ".webm";
    return ".mp4";
}

uint8_t qp_band_from_qindex(int qindex) {
    if (qindex <= 82) return 0;
    if (qindex <= 117) return 1;
    if (qindex <= 154) return 2;
    return 3;
}

int snap_qindex_to_probe_cq(int qindex) {
    if (qindex <= 82) return 20;
    if (qindex <= 117) return 28;
    if (qindex <= 154) return 36;
    return 44;
}

std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string expand_env_vars(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (raw[i] == '%') {
            const size_t close = raw.find('%', i + 1);
            if (close != std::string::npos && close > i + 1) {
                const std::string var_name = raw.substr(i + 1, close - i - 1);
                if (const char* val = std::getenv(var_name.c_str())) {
                    out += val;
                } else {
                    out.append(raw, i, close - i + 1);
                }
                i = close + 1;
                continue;
            }
        } else if (raw[i] == '$') {
            if (i + 1 < raw.size() && raw[i + 1] == '{') {
                const size_t close = raw.find('}', i + 2);
                if (close != std::string::npos && close > i + 2) {
                    const std::string var_name = raw.substr(i + 2, close - i - 2);
                    if (const char* val = std::getenv(var_name.c_str())) {
                        out += val;
                    }
                    i = close + 1;
                    continue;
                }
            } else if (i + 1 < raw.size() &&
                       (std::isalpha(static_cast<unsigned char>(raw[i + 1])) || raw[i + 1] == '_')) {
                size_t j = i + 1;
                while (j < raw.size() &&
                       (std::isalnum(static_cast<unsigned char>(raw[j])) || raw[j] == '_')) {
                    ++j;
                }
                const std::string var_name = raw.substr(i + 1, j - i - 1);
                if (const char* val = std::getenv(var_name.c_str())) {
                    out += val;
                }
                i = j;
                continue;
            }
        }
        out.push_back(raw[i]);
        ++i;
    }
    return out;
}

std::string normalize_path_key(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::path norm = std::filesystem::weakly_canonical(p, ec);
    if (ec || norm.empty()) {
        norm = std::filesystem::absolute(p, ec);
        if (ec || norm.empty()) norm = p;
        norm = norm.lexically_normal();
    }
    std::string s = norm.generic_string();
    return to_lower_ascii(std::move(s));
}

uint32_t fnv1a_32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= static_cast<uint32_t>(c);
        h *= 16777619u;
    }
    return h;
}

std::filesystem::path resolve_discovery_cache_base_v3() {
    std::error_code ec;
    std::filesystem::path base = std::filesystem::exists("CMakeCache.txt", ec)
        ? std::filesystem::path("discovery_cache_v3")
        : (std::filesystem::path("build") / "discovery_cache_v3");
    std::filesystem::create_directories(base, ec);
    return base;
}

std::filesystem::path resolve_discovery_cache_dir_v3(SourceCodecKind codec) {
    std::error_code ec;
    std::filesystem::path dir = resolve_discovery_cache_base_v3() / codec_cache_subdir(codec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

std::filesystem::path resolve_samples_cache_path_v3(SourceCodecKind codec) {
    return resolve_discovery_cache_base_v3() /
           (std::string(codec_cache_subdir(codec)) + "_samples_v3.bin");
}

bool run_ffmpeg_command(const std::string& ffmpeg_exe, const std::string& args) {
#ifdef _WIN32
    std::string cmd = "\"" + ffmpeg_exe + "\" " + args;
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE nul_h = CreateFileA(
        "NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
        &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    if (nul_h != INVALID_HANDLE_VALUE) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = nul_h;
        si.hStdError = nul_h;
    }
    PROCESS_INFORMATION pi{};
    BOOL started = CreateProcessA(
        nullptr, cmd_buf.data(), nullptr, nullptr,
        (nul_h != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (nul_h != INVALID_HANDLE_VALUE) {
        CloseHandle(nul_h);
    }
    if (!started) {
        return false;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return (exit_code == 0);
#else
    std::string cmd = "\"" + ffmpeg_exe + "\" " + args + " >/dev/null 2>&1";
    return (std::system(cmd.c_str()) == 0);
#endif
}

struct PlanarYuvSequence {
    int width = 0;
    int height = 0;
    int fps_num = 30;
    int fps_den = 1;
    std::vector<std::vector<uint8_t>> y;
    std::vector<std::vector<uint8_t>> u;
    std::vector<std::vector<uint8_t>> v;
};

void resample_plane_bilinear(
    const uint8_t* src, int src_stride, int src_w, int src_h,
    int crop_x, int crop_y, int crop_w, int crop_h,
    uint8_t* dst, int dst_w, int dst_h) {

    if (crop_w == dst_w && crop_h == dst_h) {
        for (int r = 0; r < dst_h; ++r) {
            const int sy = std::clamp(crop_y + r, 0, src_h - 1);
            const uint8_t* srow = src + static_cast<size_t>(sy) * src_stride;
            uint8_t* drow = dst + static_cast<size_t>(r) * dst_w;
            for (int c = 0; c < dst_w; ++c) {
                const int sx = std::clamp(crop_x + c, 0, src_w - 1);
                drow[c] = srow[sx];
            }
        }
        return;
    }

    for (int r = 0; r < dst_h; ++r) {
        const double fy = crop_y + ((r + 0.5) * crop_h / static_cast<double>(dst_h)) - 0.5;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src_h - 1);
        const int y1 = std::clamp(y0 + 1, 0, src_h - 1);
        const int wy = static_cast<int>(std::clamp(fy - std::floor(fy), 0.0, 1.0) * 256.0 + 0.5);

        const uint8_t* row0 = src + static_cast<size_t>(y0) * src_stride;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * src_stride;
        uint8_t* drow = dst + static_cast<size_t>(r) * dst_w;

        for (int c = 0; c < dst_w; ++c) {
            const double fx = crop_x + ((c + 0.5) * crop_w / static_cast<double>(dst_w)) - 0.5;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src_w - 1);
            const int x1 = std::clamp(x0 + 1, 0, src_w - 1);
            const int wx = static_cast<int>(std::clamp(fx - std::floor(fx), 0.0, 1.0) * 256.0 + 0.5);

            const int p00 = row0[x0], p01 = row0[x1];
            const int p10 = row1[x0], p11 = row1[x1];
            const int top = p00 * (256 - wx) + p01 * wx;
            const int bot = p10 * (256 - wx) + p11 * wx;
            const int val = (top * (256 - wy) + bot * wy + 32768) >> 16;
            drow[c] = static_cast<uint8_t>(std::clamp(val, 0, 255));
        }
    }
}

bool extract_avframe_to_yuv420p_scaled(
    const AVFrame* frm,
    bool crop_left_half,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& out_y,
    std::vector<uint8_t>& out_u,
    std::vector<uint8_t>& out_v) {

    const int sw = frm->width;
    const int sh = frm->height;
    if (sw <= 0 || sh <= 0 || dst_w <= 0 || dst_h <= 0) return false;

    const AVPixelFormat fmt = static_cast<AVPixelFormat>(frm->format);
    std::vector<uint8_t> tmp_y, tmp_u, tmp_v;
    const uint8_t* py = nullptr;
    const uint8_t* pu = nullptr;
    const uint8_t* pv = nullptr;
    int sy_stride = 0, su_stride = 0, sv_stride = 0;
    const int suv_w = (sw + 1) >> 1;
    const int suv_h = (sh + 1) >> 1;

    if (fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P) {
        py = frm->data[0]; sy_stride = frm->linesize[0];
        pu = frm->data[1]; su_stride = frm->linesize[1];
        pv = frm->data[2]; sv_stride = frm->linesize[2];
    } else if (fmt == AV_PIX_FMT_YUV420P10LE) {
        tmp_y.resize(static_cast<size_t>(sw) * sh);
        tmp_u.resize(static_cast<size_t>(suv_w) * suv_h);
        tmp_v.resize(static_cast<size_t>(suv_w) * suv_h);
        for (int r = 0; r < sh; ++r) {
            const auto* s = reinterpret_cast<const uint16_t*>(frm->data[0] + static_cast<ptrdiff_t>(r) * frm->linesize[0]);
            for (int c = 0; c < sw; ++c) tmp_y[static_cast<size_t>(r) * sw + c] = static_cast<uint8_t>(std::clamp((int(s[c]) + 2) >> 2, 0, 255));
        }
        for (int r = 0; r < suv_h; ++r) {
            const auto* su = reinterpret_cast<const uint16_t*>(frm->data[1] + static_cast<ptrdiff_t>(r) * frm->linesize[1]);
            const auto* sv = reinterpret_cast<const uint16_t*>(frm->data[2] + static_cast<ptrdiff_t>(r) * frm->linesize[2]);
            for (int c = 0; c < suv_w; ++c) {
                tmp_u[static_cast<size_t>(r) * suv_w + c] = static_cast<uint8_t>(std::clamp((int(su[c]) + 2) >> 2, 0, 255));
                tmp_v[static_cast<size_t>(r) * suv_w + c] = static_cast<uint8_t>(std::clamp((int(sv[c]) + 2) >> 2, 0, 255));
            }
        }
        py = tmp_y.data(); sy_stride = sw;
        pu = tmp_u.data(); su_stride = suv_w;
        pv = tmp_v.data(); sv_stride = suv_w;
    } else if (fmt == AV_PIX_FMT_NV12) {
        py = frm->data[0]; sy_stride = frm->linesize[0];
        tmp_u.resize(static_cast<size_t>(suv_w) * suv_h);
        tmp_v.resize(static_cast<size_t>(suv_w) * suv_h);
        for (int r = 0; r < suv_h; ++r) {
            const uint8_t* suv = frm->data[1] + static_cast<ptrdiff_t>(r) * frm->linesize[1];
            for (int c = 0; c < suv_w; ++c) {
                tmp_u[static_cast<size_t>(r) * suv_w + c] = suv[2 * c];
                tmp_v[static_cast<size_t>(r) * suv_w + c] = suv[2 * c + 1];
            }
        }
        pu = tmp_u.data(); su_stride = suv_w;
        pv = tmp_v.data(); sv_stride = suv_w;
    } else {
        return false;
    }

    const int crop_w = crop_left_half ? std::max(2, (sw / 2) & ~1) : sw;
    const int crop_h = sh;
    const int duv_w = (dst_w + 1) >> 1;
    const int duv_h = (dst_h + 1) >> 1;

    out_y.resize(static_cast<size_t>(dst_w) * dst_h);
    out_u.resize(static_cast<size_t>(duv_w) * duv_h);
    out_v.resize(static_cast<size_t>(duv_w) * duv_h);

    resample_plane_bilinear(py, sy_stride, sw, sh, 0, 0, crop_w, crop_h, out_y.data(), dst_w, dst_h);
    resample_plane_bilinear(pu, su_stride, suv_w, suv_h, 0, 0, (crop_w + 1) >> 1, (crop_h + 1) >> 1, out_u.data(), duv_w, duv_h);
    resample_plane_bilinear(pv, sv_stride, suv_w, suv_h, 0, 0, (crop_w + 1) >> 1, (crop_h + 1) >> 1, out_v.data(), duv_w, duv_h);
    return true;
}

bool decode_video_segment_yuv420p(
    const std::string& input_path,
    double start_sec,
    bool crop_left_half,
    int dst_w,
    int dst_h,
    int max_frames,
    PlanarYuvSequence& out_seq) {

    out_seq = PlanarYuvSequence{};
    out_seq.width = dst_w;
    out_seq.height = dst_h;

    AVFormatContext* fmt_ctx = nullptr;
    if (avformat_open_input(&fmt_ctx, input_path.c_str(), nullptr, nullptr) < 0 || !fmt_ctx) {
        return false;
    }
    if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    const int vidx = av_find_best_stream(fmt_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vidx < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    AVStream* st = fmt_ctx->streams[vidx];
    const AVCodec* dec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!dec) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    AVCodecContext* dec_ctx = avcodec_alloc_context3(dec);
    if (!dec_ctx || avcodec_parameters_to_context(dec_ctx, st->codecpar) < 0) {
        if (dec_ctx) avcodec_free_context(&dec_ctx);
        avformat_close_input(&fmt_ctx);
        return false;
    }
    dec_ctx->thread_count = 2;
    if (avcodec_open2(dec_ctx, dec, nullptr) < 0) {
        avcodec_free_context(&dec_ctx);
        avformat_close_input(&fmt_ctx);
        return false;
    }

    const AVRational fr = av_guess_frame_rate(fmt_ctx, st, nullptr);
    if (fr.num > 0 && fr.den > 0) {
        out_seq.fps_num = fr.num;
        out_seq.fps_den = fr.den;
    }

    if (start_sec > 0.05 && st->time_base.num > 0 && st->time_base.den > 0) {
        const int64_t target_ts = static_cast<int64_t>(start_sec / av_q2d(st->time_base));
        if (av_seek_frame(fmt_ctx, vidx, target_ts, AVSEEK_FLAG_BACKWARD) >= 0) {
            avcodec_flush_buffers(dec_ctx);
        }
    }

    AVPacket* pkt = av_packet_alloc();
    AVFrame* frm = av_frame_alloc();
    const double target_pts_sec = std::max(0.0, start_sec);
    int skipped_pre_seek = 0;

    auto consume_frame = [&](const AVFrame* f) {
        if (static_cast<int>(out_seq.y.size()) >= max_frames) return;
        const int64_t best_ts = (f->best_effort_timestamp != AV_NOPTS_VALUE)
            ? f->best_effort_timestamp
            : f->pts;
        if (start_sec > 0.05 && best_ts != AV_NOPTS_VALUE &&
            st->time_base.num > 0 && st->time_base.den > 0 && skipped_pre_seek < 180) {
            const double cur_sec = best_ts * av_q2d(st->time_base);
            if (cur_sec + 0.04 < target_pts_sec) {
                ++skipped_pre_seek;
                return;
            }
        }
        std::vector<uint8_t> y, u, v;
        if (extract_avframe_to_yuv420p_scaled(f, crop_left_half, dst_w, dst_h, y, u, v)) {
            out_seq.y.push_back(std::move(y));
            out_seq.u.push_back(std::move(u));
            out_seq.v.push_back(std::move(v));
        }
    };

    while (static_cast<int>(out_seq.y.size()) < max_frames && av_read_frame(fmt_ctx, pkt) >= 0) {
        if (pkt->stream_index == vidx) {
            if (avcodec_send_packet(dec_ctx, pkt) == 0) {
                while (avcodec_receive_frame(dec_ctx, frm) == 0) {
                    consume_frame(frm);
                    av_frame_unref(frm);
                    if (static_cast<int>(out_seq.y.size()) >= max_frames) break;
                }
            }
        }
        av_packet_unref(pkt);
    }
    if (static_cast<int>(out_seq.y.size()) < max_frames && avcodec_send_packet(dec_ctx, nullptr) == 0) {
        while (avcodec_receive_frame(dec_ctx, frm) == 0) {
            consume_frame(frm);
            av_frame_unref(frm);
            if (static_cast<int>(out_seq.y.size()) >= max_frames) break;
        }
    }

    av_frame_free(&frm);
    av_packet_free(&pkt);
    avcodec_free_context(&dec_ctx);
    avformat_close_input(&fmt_ctx);

    if (static_cast<int>(out_seq.y.size()) >= 2) {
        return true;
    }

    // Fallback: decode raw YUV420p via ffmpeg pipe if source used a non-standard pixel format
    const std::string ffmpeg_bin = find_ffmpeg_executable();
    std::ostringstream cmd;
    cmd << "\"" << ffmpeg_bin << "\" -hide_banner -loglevel error ";
    if (start_sec > 0.05) cmd << "-ss " << start_sec << " ";
    cmd << "-i \"" << input_path << "\" -vf \"";
    if (crop_left_half) cmd << "crop=iw/2:ih:0:0,";
    cmd << "scale=" << dst_w << ":" << dst_h << ":flags=lanczos\" -frames:v " << max_frames
        << " -f rawvideo -pix_fmt yuv420p -";
#ifdef _WIN32
    const std::string wrapped = "\"" + cmd.str() + "\"";
    FILE* pipe = _popen(wrapped.c_str(), "rb");
#else
    FILE* pipe = popen(cmd.str().c_str(), "r");
#endif
    if (!pipe) return false;

    const size_t y_sz = static_cast<size_t>(dst_w) * dst_h;
    const size_t uv_sz = static_cast<size_t>((dst_w + 1) >> 1) * ((dst_h + 1) >> 1);
    out_seq.y.clear();
    out_seq.u.clear();
    out_seq.v.clear();
    for (int f = 0; f < max_frames; ++f) {
        std::vector<uint8_t> yb(y_sz), ub(uv_sz), vb(uv_sz);
        if (std::fread(yb.data(), 1, y_sz, pipe) != y_sz ||
            std::fread(ub.data(), 1, uv_sz, pipe) != uv_sz ||
            std::fread(vb.data(), 1, uv_sz, pipe) != uv_sz) {
            break;
        }
        out_seq.y.push_back(std::move(yb));
        out_seq.u.push_back(std::move(ub));
        out_seq.v.push_back(std::move(vb));
    }
#ifdef _WIN32
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    return static_cast<int>(out_seq.y.size()) >= 2;
}

bool encode_yuv420p_libvpx_webm_inproc(
    bool is_vp8,
    const std::string& out_webm,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf,
    int keyint = 60,
    int threads = 2) {

    const int nframes = static_cast<int>(y_planes.size());
    if (width <= 0 || height <= 0 || nframes <= 0) return false;

    vpx_codec_iface_t* iface = is_vp8 ? vpx_codec_vp8_cx() : vpx_codec_vp9_cx();
    vpx_codec_enc_cfg_t cfg{};
    if (vpx_codec_enc_config_default(iface, &cfg, 0) != VPX_CODEC_OK) return false;
    cfg.g_w = static_cast<unsigned int>(width);
    cfg.g_h = static_cast<unsigned int>(height);
    cfg.g_timebase.num = std::max(1, fps_den);
    cfg.g_timebase.den = std::max(1, fps_num);
    cfg.g_pass = VPX_RC_ONE_PASS;
    cfg.g_profile = 0;
    cfg.g_threads = static_cast<unsigned int>(std::clamp(threads, 1, 16));
    cfg.g_lag_in_frames = 16;
    cfg.rc_end_usage = VPX_CQ;
    cfg.rc_target_bitrate = 20000;
    cfg.rc_min_quantizer = 0;
    cfg.rc_max_quantizer = 63;
    cfg.kf_mode = VPX_KF_AUTO;
    cfg.kf_min_dist = 0;
    cfg.kf_max_dist = static_cast<unsigned int>(std::max(1, keyint));

    vpx_codec_ctx_t codec{};
    if (vpx_codec_enc_init(&codec, iface, &cfg, 0) != VPX_CODEC_OK) return false;
    vpx_codec_control(&codec, VP8E_SET_CPUUSED, 2);
    vpx_codec_control(&codec, VP8E_SET_CQ_LEVEL, std::clamp(crf, 4, 63));
    vpx_codec_control(&codec, VP8E_SET_ENABLEAUTOALTREF, 1);
    vpx_codec_control(&codec, VP8E_SET_ARNR_MAXFRAMES, 7);
    vpx_codec_control(&codec, VP8E_SET_ARNR_STRENGTH, 5);
    if (!is_vp8) {
        vpx_codec_control(&codec, VP9E_SET_ROW_MT, 1);
        vpx_codec_control(&codec, VP9E_SET_TILE_COLUMNS, 2);
        vpx_codec_control(&codec, VP9E_SET_HCDT_CONTEXT, static_cast<void*>(nullptr));
    }

    std::error_code ec;
    if (std::filesystem::path(out_webm).has_parent_path()) {
        std::filesystem::create_directories(std::filesystem::path(out_webm).parent_path(), ec);
    }
    const std::string tmp_ivf = out_webm + ".tmp.ivf";
    IvfFileWriter ivf;
    if (!ivf.open(tmp_ivf, width, height, std::max(1, fps_num), std::max(1, fps_den),
                  is_vp8 ? "VP80" : "VP90")) {
        vpx_codec_destroy(&codec);
        return false;
    }

    vpx_image_t raw{};
    if (!vpx_img_alloc(&raw, VPX_IMG_FMT_I420,
                       static_cast<unsigned int>(width),
                       static_cast<unsigned int>(height), 16)) {
        ivf.close();
        vpx_codec_destroy(&codec);
        return false;
    }

    const int uv_w = (width + 1) >> 1;
    const int uv_h = (height + 1) >> 1;
    auto drain = [&]() -> int {
        int written = 0;
        vpx_codec_iter_t iter = nullptr;
        const vpx_codec_cx_pkt_t* pkt = nullptr;
        while ((pkt = vpx_codec_get_cx_data(&codec, &iter)) != nullptr) {
            if (pkt->kind == VPX_CODEC_CX_FRAME_PKT) {
                ivf.write_packet(static_cast<const uint8_t*>(pkt->data.frame.buf),
                                 pkt->data.frame.sz,
                                 static_cast<int64_t>(pkt->data.frame.pts));
                ++written;
            }
        }
        return written;
    };

    bool ok = true;
    for (int f = 0; f < nframes; ++f) {
        for (int r = 0; r < height; ++r) {
            std::memcpy(raw.planes[VPX_PLANE_Y] + static_cast<size_t>(r) * raw.stride[VPX_PLANE_Y],
                        y_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * y_stride,
                        static_cast<size_t>(width));
        }
        for (int r = 0; r < uv_h; ++r) {
            std::memcpy(raw.planes[VPX_PLANE_U] + static_cast<size_t>(r) * raw.stride[VPX_PLANE_U],
                        u_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride,
                        static_cast<size_t>(uv_w));
            std::memcpy(raw.planes[VPX_PLANE_V] + static_cast<size_t>(r) * raw.stride[VPX_PLANE_V],
                        v_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride,
                        static_cast<size_t>(uv_w));
        }
        if (vpx_codec_encode(&codec, &raw, f, 1, 0, VPX_DL_GOOD_QUALITY) != VPX_CODEC_OK) {
            ok = false;
            break;
        }
        drain();
    }
    while (ok && vpx_codec_encode(&codec, nullptr, -1, 1, 0, VPX_DL_GOOD_QUALITY) == VPX_CODEC_OK) {
        if (drain() == 0) break;
    }
    vpx_img_free(&raw);
    ivf.close();
    vpx_codec_destroy(&codec);
    if (!ok) {
        std::filesystem::remove(tmp_ivf, ec);
        return false;
    }

    // Remux IVF -> WebM via libavformat
    AVFormatContext* in_ctx = nullptr;
    if (avformat_open_input(&in_ctx, tmp_ivf.c_str(), nullptr, nullptr) < 0 || !in_ctx) {
        std::filesystem::remove(tmp_ivf, ec);
        return false;
    }
    avformat_find_stream_info(in_ctx, nullptr);
    AVFormatContext* out_ctx = nullptr;
    if (avformat_alloc_output_context2(&out_ctx, nullptr, "webm", out_webm.c_str()) < 0 || !out_ctx) {
        avformat_close_input(&in_ctx);
        std::filesystem::remove(tmp_ivf, ec);
        return false;
    }
    AVStream* in_st = in_ctx->streams[0];
    AVStream* out_st = avformat_new_stream(out_ctx, nullptr);
    avcodec_parameters_copy(out_st->codecpar, in_st->codecpar);
    out_st->codecpar->codec_tag = 0;
    out_st->time_base = in_st->time_base;
    if (avio_open(&out_ctx->pb, out_webm.c_str(), AVIO_FLAG_WRITE) < 0 ||
        avformat_write_header(out_ctx, nullptr) < 0) {
        if (out_ctx->pb) avio_closep(&out_ctx->pb);
        avformat_free_context(out_ctx);
        avformat_close_input(&in_ctx);
        std::filesystem::remove(tmp_ivf, ec);
        return false;
    }
    AVPacket* pkt = av_packet_alloc();
    while (av_read_frame(in_ctx, pkt) >= 0) {
        if (pkt->stream_index == 0) {
            pkt->stream_index = out_st->index;
            if (pkt->duration <= 0) pkt->duration = 1;
            av_packet_rescale_ts(pkt, in_st->time_base, out_st->time_base);
            pkt->pos = -1;
            if (av_interleaved_write_frame(out_ctx, pkt) < 0) ok = false;
        }
        av_packet_unref(pkt);
    }
    av_write_trailer(out_ctx);
    av_packet_free(&pkt);
    avio_closep(&out_ctx->pb);
    avformat_free_context(out_ctx);
    avformat_close_input(&in_ctx);
    std::filesystem::remove(tmp_ivf, ec);
    return ok && std::filesystem::exists(out_webm, ec) && std::filesystem::file_size(out_webm, ec) > 512;
}

bool encode_yuv420p_vp9_webm_inproc(
    const std::string& out_webm,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf,
    int keyint = 60,
    int threads = 2) {
    return encode_yuv420p_libvpx_webm_inproc(
        false, out_webm, width, height, fps_num, fps_den,
        y_planes, y_stride, u_planes, v_planes, uv_stride, crf, keyint, threads);
}

bool encode_planar_sequence_for_codec(
    SourceCodecKind codec,
    const PlanarYuvSequence& seq,
    const std::string& out_path,
    int crf,
    int bframes,
    bool fast_smoke) {

    const int n = static_cast<int>(seq.y.size());
    if (n < 2 || seq.width <= 0 || seq.height <= 0) return false;
    std::vector<const uint8_t*> yp(static_cast<size_t>(n));
    std::vector<const uint8_t*> up(static_cast<size_t>(n));
    std::vector<const uint8_t*> vp(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        yp[static_cast<size_t>(i)] = seq.y[static_cast<size_t>(i)].data();
        up[static_cast<size_t>(i)] = seq.u[static_cast<size_t>(i)].data();
        vp[static_cast<size_t>(i)] = seq.v[static_cast<size_t>(i)].data();
    }
    const int y_stride = seq.width;
    const int uv_stride = (seq.width + 1) >> 1;

    if (codec == SourceCodecKind::H264) {
        const int tlayers = (bframes >= 3) ? 3 : 1;
        return encode_yuv420p_openh264_mp4(
            out_path, seq.width, seq.height, seq.fps_num, seq.fps_den,
            yp, y_stride, up, vp, uv_stride, crf, 32, tlayers, 2);
    }
    if (codec == SourceCodecKind::H265) {
        const int rdo_lvl = fast_smoke ? 1 : 2;
        const int kvz_threads = fast_smoke ? 8 : 4;
        return encode_yuv420p_kvazaar_mp4(
            out_path, seq.width, seq.height, seq.fps_num, seq.fps_den,
            yp, y_stride, up, vp, uv_stride, crf, 32, bframes, rdo_lvl, kvz_threads);
    }
    if (codec == SourceCodecKind::VP9) {
        return encode_yuv420p_vp9_webm_inproc(
            out_path, seq.width, seq.height, seq.fps_num, seq.fps_den,
            yp, y_stride, up, vp, uv_stride, crf, 60, 2);
    }
    if (codec == SourceCodecKind::VP8) {
        return encode_yuv420p_vp8_webm_inproc(
            out_path, seq.width, seq.height, seq.fps_num, seq.fps_den,
            yp, y_stride, up, vp, uv_stride, crf, 60, 2);
    }
    return encode_yuv420p_av1_container(
        out_path, seq.width, seq.height, seq.fps_num, seq.fps_den,
        yp, y_stride, up, vp, uv_stride, crf, 32, bframes);
}

struct SyntheticClipRecipe {
    const char* tag;
    int pattern_seed;
    int frames;
    int val_role; // 3 = film_grain_pan, 4 = b_pyramid_fast_cut
};

constexpr SyntheticClipRecipe kSyntheticRecipesV3[] = {
    {"film_grain_pan",     0,  38, 3},
    {"screen_ui_scroll",   1,  38, 0},
    {"zoom_rot_affine",    2,  38, 0},
    {"b_pyramid_fast_cut", 3,  38, 4},
    {"multiobj_pan",       4,  38, 0},
    {"radial_freq_zoom",   5,  38, 0},
    {"subpel_grid_pan",    6,  38, 0},
    {"horz_shear_split",   7,  36, 0},
    {"vert_shear_split",   8,  36, 0},
    {"diag_chirp_checker", 9,  36, 0},
    {"occluding_box_pan",  10, 38, 0},
    {"fractal_qpel_pan",   11, 36, 0}
};

constexpr int kNumRecipesV3 = static_cast<int>(sizeof(kSyntheticRecipesV3) / sizeof(kSyntheticRecipesV3[0]));
constexpr int kCrfLadderV3[5] = {18, 24, 30, 36, 42};
constexpr int kVp9CrfLadderV3[3] = {18, 26, 34};
constexpr int kBframesCycle[3] = {0, 3, 4};

struct ProbedVideoMeta {
    std::string path;
    int width = 0;
    int height = 0;
    double duration_sec = 0.0;
};

bool probe_input_video_geometry(const std::string& path, ProbedVideoMeta& out) {
    out = ProbedVideoMeta{};
    out.path = path;
    AVFormatContext* fmt_ctx = nullptr;
    if (avformat_open_input(&fmt_ctx, path.c_str(), nullptr, nullptr) < 0 || !fmt_ctx) {
        return false;
    }
    if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    const int vidx = av_find_best_stream(fmt_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vidx < 0) {
        avformat_close_input(&fmt_ctx);
        return false;
    }
    AVStream* st = fmt_ctx->streams[vidx];
    out.width = st->codecpar->width;
    out.height = st->codecpar->height;
    if (fmt_ctx->duration > 0) {
        out.duration_sec = static_cast<double>(fmt_ctx->duration) / static_cast<double>(AV_TIME_BASE);
    } else if (st->duration > 0 && st->time_base.num > 0 && st->time_base.den > 0) {
        out.duration_sec = static_cast<double>(st->duration) * av_q2d(st->time_base);
    } else if (st->nb_frames > 0) {
        const AVRational fr = av_guess_frame_rate(fmt_ctx, st, nullptr);
        const double fps = (fr.num > 0 && fr.den > 0) ? av_q2d(fr) : 30.0;
        out.duration_sec = static_cast<double>(st->nb_frames) / std::max(1.0, fps);
    } else {
        out.duration_sec = 12.0;
    }
    avformat_close_input(&fmt_ctx);
    return (out.width > 0 && out.height > 0);
}

struct CorpusEncodeJob {
    std::string out_path;
    bool is_real_video = false;
    std::string src_video_path;
    double start_sec = 0.0;
    bool crop_left_half = false;
    int width = 640;
    int height = 384;
    int frames = 38;
    int synth_seed = 0;
    int src_crf = 24;
    int bframes = 3;
    int val_role = 0; // 1=real_primary, 2=real_secondary, 3=film_grain_pan, 4=b_pyramid_fast_cut
};

struct OracleSamplesCacheHeaderV3 {
    uint32_t magic = 0x56334F52u; // "OR3V"
    uint32_t version = 3;
    uint32_t codec = 0;
    uint32_t tier = 0;            // 1 = smoke, 2 = full
    uint32_t sample_bytes = sizeof(SuperblockOracleSample);
    uint32_t clip_count = 0;
    uint64_t num_samples = 0;
    uint64_t num_cf_samples = 0;
};

bool save_oracle_samples_cache_v3(
    const std::filesystem::path& path,
    SourceCodecKind codec,
    uint32_t tier,
    uint32_t clip_count,
    const std::vector<SuperblockOracleSample>& samples) {
    if (samples.empty()) return false;
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    const std::filesystem::path tmp = path.string() + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;

    OracleSamplesCacheHeaderV3 hdr{};
    hdr.codec = static_cast<uint32_t>(codec);
    hdr.tier = tier;
    hdr.clip_count = clip_count;
    hdr.num_samples = static_cast<uint64_t>(samples.size());
    for (const auto& s : samples) {
        if (s.has_libvpx_cf) ++hdr.num_cf_samples;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(samples.data()),
              static_cast<std::streamsize>(samples.size() * sizeof(SuperblockOracleSample)));
    ofs.flush();
    if (!ofs.good()) {
        ofs.close();
        std::filesystem::remove(tmp, ec);
        return false;
    }
    ofs.close();
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::copy_file(tmp, path, std::filesystem::copy_options::overwrite_existing, ec);
        std::filesystem::remove(tmp, ec);
    }
    return !ec;
}

bool load_oracle_samples_cache_v3(
    const std::filesystem::path& path,
    SourceCodecKind codec,
    uint32_t min_tier,
    std::vector<SuperblockOracleSample>& out_samples) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    OracleSamplesCacheHeaderV3 hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good() ||
        hdr.magic != 0x56334F52u ||
        hdr.version != 3 ||
        hdr.codec != static_cast<uint32_t>(codec) ||
        hdr.sample_bytes != sizeof(SuperblockOracleSample) ||
        hdr.tier < min_tier ||
        hdr.num_samples == 0 ||
        hdr.num_samples > 2000000ULL) {
        return false;
    }
    out_samples.resize(static_cast<size_t>(hdr.num_samples));
    ifs.read(reinterpret_cast<char*>(out_samples.data()),
             static_cast<std::streamsize>(hdr.num_samples * sizeof(SuperblockOracleSample)));
    if (!ifs.good() && !ifs.eof()) {
        out_samples.clear();
        return false;
    }
    return (static_cast<uint64_t>(ifs.gcount()) == hdr.num_samples * sizeof(SuperblockOracleSample));
}

void build_corpus_encode_jobs_v3(
    SourceCodecKind codec,
    const VideoPathsConfig& vp_cfg,
    const std::filesystem::path& cache_dir,
    bool compact_smoke,
    bool ultra_short_smoke,
    std::vector<CorpusEncodeJob>& out_jobs) {

    out_jobs.clear();
    const char* ext = codec_container_ext(codec);
    const bool is_vp9 = (codec == SourceCodecKind::VP9);
    const bool no_bframes = (codec == SourceCodecKind::VP9 || codec == SourceCodecKind::VP8);
    const int clip_frames = ultra_short_smoke ? 20 : 38;
    std::error_code ec;

    int valid_video_idx = 0;
    for (const std::string& raw_vpath : vp_cfg.videos) {
        if (raw_vpath.empty() || is_holdout_video_path(raw_vpath, vp_cfg.holdouts)) {
            continue;
        }
        if (!std::filesystem::exists(raw_vpath, ec) || ec) {
            continue;
        }
        ProbedVideoMeta vmeta{};
        if (!probe_input_video_geometry(raw_vpath, vmeta)) {
            continue;
        }
        if (ultra_short_smoke && valid_video_idx >= 2) {
            break;
        }

        int n_seg = 4;
        if (compact_smoke) {
            n_seg = ultra_short_smoke ? 1 : ((vmeta.duration_sec >= 180.0) ? 3 : 2);
        } else if (vmeta.duration_sec >= 300.0) {
            n_seg = 12;
        } else if (vmeta.duration_sec >= 55.0) {
            n_seg = 6;
        } else if (vmeta.duration_sec >= 20.0) {
            n_seg = 5;
        } else {
            n_seg = std::clamp(static_cast<int>(vmeta.duration_sec / 3.0), 1, 4);
        }

        const bool stereo_sbs = (vmeta.width >= vmeta.height * 3);
        const int eff_src_w = stereo_sbs ? (vmeta.width / 2) : vmeta.width;
        const int eff_src_h = vmeta.height;
        const int max_dim = std::max(eff_src_w, eff_src_h);

        const uint32_t path_hash = fnv1a_32(normalize_path_key(raw_vpath));
        const double usable_dur = std::max(0.0, vmeta.duration_sec - 2.5);

        for (int s = 0; s < n_seg; ++s) {
            const double frac = (n_seg <= 1) ? 0.15 : (0.04 + 0.84 * (static_cast<double>(s) / (n_seg - 1)));
            const double start_sec = usable_dur * frac;

            const double cap_dim = (max_dim >= 960)
                ? ((s % 2 == 1) ? 768.0 : 640.0)
                : ((max_dim > 768) ? 768.0 : static_cast<double>(max_dim));
            const double scale = (max_dim > 0) ? std::min(1.0, cap_dim / static_cast<double>(max_dim)) : 1.0;
            const int dst_w = std::max(64, (static_cast<int>(std::lround(eff_src_w * scale)) + 4) & ~7);
            const int dst_h = std::max(64, (static_cast<int>(std::lround(eff_src_h * scale)) + 4) & ~7);

            const int crf_idx = s + valid_video_idx;
            const int crf = is_vp9
                ? ((valid_video_idx == 0 && s == 0) ? 18 : kVp9CrfLadderV3[crf_idx % 3])
                : kCrfLadderV3[crf_idx % 5];
            const int bf = no_bframes ? 0 : kBframesCycle[crf_idx % 3];

            char fname[180];
            std::snprintf(fname, sizeof(fname), "vid%02d_%08x_s%02d_%dx%d_f%d_crf%d_bf%d%s",
                          valid_video_idx, path_hash, s, dst_w, dst_h, clip_frames, crf, bf, ext);
            const std::filesystem::path out_p = cache_dir / fname;

            int vrole = 0;
            if (valid_video_idx == 0 && s == (n_seg > 1 ? 1 : 0)) vrole = 1;
            else if (valid_video_idx == 1 && s == 0) vrole = 2;

            CorpusEncodeJob jb{};
            jb.out_path = out_p.generic_string();
            jb.is_real_video = true;
            jb.src_video_path = raw_vpath;
            jb.start_sec = start_sec;
            jb.crop_left_half = stereo_sbs;
            jb.width = dst_w;
            jb.height = dst_h;
            jb.frames = clip_frames;
            jb.src_crf = crf;
            jb.bframes = bf;
            jb.val_role = vrole;
            out_jobs.push_back(std::move(jb));
        }
        ++valid_video_idx;
    }

    const int crf_variants = compact_smoke ? 1 : (is_vp9 ? 3 : 5);
    const int recipe_limit = ultra_short_smoke ? 4 : (compact_smoke ? 8 : kNumRecipesV3);
    const int synth_w = ultra_short_smoke ? 384 : 640;
    const int synth_h = ultra_short_smoke ? 256 : 384;

    for (int r = 0; r < recipe_limit; ++r) {
        const SyntheticClipRecipe& rec = kSyntheticRecipesV3[r];
        const int rframes = ultra_short_smoke ? 20 : rec.frames;
        for (int c = 0; c < crf_variants; ++c) {
            const int crf = is_vp9
                ? (compact_smoke
                    ? ((rec.val_role > 0) ? 18 : kVp9CrfLadderV3[r % 3])
                    : kVp9CrfLadderV3[c])
                : (compact_smoke ? kCrfLadderV3[(r + 1) % 5] : kCrfLadderV3[c]);
            const int bf = no_bframes ? 0 : ((rec.val_role == 4 && c == 2) ? 4 : kBframesCycle[(r + c) % 3]);

            char fname[180];
            std::snprintf(fname, sizeof(fname), "synth_%02d_%s_%dx%d_f%d_crf%d_bf%d%s",
                          r, rec.tag, synth_w, synth_h, rframes, crf, bf, ext);
            const std::filesystem::path out_p = cache_dir / fname;
            const int val_c_idx = is_vp9 ? 0 : 2;
            const int vrole = (rec.val_role > 0 && (compact_smoke || c == val_c_idx)) ? rec.val_role : 0;

            CorpusEncodeJob jb{};
            jb.out_path = out_p.generic_string();
            jb.is_real_video = false;
            jb.width = synth_w;
            jb.height = synth_h;
            jb.frames = rframes;
            jb.synth_seed = rec.pattern_seed;
            jb.src_crf = crf;
            jb.bframes = bf;
            jb.val_role = vrole;
            out_jobs.push_back(std::move(jb));
        }
    }
}

} // namespace

VideoPathsConfig load_video_paths_config(const std::string& explicit_path) {
    VideoPathsConfig res{};
    std::filesystem::path chosen;
    std::error_code ec;

    if (!explicit_path.empty()) {
        std::filesystem::path p(expand_env_vars(trim_ws(explicit_path)));
        if (std::filesystem::exists(p, ec) && !std::filesystem::is_directory(p, ec)) {
            chosen = p;
        } else {
            std::fprintf(stderr, "[VideoPaths] Warning: --video-paths file not found: '%s'\n",
                         explicit_path.c_str());
            return res;
        }
    } else {
        static const char* kCandidates[] = {
            "videopaths.txt",
            "../videopaths.txt",
            "../../videopaths.txt"
        };
        for (const char* cand : kCandidates) {
            std::filesystem::path p(cand);
            if (std::filesystem::exists(p, ec) && !std::filesystem::is_directory(p, ec)) {
                chosen = p;
                break;
            }
        }
    }

    if (chosen.empty()) {
        return res;
    }

    std::ifstream ifs(chosen);
    if (!ifs) {
        return res;
    }
    res.resolved_file_path = chosen.generic_string();
    const std::filesystem::path base_dir =
        chosen.has_parent_path() ? chosen.parent_path() : std::filesystem::current_path(ec);

    struct IndexedEntry {
        int idx = 0;
        int order = 0;
        std::string path;
    };
    std::vector<IndexedEntry> video_entries;
    std::vector<IndexedEntry> holdout_entries;
    int line_order = 0;

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        // Strip UTF-8 BOM on first line if present
        if (line_order == 0 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        ++line_order;
        const std::string trimmed = trim_ws(line);
        if (trimmed.empty() || trimmed[0] == '#' || trimmed[0] == ';') {
            continue;
        }
        const size_t eq = trimmed.find('=');
        if (eq == std::string::npos || eq == 0) {
            continue;
        }
        const std::string key_low = to_lower_ascii(trim_ws(trimmed.substr(0, eq)));
        std::string val = trim_ws(trimmed.substr(eq + 1));
        if (val.size() >= 2 &&
            ((val.front() == '"' && val.back() == '"') ||
             (val.front() == '\'' && val.back() == '\''))) {
            val = trim_ws(val.substr(1, val.size() - 2));
        }
        val = expand_env_vars(val);
        if (val.empty()) continue;

        std::filesystem::path resolved_p(val);
        if (resolved_p.is_relative()) {
            resolved_p = (base_dir / resolved_p).lexically_normal();
        } else {
            resolved_p = resolved_p.lexically_normal();
        }

        auto parse_suffix_num = [](const std::string& k, const char* prefix) -> int {
            const size_t plen = std::strlen(prefix);
            if (k.compare(0, plen, prefix) != 0) return -1;
            if (k.size() == plen) return 0;
            int n = 0;
            for (size_t i = plen; i < k.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(k[i]))) return -1;
                n = std::min(1000000, n * 10 + (k[i] - '0'));
            }
            return n;
        };

        const int v_num = parse_suffix_num(key_low, "video");
        if (v_num >= 0) {
            video_entries.push_back({v_num, line_order, resolved_p.generic_string()});
            continue;
        }
        const int h_num = parse_suffix_num(key_low, "holdout");
        if (h_num >= 0) {
            holdout_entries.push_back({h_num, line_order, resolved_p.generic_string()});
        }
    }

    auto sort_entries = [](std::vector<IndexedEntry>& vec, std::vector<std::string>& dst) {
        std::sort(vec.begin(), vec.end(), [](const IndexedEntry& a, const IndexedEntry& b) {
            if (a.idx != b.idx) return a.idx < b.idx;
            return a.order < b.order;
        });
        dst.reserve(vec.size());
        for (auto& e : vec) dst.push_back(std::move(e.path));
    };
    sort_entries(video_entries, res.videos);
    sort_entries(holdout_entries, res.holdouts);
    return res;
}

bool is_holdout_video_path(const std::string& candidate_path,
                           const std::vector<std::string>& holdouts) {
    if (candidate_path.empty() || holdouts.empty()) return false;
    const std::filesystem::path cand_fs(candidate_path);
    const std::string cand_norm = normalize_path_key(cand_fs);
    const std::string cand_fname = to_lower_ascii(cand_fs.filename().string());

    for (const std::string& h : holdouts) {
        if (h.empty()) continue;
        const std::filesystem::path h_fs(h);
        if (cand_norm == normalize_path_key(h_fs)) {
            return true;
        }
        const std::string h_fname = to_lower_ascii(h_fs.filename().string());
        if (!cand_fname.empty() && cand_fname == h_fname) {
            return true;
        }
    }
    return false;
}

void generate_synthetic_moving_yuv420p(
    int width,
    int height,
    int num_frames,
    std::vector<std::vector<uint8_t>>& out_y,
    std::vector<std::vector<uint8_t>>& out_u,
    std::vector<std::vector<uint8_t>>& out_v,
    int pattern_seed) {

    const int uv_w = (width + 1) >> 1;
    const int uv_h = (height + 1) >> 1;
    out_y.assign(static_cast<size_t>(num_frames), std::vector<uint8_t>(static_cast<size_t>(width) * height));
    out_u.assign(static_cast<size_t>(num_frames), std::vector<uint8_t>(static_cast<size_t>(uv_w) * uv_h));
    out_v.assign(static_cast<size_t>(num_frames), std::vector<uint8_t>(static_cast<size_t>(uv_w) * uv_h));

    const int mode = ((pattern_seed % 12) + 12) % 12;
    for (int f = 0; f < num_frames; ++f) {
        uint8_t* yp = out_y[static_cast<size_t>(f)].data();
        uint8_t* up = out_u[static_cast<size_t>(f)].data();
        uint8_t* vp = out_v[static_cast<size_t>(f)].data();

        // Motion trajectory varies per recipe mode
        double pan_x = 2.5 * f;
        double pan_y = 1.5 * f;
        if (mode == 1) { pan_x = 0.0; pan_y = 6.0 * f; }
        else if (mode == 2) { pan_x = 8.0 * std::sin(0.18 * f); pan_y = 6.0 * std::cos(0.15 * f); }
        else if (mode == 3) {
            const int seg = (f / 6);
            const int dir = (seg & 1) ? -1 : 1;
            pan_x = (seg * 24.0) + dir * 7.0 * (f % 6);
            pan_y = dir * 3.5 * (f % 6);
        } else if (mode == 6) {
            pan_x = 18.0 * std::sin(0.21 * f);
            pan_y = 12.0 * std::cos(0.16 * f);
        }

        const int fg_w = std::max(24, width / 4);
        const int fg_h = std::max(24, height / 4);
        const int fg_x0 = ((width / 6) + f * 4) % std::max(1, width - fg_w);
        const int fg_y0 = ((height / 5) + f * 3) % std::max(1, height - fg_h);

        for (int r = 0; r < height; ++r) {
            uint8_t* yrow = yp + static_cast<size_t>(r) * width;
            double eff_pan_x = pan_x;
            if (mode == 7) eff_pan_x = (r < height / 2) ? (3.0 * f) : (-3.0 * f);

            for (int c = 0; c < width; ++c) {
                double eff_pan_y = pan_y;
                if (mode == 8) eff_pan_y = (c < width / 2) ? (3.0 * f) : (-3.0 * f);

                const double sx = c + eff_pan_x;
                const double sy = r + eff_pan_y;

                int val = 128;
                if (r >= fg_y0 && r < fg_y0 + fg_h && c >= fg_x0 && c < fg_x0 + fg_w) {
                    const int lx = c - fg_x0;
                    const int ly = r - fg_y0;
                    const int chk = (((lx >> 3) ^ (ly >> 3)) & 1) ? 38 : -38;
                    val = 136 + chk + static_cast<int>(24.0 * std::sin(lx * 0.28) * std::cos(ly * 0.28));
                } else if (mode == 1) {
                    const int iy = static_cast<int>(std::floor(sy));
                    const bool grid = ((c % 48) < 2) || (((iy % 24) + 24) % 24 < 2);
                    val = grid ? 225 : (72 + ((c * 3 + iy) & 31));
                } else if (mode == 9) {
                    const int ix = static_cast<int>(std::floor(sx));
                    const int iy = static_cast<int>(std::floor(sy));
                    const int chk = ((((ix >> 4) + (iy >> 4)) & 1) != 0) ? 36 : -36;
                    val = 128 + chk + static_cast<int>(48.0 * std::sin(sx * 0.16) * std::cos(sy * 0.16));
                } else if (mode == 11) {
                    const int ix = std::abs(static_cast<int>(std::floor(sx)));
                    const int iy = std::abs(static_cast<int>(std::floor(sy)));
                    const bool hole = ((ix / 3) % 3 == 1 && (iy / 3) % 3 == 1) ||
                                      ((ix / 9) % 3 == 1 && (iy / 9) % 3 == 1);
                    val = hole ? 52 : (182 + ((ix ^ iy) & 15));
                } else {
                    const double wave1 = 44.0 * std::sin(sx * 0.095) * std::cos(sy * 0.095);
                    const double wave2 = 22.0 * std::sin((sx + sy) * 0.045);
                    const int ix = static_cast<int>(std::floor(sx));
                    const int iy = static_cast<int>(std::floor(sy));
                    const bool grid = (((ix % 64) + 64) % 64 < 2) || (((iy % 64) + 64) % 64 < 2);
                    val = static_cast<int>(126.0 + wave1 + wave2 + (grid ? 50.0 : 0.0));
                    if (c < width / 3 && r < height / 3) {
                        val = 96 + ((ix + iy) >> 3 & 15); // smooth region for 64x64 NONE testing
                    }
                }

                if (mode == 0) {
                    // Deterministic pseudo-random film grain
                    uint32_t h = static_cast<uint32_t>(f * 73856093u ^ r * 19349663u ^ c * 83492791u);
                    h ^= h >> 13;
                    h *= 1274126177u;
                    val += static_cast<int>((h >> 24) & 15) - 8;
                }
                yrow[c] = static_cast<uint8_t>(std::clamp(val, 16, 235));
            }
        }

        for (int r = 0; r < uv_h; ++r) {
            uint8_t* urow = up + static_cast<size_t>(r) * uv_w;
            uint8_t* vrow = vp + static_cast<size_t>(r) * uv_w;
            for (int c = 0; c < uv_w; ++c) {
                const double cx = c * 2.0 + pan_x;
                const double cy = r * 2.0 + pan_y;
                const int uval = static_cast<int>(128.0 + 30.0 * std::sin(cx * 0.04) * std::cos(cy * 0.03));
                const int vval = static_cast<int>(128.0 + 30.0 * std::cos(cx * 0.035) * std::sin(cy * 0.045));
                urow[c] = static_cast<uint8_t>(std::clamp(uval, 16, 240));
                vrow[c] = static_cast<uint8_t>(std::clamp(vval, 16, 240));
            }
        }
    }
}

bool encode_yuv420p_openh264_mp4(
    const std::string& out_mp4,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf_or_qp,
    int keyint,
    int temporal_layers,
    int threads) {

    const int nframes = static_cast<int>(y_planes.size());
    const int enc_w = width & ~1;
    const int enc_h = height & ~1;
    if (enc_w < 16 || enc_h < 16 || nframes <= 0 ||
        static_cast<int>(u_planes.size()) < nframes ||
        static_cast<int>(v_planes.size()) < nframes) {
        return false;
    }

    ISVCEncoder* enc = nullptr;
    if (WelsCreateSVCEncoder(&enc) != 0 || !enc) {
        return false;
    }
    int log_lvl = WELS_LOG_QUIET;
    enc->SetOption(ENCODER_OPTION_TRACE_LEVEL, &log_lvl);

    const float fps = (fps_num > 0 && fps_den > 0)
        ? std::clamp(static_cast<float>(fps_num) / static_cast<float>(fps_den), 1.0f, 60.0f)
        : 30.0f;
    const int qp = std::clamp(crf_or_qp, 8, 51);
    const int tlayers = std::clamp(temporal_layers, 1, 3);
    const int gop_pow2 = 1 << (tlayers - 1);
    const unsigned int intra_period = static_cast<unsigned int>(
        std::max(gop_pow2, ((std::max(1, keyint) + (gop_pow2 >> 1)) / gop_pow2) * gop_pow2));

    const double bpp_est = 0.16 * std::pow(2.0, (24.0 - static_cast<double>(qp)) / 6.0);
    const int target_bps = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(enc_w) * enc_h * fps * bpp_est)),
        32000, 120000000);

    SEncParamExt param{};
    enc->GetDefaultParams(&param);
    param.iUsageType = CAMERA_VIDEO_REAL_TIME;
    param.fMaxFrameRate = fps;
    param.iPicWidth = enc_w;
    param.iPicHeight = enc_h;
    param.iTargetBitrate = target_bps;
    param.iMaxBitrate = std::min(240000000, target_bps * 2);
    param.iRCMode = RC_QUALITY_MODE;
    param.bEnableFrameSkip = false;
    param.bEnableAdaptiveQuant = true;
    param.bEnableBackgroundDetection = true;
    param.bEnableSceneChangeDetect = true;
    param.iTemporalLayerNum = tlayers;
    param.iSpatialLayerNum = 1;
    param.uiIntraPeriod = intra_period;
    param.iMultipleThreadIdc = static_cast<unsigned short>(std::clamp(threads, 1, 8));
    param.iMinQp = std::clamp(qp - 5, 8, 51);
    param.iMaxQp = std::clamp(qp + 5, 8, 51);
    param.iComplexityMode = MEDIUM_COMPLEXITY;
    param.iEntropyCodingModeFlag = 1; // CABAC

    param.sSpatialLayers[0].iVideoWidth = enc_w;
    param.sSpatialLayers[0].iVideoHeight = enc_h;
    param.sSpatialLayers[0].fFrameRate = fps;
    param.sSpatialLayers[0].iSpatialBitrate = target_bps;
    param.sSpatialLayers[0].iMaxSpatialBitrate = param.iMaxBitrate;
    param.sSpatialLayers[0].iDLayerQp = qp;
    param.sSpatialLayers[0].uiProfileIdc = PRO_HIGH;
    if (param.iMultipleThreadIdc > 1 && ((enc_w >> 4) * (enc_h >> 4) >= 96)) {
        param.sSpatialLayers[0].sSliceArgument.uiSliceMode = SM_FIXEDSLCNUM_SLICE;
        param.sSpatialLayers[0].sSliceArgument.uiSliceNum = param.iMultipleThreadIdc;
    } else {
        param.sSpatialLayers[0].sSliceArgument.uiSliceMode = SM_SINGLE_SLICE;
        param.sSpatialLayers[0].sSliceArgument.uiSliceNum = 1;
    }

    if (enc->InitializeExt(&param) != cmResultSuccess) {
        WelsDestroySVCEncoder(enc);
        return false;
    }
    int fmt = videoFormatI420;
    enc->SetOption(ENCODER_OPTION_DATAFORMAT, &fmt);

    SFrameBSInfo hdr_bs{};
    enc->EncodeParameterSets(&hdr_bs);
    std::vector<uint8_t> extradata;
    for (int l = 0; l < hdr_bs.iLayerNum; ++l) {
        int sz = 0;
        for (int n = 0; n < hdr_bs.sLayerInfo[l].iNalCount; ++n) {
            sz += hdr_bs.sLayerInfo[l].pNalLengthInByte[n];
        }
        if (sz > 0) {
            extradata.insert(extradata.end(),
                             hdr_bs.sLayerInfo[l].pBsBuf,
                             hdr_bs.sLayerInfo[l].pBsBuf + sz);
        }
    }

    std::error_code ec;
    if (std::filesystem::path(out_mp4).has_parent_path()) {
        std::filesystem::create_directories(std::filesystem::path(out_mp4).parent_path(), ec);
    }

    AVFormatContext* oc = nullptr;
    if (avformat_alloc_output_context2(&oc, nullptr, "mp4", out_mp4.c_str()) < 0 || !oc) {
        enc->Uninitialize();
        WelsDestroySVCEncoder(enc);
        return false;
    }
    const AVRational tb{std::max(1, fps_den), std::max(1, fps_num)};
    const AVRational fr{std::max(1, fps_num), std::max(1, fps_den)};
    AVStream* st = avformat_new_stream(oc, nullptr);
    st->time_base = tb;
    st->avg_frame_rate = fr;
    st->r_frame_rate = fr;
    st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    st->codecpar->codec_id = AV_CODEC_ID_H264;
    st->codecpar->format = AV_PIX_FMT_YUV420P;
    st->codecpar->width = enc_w;
    st->codecpar->height = enc_h;
    if (!extradata.empty()) {
        st->codecpar->extradata =
            static_cast<uint8_t*>(av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        std::memcpy(st->codecpar->extradata, extradata.data(), extradata.size());
        st->codecpar->extradata_size = static_cast<int>(extradata.size());
    }

    if (avio_open(&oc->pb, out_mp4.c_str(), AVIO_FLAG_WRITE) < 0 ||
        avformat_write_header(oc, nullptr) < 0) {
        if (oc->pb) avio_closep(&oc->pb);
        avformat_free_context(oc);
        enc->Uninitialize();
        WelsDestroySVCEncoder(enc);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    std::vector<uint8_t> au_buf;
    bool ok = true;

    for (int f = 0; f < nframes; ++f) {
        SSourcePicture pic{};
        pic.iColorFormat = videoFormatI420;
        pic.iPicWidth = enc_w;
        pic.iPicHeight = enc_h;
        pic.iStride[0] = y_stride;
        pic.iStride[1] = uv_stride;
        pic.iStride[2] = uv_stride;
        pic.pData[0] = const_cast<uint8_t*>(y_planes[static_cast<size_t>(f)]);
        pic.pData[1] = const_cast<uint8_t*>(u_planes[static_cast<size_t>(f)]);
        pic.pData[2] = const_cast<uint8_t*>(v_planes[static_cast<size_t>(f)]);
        pic.uiTimeStamp = static_cast<long long>(
            std::llround((static_cast<double>(f) * 1000.0 * tb.num) / tb.den));

        SFrameBSInfo bs{};
        if (enc->EncodeFrame(&pic, &bs) != cmResultSuccess) {
            ok = false;
            break;
        }
        au_buf.clear();
        for (int l = 0; l < bs.iLayerNum; ++l) {
            int sz = 0;
            for (int n = 0; n < bs.sLayerInfo[l].iNalCount; ++n) {
                sz += bs.sLayerInfo[l].pNalLengthInByte[n];
            }
            if (sz > 0) {
                au_buf.insert(au_buf.end(),
                              bs.sLayerInfo[l].pBsBuf,
                              bs.sLayerInfo[l].pBsBuf + sz);
            }
        }
        if (au_buf.empty()) {
            ok = false;
            break;
        }
        if (av_new_packet(pkt, static_cast<int>(au_buf.size())) < 0) {
            ok = false;
            break;
        }
        std::memcpy(pkt->data, au_buf.data(), au_buf.size());
        pkt->stream_index = st->index;
        pkt->pts = f;
        pkt->dts = f;
        pkt->duration = 1;
        if (bs.eFrameType == videoFrameTypeIDR || bs.eFrameType == videoFrameTypeI) {
            pkt->flags |= AV_PKT_FLAG_KEY;
        }
        av_packet_rescale_ts(pkt, tb, st->time_base);
        if (av_interleaved_write_frame(oc, pkt) < 0) {
            av_packet_unref(pkt);
            ok = false;
            break;
        }
        av_packet_unref(pkt);
    }

    if (ok && av_write_trailer(oc) < 0) ok = false;
    av_packet_free(&pkt);
    avio_closep(&oc->pb);
    avformat_free_context(oc);
    enc->Uninitialize();
    WelsDestroySVCEncoder(enc);

    if (!ok) {
        std::filesystem::remove(out_mp4, ec);
    }
    return ok && std::filesystem::exists(out_mp4, ec) && std::filesystem::file_size(out_mp4, ec) > 0;
}

bool encode_yuv420p_kvazaar_mp4(
    const std::string& out_mp4,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf_or_qp,
    int keyint,
    int bframes,
    int rdo_level,
    int threads) {

    const int nframes = static_cast<int>(y_planes.size());
    if (width < 16 || height < 16 || nframes <= 0 ||
        static_cast<int>(u_planes.size()) < nframes ||
        static_cast<int>(v_planes.size()) < nframes) {
        return false;
    }

    // Kvazaar requires width & height to be multiples of 8
    const int enc_w = (width + 7) & ~7;
    const int enc_h = (height + 7) & ~7;
    const int src_uv_w = (width + 1) >> 1;
    const int src_uv_h = (height + 1) >> 1;
    const int enc_uv_w = enc_w >> 1;
    const int enc_uv_h = enc_h >> 1;

    std::error_code ec;
    if (std::filesystem::path(out_mp4).has_parent_path()) {
        std::filesystem::create_directories(std::filesystem::path(out_mp4).parent_path(), ec);
    }

    // Kvazaar API documents that only one encoder instance may be open at a time in a process
    std::lock_guard<std::mutex> kvz_lk(g_kvazaar_global_mtx);

    const kvz_api* api = kvz_api_get(8);
    if (!api) return false;
    kvz_config* cfg = api->config_alloc();
    if (!cfg) return false;
    api->config_init(cfg);

    cfg->enable_logging_output = 0;
    cfg->calc_psnr = 0;
    cfg->hash = KVZ_HASH_NONE;
    cfg->width = enc_w;
    cfg->height = enc_h;
    cfg->framerate_num = std::max(1, fps_num);
    cfg->framerate_denom = std::max(1, fps_den);
    cfg->framerate = static_cast<double>(cfg->framerate_num) / static_cast<double>(cfg->framerate_denom);
    cfg->qp = std::clamp(crf_or_qp, 0, 51);
    cfg->rdo = std::clamp(rdo_level, 0, 2);
    cfg->vaq = 4;
    cfg->threads = std::clamp(threads, 1, 16);
    cfg->wpp = 1;
    cfg->owf = (cfg->threads >= 4) ? 2 : 1;

    if (bframes >= 2) {
        api->config_parse(cfg, "gop", "8");
        cfg->bipred = 1;
        cfg->ref_frames = 4;
        cfg->intra_period = std::max(8, ((std::max(8, keyint) + 4) / 8) * 8);
    } else {
        api->config_parse(cfg, "gop", "0");
        cfg->bipred = 0;
        cfg->ref_frames = 2;
        cfg->intra_period = std::max(1, keyint);
    }

    kvz_encoder* enc = api->encoder_open(cfg);
    if (!enc) {
        api->config_destroy(cfg);
        return false;
    }

    kvz_data_chunk* hdr_chunks = nullptr;
    uint32_t hdr_len = 0;
    api->encoder_headers(enc, &hdr_chunks, &hdr_len);
    std::vector<uint8_t> extradata;
    extradata.reserve(hdr_len);
    for (kvz_data_chunk* c = hdr_chunks; c != nullptr; c = c->next) {
        extradata.insert(extradata.end(), c->data, c->data + c->len);
    }
    api->chunk_free(hdr_chunks);

    AVFormatContext* oc = nullptr;
    if (avformat_alloc_output_context2(&oc, nullptr, "mp4", out_mp4.c_str()) < 0 || !oc) {
        api->encoder_close(enc);
        api->config_destroy(cfg);
        return false;
    }
    const AVRational tb{std::max(1, fps_den), std::max(1, fps_num)};
    const AVRational fr{std::max(1, fps_num), std::max(1, fps_den)};
    AVStream* st = avformat_new_stream(oc, nullptr);
    st->time_base = tb;
    st->avg_frame_rate = fr;
    st->r_frame_rate = fr;
    st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    st->codecpar->codec_id = AV_CODEC_ID_HEVC;
    st->codecpar->format = AV_PIX_FMT_YUV420P;
    st->codecpar->width = enc_w;
    st->codecpar->height = enc_h;
    if (!extradata.empty()) {
        st->codecpar->extradata =
            static_cast<uint8_t*>(av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        std::memcpy(st->codecpar->extradata, extradata.data(), extradata.size());
        st->codecpar->extradata_size = static_cast<int>(extradata.size());
    }

    if (avio_open(&oc->pb, out_mp4.c_str(), AVIO_FLAG_WRITE) < 0 ||
        avformat_write_header(oc, nullptr) < 0) {
        if (oc->pb) avio_closep(&oc->pb);
        avformat_free_context(oc);
        api->encoder_close(enc);
        api->config_destroy(cfg);
        return false;
    }

    AVPacket* pkt = av_packet_alloc();
    std::vector<uint8_t> au_buf;
    int64_t dts_idx = 0;
    const int64_t pts_shift = (cfg->gop_len > 0) ? static_cast<int64_t>(cfg->gop_len) : 0;
    bool ok = true;

    auto step_encode = [&](kvz_picture* pic_in) -> bool {
        kvz_data_chunk* chunks = nullptr;
        uint32_t len_out = 0;
        kvz_picture* pic_out = nullptr;
        kvz_picture* src_out = nullptr;
        kvz_frame_info info_out{};
        if (!api->encoder_encode(enc, pic_in, &chunks, &len_out, &pic_out, &src_out, &info_out)) {
            return false;
        }
        bool step_ok = true;
        if (chunks != nullptr && len_out > 0) {
            au_buf.clear();
            au_buf.reserve(len_out);
            for (kvz_data_chunk* c = chunks; c != nullptr; c = c->next) {
                au_buf.insert(au_buf.end(), c->data, c->data + c->len);
            }
            if (av_new_packet(pkt, static_cast<int>(au_buf.size())) < 0) {
                step_ok = false;
            } else {
                std::memcpy(pkt->data, au_buf.data(), au_buf.size());
                pkt->stream_index = st->index;
                const int64_t disp_pts = src_out ? src_out->pts : dts_idx;
                pkt->dts = dts_idx++;
                pkt->pts = disp_pts + pts_shift;
                pkt->duration = 1;
                if (info_out.nal_unit_type >= KVZ_NAL_BLA_W_LP &&
                    info_out.nal_unit_type <= KVZ_NAL_RSV_IRAP_VCL23) {
                    pkt->flags |= AV_PKT_FLAG_KEY;
                }
                av_packet_rescale_ts(pkt, tb, st->time_base);
                if (av_write_frame(oc, pkt) < 0) {
                    step_ok = false;
                }
                av_packet_unref(pkt);
            }
        }
        api->chunk_free(chunks);
        api->picture_free(pic_out);
        api->picture_free(src_out);
        return step_ok;
    };

    auto copy_edge_pad = [](const uint8_t* s, int s_stride, int sw, int sh,
                            uint8_t* d, int d_stride, int dw, int dh) {
        const int cw = std::min(sw, dw);
        const int ch = std::min(sh, dh);
        for (int r = 0; r < ch; ++r) {
            const uint8_t* srow = s + static_cast<size_t>(r) * s_stride;
            uint8_t* drow = d + static_cast<size_t>(r) * d_stride;
            std::memcpy(drow, srow, static_cast<size_t>(cw));
            if (dw > cw) {
                std::memset(drow + cw, drow[cw - 1], static_cast<size_t>(dw - cw));
            }
        }
        const uint8_t* last = d + static_cast<size_t>(ch - 1) * d_stride;
        for (int r = ch; r < dh; ++r) {
            std::memcpy(d + static_cast<size_t>(r) * d_stride, last, static_cast<size_t>(dw));
        }
    };

    for (int f = 0; f < nframes; ++f) {
        kvz_picture* pic = api->picture_alloc(enc_w, enc_h);
        if (!pic) {
            ok = false;
            break;
        }
        copy_edge_pad(y_planes[static_cast<size_t>(f)], y_stride, width, height,
                      pic->y, pic->stride, enc_w, enc_h);
        copy_edge_pad(u_planes[static_cast<size_t>(f)], uv_stride, src_uv_w, src_uv_h,
                      pic->u, pic->stride >> 1, enc_uv_w, enc_uv_h);
        copy_edge_pad(v_planes[static_cast<size_t>(f)], uv_stride, src_uv_w, src_uv_h,
                      pic->v, pic->stride >> 1, enc_uv_w, enc_uv_h);
        pic->pts = f;

        ok = step_encode(pic);
        api->picture_free(pic);
        if (!ok) break;
    }

    int safety = 0;
    while (ok && dts_idx < nframes && safety++ < nframes + 64) {
        if (!step_encode(nullptr)) {
            ok = false;
            break;
        }
    }
    if (dts_idx != nframes) ok = false;

    if (ok && av_write_trailer(oc) < 0) ok = false;
    av_packet_free(&pkt);
    avio_closep(&oc->pb);
    avformat_free_context(oc);
    api->encoder_close(enc);
    api->config_destroy(cfg);

    if (!ok) {
        std::filesystem::remove(out_mp4, ec);
    }
    return ok && std::filesystem::exists(out_mp4, ec) && std::filesystem::file_size(out_mp4, ec) > 0;
}

bool encode_yuv420p_av1_container(
    const std::string& out_path,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int crf,
    int keyint,
    int bframes) {

    const int nframes = static_cast<int>(y_planes.size());
    const int enc_w = width & ~1;
    const int enc_h = height & ~1;
    if (enc_w < 16 || enc_h < 16 || nframes <= 0) return false;

    std::error_code ec;
    if (std::filesystem::path(out_path).has_parent_path()) {
        std::filesystem::create_directories(std::filesystem::path(out_path).parent_path(), ec);
    }

#if defined(HCDT_HAS_SVT_AV1)
    // Primary path: vendored in-process SVT-AV1 so AV1 selftest synthesis needs zero external AV1 encoder
    if (enc_w >= 64 && enc_h >= 64) {
        const std::string ext_low = to_lower_ascii(std::filesystem::path(out_path).extension().string());
        const bool direct_ivf = (ext_low == ".ivf");
        const std::string ivf_target = direct_ivf ? out_path : (out_path + ".svt_tmp.ivf");

        EbComponentType* svt_handle = nullptr;
        EbSvtAv1EncConfiguration svt_cfg{};
        if (svt_av1_enc_init_handle(&svt_handle, &svt_cfg) == EB_ErrorNone && svt_handle) {
            svt_cfg.source_width = static_cast<uint32_t>(enc_w);
            svt_cfg.source_height = static_cast<uint32_t>(enc_h);
            svt_cfg.encoder_bit_depth = 8;
            svt_cfg.encoder_color_format = EB_YUV420;
            svt_cfg.frame_rate_numerator = static_cast<uint32_t>(std::max(1, fps_num));
            svt_cfg.frame_rate_denominator = static_cast<uint32_t>(std::max(1, fps_den));
            svt_cfg.enc_mode = 9;
            svt_cfg.rate_control_mode = SVT_AV1_RC_MODE_CQP_OR_CRF;
            svt_cfg.qp = static_cast<uint32_t>(std::clamp(crf, 1, 63));
            svt_cfg.aq_mode = 2;
            svt_cfg.intra_period_length = std::max(1, keyint) - 1;
            svt_cfg.intra_refresh_type = SVT_AV1_KF_REFRESH;
            svt_cfg.pred_structure = (bframes >= 3) ? RANDOM_ACCESS : LOW_DELAY;
            if (bframes >= 3) {
                svt_cfg.hierarchical_levels = 3;
            }
            svt_cfg.enable_tf = 0;
            svt_cfg.level_of_parallelism = 2;

            bool svt_ok = (svt_av1_enc_set_parameter(svt_handle, &svt_cfg) == EB_ErrorNone &&
                           svt_av1_enc_init(svt_handle) == EB_ErrorNone);
            if (svt_ok) {
                IvfFileWriter ivf;
                svt_ok = ivf.open(ivf_target, enc_w, enc_h, std::max(1, fps_num), std::max(1, fps_den), "AV01");

                const int uv_w = enc_w >> 1;
                const int uv_h = enc_h >> 1;
                std::vector<uint8_t> y_buf(static_cast<size_t>(enc_w) * enc_h);
                std::vector<uint8_t> u_buf(static_cast<size_t>(uv_w) * uv_h);
                std::vector<uint8_t> v_buf(static_cast<size_t>(uv_w) * uv_h);
                int64_t pkt_pts = 0;

                auto drain_svt_packets = [&](uint8_t send_done) -> bool {
                    while (true) {
                        EbBufferHeaderType* out_pkt = nullptr;
                        const EbErrorType gr = svt_av1_enc_get_packet(svt_handle, &out_pkt, send_done);
                        if (gr == EB_NoErrorEmptyQueue) {
                            if (send_done) continue;
                            return true;
                        }
                        if (gr != EB_ErrorNone || !out_pkt) return false;
                        const bool is_eos = (out_pkt->flags & EB_BUFFERFLAG_EOS) != 0;
                        bool write_ok = true;
                        if (out_pkt->p_buffer && out_pkt->n_filled_len > 0) {
                            write_ok = ivf.write_packet(out_pkt->p_buffer, out_pkt->n_filled_len, pkt_pts++);
                        }
                        svt_av1_enc_release_out_buffer(&out_pkt);
                        if (!write_ok) return false;
                        if (is_eos) return true;
                    }
                };

                for (int f = 0; svt_ok && f < nframes; ++f) {
                    for (int r = 0; r < enc_h; ++r) {
                        std::memcpy(y_buf.data() + static_cast<size_t>(r) * enc_w,
                                    y_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * y_stride,
                                    static_cast<size_t>(enc_w));
                    }
                    for (int r = 0; r < uv_h; ++r) {
                        std::memcpy(u_buf.data() + static_cast<size_t>(r) * uv_w,
                                    u_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride,
                                    static_cast<size_t>(uv_w));
                        std::memcpy(v_buf.data() + static_cast<size_t>(r) * uv_w,
                                    v_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride,
                                    static_cast<size_t>(uv_w));
                    }

                    EbSvtIOFormat io{};
                    io.luma = y_buf.data();
                    io.cb = u_buf.data();
                    io.cr = v_buf.data();
                    io.y_stride = static_cast<uint32_t>(enc_w);
                    io.cb_stride = static_cast<uint32_t>(uv_w);
                    io.cr_stride = static_cast<uint32_t>(uv_w);

                    EbBufferHeaderType in_hdr{};
                    in_hdr.size = sizeof(in_hdr);
                    in_hdr.p_buffer = reinterpret_cast<uint8_t*>(&io);
                    in_hdr.n_filled_len = static_cast<uint32_t>(y_buf.size() + u_buf.size() + v_buf.size());
                    in_hdr.pts = f;
                    in_hdr.pic_type = EB_AV1_INVALID_PICTURE;
                    in_hdr.flags = 0;

                    if (svt_av1_enc_send_picture(svt_handle, &in_hdr) != EB_ErrorNone ||
                        !drain_svt_packets(0)) {
                        svt_ok = false;
                    }
                }

                if (svt_ok) {
                    EbBufferHeaderType eos_hdr{};
                    eos_hdr.size = sizeof(eos_hdr);
                    eos_hdr.pic_type = EB_AV1_INVALID_PICTURE;
                    eos_hdr.flags = EB_BUFFERFLAG_EOS;
                    if (svt_av1_enc_send_picture(svt_handle, &eos_hdr) != EB_ErrorNone ||
                        !drain_svt_packets(1)) {
                        svt_ok = false;
                    }
                }
                ivf.close();
                svt_av1_enc_deinit(svt_handle);
            }
            svt_av1_enc_deinit_handle(svt_handle);

            if (svt_ok && !direct_ivf) {
                AVFormatContext* in_fc = nullptr;
                AVFormatContext* out_fc = nullptr;
                bool mux_ok = false;
                if (avformat_open_input(&in_fc, ivf_target.c_str(), nullptr, nullptr) >= 0 && in_fc &&
                    avformat_find_stream_info(in_fc, nullptr) >= 0 && in_fc->nb_streams > 0) {
                    if (avformat_alloc_output_context2(&out_fc, nullptr, "mp4", out_path.c_str()) >= 0 && out_fc) {
                        AVStream* in_st = in_fc->streams[0];
                        AVStream* out_st = avformat_new_stream(out_fc, nullptr);
                        if (out_st && avcodec_parameters_copy(out_st->codecpar, in_st->codecpar) >= 0) {
                            out_st->codecpar->codec_tag = 0;
                            out_st->time_base = in_st->time_base;
                            if (avio_open(&out_fc->pb, out_path.c_str(), AVIO_FLAG_WRITE) >= 0 &&
                                avformat_write_header(out_fc, nullptr) >= 0) {
                                mux_ok = true;
                                AVPacket* mpkt = av_packet_alloc();
                                while (mux_ok && mpkt && av_read_frame(in_fc, mpkt) >= 0) {
                                    if (mpkt->stream_index == 0) {
                                        mpkt->stream_index = out_st->index;
                                        if (mpkt->duration <= 0) mpkt->duration = 1;
                                        av_packet_rescale_ts(mpkt, in_st->time_base, out_st->time_base);
                                        mpkt->pos = -1;
                                        if (av_interleaved_write_frame(out_fc, mpkt) < 0) mux_ok = false;
                                    }
                                    av_packet_unref(mpkt);
                                }
                                if (mpkt) av_packet_free(&mpkt);
                                if (mux_ok && av_write_trailer(out_fc) < 0) mux_ok = false;
                            }
                            if (out_fc->pb) avio_closep(&out_fc->pb);
                        }
                        avformat_free_context(out_fc);
                    }
                }
                if (in_fc) avformat_close_input(&in_fc);
                std::filesystem::remove(ivf_target, ec);
                svt_ok = mux_ok;
            }

            if (svt_ok && std::filesystem::exists(out_path, ec) &&
                std::filesystem::file_size(out_path, ec) > 0) {
                return true;
            }
            std::filesystem::remove(ivf_target, ec);
            std::filesystem::remove(out_path, ec);
        }
    }
#endif

    // Fallback: in-process libavcodec AV1 encoder
    const AVCodec* enc = avcodec_find_encoder_by_name("libsvtav1");
    if (!enc) enc = avcodec_find_encoder(AV_CODEC_ID_AV1);

    if (enc) {
        AVCodecContext* ctx = avcodec_alloc_context3(enc);
        if (ctx) {
            ctx->width = enc_w;
            ctx->height = enc_h;
            ctx->pix_fmt = AV_PIX_FMT_YUV420P;
            ctx->time_base = AVRational{std::max(1, fps_den), std::max(1, fps_num)};
            ctx->framerate = AVRational{std::max(1, fps_num), std::max(1, fps_den)};
            ctx->gop_size = std::max(1, keyint);
            ctx->thread_count = 2;

            AVDictionary* opts = nullptr;
            av_dict_set_int(&opts, "crf", std::clamp(crf, 1, 63), 0);
            if (std::strstr(enc->name, "svt") != nullptr) {
                av_dict_set(&opts, "preset", "9", 0);
                const std::string svt_params = (bframes >= 3)
                    ? "lp=2:aq-mode=2:pred-struct=2:hierarchical-levels=3:enable-tf=0"
                    : "lp=2:aq-mode=2:pred-struct=1:enable-tf=0";
                av_dict_set(&opts, "svtav1-params", svt_params.c_str(), 0);
            } else {
                av_dict_set(&opts, "cpu-used", "8", 0);
            }

            const std::string ext_low = to_lower_ascii(std::filesystem::path(out_path).extension().string());
            const char* fmt_name = (ext_low == ".ivf") ? "ivf" : "mp4";
            AVFormatContext* oc = nullptr;
            if (avformat_alloc_output_context2(&oc, nullptr, fmt_name, out_path.c_str()) >= 0 && oc) {
                if (oc->oformat->flags & AVFMT_GLOBALHEADER) {
                    ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
                }
                if (avcodec_open2(ctx, enc, &opts) >= 0) {
                    AVStream* st = avformat_new_stream(oc, nullptr);
                    avcodec_parameters_from_context(st->codecpar, ctx);
                    st->time_base = ctx->time_base;
                    st->avg_frame_rate = ctx->framerate;
                    st->r_frame_rate = ctx->framerate;

                    bool ok = (avio_open(&oc->pb, out_path.c_str(), AVIO_FLAG_WRITE) >= 0 &&
                               avformat_write_header(oc, nullptr) >= 0);
                    AVFrame* frm = av_frame_alloc();
                    AVPacket* pkt = av_packet_alloc();
                    if (ok && frm && pkt) {
                        frm->format = AV_PIX_FMT_YUV420P;
                        frm->width = enc_w;
                        frm->height = enc_h;
                        if (av_frame_get_buffer(frm, 32) < 0) ok = false;

                        const int uv_w = enc_w >> 1;
                        const int uv_h = enc_h >> 1;
                        auto drain_pkts = [&]() -> bool {
                            while (true) {
                                const int r = avcodec_receive_packet(ctx, pkt);
                                if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return true;
                                if (r < 0) return false;
                                pkt->stream_index = st->index;
                                if (pkt->duration <= 0) pkt->duration = 1;
                                av_packet_rescale_ts(pkt, ctx->time_base, st->time_base);
                                const int wr = av_interleaved_write_frame(oc, pkt);
                                av_packet_unref(pkt);
                                if (wr < 0) return false;
                            }
                        };

                        for (int f = 0; ok && f < nframes; ++f) {
                            av_frame_make_writable(frm);
                            for (int r = 0; r < enc_h; ++r) {
                                std::memcpy(frm->data[0] + static_cast<size_t>(r) * frm->linesize[0],
                                            y_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * y_stride,
                                            static_cast<size_t>(enc_w));
                            }
                            for (int r = 0; r < uv_h; ++r) {
                                std::memcpy(frm->data[1] + static_cast<size_t>(r) * frm->linesize[1],
                                            u_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride,
                                            static_cast<size_t>(uv_w));
                                std::memcpy(frm->data[2] + static_cast<size_t>(r) * frm->linesize[2],
                                            v_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride,
                                            static_cast<size_t>(uv_w));
                            }
                            frm->pts = f;
                            if (avcodec_send_frame(ctx, frm) < 0 || !drain_pkts()) {
                                ok = false;
                            }
                        }
                        if (ok && (avcodec_send_frame(ctx, nullptr) < 0 || !drain_pkts())) {
                            ok = false;
                        }
                        if (ok && av_write_trailer(oc) < 0) ok = false;
                    } else {
                        ok = false;
                    }
                    if (frm) av_frame_free(&frm);
                    if (pkt) av_packet_free(&pkt);
                    if (oc->pb) avio_closep(&oc->pb);
                    avformat_free_context(oc);
                    av_dict_free(&opts);
                    avcodec_free_context(&ctx);
                    if (ok && std::filesystem::exists(out_path, ec) &&
                        std::filesystem::file_size(out_path, ec) > 0) {
                        return true;
                    }
                    std::filesystem::remove(out_path, ec);
                } else {
                    avformat_free_context(oc);
                    av_dict_free(&opts);
                    avcodec_free_context(&ctx);
                }
            } else {
                av_dict_free(&opts);
                avcodec_free_context(&ctx);
            }
        }
    }

    // Fallback: pipe rawvideo into ffmpeg -c:v libsvtav1
    const std::string ffmpeg_bin = find_ffmpeg_executable();
    const std::string raw_tmp = out_path + ".tmp.yuv";
    {
        std::ofstream raw_ofs(raw_tmp, std::ios::binary | std::ios::trunc);
        if (!raw_ofs) return false;
        const int uv_w = enc_w >> 1;
        const int uv_h = enc_h >> 1;
        for (int f = 0; f < nframes; ++f) {
            for (int r = 0; r < enc_h; ++r) {
                raw_ofs.write(reinterpret_cast<const char*>(
                    y_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * y_stride), enc_w);
            }
            for (int r = 0; r < uv_h; ++r) {
                raw_ofs.write(reinterpret_cast<const char*>(
                    u_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride), uv_w);
            }
            for (int r = 0; r < uv_h; ++r) {
                raw_ofs.write(reinterpret_cast<const char*>(
                    v_planes[static_cast<size_t>(f)] + static_cast<size_t>(r) * uv_stride), uv_w);
            }
        }
    }
    std::ostringstream args;
    args << "-y -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s "
         << enc_w << "x" << enc_h << " -r " << std::max(1, fps_num) << "/" << std::max(1, fps_den)
         << " -i \"" << raw_tmp << "\" -c:v libsvtav1 -preset 8 -crf " << crf
         << " -g " << std::max(1, keyint) << " \"" << out_path << "\"";
    const bool ok = run_ffmpeg_command(ffmpeg_bin, args.str());
    std::filesystem::remove(raw_tmp, ec);
    return ok && std::filesystem::exists(out_path, ec) && std::filesystem::file_size(out_path, ec) > 0;
}

bool synthesize_h264_clip_inproc(
    const std::string& out_mp4,
    int width,
    int height,
    int num_frames,
    int fps_num,
    int fps_den,
    int crf_or_qp,
    int keyint) {

    std::vector<std::vector<uint8_t>> y, u, v;
    generate_synthetic_moving_yuv420p(width, height, num_frames, y, u, v, 0);
    std::vector<const uint8_t*> yp(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> up(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> vp(static_cast<size_t>(num_frames));
    for (int f = 0; f < num_frames; ++f) {
        yp[static_cast<size_t>(f)] = y[static_cast<size_t>(f)].data();
        up[static_cast<size_t>(f)] = u[static_cast<size_t>(f)].data();
        vp[static_cast<size_t>(f)] = v[static_cast<size_t>(f)].data();
    }
    return encode_yuv420p_openh264_mp4(
        out_mp4, width, height, fps_num, fps_den,
        yp, width, up, vp, (width + 1) >> 1, crf_or_qp, keyint, 3, 2);
}

bool synthesize_hevc_clip_inproc(
    const std::string& out_mp4,
    int width,
    int height,
    int num_frames,
    int fps_num,
    int fps_den,
    int crf_or_qp,
    int keyint,
    int bframes) {

    std::vector<std::vector<uint8_t>> y, u, v;
    generate_synthetic_moving_yuv420p(width, height, num_frames, y, u, v, 6);
    std::vector<const uint8_t*> yp(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> up(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> vp(static_cast<size_t>(num_frames));
    for (int f = 0; f < num_frames; ++f) {
        yp[static_cast<size_t>(f)] = y[static_cast<size_t>(f)].data();
        up[static_cast<size_t>(f)] = u[static_cast<size_t>(f)].data();
        vp[static_cast<size_t>(f)] = v[static_cast<size_t>(f)].data();
    }
    return encode_yuv420p_kvazaar_mp4(
        out_mp4, width, height, fps_num, fps_den,
        yp, width, up, vp, (width + 1) >> 1, crf_or_qp, keyint, bframes, 2, 2);
}

bool synthesize_av1_clip_inproc(
    const std::string& out_path,
    int width,
    int height,
    int num_frames,
    int fps_num,
    int fps_den,
    int crf,
    int keyint) {

    std::vector<std::vector<uint8_t>> y, u, v;
    generate_synthetic_moving_yuv420p(width, height, num_frames, y, u, v, 4);
    std::vector<const uint8_t*> yp(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> up(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> vp(static_cast<size_t>(num_frames));
    for (int f = 0; f < num_frames; ++f) {
        yp[static_cast<size_t>(f)] = y[static_cast<size_t>(f)].data();
        up[static_cast<size_t>(f)] = u[static_cast<size_t>(f)].data();
        vp[static_cast<size_t>(f)] = v[static_cast<size_t>(f)].data();
    }
    return encode_yuv420p_av1_container(
        out_path, width, height, fps_num, fps_den,
        yp, width, up, vp, (width + 1) >> 1, crf, keyint, 3);
}

bool encode_yuv420p_vp8_webm_inproc(
    const std::string& out_webm,
    int width,
    int height,
    int fps_num,
    int fps_den,
    const std::vector<const uint8_t*>& y_planes,
    int y_stride,
    const std::vector<const uint8_t*>& u_planes,
    const std::vector<const uint8_t*>& v_planes,
    int uv_stride,
    int cq_level,
    int keyint,
    int threads) {
    return encode_yuv420p_libvpx_webm_inproc(
        true, out_webm, width, height, fps_num, fps_den,
        y_planes, y_stride, u_planes, v_planes, uv_stride, cq_level, keyint, threads);
}

bool synthesize_vp8_clip_inproc(
    const std::string& out_webm,
    int width,
    int height,
    int num_frames,
    int fps_num,
    int fps_den,
    int cq_level,
    int keyint) {

    std::vector<std::vector<uint8_t>> y, u, v;
    generate_synthetic_moving_yuv420p(width, height, num_frames, y, u, v, 5);
    std::vector<const uint8_t*> yp(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> up(static_cast<size_t>(num_frames));
    std::vector<const uint8_t*> vp(static_cast<size_t>(num_frames));
    for (int f = 0; f < num_frames; ++f) {
        yp[static_cast<size_t>(f)] = y[static_cast<size_t>(f)].data();
        up[static_cast<size_t>(f)] = u[static_cast<size_t>(f)].data();
        vp[static_cast<size_t>(f)] = v[static_cast<size_t>(f)].data();
    }
    return encode_yuv420p_vp8_webm_inproc(
        out_webm, width, height, fps_num, fps_den,
        yp, width, up, vp, (width + 1) >> 1, cq_level, keyint, 2);
}

bool build_discovery_corpus(
    const MultiGpuManager& gpu_mgr,
    const std::vector<std::string>& input_h264_files,
    const std::string& scratch_dir,
    int synthetic_clips_if_empty,
    std::vector<FrameCompressedIR>& out_frames,
    std::vector<SuperblockOracleSample>& out_oracle_samples,
    SourceCodecKind codec,
    DiscoveryConfig* io_cfg,
    std::vector<std::string>* out_val_clips) {

    (void)synthetic_clips_if_empty;
    out_frames.clear();
    out_oracle_samples.clear();

    const Stopwatch corpus_sw;
    const bool use_disk_cache = (io_cfg != nullptr) ? io_cfg->use_disk_cache : true;
    const double oracle_budget_sec = (io_cfg != nullptr) ? io_cfg->oracle_budget_sec : 0.0;
    const bool smoke_budget_requested = (oracle_budget_sec > 0.0 && oracle_budget_sec < 45.0);
    const bool ultra_short_smoke = (oracle_budget_sec > 0.0 && oracle_budget_sec < 12.0);
    const bool is_vp9 = (codec == SourceCodecKind::VP9);
    const bool no_bframes = (codec == SourceCodecKind::VP9 || codec == SourceCodecKind::VP8);

    const VideoPathsConfig vp_cfg =
        load_video_paths_config((io_cfg != nullptr) ? io_cfg->video_paths_file : "");
    if (!vp_cfg.resolved_file_path.empty() && (io_cfg == nullptr || io_cfg->verbose)) {
        printf("[VideoPaths] Loaded %zu training video(s) and %zu holdout(s) from '%s'.\n",
               vp_cfg.videos.size(), vp_cfg.holdouts.size(), vp_cfg.resolved_file_path.c_str());
    }

    const std::filesystem::path cache_dir = resolve_discovery_cache_dir_v3(codec);
    const std::filesystem::path samples_cache_path = resolve_samples_cache_path_v3(codec);
    const char* ext = codec_container_ext(codec);

    std::vector<std::string> clip_paths;
    std::vector<int> clip_src_crfs;
    std::vector<std::string> val_clips;

    std::vector<std::string> allowed_user_inputs;
    for (const std::string& raw_in : input_h264_files) {
        if (is_holdout_video_path(raw_in, vp_cfg.holdouts)) {
            std::fprintf(stderr, "[Corpus] Skipping strictly held-out benchmark clip: '%s'\n",
                         raw_in.c_str());
            continue;
        }
        allowed_user_inputs.push_back(raw_in);
    }

    uint32_t active_tier = 2u;
    if (!allowed_user_inputs.empty()) {
        active_tier = 1u;
        const std::filesystem::path tmp_dir =
            scratch_dir.empty() ? cache_dir : std::filesystem::path(scratch_dir);
        std::error_code ec;
        std::filesystem::create_directories(tmp_dir, ec);

        for (size_t idx = 0; idx < allowed_user_inputs.size(); ++idx) {
            const std::string& upath = allowed_user_inputs[idx];
            auto probe_fe = create_source_frontend(upath);
            if (probe_fe && probe_fe->stream_info().codec == codec) {
                probe_fe->close();
                clip_paths.push_back(upath);
                clip_src_crfs.push_back(0);
            } else {
                if (probe_fe) probe_fe->close();
                ProbedVideoMeta vmeta{};
                if (!probe_input_video_geometry(upath, vmeta)) continue;
                const int max_dim = std::max(vmeta.width, vmeta.height);
                const double scale = (max_dim > 768) ? (768.0 / static_cast<double>(max_dim)) : 1.0;
                const int dst_w = std::max(64, (static_cast<int>(std::lround(vmeta.width * scale)) + 4) & ~7);
                const int dst_h = std::max(64, (static_cast<int>(std::lround(vmeta.height * scale)) + 4) & ~7);

                PlanarYuvSequence seq{};
                if (!decode_video_segment_yuv420p(upath, 0.0, false, dst_w, dst_h, 40, seq)) {
                    continue;
                }
                const int crf = is_vp9 ? kVp9CrfLadderV3[idx % 3] : kCrfLadderV3[idx % 5];
                const int bf = no_bframes ? 0 : kBframesCycle[idx % 3];
                const std::filesystem::path transcoded =
                    tmp_dir / ("user_reenc_" + std::to_string(idx) + "_crf" + std::to_string(crf) + ext);
                if (encode_planar_sequence_for_codec(
                        codec, seq, transcoded.generic_string(), crf, bf, smoke_budget_requested)) {
                    clip_paths.push_back(transcoded.generic_string());
                    clip_src_crfs.push_back(crf);
                }
            }
        }
    } else {
        std::vector<CorpusEncodeJob> jobs;
        build_corpus_encode_jobs_v3(
            codec, vp_cfg, cache_dir, /*compact_smoke=*/false, /*ultra_short_smoke=*/false, jobs);

        bool all_full_cached = use_disk_cache && !jobs.empty();
        if (all_full_cached) {
            std::error_code fec;
            for (const auto& jb : jobs) {
                if (!std::filesystem::exists(jb.out_path, fec) ||
                    std::filesystem::file_size(jb.out_path, fec) <= 512) {
                    all_full_cached = false;
                    break;
                }
            }
        }

        const bool compact_smoke = smoke_budget_requested && !all_full_cached;
        active_tier = compact_smoke ? 1u : 2u;
        if (compact_smoke) {
            build_corpus_encode_jobs_v3(codec, vp_cfg, cache_dir, /*compact_smoke=*/true, ultra_short_smoke, jobs);
        }

        const int total_jobs = static_cast<int>(jobs.size());
        std::vector<uint8_t> job_ok(static_cast<size_t>(total_jobs), 0);
        printf("[Corpus-v3] Preparing %d %s clips (tier=%u, cache=%s) in '%s'...\n",
               total_jobs, codec_display_label(codec), active_tier,
               use_disk_cache ? "on" : "rebuild", cache_dir.generic_string().c_str());

        const int omp_workers = (codec == SourceCodecKind::H265) ? 4 : 16;
        #pragma omp parallel for num_threads(omp_workers) schedule(dynamic, 1)
        for (int j = 0; j < total_jobs; ++j) {
            std::error_code fec;
            const auto& jb = jobs[static_cast<size_t>(j)];
            const std::filesystem::path out_p(jb.out_path);
            if (use_disk_cache && std::filesystem::exists(out_p, fec) &&
                std::filesystem::file_size(out_p, fec) > 512) {
                job_ok[static_cast<size_t>(j)] = 1;
                continue;
            }

            PlanarYuvSequence seq{};
            bool have_seq = false;
            if (jb.is_real_video) {
                have_seq = decode_video_segment_yuv420p(
                    jb.src_video_path, jb.start_sec, jb.crop_left_half,
                    jb.width, jb.height, jb.frames, seq);
            } else {
                seq.width = jb.width;
                seq.height = jb.height;
                seq.fps_num = 30;
                seq.fps_den = 1;
                generate_synthetic_moving_yuv420p(
                    jb.width, jb.height, jb.frames, seq.y, seq.u, seq.v, jb.synth_seed);
                have_seq = true;
            }

            if (have_seq &&
                encode_planar_sequence_for_codec(
                    codec, seq, jb.out_path, jb.src_crf, jb.bframes, compact_smoke) &&
                std::filesystem::exists(out_p, fec) &&
                std::filesystem::file_size(out_p, fec) > 512) {
                job_ok[static_cast<size_t>(j)] = 1;
            }
        }

        std::string role_paths[5];
        for (int j = 0; j < total_jobs; ++j) {
            if (!job_ok[static_cast<size_t>(j)]) continue;
            const auto& jb = jobs[static_cast<size_t>(j)];
            if (is_holdout_video_path(jb.out_path, vp_cfg.holdouts)) continue;
            clip_paths.push_back(jb.out_path);
            clip_src_crfs.push_back(jb.src_crf);
            if (jb.val_role >= 1 && jb.val_role <= 4 && role_paths[jb.val_role].empty()) {
                role_paths[jb.val_role] = jb.out_path;
            }
        }
        for (int r = 1; r <= 4; ++r) {
            if (!role_paths[r].empty() && !is_holdout_video_path(role_paths[r], vp_cfg.holdouts)) {
                val_clips.push_back(role_paths[r]);
            }
        }
    }

    for (const std::string& cp : clip_paths) {
        if (val_clips.size() >= 4) break;
        if (is_holdout_video_path(cp, vp_cfg.holdouts)) continue;
        if (std::find(val_clips.begin(), val_clips.end(), cp) == val_clips.end()) {
            val_clips.push_back(cp);
        }
    }
    if (io_cfg != nullptr) io_cfg->validation_clip_paths = val_clips;
    if (out_val_clips != nullptr) *out_val_clips = val_clips;

    if (clip_paths.empty()) {
        std::fprintf(stderr, "[Corpus-v3] Error: Zero usable %s training clips.\n", codec_display_label(codec));
        return false;
    }

    struct ClipDecodeSpan {
        int begin = 0;
        int count = 0;
        int nom_cq = 28;
        int src_base_qindex = 112;
    };
    std::vector<ClipDecodeSpan> clip_spans;
    std::vector<int> ref_indices;
    std::vector<int> qindices;
    size_t inter_frame_count = 0;
    const int poc_per_pts = (codec == SourceCodecKind::H264) ? 2 : 1;

    for (size_t cp_idx = 0; cp_idx < clip_paths.size(); ++cp_idx) {
        const std::string& path = clip_paths[cp_idx];
        const int clip_src_crf = (cp_idx < clip_src_crfs.size()) ? clip_src_crfs[cp_idx] : 0;
        if (is_holdout_video_path(path, vp_cfg.holdouts)) continue;
        auto frontend = create_source_frontend(path);
        if (!frontend) continue;

        const int clip_start_idx = static_cast<int>(out_frames.size());
        int last_kf_idx = clip_start_idx;
        int last_pi_idx = -1;
        double qindex_sum = 0.0;
        int qindex_cnt = 0;
        FrameCompressedIR frame;

        while (frontend->read_next_frame(frame)) {
            const int cur_idx = static_cast<int>(out_frames.size());
            size_t inter_b4_cnt = 0, l1_b4_cnt = 0;
            for (const auto& sb : frame.blocks_4x4) {
                if (!(sb.flags & SB4_FLAG_IS_INTRA)) {
                    ++inter_b4_cnt;
                    if (sb.flags & SB4_FLAG_HAS_L1) ++l1_b4_cnt;
                }
            }
            if (frame.is_keyframe == 0 && frame.slice_type == 0 && inter_b4_cnt > 0) {
                frame.slice_type = (l1_b4_cnt * 8 > inter_b4_cnt) ? 2 : 1;
            }

            const bool is_intra_or_reset =
                (frame.is_keyframe != 0) || (inter_b4_cnt == 0) || (last_pi_idx < 0) ||
                (cur_idx == clip_start_idx) ||
                (out_frames[static_cast<size_t>(last_pi_idx)].width != frame.width) ||
                (out_frames[static_cast<size_t>(last_pi_idx)].height != frame.height);

            if (is_intra_or_reset) {
                ref_indices.push_back(-1);
                last_kf_idx = cur_idx;
                last_pi_idx = cur_idx;
            } else {
                int chosen_ref = last_pi_idx;
                if (frame.b4_ref_dist_l0.size() == frame.blocks_4x4.size() && !frame.blocks_4x4.empty()) {
                    int dist_hist[128] = {};
                    for (size_t k = 0; k < frame.blocks_4x4.size(); ++k) {
                        if (!(frame.blocks_4x4[k].flags & SB4_FLAG_IS_INTRA)) {
                            const int d = static_cast<int>(frame.b4_ref_dist_l0[k]);
                            if (d >= 1 && d <= 127) ++dist_hist[d];
                        }
                    }
                    int best_d = 0, best_cnt = 0;
                    for (int d = 1; d <= 127; ++d) {
                        if (dist_hist[d] > best_cnt) { best_cnt = dist_hist[d]; best_d = d; }
                    }
                    if (best_cnt > 0) {
                        const int32_t target_poc = frame.poc - best_d;
                        bool matched_poc = false;
                        for (int prev = cur_idx - 1; prev >= last_kf_idx; --prev) {
                            const auto& pf = out_frames[static_cast<size_t>(prev)];
                            if (pf.poc == target_poc && pf.width == frame.width && pf.height == frame.height) {
                                chosen_ref = prev;
                                matched_poc = true;
                                break;
                            }
                        }
                        if (!matched_poc) {
                            const int pts_step = std::max(1, (best_d + (poc_per_pts >> 1)) / poc_per_pts);
                            const int cand_ref = cur_idx - pts_step;
                            if (cand_ref >= last_kf_idx &&
                                out_frames[static_cast<size_t>(cand_ref)].width == frame.width &&
                                out_frames[static_cast<size_t>(cand_ref)].height == frame.height) {
                                chosen_ref = cand_ref;
                            }
                        }
                    }
                }
                ref_indices.push_back(chosen_ref);
                ++inter_frame_count;
                if (frame.slice_type != 2) last_pi_idx = cur_idx;
            }

            const int qp_rounded = std::clamp(static_cast<int>(std::lround(frame.qp_mean)), 0, 51);
            const int nom_qindex = std::clamp(h264_qp_to_nominal_vp9_qindex(qp_rounded), 0, 255);
            qindices.push_back(nom_qindex);
            qindex_sum += static_cast<double>(nom_qindex);
            ++qindex_cnt;
            out_frames.push_back(std::move(frame));
        }
        frontend->close();

        const int clip_cnt = static_cast<int>(out_frames.size()) - clip_start_idx;
        if (clip_cnt >= 2) {
            const int mean_qi = (qindex_cnt > 0) ? static_cast<int>(std::lround(qindex_sum / qindex_cnt)) : 128;
            const int src_base_qi = (is_vp9 && clip_src_crf > 0)
                ? std::min(mean_qi, std::clamp(clip_src_crf * 4, 0, 255))
                : mean_qi;
            clip_spans.push_back({clip_start_idx, clip_cnt, snap_qindex_to_probe_cq(mean_qi), src_base_qi});
        }
    }

    if (out_frames.empty() || inter_frame_count == 0 || clip_spans.empty()) {
        std::fprintf(stderr, "[Corpus-v3] Error: No valid inter frames decoded across %zu clip(s).\n",
                     clip_paths.size());
        return false;
    }

    if (use_disk_cache && allowed_user_inputs.empty()) {
        const uint32_t min_tier = smoke_budget_requested ? 1u : 2u;
        if (load_oracle_samples_cache_v3(samples_cache_path, codec, min_tier, out_oracle_samples) &&
            !out_oracle_samples.empty()) {
            size_t cf_sbs = 0, boosted_sbs = 0;
            for (const auto& s : out_oracle_samples) {
                if (s.has_libvpx_cf) ++cf_sbs;
                if (s.is_boosted_frame) ++boosted_sbs;
            }
            printf("[Corpus-v3] Loaded cached Oracle v3 binary '%s': %zu SBs (%zu libvpx-CF, %zu boosted) in %.2f s.\n",
                   samples_cache_path.generic_string().c_str(),
                   out_oracle_samples.size(), cf_sbs, boosted_sbs, corpus_sw.elapsed_sec());
            return true;
        }
    }

    std::call_once(g_libvpx_probe_init_once, hcdt_init_libvpx_cf_probe_once);

    struct ProbeJobSpec { int span_idx; int cq; int cpu_used; bool primary; };
    std::vector<ProbeJobSpec> probe_jobs;
    static constexpr int kCqLadder[4] = {20, 28, 36, 44};
    if (is_vp9) {
        std::vector<int> primary_cq_per_span(clip_spans.size(), 44);
        int downward_rot = 0;
        for (int s = 0; s < static_cast<int>(clip_spans.size()); ++s) {
            const int src_qi = clip_spans[static_cast<size_t>(s)].src_base_qindex;
            int down_cqs[4] = {};
            int n_down = 0;
            int near_cqs[4] = {};
            int n_near = 0;
            for (int cq : kCqLadder) {
                const int tgt_qi = cq * 4;
                if (tgt_qi >= src_qi + 16) {
                    down_cqs[n_down++] = cq;
                } else if (tgt_qi >= src_qi) {
                    near_cqs[n_near++] = cq;
                }
            }
            int chosen_cq = 44;
            if (n_down > 0) {
                chosen_cq = down_cqs[downward_rot % n_down];
                ++downward_rot;
            } else if (n_near > 0) {
                chosen_cq = near_cqs[0];
            }
            primary_cq_per_span[static_cast<size_t>(s)] = chosen_cq;
            const int cpu = (active_tier == 1u) ? 2 : ((s % 3 == 0) ? 0 : 1);
            probe_jobs.push_back({s, chosen_cq, cpu, true});
        }

        if (allowed_user_inputs.empty()) {
            const int max_cq20_near = (active_tier >= 2u) ? 10 : 2;
            int added_cq20 = 0, added_cq28 = 0, added_cq36 = 0;
            for (int s = 0; s < static_cast<int>(clip_spans.size()); ++s) {
                const int src_qi = clip_spans[static_cast<size_t>(s)].src_base_qindex;
                const int cpu = (active_tier == 1u) ? 2 : ((s % 2 == 0) ? 0 : 1);
                if (80 >= src_qi && 80 < src_qi + 16 && added_cq20 < max_cq20_near) {
                    probe_jobs.push_back({s, 20, cpu, false});
                    ++added_cq20;
                } else if (active_tier >= 2u && 112 >= src_qi && 112 < src_qi + 16 && added_cq28 < 3) {
                    probe_jobs.push_back({s, 28, cpu, false});
                    ++added_cq28;
                } else if (active_tier >= 2u && 144 >= src_qi && 144 < src_qi + 16 && added_cq36 < 3) {
                    probe_jobs.push_back({s, 36, cpu, false});
                    ++added_cq36;
                }
            }

            if (active_tier >= 2u) {
                int added_down = 0;
                for (int k = 0; k < static_cast<int>(clip_spans.size()) && added_down < 20; ++k) {
                    const int s = (k * 5) % static_cast<int>(clip_spans.size());
                    const int src_qi = clip_spans[static_cast<size_t>(s)].src_base_qindex;
                    const int pri_cq = primary_cq_per_span[static_cast<size_t>(s)];
                    int alt_cq = 0;
                    for (int cq : kCqLadder) {
                        if (cq != pri_cq && cq * 4 >= src_qi + 16) {
                            alt_cq = cq;
                            break;
                        }
                    }
                    if (alt_cq > 0) {
                        probe_jobs.push_back({s, alt_cq, (added_down % 2 == 0) ? 0 : 1, false});
                        ++added_down;
                    }
                }
            }
        }
    } else {
        for (int s = 0; s < static_cast<int>(clip_spans.size()); ++s) {
            const int cpu = (active_tier == 1u) ? 2 : ((s % 3 == 0) ? 0 : 1);
            probe_jobs.push_back({s, clip_spans[static_cast<size_t>(s)].nom_cq, cpu, true});
        }
        if (active_tier >= 2u && allowed_user_inputs.empty()) {
            const int extra = std::min<int>(32, static_cast<int>(clip_spans.size()));
            for (int k = 0; k < extra; ++k) {
                const int s = (k * 5) % static_cast<int>(clip_spans.size());
                const int base_cq = clip_spans[static_cast<size_t>(s)].nom_cq;
                const int alt_cq = kCqLadder[((base_cq / 8) + 2) & 3];
                probe_jobs.push_back({s, alt_cq, (k % 2 == 0) ? 0 : 1, false});
            }
        }
    }

    const double rem_oracle_sec = (oracle_budget_sec > 0.0)
        ? std::max(3.0, oracle_budget_sec - corpus_sw.elapsed_sec())
        : 480.0;
    const double probe_deadline_sec = (oracle_budget_sec > 0.0)
        ? std::max(2.0, 0.54 * rem_oracle_sec)
        : 420.0;

    const int num_probe_jobs = static_cast<int>(probe_jobs.size());
    std::vector<std::vector<OracleFrameTaskSpec>> job_tasks(static_cast<size_t>(num_probe_jobs));
    std::vector<uint8_t> span_probed(clip_spans.size(), 0);
    std::atomic<int> next_probe{0};
    Stopwatch probe_sw;

    printf("[Corpus-v3] Running 16T stock libvpx counterfactual & ARNR pass (%d jobs, budget %.1fs)...\n",
           num_probe_jobs, probe_deadline_sec);

    #pragma omp parallel num_threads(16)
    {
        while (true) {
            if (probe_sw.elapsed_sec() >= probe_deadline_sec) break;
            const int j = next_probe.fetch_add(1);
            if (j >= num_probe_jobs) break;

            const ProbeJobSpec& jb = probe_jobs[static_cast<size_t>(j)];
            const ClipDecodeSpan& sp = clip_spans[static_cast<size_t>(jb.span_idx)];
            const FrameCompressedIR& f0 = out_frames[static_cast<size_t>(sp.begin)];
            std::vector<const uint8_t*> yp(static_cast<size_t>(sp.count));
            std::vector<const uint8_t*> up(static_cast<size_t>(sp.count));
            std::vector<const uint8_t*> vp(static_cast<size_t>(sp.count));
            bool dims_uniform = true;
            for (int f = 0; f < sp.count; ++f) {
                const auto& fr = out_frames[static_cast<size_t>(sp.begin + f)];
                if (fr.width != f0.width || fr.height != f0.height ||
                    fr.y_stride != f0.y_stride || fr.uv_stride != f0.uv_stride) {
                    dims_uniform = false;
                    break;
                }
                yp[static_cast<size_t>(f)] = fr.y_plane.data();
                up[static_cast<size_t>(f)] = fr.u_plane.data();
                vp[static_cast<size_t>(f)] = fr.v_plane.data();
            }
            if (!dims_uniform) continue;

            HcdtCfFrameRecord* recs = nullptr;
            int nrecs = 0;
            if (hcdt_probe_libvpx_clip(
                    f0.width, f0.height, sp.count,
                    yp.data(), f0.y_stride, up.data(), vp.data(), f0.uv_stride,
                    jb.cq, jb.cpu_used, 32, &recs, &nrecs) &&
                recs != nullptr && nrecs > 0) {
                auto& dst = job_tasks[static_cast<size_t>(j)];
                dst.reserve(static_cast<size_t>(nrecs));
                for (int r = 0; r < nrecs; ++r) {
                    const HcdtCfFrameRecord& rc = recs[r];
                    if (rc.cur_src_idx < 0 || rc.cur_src_idx >= sp.count) continue;
                    const int fi = sp.begin + rc.cur_src_idx;
                    int lref = (rc.last_src_idx >= 0 && rc.last_src_idx < sp.count && rc.last_src_idx != rc.cur_src_idx)
                        ? (sp.begin + rc.last_src_idx)
                        : ref_indices[static_cast<size_t>(fi)];
                    if (lref < sp.begin || lref >= sp.begin + sp.count || lref == fi) continue;

                    OracleFrameTaskSpec t{};
                    t.frame_idx = fi;
                    t.last_ref_idx = lref;
                    t.cur_pts_idx = rc.cur_src_idx;
                    t.last_pts_idx = lref - sp.begin;
                    if (rc.alt_src_idx >= 0 && rc.alt_src_idx < sp.count &&
                        (sp.begin + rc.alt_src_idx) != lref) {
                        t.alt_ref_idx = sp.begin + rc.alt_src_idx;
                        t.alt_pts_idx = rc.alt_src_idx;
                        if (rc.has_alt_recon && rc.alt_recon_y != nullptr) {
                            const size_t y_sz = static_cast<size_t>(f0.width) * static_cast<size_t>(f0.height);
                            t.alt_ref_y_override.assign(rc.alt_recon_y, rc.alt_recon_y + y_sz);
                            t.alt_ref_y_stride = f0.width;
                        }
                    }
                    t.qindex = std::clamp(rc.base_qindex, 0, 255);
                    t.is_boosted_frame = rc.is_boosted;
                    t.has_libvpx_cf = 1;
                    t.qp_band = qp_band_from_qindex(t.qindex);
                    const size_t nmi = static_cast<size_t>(rc.mi_rows) * static_cast<size_t>(rc.mi_cols);
                    if (rc.mi_grid != nullptr && nmi > 0) {
                        t.mi_cf.resize(nmi);
                        std::memcpy(t.mi_cf.data(), rc.mi_grid, nmi * sizeof(LibvpxMiCounterfactual));
                    }
                    dst.push_back(std::move(t));
                }
                if (jb.primary && !dst.empty()) {
                    span_probed[static_cast<size_t>(jb.span_idx)] = 1;
                }
            }
            hcdt_free_cf_records(recs, nrecs);
        }
    }

    std::vector<OracleFrameTaskSpec> tasks;
    for (auto& jt : job_tasks) {
        for (auto& t : jt) tasks.push_back(std::move(t));
    }
    for (size_t s = 0; s < clip_spans.size(); ++s) {
        if (span_probed[s]) continue;
        const ClipDecodeSpan& sp = clip_spans[s];
        for (int f = 1; f < sp.count; ++f) {
            const int fi = sp.begin + f;
            const int ri = ref_indices[static_cast<size_t>(fi)];
            if (ri < sp.begin || ri >= sp.begin + sp.count) continue;
            OracleFrameTaskSpec t{};
            t.frame_idx = fi;
            t.last_ref_idx = ri;
            t.cur_pts_idx = f;
            t.last_pts_idx = ri - sp.begin;
            if (f + 8 < sp.count) {
                t.alt_ref_idx = sp.begin + f + 8;
                t.alt_pts_idx = f + 8;
            }
            t.qindex = is_vp9
                ? std::clamp(std::max(qindices[static_cast<size_t>(fi)], sp.src_base_qindex) + 24, 0, 255)
                : qindices[static_cast<size_t>(fi)];
            t.is_boosted_frame = (f % 12 == 0) ? 1 : 0;
            t.has_libvpx_cf = 0;
            t.qp_band = qp_band_from_qindex(t.qindex);
            tasks.push_back(std::move(t));
        }
    }

    Stopwatch gpu_sw;
    printf("[Corpus-v3] Probed %zu frame tasks in %.2f s. Running Dual-GPU Oracle RDO on %d GPU(s)...\n",
           tasks.size(), probe_sw.elapsed_sec(), gpu_mgr.num_gpus());
    {
        std::vector<std::vector<OracleFrameTaskSpec>>().swap(job_tasks);
    }
    gpu_compute_oracle_corpus_dual_gpu(gpu_mgr, out_frames, tasks, out_oracle_samples);
    {
        std::vector<OracleFrameTaskSpec>().swap(tasks);
        const size_t seg_stride = std::max<size_t>(1u, out_frames.size() / 24u);
        for (size_t fi = 0; fi < out_frames.size(); ++fi) {
            auto& fr = out_frames[fi];
            if ((fi % seg_stride) != 0u || fr.is_keyframe != 0) {
                std::vector<uint8_t>().swap(fr.y_plane);
            }
            std::vector<uint8_t>().swap(fr.u_plane);
            std::vector<uint8_t>().swap(fr.v_plane);
            std::vector<SubBlock4x4Meta>().swap(fr.blocks_4x4);
            std::vector<int8_t>().swap(fr.b4_ref_dist_l0);
            std::vector<int8_t>().swap(fr.b4_ref_dist_l1);
        }
    }

    size_t cf_sbs = 0, boosted_sbs = 0;
    for (const auto& s : out_oracle_samples) {
        if (s.has_libvpx_cf) ++cf_sbs;
        if (s.is_boosted_frame) ++boosted_sbs;
    }
    printf("[Corpus-v3] Extracted %zu 64x64 SB Oracle samples (%zu libvpx-CF, %zu boosted) in %.2f s.\n",
           out_oracle_samples.size(), cf_sbs, boosted_sbs, gpu_sw.elapsed_sec());

    if (allowed_user_inputs.empty() && !out_oracle_samples.empty() && use_disk_cache) {
        save_oracle_samples_cache_v3(
            samples_cache_path, codec, active_tier,
            static_cast<uint32_t>(clip_paths.size()), out_oracle_samples);
    }
    return !out_oracle_samples.empty();
}

} // namespace hcdt
