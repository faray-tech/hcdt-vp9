#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>

#define HCDT_CUDA_CHECK(expr)                                                      \
    do {                                                                           \
        cudaError_t _err = (expr);                                                 \
        if (_err != cudaSuccess) {                                                 \
            char _msg[512];                                                        \
            snprintf(_msg, sizeof(_msg), "CUDA error at %s:%d (%s): %s",           \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_err));         \
            throw std::runtime_error(_msg);                                        \
        }                                                                          \
    } while (0)

namespace hcdt {

constexpr int kSbSize = 64;
constexpr int kMiSize = 8;
constexpr int kMaxSegments = 8;

struct Stopwatch {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_tp = Clock::now();

    void reset() { start_tp = Clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start_tp).count();
    }
    double elapsed_sec() const {
        return std::chrono::duration<double>(Clock::now() - start_tp).count();
    }
};

struct GpuDeviceDesc {
    int device_id = 0;
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    size_t total_vram_bytes = 0;
    bool p2p_with_0 = false;
};

class MultiGpuManager {
public:
    explicit MultiGpuManager(int max_gpus = 2);
    ~MultiGpuManager();

    MultiGpuManager(const MultiGpuManager&) = delete;
    MultiGpuManager& operator=(const MultiGpuManager&) = delete;

    int num_gpus() const { return static_cast<int>(devices_.size()); }
    const GpuDeviceDesc& device(int idx) const { return devices_.at(idx); }
    cudaStream_t stream(int idx) const { return streams_.at(idx); }
    bool has_direct_p2p() const { return direct_p2p_enabled_; }

    void synchronize_all() const;
    void print_summary() const;

private:
    std::vector<GpuDeviceDesc> devices_;
    std::vector<cudaStream_t> streams_;
    bool direct_p2p_enabled_ = false;
};

inline bool ffmpeg_run_probe_cmd(const std::string& ffmpeg_bin,
                                 const char* args,
                                 const char* required_substr = nullptr) {
    if (ffmpeg_bin.empty()) return false;
#ifdef _WIN32
    const std::string cmd = "\"\"" + ffmpeg_bin + "\" " + args + " 2>nul\"";
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    const std::string cmd = "\"" + ffmpeg_bin + "\" " + args + " 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) return false;
    char line[512];
    bool matched = (required_substr == nullptr);
    while (std::fgets(line, sizeof(line), pipe) != nullptr) {
        if (required_substr != nullptr && std::strstr(line, required_substr) != nullptr) {
            matched = true;
        }
    }
#ifdef _WIN32
    const int rc = _pclose(pipe);
#else
    const int rc = pclose(pipe);
#endif
    return (rc == 0) && matched;
}

inline bool ffmpeg_supports_encoder(const std::string& ffmpeg_bin, const char* encoder_name) {
    if (!encoder_name || encoder_name[0] == '\0') return false;
    return ffmpeg_run_probe_cmd(ffmpeg_bin, "-hide_banner -encoders", encoder_name);
}

inline std::string find_ffmpeg_executable(bool require_libvpx_vp9 = false,
                                          bool* out_has_libvpx_vp9 = nullptr) {
    auto trim_quotes = [](std::string s) -> std::string {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
        if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
            s = s.substr(1, s.size() - 2);
        }
        return s;
    };
    auto file_exists_c = [](const std::string& p) -> bool {
        FILE* fp = std::fopen(p.c_str(), "rb");
        if (fp) {
            std::fclose(fp);
            return true;
        }
        return false;
    };

    std::vector<std::string> candidates;
    if (const char* env_ff = std::getenv("HCDT_FFMPEG")) {
        std::string cleaned = trim_quotes(env_ff);
        if (!cleaned.empty()) {
            candidates.push_back(std::move(cleaned));
        }
    }
    candidates.emplace_back("ffmpeg");
#ifdef _WIN32
    candidates.emplace_back("C:/ProgramData/chocolatey/bin/ffmpeg.exe");
#endif

    std::string fallback_exe;
    for (const std::string& cand : candidates) {
        const bool is_path_name =
            (cand.find('/') != std::string::npos || cand.find('\\') != std::string::npos);
        const bool available = is_path_name
            ? file_exists_c(cand)
            : ffmpeg_run_probe_cmd(cand, "-hide_banner -version", nullptr);
        if (!available) continue;

        if (fallback_exe.empty()) {
            fallback_exe = cand;
        }
        if (!require_libvpx_vp9) {
            if (out_has_libvpx_vp9 != nullptr) *out_has_libvpx_vp9 = true;
            return cand;
        }
        if (ffmpeg_supports_encoder(cand, "libvpx-vp9")) {
            if (out_has_libvpx_vp9 != nullptr) *out_has_libvpx_vp9 = true;
            return cand;
        }
    }

    if (out_has_libvpx_vp9 != nullptr) {
        *out_has_libvpx_vp9 = !require_libvpx_vp9 && !fallback_exe.empty();
    }
    return fallback_exe.empty() ? std::string("ffmpeg") : fallback_exe;
}

} // namespace hcdt
