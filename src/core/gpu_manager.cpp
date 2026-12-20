#include "hcdt/common.hpp"
#include <algorithm>
#include <iostream>

namespace hcdt {

MultiGpuManager::MultiGpuManager(int max_gpus) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        throw std::runtime_error("No CUDA-capable GPU detected by CUDA Runtime.");
    }

    const int use_count = (max_gpus > 0) ? std::min(count, max_gpus) : count;
    devices_.resize(use_count);
    streams_.resize(use_count, nullptr);

    for (int i = 0; i < use_count; ++i) {
        HCDT_CUDA_CHECK(cudaSetDevice(i));
        cudaDeviceProp prop{};
        HCDT_CUDA_CHECK(cudaGetDeviceProperties(&prop, i));

        devices_[i].device_id = i;
        devices_[i].name = prop.name;
        devices_[i].major = prop.major;
        devices_[i].minor = prop.minor;
        devices_[i].sm_count = prop.multiProcessorCount;
        devices_[i].total_vram_bytes = prop.totalGlobalMem;

        HCDT_CUDA_CHECK(cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking));
    }

    if (use_count >= 2) {
        int can01 = 0, can10 = 0;
        cudaDeviceCanAccessPeer(&can01, 0, 1);
        cudaDeviceCanAccessPeer(&can10, 1, 0);
        if (can01 && can10) {
            cudaSetDevice(0);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            cudaSetDevice(1);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                direct_p2p_enabled_ = true;
                devices_[0].p2p_with_0 = true;
                devices_[1].p2p_with_0 = true;
            }
        }
        // Clear any sticky non-fatal peer query status on WDDM
        cudaGetLastError();
    }

    HCDT_CUDA_CHECK(cudaSetDevice(0));
}

MultiGpuManager::~MultiGpuManager() {
    for (size_t i = 0; i < streams_.size(); ++i) {
        if (streams_[i]) {
            cudaSetDevice(static_cast<int>(i));
            cudaStreamSynchronize(streams_[i]);
            cudaStreamDestroy(streams_[i]);
        }
    }
}

void MultiGpuManager::synchronize_all() const {
    for (size_t i = 0; i < streams_.size(); ++i) {
        HCDT_CUDA_CHECK(cudaSetDevice(static_cast<int>(i)));
        HCDT_CUDA_CHECK(cudaStreamSynchronize(streams_[i]));
    }
    HCDT_CUDA_CHECK(cudaSetDevice(0));
}

void MultiGpuManager::print_summary() const {
    printf("[GPU] Initialized %d CUDA device(s) (CUDA 11.8+ compatible pipeline):\n",
           static_cast<int>(devices_.size()));
    for (const auto& d : devices_) {
        printf("  - GPU %d: %s | SM %d.%d | %d SMs | %.2f GiB VRAM\n",
               d.device_id, d.name.c_str(), d.major, d.minor, d.sm_count,
               static_cast<double>(d.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    if (devices_.size() >= 2) {
        printf("  - Multi-GPU Execution: ACTIVE (%s)\n",
               direct_p2p_enabled_
                   ? "Direct NVLink/TCC Peer Mapping"
                   : "Dual-GPU Concurrent Sharding + NVLink/Pinned Async Transfer (WDDM)");
    }
}

} // namespace hcdt
