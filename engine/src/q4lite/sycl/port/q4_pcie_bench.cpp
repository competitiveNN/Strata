// q4_pcie_bench.cpp - PCIe link asymmetry micro-benchmark used by the Qwen4-35B TP=2 analysis.
// Measures, per device, the achievable H2D / D2H bandwidth of a pinned host staging buffer and the
// cost of the host-staged cross-device exchange the TP all-reduce performs (D2H on dev0 + H2D on dev1).
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <vector>

namespace strata::q4lite {

int q4_pcie_bench(int dev0, int dev1, size_t bytes, int iters) {
    if (iters <= 0) iters = 20;
    if (bytes == 0) bytes = 16ull << 20;
    float* h = nullptr;
    if (cudaMallocHost(&h, bytes) != cudaSuccess) { std::fprintf(stderr, "pcie: host alloc failed\n"); return 1; }
    for (size_t i = 0; i < bytes / sizeof(float); ++i) h[i] = 0.5f;
    const double gb = static_cast<double>(bytes) / 1073741824.0;
    for (int d = 0; d < 2; ++d) {
        const int dev = d == 0 ? dev0 : dev1;
        void* p = nullptr;
        if (cudaSetDevice(dev) != cudaSuccess || cudaMalloc(&p, bytes) != cudaSuccess) {
            std::fprintf(stderr, "pcie: dev %d alloc failed\n", dev); cudaFreeHost(h); return 1;
        }
        auto bw = [&](bool h2d) {
            cudaSetDevice(dev);
            cudaMemcpy(p, h, bytes, h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i)
                cudaMemcpy(p, h, bytes, h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost);
            cudaSetDevice(dev);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return gb * iters / s;
        };
        const double h2d = bw(true), d2h = bw(false);
        std::printf("pcie dev%d %s: H2D %.2f GB/s  D2H %.2f GB/s  (%.1f MiB x %d)\n",
                    dev, h2d >= d2h ? " " : " ", h2d, d2h, bytes / 1048576.0, iters);
        cudaFree(p);
    }
    // The TP exchange: D2H from dev0 then H2D to dev1, the exact sequence tp_allreduce() runs.
    void *p0 = nullptr, *p1 = nullptr;
    cudaSetDevice(dev0); cudaMalloc(&p0, bytes);
    cudaSetDevice(dev1); cudaMalloc(&p1, bytes);
    cudaSetDevice(dev0);
    cudaMemcpy(p0, h, bytes, cudaMemcpyHostToDevice);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        cudaSetDevice(dev0); cudaMemcpy(h, p0, bytes, cudaMemcpyDeviceToHost);
        cudaSetDevice(dev1); cudaMemcpy(p1, h, bytes, cudaMemcpyHostToDevice);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("pcie exchange dev%d->dev%d: %.2f GB/s effective (%.1f MiB x %d, %.3f ms/iter)\n",
                dev0, dev1, 2.0 * gb * iters / s, bytes / 1048576.0, iters, 1000.0 * s / iters);
    cudaFree(p0); cudaFree(p1); cudaFreeHost(h);
    return 0;
}

}  // namespace strata::q4lite