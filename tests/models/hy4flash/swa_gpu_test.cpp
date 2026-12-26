// Compare FP16 sliding windows with the original 256-thread path using explicit cell IDs.
// The explicit list also exercises per-kernel shared-memory opt-in on the same device.
#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {
constexpr int window = 512, ring = 768, width = 576, rank = 512;
void require(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", why);
    std::exit(1);
}
void checked(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }

template <typename T> T* upload(const std::vector<T>& host) {
    T* p = nullptr;
    checked(cudaMalloc(&p, host.size() * sizeof(T)));
    checked(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

void run(int heads, int rows, int pos0, bool ragged = false) {
    MlaArgs a;
    a.heads = heads;
    if (ragged) a.scale = 0.037917f;
    std::mt19937 rng(121 + pos0);
    auto sample = [&] { return ((int) (rng() % 65536) - 32768) / 32768.f; };
    std::vector<float> q((size_t) rows * heads * width), sinks(heads), key(ring * width);
    std::vector<uint16_t> kv(key.size());
    for (float& v : q) v = sample() * 2.f;
    for (float& v : sinks) v = sample() * 6.f;
    for (size_t i = 0; i < kv.size(); ++i) {
        kv[i] = __half_as_ushort(__float2half_rn(sample()));
        key[i] = __half2float(__ushort_as_half(kv[i]));
    }
    std::vector<int32_t> first(rows), count(rows), cells(rows * window);
    for (int t = 0; t < rows; ++t) {
        constexpr int lengths[] = {0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 512};
        count[t] = ragged ? lengths[t % 16] : std::min(window, pos0 + t + 1);
        first[t] = pos0 + t + 1 - count[t];
        for (int j = 0; j < count[t]; ++j) cells[t * window + j] = (first[t] + j) % ring;
    }
    const size_t n = (size_t) rows * heads * rank;
    float *dq = upload(q), *ds = upload(sinks), *out = nullptr;
    uint16_t* dk = upload(kv);
    int32_t *df = upload(first), *dn = upload(count), *dc = upload(cells);
    checked(cudaMalloc(&out, n * sizeof(float)));
    checked(cudaStreamSynchronize(nullptr));
    cudaStream_t st;
    checked(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto launch = [&](bool indexed, int start, int len) {
        RowSpans rs{df + start, dn + start, indexed ? dc + start * window : nullptr, window, nullptr};
        // All calls exceed kMaxWindow and use the tensor-core path, which needs no merge workspace.
        mla_attend(dq + (size_t) start * heads * width, dk, rs, len, ds, a, indexed ? 0 : ring, window, nullptr, out, st);
        checked(cudaGetLastError());
    };
    auto result = [&](bool indexed, int start, int len) {
        std::vector<float> host((size_t) len * heads * rank);
        checked(cudaMemsetAsync(out, 0xff, host.size() * sizeof(float), st));
        launch(indexed, start, len);
        checked(cudaMemcpyAsync(host.data(), out, host.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        checked(cudaStreamSynchronize(st));
        for (float v : host) require(std::isfinite(v), "nonfinite SWA value");
        return host;
    };
    const auto actual = result(false, 0, rows), ref = result(true, 0, rows);
    require(std::memcmp(actual.data(), ref.data(), n * sizeof(float)) == 0, "ring versus explicit IDs");
    const auto tail = result(false, rows - 9, 9);
    require(std::memcmp(tail.data(), actual.data() + n - tail.size(), tail.size() * sizeof(float)) == 0, "shifted rows");

    // Double-precision reference for sampled heads, including empty, partial and full tiles.
    double max_error = 0, max_ref = 0;
    for (int t : {0, ragged ? 5 : rows / 2, ragged ? 15 : rows - 1}) for (int h : {0, heads - 1}) {
        const size_t row = (size_t) t * heads + h;
        double sum = std::exp((double) sinks[h]), num[rank] = {};
        for (int j = 0; j < count[t]; ++j) {
            const float* k = key.data() + cells[t * window + j] * width;
            double dot = 0;
            for (int i = 0; i < width; ++i) dot += (double) q[row * width + i] * k[i];
            const double p = std::exp(dot * a.scale);
            sum += p;
            for (int i = 0; i < rank; ++i) num[i] += p * k[i];
        }
        for (int i = 0; i < rank; ++i) {
            const double v = num[i] / sum;
            max_ref = std::max(max_ref, std::fabs(v));
            max_error = std::max(max_error, std::fabs(actual[row * rank + i] - v));
        }
    }
    const double rel = max_error / std::max(1e-30, max_ref);
    std::printf("SWA %d heads %d rows pos %d: explicit and shifted bitwise, CPU max abs %.3e rel %.3e\n",
                heads, rows, pos0, max_error, rel);
    require(rel < 0.003, "FP16 attention versus CPU");
    if (heads == 64 && rows == 256 && pos0 >= window) {
        cudaEvent_t begin, end;
        checked(cudaEventCreate(&begin));
        checked(cudaEventCreate(&end));
        launch(false, 0, rows);
        checked(cudaEventRecord(begin, st));
        for (int i = 0; i < 20; ++i) launch(false, 0, rows);
        checked(cudaEventRecord(end, st));
        checked(cudaEventSynchronize(end));
        float ms;
        checked(cudaEventElapsedTime(&ms, begin, end));
        const double us = ms * 1000. / 20;
        std::printf("SWA FP16 %d cells %.2f us %.2f TFLOP/s\n", window, us, 2. * rows * heads * window * (width + rank) / (us * 1e6));
        checked(cudaEventDestroy(begin));
        checked(cudaEventDestroy(end));
    }
    checked(cudaStreamDestroy(st));
    checked(cudaFree(out));
    checked(cudaFree(dc));
    checked(cudaFree(dn));
    checked(cudaFree(df));
    checked(cudaFree(dk));
    checked(cudaFree(ds));
    checked(cudaFree(dq));
}
}  // namespace

int main() {
    run(64, 256, 511);
    run(64, 256, 1048256);
    run(64, 256, 0);
    run(64, 211, 431);
    run(64, 33, 767, true);
    run(32, 97, 747, true);
}
