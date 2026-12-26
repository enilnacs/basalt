// Compare all selected cell IDs with the one-block selector, plus an independent CPU check
// of the first eight and last rows. Include ties, signed zero, and partially filled partitions.
#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace h = basalt::models::hy4flash;
constexpr int K = 511, C = 2056, S = 262148, R = 64, PAD = 0x55555555;
static void check(cudaError_t e, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e), line);
        std::exit(2);
    }
}
#define CU(x) check((x), __LINE__)

static uint32_t key(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return u ^ ((u >> 31) ? ~0u : 0x80000000u);
}

static uint32_t mix(uint32_t n) {
    n ^= n >> 16;
    n *= 0x7feb352dU;
    n ^= n >> 15;
    n *= 0x846ca68bU;
    return n ^ (n >> 16);
}

static float value(int pat, int row, int i, int n) {
    uint32_t hash = mix((uint32_t)(i + row * 999983 + 117));
    switch (pat) {
    case 1:
        return -2.0f;
    case 2:
        return i >= n - 510 ? 3.0f : (i % 7 == 1 ? 2.0f : -1.0f);
    case 3:
        return i % 2 ? 0.0f : -0.0f;
    case 4:
        return (float)i;
    case 5:
        return (float)((int)(hash % 71) - 35);
    case 6:
        return i < n - 513 ? 1.0f : 1.00000012f;
    case 7:
        return (i & 1) ? -1.0f - float(hash >> 8) * 0x1p-22f : 1.0f + float(hash >> 8) * 0x1p-22f;
    default:
        return (float)(int32_t)hash * 0x1p-29f;
    }
}

int main() {
    cudaStream_t st;
    CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t start, stop;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&stop));
    float* d;
    int *m, *a, *b;
    void* scratch;
    const auto maxbytes = h::idx_select_partition_bytes(R, S - 4);
    CU(cudaMalloc(&d, R * S * sizeof(float)));
    CU(cudaMalloc(&m, R * 3 * 4));
    CU(cudaMalloc(&a, R * C * 4));
    CU(cudaMalloc(&b, R * C * 4));
    CU(cudaMalloc(&scratch, maxbytes + 256));
    std::vector<float> scores(R * S);
    std::vector<int> meta(R * 3), ref(R * C), got(R * C);
    int cases = 0;
    auto run = [&](int n, int rows, int mode, bool time) {
        const int stride = ((n + 3) & ~3) + 4;
        for (int r = 0; r < rows; r++) {
            int sz = n - (rows - 1 - r) / 4;
            meta[3 * r] = sz;
            meta[3 * r + 1] = 4 * sz;
            meta[3 * r + 2] = 1 + (r % 4);
            for (int i = 0; i < stride; i++) scores[r * stride + i] = i < sz ? value(mode >= 0 ? mode : r % 8, r, i, sz) : 1.e25f;
        }
        CU(cudaMemcpyAsync(d, scores.data(), rows * stride * 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(m, meta.data(), rows * 3 * 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemsetAsync(a, 0x55, R * C * 4, st));
        CU(cudaMemsetAsync(b, 0x55, R * C * 4, st));
        auto bytes = h::idx_select_partition_bytes(rows, n);
        CU(cudaMemsetAsync(scratch, 0x55, bytes + 256, st));
        if (bytes && h::idx_select_partitioned(d, stride, m, rows, n, b, C, scratch, bytes - 1, st)) {
            std::fprintf(stderr, "short workspace accepted\n");
            std::exit(3);
        }
        auto launch = [&](bool part) {
            if (part) {
                if (!h::idx_select_partitioned(d, stride, m, rows, n, b, C, scratch, bytes, st)) {
                    std::fprintf(stderr, "valid shape refused\n");
                    std::exit(4);
                }
            } else
                h::idx_select_rows(d, stride, m, rows, K, 4, a, C, st);
        };
        launch(false);
        launch(true);
        CU(cudaMemcpyAsync(ref.data(), a, ref.size() * 4, cudaMemcpyDeviceToHost, st));
        CU(cudaMemcpyAsync(got.data(), b, got.size() * 4, cudaMemcpyDeviceToHost, st));
        int pad[64];
        CU(cudaMemcpyAsync(pad, (char*)scratch + bytes, sizeof pad, cudaMemcpyDeviceToHost, st));
        CU(cudaStreamSynchronize(st));
        for (int v : pad)
            if (v != PAD) {
                std::fprintf(stderr, "scratch overflow %d\n", n);
                std::exit(5);
            }
        for (int i = 0; i < R * C; i++)
            if (ref[i] != got[i]) {
                std::fprintf(stderr, "FAIL selector pools=%d rows=%d mode=%d row=%d col=%d one_block=%d candidate=%d\n", n, rows,
                             mode, i / C, i % C, ref[i], got[i]);
                std::exit(6);
            }
        for (int r = 0; r < rows; r++) {
            const int p = meta[3 * r], tail = meta[3 * r + 2];
            const int used = p > K ? K * 4 + tail : 0;
            for (int i = used; i < C; i++)
                if (got[r * C + i] != PAD) {
                    std::fprintf(stderr, "cell padding overwritten\n");
                    std::exit(7);
                }
            if (!used || (r > 7 && r != rows - 1)) continue;
            std::vector<int> ids(p);
            std::iota(ids.begin(), ids.end(), 0);
            auto before = [&](int x, int y) {
                auto kx = key(scores[r * stride + x]), ky = key(scores[r * stride + y]);
                return kx == ky ? x < y : kx > ky;
            };
            std::nth_element(ids.begin(), ids.begin() + K, ids.end(), before);
            std::sort(ids.begin(), ids.begin() + K);
            for (int j = 0; j < used; j++) {
                int want = (j < 4 * K ? ids[j / 4] : p) * 4 + j % 4;
                if (got[r * C + j] != want) {
                    std::fprintf(stderr, "FAIL CPU pools=%d mode=%d row=%d idx=%d\n", n, mode, r, j);
                    std::exit(8);
                }
            }
        }
        ++cases;
        if (!time) return;
        // Alternate AB and BA, timing eight launches per sample on the same stream.
        std::vector<float> us[2];
        for (int i = 0; i < 8; i++) launch(i & 1);
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 2; j++) {
                int arm = (i + j) & 1;
                CU(cudaEventRecord(start, st));
                for (int it = 0; it < 8; it++) launch(arm);
                CU(cudaEventRecord(stop, st));
                CU(cudaEventSynchronize(stop));
                float ms;
                CU(cudaEventElapsedTime(&ms, start, stop));
                us[arm].push_back(ms * 125.f);
            }
        for (auto& v : us) std::sort(v.begin(), v.end());
        float old = (us[0][4] + us[0][5]) * 0.5f, cur = (us[1][4] + us[1][5]) * 0.5f;
        std::printf(
            "HY41 indexer pools=%d cells=%d rows=%d mode=%d one_block_us=%.2f partition_us=%.2f speedup=%.3fx scratch=%llu\n", n,
            n * 4, rows, mode, old, cur, old / cur, (unsigned long long)bytes);
        std::fflush(stdout);
    };
    for (int n : {511, 512, 520, 4095, 4096, 4097, 4606, 4607, 4608, 28672, 28673, 65535, 65536, 65537, 66046, 69633, 131073,
                  249999, 262144})
        run(n, 64, -1, false);
    for (int r : {1, 3, 19, 63}) run(131073, r, -1, false);
    for (int n : {8192, 16384, 32768, 63250, 65536, 125000, 196608, 250000, 262144}) run(n, 64, 0, true);
    run(250000, 64, 7, true);
    std::printf("HY41 indexer PASS %d cases, all cell IDs, CPU spot checks and sentinels\n", cases);
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(stop));
    CU(cudaStreamDestroy(st));
    CU(cudaFree(d));
    CU(cudaFree(m));
    CU(cudaFree(a));
    CU(cudaFree(b));
    CU(cudaFree(scratch));
}
