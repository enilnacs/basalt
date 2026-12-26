// tests/models/hy4flash/resident_plan_gpu_test.cpp
#include "models/hy4flash/kernels/resident_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <random>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace bk = basalt::kernels;
using namespace basalt::models::hy4flash;
#define CK(e)                                                                                                                      \
    do {                                                                                                                           \
        auto rc = (e);                                                                                                             \
        if (rc != cudaSuccess) {                                                                                                   \
            std::fprintf(stderr, "CUDA error line %d %s\n", __LINE__, cudaGetErrorString(rc));                                     \
            return 1;                                                                                                              \
        }                                                                                                                          \
    } while (0)
struct Plan {
    unsigned long long ptr[128];
    int start[130], ng[4], dst[128], tok[128];
};
int main() {
    constexpr int L = 1536, N = 128;
    const auto lay = bk::native_expert_layout(40, 40, L, L, 10.f);
    const size_t stride = (lay.bytes + 255) & ~size_t(255);
    std::mt19937 rng(31);
    std::vector<unsigned char> blobs(16 * stride, 0);
    for (int i = 0; i < 16; i++) {
        auto* b = blobs.data() + i * stride;
        for (size_t a = 0; a + 36 <= lay.bytes - 16; a += 36)
            for (int j = 0; j < 36; j++)
                b[a + j] = j < 4 ? 24 + rng() % 9 : rng() % 256;
        const float scale[4] = {1, 2, .25f, 0};
        std::memcpy(b + lay.bytes - 16, scale, 16);
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    unsigned char* w;
    CK(cudaMalloc(&w, blobs.size()));
    CK(cudaMemcpy(w, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    float* dx;
    std::vector<float> x(8 * L);
    for (auto& a : x)
        a = float(int(rng() % 2000) - 1000) / 1000;
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    void *q, *scratch;
    CK(cudaMalloc(&q, bk::native_q8_1_bytes(L, 8)));
    CK(cudaMalloc(&scratch, bk::native_expert_scratch_bytes(N, L)));
    bk::native_quantize_q8_1(dx, q, L, 8, st);
    Plan *dp, *ref;
    int* di;
    float *da, *db;
    CK(cudaMalloc(&dp, sizeof(Plan)));
    CK(cudaMalloc(&ref, sizeof(Plan)));
    CK(cudaMalloc(&di, N * 4));
    CK(cudaMalloc(&da, N * L * 4));
    CK(cudaMalloc(&db, N * L * 4));
    std::vector<float> a(N * L), b(N * L);
    int cases = 0;
    for (int g = 1; g <= 8; g++)
        for (int variant = 0; variant < 10; variant++) {
            int n = g * 16;
            ResidentMap map{};
            for (int i = 0; i < 512; i++)
                if (variant == 1 || variant == 2 || (variant >= 3 && rng() % 10 < static_cast<unsigned>(variant)))
                    map.blob[i] = w + stride * (i % 16);
            int ids[N];
            std::vector<int> ord(512);
            std::iota(ord.begin(), ord.end(), 0);
            for (int r = 0; r < g; r++) {
                std::shuffle(ord.begin(), ord.end(), rng);
                for (int k = 0; k < 16; k++)
                    ids[r * 16 + k] = variant == 1 ? k : variant == 2 ? r * 16 + k : ord[k];
            }
            Plan p{}, z{};
            int groups = 0, ne = 0;
            for (int i = 0; i < n; i++) {
                int e = ids[i];
                if (!map.blob[e] || std::find(ids, ids + i, e) != ids + i)
                    continue;
                p.ptr[groups++] = reinterpret_cast<unsigned long long>(map.blob[e]);
                for (int j = i; j < n; j++)
                    if (ids[j] == e) {
                        p.tok[ne] = j / 16;
                        p.dst[ne++] = j;
                    }
                p.start[groups] = ne;
            }
            p.ng[0] = groups;
            CK(cudaMemcpyAsync(di, ids, n * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(ref, &p, sizeof p, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(dp, 0x55, sizeof p, st));
            CK(cudaMemsetAsync(da, 0x55, N * L * 4, st));
            CK(cudaMemsetAsync(db, 0x55, N * L * 4, st));
            make_resident_plan(map, di, n, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, st);
            bk::native_expert_grouped_clamped(lay, 10.f, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, n, n, q, scratch, da, st);
            if (groups)
                bk::native_expert_grouped_clamped(lay, 10.f, ref->ptr, ref->start, ref->ng, ref->dst, ref->tok, groups, ne, q,
                                                  scratch, db, st);
            CK(cudaMemcpyAsync(&z, dp, sizeof p, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(a.data(), da, N * L * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(b.data(), db, N * L * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (z.ng[0] != groups || std::memcmp(p.ptr, z.ptr, groups * 8) || std::memcmp(p.start, z.start, 4 * (groups + 1)) ||
                std::memcmp(p.tok, z.tok, ne * 4) || std::memcmp(p.dst, z.dst, ne * 4) ||
                std::memcmp(a.data(), b.data(), N * L * 4)) {
                std::fprintf(stderr, "difference g=%d variant=%d expected=%d got=%d entries=%d\n", g, variant, groups, z.ng[0], ne);
                return 2;
            }
            cases++;
        }
    std::printf("PASS %d plans, widths 1-8 including zero hits, all hits, repeated and distinct experts, exact FP32 output and "
                "untouched misses\n",
                cases);
    CK(cudaFree(db));
    CK(cudaFree(da));
    CK(cudaFree(di));
    CK(cudaFree(ref));
    CK(cudaFree(dp));
    CK(cudaFree(scratch));
    CK(cudaFree(q));
    CK(cudaFree(dx));
    CK(cudaFree(w));
    CK(cudaStreamDestroy(st));
    return 0;
}
