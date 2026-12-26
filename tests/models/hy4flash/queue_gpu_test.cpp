// Standalone GPU test of the resident plan and mapped CPU queue produced by one dispatch.
#include "models/hy4flash/kernels/resident_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <vector>

using namespace basalt::models::hy4flash;
namespace bk = basalt::kernels;
constexpr int N = 128, K = 16, L = 1536;
struct Plan {
    unsigned long long ptr[N];
    int32_t start[N + 2], ng[4], dst[N], tok[N];
};
static void check(cudaError_t e, int line) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(e));
    std::exit(1);
}
#define CK(e) check((e), __LINE__)
#define EXPECT(e) do { if (!(e)) { std::fprintf(stderr,"width=%d case=%d seq=%u failed %s\n",g,v,seq,#e); return 2; } } while (0)

template<class T> bool same(const T* a, const T* b, int n) {
    return std::memcmp(a, b, sizeof(T) * n) == 0;
}

// Independent stable grouping by original route index. The host sees every expert,
// the GPU plan sees the same ordered subsequence filtered to resident experts.
static void reference(const ResidentMap& map, const int32_t* ids, int n, ExpertQueue& q, Plan& p, bool allow_skip) {
    for (int i = 0; i < n; ++i)
        if (unsigned(ids[i]) >= 512u && !(allow_skip && ids[i] == -1)) { q.nu = -1; return; }
    int all = 0, hits = 0;
    for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        if (std::find(ids, ids + i, e) != ids + i) continue;
        const int u = q.nu++;
        q.uniq[u] = e;
        q.dev[u] = e < 0 ? nullptr : map.blob[e];
        for (int j = i; j < n; ++j) if (ids[j] == e) {
            q.group[j] = u;
            if (e == -1) continue;
            q.row[all] = j;
            q.tok[all++] = j / K;
            if (q.dev[u]) {
                p.dst[hits] = j;
                p.tok[hits++] = j / K;
            }
        }
        q.start[u + 1] = all;
        if (q.dev[u]) {
            p.ptr[p.ng[0]++] = reinterpret_cast<unsigned long long>(q.dev[u]);
            p.start[p.ng[0]] = hits;
        }
    }
}

int main() {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    void* raw;
    CK(cudaHostAlloc(&raw, sizeof(ExpertQueue), cudaHostAllocMapped));
    auto* host = new (raw) ExpertQueue{};
    ExpertQueue* queue;
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&queue), raw, 0));
    ResidentMap* table;
    Plan *dp, *ref;
    int32_t* di;
    CK(cudaMalloc(&table, sizeof(ResidentMap)));
    CK(cudaMalloc(&dp, sizeof(Plan)));
    CK(cudaMalloc(&ref, sizeof(Plan)));
    CK(cudaMalloc(&di, N * sizeof(int32_t)));

    const auto lay = bk::native_expert_layout(40, 40, L, L, 10.f);
    const size_t stride = (lay.bytes + 255) & ~size_t(255);
    std::mt19937 rng(31);
    std::vector<uint8_t> blobs(K * stride);
    for (int i = 0; i < K; ++i) {
        auto* b = blobs.data() + i * stride;
        for (size_t off = 0; off + 36 <= lay.bytes - 16; off += 36)
            for (int j = 0; j < 36; ++j) b[off + j] = j < 4 ? 24 + rng() % 9 : rng() % 256;
        const float scale[4] = {1, 2, .25f, 0};
        std::memcpy(b + lay.bytes - 16, scale, 16);
    }
    uint8_t* w;
    float *dx, *da, *db;
    void *q, *scratch;
    std::vector<float> x(8 * L), a(N * L), b(N * L);
    const size_t bytes = a.size() * sizeof(float);
    for (float& t : x) t = float(int(rng() % 2000) - 1000) / 1000;
    CK(cudaMalloc(&w, blobs.size()));
    CK(cudaMemcpy(w, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dx, x.size() * sizeof(float)));
    CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&da, bytes));
    CK(cudaMalloc(&db, bytes));
    CK(cudaMalloc(&q, bk::native_q8_1_bytes(L, 8)));
    CK(cudaMalloc(&scratch, bk::native_expert_scratch_bytes(N, L)));
    bk::native_quantize_q8_1(dx, q, L, 8, st);
    const auto run = [&](Plan* p, int groups, int entries, float* dst) {
        if (groups) bk::native_expert_grouped_clamped(lay, 10.f, p->ptr, p->start, p->ng, p->dst, p->tok,
                                                      groups, entries, q, scratch, dst, st);
    };

    uint32_t seq = 0x80000000u;
    int cases = 0;
    for (int g = 1; g <= 8; ++g) {
        const int n = g * K;
        ResidentMap map{};
        for (int e = 384; e < 512; ++e) map.blob[e] = w + stride * (e % K);
        CK(cudaMemcpyAsync(table, &map, sizeof map, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st)); // map will be changed in place below
        for (int v = 0; v < 32; ++v) {
            ResidentDelta delta{};
            const auto set = [&](int e, const uint8_t* ptr) {
                delta.ids[delta.n] = e;
                delta.values[delta.n++] = map.blob[e] = ptr;
            };
            if (v == 1) for (int e = 0; e < 32; ++e) set(e, w + stride * (e % K));
            if (v == 2) for (int e = 1; e < 32; ++e) set(e, nullptr);
            if (v == 4) set(0, nullptr);
            if (v == 6) for (int i = 0; i < 32; ++i) set(511 - i, i % 3 ? nullptr : w + stride * (i % K));
            if (v == 8) for (int i = 0; i < 32; ++i) set(511 - i, w + stride * ((i + 2) % K));
            int32_t ids[N];
            for (int i = 0; i < n; ++i) {
                const int r = i / K, k = i % K;
                if (v < 5) ids[i] = v == 3 ? 0 : (5 * k + 3 * r) % K;
                else if (v == 7) ids[i] = 511 - (k + r * 5) % 32;
                else ids[i] = 511 - i;
            }
            if (v == 9) ids[n / 2] = -1;
            if (v == 10) ids[n - 1] = 512;
            const bool allow_skip = v >= 12;
            if (v == 12) ids[0] = -1;
            if (v == 13) ids[n - 1] = -1;
            if (v == 14) std::fill_n(ids, n, -1);
            if (v == 15) ids[0] = -2;
            if (v == 16) ids[0] = 512;
            if (v >= 17) for (int i = 0; i < n; ++i)
                ids[i] = (rng() % 6 == 0) ? -1 : (int)(rng() % 48) + 360;
            ExpertQueue want{};
            Plan p{}, z{};
            reference(map, ids, n, want, p, allow_skip);
            ++seq;
            CK(cudaMemcpyAsync(di, ids, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(dp, 0x55, sizeof(Plan), st));
            dispatch_resident(table->blob, delta, queue, seq, di, n, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, st, allow_skip);
            CK(cudaGetLastError());
            const auto flush = cudaStreamQuery(st);
            if (flush != cudaErrorNotReady) CK(flush);
            // Read the mapped queue on publication, before any stream fence or device readback.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            std::atomic_ref<uint32_t> ready(host->ready);
            while (ready.load(std::memory_order_acquire) != seq)
                EXPECT(std::chrono::steady_clock::now() < deadline);
            EXPECT(host->nu == want.nu);
            if (want.nu >= 0) {
                EXPECT(same(host->uniq, want.uniq, want.nu));
                EXPECT(same(host->dev, want.dev, want.nu));
                EXPECT(same(host->start, want.start, want.nu + 1));
                EXPECT(same(host->row, want.row, want.start[want.nu]));
                EXPECT(same(host->tok, want.tok, want.start[want.nu]));
                EXPECT(same(host->group, want.group, n));
            }
            ResidentMap actual{};
            CK(cudaMemcpyAsync(&actual, table, sizeof actual, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(&z, dp, sizeof z, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            EXPECT(same(actual.blob, map.blob, 512));
            const int groups = p.ng[0], ne = p.start[groups];
            EXPECT(z.ng[0] == groups);
            ++cases;
            if (want.nu < 0) continue;
            EXPECT(same(z.ptr, p.ptr, groups));
            EXPECT(same(z.start, p.start, groups + 1));
            EXPECT(same(z.dst, p.dst, ne));
            EXPECT(same(z.tok, p.tok, ne));
            CK(cudaMemcpyAsync(ref, &p, sizeof p, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(da, 0x55, bytes, st));
            CK(cudaMemsetAsync(db, 0x55, bytes, st));
            run(dp, n, n, da);
            run(ref, groups, ne, db);
            CK(cudaMemcpyAsync(a.data(), da, bytes, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(b.data(), db, bytes, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            EXPECT(std::memcmp(a.data(), b.data(), bytes) == 0);
        }
    }
    CK(cudaFree(scratch)); CK(cudaFree(q)); CK(cudaFree(dx)); CK(cudaFree(w));
    CK(cudaFree(da)); CK(cudaFree(db)); CK(cudaFree(di)); CK(cudaFree(dp)); CK(cudaFree(ref));
    CK(cudaFree(table)); CK(cudaFreeHost(raw)); CK(cudaStreamDestroy(st));
    std::printf("PASS %d dispatches, mapped queue CSR, table deltas, plans, invalid IDs and exact FP32 output\n", cases);
    return 0;
}
