// Real host NUMA VMM and graph replay. Direct mapped versus gathered packed target attention,
// identical query, key selection and merge order. This exercises a single layer in isolation.
#include "basalt/core/vmm.hpp"
#include "models/hy4flash/host_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {
constexpr int stride = 2056, heads = 32;
constexpr int repeats = 20;

void require(bool ok, const char* msg) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", msg);
    std::exit(1);
}
void checked(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
template <class T> T* alloc(size_t n) {
    T* ptr;
    checked(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

void run(int context, int rows, KvRow format) {
    const int rb = kv_row_bytes(format);
    uint64_t mapped = 0;
    uint8_t* host = basalt::core::vmm::alloc_host((uint64_t) context * rb, mapped, false);
    require(host != nullptr, "host VMM allocation");
    const size_t entries = (size_t) rows * stride, out_n = rows * heads * 512;
    const size_t room = entries * (rb + 4), work_n = mla_attend_work_bytes(heads, stride, rows);
    auto* scratch = alloc<uint8_t>(room);
    auto* work = alloc<uint8_t>(work_n);
    checked(cudaMemset(work, 0, work_n));
    std::mt19937 rng(1);
    std::vector<float> q(rows * heads * 576);
    for (auto& v : q) v = (int(rng() % 255) - 127) / 512.f;
    float *qc = alloc<float>(q.size()), *sink = alloc<float>(heads);
    checked(cudaMemcpy(qc, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    checked(cudaMemset(sink, 0, heads * 4));
    std::vector<int32_t> idx(entries), first(rows), count(rows), fill(rows);
    int32_t *dc = alloc<int32_t>(entries), *dn = alloc<int32_t>(rows);
    int32_t *df = alloc<int32_t>(rows), *dfill = alloc<int32_t>(rows);
    checked(cudaMemset(df, 0, rows * 4));
    float* output[2] = {alloc<float>(out_n), alloc<float>(out_n)};
    cudaStream_t st;
    checked(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraphExec_t plans[2]{};
    MlaArgs a;
    a.heads = heads;
    a.row = format;
    for (int mode = 0; mode < 2; ++mode) {
        RowSpans rs{df, dn, dc, stride, dfill};
        const uint8_t* cache = host;
        checked(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (mode) require(host_window::gather(cache, rs, rows, rb, scratch, room, st), "missing gather");
        mla_attend(qc, cache, rs, rows, sink, a, 0, stride, work, output[mode], st);
        cudaGraph_t graph;
        checked(cudaStreamEndCapture(st, &graph));
        checked(cudaGraphInstantiate(&plans[mode], graph, 0));
        checked(cudaGraphDestroy(graph));
    }
    cudaEvent_t begin, end;
    checked(cudaEventCreate(&begin));
    checked(cudaEventCreate(&end));
    std::vector<int> pools((context - rows) / 4);
    std::iota(pools.begin(), pools.end(), 0);
    // The same captured graphs cross from contiguous to selected, and replay changed IDs and counts.
    for (int common : {-1, 0, 255, 511}) {
        std::shuffle(pools.begin(), pools.end(), rng);
        std::set<int> cells;
        for (int t = 0; t < rows; ++t) {
            const int pos = common < 0 ? 2044 + t : context - rows + t;
            const int base = t * stride;
            count[t] = fill[t] = 0;
            if (pos < 2048) {
                count[t] = fill[t] = pos + 1;
                for (int j = 0; j <= pos; ++j) cells.insert(j);
                continue;
            }
            std::shuffle(pools.begin() + std::max(common, 0), pools.end(), rng);
            std::vector<int> ordered(pools.begin(), pools.begin() + 511);
            if (common < 0) std::iota(ordered.begin(), ordered.end(), 0);
            std::sort(ordered.begin(), ordered.end());
            for (int pool : ordered)
                for (int j = 0; j < 4; ++j) idx[base + count[t]++] = pool * 4 + j;
            for (int j = pos / 4 * 4; j <= pos; ++j) idx[base + count[t]++] = j;
            cells.insert(idx.begin() + base, idx.begin() + base + count[t]);
        }
        for (int cell : cells) {
            uint8_t* row = host + (size_t) cell * rb;
            if (format == KvRow::Nvfp4) {
                for (int i = 0; i < 256; ++i) row[i] = rng() & 255;
                std::memset(row + 256, 0x28, 32);
            } else {
                for (int i = 0; i < 512; ++i)
                    row[i] = rng() & (format == KvRow::Fp8 ? 0xbf : 0xff);   // avoid FP8 NaNs
                const float scale = 1.f / 128;
                for (int i = 512; i < rb - 128; i += 4) std::memcpy(row + i, &scale, 4);
            }
            std::memset(row + rb - 128, 0, 128);
        }
        checked(cudaMemcpy(dc, idx.data(), entries * 4, cudaMemcpyHostToDevice));
        checked(cudaMemcpy(dn, count.data(), rows * 4, cudaMemcpyHostToDevice));
        checked(cudaMemcpy(dfill, fill.data(), rows * 4, cudaMemcpyHostToDevice));
        float us[2]{};
        for (int mode = 0; mode < 2; ++mode) {
            checked(cudaMemsetAsync(scratch, 0xff, room, st));
            checked(cudaMemsetAsync(output[mode], 0xff, out_n * 4, st));
            checked(cudaGraphLaunch(plans[mode], st));
            checked(cudaEventRecord(begin, st));
            for (int rep = 0; rep < repeats; ++rep) checked(cudaGraphLaunch(plans[mode], st));
            checked(cudaEventRecord(end, st));
            checked(cudaEventSynchronize(end));
            float ms = 0;
            checked(cudaEventElapsedTime(&ms, begin, end));
            us[mode] = ms * 1000 / repeats;
        }
        std::vector<float> direct(out_n), staged(out_n);
        checked(cudaMemcpy(direct.data(), output[0], out_n * 4, cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(staged.data(), output[1], out_n * 4, cudaMemcpyDeviceToHost));
        require(std::all_of(direct.begin(), direct.end(), [](float v) { return std::isfinite(v); }), "nonfinite reference");
        require(!std::memcmp(direct.data(), staged.data(), out_n * 4), "attention bits");
        std::vector<int> remap(entries), original(entries);
        checked(cudaMemcpy(remap.data(), scratch + entries * rb, entries * 4, cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(original.data(), dc, entries * 4, cudaMemcpyDeviceToHost));
        require(idx == original, "DFly IDs changed");
        std::set<int> used;
        for (int t = 0; t < rows; ++t)
            for (int j = 0; j < count[t]; ++j) used.insert(remap[t * stride + j]);
        require(used.size() == cells.size(), "deduplication");
        std::printf("%s %d context %d rows %d common pools %zu cells bitwise, direct %.1f us gathered %.1f us\n",
                    kv_row_name(format), context, rows, common, cells.size(), us[0], us[1]);
    }
    for (auto plan : plans) checked(cudaGraphExecDestroy(plan));
    for (auto out : output) checked(cudaFree(out));
    checked(cudaFree(scratch)); checked(cudaFree(work)); checked(cudaFree(qc)); checked(cudaFree(sink));
    checked(cudaFree(dc)); checked(cudaFree(dn)); checked(cudaFree(df)); checked(cudaFree(dfill));
    checked(cudaEventDestroy(begin)); checked(cudaEventDestroy(end)); checked(cudaStreamDestroy(st));
    basalt::core::vmm::free_host(host, mapped);
}
}  // namespace

int main() {
    for (KvRow f : {KvRow::Nvfp4, KvRow::Int8, KvRow::Fp8})
        for (int n : {253000, 1 << 20})
            for (int t : {1, 4, 8}) run(n, t, f);
}
