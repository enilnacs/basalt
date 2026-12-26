// Based on tests/models/hy4flash/host_window_gpu_test.cpp. Real host VMM, one layer.
// Validate the FIRST graph replay after every edit, before timing repeated workloads.
#include "basalt/core/vmm.hpp"
#include "models/hy4flash/host_window.hpp"
#include "models/hy4flash/kvroll.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {
constexpr int stride = 2056, heads = 32, hot_cells = 2048;
constexpr int context = 131072, base = context - 1024, repeats = 20;
const char* phase = "setup";

void require(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s: %s\n", phase, why);
    std::exit(1);
}
void checked(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
template<class T> T* alloc(size_t n) {
    T* p;
    checked(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template<class T> void upload(T* p, const std::vector<T>& v, cudaStream_t st) {
    checked(cudaMemcpyAsync(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice, st));
}
template<class T> void verify_input(const T* p, const std::vector<T>& v) {
    std::vector<T> got(v.size());
    checked(cudaMemcpy(got.data(), p, sizeof(T) * v.size(), cudaMemcpyDeviceToHost));
    require(got == v, "caller input modified");
}

struct Window {
    std::vector<int32_t> ids, pos, first, count, fill;
    int32_t *dc, *dp, *df, *dn, *dfill;

    explicit Window(int rows) : ids(rows * stride), pos(rows), first(rows), count(rows), fill(rows),
        dc(alloc<int32_t>(ids.size())), dp(alloc<int32_t>(rows)), df(alloc<int32_t>(rows)),
        dn(alloc<int32_t>(rows)), dfill(alloc<int32_t>(rows)) {}
    ~Window() {
        checked(cudaFree(dc)); checked(cudaFree(dp)); checked(cudaFree(df));
        checked(cudaFree(dn)); checked(cudaFree(dfill));
    }
    int cell(int t, int j) const { return fill[t] ? first[t] + j : ids[t * stride + j]; }
    void verify() const {
        verify_input(dc, ids); verify_input(dp, pos); verify_input(df, first);
        verify_input(dn, count); verify_input(dfill, fill);
    }
};

void run(int rows, KvRow format) {
    phase = "setup";
    const int rb = kv_row_bytes(format);
    const size_t entries = (size_t) rows * stride, out_n = rows * heads * 512;
    const size_t room = entries * (rb + sizeof(int32_t)), cap = host_window::roll_bytes(rb);
    const size_t work_n = mla_attend_work_bytes(heads, stride, rows);
    require(cap >= 16 + hot_cells * (rb + sizeof(int32_t)), "unexpected hot allocation");
    const uint64_t gran = basalt::core::vmm::host_granularity();
    require(gran && ((uint64_t) context * rb + gran - 1) / gran * gran <= 200000000, "host mapping limit");
    uint64_t mapped = 0;
    auto* host = basalt::core::vmm::alloc_host((uint64_t) context * rb, mapped, false);
    require(host != nullptr, "host VMM allocation");
    std::printf("%s rows=%d context=%d mapped=%.1f MiB\n", kv_row_name(format), rows, context, mapped / 1048576.);
    std::fflush(stdout);
    cudaStream_t st;
    checked(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto* scratch = alloc<uint8_t>(room);
    auto* state = alloc<uint8_t>(cap);
    auto* work = alloc<uint8_t>(work_n);
    checked(cudaMemsetAsync(work, 0, work_n, st));
    checked(cudaMemsetAsync(state, 0xbd, cap, st)); // only the count may be assumed zero on invalidation
    std::mt19937 rng(17);
    std::vector<float> q(rows * heads * 576);
    for (auto& v : q) v = (int(rng() % 255) - 127) / 512.f;
    auto* qc = alloc<float>(q.size());
    auto* sink = alloc<float>(heads);
    upload(qc, q, st);
    checked(cudaMemsetAsync(sink, 0, heads * sizeof(float), st));
    float* output = alloc<float>(out_n);
    Window a(rows), b(rows);
    checked(cudaStreamSynchronize(st));
    MlaArgs mla;
    mla.heads = heads;
    mla.row = format;
    enum Mode { Direct, Gather, Roll };
    auto capture = [&](Window& w, Mode mode, bool attend) {
        RowSpans rs{w.df, w.dn, w.dc, stride, w.dfill};
        const uint8_t* cache = host;
        checked(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (mode == Gather)
            require(host_window::gather(cache, rs, rows, rb, scratch, room, st), "gather declined");
        if (mode == Roll)
            require(host_window::gather_roll(cache, rs, rows, rb, scratch, room, w.dp, state, cap, st), "roll declined");
        if (attend) mla_attend(qc, cache, rs, rows, sink, mla, 0, stride, work, output, st);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        checked(cudaStreamEndCapture(st, &graph));
        checked(cudaGraphInstantiate(&exec, graph, 0));
        checked(cudaGraphDestroy(graph));
        return exec;
    };
    cudaGraphExec_t check[] = {capture(a, Direct, true), capture(a, Gather, true), capture(a, Roll, true)};
    cudaGraphExec_t timing[2][2] = {{capture(a, Gather, false), capture(b, Gather, false)},
                                    {capture(a, Roll, false), capture(b, Roll, false)}};

    // The permutation gives reproducible, disjoint pools except for the requested overlap.
    std::vector<int> pools((base - 64) / 4);
    std::iota(pools.begin(), pools.end(), 0);
    std::shuffle(pools.begin(), pools.end(), rng);
    std::vector<uint8_t> initialized(context);
    auto write = [&](int cell) {
        uint8_t* row = host + (size_t) cell * rb;
        if (format == KvRow::Nvfp4) {
            for (int i = 0; i < 256; ++i) row[i] = rng() & 255;
            std::memset(row + 256, 0x28, 32);
        } else {
            for (int i = 0; i < 512; ++i) row[i] = rng() & (format == KvRow::Fp8 ? 0xbf : 0xff);
            const float scale = 1.f / 128;
            for (int i = 512; i < rb - 128; i += 4) std::memcpy(row + i, &scale, 4);
        }
        // Finite, nonconstant BF16 RoPE so packed-row corruption is observable across the full row.
        for (int i = rb - 128; i < rb; i += 2) {
            const uint16_t v = uint16_t(0x3e00 | (rng() & 0x807f));
            std::memcpy(row + i, &v, 2);
        }
        initialized[cell] = 1;
    };
    // Caller has synchronized all graphs before touching the mapping or changing inputs.
    // Rewrite each affected cell exactly once, even when several query rows select it.
    auto prepare = [&](Window& w, int start, int offset, int shared, bool fresh, bool rewrite) {
        checked(cudaStreamSynchronize(st));
        if (fresh) std::fill(initialized.begin(), initialized.end(), 0);
        if (rewrite) std::fill(initialized.begin() + start, initialized.end(), 0);
        std::fill(w.ids.begin(), w.ids.end(), -1);
        for (int t = 0; t < rows; ++t) {
            const int p = w.pos[t] = start + t;
            const int at = t * stride;
            w.count[t] = w.fill[t] = w.first[t] = 0;
            if (p < 2048) {
                w.fill[t] = w.count[t] = p + 1;
            } else {
                std::vector<int> selected;
                for (int j = 0; j < 511; ++j)
                    selected.push_back(p < base - 64 ? j : pools[offset + j + (j < shared ? 0 : 511 * t)]);
                std::sort(selected.begin(), selected.end());
                for (int g : selected)
                    for (int j = 0; j < 4; ++j) w.ids[at + w.count[t]++] = 4 * g + j;
                for (int j = p / 4 * 4; j <= p; ++j) w.ids[at + w.count[t]++] = j;
            }
            for (int j = 0; j < w.count[t]; ++j) {
                const int cell = w.cell(t, j);
                require(cell >= 0 && cell <= p && (!j || cell > w.cell(t, j - 1)), "invalid selection");
                if (!initialized[cell]) write(cell);
            }
        }
        upload(w.dc, w.ids, st); upload(w.dp, w.pos, st); upload(w.df, w.first, st);
        upload(w.dn, w.count, st); upload(w.dfill, w.fill, st);
        checked(cudaStreamSynchronize(st));
    };
    std::vector<float> reference(out_n), result(out_n);
    std::vector<int32_t> map(entries), original(entries), kept(hot_cells);
    std::vector<uint8_t> copied(entries * rb), retained((size_t) hot_cells * rb);
    auto replay = [&](const char* name, int start, int offset, int shared, bool reset = false) {
        phase = name;
        prepare(a, start, offset, shared, reset, true);
        if (reset) checked(cudaMemsetAsync(state, 0, sizeof(int32_t), st));
        for (Mode mode : {Direct, Gather, Roll}) {
            checked(cudaMemsetAsync(scratch, 0xff, room, st));
            checked(cudaMemsetAsync(output, 0xff, out_n * sizeof(float), st));
            checked(cudaGraphLaunch(check[mode], st));
            checked(cudaStreamSynchronize(st));
            a.verify();
            checked(cudaMemcpy(result.data(), output, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            if (mode == Direct) {
                require(std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }), "nonfinite reference");
                reference = result;
                continue;
            }
            require(!std::memcmp(reference.data(), result.data(), out_n * sizeof(float)),
                    mode == Gather ? "gather attention bits" : "hot attention bits");
            checked(cudaMemcpy(map.data(), scratch + entries * rb, entries * sizeof(int32_t), cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(copied.data(), scratch, copied.size(), cudaMemcpyDeviceToHost));
            for (int t = 0; t < rows; ++t) {
                for (int j = 0; j < a.count[t]; ++j) {
                    const int i = t * stride + j, slot = map[i];
                    require(slot >= 0 && (size_t) slot < entries, "bad remap");
                    if (mode == Gather) original[i] = slot;
                    else require(slot == original[i], "dedup remap differs");
                    require(!std::memcmp(copied.data() + (size_t) slot * rb, host + (size_t) a.cell(t, j) * rb, rb),
                            "packed row bytes");
                }
            }
        }
        // State layout: aligned 16-byte header, 2048 IDs, 2048 packed rows.
        int32_t n = -1;
        checked(cudaMemcpy(&n, state, sizeof(n), cudaMemcpyDeviceToHost));
        require(n == std::min(hot_cells, int(a.count[0])), "retained count");
        checked(cudaMemcpy(kept.data(), state + 16, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(retained.data(), state + 16 + hot_cells * sizeof(int32_t), (size_t) n * rb, cudaMemcpyDeviceToHost));
        for (int j = 0; j < n; ++j) {
            require(kept[j] == a.cell(0, j), "retained ID");
            require(!std::memcmp(retained.data() + (size_t) j * rb, host + (size_t) kept[j] * rb, rb), "retained bytes");
        }
    };

    replay("empty state", 31, 0, 511, true);
    replay("dense to selected boundary", 2046, 0, 511);
    replay("selected", 2048, 0, 511);
    replay("long sparse", base + 3, 0, 511);
    replay("same position overwrite", base + 3, 0, 511);
    replay("rewind into previous tail", base + 1, 0, 511);
    replay("advance after rewind", base + 2, 0, 511);
    replay("partial overlap", base + 5, 128, 255);
    replay("fully different IDs", base + 9, 5000, 0);
    replay("restore with same IDs and new prefix", base + 9, 5000, 0, true);
    replay("slot reuse at same addresses", base + 10, 5000, 0, true);
    replay("selected back to dense", 127, 0, 511);
    std::printf("  12 first-replay comparisons passed, direct/gather/hot attention and packed rows bitwise\n");

    // Two captured gather-only graphs alternate stable inputs, including the state refresh in hot.
    // Offsets select exactly 'common' complete pools in both windows, with disjoint live tails.
    phase = "timing";
    cudaEvent_t begin, end;
    checked(cudaEventCreate(&begin)); checked(cudaEventCreate(&end));
    for (int common : {0, 255, 511}) {
        prepare(a, base + 3, 0, 511, true, true);
        prepare(b, base + 15, 511 - common, 511, false, false);
        checked(cudaMemsetAsync(state, 0, sizeof(int32_t), st));
        float us[2]{};
        for (int m = 0; m < 2; ++m) {
            auto pair = [&]() {
                checked(cudaGraphLaunch(timing[m][0], st));
                checked(cudaGraphLaunch(timing[m][1], st));
            };
            pair();
            checked(cudaEventRecord(begin, st));
            for (int i = 0; i < repeats; ++i) pair();
            checked(cudaEventRecord(end, st));
            checked(cudaEventSynchronize(end));
            float ms = 0;
            checked(cudaEventElapsedTime(&ms, begin, end));
            us[m] = 1000.f * ms / (2 * repeats);
        }
        std::printf("  gather-only %3d/511 shared pools  normal %.2f us  hot %.2f us  %.3fx\n",
                    common, us[0], us[1], us[1] > 0 ? us[0] / us[1] : 0.f);
    }
    checked(cudaEventDestroy(begin)); checked(cudaEventDestroy(end));
    for (auto g : check) checked(cudaGraphExecDestroy(g));
    for (auto& mode : timing) for (auto g : mode) checked(cudaGraphExecDestroy(g));
    checked(cudaFree(output)); checked(cudaFree(work)); checked(cudaFree(qc)); checked(cudaFree(sink));
    checked(cudaFree(scratch)); checked(cudaFree(state)); checked(cudaStreamDestroy(st));
    basalt::core::vmm::free_host(host, mapped);
}
} // namespace

int main() {
    for (KvRow f : {KvRow::Nvfp4, KvRow::Int8, KvRow::Fp8})
        for (int rows : {1, 4, 8}) run(rows, f);
}
