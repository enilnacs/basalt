// CPU tests for the Hy4 sparse decode gather. Rows are looked up by their original index, not by selection rank.
#include "models/hy4flash/host_window.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {
constexpr int stride = 2056;
int failures = 0;

void check(bool pass, const char* name) {
    if (!pass && failures++ == 0) std::fprintf(stderr, "FAIL %s\n", name);
}

void exercise(int context, int rows, int common, bool mixed) {
    std::mt19937 rng(1);
    std::vector<int32_t> ids(rows * stride, -1), first(rows), fill(rows), count(rows);
    const int start = mixed ? 2046 : context - rows;
    std::vector<int> pools(start / 4);
    std::iota(pools.begin(), pools.end(), 0);
    std::shuffle(pools.begin(), pools.end(), rng);
    for (int t = 0; t < rows; ++t) {
        const int pos = start + t;
        if (pos < 2048) {
            fill[t] = count[t] = pos + 1;
            continue;
        }
        std::shuffle(pools.begin() + common, pools.end(), rng);
        std::vector<int> selected(pools.begin(), pools.begin() + 511);
        std::sort(selected.begin(), selected.end());
        for (int pool : selected)
            for (int j = 0; j < 4; ++j) ids[t * stride + count[t]++] = pool * 4 + j;
        for (int j = pos / 4 * 4; j <= pos; ++j) ids[t * stride + count[t]++] = j;
    }
    const RowSpans span{first.data(), count.data(), ids.data(), stride, fill.data()};
    const auto original = ids;
    std::vector<int32_t> staged(rows * stride, -1);
    std::set<int> unique;
    int copies = 0;
    for (int t = rows - 1; t >= 0; --t) {   // scheduling need not put the owner first
        for (int j = 0; j < count[t]; ++j) {
            const int cell = fill[t] ? j : ids[t * stride + j];
            const int own = t * stride + j;
            int slot = own;
            for (int r = 0; r < t; ++r) slot = std::min(slot, host_window::candidate(span, r, cell, own));
            check(slot >= 0 && slot <= own, "owner slot");
            if (slot == own) {
                staged[own] = cell;
                ++copies;
            }
            ids[own] = slot;   // later rows have already read these IDs
            unique.insert(cell);
        }
    }
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < count[t]; ++j) {
            const int i = t * stride + j;
            check(staged[ids[i]] == (fill[t] ? j : original[i]), "exact order and payload");
        }
    check(copies == (int) unique.size(), "one read per distinct cell");
    if (!mixed && (rows == 8 || (rows == 1 && common == 0)))
        std::printf("%7d positions %d rows %3d pools shared %5d reads %8.3f MiB across 12 NVFP4 layers\n",
                    context, rows, common, copies, copies * 12.0 * 416 / (1 << 20));
}
}  // namespace

int main() {
    for (auto format : {KvRow::Fp16, KvRow::Fp8, KvRow::F32, KvRow::Int8, KvRow::Nvfp4}) {
        const int width = kv_row_bytes(format);
        const size_t bytes = (size_t) kMaxWindow * stride * (width + sizeof(int32_t));
        check(host_window::fits(kMaxWindow, stride, width, bytes), "exact fit");
        check(!host_window::fits(kMaxWindow, stride, width, bytes - 1), "short scratch");
    }
    check(!host_window::fits(kMaxWindow + 1, stride, 416, 1 << 26), "oversized batch");
    check(!host_window::fits(1, stride, 415, 1 << 26), "misaligned row");
    check(!host_window::fits(8, stride, 416, (8192 / 4 + 1) * 64 * 4), "small context fallback");
    for (int n : {253000, 1 << 20}) {
        check(host_window::fits(8, stride, 416, (n / 4 + 1) * 64 * 4), "long context staging");
        for (int r = 1; r <= kMaxWindow; ++r)
            for (int k : {0, 255, 511}) exercise(n, r, k, false);
    }
    exercise(8192, kMaxWindow, 0, true);
    return failures != 0;
}
