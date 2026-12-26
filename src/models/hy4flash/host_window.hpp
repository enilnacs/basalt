// Hy4 sparse decode: gather one layer's selected latent rows into the dead indexer score buffer.
#pragma once

#include "basalt/models/hy4flash/kernels.hpp"

namespace basalt::models::hy4flash::host_window {

// One payload slot and one remapped ID per candidate. Repeated cells leave unused payload slots.
inline bool fits(int rows, int stride, int row_bytes, size_t room) {
    return rows > 0 && rows <= kMaxWindow && stride > 0 && stride <= 8192 && row_bytes > 0 && row_bytes % 16 == 0 &&
           (size_t) rows * stride <= room / ((size_t) row_bytes + sizeof(int32_t));
}

// idx_select_rows emits increasing cell positions, then the incomplete group's tail. Consecutive
// spans before selection starts use firsts/counts. Only exact matches can redirect an ID.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
int candidate(const RowSpans& span, int previous, int cell, int own) {
    const int n = span.counts[previous], base = previous * span.cells_stride;
    if (!span.cells || (span.fill && span.fill[previous] > 0)) {
        const int j = cell - span.firsts[previous];
        return j >= 0 && j < n ? base + j : own;
    }
    const int32_t* p = span.cells + base;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (p[mid] < cell) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && p[lo] == cell ? base + lo : own;
}

// Redirect this invocation's descriptors only. On insufficient scratch, leave them untouched.
bool gather(const uint8_t*& cache, RowSpans& span, int rows, int row_bytes, void* scratch, size_t room, void* stream);

}  // namespace basalt::models::hy4flash::host_window
