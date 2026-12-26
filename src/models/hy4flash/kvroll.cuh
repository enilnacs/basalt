// Include once at file scope in a CUDA translation unit.
#pragma once
#include "kvroll.hpp"
#include <cuda_runtime.h>

namespace basalt::models::hy4flash::host_window {
namespace {

__device__ __forceinline__ int roll_cell(const RowSpans& s, int t, int j) {
    if (s.cells && !(s.fill && s.fill[t] > 0)) return s.cells[t * s.cells_stride + j];
    return s.firsts[t] + j;
}

// The sorted list can change between adjacent queries. A same-index shortcut handles
// unchanged groups. Both paths require an exact match, even for a partially filled list.
__device__ __forceinline__ int roll_find(const int32_t* ids, int n, int j, int cell) {
    if (n <= 0 || n > kRollCells) return -1;
    if (j < n && ids[j] == cell) return j;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (ids[m] < cell) lo = m + 1;
        else hi = m;
    }
    return lo < n && ids[lo] == cell ? lo : -1;
}

__global__ void roll_gather(const uint4* __restrict__ src, RowSpans s, int width, const int32_t* positions,
                            const int32_t* count, const int32_t* ids, const uint4* __restrict__ saved,
                            uint4* __restrict__ dst, int32_t* __restrict__ remap) {
    const int lane = threadIdx.x % 32, t = blockIdx.y;
    const int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (j >= s.cells_stride || j >= s.counts[t]) return;
    const int own = t * s.cells_stride + j;
    const int cell = roll_cell(s, t, j);
    if (cell < 0) {
        if (!lane) remap[own] = -1;
        return;
    }
    // Keep the original gather's earliest-occurrence remap. Only its unique writer
    // probes the old list. Every row written by this verification window is off limits.
    const int prior = lane < t ? candidate(s, lane, cell, own) : own;
    const int slot = __reduce_min_sync(0xffffffffu, prior);
    if (!lane) remap[own] = slot;
    if (slot != own) return;
    int hit = -1;
    if (!lane && cell < positions[0]) hit = roll_find(ids, *count, j, cell);
    hit = __shfl_sync(0xffffffffu, hit, 0);
    const uint4* from = hit < 0 ? src + (size_t) cell * width : saved + (size_t) hit * width;
    for (int v = lane; v < width; v += 32) dst[(size_t) own * width + v] = from[v];
}

// First-query occurrences always own their original slots. The separate kernel waits for
// all previous probes, and replaces the entire visible list, including on rewind or empty rows.
__global__ void roll_save(RowSpans s, int width, const uint4* __restrict__ gathered,
                          int32_t* count, int32_t* ids, uint4* __restrict__ saved) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int n = max(0, min(s.counts[0], min(s.cells_stride, kRollCells)));
    if (!j && !lane) *count = n;
    if (j >= n) return;
    const int cell = roll_cell(s, 0, j);
    if (!lane) ids[j] = cell;
    if (cell < 0) return;
    for (int v = lane; v < width; v += 32) {
        const size_t i = (size_t) j * width + v;
        saved[i] = gathered[i];
    }
}

}  // namespace

bool gather_roll(const uint8_t*& cache, RowSpans& span, int rows, int row_bytes, void* scratch, size_t room,
                 const int32_t* positions, void* state, size_t capacity, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    const int stride = span.cells_stride;
    const size_t need = roll_bytes(row_bytes);
    const auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
    if (!cache || !scratch || !state || !positions || !span.counts || (!span.firsts && (!span.cells || span.fill)) ||
        !need || capacity < need || !fits(rows, stride, row_bytes, room) ||
        ((addr(cache) | addr(scratch) | addr(state)) & 15) ||
        ((addr(positions) | addr(span.counts) | addr(span.cells) | addr(span.firsts) | addr(span.fill)) & 3)) {
        if (state && capacity >= sizeof(int32_t) && !(addr(state) & 3)) cudaMemsetAsync(state, 0, sizeof(int32_t), st);
        return false;
    }
    auto* count = static_cast<int32_t*>(state);
    auto* ids = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(state) + kRollHeader);
    auto* saved = reinterpret_cast<uint4*>(ids + kRollCells);
    auto* dst = static_cast<uint4*>(scratch);
    auto* remap = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + (size_t) rows * stride * row_bytes);
    roll_gather<<<dim3((stride + 7) / 8, rows), 256, 0, st>>>(
        reinterpret_cast<const uint4*>(cache), span, row_bytes / 16, positions, count, ids, saved, dst, remap);
    const int cap = stride < kRollCells ? stride : kRollCells;
    roll_save<<<(cap + 7) / 8, 256, 0, st>>>(span, row_bytes / 16, dst, count, ids, saved);
    if (!stream) cudaStreamSynchronize(nullptr);
    cache = static_cast<uint8_t*>(scratch);
    span.cells = remap;
    span.fill = nullptr;
    return true;
}

}  // namespace basalt::models::hy4flash::host_window
