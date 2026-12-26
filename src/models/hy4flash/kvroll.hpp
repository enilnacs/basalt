// Optional per-slot, per-sparse-layer reuse of the previous first query's selected rows.
#pragma once
#include "models/hy4flash/host_window.hpp"
#include <cstddef>
#include <cstdint>

namespace basalt::models::hy4flash::host_window {

inline constexpr int kRollCells = 2048;
inline constexpr size_t kRollHeader = 16;
inline constexpr size_t roll_bytes(int row_bytes) {
    return row_bytes > 0 && row_bytes % 16 == 0
        ? kRollHeader + kRollCells * (sizeof(int32_t) + (size_t) row_bytes) : 0;
}

// Dedicated 16-byte aligned state [count + padding][sorted IDs][payload]. Zero the first
// int32 on the same stream before first use and whenever the prefix is changed externally.
// positions[0] is the current segment's first query position on the device. State, scratch,
// source and metadata must be disjoint. Graph replay requires stable addresses and row format.
// False leaves cache and span unchanged, invalidating any writable count for a safe fallback.
bool gather_roll(const uint8_t*& cache, RowSpans& span, int rows, int row_bytes, void* scratch, size_t room,
                 const int32_t* positions, void* state, size_t capacity, void* stream);

}  // namespace basalt::models::hy4flash::host_window
