// src/models/hy4flash/kernels/resident_plan.hpp
#pragma once
#include <cstdint>

namespace basalt::models::hy4flash {
struct ResidentMap {
    const uint8_t* blob[512];
};
void make_resident_plan(const ResidentMap& map, const int32_t* ids, int entries, unsigned long long* ptr, int32_t* start,
                        int32_t* ng, int32_t* dst, int32_t* tok, void* stream);

// Patch one persistent layer row on the same stream that consumes it.
struct ResidentDelta {
    int n;
    int ids[32];
    const uint8_t* values[32];
};

// One mapped host slot. Group indices are in order of first use, including misses.
// Poll ready for the expected sequence, then acquire before reading the payload.
// The caller must finish consuming a slot before dispatching another job to it.
struct alignas(64) ExpertQueue {
    int nu;
    int uniq[128], start[129], row[128], tok[128], group[128];
    const uint8_t* dev[128];
    alignas(64) uint32_t ready;
};

// With allow_skip, the -1 sentinel has a group but no rows or device pointer.
// table is a device array of 512 pointers. The device plan contains only hits.
// The host gets all groups, or nu = -1 for invalid input. Both start arrays
// contain a terminal offset even when the corresponding group count is zero.
void dispatch_resident(const uint8_t** table, const ResidentDelta& delta, ExpertQueue* queue, uint32_t seq,
                       const int32_t* ids, int entries, unsigned long long* ptr, int32_t* start, int32_t* ng,
                       int32_t* dst, int32_t* tok, void* stream, bool allow_skip = false);
} // namespace basalt::models::hy4flash
