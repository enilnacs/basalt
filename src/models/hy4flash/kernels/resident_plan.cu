// src/models/hy4flash/kernels/resident_plan.cu
#include "resident_plan.hpp"
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

namespace basalt::models::hy4flash {
namespace {
// One CTA, 8 rows x 16 experts. Group hits by first occurrence in router order.
// The high 16 bits accumulate groups and the low 16 bits accumulate their entries.
// Copy the pointer map as a launch parameter. Its lifetime ends at submission.
__global__ void resident_plan_kernel(const __grid_constant__ ResidentMap map, const int32_t* __restrict__ ids, int n,
                                     unsigned long long* ptr, int* start, int* ng, int* dst, int* tok) {
    using Scan = cub::BlockScan<int, 128>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int first[512], count[512], chosen[128];
    const int i = threadIdx.x;
    for (int j = i; j < 512; j += 128) {
        first[j] = 128;
        count[j] = 0;
    }
    const int e = i < n ? ids[i] : -1;
    chosen[i] = e;
    const uint8_t* weight = (unsigned)e < 512 ? map.blob[e] : nullptr;
    __syncthreads();
    if (weight) {
        atomicMin(first + e, i);
        atomicAdd(count + e, 1);
    }
    __syncthreads();
    const int take = weight && first[e] == i ? count[e] : 0;
    int prefix, total;
    Scan(scan).ExclusiveSum(take ? 65536 + take : 0, prefix, total);
    if (i == 0) {
        ng[0] = total >> 16;
        start[total >> 16] = total & 65535;
    }
    if (!take)
        return;
    const int g = prefix >> 16;
    int at = prefix & 65535;
    ptr[g] = reinterpret_cast<unsigned long long>(weight);
    start[g] = at;
    int left = take;
    // Visit only the original entries for this expert, always in row order.
    for (int j = i; j < n; ++j) {
        if (chosen[j] != e)
            continue;
        dst[at] = j;
        tok[at++] = j / 16;
        if (!--left)
            break;
    }
}
} // namespace
void make_resident_plan(const ResidentMap& map, const int32_t* ids, int entries, unsigned long long* ptr, int32_t* start,
                        int32_t* ng, int32_t* dst, int32_t* tok, void* stream) {
    resident_plan_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(map, ids, entries, ptr, start, ng, dst, tok);
}

namespace {
// Every writer makes its own mapped stores visible to the CPU before lane 0
// rings the doorbell. No thread may leave the CTA before this call.
__device__ __forceinline__ void publish_queue(ExpertQueue* q, uint32_t seq) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *reinterpret_cast<volatile uint32_t*>(&q->ready) = seq;
}

// One CTA owns a single layer's dispatch. Both scans use router order. Within
// each packed sum the high half counts groups and the low half counts rows.
__global__ void dispatch_resident_kernel(const uint8_t** table, const __grid_constant__ ResidentDelta delta,
                                         ExpertQueue* q, uint32_t seq, const int32_t* __restrict__ ids, int n,
                                         unsigned long long* ptr, int* start, int* ng, int* dst, int* tok, bool allow_skip) {
    using Scan = cub::BlockScan<int, 128>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int first[513], count[513], chosen[128];
    __shared__ int unique_id[128], offset[128], row[128], group[128];
    __shared__ const uint8_t* dev[128];
    const int i = threadIdx.x;
    for (int j = i; j < 513; j += 128) {
        first[j] = 128;
        count[j] = 0;
    }

    // An inline delta has no host staging lifetime. A repeated index takes
    // its last value, with just one writer even for a malformed duplicate.
    bool bad = (unsigned) delta.n > 32u;
    if (!bad && i < delta.n) {
        const int id = delta.ids[i];
        bad = (unsigned) id >= 512u;
        bool last = true;
        for (int j = i + 1; j < delta.n; ++j) last &= delta.ids[j] != id;
        if (!bad && last) table[id] = delta.values[i];
    }
    const bool active = (unsigned) n <= 128u && i < n;
    const int e = active && ids ? ids[i] : -1;
    // Keep the dropped group in first-use order. The extra bucket is shared
    // memory only. The device address table still contains exactly 512 slots.
    const bool skip = active && ids && allow_skip && e == -1;
    const int bucket = skip ? 512 : e;
    chosen[i] = e;
    // The barrier also publishes the global pointer writes to this CTA.
    if (__syncthreads_or(bad || (unsigned) n > 128u || (active && !skip && (unsigned) e >= 512u))) {
        if (i == 0) {
            ng[0] = 0;
            start[0] = 0;
            q->nu = -1;
            q->start[0] = 0;
        }
        publish_queue(q, seq);
        return;
    }
    const uint8_t* weight = active && !skip ? table[e] : nullptr;
    if (active) {
        atomicMin(first + bucket, i);
        atomicAdd(count + bucket, 1);
    }
    __syncthreads();

    const int take = active && first[bucket] == i ? count[bucket] : 0;
    const int contribution = take ? 65536 + (skip ? 0 : take) : 0;
    int all, total, hits, resident;
    Scan(scan).ExclusiveSum(contribution, all, total);
    __syncthreads();   // CUB scratch reuse
    Scan(scan).ExclusiveSum(weight ? contribution : 0, hits, resident);
    const int nu = total >> 16;
    if (i == 0) {
        ng[0] = resident >> 16;
        start[resident >> 16] = resident & 65535;
    }
    if (take) {
        const int u = all >> 16, h = hits >> 16;
        int at = all & 65535, out = hits & 65535;
        unique_id[u] = e;
        offset[u] = at;
        dev[u] = weight;
        if (weight) {
            ptr[h] = reinterpret_cast<unsigned long long>(weight);
            start[h] = out;
        }
        int left = take;
        for (int j = i; j < n; ++j) {
            if (chosen[j] != e) continue;
            group[j] = u;
            if (!skip) row[at++] = j;
            if (weight) {
                dst[out] = j;
                tok[out++] = j / 16;
            }
            if (!--left) break;
        }
    }
    // Coalesce CPU-bound writes irrespective of the order of repeated hits.
    __syncthreads();
    if (i < nu) {
        q->uniq[i] = unique_id[i];
        q->start[i] = offset[i];
        q->dev[i] = dev[i];
    }
    const int entries = total & 65535;
    if (i < entries) {
        q->row[i] = row[i];
        q->tok[i] = row[i] / 16;
    }
    if (active) q->group[i] = group[i];
    if (i == 0) {
        q->nu = nu;
        q->start[nu] = entries;
    }
    publish_queue(q, seq);
}
} // namespace

void dispatch_resident(const uint8_t** table, const ResidentDelta& delta, ExpertQueue* queue, uint32_t seq,
                       const int32_t* ids, int entries, unsigned long long* ptr, int32_t* start, int32_t* ng,
                       int32_t* dst, int32_t* tok, void* stream, bool allow_skip) {
    dispatch_resident_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        table, delta, queue, seq, ids, entries, ptr, start, ng, dst, tok, allow_skip);
}
} // namespace basalt::models::hy4flash
