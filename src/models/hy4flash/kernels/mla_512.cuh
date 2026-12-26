// Hy4-flash prompt attention. The 16-warp block shares 32 cells across two groups of heads.
#pragma once

#include "mla_rows.cuh"

namespace basalt::models::hy4flash {
namespace {

constexpr int kMmaCells = 32, kLd = 584, kPLd = 40;   // smem row strides in fp16 elements (avoid bank conflicts)

// the FP16 MMA inlines and the BF16 / FP8 -> fp16 conversions Basalt's attention kernels share (the wider inputs
// saturate to fp16's finite range, which for these cache rows is all they can hold anyway)
using basalt::kernels::mma_f16::ldsm4;
using basalt::kernels::mma_f16::ldsm4t;
using basalt::kernels::mma_f16::mma16816h;

// G groups of 16 heads a block share each tile of cells (the cells are the row's for every head: one load, one conversion);
// every output element sums its products in the same order whatever G is, so the groups only change how the work is shared.
template <int G> constexpr size_t mma_smem() {
    return (size_t) (16 * G * kLd + kMmaCells * kLd + 16 * G * kPLd) * 2 + (2 * 16 * G * 32 + 2 * 16 * G) * sizeof(float);
}

// One half-warp loads a cell, either raw FP16 from the window ring or scaled FP8 from the sparse cache.
// QK and PV have the same accumulation order as attend_mma_kernel with half the accumulators per warp.
template <typename C>
__device__ __forceinline__ void attend_mma_512(const float* __restrict__ qcur, const C* __restrict__ cache,
                                               const int32_t* __restrict__ firsts, const int32_t* __restrict__ counts,
                                               const int32_t* __restrict__ cells, int cells_stride,
                                               const int32_t* __restrict__ fill, const float* __restrict__ sinks,
                                               MlaArgs a, int ring, float* __restrict__ o_lat, unsigned char* smraw) {
    static_assert(std::is_same_v<C, uint8_t> || std::is_same_v<C, uint16_t>);
    constexpr bool swa = std::is_same_v<C, uint16_t>;
    constexpr int W = 576, M = 32;
    uint16_t* qh = (uint16_t*) smraw;
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = (float*) (ph + M * kPLd);   // [2][M][32]
    float* alpha_s = sp + 2 * M * 32;
    float* l_s = alpha_s + M;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int t = blockIdx.y, h0 = blockIdx.x * M;
    const int n = counts[t], first = firsts[t];
    const int32_t* cl = cells && !(fill && fill[t] > 0) ? cells + (size_t) t * cells_stride : nullptr;

    const float4* qg4 = reinterpret_cast<const float4*>(qcur + ((size_t) t * a.heads + h0) * W);
    const float sc_q = a.scale;
#pragma unroll
    for (int i = tid; i < M * (W / 4); i += 512) {
        const float4 v = qg4[i];
        const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
        const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
        const int h = i / (W / 4), e4 = i - h * (W / 4);
        uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) = packed;
    }

    float m[2], l[2];
    m[0] = sinks[h0 + w * 2];
    m[1] = sinks[h0 + w * 2 + 1];
    l[0] = 1.f;
    l[1] = 1.f;
    if (tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1;
    const int kh = (w >> 1) & 1;
    const int cp = w >> 2;
    const int dq = w >> 1;

    const int c_load = tid >> 4;
    const int l16 = tid & 15;
    const int hw_root = lane & 16;
    const int start = swa ? first % ring + c_load : 0;
    uint4 pre[5];   // FP16: four groups of 128 latent values, then 64 RoPE values

    uint4 pre0, pre1, pre_r;
    float4 pre_s;
    auto fetch = [&](int j0) {
        if constexpr (swa) {
            const bool valid = j0 + c_load < n;
            const int raw = start + j0;
            // Each row spans at most one ring. Resolve the wrap once per half-warp.
            const int cell = valid ? (raw >= ring ? raw - ring : raw) : 0;
            const uint4* row = reinterpret_cast<const uint4*>(cache + (size_t) cell * W);
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int ch = 16 * k + l16;
                pre[k] = valid && ch < W / 8 ? row[ch] : make_uint4(0, 0, 0, 0);
            }
        } else {
            const int tn = min(kMmaCells, n - j0);
            const bool vc = c_load < tn;
            const size_t cell = vc ? (size_t) (cl ? cl[j0 + c_load] : ring ? (first + j0 + c_load) % ring : first + j0 + c_load) : 0;
            const uint8_t* row = cache + cell * kFp8RowBytes;
            pre0 = vc ? reinterpret_cast<const uint4*>(row)[l16] : make_uint4(0, 0, 0, 0);
            pre1 = vc ? reinterpret_cast<const uint4*>(row)[16 + l16] : make_uint4(0, 0, 0, 0);
            pre_r = (vc && l16 < 8) ? reinterpret_cast<const uint4*>(row + kFp8RopeOff)[l16] : make_uint4(0, 0, 0, 0);
            pre_s = (vc && l16 == 0) ? *reinterpret_cast<const float4*>(row + kFp8ScaleOff) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    auto store_ks = [&]() {
        uint16_t* dst = ks + c_load * kLd;
        if constexpr (swa) {
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int ch = 16 * k + l16;
                if (ch < W / 8) reinterpret_cast<uint4*>(dst)[ch] = pre[k];
            }
        } else {
            const float sx = __shfl_sync(0xffffffffu, pre_s.x, hw_root);
            const float sy = __shfl_sync(0xffffffffu, pre_s.y, hw_root);
            const float sz = __shfl_sync(0xffffffffu, pre_s.z, hw_root);
            const float sw = __shfl_sync(0xffffffffu, pre_s.w, hw_root);
            const __half2 hsc0 = __float2half2_rn((l16 < 8) ? sx : sy);
            const __half2 hsc1 = __float2half2_rn((l16 < 8) ? sz : sw);
            *reinterpret_cast<uint4*>(dst + l16 * 16) = make_uint4(
                e4m3x2_to_h2(pre0.x & 0xffffu, hsc0), e4m3x2_to_h2(pre0.x >> 16, hsc0),
                e4m3x2_to_h2(pre0.y & 0xffffu, hsc0), e4m3x2_to_h2(pre0.y >> 16, hsc0));
            *reinterpret_cast<uint4*>(dst + l16 * 16 + 8) = make_uint4(
                e4m3x2_to_h2(pre0.z & 0xffffu, hsc0), e4m3x2_to_h2(pre0.z >> 16, hsc0),
                e4m3x2_to_h2(pre0.w & 0xffffu, hsc0), e4m3x2_to_h2(pre0.w >> 16, hsc0));
            *reinterpret_cast<uint4*>(dst + 256 + l16 * 16) = make_uint4(
                e4m3x2_to_h2(pre1.x & 0xffffu, hsc1), e4m3x2_to_h2(pre1.x >> 16, hsc1),
                e4m3x2_to_h2(pre1.y & 0xffffu, hsc1), e4m3x2_to_h2(pre1.y >> 16, hsc1));
            *reinterpret_cast<uint4*>(dst + 256 + l16 * 16 + 8) = make_uint4(
                e4m3x2_to_h2(pre1.z & 0xffffu, hsc1), e4m3x2_to_h2(pre1.z >> 16, hsc1),
                e4m3x2_to_h2(pre1.w & 0xffffu, hsc1), e4m3x2_to_h2(pre1.w >> 16, hsc1));
            if (l16 < 8) {
                *reinterpret_cast<uint4*>(dst + 512 + l16 * 8) = make_uint4(
                    bf2_to_h2(pre_r.x), bf2_to_h2(pre_r.y), bf2_to_h2(pre_r.z), bf2_to_h2(pre_r.w));
            }
        }
    };

    fetch(0);
    for (int j0 = 0; j0 < n; j0 += kMmaCells) {
        const int tn = min(kMmaCells, n - j0);
        __syncthreads();
        store_ks();
        __syncthreads();
        if (j0 + kMmaCells < n) fetch(j0 + kMmaCells);

        {
            float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                const int kb = (kh * 18 + kk * 2) * 16;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                mma16816h(cf, ah0, b[0], b[1]);
                mma16816h(cf, ah1, b[2], b[3]);
            }
            const int row = rg * 16 + (lane >> 2);
            const int col = cp * 8 + (lane & 3) * 2;
            sp[(kh * M + row) * 32 + col] = cf[0];
            sp[(kh * M + row) * 32 + col + 1] = cf[1];
            sp[(kh * M + row + 8) * 32 + col] = cf[2];
            sp[(kh * M + row + 8) * 32 + col + 1] = cf[3];
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            const bool valid = lane < tn;
            const float sc = valid ? sp[h * 32 + lane] + sp[(M + h) * 32 + lane] : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx);
            // Match the original 256-thread FP16 softmax. FP8 retains its intrinsic.
            const float alpha = swa ? expf(m[hh] - nm) : __expf(m[hh] - nm);
            const float p = valid ? (swa ? expf(sc - nm) : __expf(sc - nm)) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();

        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
    const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
        *reinterpret_cast<float2*>(o_lat + ((size_t) t * a.heads + h0 + row) * a.rank + dd) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        *reinterpret_cast<float2*>(o_lat + ((size_t) t * a.heads + h0 + row + 8) * a.rank + dd) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

}  // namespace
}  // namespace basalt::models::hy4flash
