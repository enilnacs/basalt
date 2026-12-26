// src/kernels/cpu/nvfp4_avx512.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX-512 branch) is single-token: every token re-decodes the codes and
// rebuilds the scales.  Here a block's codes, sign mask and UE4M3 scales are decoded once and every token applies
// them with a masked subtract and one VNNI dot.  Per token and row the arithmetic is the ggml dot's: the same
// int32 sums per 4 bytes (dpbusd equals maddubs + madd at these magnitudes), the same per-lane fp32 products
// d_y * scale, the same fused accumulation across blocks and the same final reduction, so results are bitwise equal.
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// Bits 14..7 of ggml's UE4M3 scale in binary16. The sign and low seven bits are always zero,
// even for UE4M3 subnormals. Normals need just a bias change from 8 to 15. Code 127 maps to
// zero. VBMI indexes the two halves with the low seven bits, ignoring the packed high bit.
struct ScaleLut {
    uint8_t v[128];
    constexpr ScaleLut() : v{0, 40, 48, 52, 56, 58, 60, 62} {   // (0..7) / 1024
        for (int x = 8; x < 127; ++x) v[x] = (uint8_t) (x + (15 - 8) * 8);
    }
};
alignas(64) constexpr ScaleLut kLut{};

// Magnitude lookup matching |kvalues_fp4[i]| so aw decodes directly from 4-bit codes without vpabsb.
static constexpr int8_t kabs_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};

// Largest row the per-token activation buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-unpacked Q8_0 activation pair for one NVFP4 block (64 weights = 2 Q8_0 blocks): 64 int8 activations in a,
// and expanded Q8_0 scales (d0 on lanes 0..7, d1 on lanes 8..15) in d.
struct alignas(64) TokBlk {
    __m512i a;
    __m512 d;
};

TokBlk* tok_buf() {
    alignas(64) static thread_local TokBlk buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// Each 8-byte group stores eight low and eight high nibbles. Duplicate the
// group and shift only odd qwords. vpermb indexes a repeated 16-byte table,
// so the high four bits need no masking. Code 8 may negate its activation since
// that product is zero. cpu_avx512_ok() already requires VBMI and F16C.
inline void decode(const block_nvfp4* x, const __m512i abs_vals, __m512i& aw, __mmask64& sm, __m512& ws) {
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m512i dup = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3), _mm512_castsi256_si512(q));
    const __m512i codes = _mm512_mask_srli_epi64(dup, 0xaa, dup, 4);
    aw = _mm512_permutexvar_epi8(codes, abs_vals);
    sm = _mm512_test_epi8_mask(codes, _mm512_set1_epi8(8));

    const __m128i lane = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m128i idx = _mm_shuffle_epi8(_mm_loadu_si32(x->d), lane);
    const __m512i hi = _mm512_permutex2var_epi8(_mm512_load_si512(kLut.v), _mm512_castsi128_si512(idx),
                                                _mm512_load_si512(kLut.v + 64));
    ws = _mm512_cvtph_ps(_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm512_castsi512_si128(hi)), 7));
}

// Pre-pack activations and scales per block: tb[ib * NT + t] so rows stream sequentially with aligned 512-bit loads.
template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBlk* tb) {
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < NT; ++t) {
            TokBlk& dst = tb[(size_t) ib * NT + t];
            dst.a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs)),
                                       _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs), 1);
            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ib].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ib + 1].d));
            dst.d = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
        }
    }
}

// R rows (each its own block pointer) against NT tokens: res[k][t].
template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const TokBlk* tb, float (*res)[kMaxT]) {
    const __m512i abs_vals = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kabs_fp4));
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        __m512i aw[R];
        __mmask64 sm[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode(w[k] + ib, abs_vals, aw[k], sm[k], ws[k]);
        const TokBlk* tk = tb + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = _mm512_load_si512(&tk[t].a);
            const __m512 d = _mm512_load_ps(&tk[t].d);
            for (int k = 0; k < R; ++k) {
                const __m512i sa = _mm512_mask_sub_epi8(a, sm[k], zero, a);
                const __m512i p = _mm512_dpbusd_epi32(zero, aw[k], sa);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = _mm512_reduce_add_ps(acc[k][t]);
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, nb, tb, res);
        if (glu.limit > 0.f && !glu.gelu && !(glu.gate_softcap > 0.f)) {
            // The positive limit is the second operand, as fmin/fmax should
            // return it on qNaNs. Signed zero never ties a nonzero limit.
            const __m128 cap = _mm_set_ss(glu.limit), neg = _mm_set_ss(-glu.limit);
            for (int t = 0; t < NT; ++t) {
                const float g = _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(res[0][t] * sg), cap));
                const float u = _mm_cvtss_f32(_mm_max_ss(_mm_min_ss(_mm_set_ss(res[1][t] * su), cap), neg));
                ff[t][r] = swiglu({}, g, u);
            }
        } else {
            for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    float res[2][kMaxT];
    // Stream each half of this worker's span contiguously. Pairing adjacent
    // rows would skip one whole row in each stream at every iteration.
    const int pairs = (r1 - r0) / 2;
    for (int r = r0; r < r0 + pairs; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                   (const block_nvfp4*) (w0 + (size_t) (r + pairs) * row_bytes)};
        rows_dot<2, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t] * sd;
            out[t][r + pairs] = res[1][t] * sd;
        }
    }
    const int r = r0 + 2 * pairs;
    if (r < r1) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

}  // namespace

bool nvfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void nvfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
