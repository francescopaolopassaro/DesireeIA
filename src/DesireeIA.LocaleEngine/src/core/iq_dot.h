// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// Row of a table-based format times one int8 activation, straight from the file layout: nothing is written out in
// between, which is what makes a single token cheap. The formats without a kernel here go through iq_unpack_row.
#pragma once

#include "iq_unpack.h"

namespace desireeia {

#if defined(__AVX2__)
// acc += scale * (u . x), u from 0 to 127 and x from -127 to 127: the pairs stay within 16 bits.
inline __m256 iq_fma(__m256 acc, __m256i u, __m256i x, float scale) {
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale), acc);
}
inline float iq_hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
inline __m256i iq_load(const int8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline __m256i iq_nibbles(const uint8_t* p) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m256i both = _mm256_inserti128_si256(_mm256_castsi128_si256(v), _mm_srli_epi16(v, 4), 1);
    return _mm256_shuffle_epi8(values, _mm256_and_si256(both, _mm256_set1_epi8(15)));
}

// x with the sign flipped where the bit is set: `signs` is read from memory, which spares the core's one shuffle port.
inline __m256i iq_flip(__m256i x, const uint32_t* signs) {
    const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i all = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(signs)));
    const __m256i on = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(all, pick), bit), bit);
    return _mm256_sub_epi8(_mm256_xor_si256(x, on), on);
}
inline __m256 iq_fma_at(__m256 acc, __m256i u, __m256i x, const float* scale) {
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(scale), acc);
}
// iq_signs of eight words: four groups of 7 bits each, whose parity is the eighth bit.
inline __m256i iq_signs8(__m256i v) {
    const __m256i seven = _mm256_set1_epi32(127), low = _mm256_set1_epi8(15);
    const __m256i odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i b = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(v, seven), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(v, 7), seven), 8)),
        _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(v, 14), seven), 16), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(v, 21), seven), 24)));
    const __m256i parity = _mm256_xor_si256(_mm256_shuffle_epi8(odd, _mm256_and_si256(b, low)), _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16(b, 4), low)));
    return _mm256_or_si256(b, parity);
}

// T activations at once: the weights, whose unpacking costs the most, are unpacked once for all.
// The signs and the scales of the eight groups of a block are made together, and each group reads its own back.
template <int T>
inline void iq_dots_iq3_xxs(const uint8_t* row, size_t cols, const int8_t* const* xq, const float* const* xs, float* out) {
    const block_iq3_xxs* x = reinterpret_cast<const block_iq3_xxs*>(row);
    alignas(32) uint32_t signs[8];
    alignas(32) float scale[T][8];
    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t i = 0; i < cols / QK_K; ++i) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs + 64));
        _mm256_store_si256(reinterpret_cast<__m256i*>(signs), iq_signs8(v));
        const __m256i ls = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(v, 28), 1), _mm256_set1_epi32(1));
        const __m256 d = _mm256_set1_ps(desireeia_compute_fp16_to_fp32(x[i].d) * 0.25f);
        for (int t = 0; t < T; ++t) _mm256_store_ps(scale[t], _mm256_mul_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(ls)), _mm256_loadu_ps(xs[t] + 8 * i)));
        for (int j = 0; j < 8; ++j) {
            const uint8_t* q = x[i].qs + 8 * j;
            const __m256i g = _mm256_setr_epi32((int) iq3xxs_grid[q[0]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[3]],
                                                (int) iq3xxs_grid[q[4]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[7]]);
            for (int t = 0; t < T; ++t) acc[t] = iq_fma_at(acc[t], g, iq_flip(iq_load(xq[t] + QK_K * i + 32 * j), signs + j), scale[t] + j);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = iq_hsum(acc[t]);
}

template <int T>
inline void iq_dots_iq3_s(const uint8_t* row, size_t cols, const int8_t* const* xq, const float* const* xs, float* out) {
    const block_iq3_s* x = reinterpret_cast<const block_iq3_s*>(row);
    const __m256i bits = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
    alignas(32) uint16_t at[64];
    alignas(32) float scale[T][8];
    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t i = 0; i < cols / QK_K; ++i) {
        for (int j = 0; j < 4; ++j) {                  // the ninth bit of the 16 indices of two groups
            const __m256i h = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(x[i].qh[2 * j])), _mm_set1_epi16(x[i].qh[2 * j + 1]), 1);
            const __m256i ninth = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(h, bits), bits), _mm256_set1_epi16(256));
            const __m256i low = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs + 16 * j)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(at + 16 * j), _mm256_or_si256(low, ninth));
        }
        uint32_t four;
        std::memcpy(&four, x[i].scales, 4);
        const __m256i nibble = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) four), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
        const __m256i ls = _mm256_or_si256(_mm256_slli_epi32(nibble, 1), _mm256_set1_epi32(1));
        const __m256 d = _mm256_set1_ps(desireeia_compute_fp16_to_fp32(x[i].d));
        for (int t = 0; t < T; ++t) _mm256_store_ps(scale[t], _mm256_mul_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(ls)), _mm256_loadu_ps(xs[t] + 8 * i)));
        for (int j = 0; j < 8; ++j) {
            const uint16_t* q = at + 8 * j;
            const __m256i g = _mm256_setr_epi32((int) iq3s_grid[q[0]], (int) iq3s_grid[q[1]], (int) iq3s_grid[q[2]], (int) iq3s_grid[q[3]],
                                                (int) iq3s_grid[q[4]], (int) iq3s_grid[q[5]], (int) iq3s_grid[q[6]], (int) iq3s_grid[q[7]]);
            for (int t = 0; t < T; ++t) acc[t] = iq_fma_at(acc[t], g, iq_flip(iq_load(xq[t] + QK_K * i + 32 * j), reinterpret_cast<const uint32_t*>(x[i].signs) + j), scale[t] + j);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = iq_hsum(acc[t]);
}
inline float iq_dot_iq3_xxs(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs) {
    float v;
    iq_dots_iq3_xxs<1>(row, cols, &xq, &xs, &v);
    return v;
}
inline float iq_dot_iq3_s(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs) {
    float v;
    iq_dots_iq3_s<1>(row, cols, &xq, &xs, &v);
    return v;
}

inline float iq_dot_iq4_xs(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs) {
    const block_iq4_xs* x = reinterpret_cast<const block_iq4_xs*>(row);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < cols / QK_K; ++i, xq += QK_K, xs += 8) {
        const float d = desireeia_compute_fp16_to_fp32(x[i].d);
        for (int j = 0; j < 8; ++j) {
            const int ls = ((x[i].scales_l[j / 2] >> (4 * (j & 1))) & 15) | (((x[i].scales_h >> (2 * j)) & 3) << 4);
            const __m256i w = iq_nibbles(x[i].qs + 16 * j);
            acc = iq_fma(acc, _mm256_abs_epi8(w), _mm256_sign_epi8(iq_load(xq + 32 * j), w), d * (float) (ls - 32) * xs[j]);
        }
    }
    return iq_hsum(acc);
}

inline float iq_dot_iq4_nl(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs) {
    const block_iq4_nl* x = reinterpret_cast<const block_iq4_nl*>(row);
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < cols / 32; ++b) {
        const __m256i w = iq_nibbles(x[b].qs);
        acc = iq_fma(acc, _mm256_abs_epi8(w), _mm256_sign_epi8(iq_load(xq + 32 * b), w), desireeia_compute_fp16_to_fp32(x[b].d) * xs[b]);
    }
    return iq_hsum(acc);
}

// xm: for each 32 of the activation, its scale times the sum of its values. The weights are scale * q - min, so that is
// all the minimums need.
inline float iq_dot_q4_k(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs, const float* xm) {
    const block_q4_K* x = reinterpret_cast<const block_q4_K*>(row);
    const __m256i low = _mm256_set1_epi8(15);
    alignas(32) float scale[8];
    __m256 acc = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
    for (size_t i = 0; i < cols / QK_K; ++i, xq += QK_K, xs += 8, xm += 8) {
        uint32_t u[3];                                 // eight scales and eight minimums of 6 bits
        std::memcpy(u, x[i].scales, 12);
        const uint64_t sc = (u[0] & 0x3f3f3f3fu) | (uint64_t) ((u[2] & 0x0f0f0f0fu) | ((u[0] >> 2) & 0x30303030u)) << 32;
        const uint64_t mn = (u[1] & 0x3f3f3f3fu) | (uint64_t) (((u[2] >> 4) & 0x0f0f0f0fu) | ((u[1] >> 2) & 0x30303030u)) << 32;
        const __m256 scales = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) sc)));
        const __m256 mins = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) mn)));
        const __m256 d = _mm256_set1_ps(desireeia_compute_fp16_to_fp32(x[i].d)), dmin = _mm256_set1_ps(desireeia_compute_fp16_to_fp32(x[i].dmin));
        _mm256_store_ps(scale, _mm256_mul_ps(_mm256_mul_ps(d, scales), _mm256_loadu_ps(xs)));
        acc = _mm256_fnmadd_ps(_mm256_mul_ps(dmin, mins), _mm256_loadu_ps(xm), acc);
        for (int j = 0; j < 4; ++j) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs + 32 * j));
            acc = iq_fma_at(acc, _mm256_and_si256(v, low), iq_load(xq + 64 * j), scale + 2 * j);
            acc2 = iq_fma_at(acc2, _mm256_and_si256(_mm256_srli_epi16(v, 4), low), iq_load(xq + 64 * j + 32), scale + 2 * j + 1);
        }
    }
    return iq_hsum(_mm256_add_ps(acc, acc2));
}
#endif

using IqDot = float (*)(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs);
// Null when the format goes through iq_unpack_row.
inline IqDot iq_dot(int qtype) {
#if defined(__AVX2__)
    switch (qtype) {
        case DESIREEIA_QTYPE_IQ3_XXS: return iq_dot_iq3_xxs;
        case DESIREEIA_QTYPE_IQ3_S:   return iq_dot_iq3_s;
        case DESIREEIA_QTYPE_IQ4_XS:  return iq_dot_iq4_xs;
        case DESIREEIA_QTYPE_IQ4_NL:  return iq_dot_iq4_nl;
        default: break;
    }
#else
    (void) qtype;
#endif
    return nullptr;
}

using IqDots = void (*)(const uint8_t* row, size_t cols, const int8_t* const* xq, const float* const* xs, float* out);
// Two activations at once, or null.
inline IqDots iq_dots2(int qtype) {
#if defined(__AVX2__)
    if (qtype == DESIREEIA_QTYPE_IQ3_XXS) return iq_dots_iq3_xxs<2>;
    if (qtype == DESIREEIA_QTYPE_IQ3_S) return iq_dots_iq3_s<2>;
#else
    (void) qtype;
#endif
    return nullptr;
}

}
