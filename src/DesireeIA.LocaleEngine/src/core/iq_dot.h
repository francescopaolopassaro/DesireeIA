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
// x with the sign flipped where the bit of `signs` is set.
inline __m256i iq_flip(__m256i x, uint32_t signs) {
    const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i on = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) signs), pick), bit), bit);
    return _mm256_sub_epi8(_mm256_xor_si256(x, on), on);
}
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

inline float iq_dot_iq3_xxs(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs) {
    const block_iq3_xxs* x = reinterpret_cast<const block_iq3_xxs*>(row);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < cols / QK_K; ++i, xq += QK_K, xs += 8) {
        const float d = desireeia_compute_fp16_to_fp32(x[i].d) * 0.25f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t* q = x[i].qs + 8 * j;
            uint32_t v;
            std::memcpy(&v, x[i].qs + 64 + 4 * j, 4);
            const __m256i g = _mm256_setr_epi32((int) iq3xxs_grid[q[0]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[3]],
                                                (int) iq3xxs_grid[q[4]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[7]]);
            acc = iq_fma(acc, g, iq_flip(iq_load(xq + 32 * j), iq_signs(v)), d * (float) (2 * (v >> 28) + 1) * xs[j]);
        }
    }
    return iq_hsum(acc);
}

inline float iq_dot_iq3_s(const uint8_t* row, size_t cols, const int8_t* xq, const float* xs) {
    const block_iq3_s* x = reinterpret_cast<const block_iq3_s*>(row);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < cols / QK_K; ++i, xq += QK_K, xs += 8) {
        const float d = desireeia_compute_fp16_to_fp32(x[i].d);
        for (int j = 0; j < 8; ++j) {
            const uint8_t* q = x[i].qs + 8 * j;
            const uint32_t h = x[i].qh[j];
            uint32_t signs;
            std::memcpy(&signs, x[i].signs + 4 * j, 4);
            const __m256i g = _mm256_setr_epi32(
                (int) iq3s_grid[q[0] | ((h << 8) & 256)], (int) iq3s_grid[q[1] | ((h << 7) & 256)], (int) iq3s_grid[q[2] | ((h << 6) & 256)],
                (int) iq3s_grid[q[3] | ((h << 5) & 256)], (int) iq3s_grid[q[4] | ((h << 4) & 256)], (int) iq3s_grid[q[5] | ((h << 3) & 256)],
                (int) iq3s_grid[q[6] | ((h << 2) & 256)], (int) iq3s_grid[q[7] | ((h << 1) & 256)]);
            const int ls = 1 + 2 * ((x[i].scales[j / 2] >> (4 * (j & 1))) & 15);
            acc = iq_fma(acc, g, iq_flip(iq_load(xq + 32 * j), signs), d * (float) ls * xs[j]);
        }
    }
    return iq_hsum(acc);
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

}
