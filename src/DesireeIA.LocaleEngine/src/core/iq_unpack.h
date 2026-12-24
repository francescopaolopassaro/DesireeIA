// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// One row of a table-based format (IQ2, IQ3, IQ4) as exact int8 values and one scale per 16.
// Same bit layouts as dequantize_row_* in quant/quant.cpp.
#pragma once

#include "../quant/quant.h"
#include "../quant/iq_tables.h"
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace desireeia {

// g: 32 values from 0 to 127. Those whose bit in `signs` is set are negated.
inline void iq_signed(const void* g, uint32_t signs, int8_t* q) {
#if defined(__AVX2__)
    const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i on = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) signs), pick), bit), bit);
    const __m256i v = _mm256_loadu_si256(static_cast<const __m256i*>(g));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), _mm256_sub_epi8(_mm256_xor_si256(v, on), on));
#else
    const uint8_t* v = static_cast<const uint8_t*>(g);
    for (int i = 0; i < 32; ++i) q[i] = (int8_t) ((signs >> i) & 1 ? -(int) v[i] : (int) v[i]);
#endif
}

// Four groups of seven sign bits, each completed by its parity.
inline uint32_t iq_signs(uint32_t v) {
    return (uint32_t) ksigns_iq2xs[v & 127] | ((uint32_t) ksigns_iq2xs[(v >> 7) & 127] << 8) |
           ((uint32_t) ksigns_iq2xs[(v >> 14) & 127] << 16) | ((uint32_t) ksigns_iq2xs[(v >> 21) & 127] << 24);
}

inline void iq_nibbles(const uint8_t* p, int8_t* q) {
#if defined(__AVX2__)
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)), low = _mm_set1_epi8(15);
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q), _mm_shuffle_epi8(values, _mm_and_si128(v, low)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q + 16), _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(v, 4), low)));
#else
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[p[j] & 15]; q[j + 16] = kvalues_iq4nl[p[j] >> 4]; }
#endif
}

inline bool iq_is(int qtype) {
    switch (qtype) {
        case DESIREEIA_QTYPE_IQ2_XXS: case DESIREEIA_QTYPE_IQ2_XS: case DESIREEIA_QTYPE_IQ2_S: case DESIREEIA_QTYPE_IQ3_XXS:
        case DESIREEIA_QTYPE_IQ3_S: case DESIREEIA_QTYPE_IQ4_XS: case DESIREEIA_QTYPE_IQ4_NL: return true;
        default: return false;
    }
}

// q[cols], a[cols / 16]
inline void iq_unpack_row(int qtype, const uint8_t* row, size_t cols, int8_t* q, float* a) {
    if (qtype == DESIREEIA_QTYPE_IQ4_NL) {
        const block_iq4_nl* x = reinterpret_cast<const block_iq4_nl*>(row);
        for (size_t b = 0; b < cols / 32; ++b) {
            iq_nibbles(x[b].qs, q + b * 32);
            a[2 * b] = a[2 * b + 1] = desireeia_compute_fp16_to_fp32(x[b].d);
        }
        return;
    }
    for (size_t i = 0; i < cols / QK_K; ++i)
        for (int j = 0; j < 8; ++j, q += 32, a += 2) {
            uint32_t g3[8];
            uint64_t g2[4];
            uint32_t v, signs;
            switch (qtype) {
            case DESIREEIA_QTYPE_IQ4_XS: {
                const block_iq4_xs& x = reinterpret_cast<const block_iq4_xs*>(row)[i];
                const int ls = ((x.scales_l[j / 2] >> (4 * (j & 1))) & 15) | (((x.scales_h >> (2 * j)) & 3) << 4);
                iq_nibbles(x.qs + j * 16, q);
                a[0] = a[1] = desireeia_compute_fp16_to_fp32(x.d) * (float) (ls - 32);
                break;
            }
            case DESIREEIA_QTYPE_IQ3_XXS: {
                const block_iq3_xxs& x = reinterpret_cast<const block_iq3_xxs*>(row)[i];
                std::memcpy(&v, x.qs + 64 + 4 * j, 4);
                for (int k = 0; k < 8; ++k) g3[k] = iq3xxs_grid[x.qs[8 * j + k]];
                iq_signed(g3, iq_signs(v), q);
                a[0] = a[1] = desireeia_compute_fp16_to_fp32(x.d) * (0.5f + (float) (v >> 28)) * 0.5f;
                break;
            }
            case DESIREEIA_QTYPE_IQ3_S: {
                const block_iq3_s& x = reinterpret_cast<const block_iq3_s*>(row)[i];
                std::memcpy(&signs, x.signs + 4 * j, 4);
                for (int k = 0; k < 8; ++k) g3[k] = iq3s_grid[x.qs[8 * j + k] | (((x.qh[j] >> k) & 1) << 8)];
                iq_signed(g3, signs, q);
                a[0] = a[1] = desireeia_compute_fp16_to_fp32(x.d) * (float) (1 + 2 * ((x.scales[j / 2] >> (4 * (j & 1))) & 15));
                break;
            }
            case DESIREEIA_QTYPE_IQ2_XXS: {
                const block_iq2_xxs& x = reinterpret_cast<const block_iq2_xxs*>(row)[i];
                const uint8_t* at = reinterpret_cast<const uint8_t*>(x.qs + 4 * j);
                std::memcpy(&v, x.qs + 4 * j + 2, 4);
                for (int l = 0; l < 4; ++l) g2[l] = iq2xxs_grid[at[l]];
                iq_signed(g2, iq_signs(v), q);
                a[0] = a[1] = desireeia_compute_fp16_to_fp32(x.d) * (0.5f + (float) (v >> 28)) * 0.25f;
                break;
            }
            case DESIREEIA_QTYPE_IQ2_XS: {
                const block_iq2_xs& x = reinterpret_cast<const block_iq2_xs*>(row)[i];
                signs = 0;
                for (int l = 0; l < 4; ++l) {
                    g2[l] = iq2xs_grid[x.qs[4 * j + l] & 511];
                    signs |= (uint32_t) ksigns_iq2xs[x.qs[4 * j + l] >> 9] << (8 * l);
                }
                iq_signed(g2, signs, q);
                const float d = desireeia_compute_fp16_to_fp32(x.d) * 0.25f;
                a[0] = d * (0.5f + (float) (x.scales[j] & 15));
                a[1] = d * (0.5f + (float) (x.scales[j] >> 4));
                break;
            }
            default: {
                const block_iq2_s& x = reinterpret_cast<const block_iq2_s*>(row)[i];
                std::memcpy(&signs, x.qs + 32 + 4 * j, 4);
                for (int l = 0; l < 4; ++l) g2[l] = iq2s_grid[x.qs[4 * j + l] | (((x.qh[j] >> (2 * l)) & 3) << 8)];
                iq_signed(g2, signs, q);
                const float d = desireeia_compute_fp16_to_fp32(x.d) * 0.25f;
                a[0] = d * (0.5f + (float) (x.scales[j] & 15));
                a[1] = d * (0.5f + (float) (x.scales[j] >> 4));
            }
            }
        }
}

}
