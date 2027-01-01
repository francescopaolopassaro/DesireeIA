// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "convert.h"
#include "desireeia/abi.h"
#include "quant.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace desireeia {

namespace {

// Weights of a block as whole numbers of `step`; false when they are not.
bool whole(const float* y, size_t n, float step, int low, int high, int* q) {
    if (step == 0.0f) {
        std::fill(q, q + n, 0);
        return std::all_of(y, y + n, [](float v) { return v == 0.0f; });
    }
    for (size_t i = 0; i < n; ++i) {
        const float v = y[i] / step;
        q[i] = (int) std::lrint(v);
        if (q[i] < low || q[i] > high || std::fabs(v - (float) q[i]) > 0.01f) return false;
    }
    return true;
}

bool finite_half(float v) { return std::fabs(v) < 65504.0f; }

bool put_q4_0(const float* y, float step, block_q4_0& b) {
    int q[QK4_0];
    if (!finite_half(step) || !whole(y, QK4_0, step, -8, 7, q)) return false;
    b.d = desireeia_fp32_to_fp16(step);
    for (int i = 0; i < QK4_0 / 2; ++i) b.qs[i] = (uint8_t) ((q[i] + 8) | ((q[i + QK4_0 / 2] + 8) << 4));
    return true;
}

bool put_q5_0(const float* y, float step, block_q5_0& b) {
    int q[QK5_0];
    if (!finite_half(step) || !whole(y, QK5_0, step, -16, 15, q)) return false;
    b.d = desireeia_fp32_to_fp16(step);
    uint32_t high = 0;
    for (int i = 0; i < QK5_0 / 2; ++i) {
        const uint32_t a = (uint32_t) (q[i] + 16), c = (uint32_t) (q[i + QK5_0 / 2] + 16);
        b.qs[i] = (uint8_t) ((a & 0xF) | ((c & 0xF) << 4));
        high |= (a >> 4) << i | (c >> 4) << (i + QK5_0 / 2);
    }
    std::memcpy(b.qh, &high, sizeof(high));
    return true;
}

bool put_q8_0(const float* y, block_q8_0& b) {
    float top = 0.0f;
    for (int i = 0; i < QK8_0; ++i) {
        if (!std::isfinite(y[i])) return false;
        top = std::max(top, std::fabs(y[i]));
    }
    const float step = top / 127.0f;
    if (!finite_half(step)) return false;
    b.d = desireeia_fp32_to_fp16(step);
    const float got = desireeia_fp16_to_fp32(b.d);          // round against the scale that will be read back
    for (int i = 0; i < QK8_0; ++i)
        b.qs[i] = got > 0.0f ? (int8_t) std::clamp((int) std::lrint(y[i] / got), -127, 127) : (int8_t) 0;
    return true;
}

// IQ1_M: groups of 16 weights worth an odd multiple (15 at most) of d times a whole number of eighths, 9 at most.
bool put_iq1_m(const block_iq1_m& from, const float* y, block_q6_K& b) {
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(from.scales);
    iq1m_scale_t scale;
    scale.u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = desireeia_fp16_to_fp32(scale.f16) * 0.125f;
    if (!finite_half(d)) return false;
    std::memset(&b, 0, sizeof(b));
    b.d = desireeia_fp32_to_fp16(d);
    for (int g = 0; g < QK_K / 16; ++g) {
        const int m = 2 * ((sc[g / 4] >> (3 * (g % 4))) & 7) + 1;
        b.scales[g] = (int8_t) m;
        int q[16];
        if (!whole(y + g * 16, 16, d * (float) m, -32, 31, q)) return false;
        const int half = g / 8, part = (g % 8) / 2, at = (g % 2) * 16;   // 128 weights: four runs of 32
        for (int i = 0; i < 16; ++i) {
            const int v = q[i] + 32;
            b.ql[half * 64 + (part % 2) * 32 + at + i] |= (uint8_t) ((v & 0xF) << (part / 2 * 4));
            b.qh[half * 32 + at + i] |= (uint8_t) ((v >> 4) << (part * 2));
        }
    }
    return true;
}

}

int fast_type_for(int type, size_t cols, bool device) {
    static const bool keep_float = [] {
        const char* v = std::getenv("DESIREEIA_KEEP_FLOAT");
        return v && v[0] && v[0] != '0';
    }();
    const size_t block = (size_t) desireeia_blck_size(type);
    if (cols == 0 || cols % 32 != 0 || block == 0 || cols % block != 0) return type;
    switch (type) {
        case DESIREEIA_QTYPE_Q1_0:
        case DESIREEIA_QTYPE_Q2_0:
        case DESIREEIA_QTYPE_TQ1_0:
        case DESIREEIA_QTYPE_TQ2_0: return DESIREEIA_QTYPE_Q4_0;
        case DESIREEIA_QTYPE_MXFP4:
        case DESIREEIA_QTYPE_IQ1_S: return DESIREEIA_QTYPE_Q5_0;
        case DESIREEIA_QTYPE_IQ1_M: return DESIREEIA_QTYPE_Q6_K;
        case DESIREEIA_QTYPE_NVFP4:
        case DESIREEIA_QTYPE_Q8_1: return DESIREEIA_QTYPE_Q8_0;
        case DESIREEIA_QTYPE_F16:
        case DESIREEIA_QTYPE_BF16:
        case DESIREEIA_QTYPE_F32:
        case DESIREEIA_QTYPE_F64: return device && !keep_float ? DESIREEIA_QTYPE_Q8_0 : type;
        default: return type;
    }
}

bool convert_row(int from_type, const uint8_t* from, int to_type, uint8_t* to, size_t cols, float* room) {
    if (from_type == DESIREEIA_QTYPE_Q8_1) {
        const block_q8_1* a = reinterpret_cast<const block_q8_1*>(from);
        block_q8_0* b = reinterpret_cast<block_q8_0*>(to);
        for (size_t i = 0; i < cols / QK8_0; ++i) {
            b[i].d = a[i].d;
            std::memcpy(b[i].qs, a[i].qs, QK8_0);
        }
        return true;
    }
    if (desireeia_dequantize_row(from_type, from, room, (int64_t) cols) != DESIREEIA_OK) return false;
    if (to_type == DESIREEIA_QTYPE_Q8_0) {
        for (size_t i = 0; i < cols / QK8_0; ++i)
            if (!put_q8_0(room + i * QK8_0, reinterpret_cast<block_q8_0*>(to)[i])) return false;
        return true;
    }
    if (from_type == DESIREEIA_QTYPE_IQ1_M) {
        for (size_t i = 0; i < cols / QK_K; ++i)
            if (!put_iq1_m(reinterpret_cast<const block_iq1_m*>(from)[i], room + i * QK_K, reinterpret_cast<block_q6_K*>(to)[i])) return false;
        return true;
    }
    for (size_t i = 0; i < cols / 32; ++i) {
        const float* y = room + i * 32;
        const size_t at = i * 32;
        float step = 0.0f;
        switch (from_type) {
            case DESIREEIA_QTYPE_Q1_0: step = desireeia_fp16_to_fp32(reinterpret_cast<const block_q1_0*>(from)[at / QK1_0].d); break;
            case DESIREEIA_QTYPE_Q2_0: step = desireeia_fp16_to_fp32(reinterpret_cast<const block_q2_0*>(from)[at / QK2_0].d); break;
            case DESIREEIA_QTYPE_TQ1_0: step = desireeia_fp16_to_fp32(reinterpret_cast<const block_tq1_0*>(from)[at / QK_K].d); break;
            case DESIREEIA_QTYPE_TQ2_0: step = desireeia_fp16_to_fp32(reinterpret_cast<const block_tq2_0*>(from)[at / QK_K].d); break;
            case DESIREEIA_QTYPE_MXFP4: step = std::ldexp(1.0f, (int) reinterpret_cast<const block_mxfp4*>(from)[i].e - 128); break;
            case DESIREEIA_QTYPE_IQ1_S: {
                const block_iq1_s& b = reinterpret_cast<const block_iq1_s*>(from)[at / QK_K];
                step = desireeia_fp16_to_fp32(b.d) * (float) (2 * ((b.qh[(at % QK_K) / 32] >> 12) & 7) + 1) * 0.125f;
                break;
            }
            default: return false;
        }
        const bool ok = to_type == DESIREEIA_QTYPE_Q4_0   ? put_q4_0(y, step, reinterpret_cast<block_q4_0*>(to)[i])
                        : to_type == DESIREEIA_QTYPE_Q5_0 ? put_q5_0(y, step, reinterpret_cast<block_q5_0*>(to)[i])
                                                          : false;
        if (!ok) return false;
    }
    return true;
}

}
