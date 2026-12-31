// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

// The part of nvcuda::wmma the engine uses (16x16x16, FP32 accumulation),
// written with warp shuffles only, for GPUs that have no such instruction.
// Each of the 32 lanes holds 8 elements of a 16x16 tile: row lane/2, columns
// (lane%2)*8 .. +7, whatever the memory layout the tile was loaded from.
// Needs a 32-lane warp. Correct first, not tuned.
#pragma once

namespace desireeia_wmma {

struct row_major {};
struct col_major {};
struct mem_row_major_t {};
static constexpr mem_row_major_t mem_row_major{};
struct matrix_a {};
struct matrix_b {};
struct accumulator {};

template <class L> struct is_col_major { static constexpr bool value = false; };
template <> struct is_col_major<col_major> { static constexpr bool value = true; };

template <class Use, int M, int N, int K, class T, class Layout = row_major>
struct fragment {
    static_assert(M == 16 && N == 16 && K == 16, "only 16x16x16 tiles");
    float v[8];
};

template <class F>
__device__ __forceinline__ void fill_fragment(F& f, float value) {
    for (int j = 0; j < 8; ++j) f.v[j] = value;
}

template <class Use, int M, int N, int K, class T, class Layout>
__device__ __forceinline__ void load_matrix_sync(fragment<Use, M, N, K, T, Layout>& f, const __half* p, unsigned ld) {
    const unsigned r = (threadIdx.x & 31u) >> 1, c0 = (threadIdx.x & 1u) * 8u;
    for (unsigned j = 0; j < 8; ++j) {
        const unsigned c = c0 + j;
        // row_major: ld is the stride between rows; col_major: between columns.
        f.v[j] = __half2float(is_col_major<Layout>::value ? p[c * ld + r] : p[r * ld + c]);
    }
}

// Accumulator from a row-major FP32 matrix.
template <int M, int N, int K, class T, class Layout>
__device__ __forceinline__ void load_matrix_sync(fragment<accumulator, M, N, K, T, Layout>& f, const float* p,
                                                 unsigned ld, mem_row_major_t) {
    const unsigned r = (threadIdx.x & 31u) >> 1, c0 = (threadIdx.x & 1u) * 8u;
    for (unsigned j = 0; j < 8; ++j) f.v[j] = p[r * ld + c0 + j];
}

template <class F>
__device__ __forceinline__ void store_matrix_sync(float* p, const F& f, unsigned ld, mem_row_major_t) {
    const unsigned r = (threadIdx.x & 31u) >> 1, c0 = (threadIdx.x & 1u) * 8u;
    for (unsigned j = 0; j < 8; ++j) p[r * ld + c0 + j] = f.v[j];
}

// d = a * b + c
template <class D, class A, class B>
__device__ __forceinline__ void mma_sync(D& d, const A& a, const B& b, const D& c) {
    const int lane = (int) (threadIdx.x & 31u);
    float out[8];
    for (int j = 0; j < 8; ++j) out[j] = c.v[j];
    for (int k = 0; k < 16; ++k) {
        // a[r][k] is in my row pair, b[k][my columns] in the lane of row k with my column half.
        const float ark = __shfl_sync(0xffffffffu, a.v[k & 7], (lane & ~1) + (k >> 3), 32);
        const int from = 2 * k + (lane & 1);
        for (int j = 0; j < 8; ++j) out[j] += ark * __shfl_sync(0xffffffffu, b.v[j], from, 32);
    }
    for (int j = 0; j < 8; ++j) d.v[j] = out[j];
}

}  // namespace desireeia_wmma
