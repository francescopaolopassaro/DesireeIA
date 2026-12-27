// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// The formats that store weights as indices into a table of points (IQ2, IQ3) or of values (IQ4), multiplied as they are
// in the file. Included by backend_cuda.cu.

namespace iq_dev {
#define DESIREEIA_TABLE_BEGIN(type, name, size) static __device__ const type name[size] = {
#include "../quant/iq_tables.h"

__device__ __forceinline__ uint32_t load2(const uint8_t* p) {          // blocks are 2-byte aligned
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}
// Negates the bytes of g (all between 1 and 127) whose bit in s is set.
__device__ __forceinline__ int flip(uint32_t g, uint32_t s) {
    const uint32_t ones = ((s & 15u) * 0x00204081u) & 0x01010101u;
    return (int) ((g ^ (ones * 255u)) + ones);
}
__device__ __forceinline__ uint32_t with_parity(uint32_t s7) { return s7 | ((uint32_t) (__popc(s7) & 1) << 7); }
// Four nibbles, one per byte, to their four values.
__device__ __forceinline__ int four_values(uint32_t v) {
    uint32_t out = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) out |= (uint32_t) (uint8_t) kvalues_iq4nl[(v >> (8 * i)) & 15u] << (8 * i);
    return (int) out;
}

template <int FMT> __host__ __device__ constexpr int block_bytes() {
    return FMT == DESIREEIA_CUDA_FMT_IQ2_XXS ? 66 : FMT == DESIREEIA_CUDA_FMT_IQ2_XS ? 74 : FMT == DESIREEIA_CUDA_FMT_IQ2_S ? 82
         : FMT == DESIREEIA_CUDA_FMT_Q6_K ? 210 : FMT == DESIREEIA_CUDA_FMT_Q5_0 ? 22 : FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE ? 34
         : FMT == DESIREEIA_CUDA_FMT_IQ3_XXS ? 98 : FMT == DESIREEIA_CUDA_FMT_IQ3_S ? 110 : FMT == DESIREEIA_CUDA_FMT_IQ4_XS ? 136 : 18;
}
template <int FMT> __host__ __device__ constexpr int subs() {
    return FMT == DESIREEIA_CUDA_FMT_IQ4_NL || FMT == DESIREEIA_CUDA_FMT_Q4_0 || FMT == DESIREEIA_CUDA_FMT_Q5_0 || FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE ? 1 : 8;
}

// The 32 weights of sub-block j as int8, four per word, and the scale of each half.
template <int FMT>
__device__ __forceinline__ void read_sub(const uint8_t* b, int j, int (&q)[8], float& s0, float& s1) {
    const float d = __half2float(*reinterpret_cast<const __half*>(b + (FMT == DESIREEIA_CUDA_FMT_Q6_K ? 208 : 0)));
    if constexpr (FMT == DESIREEIA_CUDA_FMT_Q6_K) {
        // The bytes of a sub-block: low four bits at 0, high two at 128, two scales at 192.
        const uint8_t *lo = b + (j / 4) * 64 + (j & 1) * 32, *hi = b + 128 + (j / 4) * 32;
        const int half = (j >> 1) & 1, two = 2 * (j & 3);
        uint32_t low[8], high[8];
        load_pieces(lo, low);
        load_pieces(hi, high);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t v = ((low[k] >> (4 * half)) & 0x0F0F0F0Fu) | (((high[k] >> two) & 0x03030303u) << 4);
            q[k] = (int) ((v + 0x60606060u) ^ 0x80808080u);
        }
        s0 = d * (float) (int8_t) b[192 + 2 * j];
        s1 = d * (float) (int8_t) b[193 + 2 * j];
    } else if constexpr (FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE) {
        uint32_t v[8];
        load_pieces(b + 2, v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (int) v[k];
        s0 = s1 = d;
    } else if constexpr (FMT == DESIREEIA_CUDA_FMT_Q4_0 || FMT == DESIREEIA_CUDA_FMT_Q5_0) {
        const bool five = FMT == DESIREEIA_CUDA_FMT_Q5_0;
        const uint32_t high = five ? load2(b + 2) : 0u;
        uint32_t nibbles[4];
        load_pieces(b + (five ? 6 : 2), nibbles);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = nibbles[k];
            uint32_t a = v & 0x0F0F0F0Fu, z = (v >> 4) & 0x0F0F0F0Fu;
            if (five) {
                a |= ((((high >> (4 * k)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
                z |= ((((high >> (16 + 4 * k)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            }
            const uint32_t middle = five ? 0x70707070u : 0x78787878u;
            q[k] = (int) ((a + middle) ^ 0x80808080u);
            q[k + 4] = (int) ((z + middle) ^ 0x80808080u);
        }
        s0 = s1 = d;
    } else if (FMT == DESIREEIA_CUDA_FMT_IQ4_NL || FMT == DESIREEIA_CUDA_FMT_IQ4_XS) {
        const bool xs = FMT == DESIREEIA_CUDA_FMT_IQ4_XS;
        const uint8_t* p = b + (xs ? 8 + j * 16 : 2);
        uint32_t nibbles[4];
        load_pieces(p, nibbles);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = nibbles[k];
            q[k] = four_values(v & 0x0F0F0F0Fu);
            q[k + 4] = four_values((v >> 4) & 0x0F0F0F0Fu);
        }
        s0 = d;
        if (xs) {
            const uint32_t high = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = (int) (((b[4 + j / 2] >> (4 * (j & 1))) & 15u) | (((high >> (2 * j)) & 3u) << 4));
            s0 = d * (float) (ls - 32);
        }
        s1 = s0;
    } else if (FMT == DESIREEIA_CUDA_FMT_IQ3_XXS || FMT == DESIREEIA_CUDA_FMT_IQ3_S) {
        const bool small = FMT == DESIREEIA_CUDA_FMT_IQ3_S;
        const uint32_t lo = load2(b + 2 + j * 8), hi = load2(b + 6 + j * 8);
        uint32_t signs, ninth = 0;
        if (small) {
            ninth = b[66 + j];
            signs = load2(b + 74 + 4 * j);
            s0 = d * (float) (1 + 2 * ((b[106 + j / 2] >> (4 * (j & 1))) & 15));
        } else {
            const uint32_t v = load2(b + 66 + 4 * j);
            signs = with_parity(v & 127u) | (with_parity((v >> 7) & 127u) << 8) | (with_parity((v >> 14) & 127u) << 16) |
                    (with_parity((v >> 21) & 127u) << 24);
            s0 = d * (0.5f + (float) (v >> 28)) * 0.5f;
        }
        s1 = s0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t at = ((k < 4 ? lo : hi) >> (8 * (k & 3))) & 255u;
            const uint32_t g = small ? iq3s_grid[at | (((ninth >> k) & 1u) << 8)] : iq3xxs_grid[at];
            q[k] = flip(g, signs >> (4 * k));
        }
    } else {
        uint32_t at[4], sign[4];
        if (FMT == DESIREEIA_CUDA_FMT_IQ2_XXS) {
            const uint32_t v = load2(b + 2 + 8 * j), w = load2(b + 6 + 8 * j);
            #pragma unroll
            for (int l = 0; l < 4; ++l) { at[l] = (v >> (8 * l)) & 255u; sign[l] = with_parity((w >> (7 * l)) & 127u); }
            s0 = s1 = d * (0.5f + (float) (w >> 28)) * 0.25f;
        } else {
            const uint32_t sc = b[(FMT == DESIREEIA_CUDA_FMT_IQ2_XS ? 66 : 74) + j];
            s0 = d * (0.5f + (float) (sc & 15u)) * 0.25f;
            s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                if (FMT == DESIREEIA_CUDA_FMT_IQ2_XS) {
                    const uint32_t v = *reinterpret_cast<const uint16_t*>(b + 2 + 8 * j + 2 * l);
                    at[l] = v & 511u;
                    sign[l] = with_parity(v >> 9);
                } else {
                    at[l] = (uint32_t) b[2 + 4 * j + l] | ((((uint32_t) b[66 + j] >> (2 * l)) & 3u) << 8);
                    sign[l] = b[34 + 4 * j + l];
                }
            }
        }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = FMT == DESIREEIA_CUDA_FMT_IQ2_XXS ? iq2xxs_grid[at[l]]
                             : FMT == DESIREEIA_CUDA_FMT_IQ2_XS  ? iq2xs_grid[at[l]] : iq2s_grid[at[l]];
            q[2 * l] = flip((uint32_t) g, sign[l]);
            q[2 * l + 1] = flip((uint32_t) (g >> 32), sign[l] >> 4);
        }
    }
}

// Four rows per warp, one sub-block per lane.
template <int FMT>
__device__ __forceinline__ void row_group(const uint8_t* __restrict__ w, const int8_t* __restrict__ x_qs, const float* __restrict__ x_scale,
                                          size_t nb, size_t rows, float* __restrict__ y, const float* __restrict__ bias, size_t row0) {
    constexpr int R = 4;
    if (row0 >= rows) return;
    const int nrow = (int) min((size_t) R, rows - row0);
    const size_t row_bytes = nb / subs<FMT>() * block_bytes<FMT>();
    float acc[R] = {};
    for (size_t sub = threadIdx.x; sub < nb; sub += DESIREEIA_CUDA_WARP) {
        const int4* a4 = reinterpret_cast<const int4*>(x_qs + sub * 32);
        const int4 a0 = a4[0], a1 = a4[1];
        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float xs = x_scale[sub];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= nrow) continue;
            int q[8];
            float s0, s1;
            read_sub<FMT>(w + (row0 + r) * row_bytes + sub / subs<FMT>() * block_bytes<FMT>(), (int) (sub % subs<FMT>()), q, s0, s1);
            int d0 = 0, d1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                d0 = desireeia_dp4a(q[k], a[k], d0);
                d1 = desireeia_dp4a(q[k + 4], a[k + 4], d1);
            }
            acc[r] += xs * (s0 * (float) d0 + s1 * (float) d1);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int off = DESIREEIA_CUDA_WARP / 2; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], off, DESIREEIA_CUDA_WARP);
        if (threadIdx.x == 0 && r < nrow) y[row0 + r] = bias ? acc[r] + bias[row0 + r] : acc[r];
    }
}

template <int FMT, int nwarps>
__global__ void matmul_kernel(const uint8_t* w, const int8_t* x_qs, const float* x_scale, size_t nb, size_t rows, float* y, const float* bias) {
    row_group<FMT>(w, x_qs, x_scale, nb, rows, y, bias, ((size_t) blockIdx.x * nwarps + threadIdx.y) * 4);
}

// Matrices of one shape and format, each with its own input, in one launch.
struct Group { const uint8_t* w[32]; const int8_t* xq[32]; const float* xs[32]; float* y[32]; int n; };
template <int FMT, int nwarps>
__global__ void group_kernel(Group g, size_t nb, size_t rows) {
    const unsigned each = gridDim.x / g.n, m = blockIdx.x / each;
    row_group<FMT>(g.w[m], g.xq[m], g.xs[m], nb, rows, g.y[m], nullptr, ((size_t) (blockIdx.x % each) * nwarps + threadIdx.y) * 4);
}

// One sub-block per thread, to FP16.
template <int FMT>
__global__ void expand_kernel(const uint8_t* __restrict__ w, size_t n_sub, __half* __restrict__ out) {
    const size_t sub = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sub >= n_sub) return;
    int q[8];
    float s0, s1;
    read_sub<FMT>(w + sub / subs<FMT>() * block_bytes<FMT>(), (int) (sub % subs<FMT>()), q, s0, s1);
    #pragma unroll
    for (int i = 0; i < 32; ++i) out[sub * 32 + i] = __float2half((i < 16 ? s0 : s1) * (float) (int8_t) (q[i / 4] >> (8 * (i % 4))));
}

// Runs fn with the format as a compile-time constant. False for any other format.
template <typename Fn>
bool with_format(int fmt, Fn&& fn) {
    switch (fmt) {
        case DESIREEIA_CUDA_FMT_IQ2_XXS: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ2_XXS>()); return true;
        case DESIREEIA_CUDA_FMT_IQ2_XS:  fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ2_XS>());  return true;
        case DESIREEIA_CUDA_FMT_IQ2_S:   fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ2_S>());   return true;
        case DESIREEIA_CUDA_FMT_IQ3_XXS: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ3_XXS>()); return true;
        case DESIREEIA_CUDA_FMT_IQ3_S:   fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ3_S>());   return true;
        case DESIREEIA_CUDA_FMT_IQ4_XS:  fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ4_XS>());  return true;
        case DESIREEIA_CUDA_FMT_IQ4_NL:  fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_IQ4_NL>());  return true;
        default: return false;
    }
}

bool launch_matmul(int fmt, const uint8_t* w, const int8_t* xq, const float* xs, size_t nb, size_t rows, float* y,
                   const float* bias, cudaStream_t stream) {
    const size_t per_block = (size_t) kMatmulQ80Warps * 4;
    return with_format(fmt, [&](auto f) {
        matmul_kernel<decltype(f)::value, kMatmulQ80Warps><<<(unsigned) ((rows + per_block - 1) / per_block),
                                                             dim3(DESIREEIA_CUDA_WARP, kMatmulQ80Warps), 0, stream>>>(w, xq, xs, nb, rows, y, bias);
    });
}

bool launch_group(int fmt, const Group& g, size_t nb, size_t rows, cudaStream_t stream) {
    const size_t per_block = (size_t) kMatmulQ80Warps * 4;
    return with_format(fmt, [&](auto f) {
        group_kernel<decltype(f)::value, kMatmulQ80Warps><<<(unsigned) ((rows + per_block - 1) / per_block * g.n),
                                                            dim3(DESIREEIA_CUDA_WARP, kMatmulQ80Warps), 0, stream>>>(g, nb, rows);
    });
}

bool launch_expand(int fmt, const uint8_t* w, size_t weights, __half* out, cudaStream_t stream) {
    return with_format(fmt, [&](auto f) {
        expand_kernel<decltype(f)::value><<<(unsigned) ((weights / 32 + 255) / 256), 256, 0, stream>>>(w, weights / 32, out);
    });
}

size_t bytes_per_block(int fmt) {
    size_t n = 0;
    with_format(fmt, [&](auto f) { n = (size_t) block_bytes<decltype(f)::value>(); });
    return n;
}
}
