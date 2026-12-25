// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// The products of many experts in one launch. An expert is small and gets few tokens, so a launch each leaves most of
// the device idle; here every tile of 64 tokens of every expert is a row of blocks. The weights are read as they are in
// the file, straight into shared memory. Included by backend_cuda.cu after iq_dev.inl and hybrid_dev.inl.

namespace {

constexpr int kExBM = 64, kExBN = 128, kExBK = 64, kExLd = kExBK + 8;
constexpr size_t ex_smem_bytes() { return (size_t) 2 * (kExBM + kExBN) * kExLd * sizeof(__half); }

// Up to 64 tokens of one expert: its weights, the first of its pairs (token, expert) and how many.
struct ExTile { const uint8_t* w; uint32_t pair, count; };

template <int FMT> __host__ __device__ constexpr int ex_block_bytes() {
    return FMT == DESIREEIA_CUDA_FMT_Q4_K ? 144 : iq_dev::block_bytes<FMT>();
}
// 32 weights as FP16.
template <int FMT>
__device__ __forceinline__ void ex_read(const uint8_t* row, uint32_t sub, __half* out) {
    if constexpr (FMT == DESIREEIA_CUDA_FMT_Q4_K) {
        const uint8_t* b = row + (size_t) (sub / 8) * 144;
        const int j = (int) (sub % 8);
        int sc, mn;
        kq_scale_min(j, b + 4, sc, mn);
        const float d = __half2float(reinterpret_cast<const __half*>(b)[0]) * (float) sc;
        const float m = __half2float(reinterpret_cast<const __half*>(b)[1]) * (float) mn;
        const uint32_t* q = reinterpret_cast<const uint32_t*>(b + 16 + (j / 2) * 32);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = q[i] >> (4 * (j & 1));
            #pragma unroll
            for (int k = 0; k < 4; ++k) out[i * 4 + k] = __float2half(d * (float) ((v >> (8 * k)) & 15u) - m);
        }
    } else {
        int q[8];
        float s0, s1;
        iq_dev::read_sub<FMT>(row + (size_t) (sub / iq_dev::subs<FMT>()) * iq_dev::block_bytes<FMT>(), (int) (sub % iq_dev::subs<FMT>()), q, s0, s1);
        #pragma unroll
        for (int i = 0; i < 32; ++i) out[i] = __float2half((i < 16 ? s0 : s1) * (float) (int8_t) (q[i / 4] >> (8 * (i % 4))));
    }
}

// y[pair][r] = sum_k A[row of the pair][k] W[r][k]. `who` gives the row of a pair, or the pair is the row.
// grid = (matrices * rows / 128, tiles). Matrix 0 is at off0 of an expert and goes to y0, matrix 1 likewise. With one
// matrix, the pairs from `turn` on go to y1.
template <int FMT>
__global__ void __launch_bounds__(256) ex_gemm_kernel(const ExTile* __restrict__ tiles, size_t off0, size_t off1, const __half* __restrict__ A,
                                                       const float* __restrict__ scale, const uint32_t* __restrict__ who, float* __restrict__ y0,
                                                       float* __restrict__ y1, uint32_t turn, uint32_t k, uint32_t rows) {
    extern __shared__ __align__(16) unsigned char ex_smem[];
    __half* As = reinterpret_cast<__half*>(ex_smem);                 // [2][64][72]
    __half* Bs = As + 2 * kExBM * kExLd;                              // [2][128][72]
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, wm = warp / 4, wn = warp % 4;
    const ExTile tile = tiles[blockIdx.y];
    const uint32_t second = blockIdx.x / (rows / kExBN), r0 = blockIdx.x % (rows / kExBN) * kExBN;
    const uint8_t* W = tile.w + (second ? off1 : off0) + (size_t) (r0 + tid % kExBN) * (k / (FMT == DESIREEIA_CUDA_FMT_IQ4_NL ? 32 : 256)) * ex_block_bytes<FMT>();
    const int nk = (int) (k / kExBK);
    // Tokens come sixteen at a time: the groups past the last one of the tile are not worked on.
    const int groups = max(0, min(2, ((int) tile.count - wm * 32 + 15) / 16));

    // Each thread: two pieces of 16 bytes of A, half a row of W.
    const __half* from[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t c = tid + i * 256, t = c / 8;
        from[i] = t < tile.count ? A + (size_t) (who ? who[tile.pair + t] : tile.pair + t) * k + (c % 8) * 8 : nullptr;
    }
    auto load = [&](int kt) {
        const int st = kt & 1;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            *reinterpret_cast<int4*>(As + (st * kExBM + c / 8) * kExLd + (c % 8) * 8) =
                from[i] ? *reinterpret_cast<const int4*>(from[i] + kt * kExBK) : make_int4(0, 0, 0, 0);
        }
        ex_read<FMT>(W, (uint32_t) (kt * 2 + tid / kExBN), Bs + (st * kExBN + tid % kExBN) * kExLd + (tid / kExBN) * 32);
    };

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    load(0);
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        const int st = kt & 1;
        const __half* as = As + st * kExBM * kExLd;
        const __half* bs = Bs + st * kExBN * kExLd;
        #pragma unroll
        for (int ks = 0; ks < kExBK; ks += 16) {
            uint32_t af[2][4], bf[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) if (i < groups) ldmatrix_x4(af[i], as + (wm * 32 + i * 16 + lane % 16) * kExLd + ks + (lane / 16) * 8);
            #pragma unroll
            for (int j = 0; j < 2; ++j) if (groups) ldmatrix_x4(bf[j], bs + (wn * 32 + j * 16 + lane % 8 + (lane / 16) * 8) * kExLd + ks + ((lane / 8) % 2) * 8);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (i < groups) mma_f16_16816(acc[i][j], af[i], bf[j / 2][(j % 2) * 2], bf[j / 2][(j % 2) * 2 + 1]);
        }
        if (kt + 1 < nk) load(kt + 1);                // the other half of the shared memory is free since the last barrier
        __syncthreads();
    }

    const int g = lane >> 2, tq = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t t = wm * 32 + i * 16 + g + half * 8, pair = tile.pair + t;
            if (t >= tile.count) continue;
            const float sc = scale[who ? who[pair] : pair];
            float* y = second ? y1 + (size_t) pair * rows : pair < turn ? y0 + (size_t) pair * rows : y1 + (size_t) (pair - turn) * rows;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<float2*>(y + r0 + wn * 32 + j * 8 + 2 * tq) = make_float2(acc[i][j][2 * half] * sc, acc[i][j][2 * half + 1] * sc);
        }
}

// y[token] += its experts, always in the same order. at[token][j]: the pair, or ~0 when it is not here.
__global__ void ex_sum_kernel(const float* __restrict__ y0, const float* __restrict__ y1, uint32_t turn, const uint32_t* __restrict__ at,
                              const float* __restrict__ weight, uint32_t used, uint32_t e, size_t cells, float* __restrict__ y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const size_t t = i / e, c = i % e;
    float v = 0.0f;
    for (uint32_t j = 0; j < used; ++j) {
        const uint32_t p = at[t * used + j];
        if (p != ~0u) v += weight[t * used + j] * (p < turn ? y0[(size_t) p * e + c] : y1[(size_t) (p - turn) * e + c]);
    }
    y[i] += v;
}

template <typename Fn>
bool ex_with_format(int fmt, Fn&& fn) {
    if (fmt == DESIREEIA_CUDA_FMT_Q4_K) { fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q4_K>()); return true; }
    return iq_dev::with_format(fmt, fn);
}
bool ex_ready(int fmt) {
    bool ok = false;
    return cuda_sm_major() >= 8 && ex_with_format(fmt, [&](auto f) {
        ok = cudaFuncSetAttribute(ex_gemm_kernel<decltype(f)::value>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ex_smem_bytes()) == cudaSuccess;
    }) && ok;
}

} // namespace
