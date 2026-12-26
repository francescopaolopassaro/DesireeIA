// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// The way into a sublayer of the multi-stream models, for the blocks of a prompt. Step by step it is: the streams take
// back what the sublayer before made, norm, product down to a low rank, product up, weighted sum of the streams. What
// lies between is several times larger than either end, so here it never reaches memory: the first kernel gives back,
// norms and converts in one pass, the last one sums the streams in the registers that hold the product up.
// Included by backend_cuda.cu after hybrid_dev.inl.

namespace {

// Two blocks fit in the 100 KB of shared memory of an SM only without padding: the eight 16-byte chunks of a row are
// permuted by the row instead, so that the rows one ldmatrix reads lie on different banks.
constexpr int kSmBM = 64, kSmBN = 128, kSmBK = 64;
constexpr size_t sm_smem_bytes() { return (size_t) 2 * (kSmBM + kSmBN) * kSmBK * sizeof(__half); }
__device__ __forceinline__ int sm_at(int row, int chunk) { return row * kSmBK + ((chunk ^ (row & 7)) << 3); }

// block = (token, stream), four values per thread and step, e = 1024 * STEPS. x += share * y, then out = norm of x as
// FP16, scale = what the norm multiplied by, part[token][stream][r] = this stream's part of row r of `inject`.
template <int STEPS, bool GIVE>
__global__ void __launch_bounds__(256) sm_enter_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ share,
                                                       const float* __restrict__ w, const int8_t* __restrict__ inject,
                                                       const __half* __restrict__ inject_scale, uint32_t streams, float eps,
                                                       float* __restrict__ scale, float* __restrict__ part, __half* __restrict__ out) {
    __shared__ float sh[8][5];
    constexpr uint32_t e = STEPS * 1024;
    const uint32_t t = blockIdx.x / streams, s = blockIdx.x % streams, flat = streams * e;
    const size_t at = (size_t) blockIdx.x * e;
    const uint32_t wat = s * e, tid = threadIdx.x;
    const float back = GIVE ? share[blockIdx.x] : 0.0f;
    float4 v[STEPS];
    float sum[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < STEPS; ++k) {
        const uint32_t i = (k * 256 + tid) * 4;
        float4 a = *reinterpret_cast<const float4*>(x + at + i);
        if (GIVE) {
            const float4 b = *reinterpret_cast<const float4*>(y + (size_t) t * e + i);
            a.x += back * b.x; a.y += back * b.y; a.z += back * b.z; a.w += back * b.w;
            *reinterpret_cast<float4*>(x + at + i) = a;
        }
        sum[4] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        const float4 m = *reinterpret_cast<const float4*>(w + wat + i);
        v[k] = make_float4(a.x * m.x, a.y * m.y, a.z * m.z, a.w * m.w);
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            if (r >= streams) continue;
            const char4 q = *reinterpret_cast<const char4*>(inject + (size_t) r * flat + wat + i);
            const float d = __half2float(inject_scale[((size_t) r * flat + wat + i) / 32]);
            sum[r] += d * (v[k].x * (float) q.x + v[k].y * (float) q.y + v[k].z * (float) q.z + v[k].w * (float) q.w);
        }
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], o);
        if (tid % 32 == 0) sh[tid / 32][r] = sum[r];
    }
    __syncthreads();
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ss += sh[k][4];
    const float m = rsqrtf(ss / (float) e + eps);
    #pragma unroll
    for (int k = 0; k < STEPS; ++k) {
        const __half2 lo = __floats2half2_rn(v[k].x * m, v[k].y * m), hi = __floats2half2_rn(v[k].z * m, v[k].w * m);
        *reinterpret_cast<uint2*>(out + at + (k * 256 + tid) * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
    if (tid == 0) scale[blockIdx.x] = m;
    if (tid < streams) {
        float p = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) p += sh[k][tid];
        part[(size_t) blockIdx.x * streams + tid] = p * m;
    }
}

// The parts of the streams summed: the low rank as FP16, and what each stream takes back of the sublayer.
__global__ void sm_low_kernel(const float* __restrict__ parts, const float* __restrict__ inject, uint32_t rank, uint32_t streams,
                              uint32_t n, __half* __restrict__ low, float* __restrict__ share) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * rank) {
        const size_t t = i / rank;
        float v = 0.0f;
        for (uint32_t s = 0; s < streams; ++s) v += parts[(t * streams + s) * rank + i % rank];
        low[i] = __float2half(hy_silu(v / (float) streams));
    }
    if (i < n * streams) {
        const size_t t = i / streams;
        float v = 0.0f;
        for (uint32_t s = 0; s < streams; ++s) v += inject[(t * streams + s) * streams + i % streams];
        share[i] = 2.0f * hy_sigmoid(v / (float) streams);
    }
}

// Tensor cores on Q8_0 rows, 64 tokens x 128 rows a block, the next step in registers while they work.
// Down: grid = (streams * rows / 128, tokens / 64); y[token][stream][row], the sum over the columns of that stream only.
// Up: grid = (e / 32, tokens / 64); a warp has the same eight columns of all four streams, so each thread holds the four
// values it has to sum: y[token][column] = mean over the streams of x norm sigmoid(product).
template <bool UP>
__global__ void __launch_bounds__(256) sm_gemm_kernel(const __half* __restrict__ A, const int8_t* __restrict__ W, const __half* __restrict__ W_scale,
                                                      uint32_t n, uint32_t e, uint32_t rank, const float* __restrict__ x, const float* __restrict__ x_scale,
                                                      const float* __restrict__ norm, float* __restrict__ y) {
    extern __shared__ __align__(16) unsigned char sm_smem[];
    constexpr uint32_t streams = 4;
    __half* const As = reinterpret_cast<__half*>(sm_smem);           // [2][64][64]
    __half* const Bs = As + 2 * kSmBM * kSmBK;                        // [2][128][64]
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, wm = warp / 4, wn = warp % 4;
    const uint32_t t0 = blockIdx.y * kSmBM, cols = UP ? rank : streams * e;
    const uint32_t part = UP ? 0 : blockIdx.x % streams, r0 = UP ? blockIdx.x * 32 : blockIdx.x / streams * kSmBN;
    const uint32_t k0 = part * e;                                     // first column of W and of A
    const int nk = (int) ((UP ? rank : e) / kSmBK);
    const int live = (int) min((uint32_t) kSmBM, n - t0), groups = max(0, min(2, (live - wm * 32 + 15) / 16));

    const __half* a_from[2];
    const int8_t* w_from[2];
    const __half* s_from[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 256, at = c / 4;
        a_from[i] = c / 8 < live ? A + (size_t) (t0 + c / 8) * cols + k0 + (c % 8) * 8 : nullptr;
        const size_t row = UP ? (size_t) (at % 32 / 8) * e + r0 + at / 32 * 8 + at % 8 : (size_t) r0 + at;
        w_from[i] = W + row * cols + k0 + (c % 4) * 16;
        s_from[i] = W_scale + (row * cols + k0) / 32 + c % 4 / 2;
    }
    uint4 a_next[2], w_next[2];
    __half s_next[2];
    auto fetch = [&](int kt) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            a_next[i] = a_from[i] ? *reinterpret_cast<const uint4*>(a_from[i] + kt * kSmBK) : make_uint4(0, 0, 0, 0);
            w_next[i] = *reinterpret_cast<const uint4*>(w_from[i] + kt * kSmBK);
            s_next[i] = s_from[i][kt * 2];
        }
    };
    auto place = [&](int st) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            *reinterpret_cast<uint4*>(As + st * kSmBM * kSmBK + sm_at(c / 8, c % 8)) = a_next[i];
            // A byte under the exponent of 1024 is 1024 + q + 128: one subtraction gives q, exactly.
            const uint32_t v[4] = {w_next[i].x ^ 0x80808080u, w_next[i].y ^ 0x80808080u, w_next[i].z ^ 0x80808080u, w_next[i].w ^ 0x80808080u};
            const __half2 off = __float2half2_rn(1152.0f), sc = __halves2half2(s_next[i], s_next[i]);
            uint32_t h[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t p = __byte_perm(v[j / 2], 0x64u, j % 2 ? 0x4342 : 0x4140);
                const __half2 q = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p), off), sc);
                h[j] = *reinterpret_cast<const uint32_t*>(&q);
            }
            __half* const to = Bs + st * kSmBN * kSmBK;
            *reinterpret_cast<uint4*>(to + sm_at(c / 4, c % 4 * 2)) = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(to + sm_at(c / 4, c % 4 * 2 + 1)) = make_uint4(h[4], h[5], h[6], h[7]);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    fetch(0);
    place(0);
    for (int kt = 0; kt < nk; ++kt) {
        const bool more = kt + 1 < nk;
        if (more) fetch(kt + 1);
        __syncthreads();
        const __half* as = As + (kt & 1) * kSmBM * kSmBK;
        const __half* bs = Bs + (kt & 1) * kSmBN * kSmBK;
        #pragma unroll
        for (int ks = 0; ks < kSmBK / 8; ks += 2) {
            uint32_t af[2][4], bf[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) if (i < groups) ldmatrix_x4(af[i], as + sm_at(wm * 32 + i * 16 + lane % 16, ks + lane / 16));
            #pragma unroll
            for (int j = 0; j < 2; ++j) if (groups) ldmatrix_x4(bf[j], bs + sm_at(wn * 32 + j * 16 + lane % 8 + (lane / 16) * 8, ks + (lane / 8) % 2));
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (i < groups) mma_f16_16816(acc[i][j], af[i], bf[j / 2][(j % 2) * 2], bf[j / 2][(j % 2) * 2 + 1]);
        }
        if (more) {
            __syncthreads();                                          // nobody reads the half of two steps ago any more
            place((kt + 1) & 1);
        }
    }

    const int g = lane >> 2, tq = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int at = wm * 32 + i * 16 + g + half * 8;
            if (at >= live) continue;
            const size_t t = t0 + at;
            if (UP) {
                const uint32_t col = r0 + wn * 8 + 2 * tq;
                float2 v = make_float2(0.0f, 0.0f);
                #pragma unroll
                for (uint32_t s = 0; s < streams; ++s) {
                    const float2 a = *reinterpret_cast<const float2*>(x + (t * streams + s) * e + col), b = *reinterpret_cast<const float2*>(norm + (size_t) s * e + col);
                    const float m = x_scale[t * streams + s];
                    v.x += a.x * m * b.x * hy_sigmoid(acc[i][s][2 * half]);
                    v.y += a.y * m * b.y * hy_sigmoid(acc[i][s][2 * half + 1]);
                }
                *reinterpret_cast<float2*>(y + t * e + col) = make_float2(v.x / (float) streams, v.y / (float) streams);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    *reinterpret_cast<float2*>(y + (t * streams + part) * rank + r0 + wn * 32 + j * 8 + 2 * tq) = make_float2(acc[i][j][2 * half], acc[i][j][2 * half + 1]);
            }
        }
}

// Whether these shapes and formats can take this way.
bool sm_ready(const HyMix& m, uint32_t e, uint32_t streams, uint32_t rank) {
    static const bool on = std::getenv("DESIREEIA_CUDA_NO_TENSOR_CORES") == nullptr && std::getenv("DESIREEIA_CUDA_NO_STREAM_MIX") == nullptr && cuda_sm_major() >= 8 &&
        cudaFuncSetAttribute(sm_gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_smem_bytes()) == cudaSuccess &&
        cudaFuncSetAttribute(sm_gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_smem_bytes()) == cudaSuccess;
    return on && m.joined && m.down.format == 0 && m.up.format == 0 && streams == 4 && (e == 1024 || e == 2048 || e == 4096) &&
           rank % kSmBN == 0 && m.down.rows == rank + streams && m.down.cols == streams * e && m.up.rows == streams * e && m.up.cols == rank;
}

// x [n][streams][e] -> h [n][e] and share [n][streams]. y: what the streams take back first, or null.
void sm_mix(const HyMix& m, const float* norm, float* x, const float* y, float* share, uint32_t n, uint32_t e, uint32_t streams, uint32_t rank, float eps,
            __half* normed, float* parts, float* inject, __half* low, float* scale, float* h, cudaStream_t s) {
    const int8_t* down = static_cast<const int8_t*>(m.down.w);
    const __half* down_scale = static_cast<const __half*>(m.down.scale);
    const size_t inject_at = (size_t) rank * m.down.cols;
    auto enter = [&](auto kern) {
        kern<<<n * streams, 256, 0, s>>>(x, y, share, norm, down + inject_at, down_scale + inject_at / 32, streams, eps, scale, inject, normed);
    };
    if (e == 1024) { if (y) enter(sm_enter_kernel<1, true>); else enter(sm_enter_kernel<1, false>); }
    else if (e == 2048) { if (y) enter(sm_enter_kernel<2, true>); else enter(sm_enter_kernel<2, false>); }
    else { if (y) enter(sm_enter_kernel<4, true>); else enter(sm_enter_kernel<4, false>); }
    const unsigned tiles = (n + kSmBM - 1) / kSmBM;
    sm_gemm_kernel<false><<<dim3(streams * (rank / kSmBN), tiles), 256, sm_smem_bytes(), s>>>(normed, down, down_scale, n, e, rank, nullptr, nullptr, nullptr, parts);
    sm_low_kernel<<<(n * std::max(rank, streams) + 255) / 256, 256, 0, s>>>(parts, inject, rank, streams, n, low, share);
    sm_gemm_kernel<true><<<dim3(e / 32, tiles), 256, sm_smem_bytes(), s>>>(low, static_cast<const int8_t*>(m.up.w), static_cast<const __half*>(m.up.scale), n, e, rank,
                                                                          x, scale, norm, h);
}

} // namespace
