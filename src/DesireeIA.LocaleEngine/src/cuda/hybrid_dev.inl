// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// Hybrid model (linear attention + full attention) entirely on the device: see models/hybrid_forward.cpp for the maths of
// record. Included by backend_cuda.cu, inside namespace desireeia, after the tensor-core products it uses.

namespace {

constexpr int kHyTok = 16;      // tokens folded into one pass over a head's state
constexpr int kHyQ = 16;        // queries per attention block
constexpr int kHyChunk = 32;    // cached positions loaded at a time

__device__ __forceinline__ float hy_silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float hy_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float hy_softplus(float v) { return fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v))); }

// Depthwise causal convolution over the block, SiLU on the result.
__global__ void hy_conv_kernel(const float* __restrict__ in, const float* __restrict__ past, const float* __restrict__ w,
                               float* __restrict__ out, uint32_t channels, uint32_t kernel, uint32_t n) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t) n * channels) return;
    const uint32_t t = (uint32_t) (e / channels), ch = (uint32_t) (e % channels), hist = kernel - 1;
    float acc = 0.0f;
    for (uint32_t j = 0; j <= hist; ++j) {
        const int at = (int) t - (int) hist + (int) j;
        acc += w[(size_t) ch * kernel + j] * (at >= 0 ? in[(size_t) at * channels + ch] : past[(size_t) ch * hist + (hist + at)]);
    }
    out[e] = hy_silu(acc);
}

// The last kernel-1 inputs become the history. One thread per channel, oldest first: a short block shifts in place.
__global__ void hy_conv_past_kernel(const float* __restrict__ in, float* past, uint32_t channels, uint32_t kernel, uint32_t n) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x, hist = kernel - 1;
    if (ch >= channels) return;
    float* p = past + (size_t) ch * hist;
    for (uint32_t j = 0; j < hist; ++j) {
        const int at = (int) n - (int) hist + (int) j;
        p[j] = at >= 0 ? in[(size_t) at * channels + ch] : p[hist + at];
    }
}

// One block per value head, one thread per column of its state S. Token by token the rule is
//     S = decay S;  d = rate (v - k'S);  S += k d';  y = q'S
// Unrolled over T tokens it only needs k'S and q'S of the state at the start of the group, plus the products between
// the keys and queries of the group: the state is read once and written once per T tokens, with the same result.
// INSIDE keeps the state in the block's own memory for the whole launch, where it fits.
template <int T, bool INSIDE>
__global__ void hy_state_kernel(const float* __restrict__ mixed, const float* __restrict__ alpha, const float* __restrict__ beta,
                                const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ gate,
                                const float* __restrict__ norm, float* __restrict__ states, float* __restrict__ core,
                                uint32_t channels, uint32_t v_heads, uint32_t k_heads, uint32_t n, float eps, bool plain_gate) {
    static_assert(T % 4 == 0, "four tokens per load");
    extern __shared__ __align__(16) float sh[];
    const int s = (int) blockDim.x, h = (int) blockIdx.x, j = (int) threadIdx.x;
    const uint32_t kh = (uint32_t) h % k_heads;
    float* KQ = sh;                       // [s][2 T]: row i holds element i of the T keys, then of the T queries
    float* GK = KQ + 2 * T * s;           // [T][T]    k_later . k_earlier, by earlier token
    float* GQ = GK + T * T;               // [T][T]    q_later . k_earlier (and same token), by earlier token
    float* dec = GQ + T * T;              // [T]
    float* rate = dec + T;                // [T]
    float* red = rate + T;                // [2 T][8]
    float* const home = states + (size_t) h * s * s;
    float* S = INSIDE ? red + 16 * T : home;
    const float q_scale = rsqrtf((float) s), ridge = (float) s * eps;
    const int warps = s / 32, wid = j / 32, lane = j % 32;

    if (INSIDE) {
        #pragma unroll 8
        for (int i = 0; i < s; ++i) S[i * s + j] = home[i * s + j];
        __syncthreads();
    }
    for (uint32_t t0 = 0; t0 < n; t0 += T) {
        const int live = (int) min((uint32_t) T, n - t0);
        float v[T], k[T], q[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* row = mixed + (size_t) (t0 + (t < live ? t : 0)) * channels;
            q[t] = row[kh * s + j];
            k[t] = row[(k_heads + kh) * s + j];
            v[t] = row[2 * k_heads * s + (size_t) h * s + j];
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= live) q[t] = k[t] = v[t] = 0.0f;
            float qq = q[t] * q[t], kk = k[t] * k[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) { qq += __shfl_xor_sync(0xffffffffu, qq, o); kk += __shfl_xor_sync(0xffffffffu, kk, o); }
            if (lane == 0) { red[t * 8 + wid] = kk; red[(T + t) * 8 + wid] = qq; }
        }
        __syncthreads();
        if (j < T) {
            const size_t at = (size_t) (t0 + j) * v_heads + h;
            dec[j] = j < live ? expf(hy_softplus(alpha[at] + dt[h]) * a[h]) : 1.0f;
            rate[j] = j < live ? hy_sigmoid(beta[at]) : 0.0f;
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float qq = 0.0f, kk = 0.0f;
            for (int w = 0; w < warps; ++w) { kk += red[t * 8 + w]; qq += red[(T + t) * 8 + w]; }
            KQ[j * 2 * T + t] = k[t] * rsqrtf(kk + ridge);
            KQ[j * 2 * T + T + t] = q[t] * rsqrtf(qq + ridge);
        }
        __syncthreads();
        // Products between tokens: a thread owns an earlier token and four later ones.
        for (int p = j; p < T * T / 4; p += s) {
            const int earlier = p / (T / 4), later = p % (T / 4) * 4;
            float gk[4] = {}, gq[4] = {};
            #pragma unroll 8
            for (int i = 0; i < s; ++i) {
                const float* row = KQ + i * 2 * T;
                const float ke = row[earlier];
                const float4 kl = *reinterpret_cast<const float4*>(row + later), ql = *reinterpret_cast<const float4*>(row + T + later);
                gk[0] += kl.x * ke; gk[1] += kl.y * ke; gk[2] += kl.z * ke; gk[3] += kl.w * ke;
                gq[0] += ql.x * ke; gq[1] += ql.y * ke; gq[2] += ql.z * ke; gq[3] += ql.w * ke;
            }
            *reinterpret_cast<float4*>(GK + earlier * T + later) = make_float4(gk[0], gk[1], gk[2], gk[3]);
            *reinterpret_cast<float4*>(GQ + earlier * T + later) = make_float4(gq[0], gq[1], gq[2], gq[3]);
        }
        __syncthreads();

        float ks[T], qs[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) ks[t] = qs[t] = 0.0f;
        // Eight rows are requested together, so their memory waits overlap.
        for (int i0 = 0; i0 < s; i0 += 8) {
            float x[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) x[r] = S[(size_t) (i0 + r) * s + j];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4* row = reinterpret_cast<const float4*>(KQ + (i0 + r) * 2 * T);
                #pragma unroll
                for (int g = 0; g < T / 4; ++g) {
                    const float4 kr = row[g], qr = row[T / 4 + g];
                    ks[4 * g] += kr.x * x[r]; ks[4 * g + 1] += kr.y * x[r]; ks[4 * g + 2] += kr.z * x[r]; ks[4 * g + 3] += kr.w * x[r];
                    qs[4 * g] += qr.x * x[r]; qs[4 * g + 1] += qr.y * x[r]; qs[4 * g + 2] += qr.z * x[r]; qs[4 * g + 3] += qr.w * x[r];
                }
            }
        }
        // v[] turns into the update of each token, qs[] into its output
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float dc = dec[t];
            const float d = rate[t] * (v[t] - dc * ks[t]);
            v[t] = d;
            qs[t] = dc * qs[t] + GQ[t * T + t] * d;
            #pragma unroll
            for (int u = t + 1; u < T; ++u) {
                ks[u] = dc * ks[u] + GK[t * T + u] * d;
                qs[u] = dc * qs[u] + GQ[t * T + u] * d;
            }
        }
        float keep = 1.0f;
        #pragma unroll
        for (int t = T - 1; t >= 0; --t) { v[t] *= keep; keep *= dec[t]; }
        for (int i0 = 0; i0 < s; i0 += 8) {
            float x[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) x[r] = S[(size_t) (i0 + r) * s + j];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                x[r] *= keep;
                const float4* row = reinterpret_cast<const float4*>(KQ + (i0 + r) * 2 * T);
                #pragma unroll
                for (int g = 0; g < T / 4; ++g) {
                    const float4 kr = row[g];
                    x[r] += kr.x * v[4 * g] + kr.y * v[4 * g + 1] + kr.z * v[4 * g + 2] + kr.w * v[4 * g + 3];
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) S[(size_t) (i0 + r) * s + j] = x[r];
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float ss = qs[t] * q_scale;
            ss *= ss;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) red[t * 8 + wid] = ss;
        }
        __syncthreads();
        for (int t = 0; t < live; ++t) {
            float ss = 0.0f;
            for (int w = 0; w < warps; ++w) ss += red[t * 8 + w];
            const size_t at = ((size_t) (t0 + t) * v_heads + h) * s + j;
            core[at] = qs[t] * q_scale * rsqrtf(ss / (float) s + eps) * norm[j] * (plain_gate ? hy_sigmoid(gate[at]) : hy_silu(gate[at]));
        }
        __syncthreads();
    }
    if (INSIDE) {
        #pragma unroll 8
        for (int i = 0; i < s; ++i) home[i * s + j] = S[i * s + j];
    }
}
constexpr size_t hy_state_smem(int T, int s, bool inside) {
    return (size_t) (2 * T * s + 2 * T * T + 18 * T + (inside ? s * s : 0)) * sizeof(float);
}

// Full attention inputs: one block per (token, head). Queries are normalised, rotated and scaled; the second half of
// each head of `qg` stays where it is (the output gate).
__global__ void hy_query_kernel(const float* __restrict__ qg, const float* __restrict__ norm, const float* __restrict__ freq,
                                float* __restrict__ q, int d, int half, uint32_t pos0, uint32_t heads, float eps, const uint32_t* at_pos, int step) {
    __shared__ float sh[32];
    if (at_pos) pos0 = *at_pos;
    const float* x = qg + (size_t) blockIdx.x * d * step;   // step: 2 with an output gate, else 1. norm: null when already done
    float* y = q + (size_t) blockIdx.x * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += x[i] * x[i];
    ss = g4_block_sum(ss, sh);
    const float m = norm ? rsqrtf(ss / (float) d + eps) : 1.0f, scale = rsqrtf((float) d), pos = (float) (pos0 + blockIdx.x / heads);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = norm ? x[i] * m * norm[i] : x[i];
        if (i < 2 * half) {
            const int f = i % half, o = i < half ? i + half : i - half;
            float sn, cs;
            sincosf(pos * freq[f], &sn, &cs);
            const float other = norm ? x[o] * m * norm[o] : x[o];
            v = i < half ? v * cs - other * sn : v * cs + other * sn;
        }
        y[i] = v * scale;
    }
}

__global__ void hy_store_kernel(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ norm,
                                const float* __restrict__ freq, __half* __restrict__ kc, __half* __restrict__ vc, int d, int half,
                                uint32_t pos0, uint32_t heads, float eps, const uint32_t* at_pos) {
    __shared__ float sh[32];
    if (at_pos) pos0 = *at_pos;
    const size_t at = (size_t) blockIdx.x * d;
    const float* x = k + at;
    __half* kd = kc + (size_t) pos0 * heads * d + at;
    __half* vd = vc + (size_t) pos0 * heads * d + at;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += x[i] * x[i];
    ss = g4_block_sum(ss, sh);
    const float m = norm ? rsqrtf(ss / (float) d + eps) : 1.0f, pos = (float) (pos0 + blockIdx.x / heads);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float r = norm ? x[i] * m * norm[i] : x[i];
        if (i < 2 * half) {
            const int f = i % half, o = i < half ? i + half : i - half;
            float sn, cs;
            sincosf(pos * freq[f], &sn, &cs);
            const float other = norm ? x[o] * m * norm[o] : x[o];
            r = i < half ? r * cs - other * sn : r * cs + other * sn;
        }
        kd[i] = __float2half(r);
        vd[i] = __float2half(v[at + i]);
    }
}

// The two kernels above for a block of tokens whose norms cover all the heads of a token at once: the norm, the rotation and the
// scale of Q, and the norm and the rotation of K with both rows of the cache. blockIdx.x is the token, blockIdx.y 0 for Q, 1 for
// K and V. Shared memory: the wider row, and one float per thread.
__global__ void hy_wide_norm_kernel(const float* __restrict__ qr, const float* __restrict__ kr, const float* __restrict__ vr,
                                    const float* __restrict__ q_norm, const float* __restrict__ k_norm, const float* __restrict__ freq,
                                    float* __restrict__ q, __half* __restrict__ kc, __half* __restrict__ vc, int d, int half,
                                    uint32_t pos0, uint32_t q_dim, uint32_t kv_dim, float eps) {
    extern __shared__ float row[];
    const bool is_q = blockIdx.y == 0;
    const uint32_t n = is_q ? q_dim : kv_dim, step = blockDim.x;
    float* const red = row + max(q_dim, kv_dim);
    const float* const x = (is_q ? qr : kr) + (size_t) blockIdx.x * n;
    const float* const w = is_q ? q_norm : k_norm;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += step) { const float t = row[i] = x[i]; sum += t * t; }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = step / 2; s > 0; s >>= 1) {     // the order of rms_norm_kernel: the same bits
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float m = 1.0f / sqrtf(red[0] / (float) n + eps), pos = (float) (pos0 + blockIdx.x), scale = rsqrtf((float) d);
    for (uint32_t i = threadIdx.x; i < n; i += step) row[i] = row[i] * m * w[i];
    __syncthreads();
    const size_t at = (size_t) (pos0 + blockIdx.x) * kv_dim;
    for (uint32_t i = threadIdx.x; i < n; i += step) {
        const int in = (int) (i % (uint32_t) d);
        float v = row[i];
        if (in < 2 * half) {
            const float other = row[in < half ? i + half : i - half];
            float sn, cs;
            sincosf(pos * freq[in % half], &sn, &cs);
            v = in < half ? v * cs - other * sn : v * cs + other * sn;
        }
        if (is_q) q[(size_t) blockIdx.x * n + i] = v * scale;
        else {
            kc[at + i] = __float2half(v);
            vc[at + i] = __float2half(vr[(size_t) blockIdx.x * n + i]);
        }
    }
}

// kHyQ consecutive queries of one head against every position up to their own. The softmax is kept running: the
// largest score so far, the sum of weights and the weighted values are rescaled whenever the maximum moves.
__global__ void __launch_bounds__(256) hy_attn_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                const __half* __restrict__ vc, const float* __restrict__ qg, float* __restrict__ out, int d,
                                uint32_t heads, uint32_t kv_heads, uint32_t pos0, uint32_t n, const uint8_t* mask,
                                uint32_t stride, uint32_t pool) {
    extern __shared__ float sh[];
    float* Q = sh;                                    // [kHyQ][d]
    float* sc = Q + kHyQ * d;                         // [kHyQ][kHyChunk]
    float* top = sc + kHyQ * kHyChunk;                // [kHyQ]
    float* sum = top + kHyQ;                          // [kHyQ]
    float* fac = sum + kHyQ;                          // [kHyQ]
    __half* KV = reinterpret_cast<__half*>(fac + kHyQ); // [kHyChunk][d]
    const uint32_t h = blockIdx.x, t0 = blockIdx.y * kHyQ, kvh = h / (heads / kv_heads);
    const int id = (int) threadIdx.x, cells = kHyQ * d;
    float acc[16];                                    // the outputs this thread owns (d <= 256)
    const int own = (cells + 255) / 256;
    for (int c = 0; c < own; ++c) acc[c] = 0.0f;
    for (int i = id; i < cells; i += 256) {
        const uint32_t t = t0 + i / d;
        Q[i] = t < n ? q[((size_t) t * heads + h) * d + i % d] : 0.0f;
    }
    if (id < kHyQ) { top[id] = -3.0e38f; sum[id] = 0.0f; }
    __syncthreads();
    const uint32_t last = min(t0 + kHyQ, n) + pos0;   // one past the last position any of them reads
    for (uint32_t p0 = 0; p0 < last; p0 += kHyChunk) {
        for (int i = id; i < kHyChunk * d; i += 256) {
            const uint32_t p = p0 + i / d;
            KV[i] = p < last ? kc[((size_t) p * kv_heads + kvh) * d + i % d] : __half{};
        }
        __syncthreads();
        for (int i = id; i < kHyQ * kHyChunk; i += 256) {
            const int t = i / kHyChunk, p = i % kHyChunk;
            float dot = 0.0f;
            const float* qt = Q + t * d;
            const __half2* kp = reinterpret_cast<const __half2*>(KV + p * d);
            #pragma unroll 8
            for (int e = 0; e < d / 2; ++e) {
                const float2 k2 = __half22float2(kp[e]);
                dot += qt[2 * e] * k2.x + qt[2 * e + 1] * k2.y;
            }
            bool seen = p0 + p <= pos0 + t0 + t && t0 + t < n;
            if (mask && seen) seen = mask[(size_t) (t0 + t) * stride + (p0 + p) / pool] != 0;
            sc[i] = seen ? dot : -3.0e38f;
        }
        __syncthreads();
        if (id < kHyQ) {
            float m = top[id];
            for (int p = 0; p < kHyChunk; ++p) m = fmaxf(m, sc[id * kHyChunk + p]);
            const float f = top[id] < -1.0e38f ? 0.0f : expf(top[id] - m);   // nothing read yet: nothing to rescale
            float s = sum[id] * f;
            for (int p = 0; p < kHyChunk; ++p) {
                const float w = sc[id * kHyChunk + p] < -1.0e38f ? 0.0f : expf(sc[id * kHyChunk + p] - m);
                sc[id * kHyChunk + p] = w;
                s += w;
            }
            top[id] = m;
            sum[id] = s;
            fac[id] = f;
        }
        for (int i = id; i < kHyChunk * d; i += 256) {
            const uint32_t p = p0 + i / d;
            KV[i] = p < last ? vc[((size_t) p * kv_heads + kvh) * d + i % d] : __half{};
        }
        __syncthreads();
        for (int c = 0, i = id; i < cells; i += 256, ++c) {
            const int t = i / d, e = i % d;
            float v = acc[c] * fac[t];
            #pragma unroll 8
            for (int p = 0; p < kHyChunk; ++p) v += sc[t * kHyChunk + p] * __half2float(KV[p * d + e]);
            acc[c] = v;
        }
        __syncthreads();
    }
    for (int c = 0, i = id; i < cells; i += 256, ++c) {
        const uint32_t t = t0 + i / d;
        if (t >= n) continue;
        const size_t head = (size_t) t * heads + h;
        out[head * d + i % d] = acc[c] / sum[i / d] * (qg ? hy_sigmoid(qg[head * d * 2 + d + i % d]) : 1.0f);
    }
}
constexpr size_t hy_attn_smem(int d) {
    return (size_t) (kHyQ * d + kHyQ * kHyChunk + 3 * kHyQ) * sizeof(float) + (size_t) kHyChunk * d * sizeof(__half);
}

// One query: the cached positions are split in parts of kHyPart, each with its own softmax, joined by the kernel after it.
constexpr int kHyPart = 128;
__global__ void __launch_bounds__(256) hy_part_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                const __half* __restrict__ vc, float* __restrict__ part, float* __restrict__ part_max, int d,
                                uint32_t group, uint32_t kv_heads, const uint32_t* at_pos, const uint8_t* mask, uint32_t pool) {
    __shared__ float qs[256], sc[2][kHyPart], top[8];
    const uint32_t h = blockIdx.x, p = blockIdx.y, first = p * kHyPart, span = *at_pos + 1;
    if (first >= span) return;
    const int count = (int) min((uint32_t) kHyPart, span - first), id = (int) threadIdx.x, at = id % kHyPart, side = id / kHyPart;
    const size_t row = (size_t) kv_heads * d, base = first * row + (size_t) (h / group) * d;
    if (id < d) qs[id] = q[(size_t) h * d + id];
    __syncthreads();
    float dot = 0.0f;
    if (at < count) {
        const __half2* k = reinterpret_cast<const __half2*>(kc + base + at * row + side * (d / 2));
        const float* qh = qs + side * (d / 2);
        #pragma unroll 8
        for (int e = 0; e < d / 4; ++e) {
            const float2 v = __half22float2(k[e]);
            dot += v.x * qh[2 * e] + v.y * qh[2 * e + 1];
        }
    }
    sc[side][at] = dot;
    __syncthreads();
    const bool seen = at < count && (!mask || mask[(first + at) / pool]);
    float score = seen ? sc[0][at] + sc[1][at] : -3.0e38f, best = score;
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
    if (id % 32 == 0) top[id / 32] = best;
    __syncthreads();
    best = fmaxf(fmaxf(top[0], top[1]), fmaxf(top[2], top[3]));
    __syncthreads();
    score = seen ? expf(score - best) : 0.0f;
    if (side == 0) sc[0][at] = score;
    float sum = score;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (id % 32 == 0) top[id / 32] = sum;
    __syncthreads();
    const size_t slot = (size_t) p * (gridDim.x) + h;
    if (id == 0) { part_max[2 * slot] = best; part_max[2 * slot + 1] = top[0] + top[1] + top[2] + top[3]; }
    if (id >= d) return;
    float acc = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < kHyPart; ++i) if (i < count) acc += sc[0][i] * __half2float(vc[base + i * row + id]);
    part[slot * d + id] = acc;
}
// The same for heads of 64, 128 or 256 values, reading 16 bytes at a time with every thread: a warp has 32 * 8 / D positions
// at once, and what a thread waits for is a few reads in a row instead of one per position.
template <int D>
__global__ void __launch_bounds__(256) hy_part_wide_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                const __half* __restrict__ vc, float* __restrict__ part, float* __restrict__ part_max,
                                uint32_t group, uint32_t kv_heads, const uint32_t* at_pos, const uint8_t* mask, uint32_t pool) {
    constexpr int CH = D / 8, PW = 32 / CH, STEPS = kHyPart / (8 * PW);
    __shared__ float red[8][D], top[8];
    const uint32_t h = blockIdx.x, p = blockIdx.y, first = p * kHyPart, span = *at_pos + 1;
    if (first >= span) return;
    const int count = (int) min((uint32_t) kHyPart, span - first), lane = (int) threadIdx.x % 32, warp = (int) threadIdx.x / 32;
    const int chunk = lane % CH, mine = warp * PW + lane / CH;            // this thread's positions: mine + i * 8 * PW
    const size_t row = (size_t) kv_heads * D, base = first * row + (size_t) (h / group) * D + chunk * 8;
    auto halves = [&](const __half* from, int i, float (&out)[8]) {
        const int at = mine + i * 8 * PW;
        const int4 v = at < count ? *reinterpret_cast<const int4*>(from + base + at * row) : make_int4(0, 0, 0, 0);
        const int w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[k]));
            out[2 * k] = f.x;
            out[2 * k + 1] = f.y;
        }
    };
    auto over_warps = [&](float v, bool largest) {
        #pragma unroll
        for (int o = 16; o >= CH; o >>= 1) { const float u = __shfl_xor_sync(0xffffffffu, v, o); v = largest ? fmaxf(v, u) : v + u; }
        if (lane == 0) top[warp] = v;
        __syncthreads();
        v = top[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) v = largest ? fmaxf(v, top[i]) : v + top[i];
        __syncthreads();
        return v;
    };
    const float4 qa = reinterpret_cast<const float4*>(q + (size_t) h * D)[chunk * 2], qb = reinterpret_cast<const float4*>(q + (size_t) h * D)[chunk * 2 + 1];
    const float qs[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float score[STEPS], best = -3.0e38f, sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        float k[8];
        halves(kc, i, k);
        score[i] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) score[i] += k[e] * qs[e];
    }
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        #pragma unroll
        for (int o = CH / 2; o > 0; o >>= 1) score[i] += __shfl_xor_sync(0xffffffffu, score[i], o);
        const int at = mine + i * 8 * PW;
        if (at >= count || (mask && !mask[(first + at) / pool])) score[i] = -3.0e38f;
        best = fmaxf(best, score[i]);
    }
    best = over_warps(best, true);
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        score[i] = score[i] > -3.0e38f ? expf(score[i] - best) : 0.0f;
        sum += score[i];
    }
    sum = over_warps(sum, false);
    const size_t slot = (size_t) p * gridDim.x + h;
    if (threadIdx.x == 0) { part_max[2 * slot] = best; part_max[2 * slot + 1] = sum; }
    float acc[8] = {};
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        float v[8];
        halves(vc, i, v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += score[i] * v[e];
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        #pragma unroll
        for (int o = 16; o >= CH; o >>= 1) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], o);
        if (lane < CH) red[warp][chunk * 8 + e] = acc[e];
    }
    __syncthreads();
    const int e = (int) threadIdx.x;
    if (e >= D) return;
    float all = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) all += red[i][e];
    part[slot * D + e] = all;
}
// The norm of Q and that of K, one block each, in place: a block has read everything before it writes.
__global__ void __launch_bounds__(kDecNormThreads) hy_two_norms_kernel(float* __restrict__ q, const float* __restrict__ qw, uint32_t nq,
                                                                         float* __restrict__ k, const float* __restrict__ kw, uint32_t nk, float eps) {
    __shared__ float red[32];
    const bool second = blockIdx.x;
    float* const x = second ? k : q;
    const float* const w = second ? kw : qw;
    float v[kDecNormMaxV], local = 0.0f;
    const uint32_t n = second ? nk : nq;
    #pragma unroll
    for (int j = 0; j < kDecNormMaxV; ++j) {
        const uint32_t i = threadIdx.x + j * kDecNormThreads;
        v[j] = i < n ? x[i] : 0.0f;
        local += v[j] * v[j];
    }
    const float s = 1.0f / sqrtf(dec_fast_sum(local, red) / (float) n + eps);
    #pragma unroll
    for (int j = 0; j < kDecNormMaxV; ++j) {
        const uint32_t i = threadIdx.x + j * kDecNormThreads;
        if (i < n) x[i] = v[j] * s * w[i];
    }
}
// up * silu(gate), quantized as quantize_q8_0_kernel does. A warp has 32 values.
__global__ void hy_silu_mul_quant_kernel(const float* __restrict__ up, const float* __restrict__ gate, size_t cells, int8_t* __restrict__ q,
                                         float* __restrict__ scales, int32_t* __restrict__ sums) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;                            // cells is a multiple of 32: whole warps
    const float v = up[i] * hy_silu(gate[i]);
    float m = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float d = m > 0.0f ? m / 127.0f : 0.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
    const int qi = min(127, max(-127, (int) rintf(v * id)));
    q[i] = (int8_t) qi;
    int sum = qi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (threadIdx.x % 32 == 0) { scales[i / 32] = d; sums[i / 32] = sum; }
}
__device__ __forceinline__ float ex_float(float v) { return v; }
__device__ __forceinline__ float ex_float(__half v) { return __half2float(v); }
// up * silu(gate) as the FP16 input of a product, one block per row, scaled as act_to_f16_kernel does.
template <typename V>
__global__ void hy_silu_mul_f16_kernel(const V* __restrict__ up, const V* __restrict__ gate, uint32_t cols, __half* __restrict__ out,
                                       float* __restrict__ row_scale) {
    __shared__ float red[8];
    const size_t row = (size_t) blockIdx.x * cols;
    float v[32], most = 0.0f;                          // up to 8192 columns
    #pragma unroll
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t i = threadIdx.x + j * 256;
        if (i >= cols) break;
        v[j] = ex_float(up[row + i]) * hy_silu(ex_float(gate[row + i]));
        most = fmaxf(most, fabsf(v[j]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = most;
    __syncthreads();
    most = red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) most = fmaxf(most, red[i]);
    const float scale = most > 1024.0f ? most / 1024.0f : 1.0f, inv = 1.0f / scale;
    #pragma unroll
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t i = threadIdx.x + j * 256;
        if (i >= cols) break;
        out[row + i] = __float2half(v[j] * inv);
    }
    if (threadIdx.x == 0) row_scale[blockIdx.x] = scale;
}
// Eight heads of 256 values that share their keys and values: each cached position is read once for all of them, where a
// block per head would read it eight times. Same output as hy_part_wide_kernel; the grid is the shared heads by the parts.
__global__ void __launch_bounds__(256) hy_part_eight_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                const __half* __restrict__ vc, float* __restrict__ part, float* __restrict__ part_max,
                                const uint32_t* at_pos, const uint8_t* mask, uint32_t pool) {
    constexpr int D = 256, STEPS = kHyPart / 8, AHEAD = 4;
    __shared__ float sc[8][kHyPart], red[8][2][D];
    const uint32_t g = blockIdx.x, p = blockIdx.y, first = p * kHyPart, span = *at_pos + 1;
    if (first >= span) return;
    const int count = (int) min((uint32_t) kHyPart, span - first), id = (int) threadIdx.x, lane = id % 32, warp = id / 32;
    const size_t row = (size_t) gridDim.x * D, base = first * row + (size_t) g * D + lane * 8;
    const size_t slot = ((size_t) p * gridDim.x + g) * 8;
    // A few reads in flight together; this thread's positions are warp + 8 * i.
    auto read = [&](const __half* from, int i, int4 (&raw)[AHEAD]) {
        #pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            const int at = warp + (i + a) * 8;
            raw[a] = at < count ? *reinterpret_cast<const int4*>(from + base + at * row) : make_int4(0, 0, 0, 0);
        }
    };
    auto widen = [](const int4& v, float (&out)[8]) {
        const int w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[k]));
            out[2 * k] = f.x;
            out[2 * k + 1] = f.y;
        }
    };
    {
        float qs[8][8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4* from = reinterpret_cast<const float4*>(q + ((size_t) g * 8 + j) * D) + lane * 2;
            const float4 a = from[0], b = from[1];
            qs[j][0] = a.x; qs[j][1] = a.y; qs[j][2] = a.z; qs[j][3] = a.w;
            qs[j][4] = b.x; qs[j][5] = b.y; qs[j][6] = b.z; qs[j][7] = b.w;
        }
        const int head = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
        for (int i = 0; i < STEPS; i += AHEAD) {
            int4 raw[AHEAD];
            read(kc, i, raw);
            #pragma unroll
            for (int a = 0; a < AHEAD; ++a) {
                float k[8], v[8];
                widen(raw[a], k);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) v[j] += k[e] * qs[j][e];
                }
                // The eight sums over the lanes at once: at each step half of the lanes go on with half of the heads.
                #pragma unroll
                for (int half = 4; half > 0; half >>= 1) {
                    const int o = half * 4;
                    #pragma unroll
                    for (int j = 0; j < half; ++j) {
                        const float keep = lane & o ? v[j + half] : v[j], give = lane & o ? v[j] : v[j + half];
                        v[j] = keep + __shfl_xor_sync(0xffffffffu, give, o);
                    }
                }
                v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
                v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
                const int at = warp + (i + a) * 8;
                if ((lane & 3) == 0) sc[head][at] = at < count && (!mask || mask[(first + at) / pool]) ? v[0] : -3.0e38f;
            }
        }
    }
    __syncthreads();
    {                                                  // a warp per head
        constexpr int EACH = kHyPart / 32;
        float s[EACH], best = -3.0e38f, sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < EACH; ++k) { s[k] = sc[warp][lane + 32 * k]; best = fmaxf(best, s[k]); }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
        #pragma unroll
        for (int k = 0; k < EACH; ++k) {
            s[k] = s[k] > -3.0e38f ? expf(s[k] - best) : 0.0f;
            sc[warp][lane + 32 * k] = s[k];
            sum += s[k];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) { part_max[2 * (slot + warp)] = best; part_max[2 * (slot + warp) + 1] = sum; }
    }
    __syncthreads();
    float acc[8][8] = {};
    for (int i = 0; i < STEPS; i += AHEAD) {
        int4 raw[AHEAD];
        read(vc, i, raw);
        #pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            float v[8];
            widen(raw[a], v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = sc[j][warp + (i + a) * 8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[j][e] += w * v[e];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 8; ++e) { red[warp][0][lane * 8 + e] = acc[j][e]; red[warp][1][lane * 8 + e] = acc[j + 1][e]; }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += red[w][b][id];
            part[(slot + j + b) * D + id] = sum;
        }
    }
}
__global__ void hy_join_kernel(const float* __restrict__ part, const float* __restrict__ part_max, const float* __restrict__ qg,
                               float* __restrict__ out, int d, const uint32_t* at_pos) {
    const int e = (int) threadIdx.x, parts = (int) (*at_pos / kHyPart) + 1;
    const size_t h = blockIdx.x, heads = gridDim.x;
    if (e >= d) return;
    float best = -3.0e38f, acc = 0.0f, sum = 0.0f;
    for (int p = 0; p < parts; ++p) best = fmaxf(best, part_max[2 * (p * heads + h)]);
    for (int p = 0; p < parts; ++p) {
        const size_t slot = p * heads + h;
        const float w = expf(part_max[2 * slot] - best);
        acc += w * part[slot * d + e];
        sum += w * part_max[2 * slot + 1];
    }
    out[h * d + e] = acc / sum * (qg ? hy_sigmoid(qg[h * d * 2 + d + e]) : 1.0f);
}

__global__ void hy_gate_kernel(float* __restrict__ out, const float* __restrict__ qg, int d, int cells) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cells; i += gridDim.x * blockDim.x)
        out[i] *= hy_sigmoid(qg[(size_t) (i / d) * d * 2 + d + i % d]);
}
// y [n][cols] += bias
__global__ void hy_bias_kernel(float* __restrict__ y, const float* __restrict__ bias, uint32_t cols, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) y[i] += bias[i % cols];
}
__global__ void hy_silu_mul_kernel(float* __restrict__ up, const float* __restrict__ gate, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) up[i] *= hy_silu(gate[i]);
}
__global__ void hy_add_kernel(float* __restrict__ x, const float* __restrict__ y, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) x[i] += y[i];
}

// The last matrix in two steps, when only the largest logits matter. Step one reads the top two bits of every weight and
// bounds each logit: what the other four bits add is a sum of many small terms, whose spread is computed row by row.
// Step two runs the exact product on the rows whose upper bound reaches the k-th best lower bound. Everything else
// is out by more than kHySigmas standard deviations.
constexpr float kHySigmas = 7.0f;
constexpr uint32_t kHyCandidates = 16384;
constexpr int kHyBins = 256;            // of 1/8 of a logit
constexpr uint32_t kHyBest = 1024;      // candidates of a token whose logits are already computed

__global__ void hy_head_split_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ bits, uint8_t* __restrict__ scales,
                                     __half* __restrict__ d, size_t blocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const uint8_t* in = w + b * 210;
    for (int i = 0; i < 64; ++i) bits[b * 64 + i] = in[128 + i];
    for (int i = 0; i < 16; ++i) scales[b * 16 + i] = in[192 + i];
    d[b] = *reinterpret_cast<const __half*>(in + 208);
}

__global__ void hy_head_guess_kernel(const uint8_t* __restrict__ bits, const int8_t* __restrict__ scales, const __half* __restrict__ d,
                                     const int8_t* __restrict__ xq, const float* __restrict__ xs, uint32_t n_super, uint32_t rows,
                                     float* __restrict__ low, float* __restrict__ high) {
    constexpr int R = 4;
    const uint32_t row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    if (row0 >= rows) return;
    float acc[R] = {}, var[R] = {};
    for (uint32_t b = lane; b < n_super * 8; b += 32) {
        const uint32_t sup = b >> 3, half = (b & 7) >> 2, g = b & 3;
        const int4* a4 = reinterpret_cast<const int4*>(xq + b * 32);
        const int4 a0 = a4[0], a1 = a4[1];
        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        int sum[2] = {}, energy[2] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum[k >> 2] = desireeia_dp4a(0x01010101, a[k], sum[k >> 2]);
            energy[k >> 2] = desireeia_dp4a(a[k], a[k], energy[k >> 2]);
        }
        #pragma unroll
        for (int q = 0; q < R; ++q) {
            const uint32_t row = min(row0 + q, rows - 1);
            const size_t at = (size_t) row * n_super + sup;
            const int4* h4 = reinterpret_cast<const int4*>(bits + at * 64 + half * 32);
            const int4 h0 = h4[0], h1 = h4[1];
            const int hs[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            int dot[2] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot[k >> 2] = desireeia_dp4a((hs[k] >> (2 * g)) & 0x03030303, a[k], dot[k >> 2]);
            const char2 sc = *reinterpret_cast<const char2*>(scales + at * 16 + half * 8 + g * 2);
            const float m = xs[b] * __half2float(d[at]), s0 = m * (float) sc.x, s1 = m * (float) sc.y;
            // weight = 16 high + low - 32, low taken as its mean 7.5 (variance 21.25)
            acc[q] += s0 * (16.0f * (float) dot[0] - 24.5f * (float) sum[0]) + s1 * (16.0f * (float) dot[1] - 24.5f * (float) sum[1]);
            var[q] += s0 * s0 * (float) energy[0] + s1 * s1 * (float) energy[1];
        }
    }
    #pragma unroll
    for (int q = 0; q < R; ++q) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc[q] += __shfl_xor_sync(0xffffffffu, acc[q], o);
            var[q] += __shfl_xor_sync(0xffffffffu, var[q], o);
        }
        if (lane == 0 && row0 + q < rows) {
            const float spread = kHySigmas * sqrtf(21.25f * var[q]);
            low[row0 + q] = acc[q] - spread;
            high[row0 + q] = acc[q] + spread;
        }
    }
}

// The same bounds for T tokens: the bits, which are nearly all there is to read, are read once.
template <int T>
__global__ void hy_head_guess_few_kernel(const uint8_t* __restrict__ bits, const int8_t* __restrict__ scales, const __half* __restrict__ d,
                                         const int8_t* __restrict__ xq, const float* __restrict__ xs, uint32_t n_super, uint32_t rows,
                                         float* __restrict__ low, float* __restrict__ high) {
    constexpr int R = 4;
    const uint32_t row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    if (row0 >= rows) return;
    float acc[T][R] = {}, var[T][R] = {};
    for (uint32_t b = lane; b < n_super * 8; b += 32) {
        const uint32_t sup = b >> 3, half = (b & 7) >> 2, g = b & 3;
        int a[T][8], sum[T][2] = {}, energy[T][2] = {};
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4* a4 = reinterpret_cast<const int4*>(xq + ((size_t) t * n_super * 8 + b) * 32);
            const int4 a0 = a4[0], a1 = a4[1];
            a[t][0] = a0.x; a[t][1] = a0.y; a[t][2] = a0.z; a[t][3] = a0.w;
            a[t][4] = a1.x; a[t][5] = a1.y; a[t][6] = a1.z; a[t][7] = a1.w;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum[t][k >> 2] = desireeia_dp4a(0x01010101, a[t][k], sum[t][k >> 2]);
                energy[t][k >> 2] = desireeia_dp4a(a[t][k], a[t][k], energy[t][k >> 2]);
            }
        }
        #pragma unroll
        for (int q = 0; q < R; ++q) {
            const uint32_t row = min(row0 + q, rows - 1);
            const size_t at = (size_t) row * n_super + sup;
            const int4* h4 = reinterpret_cast<const int4*>(bits + at * 64 + half * 32);
            const int4 h0 = h4[0], h1 = h4[1];
            const int hs[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            const char2 sc = *reinterpret_cast<const char2*>(scales + at * 16 + half * 8 + g * 2);
            const float scale = __half2float(d[at]);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int dot[2] = {};
                #pragma unroll
                for (int k = 0; k < 8; ++k) dot[k >> 2] = desireeia_dp4a((hs[k] >> (2 * g)) & 0x03030303, a[t][k], dot[k >> 2]);
                const float m = xs[t * n_super * 8 + b] * scale, s0 = m * (float) sc.x, s1 = m * (float) sc.y;
                acc[t][q] += s0 * (16.0f * (float) dot[0] - 24.5f * (float) sum[t][0]) + s1 * (16.0f * (float) dot[1] - 24.5f * (float) sum[t][1]);
                var[t][q] += s0 * s0 * (float) energy[t][0] + s1 * s1 * (float) energy[t][1];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int q = 0; q < R; ++q) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc[t][q] += __shfl_xor_sync(0xffffffffu, acc[t][q], o);
                var[t][q] += __shfl_xor_sync(0xffffffffu, var[t][q], o);
            }
            if (lane == 0 && row0 + q < rows) {
                const float spread = kHySigmas * sqrtf(21.25f * var[t][q]);
                low[(size_t) t * rows + row0 + q] = acc[t][q] - spread;
                high[(size_t) t * rows + row0 + q] = acc[t][q] + spread;
            }
        }
}

// work: [0] candidates found, [1..kHyBins] histogram of the lower bounds below the best one. tops: [grid] and the bar.
// This and the next four: grid.y = tokens, each with its own row of scores, tops, work and ids.
__global__ void hy_head_top_kernel(const float* __restrict__ low, uint32_t rows, float* __restrict__ tops) {
    low += (size_t) blockIdx.y * rows;
    tops += blockIdx.y * 257;
    float best = -3.0e38f;
    __shared__ float sh[8];
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < rows; i += gridDim.x * 256) best = fmaxf(best, low[i]);
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 8; ++i) best = fmaxf(best, sh[i]);
    tops[1 + blockIdx.x] = best;
}
__global__ void hy_head_clear_kernel(float* tops, int blocks, uint32_t* work) {
    tops += blockIdx.y * 257;
    work += blockIdx.y * (kHyBins + 1);
    __shared__ float sh[256];
    sh[threadIdx.x] = (int) threadIdx.x < blocks ? tops[1 + threadIdx.x] : -3.0e38f;
    work[1 + threadIdx.x] = 0;
    __syncthreads();
    if (threadIdx.x) return;
    float best = sh[0];
    for (int i = 1; i < blocks; ++i) best = fmaxf(best, sh[i]);
    tops[0] = best;
    work[0] = 0;
}
__global__ void hy_head_count_kernel(const float* __restrict__ low, uint32_t rows, const float* __restrict__ tops, uint32_t* work) {
    low += (size_t) blockIdx.y * rows;
    work += blockIdx.y * (kHyBins + 1);
    const float best = tops[blockIdx.y * 257];
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < rows; i += gridDim.x * 256) {
        const float gap = (best - low[i]) * 8.0f;
        if (gap < (float) kHyBins) atomicAdd(&work[1 + (int) gap], 1u);
    }
}
__global__ void hy_head_bar_kernel(float* tops, const uint32_t* work, const uint32_t* wanted) {
    tops += blockIdx.y * 257;
    work += blockIdx.y * (kHyBins + 1);
    __shared__ uint32_t sh[256];
    sh[threadIdx.x] = work[1 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x) return;
    uint32_t seen = 0;
    int b = 0;
    while (b < kHyBins && (seen += sh[b]) < *wanted) ++b;
    tops[0] = b < kHyBins ? tops[0] - (float) (b + 1) / 8.0f : -3.0e38f;
}
__global__ void hy_head_pick_kernel(const float* __restrict__ high, uint32_t rows, const float* __restrict__ tops, uint32_t* work,
                                    uint32_t* __restrict__ ids, uint32_t room, float* __restrict__ values) {
    high += (size_t) blockIdx.y * rows;
    work += blockIdx.y * (kHyBins + 1);
    ids += blockIdx.y * room;
    const float bar = tops[blockIdx.y * 257];
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < rows; i += gridDim.x * 256) {
        if (high[i] < bar) continue;
        const uint32_t at = atomicAdd(&work[0], 1u);
        if (at >= room) continue;
        ids[at] = i;
        if (values) values[blockIdx.y * room + at] = high[i];
    }
}
__global__ void hy_head_exact_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                     uint32_t n_super, const uint32_t* __restrict__ work, const uint32_t* __restrict__ ids,
                                     float* __restrict__ values) {
    const uint32_t at = blockIdx.x * blockDim.y + threadIdx.y;
    if (at >= min(work[0], kHyCandidates)) return;
    q6k_row_group(w + (size_t) ids[at] * n_super * 210, xq, xs, n_super, 1, values + at, nullptr, 0);
}

// grid.y = tokens, `room` candidates each.
__global__ void hy_head_exact_few_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                         uint32_t n_super, const uint32_t* __restrict__ work, const uint32_t* __restrict__ ids,
                                         float* __restrict__ values, uint32_t room) {
    const uint32_t at = blockIdx.x * blockDim.y + threadIdx.y, t = blockIdx.y;
    if (at >= min(work[t * (kHyBins + 1)], room)) return;
    q6k_row_group(w + (size_t) ids[t * room + at] * n_super * 210, xq + (size_t) t * n_super * 256, xs + (size_t) t * n_super * 8, n_super, 1,
                  values + (size_t) t * room + at, nullptr, 0);
}

// Two matrices the file joined, side by side in every row of `in`.
__global__ void hy_split_kernel(const float* __restrict__ in, float* __restrict__ a, float* __restrict__ b, uint32_t na, uint32_t nb, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const size_t t = i / (na + nb), j = i % (na + nb);
    if (j < na) a[t * na + j] = in[i];
    else b[t * nb + j - na] = in[i];
}
// Float matrices are small: one block per output.
__global__ void hy_float_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, uint32_t rows, uint32_t cols) {
    __shared__ float sh[32];
    const float *wr = w + (size_t) blockIdx.x * cols, *xt = x + (size_t) blockIdx.y * cols;
    float v = 0.0f;
    for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) v += wr[i] * xt[i];
    v = g4_block_sum(v, sh);
    if (threadIdx.x == 0) y[(size_t) blockIdx.y * rows + blockIdx.x] = v;
}

inline unsigned hy_grid(size_t cells) { return (unsigned) ((cells + 255) / 256); }

struct HyDevMix { HyMix m; float* norm = nullptr; };
struct HyDevLayer {
    HyLayer m;
    HyDevMix attn_mix, ffn_mix;
    float *index_q_norm = nullptr, *index_k_norm = nullptr, *ngram_norm_key = nullptr, *ngram_norm_query = nullptr,
          *ngram_norm_conv = nullptr, *ngram_conv = nullptr;
    float *index_raw = nullptr, *index_pooled = nullptr;    // grow with the cache
    size_t ngram_at = 0;                              // offset in the state arena
    float *attn_norm = nullptr, *ffn_norm = nullptr, *conv = nullptr, *dt = nullptr, *a = nullptr, *ssm_norm = nullptr,
          *q_norm = nullptr, *k_norm = nullptr, *q_bias = nullptr, *k_bias = nullptr, *v_bias = nullptr, *router_bias = nullptr;
    size_t past_at = 0, state_at = 0;                 // offsets in the state arena
    __half *kc = nullptr, *vc = nullptr;
};

} // namespace

struct HyDev {
    HyConfig c;
    std::vector<HyDevLayer> layers;
    std::vector<void*> owned;
    HyMat head;
    float *out_norm = nullptr, *freq = nullptr;
    float* arena = nullptr;                           // recurrent state of every layer
    size_t arena_floats = 0;
    std::vector<float*> saved;                        // copies of the arena by slot, in pinned memory: the device has better uses for its own
    float* spare = nullptr;                           // one on the device: the state before a guess, or on its way to a slot
    size_t kv_cap = 0;
    // activations of a block
    size_t cap = 0;
    float *x = nullptr, *h = nullptr, *y = nullptr, *w1 = nullptr, *w2 = nullptr, *w3 = nullptr, *w4 = nullptr, *w5 = nullptr,
          *logits = nullptr, *part = nullptr, *part_max = nullptr;
    uint32_t* at_pos = nullptr;                       // position of the token being decoded
    cudaGraphExec_t one[2] = {};                      // the whole pass for one token, recorded once; [1] with the short head
    // short head (see hy_head_guess_kernel)
    uint8_t *head_bits = nullptr, *head_scales = nullptr;
    __half* head_d = nullptr;
    float *low = nullptr, *high = nullptr, *tops = nullptr, *values = nullptr;
    uint32_t *work = nullptr, *ids = nullptr;
    std::vector<uint32_t> host_ids;
    std::vector<float> host_values;
    bool state_inside = false;
    // Where to copy the recurrent state on the way through a block: after its first `cut` tokens, into `copy`.
    size_t cut = 0;
    float* copy = nullptr;
    // A block of guessed tokens notes, for every layer, what its recurrent state was updated with. When only the first few
    // guesses hold, the state from before the block is brought forward again with those: no pass through the layers, and
    // one copy of the state instead of one per token.
    float* notes = nullptr;
    bool noting = false;
    float* logits_few = nullptr;                      // [kHyGuess][n_vocab]
    // The largest of logits_few, when they are all the sampler needs: tops, then what goes to the host in one copy.
    static constexpr size_t kBestTops = kHyGuess * 257, kBestCells = kHyGuess * (kHyBins + 1 + 2 * (size_t) kHyBest);
    uint32_t *best = nullptr, *best_host = nullptr;
    uint32_t best_wanted = 0;                         // of each token of the next block; 0: all the logits
    size_t note_cells() const { return (size_t) kHyGuess * std::max<size_t>(2 * channels() + 2 * c.v_heads, (size_t) c.streams * c.n_embd); }
    float* note(size_t il, int part) const {          // 0: before the convolution, 1: after it, 2: alpha, 3: beta
        const size_t ch = channels(), at[4] = {0, ch, 2 * ch, 2 * ch + c.v_heads};
        return notes + il * note_cells() + kHyGuess * at[part];
    }
    void take_note(const HyDevLayer& l, int part, const float* from, size_t cells, cudaStream_t s) {
        if (noting) cudaMemcpyAsync(note((size_t) (&l - layers.data()), part), from, cells * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }
    bool open_notes() { return notes || claim_memory(&notes, (layers.size() + 1) * note_cells() * sizeof(float)); }
    // `arena` holds the state from before the block again: the first n tokens of the block go into it.
    virtual bool replay(size_t n, cudaStream_t s) {
        const size_t ch = channels();
        const int st = (int) c.state_size;
        for (size_t il = 0; il < layers.size(); ++il) {
            HyDevLayer& l = layers[il];
            if (!l.m.recurrent) continue;
            hy_conv_past_kernel<<<hy_grid(ch), 256, 0, s>>>(note(il, 0), arena + l.past_at, (uint32_t) ch, c.conv_kernel, (uint32_t) n);
            // The outputs are not needed: they go where the activations of a block do.
            auto run = [&](auto kern, int T) {
                kern<<<c.v_heads, st, hy_state_smem(T, st, false), s>>>(note(il, 1), note(il, 2), note(il, 3), l.dt, l.a, w2, l.ssm_norm,
                                                                        arena + l.state_at, w1, (uint32_t) ch, c.v_heads, c.k_heads,
                                                                        (uint32_t) n, c.eps, c.streams > 0);
            };
            if (n <= 4) run(hy_state_kernel<4, false>, 4);
            else run(hy_state_kernel<kHyTok, false>, kHyTok);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    int8_t* xq = nullptr;
    float* xs = nullptr;
    int32_t* xsum = nullptr;
    size_t max_cols = 0;
    bool quantized = false;                           // xq holds the current input
    bool converted = false;                           // so does the tensor-core input

    // Frees something that is only there for speed. False when nothing is left.
    virtual bool give_memory() { return false; }
    template <typename T>
    bool claim_memory(T** p, size_t bytes) {
        while (cudaMalloc((void**) p, bytes) != cudaSuccess) {
            *p = nullptr;
            cudaGetLastError();
            if (!give_memory()) return false;
        }
        return true;
    }

    virtual void drop_graph() { for (auto& g : one) { if (g) cudaGraphExecDestroy(g); g = nullptr; } }
    void free_block() {
        drop_graph();
        for (float** p : {&x, &h, &y, &w1, &w2, &w3, &w4, &w5, &xs}) { if (*p) cudaFree(*p); *p = nullptr; }
        if (xq) cudaFree(xq);
        if (xsum) cudaFree(xsum);
        xq = nullptr; xsum = nullptr; cap = 0;
    }
    virtual ~HyDev() {
        slot_use(0);
        cudaDeviceSynchronize();
        free_block();
        for (void* p : owned) cudaFree(p);
        for (float* p : saved) if (p) cudaFreeHost(p);
        if (spare) cudaFree(spare);
        if (few_found) cudaFree(few_found);
        if (few_host) cudaFreeHost(few_host);
        for (HyDevLayer& l : layers) for (void* p : {(void*) l.kc, (void*) l.vc, (void*) l.index_raw, (void*) l.index_pooled}) if (p) cudaFree(p);
        if (arena) cudaFree(arena);
        if (notes) cudaFree(notes);
        if (logits_few) cudaFree(logits_few);
        if (best) cudaFree(best);
        if (best_host) cudaFreeHost(best_host);
        if (logits) cudaFree(logits);
        for (float* p : {part, part_max}) if (p) cudaFree(p);
        if (at_pos) cudaFree(at_pos);
    }
    size_t channels() const { return (size_t) c.state_size * c.k_heads * 2 + c.inner; }

    // positions attention may read: one byte per block of c.pool positions, a row of mask_stride per token. null: all.
    const uint8_t* mask = nullptr;
    uint32_t mask_stride = 0;

    virtual bool reserve(size_t n) {
        n = (n + 127) / 128 * 128;                    // the products write whole tiles
        if (n <= cap) return true;
        free_block();
        const size_t flat = (size_t) c.streams * c.n_embd;
        size_t wide = std::max({(size_t) c.n_ff, channels() + (c.streams ? c.inner : 0), (size_t) c.n_head * c.head_dim * 2, flat,
                                      (size_t) c.n_expert});
        // Every (token, expert) pair of a block has a row of its own in w1 and w2, and half of them in w3 and in w4.
        const size_t pairs = c.plain ? ((size_t) c.n_used * std::max(c.n_ff_expert, (c.n_embd + 1) / 2) + (slim ? 1 : 0)) / (slim ? 2 : 1) : 0;
        wide = std::max(wide, pairs);
        max_cols = std::max({(size_t) c.n_ff, (size_t) c.n_ff_expert * (c.plain ? 1 : 0), (size_t) c.inner, (size_t) c.n_head * c.head_dim, (size_t) c.n_embd, flat, (size_t) c.mix_rank});
        auto al = [&](float** p, size_t cells) { return cudaMalloc(p, cells * sizeof(float)) == cudaSuccess; };
        const bool ok = al(&x, n * c.n_embd) && al(&h, n * c.n_embd) && al(&y, n * c.n_embd) && al(&w1, n * wide) &&
                        al(&w2, n * wide) && al(&w3, n * wide) && al(&w4, n * wide) && al(&w5, n * wide) &&
                        al(&xs, n * (max_cols / 32)) && cudaMalloc(&xq, n * max_cols) == cudaSuccess &&
                        cudaMalloc(&xsum, n * (max_cols / 32) * sizeof(int32_t)) == cudaSuccess;
        if (!ok) { free_block(); return false; }
        cap = n;
        wide_cells = n * wide;
        return true;
    }
    size_t wide_cells = 0;                            // floats in each of w1 to w5
    bool slim = false;                                // the products of the experts are all FP16: half the room

    bool reserve_kv(size_t positions, size_t used, cudaStream_t s) {
        if (positions <= kv_cap) return true;
        const size_t want = std::max<size_t>({positions, kv_cap * 2, 1024}), row = (size_t) c.n_head_kv * c.head_dim;
        for (HyDevLayer& l : layers) {
            if (l.m.recurrent) continue;
            for (__half** p : {&l.kc, &l.vc}) {
                __half* bigger = nullptr;
                if (!claim_memory(&bigger, want * row * sizeof(__half))) return false;
                if (*p && used) cudaMemcpyAsync(bigger, *p, used * row * sizeof(__half), cudaMemcpyDeviceToDevice, s);
                cudaStreamSynchronize(s);
                if (*p) cudaFree(*p);
                *p = bigger;
            }
            if (!l.m.index_k_norm) continue;
            for (float** p : {&l.index_raw, &l.index_pooled}) {
                const size_t each = p == &l.index_raw ? 1 : c.pool;
                float* bigger = nullptr;
                if (!claim_memory(&bigger, (want / each + 1) * c.idx_dim * sizeof(float))) return false;
                if (*p && used) cudaMemcpyAsync(bigger, *p, used / each * c.idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, s);
                cudaStreamSynchronize(s);
                if (*p) cudaFree(*p);
                *p = bigger;
            }
        }
        kv_cap = want;
        drop_graph();
        for (float** p : {&part, &part_max}) { if (*p) cudaFree(*p); *p = nullptr; }
        const size_t cells = (size_t) c.n_head * (want / kHyPart + 1);
        return claim_memory(&part, cells * c.head_dim * sizeof(float)) && claim_memory(&part_max, cells * 2 * sizeof(float));
    }

    bool feed_only = false;                          // h was not written: its FP16 form in g_tc is all there is
    void input() { quantized = converted = false; }   // the next product reads a new activation

    // The product of a few tokens, already in xq, reading the weights once for several of them. False: one by one.
    virtual bool mm_few(const HyMat&, size_t, float*, cudaStream_t) { return false; }
    // y [n][rows] = in [n][cols] x m
    // Tokens in a block from which the tensor cores pay for preparing the weights.
    static constexpr size_t kFew = kHyGuess + 1;
    bool mm(const HyMat& m, const float* in, size_t n, float* out, cudaStream_t s) {
        if (n >= kFew && tc_supported(m.format, m.cols, m.rows) &&
            tc_prepare(kTcBatchSlot, m.format, m.w, m.scale, m.rows, m.cols, s) &&
            tc_gemm(kTcBatchSlot, in, m.cols, m.rows, (uint32_t) n, out, converted, s)) {
            converted = true;
            return true;
        }
        if (feed_only && in == h) return false;
        if (m.format == DESIREEIA_CUDA_FMT_F32) {
            hy_float_kernel<<<dim3(m.rows, (unsigned) n), 256, 0, s>>>(static_cast<const float*>(m.w), in, out, m.rows, m.cols);
            return true;
        }
        const size_t nb = m.cols / 32;
        if (!quantized) {
            quantize_q8_0_kernel<<<(unsigned) (n * nb), 32, 0, s>>>(in, n * m.cols, xq, xs, xsum);
            quantized = true;
        }
        if (m.format == 0 && n > 1) {
            const dim3 grid((unsigned) ((m.rows + kMatmulQ80Warps - 1) / kMatmulQ80Warps), (unsigned) ((n + 7) / 8));
            matmul_q8_0_batch_kernel<kMatmulQ80Warps, 8><<<grid, dim3(DESIREEIA_CUDA_WARP, kMatmulQ80Warps), 0, s>>>(
                static_cast<const int8_t*>(m.w), static_cast<const __half*>(m.scale), xq, xs, nb, m.rows, (uint32_t) n, out);
            return true;
        }
        // The weights are read once for up to eight tokens (Q4_K) or twelve (Q6_K).
        if (n > 1 && m.cols % 256 == 0 && (m.format == DESIREEIA_CUDA_FMT_Q4_K || m.format == DESIREEIA_CUDA_FMT_Q6_K)) {
            const dim3 grid((unsigned) ((m.rows + kMatmulQ80Warps - 1) / kMatmulQ80Warps), (unsigned) ((n + 7) / 8)), block(DESIREEIA_CUDA_WARP, kMatmulQ80Warps);
            const uint8_t* w = static_cast<const uint8_t*>(m.w);
            if (m.format == DESIREEIA_CUDA_FMT_Q4_K)
                matmul_q4_k_batch_kernel<kMatmulQ80Warps, 8><<<grid, block, 0, s>>>(w, xq, xs, xsum, m.cols / 256, m.rows, (uint32_t) n, out);
            else
                launch_matmul_q6_k_batch(w, xq, xs, m.cols, m.rows, (uint32_t) n, out, s);
            return true;
        }
        if (n > 1 && n <= kHyGuess && mm_few(m, n, out, s)) return true;
        for (size_t t = 0; t < n; ++t) {
            if (m.format == 0) {
                launch_matmul_q8_0(static_cast<const int8_t*>(m.w), static_cast<const __half*>(m.scale), xq + t * m.cols,
                                   xs + t * nb, nb, m.rows, out + t * m.rows, s);
            } else {
                launch_matmul_kquant(m.format, static_cast<const uint8_t*>(m.w), xq + t * m.cols, xs + t * nb, xsum + t * nb,
                                     m.cols, m.rows, out + t * m.rows, nullptr, s);
            }
        }
        return true;
    }

    // Products of the same input; one token at a time they share a launch when their formats allow it.
    bool mm_group(const HyMat* const* ms, float* const* outs, int count, size_t n, cudaStream_t s) {
        KQuantGroupDesc g{};
        bool same = n == 1 && count <= 4;
        for (int i = 0; i < count && same; ++i) {
            g.w[i] = static_cast<const uint8_t*>(ms[i]->w);
            g.y[i] = outs[i];
            g.rows[i] = ms[i]->rows;
            g.fmt[i] = ms[i]->format;
            same = ms[i]->cols % 256 == 0 && ms[i]->format != DESIREEIA_CUDA_FMT_F32;
        }
        g.n = count;
        if (same) {
        // group
            if (!quantized) {
                quantize_q8_0_kernel<<<ms[0]->cols / 32, 32, 0, s>>>(h, ms[0]->cols, xq, xs, xsum);
                quantized = true;
            }
            if (launch_matmul_kquant_mixed_group(g, xq, xs, xsum, ms[0]->cols, s)) return true;
        }
        for (int i = 0; i < count; ++i) if (!mm(*ms[i], h, n, outs[i], s)) return false;
        return true;
    }

    bool recurrent(HyDevLayer& l, size_t n, cudaStream_t s) {
        const size_t ch = channels();
        if (l.m.joined) {
            const size_t gates = n * c.v_heads * 2;
            if (!mm(l.m.qkv, h, n, w3, s) || !mm(l.m.beta, h, n, y, s)) return false;
            hy_split_kernel<<<hy_grid(n * (ch + c.inner)), 256, 0, s>>>(w3, w1, w2, (uint32_t) ch, c.inner, n * (ch + c.inner));
            hy_split_kernel<<<hy_grid(gates), 256, 0, s>>>(y, w4, w5, c.v_heads, c.v_heads, gates);
        } else {
            const HyMat* const ms[2] = {&l.m.qkv, &l.m.z};
            float* const outs[2] = {w1, w2};
            if (!mm_group(ms, outs, 2, n, s) || !mm(l.m.beta, h, n, w4, s) || !mm(l.m.alpha, h, n, w5, s)) return false;
        }
        float* past = arena + l.past_at;
        take_note(l, 0, w1, n * ch, s);
        // conv
        hy_conv_kernel<<<hy_grid(n * ch), 256, 0, s>>>(w1, past, l.conv, w3, (uint32_t) ch, c.conv_kernel, (uint32_t) n);
        if (copy) {
            cudaMemcpyAsync(copy + l.past_at, past, ch * (c.conv_kernel - 1) * sizeof(float), cudaMemcpyDeviceToDevice, s);
            hy_conv_past_kernel<<<hy_grid(ch), 256, 0, s>>>(w1, copy + l.past_at, (uint32_t) ch, c.conv_kernel, (uint32_t) cut);
        }
        hy_conv_past_kernel<<<hy_grid(ch), 256, 0, s>>>(w1, past, (uint32_t) ch, c.conv_kernel, (uint32_t) n);
        take_note(l, 1, w3, n * ch, s);
        take_note(l, 2, w5, n * c.v_heads, s);
        take_note(l, 3, w4, n * c.v_heads, s);
        // state
        const int st = (int) c.state_size;
        float* state = arena + l.state_at;
        auto tokens = [&](size_t from, size_t count) {
            auto run = [&](auto kern, int T, bool inside) {
                kern<<<c.v_heads, st, hy_state_smem(T, st, inside), s>>>(
                    w3 + from * ch, w5 + from * c.v_heads, w4 + from * c.v_heads, l.dt, l.a, w2 + from * c.inner, l.ssm_norm, state,
                    w1 + from * c.inner, (uint32_t) ch, c.v_heads, c.k_heads, (uint32_t) count, c.eps, c.streams > 0);
            };
            if (count <= 4) run(hy_state_kernel<4, false>, 4, false);
            else if (state_inside && count > kHyTok) run(hy_state_kernel<kHyTok, true>, kHyTok, true);
            else run(hy_state_kernel<kHyTok, false>, kHyTok, false);
        };
        if (copy) {
            tokens(0, cut);
            cudaMemcpyAsync(copy + l.state_at, state, (size_t) c.v_heads * st * st * sizeof(float), cudaMemcpyDeviceToDevice, s);
            tokens(cut, n - cut);
        } else {
            tokens(0, n);
        }
        // state end
        input();
        return mm(l.m.out, w1, n, y, s);
    }

    // The tensor-core attention of the dense models. It works in powers of two, hence the factor.
    bool attention_tc(HyDevLayer& l, size_t n, size_t past, cudaStream_t s) {
        static const bool on = std::getenv("DESIREEIA_CUDA_NO_TENSOR_CORES") == nullptr && cuda_sm_major() >= 8;
        const uint32_t hpk = c.n_head / c.n_head_kv, q_dim = c.n_head * c.head_dim;
        if (!on) return false;
        auto run = [&](auto launch) {
            return launch(w4, l.kc, l.vc, w5, hpk, c.n_head_kv, q_dim, (uint32_t) past, (uint32_t) n, 0u, 1.4426950408889634f, s, nullptr);
        };
        if (c.head_dim == 64) return run(attention_prefill_fa16_launch<64>);
        if (c.head_dim == 128) return run(attention_prefill_fa16_launch<128>);
        if (c.head_dim == 256) return run(attention_prefill_fa16_launch<256>);
        return false;
    }

    uint32_t* few_at = nullptr;                       // the position of each token of a short block
    bool open_few_at() {
        if (few_at) return true;
        if (!claim_memory(&few_at, kHyGuess * sizeof(uint32_t))) return false;
        owned.push_back(few_at);
        return true;
    }
    bool attention(HyDevLayer& l, size_t n, size_t past, cudaStream_t s) {
        const int d = (int) c.head_dim, half = (int) c.n_rot / 2;
        const HyMat* const ms[3] = {&l.m.q, &l.m.k, &l.m.v};
        float* const outs[3] = {w1, w2, w3};
        if (!mm_group(ms, outs, 3, n, s)) return false;
        const uint32_t q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;
        for (const auto& b : {std::make_tuple(l.q_bias, w1, q_dim), std::make_tuple(l.k_bias, w2, kv_dim), std::make_tuple(l.v_bias, w3, kv_dim)})
            if (std::get<0>(b)) hy_bias_kernel<<<hy_grid(n * std::get<2>(b)), 256, 0, s>>>(std::get<1>(b), std::get<0>(b), std::get<2>(b), n * std::get<2>(b));
        const float *q = w1, *k = w2, *gate = c.plain ? nullptr : w1;
        bool joined = false;
        if (c.full_norm && n == 1 && std::max(q_dim, kv_dim) <= (uint32_t) (kDecNormThreads * kDecNormMaxV)) {
            hy_two_norms_kernel<<<2, kDecNormThreads, 0, s>>>(w1, l.q_norm, q_dim, w2, l.k_norm, kv_dim, c.eps);
        } else if (c.full_norm && c.plain && std::max(q_dim, kv_dim) <= 8192) {
            joined = true;
        } else if (c.full_norm) {
            rms_norm_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(w1, l.q_norm, w5, q_dim, c.eps);
            rms_norm_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(w2, l.k_norm, w1, kv_dim, c.eps);
            q = w5; k = w1;
        }
        const float *q_norm = c.full_norm ? nullptr : l.q_norm, *k_norm = c.full_norm ? nullptr : l.k_norm;
        // attn
        if (joined) {
            hy_wide_norm_kernel<<<dim3((unsigned) n, 2), 256, (std::max(q_dim, kv_dim) + 256) * sizeof(float), s>>>(
                w1, w2, w3, l.q_norm, l.k_norm, freq, w4, l.kc, l.vc, d, half, (uint32_t) past, q_dim, kv_dim, c.eps);
        } else {
        hy_query_kernel<<<(unsigned) (n * c.n_head), 128, 0, s>>>(q, q_norm, freq, w4, d, half, (uint32_t) past, c.n_head, c.eps, n == 1 ? at_pos : nullptr, c.plain ? 1 : 2);
        hy_store_kernel<<<(unsigned) (n * c.n_head_kv), 128, 0, s>>>(k, w3, k_norm, freq, l.kc, l.vc, d, half, (uint32_t) past,
                                                                     c.n_head_kv, c.eps, n == 1 ? at_pos : nullptr);
        }
        if (n == 1) {
            const dim3 parts(c.n_head, (unsigned) ((kv_cap + kHyPart - 1) / kHyPart));
            const uint32_t group = c.n_head / c.n_head_kv;
            if (d == 256 && group == 8) hy_part_eight_kernel<<<dim3(c.n_head_kv, parts.y), 256, 0, s>>>(w4, l.kc, l.vc, part, part_max, at_pos, mask, c.pool);
            else if (d == 64) hy_part_wide_kernel<64><<<parts, 256, 0, s>>>(w4, l.kc, l.vc, part, part_max, group, c.n_head_kv, at_pos, mask, c.pool);
            else if (d == 128) hy_part_wide_kernel<128><<<parts, 256, 0, s>>>(w4, l.kc, l.vc, part, part_max, group, c.n_head_kv, at_pos, mask, c.pool);
            else if (d == 256) hy_part_wide_kernel<256><<<parts, 256, 0, s>>>(w4, l.kc, l.vc, part, part_max, group, c.n_head_kv, at_pos, mask, c.pool);
            else hy_part_kernel<<<parts, 256, 0, s>>>(w4, l.kc, l.vc, part, part_max, d, group, c.n_head_kv, at_pos, mask, c.pool);
            hy_join_kernel<<<c.n_head, 256, 0, s>>>(part, part_max, gate, w5, d, at_pos);
        } else if (mask && n <= kHyGuess && (d == 64 || d == 128 || d == 256) && open_few_at()) {
            // One token after the other, each with the whole device: a block per head would read all the positions by itself.
            uint32_t at[kHyGuess];
            for (size_t t = 0; t < n; ++t) at[t] = (uint32_t) (past + t);
            cudaMemcpyAsync(few_at, at, n * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
            const dim3 parts(c.n_head, (unsigned) ((past + n + kHyPart - 1) / kHyPart));
            const uint32_t group = c.n_head / c.n_head_kv;
            for (size_t t = 0; t < n; ++t) {
                const float* const qt = w4 + t * q_dim;
                const uint8_t* const row = mask + t * mask_stride;
                if (d == 256 && group == 8) hy_part_eight_kernel<<<dim3(c.n_head_kv, parts.y), 256, 0, s>>>(qt, l.kc, l.vc, part, part_max, few_at + t, row, c.pool);
                else if (d == 64) hy_part_wide_kernel<64><<<parts, 256, 0, s>>>(qt, l.kc, l.vc, part, part_max, group, c.n_head_kv, few_at + t, row, c.pool);
                else if (d == 128) hy_part_wide_kernel<128><<<parts, 256, 0, s>>>(qt, l.kc, l.vc, part, part_max, group, c.n_head_kv, few_at + t, row, c.pool);
                else hy_part_wide_kernel<256><<<parts, 256, 0, s>>>(qt, l.kc, l.vc, part, part_max, group, c.n_head_kv, few_at + t, row, c.pool);
                hy_join_kernel<<<c.n_head, 256, 0, s>>>(part, part_max, gate ? gate + t * q_dim : nullptr, w5 + t * q_dim, d, few_at + t);
            }
        } else if (!mask && attention_tc(l, n, past, s)) {
            if (gate) hy_gate_kernel<<<hy_grid(n * c.n_head * d), 256, 0, s>>>(w5, w1, d, (int) (n * c.n_head * d));
        } else {
            hy_attn_kernel<<<dim3(c.n_head, (unsigned) ((n + kHyQ - 1) / kHyQ)), 256, hy_attn_smem(d), s>>>(
                w4, l.kc, l.vc, gate, w5, d, c.n_head, c.n_head_kv, (uint32_t) past, (uint32_t) n, mask, mask_stride, c.pool);
        }
        // attn end
        input();
        return mm(l.m.out, w5, n, y, s);
    }

    // Only for heads in Q6_K, and only while memory is plentiful: it duplicates a third of the matrix.
    void prepare_short_head(cudaStream_t s) {
        size_t free_b = 0, total_b = 0;
        const size_t blocks = (size_t) head.rows * (head.cols / 256);
        if (std::getenv("DESIREEIA_CUDA_FULL_HEAD") || head.format != DESIREEIA_CUDA_FMT_Q6_K || head.rows < 32768 ||
            cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < blocks * 82 + ((size_t) 1 << 30)) return;
        auto al = [&](auto** p, size_t bytes) {
            if (cudaMalloc((void**) p, bytes) != cudaSuccess) { *p = nullptr; return false; }
            owned.push_back(*p);
            return true;
        };
        if (!al(&head_scales, blocks * 16) || !al(&head_d, blocks * 2) || !al(&low, head.rows * 4) || !al(&high, head.rows * 4) ||
            !al(&tops, 257 * 4) || !al(&values, kHyCandidates * 4) || !al(&work, (kHyBins + 1) * 4) || !al(&ids, kHyCandidates * 4) ||
            !al(&head_bits, blocks * 64)) {
            head_bits = nullptr;
            cudaGetLastError();
            return;
        }
        hy_head_split_kernel<<<hy_grid(blocks), 256, 0, s>>>(static_cast<const uint8_t*>(head.w), head_bits, head_scales, head_d, blocks);
        host_ids.resize(kHyCandidates);
        host_values.resize(kHyCandidates);
    }

    // The same for a few tokens with outputs in h. What they found goes to few_host: counts, ids, values.
    static constexpr size_t kShortFew = 8;
    static constexpr uint32_t kFewRoom = kHyCandidates;
    static constexpr size_t kFewCells = kShortFew * (kHyBins + 1 + 2 * (size_t) kFewRoom);
    uint32_t *few_found = nullptr, *few_host = nullptr;
    size_t short_done = 0;                            // tokens of the last block that went this way
    bool short_few(size_t n, cudaStream_t s) {
        static const bool off = std::getenv("DESIREEIA_CUDA_FULL_HEAD_FEW") != nullptr;
        if (off || !head_bits || n > kShortFew || !best || !logits_few || (!few_found && !claim_memory(&few_found, kFewCells * 4)) ||
            (!few_host && cudaHostAlloc((void**) &few_host, kFewCells * 4, cudaHostAllocDefault) != cudaSuccess)) { cudaGetLastError(); return false; }
        const uint32_t ns = head.cols / 256, rows = head.rows;
        float *const lows = logits_few, *const highs = logits_few + kShortFew * rows, *const top = reinterpret_cast<float*>(best);
        uint32_t *const count = few_found, *const id = count + kShortFew * (kHyBins + 1);
        float* const value = reinterpret_cast<float*>(id + kShortFew * kFewRoom);
        quantize_q8_0_kernel<<<(unsigned) (n * head.cols / 32), 32, 0, s>>>(h, n * head.cols, xq, xs, xsum);
        input();                                       // whoever comes next makes its own
        for (size_t t = 0; t < n;) {
            const size_t now = std::min<size_t>(4, n - t);
            auto run = [&](auto kern) {
                kern<<<(rows + 31) / 32, 256, 0, s>>>(head_bits, reinterpret_cast<const int8_t*>(head_scales), head_d, xq + t * head.cols,
                                                      xs + t * (head.cols / 32), ns, rows, lows + t * rows, highs + t * rows);
            };
            if (now == 4) run(hy_head_guess_few_kernel<4>);
            else if (now == 3) run(hy_head_guess_few_kernel<3>);
            else if (now == 2) run(hy_head_guess_few_kernel<2>);
            else run(hy_head_guess_few_kernel<1>);
            t += now;
        }
        const dim3 scan(64, (unsigned) n), one_each(1, (unsigned) n);
        cudaMemcpyAsync(at_pos + 1, &best_wanted, sizeof(best_wanted), cudaMemcpyHostToDevice, s);
        hy_head_top_kernel<<<scan, 256, 0, s>>>(lows, rows, top);
        hy_head_clear_kernel<<<one_each, 256, 0, s>>>(top, 64, count);
        hy_head_count_kernel<<<scan, 256, 0, s>>>(lows, rows, top, count);
        hy_head_bar_kernel<<<one_each, 256, 0, s>>>(top, count, at_pos + 1);
        hy_head_pick_kernel<<<scan, 256, 0, s>>>(highs, rows, top, count, id, kFewRoom, nullptr);
        hy_head_exact_few_kernel<<<dim3(kFewRoom / 8, (unsigned) n), dim3(32, 8), 0, s>>>(static_cast<const uint8_t*>(head.w), xq, xs, ns, count, id, value, kFewRoom);
        cudaMemcpyAsync(few_host, count, kShortFew * (kHyBins + 1) * 4, cudaMemcpyDeviceToHost, s);   // the rest when it is known how many
        short_done = n;
        return true;
    }

    void short_head(cudaStream_t s, uint32_t rows = 0) {   // reads xq, the quantized output of the last norm; of the first `rows` tokens, or all
        if (!rows) rows = head.rows;
        const uint32_t ns = head.cols / 256;
        const unsigned scan = 64;
        hy_head_guess_kernel<<<(rows + 31) / 32, 256, 0, s>>>(head_bits, reinterpret_cast<const int8_t*>(head_scales), head_d,
                                                                   xq, xs, ns, rows, low, high);
        hy_head_top_kernel<<<scan, 256, 0, s>>>(low, rows, tops);
        hy_head_clear_kernel<<<1, 256, 0, s>>>(tops, (int) scan, work);
        hy_head_count_kernel<<<scan, 256, 0, s>>>(low, rows, tops, work);
        hy_head_bar_kernel<<<1, 256, 0, s>>>(tops, work, at_pos + 1);
        hy_head_pick_kernel<<<scan, 256, 0, s>>>(high, rows, tops, work, ids, kHyCandidates, nullptr);
        hy_head_exact_kernel<<<kHyCandidates / 8, dim3(32, 8), 0, s>>>(static_cast<const uint8_t*>(head.w), xq, xs, ns, work, ids, values);
    }

    // Whether a block of guessed tokens leaves its logits in logits_few, where best_few() can look for the largest.
    virtual bool few_ready() { return false; }
    void best_few(size_t n, cudaStream_t s, uint32_t rows = 0) {  // of the first `rows` tokens of the vocabulary, or of all
        if (!rows) rows = head.rows;
        const dim3 scan(64, (unsigned) n), one_each(1, (unsigned) n);
        float* const top = reinterpret_cast<float*>(best);
        uint32_t *const count = best + kBestTops, *const id = count + kHyGuess * (kHyBins + 1);
        cudaMemcpyAsync(at_pos + 1, &best_wanted, sizeof(best_wanted), cudaMemcpyHostToDevice, s);
        hy_head_top_kernel<<<scan, 256, 0, s>>>(logits_few, rows, top);
        hy_head_clear_kernel<<<one_each, 256, 0, s>>>(top, 64, count);
        hy_head_count_kernel<<<scan, 256, 0, s>>>(logits_few, rows, top, count);
        hy_head_bar_kernel<<<one_each, 256, 0, s>>>(top, count, at_pos + 1);
        hy_head_pick_kernel<<<scan, 256, 0, s>>>(logits_few, rows, top, count, id, kHyBest, reinterpret_cast<float*>(id + kHyGuess * kHyBest));
        cudaMemcpyAsync(best_host, count, kBestCells * 4, cudaMemcpyDeviceToHost, s);
    }
    // A block of guessed tokens. 1: the `wanted` largest logits of each, at least, in `out`. 2: all of them in `full`.
    int guess(const float* x_in, size_t n, size_t past, uint32_t wanted, std::vector<HyBest>& out, std::vector<float>& full) {
        slot_use(0);
        out.clear();
        if (wanted == 0 || wanted > kHyBest || n < 2 || n > kHyGuess || !few_ready() ||
            (!best && !claim_memory(&best, (kBestTops + kBestCells) * 4)) ||
            (!best_host && cudaHostAlloc((void**) &best_host, kBestCells * 4, cudaHostAllocDefault) != cudaSuccess)) {
            full.resize(n * c.n_vocab);
            return block(x_in, n, past, true, full.data()) == DESIREEIA_OK ? 2 : -1;
        }
        best_wanted = wanted;
        short_done = 0;
        const int rc = block(x_in, n, past, true, nullptr);
        best_wanted = 0;
        if (rc != DESIREEIA_OK) return -1;
        if (short_done == n) {
            bool enough = true;
            for (size_t t = 0; t < n; ++t) { const uint32_t found = few_host[t * (kHyBins + 1)]; enough = enough && found >= wanted && found <= kFewRoom; }
            if (!enough) {                    // no useful bound this time: the whole product, h is still there
                cudaStream_t s = scratch_stream();
                input();
                if (!mm(head, h, n, logits_few, s)) return -1;
                full.resize(n * c.n_vocab);
                cudaMemcpyAsync(full.data(), logits_few, n * c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
                return 2;
            }
            constexpr size_t kIds = kShortFew * (kHyBins + 1), kValues = kIds + kShortFew * (size_t) kFewRoom;
            for (size_t t = 0; t < n; ++t)
                for (const size_t from : {kIds + t * kFewRoom, kValues + t * kFewRoom})
                    cudaMemcpyAsync(few_host + from, few_found + from, few_host[t * (kHyBins + 1)] * 4, cudaMemcpyDeviceToHost, scratch_stream());
            if (cudaStreamSynchronize(scratch_stream()) != cudaSuccess) return -1;
            const uint32_t* const id = few_host + kIds;
            const float* const value = reinterpret_cast<const float*>(id + kShortFew * kFewRoom);
            out.resize(n);
            for (size_t t = 0; t < n; ++t) {
                const uint32_t found = few_host[t * (kHyBins + 1)];
                out[t].ids.assign(id + t * kFewRoom, id + t * kFewRoom + found);
                out[t].values.assign(value + t * kFewRoom, value + t * kFewRoom + found);
            }
            return 1;
        }
        const uint32_t *const id = best_host + kHyGuess * (kHyBins + 1), *const value = id + kHyGuess * kHyBest;
        for (size_t t = 0; t < n; ++t) {
            const uint32_t found = best_host[t * (kHyBins + 1)];
            if (found >= wanted && found <= kHyBest) continue;
            full.resize(n * c.n_vocab);                // too many alike, or too far apart: the host looks at all of them
            cudaStream_t s = scratch_stream();
            cudaMemcpyAsync(full.data(), logits_few, n * c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
            return cudaStreamSynchronize(s) == cudaSuccess ? 2 : -1;
        }
        out.resize(n);
        for (size_t t = 0; t < n; ++t) {
            const uint32_t found = best_host[t * (kHyBins + 1)];
            const float* v = reinterpret_cast<const float*>(value + t * kHyBest);
            out[t].ids.assign(id + t * kHyBest, id + t * kHyBest + found);
            out[t].values.assign(v, v + found);
        }
        return 1;
    }

    virtual bool layers_and_head(size_t n, size_t past, bool all, float* logits_out, cudaStream_t s, bool brief = false) {
        const size_t e = c.n_embd;
        for (HyDevLayer& l : layers) {
            rms_norm_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(x, l.attn_norm, h, (uint32_t) e, c.eps);
            input();
            if (!(l.m.recurrent ? recurrent(l, n, s) : attention(l, n, past, s))) return false;
            hy_add_kernel<<<hy_grid(n * e), 256, 0, s>>>(x, y, n * e);
            rms_norm_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(x, l.ffn_norm, h, (uint32_t) e, c.eps);
            input();
            const HyMat* const ms[2] = {&l.m.gate, &l.m.up};
            float* const outs[2] = {w1, w2};
            if (!mm_group(ms, outs, 2, n, s)) return false;
            hy_silu_mul_kernel<<<hy_grid(n * c.n_ff), 256, 0, s>>>(w2, w1, n * c.n_ff);
            input();
            if (!mm(l.m.down, w2, n, y, s)) return false;
            hy_add_kernel<<<hy_grid(n * e), 256, 0, s>>>(x, y, n * e);
        }
        for (size_t t = all ? 0 : n - 1; t < n; ++t) {
            rms_norm_kernel<<<1, 256, 256 * sizeof(float), s>>>(x + t * e, out_norm, h, (uint32_t) e, c.eps);
            input();
            if (brief) {
                quantize_q8_0_kernel<<<head.cols / 32, 32, 0, s>>>(h, head.cols, xq, xs, xsum);
                short_head(s);
                break;
            }
            if (!mm(head, h, 1, logits, s)) return false;
            if (logits_out)
                cudaMemcpyAsync(logits_out + (all ? t : 0) * c.n_vocab, logits, (size_t) c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    int block(const float* x_in, size_t n, size_t past, bool all, float* logits_out) {
        slot_use(0);
        cudaStream_t s = scratch_stream();
        if (!reserve(n) || !reserve_kv(past + n, past, s)) return DESIREEIA_ERR_IO;
        cudaMemcpyAsync(x, x_in, n * c.n_embd * sizeof(float), cudaMemcpyHostToDevice, s);
        static const bool graphs = std::getenv("DESIREEIA_CUDA_NO_GRAPH") == nullptr;
        if (n > 1 || !graphs) {
            if (n == 1) { const uint32_t p = (uint32_t) past; cudaMemcpyAsync(at_pos, &p, sizeof(p), cudaMemcpyHostToDevice, s); }
            if (!layers_and_head(n, past, all, logits_out, s)) return DESIREEIA_ERR_IO;
            return cudaStreamSynchronize(s) == cudaSuccess ? DESIREEIA_OK : DESIREEIA_ERR_IO;
        }
        if (!launch_one(past, 0, s)) return DESIREEIA_ERR_IO;
        cudaMemcpyAsync(logits_out, logits, (size_t) c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
        return cudaStreamSynchronize(s) == cudaSuccess ? DESIREEIA_OK : DESIREEIA_ERR_IO;
    }

    // One token through a recorded pass; nothing in it depends on the position but what at_pos holds.
    virtual bool launch_one(size_t past, uint32_t wanted, cudaStream_t s) {
        const uint32_t vars[2] = {(uint32_t) past, wanted};
        cudaMemcpyAsync(at_pos, vars, sizeof(vars), cudaMemcpyHostToDevice, s);
        cudaGraphExec_t& exec = one[wanted ? 1 : 0];
        if (!exec) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            const bool ok = layers_and_head(1, 0, false, nullptr, s, wanted > 0);
            const bool ended = cudaStreamEndCapture(s, &graph) == cudaSuccess;
            const bool made = ok && ended && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
            if (graph) cudaGraphDestroy(graph);
            if (!made) { exec = nullptr; return false; }
        }
        return cudaGraphLaunch(exec, s) == cudaSuccess;
    }

    // The kk largest logits of one token, largest first and lower id first on ties: 1. All of them in `full`: 2.
    int candidates(const float* x_in, size_t past, uint32_t kk, std::vector<int32_t>& out_ids, std::vector<float>& out_values,
                   std::vector<float>& full) {
        constexpr size_t kFirst = 1024;
        slot_use(0);
        cudaStream_t s = scratch_stream();
        if (!reserve(1) || !reserve_kv(past + 1, past, s)) return -1;
        cudaMemcpyAsync(x, x_in, c.n_embd * sizeof(float), cudaMemcpyHostToDevice, s);
        if (!launch_one(past, kk, s)) return -1;
        uint32_t found = 0;
        cudaMemcpyAsync(&found, work, sizeof(found), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(host_ids.data(), ids, kFirst * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(host_values.data(), values, kFirst * 4, cudaMemcpyDeviceToHost, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
        if (found > kHyCandidates || found < kk) {    // no useful bound this time: the whole product, on the same input
            launch_matmul_kquant(head.format, static_cast<const uint8_t*>(head.w), xq, xs, xsum, head.cols, head.rows, logits, nullptr, s);
            full.resize(c.n_vocab);
            cudaMemcpyAsync(full.data(), logits, (size_t) c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
            return cudaStreamSynchronize(s) == cudaSuccess && cudaGetLastError() == cudaSuccess ? 2 : -1;
        }
        if (found > kFirst) {
            cudaMemcpyAsync(host_ids.data() + kFirst, ids + kFirst, (found - kFirst) * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(host_values.data() + kFirst, values + kFirst, (found - kFirst) * 4, cudaMemcpyDeviceToHost, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
        }
        order.resize(found);
        for (uint32_t i = 0; i < found; ++i) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + kk, order.end(), [&](uint32_t a, uint32_t b) {
            return host_values[a] != host_values[b] ? host_values[a] > host_values[b] : host_ids[a] < host_ids[b];
        });
        out_ids.resize(kk);
        out_values.resize(kk);
        for (uint32_t i = 0; i < kk; ++i) { out_ids[i] = (int32_t) host_ids[order[i]]; out_values[i] = host_values[order[i]]; }
        return 1;
    }
    std::vector<uint32_t> order;
};

