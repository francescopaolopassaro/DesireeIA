// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// The multi-stream mixture models on the device: every layer runs here but the experts that do not fit in VRAM. While
// decoding those are computed on the CPU, next to the device; in a prompt they are streamed through it.
// Included by backend_cuda.cu after hybrid_dev.inl.

namespace {

// RMS norm of every stream of every token: block = (token, stream).
__global__ void hs_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, uint32_t e,
                               uint32_t streams, float eps) {
    __shared__ float sh[32];
    const size_t at = (size_t) blockIdx.x * e, wat = (size_t) (blockIdx.x % streams) * e;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < e; i += blockDim.x) ss += x[at + i] * x[at + i];
    const float m = rsqrtf(g4_block_sum(ss, sh) / (float) e + eps);
    for (uint32_t i = threadIdx.x; i < e; i += blockDim.x) out[at + i] = x[at + i] * m * w[wat + i];
}
// both: [token][rank + streams] or [token][rank] with the stream weights apart in `inject`.
__global__ void hs_low_kernel(const float* __restrict__ both, const float* __restrict__ inject, uint32_t rank, uint32_t streams,
                              uint32_t n, float* __restrict__ low, float* __restrict__ share) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, width = rank + streams, t = i / width, j = i % width;
    if (t >= n) return;
    const uint32_t stride = inject ? rank : width;
    if (j < rank) low[(size_t) t * rank + j] = hy_silu(both[(size_t) t * stride + j] / (float) streams);
    else if (share) share[(size_t) t * streams + j - rank] =
        2.0f * hy_sigmoid((inject ? inject[(size_t) t * streams + j - rank] : both[(size_t) t * stride + j]) / (float) streams);
}
__global__ void hs_combine_kernel(const float* __restrict__ normed, const float* __restrict__ gate, uint32_t e, uint32_t streams,
                                  size_t cells, float* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const size_t base = i / e * streams * e + i % e;
    float v = 0.0f;
    for (uint32_t s = 0; s < streams; ++s) v += normed[base + s * e] * hy_sigmoid(gate[base + s * e]);
    out[i] = v / (float) streams;
}
__global__ void hs_give_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ share, uint32_t e,
                               uint32_t streams, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const size_t t = i / ((size_t) e * streams), s = i / e % streams;
    x[i] += share[t * streams + s] * y[t * e + i % e];
}
__global__ void hs_spread_kernel(const float* __restrict__ in, float* __restrict__ x, uint32_t e, uint32_t streams, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) x[i] = in[i / ((size_t) e * streams) * e + i % e];
}

// The n-gram embedding opened stream by stream (block = token, stream), and its normed form for the convolution.
__global__ void hs_ngram_gate_kernel(const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ x,
                                     const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
                                     uint32_t e, uint32_t streams, float eps, float* __restrict__ gated, float* __restrict__ normed) {
    __shared__ float sh[32];
    const size_t at = (size_t) blockIdx.x * e, wat = (size_t) (blockIdx.x % streams) * e, vat = (size_t) (blockIdx.x / streams) * e;
    float kk = 0.0f, xx = 0.0f, kx = 0.0f, vv = 0.0f;
    for (uint32_t i = threadIdx.x; i < e; i += blockDim.x) {
        kk += key[at + i] * key[at + i];
        xx += x[at + i] * x[at + i];
        kx += key[at + i] * nk[wat + i] * x[at + i] * nq[wat + i];
        vv += value[vat + i] * value[vat + i];
    }
    kk = g4_block_sum(kk, sh); __syncthreads();
    xx = g4_block_sum(xx, sh); __syncthreads();
    kx = g4_block_sum(kx, sh); __syncthreads();
    vv = g4_block_sum(vv, sh);
    const float fe = (float) e, dot = kx * rsqrtf(kk / fe + eps) * rsqrtf(xx / fe + eps) / sqrtf(fe);
    const float root = sqrtf(fmaxf(fabsf(dot), 1e-6f)), open = hy_sigmoid(dot > 0.0f ? root : dot < 0.0f ? -root : 0.0f);
    const float m = open * rsqrtf(vv * open * open / fe + eps);
    for (uint32_t i = threadIdx.x; i < e; i += blockDim.x) {
        gated[at + i] = value[vat + i] * open;
        normed[at + i] = value[vat + i] * m * nc[wat + i];
    }
}
__global__ void hs_ngram_conv_kernel(const float* __restrict__ gated, const float* __restrict__ normed, const float* __restrict__ history,
                                     const float* __restrict__ w, uint32_t taps, uint32_t dilation, uint32_t flat, size_t cells,
                                     float* __restrict__ x) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const long long t = (long long) (i / flat), c = (long long) (i % flat), hist = (long long) (taps - 1) * dilation;
    float acc = 0.0f;
    for (uint32_t j = 0; j < taps; ++j) {
        const long long at = t - (long long) (taps - 1 - j) * dilation;
        acc += w[c * taps + j] * (at >= 0 ? normed[at * flat + c] : history[(hist + at) * flat + c]);
    }
    x[i] += gated[i] + hy_silu(acc);
}
__global__ void hs_ngram_past_kernel(const float* __restrict__ normed, const float* __restrict__ history, uint32_t hist, uint32_t flat,
                                     uint32_t n, float* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) hist * flat) return;
    const long long at = (long long) n - (long long) hist + (long long) (i / flat);
    out[i] = at >= 0 ? normed[at * flat + i % flat] : history[(size_t) ((long long) hist + at) * flat + i % flat];
}

// Index keys of finished blocks of positions: the mean, normed and turned to the first of them.
__global__ void hs_pool_kernel(const float* __restrict__ raw, const float* __restrict__ norm, const float* __restrict__ freq,
                               float* __restrict__ pooled, uint32_t first, uint32_t pool, int d, int half, float eps) {
    __shared__ float sh[32], v[512];
    const size_t b = first + blockIdx.x;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float m = 0.0f;
        for (uint32_t p = 0; p < pool; ++p) m += raw[(b * pool + p) * d + i];
        v[i] = m / (float) pool;
        ss += v[i] * v[i];
    }
    const float m = rsqrtf(g4_block_sum(ss, sh) / (float) d + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float r = v[i] * m * norm[i];
        if (i < 2 * half) {
            const int o = i < half ? i + half : i - half;
            float sn, cs;
            sincosf((float) (b * pool) * freq[i % half], &sn, &cs);
            const float other = v[o] * m * norm[o];
            r = i < half ? r * cs - other * sn : r * cs + other * sn;
        }
        pooled[b * d + i] = r;
    }
}
// score[token][block] = sum over the index heads of max(0, query . key). grid = (tokens, blocks / 64).
__global__ void hs_score_kernel(const float* __restrict__ q, const float* __restrict__ norm, const float* __restrict__ freq,
                                const float* __restrict__ pooled, uint32_t pos0, uint32_t heads, uint32_t blocks, int d, int half,
                                float eps, float* __restrict__ scores) {
    __shared__ float Q[16 * 256];
    const uint32_t t = blockIdx.x;
    for (uint32_t h = threadIdx.x; h < heads; h += blockDim.x) {
        const float* x = q + ((size_t) t * heads + h) * d;
        float ss = 0.0f;
        for (int i = 0; i < d; ++i) ss += x[i] * x[i];
        const float m = rsqrtf(ss / (float) d + eps);
        for (int i = 0; i < d; ++i) {
            float r = x[i] * m * norm[i];
            if (i < 2 * half) {
                const int o = i < half ? i + half : i - half;
                float sn, cs;
                sincosf((float) (pos0 + t) * freq[i % half], &sn, &cs);
                const float other = x[o] * m * norm[o];
                r = i < half ? r * cs - other * sn : r * cs + other * sn;
            }
            Q[h * d + i] = r;
        }
    }
    __syncthreads();
    for (uint32_t b = blockIdx.y * blockDim.x + threadIdx.x; b < blocks; b += gridDim.y * blockDim.x) {
        float total = 0.0f;
        for (uint32_t h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += Q[h * d + i] * pooled[(size_t) b * d + i];
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t) t * blocks + b] = total;
    }
}

__global__ void hs_open_kernel(float* __restrict__ y, const float* __restrict__ gate, uint32_t e, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) y[i] *= hy_sigmoid(gate[i / e]);
}
__global__ void hs_gather_kernel(const float* __restrict__ x, const uint32_t* __restrict__ who, uint32_t e, size_t cells, float* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) out[i] = x[(size_t) who[i / e] * e + i % e];
}
__global__ void hs_scatter_kernel(const float* __restrict__ in, const uint32_t* __restrict__ who, const float* __restrict__ weight,
                                  uint32_t e, size_t cells, float* __restrict__ y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) y[(size_t) who[i / e] * e + i % e] += weight[i / e] * in[i];
}
struct HsWeights { float w[16]; };
__global__ void hs_sum_kernel(const float* __restrict__ in, HsWeights w, int count, uint32_t e, float* __restrict__ y) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float v = 0.0f;
    for (int k = 0; k < count; ++k) v += w.w[k] * in[(size_t) k * e + i];
    y[i] += v;
}

} // namespace

struct HyMulti : HyDev {
    HyDevMix head_mix;
    HyExpertHost* host = nullptr;
    const float* embedded_in = nullptr;               // n-gram rows of the block, host memory
    float *streams = nullptr, *normed = nullptr, *share = nullptr, *embedded = nullptr, *routes = nullptr, *gathered = nullptr;
    size_t wide_cap = 0;
    // the experts of a block in one launch
    ExTile *tiles = nullptr, *host_tiles = nullptr;
    uint32_t *pair_at = nullptr, *host_pair_at = nullptr;   // [n][n_used]
    float *row_scale = nullptr, *pair_scale = nullptr;
    // one token's input to the experts, already quantized
    int8_t* exq = nullptr;
    float* exs = nullptr;
    int32_t* exsum = nullptr;
    uint32_t* who = nullptr;                          // [n * n_used]
    float* who_weight = nullptr;
    // pinned
    float *host_routes = nullptr, *host_x = nullptr, *host_y = nullptr, *host_weight = nullptr;
    uint32_t* host_who = nullptr;
    size_t pinned_cap = 0;
    // resident experts: one pool per layer, slots of that layer's expert size
    struct Pool { uint8_t* base = nullptr; size_t blob = 0; size_t at[3] = {}; int code[3] = {}; bool together = false; std::vector<int32_t> slot; std::vector<int32_t> free_slots; };
    std::vector<Pool> pools;
    // experts on their way through the device: a ring of chunks
    static constexpr int kRing = 3;
    struct Chunk { uint8_t *pinned = nullptr, *dev = nullptr; cudaEvent_t loaded = nullptr, used = nullptr; };
    Chunk ring[kRing];
    size_t chunk_bytes = 0;
    int ring_at = 0;
    cudaStream_t copies = nullptr;
    cudaEvent_t ready = nullptr;
    std::vector<float> scores;
    uint8_t* mask_dev = nullptr;
    size_t mask_cap = 0, score_cap = 0;
    float* score_dev = nullptr;

    void free_wide() {
        for (float** p : {&streams, &normed, &share, &embedded, &routes, &gathered, &who_weight}) { if (*p) cudaFree(*p); *p = nullptr; }
        if (who) cudaFree(who);
        who = nullptr;
        for (void* p : {(void*) tiles, (void*) pair_at, (void*) row_scale, (void*) pair_scale}) if (p) cudaFree(p);
        for (void* p : {(void*) host_tiles, (void*) host_pair_at}) if (p) cudaFreeHost(p);
        tiles = host_tiles = nullptr; pair_at = host_pair_at = nullptr; row_scale = pair_scale = nullptr;
        for (float** p : {&host_routes, &host_x, &host_y, &host_weight}) { if (*p) cudaFreeHost(*p); *p = nullptr; }
        if (host_who) cudaFreeHost(host_who);
        host_who = nullptr;
        wide_cap = 0;
    }
    ~HyMulti() override {
        slot_use(0);
        uploads_stop();
        cudaDeviceSynchronize();
        drop_graph();
        free_wide();
        for (Pool& p : pools) if (p.base) cudaFree(p.base);
        for (Chunk& k : ring) {
            if (k.pinned) cudaFreeHost(k.pinned);
            if (k.dev) cudaFree(k.dev);
            if (k.loaded) cudaEventDestroy(k.loaded);
            if (k.used) cudaEventDestroy(k.used);
        }
        if (exq) cudaFree(exq);
        if (exs) cudaFree(exs);
        if (exsum) cudaFree(exsum);
        if (mask_dev) cudaFree(mask_dev);
        if (score_dev) cudaFree(score_dev);
        if (copies) cudaStreamDestroy(copies);
        if (ready) cudaEventDestroy(ready);
    }
    size_t tile_room(size_t n) const { return n * c.n_used / kExBM + c.n_expert; }
    size_t flat() const { return (size_t) c.streams * c.n_embd; }

    bool reserve(size_t n) override {
        if (!HyDev::reserve(n)) return false;
        if (wide_cap >= cap) return true;
        free_wide();
        const size_t m = cap, e = c.n_embd;
        auto al = [&](auto** p, size_t cells) { return cudaMalloc((void**) p, cells * 4) == cudaSuccess; };
        auto pin = [&](auto** p, size_t cells) { return cudaHostAlloc((void**) p, cells * 4, cudaHostAllocDefault) == cudaSuccess; };
        const bool ok = al(&streams, m * flat()) && al(&normed, m * flat()) && al(&share, m * c.streams) &&
                        al(&embedded, m * std::max<size_t>(c.ngram_cols, 1)) && al(&routes, m * c.n_expert) && al(&gathered, m * e) &&
                        al(&who, m * c.n_used) && al(&who_weight, m * c.n_used) && pin(&host_routes, m * c.n_expert) &&
                        pin(&host_x, m * e) && pin(&host_y, m * e) && pin(&host_weight, m * c.n_used) && pin(&host_who, m * c.n_used) &&
                        al(&row_scale, m) && al(&pair_scale, m * c.n_used) && al(&pair_at, m * c.n_used) && pin(&host_pair_at, m * c.n_used) &&
                        al(&tiles, tile_room(m) * (sizeof(ExTile) / 4)) && pin(&host_tiles, tile_room(m) * (sizeof(ExTile) / 4));
        if (!ok) { free_wide(); return false; }
        wide_cap = m;
        return true;
    }

    // x [n][streams][e] -> h [n][e] and what each stream takes back of the sublayer.
    bool mix(const HyDevMix& m, const float* from, size_t n, bool with_share, cudaStream_t s) {
        const uint32_t e = c.n_embd, st = c.streams, rank = c.mix_rank;
        hs_norm_kernel<<<(unsigned) (n * st), 256, 0, s>>>(from, m.norm, normed, e, st, c.eps);
        input();
        if (!mm(m.m.down, normed, n, w1, s)) return false;
        if (!m.m.joined && with_share && !mm(m.m.inject, normed, n, w2, s)) return false;
        const float* inject = m.m.joined ? nullptr : w2;
        hs_low_kernel<<<hy_grid(n * (rank + st)), 256, 0, s>>>(w1, inject, rank, st, (uint32_t) n, w3, with_share ? share : nullptr);
        input();
        if (!mm(m.m.up, w3, n, w4, s)) return false;
        hs_combine_kernel<<<hy_grid(n * e), 256, 0, s>>>(normed, w4, e, st, n * e, h);
        input();
        return true;
    }
    void give_back(size_t n, cudaStream_t s) {
        hs_give_kernel<<<hy_grid(n * flat()), 256, 0, s>>>(streams, y, share, c.n_embd, c.streams, n * flat());
    }

    bool ngram_layer(HyDevLayer& l, size_t n, cudaStream_t s) {
        const uint32_t f = (uint32_t) flat(), hist = (c.ngram_taps - 1) * c.ngram;
        input();
        if (!mm(l.m.ngram_key, embedded, n, w1, s) || !mm(l.m.ngram_value, embedded, n, w2, s)) return false;
        hs_ngram_gate_kernel<<<(unsigned) (n * c.streams), 256, 0, s>>>(w1, w2, streams, l.ngram_norm_key, l.ngram_norm_query,
                                                                       l.ngram_norm_conv, c.n_embd, c.streams, c.eps, w3, w4);
        float* history = arena + l.ngram_at;
        hs_ngram_conv_kernel<<<hy_grid(n * f), 256, 0, s>>>(w3, w4, history, l.ngram_conv, c.ngram_taps, c.ngram, f, n * f, streams);
        const size_t bytes = (size_t) hist * f * sizeof(float);
        if (copy) hs_ngram_past_kernel<<<hy_grid((size_t) hist * f), 256, 0, s>>>(w4, history, hist, f, (uint32_t) cut, copy + l.ngram_at);
        hs_ngram_past_kernel<<<hy_grid((size_t) hist * f), 256, 0, s>>>(w4, history, hist, f, (uint32_t) n, tail);
        cudaMemcpyAsync(history, tail, bytes, cudaMemcpyDeviceToDevice, s);
        return true;
    }
    float* tail = nullptr;                            // room for one history

    // Which blocks of earlier positions each token reads. Sets `mask`, or leaves it null while they all fit.
    bool select(HyDevLayer& l, size_t n, size_t past, cudaStream_t s) {
        mask = nullptr;
        if (!l.index_raw) return true;
        const uint32_t id = c.idx_dim, half = c.n_rot / 2, pool = c.pool;
        if (!mm(l.m.index_k, h, n, w1, s)) return false;
        cudaMemcpyAsync(l.index_raw + past * id, w1, n * id * sizeof(float), cudaMemcpyDeviceToDevice, s);
        const uint32_t first = (uint32_t) (past / pool), total = (uint32_t) ((past + n) / pool), keep = c.top_k / pool;
        if (total > first)
            hs_pool_kernel<<<total - first, 128, 0, s>>>(l.index_raw, l.index_k_norm, freq, l.index_pooled, first, pool, (int) id, (int) half, c.eps);
        if (total <= keep) return true;
        if (!mm(l.m.index_q, h, n, w1, s)) return false;
        const size_t cells = n * total, stride = (past + n + pool - 1) / pool;
        auto grow = [&](auto** p, size_t& have, size_t bytes) {
            if (have >= bytes) return true;
            if (*p) { cudaDeviceSynchronize(); cudaFree(*p); }
            *p = nullptr;
            have = 0;
            if (!claim_memory(p, bytes + bytes / 2)) return false;
            have = bytes + bytes / 2;
            return true;
        };
        if (!grow(&score_dev, score_cap, cells * 4) || !grow(&mask_dev, mask_cap, n * stride)) return false;
        hs_score_kernel<<<dim3((unsigned) n, (total + 255) / 256), 256, 0, s>>>(w1, l.index_q_norm, freq, l.index_pooled, (uint32_t) past,
                                                                               c.idx_heads, total, (int) id, (int) half, c.eps, score_dev);
        scores.resize(cells);
        cudaMemcpyAsync(scores.data(), score_dev, cells * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        mask_host.assign(n * stride, 1);              // the blocks still open are always read
        ThreadPool::global().parallel_for_units(n, [&](size_t t0, size_t t1) {
            std::vector<uint32_t> order;
            for (size_t t = t0; t < t1; ++t) {
                const uint32_t blocks = (uint32_t) ((past + t + 1) / pool);
                if (blocks <= keep) continue;
                const float* sc = scores.data() + t * total;
                order.resize(blocks);
                for (uint32_t b = 0; b < blocks; ++b) order[b] = b;
                std::nth_element(order.begin(), order.begin() + keep, order.end(), [&](uint32_t a, uint32_t b) {
                    return sc[a] != sc[b] ? sc[a] > sc[b] : a < b;
                });
                for (uint32_t b = keep; b < blocks; ++b) mask_host[t * stride + order[b]] = 0;
            }
        });
        cudaMemcpyAsync(mask_dev, mask_host.data(), n * stride, cudaMemcpyHostToDevice, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) return false;
        mask = mask_dev;
        mask_stride = (uint32_t) stride;
        return true;
    }
    std::vector<uint8_t> mask_host;

    // The expert every token goes through, behind its own gate: y.
    bool shared_expert(HyDevLayer& l, size_t n, cudaStream_t s) {
        const HyMat* const ms[2] = {&l.m.gate, &l.m.up};
        float* const outs[2] = {w1, w2};
        if (!mm_group(ms, outs, 2, n, s) || !mm(l.m.shared_gate, h, n, w5, s)) return false;
        hy_silu_mul_kernel<<<hy_grid(n * c.n_ff), 256, 0, s>>>(w2, w1, n * c.n_ff);
        input();
        if (!mm(l.m.down, w2, n, y, s)) return false;
        hs_open_kernel<<<hy_grid(n * c.n_embd), 256, 0, s>>>(y, w5, c.n_embd, n * c.n_embd);
        input();
        return true;
    }

    const uint8_t* resident(uint32_t il, uint32_t e) const {
        const Pool& p = pools[il];
        return p.base && p.slot[e] >= 0 ? p.base + (size_t) p.slot[e] * p.blob : nullptr;
    }
    // The experts of one layer make room for the cache; they are computed on the CPU from then on.
    bool give_memory() override {
        for (uint32_t il = (uint32_t) pools.size(); il-- > 0;) {
            Pool& p = pools[il];
            if (!p.base) continue;
            uploads_wait();
            uploads_start();
            uploads_wait();
            cudaDeviceSynchronize();
            cudaFree(p.base);
            p.base = nullptr;
            p.free_slots.clear();
            for (uint32_t e = 0; e < c.n_expert; ++e)
                if (p.slot[e] >= 0) { p.slot[e] = -1; host->forget(il, e); }
            return true;
        }
        return false;
    }
    // Copies to the slots that go on while the device works. A thread of their own, because copying to pinned memory and
    // waiting for the bus would hold up the next layer. An expert counts as resident once its copy is over.
    static constexpr int32_t kNoSlot = -1, kOnItsWay = -2, kUnwanted = -3;
    struct Upload { uint32_t il, e; int32_t slot; };
    std::thread uploader;
    std::mutex up_lock;
    std::condition_variable up_wake, up_idle;
    std::deque<Upload> up_todo;
    std::vector<Upload> up_done, up_next;             // up_next: asked for by this step, handed over by the next one
    bool up_stop = false, up_busy = false;
    uint8_t* up_pinned = nullptr;
    cudaStream_t up_stream = nullptr;
    void uploads_run() {
        slot_use(0);
        for (;;) {
            Upload u;
            {
                std::unique_lock<std::mutex> lock(up_lock);
                up_busy = false;
                if (up_todo.empty()) up_idle.notify_all();
                up_wake.wait(lock, [&] { return up_stop || !up_todo.empty(); });
                if (up_stop) return;
                u = up_todo.front();
                up_todo.pop_front();
                up_busy = true;
            }
            const Pool& p = pools[u.il];
            copy_expert(u.il, u.e, up_pinned);
            if (cudaMemcpyAsync(p.base + (size_t) u.slot * p.blob, up_pinned, p.blob, cudaMemcpyHostToDevice, up_stream) != cudaSuccess ||
                cudaStreamSynchronize(up_stream) != cudaSuccess) return;      // the main thread meets the same error
            std::lock_guard<std::mutex> lock(up_lock);
            up_done.push_back(u);
        }
    }
    void uploads_stop() {
        if (!uploader.joinable()) return;
        { std::lock_guard<std::mutex> lock(up_lock); up_stop = true; }
        up_wake.notify_all();
        uploader.join();
        if (up_stream) cudaStreamDestroy(up_stream);
        if (up_pinned) cudaFreeHost(up_pinned);
    }
    // The device is done with the step that evicted the former owners of these slots.
    void uploads_start() {
        if (up_next.empty()) return;
        { std::lock_guard<std::mutex> lock(up_lock); up_todo.insert(up_todo.end(), up_next.begin(), up_next.end()); }
        up_next.clear();
        up_wake.notify_one();
    }
    void uploads_land() {
        std::vector<Upload> done;
        { std::lock_guard<std::mutex> lock(up_lock); done.swap(up_done); }
        for (const Upload& u : done) {
            Pool& p = pools[u.il];
            if (p.slot[u.e] == kUnwanted) { p.slot[u.e] = kNoSlot; p.free_slots.push_back(u.slot); }
            else p.slot[u.e] = u.slot;
        }
    }
    void uploads_wait() {
        { std::unique_lock<std::mutex> lock(up_lock); up_idle.wait(lock, [&] { return up_todo.empty() && !up_busy; }); }
        uploads_land();
    }
    void evict(uint32_t il, uint32_t e) {
        Pool& p = pools[il];
        if (p.slot[e] >= 0) { p.free_slots.push_back(p.slot[e]); p.slot[e] = kNoSlot; }
        else if (p.slot[e] == kOnItsWay) p.slot[e] = kUnwanted;
    }
    void ask(uint32_t il, uint32_t e) {
        Pool& p = pools[il];
        if (p.slot[e] == kUnwanted) { p.slot[e] = kOnItsWay; return; }
        if (!p.base || p.free_slots.empty() || p.slot[e] != kNoSlot) { host->forget(il, e); return; }
        up_next.push_back({il, e, p.free_slots.back()});
        p.free_slots.pop_back();
        p.slot[e] = kOnItsWay;
    }
    // A slot for this expert, or null.
    uint8_t* claim(uint32_t il, uint32_t e) {
        Pool& p = pools[il];
        if (!p.base || p.free_slots.empty()) return nullptr;
        p.slot[e] = p.free_slots.back();
        p.free_slots.pop_back();
        return p.base + (size_t) p.slot[e] * p.blob;
    }
    void copy_expert(uint32_t il, uint32_t e, uint8_t* to) const {
        for (int part = 0; part < 3; ++part) {
            size_t bytes = 0;
            const uint8_t* from = host->bytes(il, e, part, bytes);
            std::memcpy(to + pools[il].at[part], from, bytes);
        }
    }
    // The best n_used experts of a token and their weights, as the host does it.
    void route(const float* row, uint32_t* chosen, float* weight, std::vector<uint32_t>& order) const {
        order.resize(c.n_expert);
        for (uint32_t i = 0; i < c.n_expert; ++i) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + c.n_used, order.end(), [&](uint32_t a, uint32_t b) {
            return row[a] != row[b] ? row[a] > row[b] : a < b;
        });
        float total = 0.0f;
        for (uint32_t j = 0; j < c.n_used; ++j) total += weight[j] = std::exp(row[order[j]] - row[order[0]]);
        for (uint32_t j = 0; j < c.n_used; ++j) {
            weight[j] = weight[j] / total * (c.weight_scale != 0.0f ? c.weight_scale : 1.0f);
            chosen[j] = order[j];
        }
    }

    // Same-shaped products, each with its own input.
    void products(int code, const uint8_t* const* ws, const int8_t* const* xqs, const float* const* xss, const int32_t* const* sums,
                  float* const* outs, int count, uint32_t rows, uint32_t cols, cudaStream_t s) {
        iq_dev::Group g{};
        g.n = count;
        for (int i = 0; i < count; ++i) { g.w[i] = ws[i]; g.xq[i] = xqs[i]; g.xs[i] = xss[i]; g.y[i] = outs[i]; }
        if (iq_dev::launch_group(code, g, cols / 32, rows, s)) return;
        for (int i = 0; i < count; ++i) launch_matmul_kquant(code, ws[i], xqs[i], xss[i], sums[i], cols, rows, outs[i], nullptr, s);
    }

    // Experts of one token: the resident ones here, the others on the CPU meanwhile.
    bool experts_one(uint32_t il, cudaStream_t s) {
        const uint32_t e = c.n_embd, f = c.n_ff_expert;
        if (cudaEventSynchronize(ready) != cudaSuccess) return false;
        uint32_t chosen[16];
        float weight[16];
        route(host_routes, chosen, weight, scratch_order);
        uint32_t miss[16];
        float miss_weight[16];
        int misses = 0, hits = 0;
        const uint8_t* at[16];
        HsWeights hw{};
        for (uint32_t j = 0; j < c.n_used; ++j) {
            if (const uint8_t* w = resident(il, chosen[j])) { host->used(il, chosen[j], 1); at[hits] = w; hw.w[hits++] = weight[j]; }
            else { miss[misses] = chosen[j]; miss_weight[misses++] = weight[j]; }
        }
        if (hits) {
            const Pool& p = pools[il];
            const uint8_t* ws[32];
            const int8_t* xqs[32];
            const float* xss[32];
            const int32_t* sums[32];
            float* outs[32];
            for (int k = 0; k < hits; ++k) {
                ws[k] = at[k] + p.at[0]; ws[hits + k] = at[k] + p.at[1];
                outs[k] = w1 + (size_t) k * f; outs[hits + k] = w2 + (size_t) k * f;
            }
            for (int k = 0; k < 2 * hits; ++k) { xqs[k] = exq; xss[k] = exs; sums[k] = exsum; }
            if (p.code[0] == p.code[1]) products(p.code[0], ws, xqs, xss, sums, outs, 2 * hits, f, e, s);
            else {
                products(p.code[0], ws, xqs, xss, sums, outs, hits, f, e, s);
                products(p.code[1], ws + hits, xqs, xss, sums, outs + hits, hits, f, e, s);
            }
            const size_t cells = (size_t) hits * f;
            hy_silu_mul_kernel<<<hy_grid(cells), 256, 0, s>>>(w2, w1, cells);
            quantize_q8_0_kernel<<<(unsigned) (cells / 32), 32, 0, s>>>(w2, cells, xq, xs, xsum);
            for (int k = 0; k < hits; ++k) {
                ws[k] = at[k] + p.at[2];
                xqs[k] = xq + (size_t) k * f; xss[k] = xs + (size_t) k * (f / 32); sums[k] = xsum + (size_t) k * (f / 32);
                outs[k] = w3 + (size_t) k * e;
            }
            products(p.code[2], ws, xqs, xss, sums, outs, hits, e, f, s);
            hs_sum_kernel<<<hy_grid(e), 256, 0, s>>>(w3, hw, hits, e, y);
        }
        if (misses) {
            host->want(il, miss, (size_t) misses);
            HyExpertHost::Job jobs[16];
            static const uint32_t zero = 0;
            for (int k = 0; k < misses; ++k) jobs[k] = {miss[k], &zero, miss_weight + k, 1};
            std::fill(host_y, host_y + e, 0.0f);
            host->host_sum(il, host_x, jobs, (size_t) misses, host_y);
            cudaMemcpyAsync(gathered, host_y, e * sizeof(float), cudaMemcpyHostToDevice, s);
            hy_add_kernel<<<hy_grid(e), 256, 0, s>>>(y, gathered, e);
            for (int k = 0; k < misses; ++k) if (host->used(il, miss[k], 1)) ask(il, miss[k]);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    std::vector<uint32_t> scratch_order;

    // Milliseconds of a token on an expert on the CPU, and of an expert through the device.
    static constexpr float kHostToken = 0.07f, kPassage = 0.2f;
    // Experts of a block: tokens are grouped by expert, and the experts that are not resident pass through the ring.
    bool experts_many(uint32_t il, size_t n, cudaStream_t s) {
        const uint32_t e = c.n_embd, f = c.n_ff_expert, k = c.n_used;
        if (cudaEventSynchronize(ready) != cudaSuccess) return false;
        std::vector<uint32_t> chosen(n * k), first(c.n_expert + 1, 0);
        std::vector<float> weight(n * k);
        ThreadPool::global().parallel_for_units(n, [&](size_t t0, size_t t1) {
            std::vector<uint32_t> order;
            for (size_t t = t0; t < t1; ++t) route(host_routes + t * c.n_expert, &chosen[t * k], &weight[t * k], order);
        });
        for (uint32_t x : chosen) ++first[x + 1];
        for (uint32_t x = 0; x < c.n_expert; ++x) first[x + 1] += first[x];
        std::vector<uint32_t> counts(c.n_expert), missing, few;
        for (uint32_t x = 0; x < c.n_expert; ++x) counts[x] = first[x + 1] - first[x];
        const Pool& p = pools[il];
        const bool together = p.together && (size_t) n * k * f <= wide_cells && (size_t) n * k * e <= 2 * wide_cells;
        auto run = [&](uint32_t x, const uint8_t* w) {
            const size_t from = first[x], m = counts[x];
            auto mat = [&](int part, uint32_t rows, uint32_t cols) {
                HyMat q;
                q.format = p.code[part]; q.w = w + p.at[part]; q.rows = rows; q.cols = cols;
                return q;
            };
            const HyMat gate = mat(0, f, e), up = mat(1, f, e), down = mat(2, e, f);
            hs_gather_kernel<<<hy_grid(m * e), 256, 0, s>>>(h, who + from, e, m * e, gathered);
            input();
            if (!mm(gate, gathered, m, w1, s) || !mm(up, gathered, m, w2, s)) return false;
            hy_silu_mul_kernel<<<hy_grid(m * f), 256, 0, s>>>(w2, w1, m * f);
            input();
            if (!mm(down, w2, m, w3, s)) return false;
            hs_scatter_kernel<<<hy_grid(m * e), 256, 0, s>>>(w3, who + from, who_weight + from, e, m * e, y);
            return true;
        };
        struct Transient { Transient() { g_tc_transient = true; } ~Transient() { g_tc_transient = false; } } transient;
        std::vector<uint32_t> here;
        for (uint32_t x = 0; x < c.n_expert; ++x) if (counts[x]) (resident(il, x) ? here : missing).push_back(x);
        host->want(il, missing.data(), missing.size());
        // The experts few tokens go to are cheaper on the CPU than the way to the device: it takes them from the least
        // used up, for as long as it would finish before the device.
        std::sort(missing.begin(), missing.end(), [&](uint32_t a, uint32_t b) {
            return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
        });
        for (float busy = 0.0f; !missing.empty();) {
            busy += (float) counts[missing.back()] * kHostToken;
            if (busy > (float) (missing.size() - 1) * kPassage) break;
            few.push_back(missing.back());
            missing.pop_back();
        }
        // The pairs (token, expert) in the order they are computed: resident, passing, on the CPU.
        uint32_t at_pair = 0;
        for (const auto* list : {&here, &missing, &few})
            for (uint32_t x : *list) { first[x] = at_pair; at_pair += counts[x]; }
        const uint32_t on_device = (uint32_t) (n * k) - std::accumulate(few.begin(), few.end(), 0u, [&](uint32_t a, uint32_t x) { return a + counts[x]; });
        std::vector<uint32_t> fill(first.begin(), first.end() - 1), on_ring(c.n_expert, 0);
        for (size_t i = 0; i < n * k; ++i) {
            const uint32_t at = fill[chosen[i]]++;
            host_who[at] = (uint32_t) (i / k);
            host_weight[at] = weight[i];
            host_pair_at[i] = at < on_device ? at : ~0u;
        }
        cudaMemcpyAsync(who, host_who, n * k * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(who_weight, together ? weight.data() : host_weight, n * k * 4, cudaMemcpyHostToDevice, s);
        // The pool belongs to them until they are done: what follows here stays on this thread.
        std::vector<HyExpertHost::Job> jobs;
        for (uint32_t x : few) jobs.push_back({x, host_who + first[x], host_weight + first[x], counts[x]});
        // They also copy the first experts to pinned memory, as many as the ring holds.
        const size_t per = std::max<size_t>(1, chunk_bytes / p.blob), early = std::min(missing.size(), per * kRing);
        const int ring_first = ring_at;
        std::atomic<size_t> copied[kRing];
        for (auto& x : copied) x.store(0, std::memory_order_relaxed);
        if (early) for (const Chunk& ck : ring) if (cudaEventSynchronize(ck.used) != cudaSuccess) return false;
        std::future<void> on_cpu;                      // joins when it goes out of scope, on every way out
        if (!few.empty() || early) on_cpu = std::async(std::launch::async, [&] {
            if (!few.empty()) std::fill(host_y, host_y + n * e, 0.0f);
            host->host_sum(il, host_x, jobs.data(), jobs.size(), host_y, [&](size_t i) {
                copy_expert(il, missing[i], ring[(ring_first + i / per) % kRing].pinned + i % per * p.blob);
                copied[i / per].fetch_add(1, std::memory_order_release);
            }, early);
        });
        std::vector<uint32_t> tile_of{0};              // where the tiles of each group start: residents, then a group per chunk
        if (together) {
            uint32_t made = 0;
            auto cut_up = [&](uint32_t x, const uint8_t* w) {
                for (uint32_t t = 0; t < counts[x]; t += kExBM) host_tiles[made++] = {w, first[x] + t, std::min<uint32_t>(kExBM, counts[x] - t)};
            };
            for (uint32_t x : here) cut_up(x, resident(il, x));
            tile_of.push_back(made);
            for (size_t i = 0; i < missing.size(); ++i) {
                cut_up(missing[i], ring[(ring_first + i / per) % kRing].dev + i % per * p.blob);
                if ((i + 1) % per == 0 || i + 1 == missing.size()) tile_of.push_back(made);
            }
            cudaMemcpyAsync(tiles, host_tiles, made * sizeof(ExTile), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(pair_at, host_pair_at, n * k * 4, cudaMemcpyHostToDevice, s);
            act_to_f16_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(h, e, (uint32_t) n, reinterpret_cast<__half*>(gathered), row_scale);
        }
        const uint32_t turn = (uint32_t) (wide_cells / e);   // pairs of results that fit in w3; the others go to w4
        auto run_group = [&](size_t g, uint32_t pair, uint32_t pairs) {
            const ExTile* t = tiles + tile_of[g];
            const unsigned n_tiles = tile_of[g + 1] - tile_of[g];
            if (!n_tiles) return;
            const __half* in = reinterpret_cast<const __half*>(gathered);
            const bool same = p.code[0] == p.code[1];
            for (int part = 0; part < (same ? 1 : 2); ++part)
                ex_with_format(p.code[part], [&](auto fmt) {
                    ex_gemm_kernel<decltype(fmt)::value><<<dim3((same ? 2 : 1) * f / kExBN, n_tiles), 256, ex_smem_bytes(), s>>>(
                        t, p.at[part], p.at[1], in, row_scale, who, part ? w2 : w1, w2, ~0u, e, f);
                });
            hy_silu_mul_kernel<<<hy_grid((size_t) pairs * f), 256, 0, s>>>(w2 + (size_t) pair * f, w1 + (size_t) pair * f, (size_t) pairs * f);
            // The gate is spent: its room takes the input of the last product.
            __half* mid = reinterpret_cast<__half*>(w1);
            act_to_f16_kernel<<<pairs, 256, 256 * sizeof(float), s>>>(w2 + (size_t) pair * f, f, pairs, mid + (size_t) pair * f, pair_scale + pair);
            ex_with_format(p.code[2], [&](auto fmt) {
                ex_gemm_kernel<decltype(fmt)::value><<<dim3(e / kExBN, n_tiles), 256, ex_smem_bytes(), s>>>(
                    t, p.at[2], 0, mid, pair_scale, nullptr, w3, w4, turn, f, e);
            });
        };
        if (together) run_group(0, 0, here.empty() ? 0 : first[here.back()] + counts[here.back()]);
        else for (uint32_t x : here) if (!run(x, resident(il, x))) return false;
        // Slots change hands now: the former owners are done, the new ones are about to pass.
        std::vector<uint32_t> by_hand = counts;
        for (uint32_t x : few) by_hand[x] = 0;
        for (const HySwap& w : host->settle(il, by_hand.data(), n)) {
            if (w.out != ~0u) evict(il, w.out);
            on_ring[w.in] = 1;
        }
        size_t next = 0;
        while (next < missing.size()) {
            const size_t count = std::min(per, missing.size() - next);
            Chunk& ck = ring[ring_at];
            ring_at = (ring_at + 1) % kRing;
            if (next < early) {
                while (copied[next / per].load(std::memory_order_acquire) < count) std::this_thread::yield();
            } else {
                if (cudaEventSynchronize(ck.used) != cudaSuccess) return false;
                for (size_t i = 0; i < count; ++i) copy_expert(il, missing[next + i], ck.pinned + i * p.blob);
            }
            cudaMemcpyAsync(ck.dev, ck.pinned, count * p.blob, cudaMemcpyHostToDevice, copies);
            cudaEventRecord(ck.loaded, copies);
            cudaStreamWaitEvent(s, ck.loaded, 0);
            if (together) run_group(1 + next / per, first[missing[next]], first[missing[next + count - 1]] + counts[missing[next + count - 1]] - first[missing[next]]);
            for (size_t i = 0; i < count; ++i) {
                const uint32_t x = missing[next + i];
                if (!together && !run(x, ck.dev + i * p.blob)) return false;
                if (!on_ring[x]) continue;
                if (uint8_t* to = claim(il, x)) cudaMemcpyAsync(to, ck.dev + i * p.blob, p.blob, cudaMemcpyDeviceToDevice, s);
                else host->forget(il, x);
            }
            cudaEventRecord(ck.used, s);
            next += count;
        }
        if (together) ex_sum_kernel<<<hy_grid(n * e), 256, 0, s>>>(w3, w4, turn, pair_at, who_weight, k, e, n * e, y);
        if (on_cpu.valid()) on_cpu.get();
        if (!few.empty()) {
            cudaMemcpyAsync(gathered, host_y, n * e * sizeof(float), cudaMemcpyHostToDevice, s);
            hy_add_kernel<<<hy_grid(n * e), 256, 0, s>>>(y, gathered, n * e);
        }
        input();
        return cudaGetLastError() == cudaSuccess;
    }

    // Parts of a layer for one token, recorded the first time: a launch each instead of some thirty.
    struct Pieces { cudaGraphExec_t first = nullptr, rest = nullptr, shared = nullptr; };
    std::vector<Pieces> pieces;
    void drop_graph() override {
        HyDev::drop_graph();
        for (Pieces& g : pieces)
            for (cudaGraphExec_t* x : {&g.first, &g.rest, &g.shared}) { if (*x) cudaGraphExecDestroy(*x); *x = nullptr; }
    }
    template <typename Fn>
    bool piece(cudaGraphExec_t& exec, bool record, cudaStream_t s, Fn&& fn) {
        static const bool graphs = std::getenv("DESIREEIA_CUDA_NO_GRAPH") == nullptr;
        if (!record || !graphs) return fn();
        input();
        if (!exec) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            const bool ok = fn(), ended = cudaStreamEndCapture(s, &graph) == cudaSuccess;
            const bool made = ok && ended && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
            if (graph) cudaGraphDestroy(graph);
            if (!made) { exec = nullptr; return false; }
        }
        input();
        return cudaGraphLaunch(exec, s) == cudaSuccess;
    }

    bool layers_and_head(size_t n, size_t past, bool all, float* logits_out, cudaStream_t s, bool brief = false) override {
        const size_t e = c.n_embd;
        // Copies asked for in one step are made during the next and count from the one after, whether or not they were
        // over before: CPU and device round differently, so who computes an expert must not depend on timing.
        if (n == 1) { uploads_wait(); uploads_start(); } else { uploads_wait(); uploads_start(); uploads_wait(); }
        if (c.ngram) cudaMemcpyAsync(embedded, embedded_in, n * c.ngram_cols * sizeof(float), cudaMemcpyHostToDevice, s);
        hs_spread_kernel<<<hy_grid(n * flat()), 256, 0, s>>>(x, streams, (uint32_t) e, c.streams, n * flat());
        for (uint32_t il = 0; il < layers.size(); ++il) {
            HyDevLayer& l = layers[il];
            // What the layer before is owed, then this one up to its router. Only the index of an attention layer
            // depends on the position in a way that a recorded pass cannot follow.
            auto first = [&] {
                if (il) give_back(n, s);
                return (!l.ngram_conv || ngram_layer(l, n, s)) && mix(l.attn_mix, streams, n, true, s);
            };
            auto rest = [&] {
                if (l.m.recurrent ? !recurrent(l, n, s) : !attention(l, n, past, s)) return false;
                give_back(n, s);
                if (!mix(l.ffn_mix, streams, n, true, s) || !mm(l.m.router, h, n, routes, s)) return false;
                cudaMemcpyAsync(host_routes, routes, n * c.n_expert * sizeof(float), cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(host_x, h, n * e * sizeof(float), cudaMemcpyDeviceToHost, s);
                if (n == 1) {
                    quantize_q8_0_kernel<<<(unsigned) (e / 32), 32, 0, s>>>(h, e, exq, exs, exsum);
                }
                return true;
            };
            if (pieces.size() < layers.size()) pieces.resize(layers.size());
            Pieces& g = pieces[il];
            const bool one_token = n == 1;
            if (l.m.recurrent) {
                if (!piece(g.first, one_token, s, [&] { return first() && rest(); })) return false;
            } else {
                if (!piece(g.first, one_token, s, first) || !select(l, n, past, s)) return false;
                input();
                if (!piece(g.rest, one_token && !mask, s, rest)) return false;
            }
            cudaEventRecord(ready, s);
            if (!piece(g.shared, one_token, s, [&] { return shared_expert(l, n, s); })) return false;
            if (!(one_token ? experts_one(il, s) : experts_many(il, n, s))) return false;
        }
        give_back(n, s);
        if (n == 1) for (const HySwap& w : host->tick()) {
            evict(w.layer, w.out);
            ask(w.layer, w.in);
        }
        for (size_t t = all ? 0 : n - 1; t < n; ++t) {
            if (!mix(head_mix, streams + t * flat(), 1, false, s)) return false;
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

    bool launch_one(size_t past, uint32_t wanted, cudaStream_t s) override {
        const uint32_t vars[2] = {(uint32_t) past, wanted};
        cudaMemcpyAsync(at_pos, vars, sizeof(vars), cudaMemcpyHostToDevice, s);
        return layers_and_head(1, past, false, nullptr, s, wanted > 0);
    }

    // What is left of the VRAM goes to the experts, after the activations of a block and what the cache will grow to.
    bool open_experts(size_t n_layers) {
        const size_t e = c.n_embd;
        pools.resize(n_layers);
        size_t mean = 0, largest = 0;
        for (uint32_t il = 0; il < n_layers; ++il) {
            Pool& p = pools[il];
            p.slot.assign(c.n_expert, -1);
            for (int part = 0; part < 3; ++part) {
                size_t bytes = 0;
                p.code[part] = host->code(il, part);
                if (!p.code[part] || !host->bytes(il, 0, part, bytes)) return false;
                p.at[part] = p.blob;
                p.blob += (bytes + 255) / 256 * 256;
            }
            const uint32_t f = c.n_ff_expert;
            p.together = !std::getenv("DESIREEIA_CUDA_EXPERTS_ONE_BY_ONE") && f % 256 == 0 && e % 256 == 0 &&
                         ex_ready(p.code[0]) && ex_ready(p.code[1]) && ex_ready(p.code[2]);
            mean += p.blob / n_layers;
            largest = std::max(largest, p.blob);
        }
        chunk_bytes = std::max<size_t>(largest, (size_t) 32 << 20);
        bool ok = cudaStreamCreate(&up_stream) == cudaSuccess && cudaHostAlloc(&up_pinned, largest, cudaHostAllocDefault) == cudaSuccess &&
                  cudaStreamCreate(&copies) == cudaSuccess && cudaEventCreate(&ready) == cudaSuccess &&
                  cudaMalloc(&exq, e) == cudaSuccess && cudaMalloc(&exs, e / 32 * 4) == cudaSuccess && cudaMalloc(&exsum, e / 32 * 4) == cudaSuccess;
        for (Chunk& k : ring)
            ok = ok && cudaHostAlloc(&k.pinned, chunk_bytes, cudaHostAllocDefault) == cudaSuccess && cudaMalloc(&k.dev, chunk_bytes) == cudaSuccess &&
                 cudaEventCreate(&k.loaded) == cudaSuccess && cudaEventCreate(&k.used) == cudaSuccess;
        if (!ok) return false;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const size_t keep = 4 * arena_floats * sizeof(float) + ((size_t) 256 << 20);
        size_t budget = free_b > keep ? free_b - keep : 0;
        if (const char* mb = std::getenv("DESIREEIA_EXPERT_VRAM_MB")) budget = std::min(budget, (size_t) std::max(0ll, std::atoll(mb)) << 20);
        // Which experts are resident follows the requests served before, and so do the last digits of the results.
        const char* fixed = std::getenv("DESIREEIA_DETERMINISTIC");
        if (fixed && std::strcmp(fixed, "0") != 0 && budget / mean < n_layers * c.n_expert) budget = 0;
        host->set_slots(budget / mean);
        size_t made = 0;
        for (uint32_t il = 0; il < n_layers; ++il) {
            Pool& p = pools[il];
            const uint32_t quota = host->quota(il);
            if (!quota || cudaMalloc(&p.base, quota * p.blob) != cudaSuccess) { p.base = nullptr; cudaGetLastError(); continue; }
            for (uint32_t i = quota; i-- > 0;) p.free_slots.push_back((int32_t) i);
            made += quota;
        }
        uploader = std::thread([this] { uploads_run(); });
        host->warm();
        if (std::getenv("DESIREEIA_EXPERT_LOG"))
            std::fprintf(stderr, "experts in VRAM: %zu of %zu, %.0f MB free before\n", made, n_layers * c.n_expert, free_b / 1048576.0);
        return true;
    }
};
