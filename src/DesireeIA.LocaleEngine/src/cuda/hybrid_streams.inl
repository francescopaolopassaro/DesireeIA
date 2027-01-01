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
// Which finished blocks of positions each token reads: the `keep` with the best scores, lower numbers first on ties; the others stay
// as they are, to be read. Grid: blocks / 256, tokens.
__global__ void hs_keep_kernel(const float* __restrict__ scores, uint32_t total, uint32_t past, uint32_t pool, uint32_t keep,
                               uint8_t* __restrict__ mask, uint32_t stride) {
    const uint32_t t = blockIdx.y, b = blockIdx.x * 256 + threadIdx.x, blocks = (past + t + 1) / pool;
    if (b >= stride) return;
    bool read = true;
    if (b < blocks && blocks > keep) {
        const float* row = scores + (size_t) t * total;
        const float mine = row[b];
        uint32_t before = 0;
        for (uint32_t a = 0; a < blocks; ++a) before += row[a] > mine || (row[a] == mine && a < b);
        read = before < keep;
    }
    mask[(size_t) t * stride + b] = read;
}
// What the drafting block reads, a row per token and stream: the token that follows, then the stream.
__global__ void hs_pair_kernel(const float* __restrict__ token, const float* __restrict__ stream, float* __restrict__ out, uint32_t e,
                               uint32_t streams, size_t cells) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const size_t row = i / (2 * (size_t) e), at = i % (2 * (size_t) e);
    out[i] = at < e ? token[row / streams * e + at] : stream[row * e + at - e];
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
// score[token][block] = sum over the index heads of max(0, query . key). A warp per cached block; grid = (tokens, blocks / 8).
__global__ void __launch_bounds__(256) hs_score_kernel(const float* __restrict__ q, const float* __restrict__ norm, const float* __restrict__ freq,
                                const float* __restrict__ pooled, uint32_t pos0, uint32_t heads, uint32_t blocks, int d, int half,
                                float eps, float* __restrict__ scores) {
    __shared__ float Q[16 * 256], scale[16];
    const uint32_t t = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const float* const x = q + (size_t) t * heads * d;
    auto over_lanes = [](float v) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    };
    for (uint32_t h = warp; h < heads; h += 8) {
        float ss = 0.0f;
        for (int i = (int) lane; i < d; i += 32) ss += x[h * d + i] * x[h * d + i];
        ss = over_lanes(ss);
        if (lane == 0) scale[h] = rsqrtf(ss / (float) d + eps);
    }
    __syncthreads();
    for (uint32_t at = threadIdx.x; at < heads * d; at += 256) {
        const uint32_t h = at / d;
        const int i = (int) (at % d);
        float r = x[at] * scale[h] * norm[i];
        if (i < 2 * half) {
            const int o = i < half ? i + half : i - half;
            float sn, cs;
            sincosf((float) (pos0 + t) * freq[i % half], &sn, &cs);
            const float other = x[h * d + o] * scale[h] * norm[o];
            r = i < half ? r * cs - other * sn : r * cs + other * sn;
        }
        Q[at] = r;
    }
    __syncthreads();
    for (uint32_t b = blockIdx.y * 8 + warp; b < blocks; b += gridDim.y * 8) {
        float total = 0.0f;
        for (uint32_t h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (int i = (int) lane; i < d; i += 32) dot += Q[h * d + i] * pooled[(size_t) b * d + i];
            dot = over_lanes(dot);
            if (dot > 0.0f) total += dot;
        }
        if (lane == 0) scores[(size_t) t * blocks + b] = total;
    }
}

// Holds the stream until the host has written `turn` into said[0]. A host that never does is given up after about a second, well
// before the system resets a device that looks stuck, and said[1] tells.
__global__ void hs_wait_kernel(volatile uint32_t* said, uint32_t turn) {
    for (uint32_t i = 0; i < 700000u; ++i) if (said[0] == turn) return;
    said[1] = 1;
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
// The router's scores and the input of the experts of one token, straight to host memory: for so few bytes the copy
// engine costs more in handing over the work than in copying.
__global__ void hs_to_host_kernel(const float* __restrict__ scores, uint32_t n_scores, const float* __restrict__ x, uint32_t e,
                                  float* __restrict__ host_scores, float* __restrict__ host_x) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_scores) host_scores[i] = scores[i];
    if (i < e) host_x[i] = x[i];
}
// y [n][e] += what the experts made, [pair][e], by the weight of each pair; the pairs of a token are next to each other.
// Small lists read straight from pinned host memory: a copy would wait in line behind the experts on their way, some 5 ms a layer.
__global__ void hs_fetch_kernel(const uint32_t* __restrict__ from, uint32_t* __restrict__ to, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) to[i] = from[i];
}
static void hs_fetch(void* to, const void* from, size_t bytes, cudaStream_t s) {
    hs_fetch_kernel<<<hy_grid(bytes / 4), 256, 0, s>>>(static_cast<const uint32_t*>(from), static_cast<uint32_t*>(to), bytes / 4);
}

// y [n][e] += the rows of pinned memory that hold something: n_rows of them, listed in `rows`.
__global__ void hs_add_rows_kernel(float* __restrict__ y, const float* __restrict__ from, const uint32_t* __restrict__ rows, uint32_t e, size_t quads) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < quads; i += (size_t) gridDim.x * blockDim.x) {
        const size_t at = (size_t) rows[i / (e / 4)] * e + i % (e / 4) * 4;
        const float4 v = *reinterpret_cast<const float4*>(from + at);
        float4* const to = reinterpret_cast<float4*>(y + at);
        to->x += v.x; to->y += v.y; to->z += v.z; to->w += v.w;
    }
}

constexpr int kHsPairs = 128;                      // kHyGuess tokens of eight experts each
struct HsPairs { float w[kHsPairs]; uint8_t first[kHyGuess + 1]; };
// chosen: the weights of the `used` experts of every token, when the device chose them itself.
__global__ void hs_sum_kernel(const float* __restrict__ in, HsPairs p, uint32_t e, uint32_t cells, float* __restrict__ y, const float* __restrict__ chosen, uint32_t used) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const uint32_t t = i / e, at = i % e;
    float v = 0.0f;
    if (chosen) for (uint32_t k = t * used; k < (t + 1) * used; ++k) v += chosen[k] * in[(size_t) k * e + at];
    else for (int k = p.first[t]; k < p.first[t + 1]; ++k) v += p.w[k] * in[(size_t) k * e + at];
    y[i] += v;
}

// An expert and up to four of the inputs it multiplies: where they are, and where the products go. Unused inputs: 255.
struct HsTile { const uint8_t* w; uint8_t in[4], out[4]; };
struct HsTiles { HsTile at[kHsPairs]; };
// The experts of each token, chosen on the device as HyMulti::route does on the host: one block per token. `where` has the
// address of every expert of the layer; each pair becomes a tile of one input.
constexpr uint32_t kHsRouted = 256;                // experts of a layer at the most
struct HsRule { uint32_t experts, used; float scale; bool raw, sigmoid; };
__global__ void hs_route_kernel(const float* __restrict__ scores, const float* __restrict__ bias, const uint8_t* const* __restrict__ where,
                                HsRule r, HsTile* __restrict__ tiles, float* __restrict__ weights, uint32_t* __restrict__ picked = nullptr) {
    // picked: only the numbers of the experts, [token][used], and no tiles.
    __shared__ float p[kHsRouted], key[kHsRouted];
    __shared__ uint32_t pick[16];
    const uint32_t i = threadIdx.x, t = blockIdx.x;
    const float* row = scores + (size_t) t * r.experts;
    float most = -INFINITY;
    if (!r.sigmoid) for (uint32_t j = 0; j < r.experts; ++j) most = fmaxf(most, row[j]);
    if (i < r.experts) p[i] = r.sigmoid ? 1.0f / (1.0f + expf(-row[i])) : expf(row[i] - most);
    __syncthreads();
    float all = 1.0f;
    if (r.raw || bias) if (!r.sigmoid) { all = 0.0f; for (uint32_t j = 0; j < r.experts; ++j) all += p[j]; }
    if (i < r.experts) key[i] = bias ? p[i] / all + bias[i] : row[i];
    __syncthreads();
    if (i < r.experts) {
        uint32_t before = 0;
        for (uint32_t j = 0; j < r.experts; ++j) before += key[j] > key[i] || (key[j] == key[i] && j < i);
        if (before < r.used) pick[before] = i;
    }
    __syncthreads();
    if (i >= r.used) return;
    float sum = 0.0f;
    for (uint32_t j = 0; j < r.used; ++j) sum += p[pick[j]];
    const uint32_t pair = t * r.used + i;
    weights[pair] = p[pick[i]] / (r.raw ? all : sum) * r.scale;
    if (picked) { picked[pair] = pick[i]; return; }
    HsTile tile;
    tile.w = where[pick[i]];
    for (int j = 0; j < 4; ++j) tile.in[j] = tile.out[j] = 255;
    tile.in[0] = (uint8_t) t;
    tile.out[0] = (uint8_t) pair;
    tiles[pair] = tile;
}
// Pairs (token, expert) of each expert, one block per expert.
__global__ void hs_count_kernel(const uint32_t* __restrict__ picked, uint32_t pairs, uint32_t experts, uint32_t* __restrict__ counts) {
    __shared__ uint32_t part[8];
    uint32_t mine = 0;
    for (uint32_t i = threadIdx.x; i < pairs; i += 256) mine += picked[i] == blockIdx.x;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = mine;
    __syncthreads();
    if (threadIdx.x == 0) counts[blockIdx.x] = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
}
// The tiles of every expert, cut as experts_many does: room for n_large of the largest size, then one per expert for each of the
// other two; those that are not needed have no tokens. counts [experts] is followed by where the pairs of each expert start.
__global__ void hs_cut_kernel(uint32_t* __restrict__ counts, const uint8_t* const* __restrict__ where, uint32_t experts, uint32_t n_large,
                              ExTile* __restrict__ tiles) {
    __shared__ uint32_t first[kHsRouted + 1], large[kHsRouted + 1], many[kHsRouted];
    const uint32_t x = threadIdx.x;
    const uint32_t count = x < experts ? counts[x] : 0, rest = count % kEuMany;
    many[x] = count;
    __syncthreads();
    if (x == 0) {
        uint32_t pairs = 0, tiles_so_far = 0;
        for (uint32_t i = 0; i < experts; ++i) {
            first[i] = pairs;
            large[i] = tiles_so_far;
            pairs += many[i];
            tiles_so_far += many[i] / kEuMany + (many[i] % kEuMany > (uint32_t) kExBM);
        }
        large[experts] = tiles_so_far;
    }
    __syncthreads();
    for (uint32_t i = x; i < n_large; i += kHsRouted) if (i >= large[experts]) tiles[i] = ExTile{nullptr, 0, 0};
    if (x >= experts) return;
    counts[experts + x] = first[x];
    uint32_t to = large[x], at = 0;
    for (; at + kEuMany <= count; at += kEuMany) tiles[to++] = ExTile{where[x], first[x] + at, (uint32_t) kEuMany};
    const ExTile last{where[x], first[x] + at, rest}, none{nullptr, 0, 0};
    if (rest > (uint32_t) kExBM) tiles[to] = last;
    tiles[n_large + x] = rest > (uint32_t) kEuFew && rest <= (uint32_t) kExBM ? last : none;
    tiles[n_large + experts + x] = rest && rest <= (uint32_t) kEuFew ? last : none;
}
// The place of each pair among those of its expert, in the order of the tokens. One block per expert.
__global__ void hs_place_kernel(const uint32_t* __restrict__ picked, uint32_t pairs, uint32_t used, const uint32_t* __restrict__ first,
                                uint32_t* __restrict__ who, uint32_t* __restrict__ pair_at) {
    __shared__ uint32_t before[256];
    const uint32_t each = (pairs + 255) / 256, from = threadIdx.x * each, to = min(from + each, pairs);
    uint32_t mine = 0;
    for (uint32_t i = from; i < to; ++i) mine += picked[i] == blockIdx.x;
    before[threadIdx.x] = mine;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t sum = first[blockIdx.x];
        for (int i = 0; i < 256; ++i) { const uint32_t v = before[i]; before[i] = sum; sum += v; }
    }
    __syncthreads();
    uint32_t at = before[threadIdx.x];
    for (uint32_t i = from; i < to; ++i)
        if (picked[i] == blockIdx.x) { who[at] = i / used; pair_at[i] = at++; }
}
// grid = (rows of a matrix / (8 * R), tiles * matrices): the weights are read and unpacked once for all the inputs of a tile,
// T at the most. With one input a small R leaves registers for more blocks at once, which is what fills the memory bus.
// Matrix 0 is at off0 of the expert and goes to y0, matrix 1 likewise. Same sums as one product per input, to the bit.
template <int FMT, int T = 4, int R = 4>
__global__ void __launch_bounds__(256) hs_tile_kernel(HsTiles g, uint32_t mats, uint32_t off0, uint32_t off1, const int8_t* __restrict__ xq,
                                                      const float* __restrict__ xs, const int32_t* __restrict__ xsum, uint32_t cols, uint32_t rows,
                                                      float* __restrict__ y0, float* __restrict__ y1, const HsTile* __restrict__ made, bool own) {
    // made: the tiles, when the device made them. own: every pair has an input of its own, at the place of its output.
    constexpr bool K5 = FMT == DESIREEIA_CUDA_FMT_Q5_K, K4 = FMT == DESIREEIA_CUDA_FMT_Q4_K || K5;   // with a minimum
    HsTile tile = made ? made[blockIdx.y / mats] : g.at[blockIdx.y / mats];
    if (own) for (int t = 0; t < 4; ++t) tile.in[t] = tile.out[t];
    const bool second = blockIdx.y % mats;
    const uint32_t row0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32, nb = cols / 32;
    if (!tile.w) {                                     // an expert that is not here: somebody else adds its part
        if (lane == 0) for (int r = 0; r < R; ++r) (second ? y1 : y0)[(size_t) tile.out[0] * rows + row0 + r] = 0.0f;
        return;
    }
    const uint8_t* w = tile.w + (second ? off1 : off0);
    int count = 1;
    while (count < T && tile.in[count] != 255) ++count;
    float acc[T][R];
    #pragma unroll
    for (int t = 0; t < T; ++t)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.0f;
    if constexpr (FMT == DESIREEIA_CUDA_FMT_Q6_K) {
        for (uint32_t u = lane; u < nb / 2; u += 32) {
            Q6Column c[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) c[r] = q6k_column(w + (size_t) (row0 + r) * (nb / 8) * 210, u);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= count) continue;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t at = (size_t) tile.in[t] * nb + (u >> 1) * 4 + j;
                    const int4 a = reinterpret_cast<const int4*>(xq + at * 32)[u & 1];
                    const float x = xs[at];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int d = desireeia_dp4a(c[r].q[j][0], a.x, 0);
                        d = desireeia_dp4a(c[r].q[j][1], a.y, d);
                        d = desireeia_dp4a(c[r].q[j][2], a.z, d);
                        d = desireeia_dp4a(c[r].q[j][3], a.w, d);
                        acc[t][r] += x * c[r].d * (float) (c[r].scale[j] * d);
                    }
                }
            }
        }
    } else {
    for (uint32_t sub = lane; sub < nb; sub += 32) {
        int q[R][8];
        float s0[R], s1[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (K4) {
                const uint8_t* b = w + ((size_t) (row0 + r) * (nb / 8) + sub / 8) * (K5 ? 176 : 144);
                const int j = (int) (sub % 8);
                const int4 h = *reinterpret_cast<const int4*>(b);
                const int4* q4 = reinterpret_cast<const int4*>(b + (K5 ? 48 : 16)) + (j / 2) * 2;
                const int4 qa = q4[0], qb = q4[1];
                const int v[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
                #pragma unroll
                for (int k = 0; k < 8; ++k) q[r][k] = (v[k] >> (4 * (j & 1))) & 0x0F0F0F0F;
                if constexpr (K5) {
                    const int4* h4 = reinterpret_cast<const int4*>(b + 16);
                    const int4 ha = h4[0], hb = h4[1];
                    const int u[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) q[r][k] |= ((u[k] >> j) & 0x01010101) << 4;
                }
                const uint32_t f = (uint32_t) h.y, m = (uint32_t) h.z, l = (uint32_t) h.w;
                const int at = 8 * (j & 3);
                uint32_t sc, mn;
                if (j < 4) { sc = (f >> at) & 63u; mn = (m >> at) & 63u; }
                else {
                    const uint32_t low = (l >> at) & 255u;
                    sc = (low & 15u) | (((f >> at) & 0xC0u) >> 2);
                    mn = (low >> 4) | (((m >> at) & 0xC0u) >> 2);
                }
                s0[r] = __half2float(reinterpret_cast<const __half*>(b)[0]) * (float) sc;
                s1[r] = __half2float(reinterpret_cast<const __half*>(b)[1]) * (float) mn;
            } else {
                iq_dev::read_sub<FMT>(w + ((size_t) (row0 + r) * (nb / iq_dev::subs<FMT>()) + sub / iq_dev::subs<FMT>()) * iq_dev::block_bytes<FMT>(),
                                      (int) (sub % iq_dev::subs<FMT>()), q[r], s0[r], s1[r]);
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t >= count) continue;
            const size_t at = (size_t) tile.in[t] * nb + sub;
            const int4* a4 = reinterpret_cast<const int4*>(xq + at * 32);
            const int4 a0 = a4[0], a1 = a4[1];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float x = xs[at], total = K4 ? (float) xsum[at] : 0.0f;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int d0 = 0, d1 = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    d0 = desireeia_dp4a(q[r][k], a[k], d0);
                    d1 = desireeia_dp4a(q[r][k + 4], a[k + 4], d1);
                }
                acc[t][r] += K4 ? x * (s0[r] * (float) (d0 + d1) - s1[r] * total) : x * (s0[r] * (float) d0 + s1[r] * (float) d1);
            }
        }
    }
    }
    float* const y = second ? y1 : y0;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= count) continue;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[t][r] += __shfl_xor_sync(0xffffffffu, acc[t][r], o);
            if (lane == 0) y[(size_t) tile.out[t] * rows + row0 + r] = acc[t][r];
        }
    }
}

} // namespace

struct HyMulti : HyDev {
    HyDevMix head_mix;
    uint32_t stack = 0;                               // layers of the model proper: a drafting block may follow them
    // The drafting block has a cache of its own, whose first position is `base` of the text: it only needs the latest part of it.
    // `rows` are the streams the model left at the latest positions, [from, from + count); those before `done` have been read.
    struct Drafter {
        float* rows = nullptr;
        size_t from = 0, count = 0, base = 0, done = 0, last = 0;
        HyMat join;
        float *token_norm = nullptr, *stream_norm = nullptr;
        HyDevMix head;
    } drafter;
    bool drafting = false;
    static constexpr size_t kDraftTail = 1024, kDraftRows = kDraftTail + 256;   // of a long block the positions kept, and the room for them
    // The text goes on differently from position p. What was read at p - 1 included the token at p.
    void draft_cut(size_t p) {
        Drafter& d = drafter;
        d.count = p > d.from ? std::min(d.count, p - d.from) : 0;
        d.done = std::min(d.done, p ? p - 1 : 0);
        if (d.done < d.base) d.base = d.done;
    }
    void draft_keep(size_t n, size_t past, cudaStream_t s) {
        Drafter& d = drafter;
        if (!d.rows) return;
        if (past < d.from + d.count || past < d.done) draft_cut(past);
        const size_t skip = n > kDraftRows ? n - kDraftRows : 0;
        if (skip || past != d.from + d.count) d.count = 0;
        n -= skip;
        if (!d.count) d.from = past + skip;
        if (d.count + n > kDraftRows) {               // the oldest go
            const size_t stay = std::min(d.count / 2, kDraftRows - n);
            cudaMemcpyAsync(d.rows, d.rows + (d.count - stay) * flat(), stay * flat() * sizeof(float), cudaMemcpyDeviceToDevice, s);
            d.from += d.count - stay;
            d.count = stay;
        }
        cudaMemcpyAsync(d.rows + d.count * flat(), streams + skip * flat(), n * flat() * sizeof(float), cudaMemcpyDeviceToDevice, s);
        d.count += n;
    }
    size_t draft_from(size_t past) {
        Drafter& d = drafter;
        if (!d.rows || !past) return past;
        draft_cut(past);
        if (!d.count || d.from + d.count != past) return past;
        if (d.done < d.from || d.done <= d.base) d.base = d.done = d.from;
        return d.done;
    }
    // The guess is looked for among the first `words` tokens of the vocabulary; 0: among all.
    bool draft(const float* x_in, size_t n, size_t at, bool chained, uint32_t words, int32_t& token, float& sure) {
        Drafter& d = drafter;
        slot_use(0);
        cudaStream_t s = scratch_stream();
        const size_t e = c.n_embd;
        if (!d.rows || !n || at < d.base || !reserve(n) || !reserve_kv(at + n + 1, at + n, s)) return false;
        if (!few_ready() || (!best && !claim_memory(&best, (kBestTops + kBestCells) * 4)) ||
            (!best_host && cudaHostAlloc((void**) &best_host, kBestCells * 4, cudaHostAllocDefault) != cudaSuccess)) return false;
        constexpr uint32_t kWanted = 8;
        const uint32_t vars[2] = {(uint32_t) (at - d.base), kWanted};
        cudaMemcpyAsync(at_pos, vars, sizeof(vars), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(x, x_in, n * e * sizeof(float), cudaMemcpyHostToDevice, s);
        const float* const from = chained ? streams + d.last * flat() : d.rows + (at - d.from) * flat();
        // The pairs take twice the room of the streams: in slices, or they would run over the experts that w1 holds past kLendFrom.
        constexpr size_t kSlice = 128;
        static_assert(2 * kSlice <= kLendFrom, "the pairs of a slice must stay clear of the experts");
        for (size_t t = 0; t < n; t += kSlice) {
            const size_t now = std::min(kSlice, n - t), rows_n = now * c.streams;
            hs_norm_kernel<<<(unsigned) rows_n, 256, 0, s>>>(from + t * flat(), d.stream_norm, normed, (uint32_t) e, c.streams, c.eps);
            rms_norm_kernel<<<(unsigned) now, 256, 256 * sizeof(float), s>>>(x + t * e, d.token_norm, h, (uint32_t) e, c.eps);
            hs_pair_kernel<<<hy_grid(rows_n * 2 * e), 256, 0, s>>>(h, normed, w1, (uint32_t) e, c.streams, rows_n * 2 * e);
            input();
            if (!mm(d.join, w1, rows_n, streams + t * flat(), s)) return false;
        }
        drafting = true;
        bool ok = layers_and_head(n, at - d.base, false, nullptr, s);
        drafting = false;
        d.last = n - 1;
        ok = ok && mix(d.head, streams + d.last * flat(), 1, false, s);
        if (!ok) return false;
        const uint32_t* got_ids = nullptr;
        const float* got = nullptr;
        uint32_t found = 0;
        quantize_q8_0_kernel<<<head.cols / 32, 32, 0, s>>>(h, head.cols, xq, xs, xsum);
        quantized = true;
        HyMat part = head;
        if (words && words < head.rows) part.rows = words;
        if (head_bits) {
            short_head(s, part.rows);
            cudaMemcpyAsync(&found, work, sizeof(found), cudaMemcpyDeviceToHost, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) return false;
            if (found >= kWanted && found <= kHyCandidates) {
                cudaMemcpyAsync(host_ids.data(), ids, found * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(host_values.data(), values, found * 4, cudaMemcpyDeviceToHost, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) return false;
            }
            got_ids = host_ids.data();
            got = host_values.data();
        }
        if (!head_bits || found < kWanted || found > kHyCandidates) {   // no useful bound this time: the whole product, on the same input
            if (!mm(part, h, 1, logits_few, s)) return false;
            best_wanted = kWanted;
            best_few(1, s, part.rows);
            best_wanted = 0;
            if (cudaStreamSynchronize(s) != cudaSuccess) return false;
            found = best_host[0];
            got_ids = best_host + kHyGuess * (kHyBins + 1);
            got = reinterpret_cast<const float*>(got_ids + kHyGuess * kHyBest);
            if (found > kHyBest) found = 0;
        }
        input();
        if (cudaGetLastError() != cudaSuccess) return false;
        if (!chained) d.done = at + n;
        token = -1;
        sure = 0.0f;
        if (!found) return true;                      // nothing stands out
        uint32_t top = 0;
        for (uint32_t i = 1; i < found; ++i) if (got[i] > got[top] || (got[i] == got[top] && got_ids[i] < got_ids[top])) top = i;
        float all = 0.0f;
        for (uint32_t i = 0; i < found; ++i) all += std::exp(got[i] - got[top]);
        token = (int32_t) got_ids[top];
        sure = 1.0f / all;
        return true;
    }
    HyExpertHost* host = nullptr;
    const float* embedded_in = nullptr;               // n-gram rows of the block, host memory
    std::function<void()> embedded_later;             // waits for them, when they are still being read
    float* host_chosen = nullptr;                     // weights of the experts, [token][n_used]
    float *streams = nullptr, *normed = nullptr, *share = nullptr, *embedded = nullptr, *routes = nullptr, *gathered = nullptr;
    size_t wide_cap = 0;
    // the experts of a block in one launch
    ExTile *tiles = nullptr, *host_tiles = nullptr;
    uint32_t *picked = nullptr, *counted = nullptr;     // when the device chooses the experts of a block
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
    uint32_t *host_who = nullptr, *host_rows = nullptr;
    size_t pinned_cap = 0;
    // resident experts: one pool per layer, slots of that layer's expert size
    struct Pool { uint8_t* base = nullptr; size_t blob = 0; size_t at[3] = {}; int code[3] = {}; bool together = false, many = false, halves = false; std::vector<int32_t> slot; std::vector<int32_t> free_slots;
                  uint32_t own = 0; std::vector<uint8_t*> lent; };   // slots from `own` on are in `lent`
    std::vector<Pool> pools;
    // experts on their way through the device: a ring of chunks
    static constexpr int kRing = 3;
    struct Chunk { uint8_t *pinned = nullptr, *dev = nullptr; cudaEvent_t loaded = nullptr, used = nullptr; };
    Chunk ring[kRing];
    size_t chunk_bytes = 0;
    int ring_at = 0;
    // For the blocks of a prompt the same memory is cut fine: the device starts on the first experts while the others are
    // still on the bus.
    static constexpr size_t kFineBytes = (size_t) 4 << 20;
    std::vector<Chunk> fine;
    size_t fine_bytes = 0;
    int fine_at = 0;
    bool on_fine = false;
    // Whoever turns from one cut to the other waits until nothing of the former is in use.
    bool turn_to(bool to_fine) {
        if (to_fine == on_fine) return true;
        on_fine = to_fine;
        if (to_fine) { for (Chunk& ck : ring) if (!idle(ck)) return false; }
        else for (Chunk& ck : fine) if (!idle(ck)) return false;
        return true;
    }
    int next_fine(int by = 1) const { return (int) ((size_t) (fine_at + by) % fine.size()); }
    cudaStream_t copies = nullptr;
    cudaEvent_t ready = nullptr;
    cudaStream_t back = nullptr;                       // to the host, while the device goes on
    cudaEvent_t inputs_there = nullptr;
    std::vector<float> scores;
    uint8_t* mask_dev = nullptr;
    size_t mask_cap = 0, score_cap = 0;
    float* score_dev = nullptr;

    void free_wide() {
        for (float** p : {&streams, &normed, &share, &embedded, &routes, &gathered, &who_weight}) { if (*p) cudaFree(*p); *p = nullptr; }
        if (who) cudaFree(who);
        who = nullptr;
        for (void* p : {(void*) tiles, (void*) pair_at, (void*) row_scale, (void*) pair_scale, (void*) picked, (void*) counted}) if (p) cudaFree(p);
        for (void* p : {(void*) host_tiles, (void*) host_pair_at}) if (p) cudaFreeHost(p);
        tiles = host_tiles = nullptr; pair_at = host_pair_at = picked = counted = nullptr; row_scale = pair_scale = nullptr;
        for (float** p : {&host_routes, &host_x, &host_y, &host_weight, &host_chosen}) { if (*p) cudaFreeHost(*p); *p = nullptr; }
        if (host_who) cudaFreeHost(host_who);
        if (host_rows) cudaFreeHost(host_rows);
        host_who = host_rows = nullptr;
        wide_cap = 0;
    }
    ~HyMulti() override {
        slot_use(0);
        cudaDeviceSynchronize();
        close_lander();
        if (here_at) cudaFreeHost(here_at);
        if (said) cudaFreeHost((void*) said);
        drop_graph();
        free_wide();
        for (Pool& p : pools) if (p.base) cudaFree(p.base);
        for (Chunk& k : fine) {                        // their memory is that of the ring
            if (k.loaded) cudaEventDestroy(k.loaded);
            if (k.used) cudaEventDestroy(k.used);
        }
        for (Chunk& k : ring) {
            if (k.pinned) cudaFreeHost(k.pinned);
            if (k.dev) cudaFree(k.dev);
            if (k.loaded) cudaEventDestroy(k.loaded);
            if (k.used) cudaEventDestroy(k.used);
        }
        if (exq) cudaFree(exq);
        for (cudaEvent_t x : soon.came) if (x) cudaEventDestroy(x);
        if (host_next) cudaFreeHost(host_next);
        if (exs) cudaFree(exs);
        if (exsum) cudaFree(exsum);
        if (mask_dev) cudaFree(mask_dev);
        if (score_dev) cudaFree(score_dev);
        if (copies) cudaStreamDestroy(copies);
        if (ready) cudaEventDestroy(ready);
        if (inputs_there) cudaEventDestroy(inputs_there);
        if (back) cudaStreamDestroy(back);
        for (cudaEvent_t g : on_way) if (g) cudaEventDestroy(g);
    }
    size_t tile_room(size_t n) const { return n * c.n_used / kExBM + 2 * c.n_expert; }
    size_t flat() const { return (size_t) c.streams * c.n_embd; }

    bool reserve(size_t n) override {
        if (n > cap && !pools.empty()) {               // the buffers are about to move
            lend(false);
            for (Pool& p : pools) p.lent.clear();
        }
        if (!HyDev::reserve(n)) return false;
        if (wide_cap >= cap) return true;
        free_wide();
        const size_t m = cap, e = c.n_embd;
        auto al = [&](auto** p, size_t cells) { return cudaMalloc((void**) p, cells * 4) == cudaSuccess; };
        auto pin = [&](auto** p, size_t cells) { return cudaHostAlloc((void**) p, cells * 4, cudaHostAllocDefault) == cudaSuccess; };
        const bool ok = al(&streams, m * flat()) && al(&normed, m * flat()) && al(&share, m * c.streams) &&
                        al(&embedded, m * std::max<size_t>(c.ngram_cols, 1)) && al(&routes, m * c.n_expert) && al(&gathered, m * e) &&
                        al(&who, m * c.n_used) && al(&who_weight, m * c.n_used) && pin(&host_routes, m * c.n_expert) &&
                        pin(&host_x, m * e) && pin(&host_y, m * e) && pin(&host_weight, m * c.n_used) && pin(&host_who, m * c.n_used) && pin(&host_rows, m) &&
                        pin(&host_chosen, m * c.n_used) &&
                        al(&row_scale, m) && al(&pair_scale, m * c.n_used) && al(&pair_at, m * c.n_used) && al(&picked, m * c.n_used) && al(&counted, 2 * c.n_expert) && pin(&host_pair_at, m * c.n_used) &&
                        al(&tiles, tile_room(m) * (sizeof(ExTile) / 4)) && pin(&host_tiles, tile_room(m) * (sizeof(ExTile) / 4));
        if (!ok) { free_wide(); return false; }
        wide_cap = m;
        return true;
    }

    // x [n][streams][e] -> h [n][e] and what each stream takes back of the sublayer.
    // From the streams to the input of a sublayer, a few tokens at a time: what lies between is several times larger than
    // either and stays in the cache of the device. With `give`, the streams first take back what the sublayer before made.
    bool feed_next = false;                          // every reader of the next h takes its FP16 form
    bool mix(const HyDevMix& m, float* from, size_t n, bool with_share, cudaStream_t s, bool give = false) {
        const uint32_t e = c.n_embd, st = c.streams, rank = c.mix_rank;
        feed_only = false;
        if (c.plain) {
            if (n == 1 && e % 32 == 0 && e <= (uint32_t) (kDecNormThreads * kDecNormMaxV)) {
                launch_dec_norm(s, e, c.eps, from, (const float*) (give ? y : nullptr), (const float*) nullptr, m.norm, h, xq, xs, xsum);
                quantized = true;
                converted = false;
                return true;
            }
            const uint32_t padded = (uint32_t) ((n + kGemmBM - 1) / kGemmBM * kGemmBM);
            if (n >= kFew && tc_grow((void**) &g_tc.a, g_tc.a_cap, (size_t) padded * e * sizeof(__half)) &&
                tc_grow((void**) &g_tc.scale, g_tc.scale_cap, (size_t) padded * sizeof(float))) {
                // What the tensor cores read comes straight from the norm.
                if (feed_next && e <= 8192) {
                    norm_feed_kernel<<<padded, 256, (e + 256) * sizeof(float), s>>>(from, nullptr, give ? y : nullptr, m.norm, g_tc.a, g_tc.scale, e, c.eps, (uint32_t) n);
                    g_tc.f16_in = converted = feed_only = true;
                    g_tc.i8_in = quantized = false;
                    return true;
                }
                if (give) rms_norm_f16_kernel<true><<<padded, 256, 256 * sizeof(float), s>>>(from, y, m.norm, h, g_tc.a, g_tc.scale, e, c.eps, (uint32_t) n);
                else rms_norm_f16_kernel<false><<<padded, 256, 256 * sizeof(float), s>>>(from, nullptr, m.norm, h, g_tc.a, g_tc.scale, e, c.eps, (uint32_t) n);
                g_tc.f16_in = converted = true;
                g_tc.i8_in = quantized = false;
                return true;
            }
            if (give) give_back(n, s);
            rms_norm_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(from, m.norm, h, e, c.eps);
            input();
            return true;
        }
        if (n > kHyGuess && with_share && n * st * rank <= work_cells() && sm_ready(m.m, e, st, rank)) {
            sm_mix(m.m, m.norm, from, give ? y : nullptr, share, (uint32_t) n, e, st, rank, c.eps, reinterpret_cast<__half*>(normed), w1, w2,
                   reinterpret_cast<__half*>(w3), w5, h, s);
            input();
            return true;
        }
        for (size_t t = 0; t < n;) {
            size_t now = std::min(kMixSlice, n - t);
            if (n - t - now < 8) now = n - t;          // no tail too short for the batch kernels
            float* const x = from + t * flat();
            float* const parts = share + t * st;
            if (give) hs_give_kernel<<<hy_grid(now * flat()), 256, 0, s>>>(x, y + t * e, parts, e, st, now * flat());
            hs_norm_kernel<<<(unsigned) (now * st), 256, 0, s>>>(x, m.norm, normed, e, st, c.eps);
            input();
            if (!mm(m.m.down, normed, now, w1, s)) return false;
            if (!m.m.joined && with_share && !mm(m.m.inject, normed, now, w2, s)) return false;
            const float* inject = m.m.joined ? nullptr : w2;
            hs_low_kernel<<<hy_grid(now * (rank + st)), 256, 0, s>>>(w1, inject, rank, st, (uint32_t) now, w3, with_share ? parts : nullptr);
            input();
            if (!mm(m.m.up, w3, now, w4, s)) return false;
            hs_combine_kernel<<<hy_grid(now * e), 256, 0, s>>>(normed, w4, e, st, now * e, h + t * e);
            t += now;
        }
        input();
        return true;
    }
    static constexpr size_t kMixSlice = 256;              // tokens
    void give_back(size_t n, cudaStream_t s) {
        if (c.plain) { hy_add_kernel<<<hy_grid(n * flat()), 256, 0, s>>>(streams, y, n * flat()); return; }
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
        if (noting) cudaMemcpyAsync(note(layers.size(), 0), w4, n * f * sizeof(float), cudaMemcpyDeviceToDevice, s);
        hs_ngram_past_kernel<<<hy_grid((size_t) hist * f), 256, 0, s>>>(w4, history, hist, f, (uint32_t) n, tail);
        cudaMemcpyAsync(history, tail, bytes, cudaMemcpyDeviceToDevice, s);
        return true;
    }
    float* tail = nullptr;                            // room for one history
    bool replay(size_t n, cudaStream_t s) override {
        const uint32_t f = (uint32_t) flat(), hist = (c.ngram_taps - 1) * c.ngram;
        for (HyDevLayer& l : layers) {
            if (!l.ngram_conv) continue;
            hs_ngram_past_kernel<<<hy_grid((size_t) hist * f), 256, 0, s>>>(note(layers.size(), 0), arena + l.ngram_at, hist, f, (uint32_t) n, tail);
            cudaMemcpyAsync(arena + l.ngram_at, tail, (size_t) hist * f * sizeof(float), cudaMemcpyDeviceToDevice, s);
        }
        return HyDev::replay(n, s);
    }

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
        hs_score_kernel<<<dim3((unsigned) n, std::min<unsigned>((total + 7) / 8, 128)), 256, 0, s>>>(w1, l.index_q_norm, freq, l.index_pooled, (uint32_t) past,
                                                                               c.idx_heads, total, (int) id, (int) half, c.eps, score_dev);
        if (few(n) && total <= 16384) {                // no reason to wait for the host
            hs_keep_kernel<<<dim3((unsigned) ((stride + 255) / 256), (unsigned) n), 256, 0, s>>>(score_dev, total, (uint32_t) past, pool, keep, mask_dev, (uint32_t) stride);
            mask = mask_dev;
            mask_stride = (uint32_t) stride;
            return true;
        }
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
        if (!l.m.up.w) return cudaMemsetAsync(y, 0, n * c.n_embd * sizeof(float), s) == cudaSuccess;
        const size_t cells = n * l.m.up.rows;          // a layer without experts is as wide as it likes
        if (!mm_group(ms, outs, 2, n, s) || (l.m.shared_gate.w && !mm(l.m.shared_gate, h, n, w5, s))) return false;
        hy_silu_mul_kernel<<<hy_grid(cells), 256, 0, s>>>(w2, w1, cells);
        input();
        if (!mm(l.m.down, w2, n, y, s)) return false;
        if (l.m.shared_gate.w) hs_open_kernel<<<hy_grid(n * c.n_embd), 256, 0, s>>>(y, w5, c.n_embd, n * c.n_embd);
        input();
        return true;
    }

    const uint8_t* resident(uint32_t il, uint32_t e) const {
        const Pool& p = pools[il];
        return p.base && p.slot[e] >= 0 ? slot_at(p, p.slot[e]) : nullptr;
    }
    static uint8_t* slot_at(const Pool& p, int32_t slot) {
        return (uint32_t) slot < p.own ? p.base + (size_t) slot * p.blob : p.lent[slot - p.own];
    }
    // Only a long block needs all of w1 to w5. The rest of the time what lies beyond kLendFrom tokens holds experts; a
    // long block takes it back, and its slots are free again at the next short one. Work on the device follows the
    // order of the stream, so nothing has to wait.
    static constexpr size_t kLendFrom = 512;
    bool lending = false;
    // Results of the experts each of w1 to w5 has room for: FP16 ones take half of a float.
    size_t pair_cells(const Pool& p) const { return p.halves ? 2 * work_cells() : work_cells(); }
    size_t work_cells() const { return lending ? kLendFrom * (wide_cells / cap) : wide_cells; }
    void lend(bool on) {
        if (on == lending) return;
        lending = on;
        for (uint32_t il = 0; il < pools.size(); ++il) {
            Pool& p = pools[il];
            if (!p.base || p.lent.empty()) continue;
            if (on) for (size_t i = p.lent.size(); i-- > 0;) p.free_slots.insert(p.free_slots.begin(), (int32_t) (p.own + i));
            else {
                for (uint32_t e = 0; e < c.n_expert; ++e)
                    if (p.slot[e] >= (int32_t) p.own) { p.slot[e] = -1; host->forget(il, e); }
                p.free_slots.erase(std::remove_if(p.free_slots.begin(), p.free_slots.end(), [&](int32_t i) { return i >= (int32_t) p.own; }),
                                   p.free_slots.end());
            }
            host->withhold(il, on ? 0 : (uint32_t) p.lent.size());
        }
    }
    // The passage of experts through VRAM; it is not needed while all of them live there.
    bool ring_on_device(bool on) {
        for (Chunk& k : ring) {
            if (on && !k.dev && cudaMalloc(&k.dev, chunk_bytes) != cudaSuccess) { k.dev = nullptr; cudaGetLastError(); return false; }
            if (!on && k.dev) { cudaFree(k.dev); k.dev = nullptr; }
        }
        const size_t each = fine.size() / kRing;
        for (size_t i = 0; on && i < fine.size(); ++i) fine[i].dev = ring[i / each].dev + i % each * fine_bytes;
        return true;
    }
    // The experts of one layer make room for the cache; they are computed on the CPU from then on.
    bool give_memory() override {
        for (uint32_t il = (uint32_t) pools.size(); il-- > 0;) {
            Pool& p = pools[il];
            if (!p.base) continue;
            if (!all_landed(scratch_stream())) return false;
            cudaDeviceSynchronize();
            if (all_here) { all_here = false; drop_graph(); if (!open_choice()) return false; }
            cudaFree(p.base);
            p.base = nullptr;
            if (!ring_on_device(true)) return false;
            p.free_slots.clear();
            for (uint32_t e = 0; e < c.n_expert; ++e)
                if (p.slot[e] >= 0) { p.slot[e] = -1; host->forget(il, e); }
            return true;
        }
        return false;
    }
    void evict(uint32_t il, uint32_t e) {
        Pool& p = pools[il];
        if (p.slot[e] >= 0) { p.free_slots.push_back(p.slot[e]); p.slot[e] = -1; }
    }
    // A slot for this expert, or null.
    uint8_t* claim(uint32_t il, uint32_t e) {
        Pool& p = pools[il];
        if (!p.base || p.free_slots.empty()) return nullptr;
        p.slot[e] = p.free_slots.back();
        p.free_slots.pop_back();
        return slot_at(p, p.slot[e]);
    }
    void copy_expert(uint32_t il, uint32_t e, uint8_t* to) const {
        for (int part = 0; part < 3; ++part) {
            size_t bytes = 0;
            const uint8_t* from = host->bytes(il, e, part, bytes);
            std::memcpy(to + pools[il].at[part], from, bytes);
        }
    }
    // The best n_used experts of a token and their weights, as the host does it.
    void route(uint32_t il, const float* row, uint32_t* chosen, float* weight, std::vector<uint32_t>& order) const {
        order.resize(c.n_expert);
        for (uint32_t i = 0; i < c.n_expert; ++i) order[i] = i;
        const float* const bias = layers[il].m.router_bias;
        if (bias || c.raw_weights || c.sigmoid_router) {
            // Scores of every expert first; the bias moves the choice and not the weights.
            thread_local std::vector<float> score;
            score.assign(row, row + c.n_expert);
            if (c.sigmoid_router) for (float& v : score) v = 1.0f / (1.0f + std::exp(-v));
            else {
                const float most = *std::max_element(score.begin(), score.end());
                float all = 0.0f;
                for (float& v : score) all += v = std::exp(v - most);
                for (float& v : score) v /= all;
            }
            const std::vector<float>& sc = score;
            auto key = [&](uint32_t i) { const float v = bias ? sc[i] + bias[i] : sc[i]; return v == v ? v : -INFINITY; };
            std::partial_sort(order.begin(), order.begin() + c.n_used, order.end(), [&](uint32_t a, uint32_t b) {
                const float x = key(a), y = key(b);
                return x != y ? x > y : a < b;
            });
            float sum = 0.0f;
            for (uint32_t j = 0; j < c.n_used; ++j) sum += sc[order[j]];
            const float by = (c.raw_weights || sum <= 1e-9f ? 1.0f : 1.0f / sum) * (c.weight_scale != 0.0f ? c.weight_scale : 1.0f);
            for (uint32_t j = 0; j < c.n_used; ++j) { chosen[j] = order[j]; weight[j] = sc[order[j]] * by; }
            return;
        }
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

    // Experts of a few tokens: the resident ones here, the others on the CPU meanwhile or on their way through the ring.
    bool idle(Chunk& ck) { return cudaEventSynchronize(ck.used) == cudaSuccess && cudaEventSynchronize(ck.loaded) == cudaSuccess; }
    // The experts every position used, [position][layer][n_used], and the earlier positions that resemble the tokens of the next block.
    // The router of the next layer reads the input of the experts of this one: what it says early is mostly what it says in its turn.
    // `drift` is how far the two are on average, by layer and expert.
    float* host_next = nullptr;   // [kHyGuess][n_expert]
    std::vector<float> guess, drift;
    uint32_t guess_for = ~0u;                          // the layer `guess` speaks of
    size_t guess_n = 0;
    std::vector<uint32_t> met;                         // per layer: tokens behind its drift
    bool foresees(uint32_t il, size_t n) const {
        return host_next && !chooses_here(n) && n > 1 && few(n) && il + 1 < stack && layers[il + 1].m.router.w && !layers[il + 1].m.router_bias;
    }
    std::vector<float> trips;
    static double weight_bytes(const HyMat& m) {
        double each = m.format == DESIREEIA_CUDA_FMT_F32 ? 4.0 : 34.0 / 32;
        ex_with_format(m.format, [&](auto fmt) { each = (double) ex_block_bytes<decltype(fmt)::value>() / ex_block_weights<decltype(fmt)::value>(); });
        return m.w ? each * m.rows * m.cols : 0.0;
    }
    void count_trips() {
        double memory = 0.0;
        const double link = link_speed(&memory);
        trips.assign(layers.size(), 0.0f);
        if (memory <= 0.0) return;
        for (size_t il = 0; il < layers.size(); ++il) {
            const HyLayer& m = layers[il].m;
            double b = 0.0;
            for (const HyMat* x : {&m.qkv, &m.z, &m.beta, &m.alpha, &m.q, &m.k, &m.v, &m.out, &m.index_q, &m.index_k, &m.attn_mix.down, &m.attn_mix.inject,
                                   &m.attn_mix.up, &m.ffn_mix.down, &m.ffn_mix.inject, &m.ffn_mix.up, &m.ngram_key, &m.ngram_value}) b += weight_bytes(*x);
            if (pools[il].blob) trips[il] = (float) (b / memory * link * 0.8 / (double) pools[il].blob);
        }
        if (std::getenv("DESIREEIA_EXPERT_LOG")) {
            std::fprintf(stderr, "memory %.0f GB/s, bus %.1f; experts a layer leaves room for:", memory, link);
            for (float x : trips) std::fprintf(stderr, " %.2f", x);
            std::fprintf(stderr, "\n");
        }
    }
    void hear(uint32_t il, size_t n) {                 // the routes of layer il are on the host, with the guess for the next
        const uint32_t x = c.n_expert;
        if (guess_for == il && guess_n == n) {
            for (size_t t = 0; t < n; ++t) {
                const float by = 1.0f / (float) std::min(++met[il], 64u);
                float* const d = drift.data() + (size_t) il * x;
                for (uint32_t i = 0; i < x; ++i) d[i] += by * (host_routes[t * x + i] - guess[t * x + i] - d[i]);
            }
        }
        guess_for = ~0u;
        if (!foresees(il, n)) return;
        guess.assign(host_next, host_next + n * x);
        guess_for = il + 1;
        guess_n = n;
    }
    std::vector<uint8_t> seen;
    std::vector<int32_t> resembling;
    size_t block_past = 0;
    void remember(uint32_t il, size_t t, const uint32_t* chosen) {
        if (c.n_expert > 256) return;
        const size_t row = layers.size() * c.n_used, need = (block_past + t + 1) * row;
        if (seen.size() < need) seen.resize(std::max(need, seen.size() * 2));
        for (uint32_t j = 0; j < c.n_used; ++j) seen[(block_past + t) * row + il * c.n_used + j] = (uint8_t) chosen[j];
    }
    static constexpr int kSoon = 4;                    // more would not arrive before the router
    struct Soon { uint32_t who[kSoon]; int count = 0; Chunk* ck = nullptr; cudaEvent_t came[kSoon] = {}; } soon;
    // An expert that earns a slot in a pass of a few tokens is computed by the CPU this once and goes to its slot later, while
    // the device is busy with the next layer: nothing waits for it. Who gets a slot is decided before, so timing changes nothing.
    struct Landing { uint32_t layer, expert; uint8_t* to; };
    static constexpr int kRooms = 8;
    struct Lander {
        uint8_t* pinned = nullptr;
        size_t blob = 0;
        int at = 0;
        cudaEvent_t taken[kRooms] = {}, spent = nullptr, last = nullptr;
        std::vector<cudaEvent_t> there;                // per layer: its latest copies are in place
        std::vector<uint8_t> fresh;                    // per layer: `there` has not been waited for
        std::vector<Landing> queue;
        float credit = 0.0f;                           // experts the bus has had room for and has not carried
        bool any = false;
    } lander;
    bool open_lander(size_t blob) {
        Lander& a = lander;
        a.blob = blob;
        a.there.assign(pools.size(), nullptr);
        a.fresh.assign(pools.size(), 0);
        bool ok = cudaHostAlloc((void**) &a.pinned, blob * kRooms, cudaHostAllocDefault) == cudaSuccess && cudaEventCreate(&a.spent) == cudaSuccess && cudaEventCreate(&a.last) == cudaSuccess;
        for (cudaEvent_t& x : a.taken) ok = ok && cudaEventCreate(&x) == cudaSuccess;
        for (cudaEvent_t& x : a.there) ok = ok && cudaEventCreate(&x) == cudaSuccess;
        return ok;
    }
    void close_lander() {
        Lander& a = lander;
        if (a.pinned) cudaFreeHost(a.pinned);
        for (cudaEvent_t x : a.taken) if (x) cudaEventDestroy(x);
        for (cudaEvent_t x : a.there) if (x) cudaEventDestroy(x);
        for (cudaEvent_t x : {a.spent, a.last}) if (x) cudaEventDestroy(x);
    }
    // Those waiting go on their way, after the work already launched, which may still read what their slots held.
    bool land(cudaStream_t s) {
        Lander& a = lander;
        if (a.queue.empty()) return true;
        cudaEventRecord(a.spent, s);
        cudaStreamWaitEvent(copies, a.spent, 0);
        struct Piece { const uint8_t* from; uint8_t* to; size_t bytes; };
        std::vector<Piece> work;
        for (size_t from = 0; from < a.queue.size();) {
            const size_t now = std::min(a.queue.size() - from, (size_t) (kRooms - a.at));
            work.clear();
            for (size_t k = 0; k < now; ++k) {
                const Landing& x = a.queue[from + k];
                if (cudaEventSynchronize(a.taken[a.at + k]) != cudaSuccess) return false;
                for (int part = 0; part < 3; ++part) {
                    size_t bytes = 0;
                    const uint8_t* b = host->bytes(x.layer, x.expert, part, bytes);
                    uint8_t* to = a.pinned + (a.at + k) * a.blob + pools[x.layer].at[part];
                    for (size_t i = 0; i < bytes; i += (size_t) 128 << 10) work.push_back({b + i, to + i, std::min((size_t) 128 << 10, bytes - i)});
                }
            }
            ThreadPool::global().parallel_for_units(work.size(), [&](size_t i, size_t z) { for (; i < z; ++i) std::memcpy(work[i].to, work[i].from, work[i].bytes); });
            for (size_t k = 0; k < now; ++k) {
                const Landing& x = a.queue[from + k];
                cudaMemcpyAsync(x.to, a.pinned + (a.at + k) * a.blob, pools[x.layer].blob, cudaMemcpyHostToDevice, copies);
                cudaEventRecord(a.taken[a.at + k], copies);
                cudaEventRecord(a.there[x.layer], copies);
                a.fresh[x.layer] = 1;
            }
            a.at = (int) ((a.at + now) % kRooms);
            from += now;
        }
        cudaEventRecord(a.last, copies);
        a.any = true;
        a.queue.clear();
        return cudaGetLastError() == cudaSuccess;
    }
    // Before the slots serve anything but a few tokens.
    bool all_landed(cudaStream_t s) {
        if (!land(s)) return false;
        if (lander.any) cudaStreamWaitEvent(s, lander.last, 0);
        lander.any = false;
        std::fill(lander.fresh.begin(), lander.fresh.end(), (uint8_t) 0);
        return true;
    }
    // Sends them while the device works its way to the router of the layer and the bus is idle. A wrong one costs only its trip.
    bool send_soon(uint32_t il) {
        soon.count = 0;
        const Pool& p = pools[il];
        const bool heard = guess_for == il && c.n_expert <= 256;
        if ((resembling.empty() && !heard) || c.n_expert > 256) return true;
        uint8_t votes[256] = {};
        float sure[256] = {};
        if (heard) for (size_t t = 0; t < guess_n; ++t) {
            float v[256];
            for (uint32_t x = 0; x < c.n_expert; ++x) v[x] = guess[t * c.n_expert + x] + drift[(size_t) il * c.n_expert + x];
            uint32_t order[256];
            for (uint32_t x = 0; x < c.n_expert; ++x) order[x] = x;
            const uint32_t w = std::min(c.n_used, c.n_expert - 1);
            std::partial_sort(order, order + w + 1, order + c.n_expert, [&](uint32_t a, uint32_t b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
            for (uint32_t j = 0; j < w; ++j) { votes[order[j]] = (uint8_t) std::min(255, votes[order[j]] + 1); sure[order[j]] = std::max(sure[order[j]], v[order[j]] - v[order[w]]); }
        }
        const size_t row = layers.size() * c.n_used;
        if (!heard) for (int32_t z : resembling)
            if (z >= 0 && ((size_t) z + 1) * row <= seen.size()) for (uint32_t j = 0; j < c.n_used; ++j) ++votes[seen[(size_t) z * row + il * c.n_used + j]];
        const int room = std::min(kSoon, (int) (chunk_bytes / p.blob));
        while (soon.count < room) {
            int best = -1;
            for (uint32_t x = 0; x < c.n_expert; ++x) if (votes[x] && (best < 0 || votes[x] > votes[best] || (votes[x] == votes[best] && sure[x] > sure[best]))) best = (int) x;
            if (best < 0) break;
            votes[best] = 0;
            if (!resident(il, (uint32_t) best)) soon.who[soon.count++] = (uint32_t) best;
        }
        if (!soon.count) return true;
        if (!turn_to(false)) return false;
        Chunk& ck = ring[ring_at];
        ring_at = (ring_at + 1) % kRing;
        if (!idle(ck)) return false;
        soon.ck = &ck;
        constexpr size_t kPiece = (size_t) 128 << 10;
        struct Piece { const uint8_t* from; uint8_t* to; size_t bytes; int who; };
        std::atomic<size_t> left[kSoon];
        std::mutex sending;
        int gone = 0;
        for (auto& x : left) x = 0;
        for (cudaEvent_t& x : soon.came) if (!x && cudaEventCreate(&x) != cudaSuccess) return false;
        std::vector<Piece> work;
        for (int k = 0; k < soon.count; ++k)
            for (int part = 0; part < 3; ++part) {
                size_t bytes = 0;
                const uint8_t* from = host->bytes(il, soon.who[k], part, bytes);
                uint8_t* to = ck.pinned + (size_t) k * p.blob + p.at[part];
                for (size_t b = 0; b < bytes; b += kPiece) { work.push_back({from + b, to + b, std::min(kPiece, bytes - b), k}); ++left[k]; }
            }
        ThreadPool::global().parallel_for_units(work.size(), [&](size_t a, size_t z) {
            for (size_t i = a; i < z; ++i) {
                std::memcpy(work[i].to, work[i].from, work[i].bytes);
                if (left[work[i].who].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
                std::lock_guard<std::mutex> lk(sending);
                slot_use(0);
                for (; gone < soon.count && left[gone].load(std::memory_order_acquire) == 0; ++gone) {
                    cudaMemcpyAsync(ck.dev + (size_t) gone * p.blob, ck.pinned + (size_t) gone * p.blob, p.blob, cudaMemcpyHostToDevice, copies);
                    cudaEventRecord(soon.came[gone], copies);
                }
            }
        });
        cudaEventRecord(ck.loaded, copies);
        return cudaGetLastError() == cudaSuccess;
    }
    struct Pair { const uint8_t* w; uint32_t token; float weight; };
    struct Missing { uint32_t expert, n; uint32_t tokens[kHyGuess]; float weights[kHyGuess]; uint8_t* home; };
    // Every pair is a product of its own: too few tokens share an expert for the tiles of a block to pay.
    void compute(uint32_t il, Pair* pairs, int count, size_t n, cudaStream_t s) {
        const uint32_t e = c.n_embd, f = c.n_ff_expert;
        const Pool& p = pools[il];
        std::stable_sort(pairs, pairs + count, [](const Pair& a, const Pair& b) { return a.token < b.token; });
        HsPairs sum{};
        for (int k = 0; k < count; ++k) { sum.w[k] = pairs[k].weight; ++sum.first[pairs[k].token + 1]; }
        for (int t = 0; t < kHyGuess; ++t) sum.first[t + 1] += sum.first[t];
        auto known = [](int code) { return ex_with_format(code, [](auto) {}); };
        if ((n > 1 || c.plain) && f % 256 == 0 && e % 256 == 0 && known(p.code[0]) && known(p.code[1]) && known(p.code[2])) {
            HsTiles g{};
            int tiles_n = 0;
            for (int k = 0; k < count; ++k) {
                int i = tiles_n;
                while (i-- > 0 && !(g.at[i].w == pairs[k].w && g.at[i].in[3] == 255)) {}
                if (i < 0) { i = tiles_n++; g.at[i].w = pairs[k].w; std::memset(g.at[i].in, 255, 4); }
                int j = 0;
                while (g.at[i].in[j] != 255) ++j;
                g.at[i].in[j] = (uint8_t) pairs[k].token;
                g.at[i].out[j] = (uint8_t) k;
            }
            auto run = [&](int code, uint32_t mats, size_t a0, size_t a1, const int8_t* q, const float* qs, const int32_t* qsum,
                           uint32_t cols, uint32_t rows, float* y0, float* y1) {
                ex_with_format(code, [&](auto fmt) {
                    hs_tile_kernel<decltype(fmt)::value><<<dim3(rows / 32, (unsigned) tiles_n * mats), 256, 0, s>>>(
                        g, mats, (uint32_t) a0, (uint32_t) a1, q, qs, qsum, cols, rows, y0, y1, nullptr, false);
                });
            };
            if (p.code[0] == p.code[1]) run(p.code[0], 2, p.at[0], p.at[1], exq, exs, exsum, e, f, w1, w2);
            else {
                run(p.code[0], 1, p.at[0], 0, exq, exs, exsum, e, f, w1, w1);
                run(p.code[1], 1, p.at[1], 0, exq, exs, exsum, e, f, w2, w2);
            }
            const size_t cells = (size_t) count * f;
            hy_silu_mul_kernel<<<hy_grid(cells), 256, 0, s>>>(w2, w1, cells);
            quantize_q8_0_kernel<<<(unsigned) (cells / 32), 32, 0, s>>>(w2, cells, xq, xs, xsum);
            // from here on every pair has an input of its own
            for (int i = 0; i < tiles_n; ++i) for (int j = 0; j < 4; ++j) if (g.at[i].in[j] != 255) g.at[i].in[j] = g.at[i].out[j];
            run(p.code[2], 1, p.at[2], 0, xq, xs, xsum, f, e, w3, w3);
            hs_sum_kernel<<<hy_grid(n * e), 256, 0, s>>>(w3, sum, e, (uint32_t) (n * e), y, nullptr, 0);
            return;
        }
        const uint8_t* ws[32];
        const int8_t* xqs[32];
        const float* xss[32];
        const int32_t* sums[32];
        float* outs[32];
        for (int from = 0; from < count; from += 16) {
            const int m = std::min(16, count - from);
            for (int k = 0; k < 2 * m; ++k) {
                const Pair& a = pairs[from + k % m];
                const size_t pair = (size_t) (from + k % m), t = a.token;
                ws[k] = a.w + p.at[k / m];
                outs[k] = (k < m ? w1 : w2) + pair * f;
                xqs[k] = exq + t * e; xss[k] = exs + t * (e / 32); sums[k] = exsum + t * (e / 32);
            }
            if (p.code[0] == p.code[1]) products(p.code[0], ws, xqs, xss, sums, outs, 2 * m, f, e, s);
            else {
                products(p.code[0], ws, xqs, xss, sums, outs, m, f, e, s);
                products(p.code[1], ws + m, xqs, xss, sums, outs + m, m, f, e, s);
            }
        }
        const size_t cells = (size_t) count * f;
        hy_silu_mul_kernel<<<hy_grid(cells), 256, 0, s>>>(w2, w1, cells);
        quantize_q8_0_kernel<<<(unsigned) (cells / 32), 32, 0, s>>>(w2, cells, xq, xs, xsum);
        for (int from = 0; from < count; from += 32) {
            const int m = std::min(32, count - from);
            for (int k = 0; k < m; ++k) {
                const size_t pair = (size_t) (from + k);
                ws[k] = pairs[pair].w + p.at[2];
                xqs[k] = xq + pair * f; xss[k] = xs + pair * (f / 32); sums[k] = xsum + pair * (f / 32);
                outs[k] = w3 + pair * e;
            }
            products(p.code[2], ws, xqs, xss, sums, outs, m, e, f, s);
        }
        hs_sum_kernel<<<hy_grid(n * e), 256, 0, s>>>(w3, sum, e, (uint32_t) (n * e), y, nullptr, 0);
    }

    // With every expert in VRAM the device chooses them itself: a token is one recorded pass, and the host waits once.
    bool all_here = false;
    const uint8_t** where = nullptr;                   // [layer][expert], on the device
    HsTile* chosen_tiles = nullptr;
    float* chosen_weight = nullptr;
    bool can_choose() const {
        if (!c.plain || c.n_expert > kHsRouted || c.n_used > 16 || c.n_ff_expert % 256 || c.n_embd % 256) return false;
        for (const Pool& p : pools)
            if (p.blob) for (int code : p.code) if (!ex_with_format(code, [](auto) {})) return false;
        return true;
    }
    bool fill_all() {                                  // every pool has room for its whole layer
        std::vector<const uint8_t*> at(pools.size() * c.n_expert, nullptr);
        const cudaStream_t s = scratch_stream();
        for (uint32_t il = 0; il < pools.size(); ++il) {
            const Pool& p = pools[il];
            if (!p.blob) continue;
            const uint32_t per = (uint32_t) std::max<size_t>(1, chunk_bytes / p.blob);
            for (uint32_t e = 0; e < c.n_expert; e += per) {
                Chunk& ck = ring[ring_at];
                ring_at = (ring_at + 1) % kRing;
                if (!idle(ck)) return false;
                const uint32_t now = std::min(per, c.n_expert - e);
                ThreadPool::global().parallel_for_units(now, [&](size_t from, size_t to) {
                    for (size_t i = from; i < to; ++i) copy_expert(il, e + (uint32_t) i, ck.pinned + i * p.blob);
                });
                for (uint32_t i = 0; i < now; ++i) {
                    host->used(il, e + i, 1);
                    uint8_t* const to = claim(il, e + i);
                    if (!to) return false;
                    at[il * c.n_expert + e + i] = to;
                    cudaMemcpyAsync(to, ck.pinned + (size_t) i * p.blob, p.blob, cudaMemcpyHostToDevice, s);
                }
                cudaEventRecord(ck.used, s);
            }
        }
        if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) return false;
        const size_t pairs = c.n_used;
        if (cudaMalloc((void**) &where, at.size() * sizeof(at[0])) != cudaSuccess) return false;
        owned.push_back(where);
        if (cudaMalloc((void**) &chosen_tiles, pairs * sizeof(HsTile)) != cudaSuccess) return false;
        owned.push_back(chosen_tiles);
        if (cudaMalloc((void**) &chosen_weight, pairs * sizeof(float)) != cudaSuccess) return false;
        owned.push_back(chosen_weight);
        return cudaMemcpy(where, at.data(), at.size() * sizeof(at[0]), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    // n tokens through the experts of chosen_tiles, added to y.
    void chosen_experts(uint32_t il, const int8_t* iq, const float* is, const int32_t* isum, cudaStream_t s, uint32_t n = 1) {
        const uint32_t e = c.n_embd, f = c.n_ff_expert, k = n * c.n_used;
        static const HsTiles none{};
        const Pool& p = pools[il];
        auto run = [&](int code, uint32_t mats, size_t a0, size_t a1, const int8_t* q, const float* qs, const int32_t* qsum, uint32_t cols, uint32_t rows,
                       float* y0, float* y1, bool own) {
            ex_with_format(code, [&](auto fmt) {
                constexpr int F = decltype(fmt)::value, R = F == DESIREEIA_CUDA_FMT_Q6_K ? 2 : 4;
                hs_tile_kernel<F, 1, R><<<dim3(rows / (8 * R), k * mats), 256, 0, s>>>(none, mats, (uint32_t) a0, (uint32_t) a1, q, qs, qsum, cols, rows,
                                                                                               y0, y1, chosen_tiles, own);
            });
        };
        if (p.code[0] == p.code[1]) run(p.code[0], 2, p.at[0], p.at[1], iq, is, isum, e, f, w1, w2, false);
        else {
            run(p.code[0], 1, p.at[0], 0, iq, is, isum, e, f, w1, w1, false);
            run(p.code[1], 1, p.at[1], 0, iq, is, isum, e, f, w2, w2, false);
        }
        const size_t cells = (size_t) k * f;
        hy_silu_mul_quant_kernel<<<hy_grid(cells), 256, 0, s>>>(w2, w1, cells, xq, xs, xsum);
        run(p.code[2], 1, p.at[2], 0, xq, xs, xsum, f, e, w3, w3, true);
        hs_sum_kernel<<<hy_grid(n * e), 256, 0, s>>>(w3, HsPairs{}, e, n * e, y, chosen_weight, c.n_used);
    }
    void choose(uint32_t il, const uint8_t* const* at, cudaStream_t s, uint32_t n = 1) {
        hs_route_kernel<<<n, 256, 0, s>>>(routes, layers[il].router_bias, at,
                                          HsRule{c.n_expert, c.n_used, c.weight_scale != 0.0f ? c.weight_scale : 1.0f, c.raw_weights, c.sigmoid_router},
                                          chosen_tiles, chosen_weight);
    }
    // While some experts are elsewhere the device still chooses by itself among those it has, and starts on them without a word from
    // the host, which meanwhile sees to the others. `here` tells it where they are: pinned memory, brought up to date before each layer.
    const uint8_t** here_at = nullptr;                 // [layer][expert]
    static constexpr size_t kChooses = 8;              // tokens at the most: beyond, those that share an expert are better read together
    bool chooses_here(size_t n) const { return here_at && n <= kChooses && !all_here; }
    void tell_where(uint32_t il) { for (uint32_t x = 0; x < c.n_expert; ++x) here_at[(size_t) il * c.n_expert + x] = resident(il, x); }
    bool open_choice() {
        if (all_here || layers.size() < 2 || c.n_expert > kHsRouted || c.n_used > 16 || c.n_ff_expert % 256 || c.n_embd % 256) return true;
        for (const Pool& p : pools)
            if (p.blob) for (int code : p.code) if (!ex_with_format(code, [](auto) {})) return true;
        if (!chosen_tiles) {
            if (cudaMalloc((void**) &chosen_tiles, kChooses * c.n_used * sizeof(HsTile)) != cudaSuccess) return false;
            owned.push_back(chosen_tiles);
            if (cudaMalloc((void**) &chosen_weight, kChooses * c.n_used * sizeof(float)) != cudaSuccess) return false;
            owned.push_back(chosen_weight);
        }
        if (cudaHostAlloc((void**) &said, 2 * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) return false;
        said[0] = said[1] = 0;
        return cudaHostAlloc((void**) &here_at, layers.size() * c.n_expert * sizeof(uint8_t*), cudaHostAllocDefault) == cudaSuccess;
    }
    // One token through every layer, nothing asked of the host.
    bool whole_pass(cudaStream_t s, bool brief) {
        const uint32_t e = c.n_embd, k = c.n_used;
        cudaMemcpyAsync(streams, x, e * sizeof(float), cudaMemcpyDeviceToDevice, s);
        for (uint32_t il = 0; il < stack; ++il) {
            HyDevLayer& l = layers[il];
            if (!mix(l.attn_mix, streams, 1, true, s, il > 0) || !attention(l, 1, 0, s) || !mix(l.ffn_mix, streams, 1, true, s, true)) return false;
            if (l.m.router.w) {
                if (!mm(l.m.router, h, 1, routes, s)) return false;
                hs_route_kernel<<<1, 256, 0, s>>>(routes, l.router_bias, where + (size_t) il * c.n_expert,
                                                  HsRule{c.n_expert, k, c.weight_scale != 0.0f ? c.weight_scale : 1.0f, c.raw_weights, c.sigmoid_router},
                                                  chosen_tiles, chosen_weight);
            }
            // The experts read what the norm left, unless a shared expert has to use the same buffers first.
            const bool apart = l.m.router.w && (l.m.up.w || !quantized);
            if (apart) quantize_q8_0_kernel<<<e / 32, 32, 0, s>>>(h, e, exq, exs, exsum);
            const int8_t* const iq = apart ? exq : xq;
            const float* const is = apart ? exs : xs;
            const int32_t* const isum = apart ? exsum : xsum;
            if (!shared_expert(l, 1, s)) return false;
            if (!l.m.router.w) continue;
            chosen_experts(il, iq, is, isum, s);
            input();
        }
        give_back(1, s);
        if (!mix(head_mix, streams, 1, false, s)) return false;
        if (brief) {
            quantize_q8_0_kernel<<<head.cols / 32, 32, 0, s>>>(h, head.cols, xq, xs, xsum);
            short_head(s);
        } else if (!mm(head, h, 1, logits, s)) return false;
        return cudaGetLastError() == cudaSuccess;
    }
    // Up to kHyGuess tokens an expert gets two or three of them, and the tiles of experts_many, made for 64, run almost empty.
    bool few(size_t n) const { return n <= kHyGuess && n * c.n_used <= (size_t) kHsPairs; }
    // The host adds its experts to a pass the device already has in full: `next`, when given, launches the layer after this one
    // while the CPU is still computing, behind a kernel that waits for the word.
    volatile uint32_t* said = nullptr;
    uint32_t turn = 0;
    bool experts_few(uint32_t il, size_t n, cudaStream_t s, const std::function<bool()>& next = {}) {
        const uint32_t e = c.n_embd;
        if (cudaEventSynchronize(ready) != cudaSuccess) return false;
        const Pool& p = pools[il];
        hear(il, n);
        if (lander.fresh[il]) { cudaStreamWaitEvent(s, lander.there[il], 0); lander.fresh[il] = 0; }
        Pair here[kHsPairs], late[kHsPairs];
        int lates = 0;
        Missing miss[kHsPairs];
        int hits = 0, misses = 0;
        uint32_t chosen[16];
        float weight[16];
        for (size_t t = 0; t < n; ++t) {
            route(il, host_routes + t * c.n_expert, chosen, weight, scratch_order);
            remember(il, t, chosen);
            for (uint32_t j = 0; j < c.n_used; ++j) {
                if (const uint8_t* w = resident(il, chosen[j])) { host->used(il, chosen[j], 1); here[hits++] = {w, (uint32_t) t, weight[j]}; continue; }
                int k = 0;
                while (k < misses && miss[k].expert != chosen[j]) ++k;
                if (k == misses) { miss[misses].expert = chosen[j]; miss[misses].n = 0; miss[misses++].home = nullptr; }
                Missing& m = miss[k];
                m.tokens[m.n] = (uint32_t) t;
                m.weights[m.n++] = weight[j];
            }
        }
        // Those already on their way are computed with the residents; the ones that deserve a slot go there from the ring.
        struct Settle { uint8_t* to; const uint8_t* from; } settle[kSoon];
        int settling = 0;
        bool arriving = false;
        int last = 0;
        for (int i = 0; i < soon.count; ++i) {
            int k = 0;
            while (k < misses && miss[k].expert != soon.who[i]) ++k;
            if (k == misses) continue;
            const Missing m = miss[k];
            miss[k] = miss[--misses];
            const uint8_t* w = soon.ck->dev + (size_t) i * p.blob;
            for (uint32_t j = 0; j < m.n; ++j) late[lates++] = {w, m.tokens[j], m.weights[j]};
            arriving = true;
            last = i;
            uint32_t out = ~0u;
            const bool free_slot = host->used(il, m.expert, m.n);
            if (!free_slot && !host->replaces(il, m.expert, out)) continue;
            if (out != ~0u) evict(il, out);
            uint8_t* to = claim(il, m.expert);
            if (to) settle[settling++] = {to, w}; else host->forget(il, m.expert);
        }
        if (hits && !chooses_here(n)) compute(il, here, hits, n, s);
        if (arriving) { cudaStreamWaitEvent(s, soon.came[last], 0); compute(il, late, lates, n, s); }
        for (int i = 0; i < settling; ++i) cudaMemcpyAsync(settle[i].to, settle[i].from, p.blob, cudaMemcpyDeviceToDevice, s);
        if (soon.count) cudaEventRecord(soon.ck->used, s);
        if (!misses) return cudaGetLastError() == cudaSuccess;
        uint32_t wanted[kHsPairs];
        for (int k = 0; k < misses; ++k) wanted[k] = miss[k].expert;
        host->want(il, wanted, (size_t) misses);
        // The device waits for the bus as little as it can: what is not here is computed by the CPU, and those that deserve a slot
        // go there later, as many as the bus has room for beside those sent on a guess.
        if (il < trips.size()) lander.credit = std::min(lander.credit + std::max(0.0f, trips[il] - (float) soon.count), 4.0f);
        int stay = misses, passing = 0;
        const int most = (int) (chunk_bytes / p.blob);
        for (int k = misses; k-- > 0;) {
            uint32_t out = ~0u;
            const uint32_t x = miss[k].expert;
            const bool free_slot = host->used(il, x, miss[k].n);
            if (!free_slot && (lander.credit < 1.0f || !host->replaces(il, x, out))) continue;
            if (out != ~0u) {
                evict(il, out);
                auto& q = lander.queue;                // the one that leaves may still be waiting to come
                q.erase(std::remove_if(q.begin(), q.end(), [&](const Landing& v) { return v.layer == il && v.expert == out; }), q.end());
            }
            uint8_t* to = free_slot && passing == most ? nullptr : claim(il, x);
            if (!to) { host->forget(il, x); continue; }
            if (!free_slot) {
                lander.queue.push_back({il, x, to});
                lander.credit -= 1.0f;
                continue;
            }
            miss[k].home = to;
            std::swap(miss[k], miss[--stay]);
            ++passing;
        }
        // Others pass without staying, from the most used down, for as long as the CPU would finish last.
        std::stable_sort(miss, miss + stay, [](const Missing& a, const Missing& b) { return a.n < b.n; });
        float busy = 0.0f;
        for (int k = 0; k < stay; ++k) busy += (float) miss[k].n * host_token;
        while (stay > 0 && passing < most && busy > (float) (passing + 1) * (chooses_here(n) ? passage_one : passage_few)) {
            busy -= (float) miss[--stay].n * host_token;
            ++passing;
        }
        HyExpertHost::Job jobs[kHsPairs];
        for (int k = 0; k < stay; ++k) jobs[k] = {miss[k].expert, miss[k].tokens, miss[k].weights, miss[k].n};
        if (stay) std::fill(host_y, host_y + n * e, 0.0f);
        if (passing) {
            if (!turn_to(false)) return false;
            Chunk& ck = ring[ring_at];
            ring_at = (ring_at + 1) % kRing;
            if (!idle(ck)) return false;
            // The pool copies them in pieces, before anything else; whoever copies the last one of a group sends it off, and
            // with it the groups after it that were waiting: always in the same order, or the sums would not repeat.
            constexpr size_t kPiece = (size_t) 128 << 10;
            const int each = kGroupFew, groups = (passing + each - 1) / each;
            struct Piece { const uint8_t* from; uint8_t* to; size_t bytes; int group; };
            std::vector<Piece> work;
            std::vector<std::atomic<size_t>> left(groups);
            while (on_way.size() < (size_t) groups) { on_way.push_back(nullptr); if (cudaEventCreate(&on_way.back()) != cudaSuccess) return false; }
            for (int k = 0; k < passing; ++k)
                for (int part = 0; part < 3; ++part) {
                    size_t bytes = 0;
                    const uint8_t* from = host->bytes(il, miss[stay + k].expert, part, bytes);
                    uint8_t* to = ck.pinned + (size_t) k * p.blob + p.at[part];
                    for (size_t b = 0; b < bytes; b += kPiece) { work.push_back({from + b, to + b, std::min(kPiece, bytes - b), k / each}); ++left[k / each]; }
                }
            std::mutex launching;
            int next = 0, sent = 0;                    // written before the pool is done, read after
            host->host_sum(il, host_x, jobs, (size_t) stay, host_y, [&](size_t i) {
                std::memcpy(work[i].to, work[i].from, work[i].bytes);
                if (left[work[i].group].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
                std::lock_guard<std::mutex> lk(launching);
                slot_use(0);
                for (; next < groups && left[next].load(std::memory_order_acquire) == 0; ++next) {
                    const int g = next;
                    const int from = g * each, to = std::min(passing, from + each);
                    cudaMemcpyAsync(ck.dev + (size_t) from * p.blob, ck.pinned + (size_t) from * p.blob, (size_t) (to - from) * p.blob, cudaMemcpyHostToDevice, copies);
                    cudaEventRecord(on_way[g], copies);
                    cudaStreamWaitEvent(s, on_way[g], 0);
                    Pair pairs[kHsPairs];
                    int count = 0;
                    for (int k = from; k < to; ++k)
                        for (uint32_t j = 0; j < miss[stay + k].n; ++j)
                            pairs[count++] = {ck.dev + (size_t) k * p.blob, miss[stay + k].tokens[j], miss[stay + k].weights[j]};
                    compute(il, pairs, count, n, s);
                    for (int k = from; k < to; ++k)
                        if (miss[stay + k].home) cudaMemcpyAsync(miss[stay + k].home, ck.dev + (size_t) k * p.blob, p.blob, cudaMemcpyDeviceToDevice, s);
                    if (cudaGetLastError() == cudaSuccess) ++sent;
                }
            }, work.size());
            cudaEventRecord(ck.used, s);
            if (sent != groups) return false;
        } else if (stay && next) {
            bool launched = false;
            const uint32_t mine = ++turn;
            host->host_sum(il, host_x, jobs, (size_t) stay, host_y, [&](size_t) {
                slot_use(0);
                hs_wait_kernel<<<1, 1, 0, s>>>(said, mine);
                hy_add_kernel<<<hy_grid(n * e), 256, 0, s>>>(y, host_y, n * e);
                launched = next();
                cudaStreamQuery(s);                    // some systems hold launches back until asked
            }, 1);
            std::atomic_thread_fence(std::memory_order_release);
            said[0] = mine;
            return launched && !said[1] && cudaGetLastError() == cudaSuccess;
        } else host->host_sum(il, host_x, jobs, (size_t) stay, host_y);
        if (stay) hy_add_kernel<<<hy_grid(n * e), 256, 0, s>>>(y, host_y, n * e);
        return cudaGetLastError() == cudaSuccess;
    }
    std::vector<cudaEvent_t> on_way;                   // one per group of experts sent
    std::vector<uint32_t> scratch_order;

    // Milliseconds of a token on an expert on the CPU, and of an expert through the device.
    // Measured on a Core Ultra 7 155H and PCIe 4.0 x8; measure_pace() scales them to the machine it finds.
    float host_token = 0.07f, passage = 0.22f;
    // The same for a few guessed tokens: few experts pass, so each waits for the bus, and they go in small groups.
    // For one to kChooses of them, the residents being computed already, it nearly always costs more than it saves.
    float passage_few = 0.22f, passage_one = 1.0f;
    size_t ahead_bytes = (size_t) 32 << 20;            // half of what the bus carries while the device gets to the next router: the guesses further down are mostly wrong
    static constexpr int kGroupFew = 4;
    // While the device works its way to the router of a layer, the bus would be idle: the experts the layer used most lately
    // are sent ahead. Which ones depends on the prompts read before, never on timing, so that results can be repeated.
    struct Ahead { std::vector<uint32_t> who; int first = 0, chunks = 0; } ahead;
    bool send_ahead(uint32_t il, size_t n) {
        ahead.who.clear();
        ahead.chunks = 0;
        if (n < kAheadFrom || n > kAheadTo) return true;
        const Pool& p = pools[il];
        if (!turn_to(true)) return false;
        const size_t per = std::max<size_t>(1, fine_bytes / p.blob);
        ahead.who = host->likely(il, per * std::min(fine.size() - 1, std::max<size_t>(1, ahead_bytes / fine_bytes)));
        ahead.first = fine_at;
        for (size_t at = 0; at < ahead.who.size(); at += per) {
            const size_t count = std::min(per, ahead.who.size() - at);
            Chunk& ck = fine[fine_at];
            if (!idle(ck)) return false;
            fine_at = next_fine();
            ++ahead.chunks;
            ThreadPool::global().parallel_for_units(count, [&](size_t from, size_t to) {
                for (size_t i = from; i < to; ++i) copy_expert(il, ahead.who[at + i], ck.pinned + i * p.blob);
            });
            cudaMemcpyAsync(ck.dev, ck.pinned, count * p.blob, cudaMemcpyHostToDevice, copies);
            cudaEventRecord(ck.loaded, copies);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    // Tokens in the block: below, too few experts are needed for a guess; above, the device is busy with its own work.
    static constexpr size_t kAheadFrom = 256, kAheadTo = 1024;

    // The three products of a list of tiles, whose pairs are `pairs` from `pair` on: results in w3 and w4.
    void through(const Pool& p, const ExTile* t, const uint32_t (&sizes)[3], uint32_t pair, uint32_t pairs, const __half* in, const float* in_scale,
                 uint32_t turn, cudaStream_t s) {
        const uint32_t e = c.n_embd, f = c.n_ff_expert;
        const bool same = p.code[0] == p.code[1];
        bool gated = false;
        if (same && p.halves) ex_with_format(p.code[0], [&](auto fmt) {
            gated = eu_can_gate<decltype(fmt)::value>(e, f);
            if (gated) ex_launch_gated<decltype(fmt)::value>(sizes, t, p.at[0], p.at[1], in, in_scale, who, reinterpret_cast<__half*>(w5), e, f, s);
        });
        if (!gated) for (int part = 0; part < (same ? 1 : 2); ++part)
            ex_with_format(p.code[part], [&](auto fmt) {
                ex_launch<decltype(fmt)::value>(same ? 2 : 1, sizes, t, p.at[part], p.at[1], in, in_scale, who, part ? w2 : w1, w2, ~0u, e, f, p.halves, s);
            });
        const size_t at = (size_t) pair * f;
        __half* const mid = reinterpret_cast<__half*>(w5);
        if (gated) {
            // made above
        } else if (p.halves) {
            hy_silu_mul_f16_kernel<<<pairs, 256, 0, s>>>(reinterpret_cast<const __half*>(w2) + at, reinterpret_cast<const __half*>(w1) + at, f, mid + at, pair_scale + pair);
        } else if (f <= 8192) {
            hy_silu_mul_f16_kernel<<<pairs, 256, 0, s>>>(static_cast<const float*>(w2) + at, static_cast<const float*>(w1) + at, f, mid + at, pair_scale + pair);
        } else {
            hy_silu_mul_kernel<<<hy_grid((size_t) pairs * f), 256, 0, s>>>(w2 + at, w1 + at, (size_t) pairs * f);
            act_to_f16_kernel<<<pairs, 256, 256 * sizeof(float), s>>>(w2 + at, f, pairs, mid + at, pair_scale + pair);
        }
        ex_with_format(p.code[2], [&](auto fmt) {
            ex_launch<decltype(fmt)::value>(1, sizes, t, p.at[2], 0, mid, gated ? nullptr : pair_scale, nullptr, w3, w4, turn, f, e, p.halves, s);
        });
    }
    void sum_pairs(const Pool& p, size_t n, uint32_t turn, cudaStream_t s) {
        const uint32_t e = c.n_embd;
        if (p.halves)
            ex_sum_kernel<<<hy_grid(n * e), 256, 0, s>>>(reinterpret_cast<const __half*>(w3), reinterpret_cast<const __half*>(w4), turn, pair_at, who_weight, c.n_used, e, n * e, y);
        else ex_sum_kernel<<<hy_grid(n * e), 256, 0, s>>>(static_cast<const float*>(w3), static_cast<const float*>(w4), turn, pair_at, who_weight, c.n_used, e, n * e, y);
    }
    // Whether the device can do without the host in the expert layers of a block: it chooses, groups the tokens by expert and
    // cuts the tiles itself, and nothing stops between a layer and the next.
    bool alone(uint32_t il, size_t n) const {
        const Pool& p = pools[il];
        return all_here && !few(n) && p.many && p.halves && (size_t) n * c.n_used * c.n_ff_expert <= pair_cells(p) && (size_t) n * c.n_used * c.n_embd <= 2 * pair_cells(p);
    }
    bool experts_alone(uint32_t il, size_t n, cudaStream_t s) {
        const uint32_t e = c.n_embd, x = c.n_expert, pairs = (uint32_t) n * c.n_used;
        const Pool& p = pools[il];
        // An expert has any number of large tiles, of more than kExBM tokens each, and at most one of the two others.
        const uint32_t sizes[3] = {pairs / (kExBM + 1), x, x};
        hs_route_kernel<<<(unsigned) n, 256, 0, s>>>(routes, layers[il].router_bias, nullptr,
                                                     HsRule{x, c.n_used, c.weight_scale != 0.0f ? c.weight_scale : 1.0f, c.raw_weights, c.sigmoid_router},
                                                     nullptr, who_weight, picked);
        hs_count_kernel<<<x, 256, 0, s>>>(picked, pairs, x, counted);
        hs_cut_kernel<<<1, kHsRouted, 0, s>>>(counted, where + (size_t) il * x, x, sizes[0], tiles);
        hs_place_kernel<<<x, 256, 0, s>>>(picked, pairs, c.n_used, counted + x, who, pair_at);
        const bool ready_made = converted && g_tc.f16_in;
        if (!ready_made && feed_only) return false;
        if (!ready_made) act_to_f16_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(h, e, (uint32_t) n, reinterpret_cast<__half*>(gathered), row_scale);
        const uint32_t turn = (uint32_t) (pair_cells(p) / e);
        through(p, tiles, sizes, 0, pairs, ready_made ? g_tc.a : reinterpret_cast<const __half*>(gathered), ready_made ? g_tc.scale : row_scale, turn, s);
        sum_pairs(p, n, turn, s);
        input();
        return cudaGetLastError() == cudaSuccess;
    }

    // Experts of a block: tokens are grouped by expert, and the experts that are not resident pass through the ring.
    bool experts_many(uint32_t il, size_t n, cudaStream_t s) {
        const uint32_t e = c.n_embd, f = c.n_ff_expert, k = c.n_used;
        if (cudaEventSynchronize(ready) != cudaSuccess) return false;
        std::vector<uint32_t> chosen(n * k), first(c.n_expert + 1, 0);
        float* const weight = host_chosen;
        ThreadPool::global().parallel_for_units(n, [&](size_t t0, size_t t1) {
            std::vector<uint32_t> order;
            for (size_t t = t0; t < t1; ++t) route(il, host_routes + t * c.n_expert, &chosen[t * k], &weight[t * k], order);
        });
        for (uint32_t x : chosen) ++first[x + 1];
        for (size_t t = 0; t < n; ++t) remember(il, t, &chosen[t * k]);
        for (uint32_t x = 0; x < c.n_expert; ++x) first[x + 1] += first[x];
        std::vector<uint32_t> counts(c.n_expert), missing, few;
        for (uint32_t x = 0; x < c.n_expert; ++x) counts[x] = first[x + 1] - first[x];
        const Pool& p = pools[il];
        const bool together = p.together && (size_t) n * k * f <= pair_cells(p) && (size_t) n * k * e <= 2 * pair_cells(p);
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
        std::vector<uint8_t> was_sent(c.n_expert, 0);
        for (uint32_t x : ahead.who) was_sent[x] = 1;
        for (uint32_t x = 0; x < c.n_expert; ++x)
            if (counts[x] && !was_sent[x]) (resident(il, x) ? here : missing).push_back(x);
        host->want(il, missing.data(), missing.size());
        // The experts few tokens go to are cheaper on the CPU than the way to the device: it takes them from the least
        // used up, for as long as it would finish before the device.
        std::sort(missing.begin(), missing.end(), [&](uint32_t a, uint32_t b) {
            return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
        });
        for (float busy = 0.0f; !missing.empty();) {
            busy += (float) counts[missing.back()] * host_token;
            if (busy > (float) (missing.size() - 1) * (n <= kHyGuess ? passage_few : passage)) break;
            few.push_back(missing.back());
            missing.pop_back();
        }
        // What passes through the ring, chunk by chunk: first what was sent ahead and is needed, then the others.
        const size_t fits = std::max<size_t>(1, fine_bytes / p.blob), per = n <= kHyGuess ? std::min<size_t>(fits, 2) : fits;
        struct Group { Chunk* chunk; size_t first, count; };
        std::vector<Group> groups;
        std::vector<const uint8_t*> place;             // on the device, for each of `missing`
        const std::vector<uint32_t> others = std::move(missing);
        missing.clear();
        for (int g = 0; g < ahead.chunks; ++g) {
            Chunk& ck = fine[(size_t) (ahead.first + g) % fine.size()];
            const size_t begin = missing.size();
            for (size_t i = g * per; i < std::min(ahead.who.size(), (g + 1) * per); ++i)
                if (counts[ahead.who[i]]) { missing.push_back(ahead.who[i]); place.push_back(ck.dev + i % per * p.blob); }
            groups.push_back({&ck, begin, missing.size() - begin});
        }
        const size_t sent = missing.size();
        if (!turn_to(true)) return false;
        const size_t ring_first = (size_t) fine_at;
        for (size_t i = 0; i < others.size(); ++i) {
            Chunk& ck = fine[(ring_first + i / per) % fine.size()];
            if (i % per == 0) groups.push_back({&ck, missing.size(), std::min(per, others.size() - i)});
            missing.push_back(others[i]);
            place.push_back(ck.dev + i % per * p.blob);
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
        hs_fetch(who, host_who, n * k * 4, s);
        hs_fetch(who_weight, together ? weight : host_weight, n * k * 4, s);
        // The pool belongs to them until they are done: what follows here stays on this thread.
        std::vector<HyExpertHost::Job> jobs;
        for (uint32_t x : few) jobs.push_back({x, host_who + first[x], host_weight + first[x], counts[x]});
        // They also copy the first experts to pinned memory, as many as the ring holds.
        const size_t early = std::min(others.size(), per * (fine.size() - (size_t) ahead.chunks));
        std::vector<std::atomic<size_t>> copied(fine.size());
        for (auto& x : copied) x.store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < early; i += per)
            if (cudaEventSynchronize(fine[(ring_first + i / per) % fine.size()].used) != cudaSuccess) return false;
        size_t n_rows = 0;                             // the tokens the CPU works for
        if (!few.empty()) {
            std::vector<uint8_t> has(n, 0);
            for (const auto& job : jobs) for (uint32_t j = 0; j < job.n; ++j) has[job.tokens[j]] = 1;
            for (size_t t = 0; t < n; ++t) if (has[t]) host_rows[n_rows++] = (uint32_t) t;
        }
        std::future<void> on_cpu;                      // joins when it goes out of scope, on every way out
        if (!few.empty() || early) on_cpu = std::async(std::launch::async, [&] {
            for (size_t i = 0; i < n_rows; ++i) std::fill_n(host_y + (size_t) host_rows[i] * e, e, 0.0f);
            if (n > kHyGuess && n_rows) cudaEventSynchronize(inputs_there);
            host->host_sum(il, host_x, jobs.data(), jobs.size(), host_y, [&](size_t i) {
                copy_expert(il, others[i], fine[(ring_first + i / per) % fine.size()].pinned + i % per * p.blob);
                copied[i / per].fetch_add(1, std::memory_order_release);
            }, early);
        });
        // Where the tiles of each group start: residents, then a group per chunk. Three sizes, the largest first: tile_of[3 * group + size].
        std::vector<uint32_t> tile_of{0};
        // The norm or the router may have left the input of the experts as the tensor cores read it.
        const bool ready_made = together && converted && g_tc.f16_in;
        if (together) {
            uint32_t made = 0;
            static const bool many = std::getenv("DESIREEIA_CUDA_EXPERT_SMALL_TILES") == nullptr;
            auto cut_up = [&](uint32_t x, const uint8_t* w, int size) {
                for (uint32_t t = 0, now; t < counts[x]; t += now) {
                    const uint32_t left = counts[x] - t;
                    now = std::min<uint32_t>(many && p.many && left > (uint32_t) kExBM ? kEuMany : kExBM, left);
                    if ((now > (uint32_t) kExBM ? 0 : now > (uint32_t) kEuFew ? 1 : 2) == size) host_tiles[made++] = {w, first[x] + t, now};
                }
            };
            for (int size = 0; size < 3; ++size) {
                for (uint32_t x : here) cut_up(x, resident(il, x), size);
                tile_of.push_back(made);
            }
            for (const Group& g : groups) {
                for (int size = 0; size < 3; ++size) {
                    for (size_t i = g.first; i < g.first + g.count; ++i) cut_up(missing[i], place[i], size);
                    tile_of.push_back(made);
                }
            }
            hs_fetch(tiles, host_tiles, made * sizeof(ExTile), s);
            hs_fetch(pair_at, host_pair_at, n * k * 4, s);
            if (!ready_made) act_to_f16_kernel<<<(unsigned) n, 256, 256 * sizeof(float), s>>>(h, e, (uint32_t) n, reinterpret_cast<__half*>(gathered), row_scale);
        }
        const uint32_t turn = (uint32_t) (pair_cells(p) / e);   // pairs of results that fit in w3; the others go to w4
        const __half* const in = ready_made ? g_tc.a : reinterpret_cast<const __half*>(gathered);
        const float* const in_scale = ready_made ? g_tc.scale : row_scale;
        auto run_group = [&](size_t g, uint32_t pair, uint32_t pairs) {
            const uint32_t* const at = &tile_of[3 * g];
            const uint32_t sizes[3] = {at[1] - at[0], at[2] - at[1], at[3] - at[2]};
            if (at[3] != at[0]) through(p, tiles + at[0], sizes, pair, pairs, in, in_scale, turn, s);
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
        for (size_t g = 0; g < groups.size(); ++g) {
            const Group& now = groups[g];
            Chunk& ck = *now.chunk;
            if (g >= (size_t) ahead.chunks) {
                const size_t from = now.first - sent;
                fine_at = next_fine();
                if (from < early) {
                    while (copied[from / per].load(std::memory_order_acquire) < now.count) std::this_thread::yield();
                } else {
                    if (!idle(ck)) return false;
                    for (size_t i = 0; i < now.count; ++i) copy_expert(il, missing[now.first + i], ck.pinned + i * p.blob);
                }
                cudaMemcpyAsync(ck.dev, ck.pinned, now.count * p.blob, cudaMemcpyHostToDevice, copies);
                cudaEventRecord(ck.loaded, copies);
            }
            cudaStreamWaitEvent(s, ck.loaded, 0);
            if (together && now.count) {
                const uint32_t last = missing[now.first + now.count - 1], pair = first[missing[now.first]];
                run_group(1 + g, pair, first[last] + counts[last] - pair);
            }
            for (size_t i = now.first; i < now.first + now.count; ++i) {
                const uint32_t x = missing[i];
                if (!together && !run(x, place[i])) return false;
                if (!on_ring[x]) continue;
                if (uint8_t* to = claim(il, x)) cudaMemcpyAsync(to, place[i], p.blob, cudaMemcpyDeviceToDevice, s);
                else host->forget(il, x);
            }
            cudaEventRecord(ck.used, s);               // also when nothing in it was needed
        }
        ahead.who.clear();
        ahead.chunks = 0;
        if (together) sum_pairs(p, n, turn, s);
        if (on_cpu.valid()) on_cpu.get();
        if (!few.empty()) {
            hs_add_rows_kernel<<<hy_grid(n_rows * (e / 4)), 256, 0, s>>>(y, host_y, host_rows, e, n_rows * (e / 4));
        }
        input();
        return cudaGetLastError() == cudaSuccess;
    }

    // Parts of a layer for one token, or for a few, recorded the first time: a launch each instead of some thirty.
    struct Pieces { cudaGraphExec_t first = nullptr, rest = nullptr, shared = nullptr; };
    std::vector<Pieces> pieces[2 * kHyGuess];         // by number of tokens and whether they are noted
    void drop_graph() override {
        HyDev::drop_graph();
        for (auto& of_size : pieces) for (Pieces& g : of_size)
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
            bool made = ok && ended;
            while (made) {                             // it takes memory of its own: some experts make room for it
                const auto rc = cudaGraphInstantiate(&exec, graph, 0);
                if (rc == cudaSuccess) break;
                exec = nullptr;
                cudaGetLastError();
                made = rc == cudaErrorMemoryAllocation && give_memory();
            }
            if (graph) cudaGraphDestroy(graph);
            if (!made) { exec = nullptr; return false; }
        }
        input();
        return cudaGraphLaunch(exec, s) == cudaSuccess;
    }

    // The kernel of the experts reads any of its formats for four inputs at a time.
    bool mm_few(const HyMat& m, size_t n, float* out, cudaStream_t s) override {
        if (m.format == 0 || m.rows % 32 || m.cols % 256) return false;
        HsTiles g{};
        const unsigned tiles_n = (unsigned) ((n + 3) / 4);
        for (unsigned i = 0; i < tiles_n; ++i) {
            g.at[i].w = static_cast<const uint8_t*>(m.w);
            for (unsigned j = 0; j < 4; ++j) g.at[i].in[j] = g.at[i].out[j] = (uint8_t) (4 * i + j < n ? 4 * i + j : 255);
        }
        return ex_with_format(m.format, [&](auto fmt) {
            hs_tile_kernel<decltype(fmt)::value><<<dim3(m.rows / 32, tiles_n), 256, 0, s>>>(g, 1, 0, 0, xq, xs, xsum, m.cols, m.rows, out, out, nullptr, false);
        });
    }
    bool few_ready() override { return logits_few || claim_memory(&logits_few, (size_t) kHyGuess * c.n_vocab * sizeof(float)); }
    bool layers_and_head(size_t n, size_t past, bool all, float* logits_out, cudaStream_t s, bool brief = false) override {
        const size_t e = c.n_embd;
        if (all_here && n == 1 && !all && !logits_out && !drafting) return whole_pass(s, brief);
        const QuietCore quiet(n > kHyGuess);
        // With every expert in place nothing else is going to need the memory that is left.
        struct KeepMore { size_t was = g_tc_keep_free; explicit KeepMore(bool on) { if (on) g_tc_keep_free = (size_t) 256 << 20; } ~KeepMore() { g_tc_keep_free = was; } } keep_more(c.plain && all_here);
        feed_next = feed_only = false;
        if (!few(n) && !all_landed(s)) return false;
        lend(n <= kLendFrom);
        block_past = drafting ? drafter.base + past : past;
        soon.count = 0;
        auto take_embedded = [&] { cudaMemcpyAsync(embedded, embedded_in, n * c.ngram_cols * sizeof(float), cudaMemcpyHostToDevice, s); };
        if (c.ngram && !embedded_later && !drafting) take_embedded();
        if (!drafting) hs_spread_kernel<<<hy_grid(n * flat()), 256, 0, s>>>(x, streams, (uint32_t) e, c.streams, n * flat());
        const bool recorded = n == 1 || (n <= kHyGuess && !copy);
        std::vector<Pieces>& mine = pieces[recorded ? 2 * (n - 1) + (noting ? 1 : 0) : 0];
        if (mine.size() < layers.size()) mine.resize(layers.size());
        // Past the cache of the last layer only the row the logits come from is worth computing: the block becomes that row,
        // or the few that the drafting block is going to read.
        struct Narrow {
            HyMulti& d; float *streams, *y, *share;
            explicit Narrow(HyMulti& m) : d(m), streams(m.streams), y(m.y), share(m.share) {}
            ~Narrow() { d.streams = streams; d.y = y; d.share = share; }
        } narrow(*this);
        static const bool tail_on = std::getenv("DESIREEIA_CUDA_NO_TAIL") == nullptr;
        const bool narrows = tail_on && !drafting && !all && (all_here || here_at) && n > kHyGuess && !noting && few(1);
        const uint32_t begin = drafting ? stack : 0, end = drafting ? (uint32_t) layers.size() : stack;
        auto head_of = [&](uint32_t il) {
            HyDevLayer& l = layers[il];
            if (chooses_here(n) && l.m.router.w) {
                // With experts in one layer alone, its own may still be waiting to go.
                if (std::any_of(lander.queue.begin(), lander.queue.end(), [&](const Landing& v) { return v.layer == il; }) && !land(s)) return false;
                if (lander.fresh[il]) { cudaStreamWaitEvent(s, lander.there[il], 0); lander.fresh[il] = 0; }
                tell_where(il);
            }
            if (l.ngram_conv && embedded_later) {
                embedded_later();
                embedded_later = nullptr;
                take_embedded();
            }
            // What the layer before is owed, then this one up to its router. Only the index of an attention layer
            // depends on the position in a way that a recorded pass cannot follow.
            static const bool feed_on = std::getenv("DESIREEIA_CUDA_NO_NORM_FEED") == nullptr;
            const bool feeds = feed_on && c.plain && n >= kFew;
            auto first = [&] {
                feed_next = feeds && !l.m.recurrent && !l.index_k_norm && tc_stored(l.m.q.format, l.m.q.cols) && tc_stored(l.m.k.format, l.m.k.cols) && tc_stored(l.m.v.format, l.m.v.cols);
                if (!l.ngram_conv) return mix(l.attn_mix, streams, n, true, s, il > begin);
                if (il) give_back(n, s);
                return ngram_layer(l, n, s) && mix(l.attn_mix, streams, n, true, s);
            };
            auto rest = [&] {
                if (l.m.recurrent ? !recurrent(l, n, s) : !attention(l, n, past, s)) return false;
                if (narrows && il + 1 == stack) {
                    const size_t gone = n - (drafter.rows ? std::min(n, kDraftTail) : 1);
                    streams += gone * flat(); y += gone * e; share += gone * c.streams;
                    block_past += gone;
                    n -= gone;
                    if (chooses_here(n)) tell_where(il);
                }
                feed_next = feeds && l.m.router.w && !l.m.up.w && l.m.router.format == DESIREEIA_CUDA_FMT_F32 && tc_supported(l.m.router.format, l.m.router.cols, l.m.router.rows) && alone(il, n);
                if (!mix(l.ffn_mix, streams, n, true, s, true)) return false;
                feed_next = false;
                if (!l.m.router.w) return true;        // no experts here
                if (!mm(l.m.router, h, n, routes, s)) return false;
                if (foresees(il, n)) {
                    if (!mm(layers[il + 1].m.router, h, n, host_next, s)) return false;   // straight to the host: a copy costs more than the product
                }
                if (n == 1 || (chooses_here(n) && !alone(il, n))) {
                    hs_to_host_kernel<<<hy_grid(n * std::max<size_t>(e, c.n_expert)), 256, 0, s>>>(routes, (uint32_t) (n * c.n_expert), h, (uint32_t) (n * e), host_routes, host_x);
                } else if (!alone(il, n)) {
                    cudaMemcpyAsync(host_routes, routes, n * c.n_expert * sizeof(float), cudaMemcpyDeviceToHost, s);
                    if (n <= kHyGuess) cudaMemcpyAsync(host_x, h, n * e * sizeof(float), cudaMemcpyDeviceToHost, s);
                }
                if (n <= kHyGuess) quantize_q8_0_kernel<<<(unsigned) (n * e / 32), 32, 0, s>>>(h, n * e, exq, exs, exsum);
                return true;
            };
            Pieces& g = mine[il];
            if (l.m.recurrent) {
                if (!piece(g.first, recorded, s, [&] { return first() && rest(); })) return false;
            } else {
                if (!piece(g.first, recorded, s, first) || !select(l, n, past, s)) return false;
                if (!c.plain || n < kFew) input();     // else the norm has just made what the products read
                if (!piece(g.rest, n == 1 && !mask, s, rest)) return false;
            }
            if (!l.m.router.w) return piece(g.shared, recorded, s, [&] { return shared_expert(l, n, s); });
            if (alone(il, n)) return shared_expert(l, n, s) && experts_alone(il, n, s);
            cudaEventRecord(ready, s);
            if (n > kHyGuess && !all_here) {           // nothing writes to h before the CPU is done with its copy
                cudaStreamWaitEvent(back, ready, 0);
                cudaMemcpyAsync(host_x, h, n * e * sizeof(float), cudaMemcpyDeviceToHost, back);
                cudaEventRecord(inputs_there, back);
            }
            if (!piece(g.shared, recorded, s, [&] {
                if (!chooses_here(n)) return shared_expert(l, n, s);
                choose(il, here_at + (size_t) il * c.n_expert, s, (uint32_t) n);
                if (!shared_expert(l, n, s)) return false;
                chosen_experts(il, exq, exs, exsum, s, (uint32_t) n);
                return true;
            })) return false;
            return true;
        };
        // A layer can be launched behind a device that waits for the host only if nothing in it waits for the device in turn:
        // no recording, no memory to ask for, no expert still to be sent there.
        static const bool ahead_on = std::getenv("DESIREEIA_CUDA_NO_AHEAD") == nullptr && std::getenv("DESIREEIA_CUDA_NO_GRAPH") == nullptr;
        auto can_wait = [&](uint32_t il) {
            if (!ahead_on || !said || il >= end || !chooses_here(n) || !recorded) return false;
            const HyDevLayer& l = layers[il];
            if (!l.m.router.w || alone(il, n) || (l.ngram_conv && embedded_later) || !mine[il].first || !mine[il].shared) return false;
            if (std::any_of(lander.queue.begin(), lander.queue.end(), [&](const Landing& v) { return v.layer == il; })) return false;
            if (l.m.recurrent || !l.index_raw) return l.m.recurrent || (n == 1 && mine[il].rest);
            const size_t total = (past + n) / c.pool, stride = (past + n + c.pool - 1) / c.pool;
            if (total <= c.top_k / c.pool) return n == 1 && mine[il].rest != nullptr;
            return total <= 16384 && score_cap >= n * total * 4 && mask_cap >= n * stride && (n == 1 || few_at);
        };
        uint32_t launched = ~0u;                       // the layer whose first part is already on the device
        for (uint32_t il = begin; il < end; ++il) {
            const HyDevLayer& l = layers[il];
            if (launched != il && !head_of(il)) return false;
            if (!l.m.router.w || alone(il, n)) continue;
            if (few(n) ? (!chooses_here(n) && !send_soon(il)) || !land(s) : !send_ahead(il, n)) return false;
            std::function<bool()> next;
            if (few(n) && can_wait(il + 1)) next = [&, il] { launched = il + 1; return head_of(il + 1); };
            if (!(few(n) ? experts_few(il, n, s, next) : experts_many(il, n, s))) return false;
        }
        give_back(n, s);
        if (drafting) return cudaGetLastError() == cudaSuccess;
        draft_keep(n, block_past, s);
        if (few(n)) for (size_t t = 0; t < n; ++t) host->fade();
        // A few tokens all wanted: the head, by far the largest matrix, is read once for all of them.
        if (all && n > 1 && n <= kHyGuess && few_ready()) {
            if (!mix(head_mix, streams, n, false, s)) return false;
            if (best_wanted && !logits_out && short_few(n, s)) return cudaGetLastError() == cudaSuccess;
            if (!mm(head, h, n, logits_few, s)) return false;
            if (best_wanted) best_few(n, s);
            if (logits_out) cudaMemcpyAsync(logits_out, logits_few, n * c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
            return cudaGetLastError() == cudaSuccess;
        }
        if (all && n > 1 && c.plain && logits_out && few_ready()) {
            for (size_t t = 0; t < n;) {
                const size_t now = std::min(kHyGuess, n - t);
                if (!mix(head_mix, streams + t * flat(), now, false, s) || !mm(head, h, now, logits_few, s)) return false;
                cudaMemcpyAsync(logits_out + t * c.n_vocab, logits_few, now * c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
                t += now;
            }
            return cudaGetLastError() == cudaSuccess;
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
        if (all_here) {
            if (!HyDev::launch_one(past, wanted, s)) return false;
            draft_keep(1, past, s);
            return true;
        }
        const uint32_t vars[2] = {(uint32_t) past, wanted};
        cudaMemcpyAsync(at_pos, vars, sizeof(vars), cudaMemcpyHostToDevice, s);
        return layers_and_head(1, past, false, nullptr, s, wanted > 0);
    }

    // Where an expert is best computed depends on how fast the bus is and how fast the processor. The first is asked of the driver,
    // the second timed once on real experts, and both are rounded to powers of two: noise, or a warm processor, must not change which
    // experts go where, or the last digits of the results would differ from one start to the next.
    // The speed of the bus is not timed: the link sleeps when idle, and one start in eight it was still at half its speed
    // after 400 ms of copies.
    static double link_speed(double* memory = nullptr) {
        int dev = 0;
        char bus[32] = {};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) != cudaSuccess) return kPaceLink;
        const double gb = nvidia_link_speed(bus, memory);
        return gb > 0.0 ? gb : kPaceLink;
    }
    static float pace_step(double ratio) { return (float) std::exp2(std::round(std::log2(std::min(16.0, std::max(1.0 / 16, ratio))))); }
    void measure_pace(size_t blob) {
        const char* off = std::getenv("DESIREEIA_NO_PACE");
        const char* fixed = std::getenv("DESIREEIA_DETERMINISTIC");
        if ((off && std::strcmp(off, "0") != 0) || (fixed && std::strcmp(fixed, "0") != 0) || !blob) return;
        using Clock = std::chrono::steady_clock;
        auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
        // The best time of a job, repeated until it has not got better for `still` ms: a sleeping processor takes a
        // while to come up to speed, and until then it looks slower than it is.
        auto best_of = [&](double still, double most, auto&& fn) {
            double best = 1e9;
            const auto begin = Clock::now();
            for (auto last = begin; since(last) < still && since(begin) < most;) {
                const auto t = Clock::now();
                fn();
                const double ms = since(t);
                if (ms < 0.97 * best) last = Clock::now();
                best = std::min(best, ms);
            }
            return best;
        };
        constexpr uint32_t kTokens = 16, kExperts = 8;
        uint32_t tried = 0;                            // the first layer with experts
        while (!pools[tried].blob) ++tried;
        const uint32_t experts = std::min(kExperts, c.n_expert);
        std::vector<float> in((size_t) kTokens * c.n_embd), out(in.size()), one(kTokens, 1.0f);
        for (size_t i = 0; i < in.size(); ++i) in[i] = (float) (i % 17) - 8.0f;
        std::vector<uint32_t> rows(kTokens);
        std::iota(rows.begin(), rows.end(), 0u);
        std::vector<HyExpertHost::Job> jobs;
        for (uint32_t x = 0; x < experts; ++x) jobs.push_back({x, rows.data(), one.data(), kTokens});
        const double cpu = best_of(60.0, 500.0, [&] { host->host_sum(tried, in.data(), jobs.data(), jobs.size(), out.data()); }) / (kTokens * experts);
        const float slower_bus = pace_step(kPaceLink / link_speed() * (double) blob / kPaceBlob), slower_cpu = pace_step(cpu / kPaceHost);
        host_token *= slower_cpu;
        passage *= slower_bus;
        passage_few *= slower_bus;
        passage_one *= slower_bus;
        ahead_bytes = (size_t) ((float) ahead_bytes / slower_bus);
        if (std::getenv("DESIREEIA_EXPERT_LOG"))
            std::fprintf(stderr, "pace: bus of %.1f GB/s (x%.2f), a token on the CPU takes %.4f ms (x%.2f)\n", link_speed(), slower_bus, cpu, slower_cpu);
    }
    // The machine the constants above were measured on: PCIe 4.0 x8, bytes of an expert, ms of a token on the CPU.
    static constexpr double kPaceLink = 16.0, kPaceBlob = 1.29 * 1048576.0, kPaceHost = 0.055;

    // What is left of the VRAM goes to the experts, after the activations of a block and what the cache will grow to.
    bool open_experts(size_t n_layers) {
        const size_t e = c.n_embd;
        pools.resize(n_layers);
        size_t mean = 0, largest = 0, with_experts = 0;
        for (uint32_t il = 0; il < n_layers; ++il) {
            Pool& p = pools[il];
            p.slot.assign(c.n_expert, -1);
            if (!layers[il].m.router.w) continue;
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
            p.many = p.together;
            p.halves = p.together && f <= 8192 && !std::getenv("DESIREEIA_CUDA_EXPERT_FLOAT");
            for (int part = 0; part < 3; ++part)
                ex_with_format(p.code[part], [&](auto fmt) {
                    constexpr int F = decltype(fmt)::value;
                    const uint32_t in = part == 2 ? f : e, out = part == 2 ? e : f;
                    p.many = p.many && eu_can<F, kEuMany>(in, out);
                    p.halves = p.halves && eu_can<F, kExBM>(in, out) && eu_can<F, kEuFew>(in, out);
                });
            for (int code : p.code) if (code == DESIREEIA_CUDA_FMT_Q8_0_FILE && !p.together) return false;   // only the tiles read it
            ++with_experts;
            mean += p.blob;
            largest = std::max(largest, p.blob);
        }
        if (!with_experts) return false;
        mean /= with_experts;
        chunk_bytes = std::max<size_t>(largest, (size_t) 32 << 20);
        bool ok = cudaStreamCreate(&copies) == cudaSuccess && cudaEventCreate(&ready) == cudaSuccess &&
                  cudaStreamCreate(&back) == cudaSuccess && cudaEventCreate(&inputs_there) == cudaSuccess &&
                  cudaMalloc(&exq, kHyGuess * e) == cudaSuccess && cudaMalloc(&exs, kHyGuess * e / 32 * 4) == cudaSuccess && cudaMalloc(&exsum, kHyGuess * e / 32 * 4) == cudaSuccess;
        for (Chunk& k : ring)
            ok = ok && cudaHostAlloc(&k.pinned, chunk_bytes, cudaHostAllocDefault) == cudaSuccess && cudaMalloc(&k.dev, chunk_bytes) == cudaSuccess &&
                 cudaEventCreate(&k.loaded) == cudaSuccess && cudaEventCreate(&k.used) == cudaSuccess;
        fine_bytes = std::max(largest, kFineBytes);
        for (Chunk& k : ring)
            for (size_t at = 0; ok && at + fine_bytes <= chunk_bytes; at += fine_bytes) {
                fine.push_back({k.pinned + at, k.dev + at});
                ok = cudaEventCreate(&fine.back().loaded) == cudaSuccess && cudaEventCreate(&fine.back().used) == cudaSuccess;
            }
        if (!ok) return false;
        if (c.n_expert <= 256) {
            if (cudaHostAlloc((void**) &host_next, (size_t) kHyGuess * c.n_expert * 4, cudaHostAllocDefault) != cudaSuccess) return false;
            drift.assign(layers.size() * c.n_expert, 0.0f);
            met.assign(layers.size(), 0);
            count_trips();
        }
        if (!open_lander(largest)) return false;
        measure_pace(mean);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const size_t keep = 2 * arena_floats * sizeof(float) + ((size_t) 256 << 20);
        size_t budget = free_b > keep ? free_b - keep : 0;
        if (const char* mb = std::getenv("DESIREEIA_EXPERT_VRAM_MB")) budget = std::min(budget, (size_t) std::max(0ll, std::atoll(mb)) << 20);
        // Which experts are resident follows the requests served before, and so do the last digits of the results.
        const char* fixed = std::getenv("DESIREEIA_DETERMINISTIC");
        if (fixed && std::strcmp(fixed, "0") != 0 && budget / mean < n_layers * c.n_expert) budget = 0;
        size_t lent = 0, total = 0;
        for (const Pool& p : pools) total += p.blob * c.n_expert;
        bool all_fit = budget >= total;
        // Without the passage, and with a smaller reserve, since nothing else will ask for memory at every block.
        // Windows already keeps back a good part of the memory from what it calls free.
#if defined(_WIN32)
        constexpr size_t kLeft = (size_t) 64 << 20;
#else
        constexpr size_t kLeft = (size_t) 160 << 20;
#endif
        if (!all_fit && !std::getenv("DESIREEIA_EXPERT_VRAM_MB") && can_choose()) {
            const size_t with_ring = free_b + kRing * chunk_bytes;
            bool fp16 = true;
            for (const Pool& p : pools) fp16 = fp16 && (!p.blob || (p.halves && p.many));
            if (with_ring < total + kLeft && fp16 && !slim && with_ring + 5 * wide_cells * sizeof(float) / 2 >= total + kLeft) {
                const size_t block = cap;
                free_block();
                cap = 0;
                slim = true;
                if (!reserve(block)) return false;
                cudaMemGetInfo(&free_b, &total_b);
            }
            if (free_b + kRing * chunk_bytes >= total + kLeft) {
                ring_on_device(false);
                all_fit = true;
            }
        }
        if (all_fit) budget = mean * n_layers * c.n_expert + mean;   // layers without experts take a share of the slots too
        if (budget && !all_fit && !std::getenv("DESIREEIA_EXPERT_VRAM_MB") && cap > kLendFrom) {
            float* const from[5] = {w1, w2, w3, w4, w5};
            const size_t begin = (kLendFrom * (wide_cells / cap) * sizeof(float) + 255) / 256 * 256, end = wide_cells * sizeof(float);
            size_t at[5] = {begin, begin, begin, begin, begin};
            for (bool any = true; any;) {              // in turn, so that every layer gets as many
                any = false;
                for (Pool& p : pools)
                    for (int b = 0; p.blob && b < 5; ++b)
                        if (at[b] + p.blob <= end) {
                            p.lent.push_back(reinterpret_cast<uint8_t*>(from[b]) + at[b]);
                            at[b] += p.blob;
                            ++lent;
                            any = true;
                            break;
                        }
            }
        }
        host->set_slots(budget / mean + lent);
        size_t made = 0;
        for (uint32_t il = 0; il < n_layers; ++il) {
            Pool& p = pools[il];
            if (!p.blob) continue;
            const uint32_t quota = host->quota(il);
            if (p.lent.size() >= quota) p.lent.resize(quota ? quota - 1 : 0);
            p.own = quota - (uint32_t) p.lent.size();
            host->withhold(il, (uint32_t) p.lent.size());
            if (!quota || cudaMalloc(&p.base, p.own * p.blob) != cudaSuccess) { p.base = nullptr; cudaGetLastError(); continue; }
            for (uint32_t i = p.own; i-- > 0;) p.free_slots.push_back((int32_t) i);
            made += p.own;
        }
        all_here = all_fit && can_choose() && fill_all();
        if (cudaGetLastError() != cudaSuccess) all_here = false;
        if (!all_here && !ring_on_device(true)) return false;
        if (!open_choice()) return false;
        if (!all_here) host->warm();
        if (std::getenv("DESIREEIA_EXPERT_LOG"))
            std::fprintf(stderr, "experts in VRAM: %zu and %zu in the prompt buffers, of %zu, %.0f MB free before%s\n", made, lent, n_layers * c.n_expert, free_b / 1048576.0, slim ? ", slim" : "");
        return true;
    }
};
