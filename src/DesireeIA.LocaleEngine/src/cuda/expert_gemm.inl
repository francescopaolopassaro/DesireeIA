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
    return FMT == DESIREEIA_CUDA_FMT_Q4_K ? 144 : FMT == DESIREEIA_CUDA_FMT_Q5_K ? 176 : iq_dev::block_bytes<FMT>();
}
// The formats with a minimum for every 32 weights, which share their first 16 bytes.
template <int FMT> __host__ __device__ constexpr bool ex_with_min() { return FMT == DESIREEIA_CUDA_FMT_Q4_K || FMT == DESIREEIA_CUDA_FMT_Q5_K; }
template <int FMT> __host__ __device__ constexpr uint32_t ex_block_weights() { return ex_with_min<FMT>() ? 256u : 32u * iq_dev::subs<FMT>(); }
// 32 weights as FP16.
template <int FMT>
__device__ __forceinline__ void ex_read(const uint8_t* row, uint32_t sub, __half* out) {
    if constexpr (ex_with_min<FMT>()) {
        constexpr bool five = FMT == DESIREEIA_CUDA_FMT_Q5_K;
        const uint8_t* b = row + (size_t) (sub / 8) * ex_block_bytes<FMT>();
        const int j = (int) (sub % 8);
        int sc, mn;
        kq_scale_min(j, b + 4, sc, mn);
        const float d = __half2float(reinterpret_cast<const __half*>(b)[0]) * (float) sc;
        const float m = __half2float(reinterpret_cast<const __half*>(b)[1]) * (float) mn;
        const uint32_t* q = reinterpret_cast<const uint32_t*>(b + (five ? 48 : 16) + (j / 2) * 32);
        const uint32_t* high = reinterpret_cast<const uint32_t*>(b + 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t v = (q[i] >> (4 * (j & 1))) & 0x0F0F0F0Fu;
            if (five) v |= ((high[i] >> j) & 0x01010101u) << 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) out[i * 4 + k] = __float2half(d * (float) ((v >> (8 * k)) & 255u) - m);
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
    const uint8_t* W = tile.w + (second ? off1 : off0) + (size_t) (r0 + tid % kExBN) * (k / ex_block_weights<FMT>()) * ex_block_bytes<FMT>();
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
            const float sc = scale ? scale[who ? who[pair] : pair] : kGatedScale;
            float* y = second ? y1 + (size_t) pair * rows : pair < turn ? y0 + (size_t) pair * rows : y1 + (size_t) (pair - turn) * rows;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<float2*>(y + r0 + wn * 32 + j * 8 + 2 * tq) = make_float2(acc[i][j][2 * half] * sc, acc[i][j][2 * half + 1] * sc);
        }
}

// The same product with the weights unpacked in registers, for the formats of whole 256-weight blocks below. What cost the
// time was not the arithmetic but the cache: every thread of a warp read another row, and another entry of the table.
// Here the blocks come to shared memory as they are, in pieces of 16 bytes that lie next to each other, the table comes
// once, and a thread builds only the four weights of its own fragment.
// Tile: 64 tokens x 256 rows, or 128 when 256 weights take more bytes; a warp has all the tokens and an eighth of the rows.
// Experts with many tokens: 128 tokens x 256 rows (128 for Q6_K), twice the products for the same decoding.
constexpr int kEuStages = 2, kEuThreads = 256;
// The weights are this much larger in FP16, which has few digits left below 1e-4.
constexpr float kExBoost = 64.0f;
// Rows of 64 FP16 without padding: the eight 16-byte chunks of a row are permuted by the row, against bank conflicts.
__device__ __forceinline__ int eu_at(int row, int chunk) { return row * kExBK + ((chunk ^ (row & 7)) << 3); }
template <int FMT> __host__ __device__ constexpr bool eu_format() {
    return FMT == DESIREEIA_CUDA_FMT_IQ3_XXS || FMT == DESIREEIA_CUDA_FMT_IQ3_S || FMT == DESIREEIA_CUDA_FMT_IQ4_XS || ex_with_min<FMT>() || FMT == DESIREEIA_CUDA_FMT_Q6_K ||
           FMT == DESIREEIA_CUDA_FMT_Q4_0 || FMT == DESIREEIA_CUDA_FMT_Q5_0 || FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE;
}
constexpr int kEuMany = 128, kEuFew = 32;              // tokens of a tile when experts have many, and of the last one of an expert
// Weights of a row brought in at a time: a block of 256, some of 32, or 64 of a block together with its
// first 16 bytes, where the scales are.
template <int FMT> __host__ __device__ constexpr bool eu_single() { return ex_block_weights<FMT>() == 32; }
template <int FMT, int M> __host__ __device__ constexpr bool eu_split() { return ex_with_min<FMT>() || FMT == DESIREEIA_CUDA_FMT_IQ4_XS; }
template <int FMT, int M> __host__ __device__ constexpr int eu_weights() {
    return eu_split<FMT, M>() || (M == kEuMany && eu_single<FMT>()) ? 64 : FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE ? 128 : 256;
}
template <int FMT, int M> __host__ __device__ constexpr int eu_bytes() { return ex_block_bytes<FMT>() * eu_weights<FMT, M>() / (int) ex_block_weights<FMT>(); }
// The 16-byte pieces that they touch: formats of a multiple of 16 bytes start on one, IQ4_XS on half of one.
template <int FMT, int M> __host__ __device__ constexpr int eu_pieces() {
    if (eu_split<FMT, M>()) return FMT == DESIREEIA_CUDA_FMT_Q4_K ? 3 : FMT == DESIREEIA_CUDA_FMT_Q5_K ? 5 : 4;
    return (eu_bytes<FMT, M>() + (ex_with_min<FMT>() ? 0 : FMT == DESIREEIA_CUDA_FMT_IQ4_XS ? 8 : 14) + 15) / 16;
}
template <int FMT, int M> __host__ __device__ constexpr int eu_rows() { return (M == kEuMany ? FMT != DESIREEIA_CUDA_FMT_Q6_K : eu_pieces<FMT, M>() <= 10) ? 256 : 128; }
// Not a multiple of 64 bytes where there is room for more: the eight rows a warp reads at once would share their banks.
template <int FMT, int M> __host__ __device__ constexpr int eu_pitch() {
    if (eu_split<FMT, M>()) return eu_pieces<FMT, M>() == 4 ? 80 : eu_pieces<FMT, M>() * 16;
    return M <= kExBM && eu_pieces<FMT, M>() <= 9 ? 144 : eu_pieces<FMT, M>() * 16;
}
template <int FMT> __host__ __device__ constexpr int eu_table_bytes() {
    return FMT == DESIREEIA_CUDA_FMT_IQ3_XXS ? 1024 : FMT == DESIREEIA_CUDA_FMT_IQ3_S ? 2048 : FMT == DESIREEIA_CUDA_FMT_IQ4_XS ? 512 : 0;
}
template <int FMT, int M> __host__ __device__ constexpr size_t eu_smem_bytes() {
    return (size_t) kEuStages * M * kExBK * sizeof(__half) + 2 * eu_rows<FMT, M>() * eu_pitch<FMT, M>() + eu_table_bytes<FMT>();
}
__device__ __forceinline__ uint32_t eu_load4(const unsigned char* p) {     // 2-byte aligned
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}
// The small tiles keep to the registers that let two blocks share a processor: alone, one would mostly wait for memory.
// Gated: half the rows of a block are of `up` (off1), the others the same ones of `gate` (off0), and what it writes is
// silu(gate) * up / kGatedScale in FP16, the input of the third product: neither of the two goes through memory.
// Without `scale`, the input was made that way.
template <int FMT, int M, bool Gated = false>
__global__ void __launch_bounds__(kEuThreads, (M < kEuMany && eu_split<FMT, M>() ? 2 : 1)) eu_gemm_kernel(const ExTile* __restrict__ tiles, size_t off0, size_t off1, const __half* __restrict__ A,
                                                       const float* __restrict__ scale, const uint32_t* __restrict__ who, float* __restrict__ y0,
                                                       float* __restrict__ y1, uint32_t turn, uint32_t k, uint32_t rows, bool halves) {
    // halves: y0 and y1 are FP16. What reads them next is FP16 as well, and the memory bus has half the work.
    extern __shared__ __align__(16) unsigned char eu_smem[];
    constexpr int BN = eu_rows<FMT, M>(), WK = eu_weights<FMT, M>(), PARTS = WK / kExBK, FROM = M * 8 / kEuThreads, LD = eu_pitch<FMT, M>(), WR = BN / (kEuThreads / 32), NT = WR / 8, BB = ex_block_bytes<FMT>() * WK / (int) ex_block_weights<FMT>(), CH = eu_pieces<FMT, M>();
    constexpr bool SPLIT = eu_split<FMT, M>();         // 64 weights of a block of 256, behind its first 16 bytes
    constexpr bool single = FMT == DESIREEIA_CUDA_FMT_Q4_0 || FMT == DESIREEIA_CUDA_FMT_Q5_0 || FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE;    // a block is 32 weights
    // What the bytes of a weight are offset by.
    constexpr float zero = ex_with_min<FMT>() ? 0.0f : FMT == DESIREEIA_CUDA_FMT_Q6_K ? 32.0f : FMT == DESIREEIA_CUDA_FMT_Q4_0 ? 8.0f : FMT == DESIREEIA_CUDA_FMT_Q5_0 ? 16.0f : 128.0f;
    __half* const As = reinterpret_cast<__half*>(eu_smem);                                   // [2][M][64]
    unsigned char* const Ws = eu_smem + (size_t) kEuStages * M * kExBK * sizeof(__half);      // [2][BN][LD]
    unsigned char* const Ts = Ws + 2 * BN * LD;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = lane >> 2, tq = lane & 3;
    const ExTile tile = tiles[blockIdx.y];
    if (!tile.count) return;
    const uint32_t second = Gated ? 0 : blockIdx.x / (rows / BN), r0 = Gated ? blockIdx.x * (BN / 2) : blockIdx.x % (rows / BN) * BN;
    const size_t row_bytes = (size_t) k * ex_block_bytes<FMT>() / ex_block_weights<FMT>();
    const uint8_t* const W = tile.w + (Gated || second ? off1 : off0) + (size_t) r0 * row_bytes;
    const uint8_t* const W2 = tile.w + off0 + (size_t) r0 * row_bytes;
    auto row_at = [&](int row) { return Gated && row >= BN / 2 ? W2 + (row - BN / 2) * row_bytes : W + row * row_bytes; };
    const int nk = (int) (k / kExBK), groups = ((int) tile.count + 15) / 16;

    if (FMT == DESIREEIA_CUDA_FMT_IQ3_XXS && tid < 256) reinterpret_cast<uint32_t*>(Ts)[tid] = iq_dev::iq3xxs_grid[tid];
    if (FMT == DESIREEIA_CUDA_FMT_IQ3_S && tid < 256) { reinterpret_cast<uint32_t*>(Ts)[tid] = iq_dev::iq3s_grid[tid]; reinterpret_cast<uint32_t*>(Ts)[tid + 256] = iq_dev::iq3s_grid[tid + 256]; }
    // The values of two nibbles at once.
    if (FMT == DESIREEIA_CUDA_FMT_IQ4_XS && tid < 256) reinterpret_cast<uint16_t*>(Ts)[tid] = (uint16_t) ((uint8_t) iq_dev::kvalues_iq4nl[tid & 15] | ((uint32_t) (uint8_t) iq_dev::kvalues_iq4nl[tid >> 4] << 8));

    // Pieces of 16 bytes of A for each thread and step of 64 columns.
    const __half* from[FROM];
    #pragma unroll
    for (int i = 0; i < FROM; ++i) {
        const uint32_t c = tid + i * kEuThreads, t = c / 8;
        from[i] = t < tile.count ? A + (size_t) (who ? who[tile.pair + t] : tile.pair + t) * k + (c % 8) * 8 : nullptr;
    }
    auto load_a = [&](int kt) {
        #pragma unroll
        for (int i = 0; i < FROM; ++i) {
            const int c = tid + i * kEuThreads;
            if (from[i]) cp_async16(As + (kt % kEuStages) * M * kExBK + eu_at(c / 8, c % 8), from[i] + kt * kExBK, true);
        }
    };
    // The next WK weights of every row: the 16-byte pieces they touch.
    auto load_w = [&](int blk) {
        for (int c = tid; c < BN * CH; c += kEuThreads) {
            const int row = c / CH;
            if (SPLIT) {
                // Piece 0: the start of the block; then the four bits of 64 weights; then, for Q5_K, the fifth ones of the block.
                const uint8_t* const block = row_at(row) + (size_t) (blk / 4) * ex_block_bytes<FMT>();
                const int n = c % CH - 1, quarter = blk % 4;
                const uintptr_t from = reinterpret_cast<uintptr_t>(block) + (n < 0 ? 0 : FMT == DESIREEIA_CUDA_FMT_IQ4_XS ? 8 + quarter * 32
                                       : FMT == DESIREEIA_CUDA_FMT_Q4_K ? 16 + quarter * 32 : n < 2 ? 48 + quarter * 32 : -16);
                const uintptr_t piece = (from & ~(uintptr_t) 15) + (n < 0 ? 0 : n * 16);
                cp_async16(Ws + ((blk & 1) * BN + row) * LD + (c % CH) * 16, reinterpret_cast<const uint8_t*>(piece),
                           FMT != DESIREEIA_CUDA_FMT_IQ4_XS || n < 0 || piece < from + 32);
                continue;
            }
            const uintptr_t at = reinterpret_cast<uintptr_t>(row_at(row) + (size_t) blk * BB) & ~(uintptr_t) 15;
            cp_async16(Ws + ((blk & 1) * BN + row) * LD + (c % CH) * 16, reinterpret_cast<const uint8_t*>(at) + (c % CH) * 16,
                       at + (c % CH) * 16 < reinterpret_cast<uintptr_t>(row_at(row) + (size_t) (blk + 1) * BB));
        }
    };

    float acc[M / 16][NT][4];
    #pragma unroll
    for (int i = 0; i < M / 16; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    load_w(0);
    load_a(0);
    cp_async_commit();
    int bo[NT], qo[NT];                                // where in Ws the block of each of this thread's rows is, and its four bits
    #define EU_B(j) (Ws + bo[j])
    #define EU_Q(j) (Ws + qo[j])
    float d[NT], dm[NT];
    for (int kt = 0; kt < nk; ++kt) {
        cp_async_wait<0>();
        __syncthreads();
        const int blk = kt / PARTS, part = kt % PARTS;
        if (part == 0 && kt + PARTS < nk) load_w(blk + 1); // over the block before this one: everyone is done with it
        if (kt + 1 < nk) load_a(kt + 1);
        cp_async_commit();
        const __half* as = As + (kt % kEuStages) * M * kExBK;
        if (part == 0)
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int row = warp * WR + j * 8 + g;
                bo[j] = ((blk & 1) * BN + row) * LD + (int) (reinterpret_cast<uintptr_t>(row_at(row) + (SPLIT ? (size_t) (blk / 4) * ex_block_bytes<FMT>() : (size_t) blk * BB)) & 15);
                // The four bits, as if the whole block were there.
                qo[j] = SPLIT ? ((blk & 1) * BN + row) * LD + 16 + (FMT == DESIREEIA_CUDA_FMT_IQ4_XS ? (bo[j] & 15) ^ 8 : 0) - (blk % 4) * 32
                              : bo[j] + (FMT == DESIREEIA_CUDA_FMT_IQ4_XS ? 8 : FMT == DESIREEIA_CUDA_FMT_Q5_K ? 48 : 16);
                if (!single) d[j] = __half2float(*reinterpret_cast<const __half*>(EU_B(j) + (FMT == DESIREEIA_CUDA_FMT_Q6_K ? 208 : 0))) * kExBoost;
                if (ex_with_min<FMT>()) dm[j] = __half2float(reinterpret_cast<const __half*>(EU_B(j))[1]) * kExBoost;
            }
        #pragma unroll 1
        for (int two = 0; two < 2; ++two) {            // 32 weights
            const int sub = (SPLIT ? blk % 4 : part) * 2 + two;
            uint32_t signs[NT], ninth[NT];
            __half2 sc[NT], mn[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (FMT == DESIREEIA_CUDA_FMT_IQ3_XXS) {
                    signs[j] = eu_load4(EU_B(j) + 66 + 4 * sub);
                    sc[j] = __float2half2_rn(d[j] * (0.5f + (float) (signs[j] >> 28)) * 0.5f);
                } else if (FMT == DESIREEIA_CUDA_FMT_IQ3_S) {
                    signs[j] = eu_load4(EU_B(j) + 74 + 4 * sub);
                    ninth[j] = EU_B(j)[66 + sub];
                    sc[j] = __float2half2_rn(d[j] * (float) (1 + 2 * ((EU_B(j)[106 + sub / 2] >> (4 * (sub & 1))) & 15)));
                } else if (FMT == DESIREEIA_CUDA_FMT_IQ4_XS) {
                    const uint32_t high = *reinterpret_cast<const uint16_t*>(EU_B(j) + 2);
                    sc[j] = __float2half2_rn(d[j] * (float) ((int) (((EU_B(j)[4 + sub / 2] >> (4 * (sub & 1))) & 15u) | (((high >> (2 * sub)) & 3u) << 4)) - 32));
                } else if (single) {
                    sc[j] = __float2half2_rn(__half2float(*reinterpret_cast<const __half*>(EU_B(j) + sub * ex_block_bytes<FMT>())) * kExBoost);
                } else if (ex_with_min<FMT>()) {
                    int s6, m6;
                    kq_scale_min(sub, EU_B(j) + 4, s6, m6);
                    sc[j] = __float2half2_rn(d[j] * (float) s6);
                    mn[j] = __float2half2_rn(-dm[j] * (float) m6);
                }
            }
            // 16 weights. The order of the inner index is free as long as both sides agree: a thread takes four weights in
            // a row, one entry of the table, instead of two halves of two entries.
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t bf[NT][2];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t q;                        // four bytes, offset to be unsigned
                    if (FMT == DESIREEIA_CUDA_FMT_IQ3_XXS || FMT == DESIREEIA_CUDA_FMT_IQ3_S) {
                        const int l = half * 4 + tq;
                        uint32_t at = EU_B(j)[2 + sub * 8 + l], s;
                        if (FMT == DESIREEIA_CUDA_FMT_IQ3_S) {
                            at |= ((ninth[j] >> l) & 1u) << 8;
                            s = signs[j] >> (4 * l);
                        } else {
                            const uint32_t s7 = (signs[j] >> (7 * (l / 2))) & 127u;
                            s = (s7 | ((uint32_t) (__popc(s7) & 1) << 7)) >> (4 * (l & 1));
                        }
                        q = (uint32_t) iq_dev::flip(reinterpret_cast<const uint32_t*>(Ts)[at], s) ^ 0x80808080u;
                    } else if (FMT == DESIREEIA_CUDA_FMT_IQ4_XS) {
                        const uint32_t v = (*reinterpret_cast<const uint32_t*>(EU_Q(j) + sub * 16 + 4 * tq) >> (4 * half)) & 0x0F0F0F0Fu;
                        const uint32_t z = v | (v >> 4);
                        q = ((uint32_t) reinterpret_cast<const uint16_t*>(Ts)[z & 255u] | ((uint32_t) reinterpret_cast<const uint16_t*>(Ts)[(z >> 16) & 255u] << 16)) ^ 0x80808080u;
                    } else if (ex_with_min<FMT>()) {
                        constexpr bool five = FMT == DESIREEIA_CUDA_FMT_Q5_K;
                        q = (*reinterpret_cast<const uint32_t*>(EU_Q(j) + (sub / 2) * 32 + half * 16 + 4 * tq) >> (4 * (sub & 1))) & 0x0F0F0F0Fu;
                        if (five) q |= ((*reinterpret_cast<const uint32_t*>(EU_B(j) + (SPLIT ? 48 : 16) + half * 16 + 4 * tq) >> sub) & 0x01010101u) << 4;
                    } else if (FMT == DESIREEIA_CUDA_FMT_Q6_K) {
                        const int at = half * 16 + 4 * tq, s = sub & 3;
                        q = ((eu_load4(EU_B(j) + (sub / 4) * 64 + (s & 1) * 32 + at) >> (4 * (s / 2))) & 0x0F0F0F0Fu) |
                            (((eu_load4(EU_B(j) + 128 + (sub / 4) * 32 + at) >> (2 * s)) & 0x03030303u) << 4);
                        sc[j] = __float2half2_rn(d[j] * (float) reinterpret_cast<const int8_t*>(EU_B(j))[192 + 2 * sub + half]);
                    } else if (FMT == DESIREEIA_CUDA_FMT_Q8_0_FILE) {
                        q = eu_load4(EU_B(j) + sub * 34 + 2 + half * 16 + 4 * tq) ^ 0x80808080u;
                    } else if (FMT == DESIREEIA_CUDA_FMT_Q4_0) {
                        q = (eu_load4(EU_B(j) + sub * 18 + 2 + 4 * tq) >> (4 * half)) & 0x0F0F0F0Fu;
                    } else {
                        const uint32_t high = (eu_load4(EU_B(j) + sub * 22 + 2) >> (half * 16 + 4 * tq)) & 15u;
                        q = ((eu_load4(EU_B(j) + sub * 22 + 6 + 4 * tq) >> (4 * half)) & 0x0F0F0F0Fu) | (((high * 0x00204081u) & 0x01010101u) << 4);
                    }
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t p = __byte_perm(q, 0x64u, h ? 0x4342 : 0x4140);
                        const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&p), __float2half2_rn(1024.0f + zero));
                        const __half2 w = ex_with_min<FMT>() ? __hfma2(v, sc[j], mn[j]) : __hmul2(v, sc[j]);
                        bf[j][h] = *reinterpret_cast<const uint32_t*>(&w);
                    }
                }
                #pragma unroll
                for (int i = 0; i < M / 16; ++i) {
                    if (i >= groups) continue;
                    const int chunk = (two * 2 + half) * 2 + tq / 2;
                    const uint2 lo = *reinterpret_cast<const uint2*>(as + eu_at(i * 16 + g, chunk) + 4 * (tq & 1));
                    const uint2 hi = *reinterpret_cast<const uint2*>(as + eu_at(i * 16 + g + 8, chunk) + 4 * (tq & 1));
                    const uint32_t af[4] = {lo.x, hi.x, lo.y, hi.y};
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma_f16_16816(acc[i][j], af, bf[j][0], bf[j][1]);
                }
            }
        }
    }
    #undef EU_B
    #undef EU_Q
    cp_async_wait<0>();

    if constexpr (Gated) {
        constexpr int GL = BN / 2 + 8;                 // the eight rows a warp touches at once lie in different banks
        static_assert(eu_smem_bytes<FMT, M>() >= (size_t) M * GL * sizeof(__half), "the values of gate need more room");
        __half* const G = reinterpret_cast<__half*>(eu_smem);
        const bool is_gate = warp >= kEuThreads / 64;
        const int col = (warp % (kEuThreads / 64)) * WR + 2 * tq;
        auto half2 = [](float a, float b) { return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f)); };
        __syncthreads();                               // everyone is done with the weights and the tokens
        // Each side hands over half of the tokens and finishes the other half: nobody waits for anybody.
        // The barrier for the compiler: it would read all the values at once, and run out of registers.
        #define EU_ONE_AT_A_TIME asm volatile("" ::: "memory")
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll
            for (int i = 0; i < M / 16; ++i) {
                if (((i < M / 32) == is_gate) != (pass == 0)) continue;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t t = i * 16 + g + half * 8, pair = tile.pair + t;
                    if (t >= tile.count) continue;
                    EU_ONE_AT_A_TIME;
                    const float sc = scale[who ? who[pair] : pair] / kExBoost;
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const float a = acc[i][j][2 * half] * sc, b = acc[i][j][2 * half + 1] * sc;
                        __half2* const kept = reinterpret_cast<__half2*>(G + t * GL + col + j * 8);
                        if (pass == 0) { *kept = half2(a, b); continue; }
                        const float2 by = __half22float2(*kept);
                        const float u0 = is_gate ? by.x : a, u1 = is_gate ? by.y : b, g0 = is_gate ? a : by.x, g1 = is_gate ? b : by.y;
                        reinterpret_cast<__half2*>(y0)[((size_t) pair * rows + r0 + col + j * 8) / 2] =
                            half2(u0 * hy_silu(g0) * (1.0f / kGatedScale), u1 * hy_silu(g1) * (1.0f / kGatedScale));
                    }
                }
            }
            __syncthreads();
        }
        #undef EU_ONE_AT_A_TIME
        return;
    }

    #pragma unroll
    for (int i = 0; i < M / 16; ++i)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t t = i * 16 + g + half * 8, pair = tile.pair + t;
            if (t >= tile.count) continue;
            const float sc = (scale ? scale[who ? who[pair] : pair] : kGatedScale) / kExBoost;
            float* const base = second || pair >= turn ? y1 : y0;
            const size_t at = (size_t) (second || pair < turn ? pair : pair - turn) * rows + r0 + warp * WR + 2 * tq;
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float a = acc[i][j][2 * half] * sc, b = acc[i][j][2 * half + 1] * sc;
                if (halves) reinterpret_cast<__half2*>(base)[(at + j * 8) / 2] = __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
                else *reinterpret_cast<float2*>(base + at + j * 8) = make_float2(a, b);
            }
        }
}

template <int FMT, int M>
bool eu_fits() {
    static const bool ok = cudaFuncSetAttribute(eu_gemm_kernel<FMT, M>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) eu_smem_bytes<FMT, M>()) == cudaSuccess;
    return ok;
}
// Whether `up` and `gate`, of this format, can be taken together whatever the tile.
template <int FMT>
bool eu_can_gate(uint32_t k, uint32_t rows) {
    if constexpr (eu_format<FMT>()) {
        static const bool on = std::getenv("DESIREEIA_CUDA_NO_EXPERT_GATED") == nullptr;
        static const bool fits =
            cudaFuncSetAttribute(eu_gemm_kernel<FMT, kEuMany, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) eu_smem_bytes<FMT, kEuMany>()) == cudaSuccess &&
            cudaFuncSetAttribute(eu_gemm_kernel<FMT, kExBM, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) eu_smem_bytes<FMT, kExBM>()) == cudaSuccess &&
            cudaFuncSetAttribute(eu_gemm_kernel<FMT, kEuFew, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) eu_smem_bytes<FMT, kEuFew>()) == cudaSuccess;
        return on && fits && k % 256 == 0 && rows % 256 == 0;
    }
    return false;
}
template <int FMT>
void ex_launch_gated(const uint32_t (&n)[3], const ExTile* tiles, size_t gate, size_t up, const __half* A, const float* scale, const uint32_t* who,
                     __half* y, uint32_t k, uint32_t rows, cudaStream_t s) {
    if constexpr (eu_format<FMT>()) {
        auto go = [&](auto tokens, uint32_t n_tiles, const ExTile* tiles) {
            constexpr int M = decltype(tokens)::value;
            if (n_tiles) eu_gemm_kernel<FMT, M, true><<<dim3(2 * rows / eu_rows<FMT, M>(), n_tiles), kEuThreads, eu_smem_bytes<FMT, M>(), s>>>(
                tiles, gate, up, A, scale, who, reinterpret_cast<float*>(y), nullptr, ~0u, k, rows, true);
        };
        go(std::integral_constant<int, kEuMany>{}, n[0], tiles);
        go(std::integral_constant<int, kExBM>{}, n[1], tiles + n[0]);
        go(std::integral_constant<int, kEuFew>{}, n[2], tiles + n[0] + n[1]);
    }
}
// Every tile of `mats` matrices, with the fastest kernel this format, this shape and this board have.
template <int FMT, int M>
bool eu_can(uint32_t k, uint32_t rows) {
    if constexpr (eu_format<FMT>()) return rows % eu_rows<FMT, M>() == 0 && k % 256 == 0 && eu_fits<FMT, M>();
    return false;
}
// n[0] tiles of up to kEuMany tokens, only where eu_can says so for every matrix, n[1] of up to kExBM, n[2] of up to kEuFew.
template <int FMT>
void ex_launch(uint32_t mats, const uint32_t (&n)[3], const ExTile* tiles, size_t off0, size_t off1, const __half* A, const float* scale, const uint32_t* who,
               float* y0, float* y1, uint32_t turn, uint32_t k, uint32_t rows, bool halves, cudaStream_t s) {
    if constexpr (eu_format<FMT>()) {
        auto go = [&](auto tokens, uint32_t n_tiles, const ExTile* tiles) {
            if (!n_tiles) return;
            constexpr int M = decltype(tokens)::value;
            eu_gemm_kernel<FMT, M><<<dim3(mats * rows / eu_rows<FMT, M>(), n_tiles), kEuThreads, eu_smem_bytes<FMT, M>(), s>>>(tiles, off0, off1, A, scale, who, y0, y1, turn, k, rows, halves);
        };
        go(std::integral_constant<int, kEuMany>{}, n[0], tiles);
        if (eu_can<FMT, kExBM>(k, rows) && eu_can<FMT, kEuFew>(k, rows)) {
            go(std::integral_constant<int, kExBM>{}, n[1], tiles + n[0]);
            return go(std::integral_constant<int, kEuFew>{}, n[2], tiles + n[0] + n[1]);
        }
    }
    if (n[1] + n[2]) ex_gemm_kernel<FMT><<<dim3(mats * rows / kExBN, n[1] + n[2]), 256, ex_smem_bytes(), s>>>(tiles + n[0], off0, off1, A, scale, who, y0, y1, turn, k, rows);
}

// y[token] += its experts, always in the same order. at[token][j]: the pair, or ~0 when it is not here.
template <typename V>
__global__ void ex_sum_kernel(const V* __restrict__ y0, const V* __restrict__ y1, uint32_t turn, const uint32_t* __restrict__ at,
                              const float* __restrict__ weight, uint32_t used, uint32_t e, size_t cells, float* __restrict__ y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const size_t t = i / e, c = i % e;
    float v = 0.0f;
    for (uint32_t j = 0; j < used; ++j) {
        const uint32_t p = at[t * used + j];
        if (p != ~0u) v += weight[t * used + j] * ex_float(p < turn ? y0[(size_t) p * e + c] : y1[(size_t) (p - turn) * e + c]);
    }
    y[i] += v;
}

template <typename Fn>
bool ex_with_format(int fmt, Fn&& fn) {
    switch (fmt) {
        case DESIREEIA_CUDA_FMT_Q4_K: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q4_K>()); return true;
        case DESIREEIA_CUDA_FMT_Q5_K: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q5_K>()); return true;
        case DESIREEIA_CUDA_FMT_Q6_K: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q6_K>()); return true;
        case DESIREEIA_CUDA_FMT_Q4_0: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q4_0>()); return true;
        case DESIREEIA_CUDA_FMT_Q5_0: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q5_0>()); return true;
        case DESIREEIA_CUDA_FMT_Q8_0_FILE: fn(std::integral_constant<int, DESIREEIA_CUDA_FMT_Q8_0_FILE>()); return true;
    }
    return iq_dev::with_format(fmt, fn);
}
bool ex_ready(int fmt) {
    bool ok = false;
    return cuda_sm_major() >= 8 && ex_with_format(fmt, [&](auto f) {
        ok = cudaFuncSetAttribute(ex_gemm_kernel<decltype(f)::value>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ex_smem_bytes()) == cudaSuccess;
    }) && ok;
}

} // namespace
