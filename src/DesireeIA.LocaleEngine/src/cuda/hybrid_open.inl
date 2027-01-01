// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// Opening the device engines and what the host calls on them. Included by backend_cuda.cu after the two of them.

HyDev* hy_dev_open(const HyConfig& c, const std::vector<HyLayer>& layers, const HyMat& head, const float* out_norm,
                   const HyMix* head_mix, HyExpertHost* experts, const HyDraft* draft) {
    slot_use(0);
    if (cuda_sm_major() < 5 || (!c.plain && c.state_size != 64 && c.state_size != 128 && c.state_size != 256) || c.head_dim > 256 || c.head_dim % 32) return nullptr;
    int limit = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const int st = (int) c.state_size;
    if (hy_attn_smem((int) c.head_dim) > (size_t) limit || hy_state_smem(kHyTok, st, false) > (size_t) limit) return nullptr;
    cudaFuncSetAttribute(hy_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hy_attn_smem((int) c.head_dim));
    cudaFuncSetAttribute(hy_state_kernel<kHyTok, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hy_state_smem(kHyTok, st, false));
    const bool inside = hy_state_smem(kHyTok, st, true) <= (size_t) limit &&
                        cudaFuncSetAttribute(hy_state_kernel<kHyTok, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) hy_state_smem(kHyTok, st, true)) == cudaSuccess;

    if (c.streams && ((!head_mix && !c.plain) || !experts || !c.n_expert || c.n_used > 16 || c.n_ff_expert % 32 || c.idx_heads > 16 || c.idx_dim > 256)) return nullptr;
    HyMulti* multi = c.streams ? new HyMulti : nullptr;
    std::unique_ptr<HyDev> d(multi ? multi : new HyDev);
    d->c = c;
    d->state_inside = inside;
    d->head = head;
    bool ok = true;
    auto up = [&](const float* v, size_t n) -> float* {
        if (!v) return nullptr;
        float* p = g4_upload(v, n);
        if (p) d->owned.push_back(p); else ok = false;
        return p;
    };
    d->out_norm = up(out_norm, c.n_embd);
    auto own = [&](HyMat& m) {                        // float matrices come from host memory
        if (m.format != -1) return;
        m.w = up(static_cast<const float*>(m.w), (size_t) m.rows * m.cols);
        m.format = DESIREEIA_CUDA_FMT_F32;
    };
    const size_t flat = (size_t) c.streams * c.n_embd;
    auto mixer = [&](const HyMix& in) {
        HyDevMix m;
        m.m = in;
        m.norm = up(in.norm, flat);
        for (HyMat* x : {&m.m.down, &m.m.inject, &m.m.up}) own(*x);
        return m;
    };
    std::vector<float> freq(c.n_rot / 2);
    for (size_t i = 0; i < freq.size(); ++i) freq[i] = std::pow(c.rope_base, -2.0f * (float) i / (float) c.n_rot);
    d->freq = up(freq.data(), freq.size());
    for (const HyLayer& in : layers) {
        HyDevLayer l;
        l.m = in;
        l.attn_norm = up(in.attn_norm, c.n_embd);
        l.ffn_norm = up(in.ffn_norm, c.n_embd);
        for (HyMat* x : {&l.m.router, &l.m.shared_gate, &l.m.index_q, &l.m.index_k, &l.m.ngram_key, &l.m.ngram_value}) own(*x);
        if (c.plain) { l.attn_mix.norm = l.attn_norm; l.ffn_mix.norm = l.ffn_norm; }
        else if (multi) { l.attn_mix = mixer(in.attn_mix); l.ffn_mix = mixer(in.ffn_mix); }
        l.index_q_norm = up(in.index_q_norm, c.idx_dim);
        l.index_k_norm = up(in.index_k_norm, c.idx_dim);
        if (in.ngram_conv) {
            l.ngram_norm_key = up(in.ngram_norm_key, flat);
            l.ngram_norm_query = up(in.ngram_norm_query, flat);
            l.ngram_norm_conv = up(in.ngram_norm_conv, flat);
            l.ngram_conv = up(in.ngram_conv, flat * c.ngram_taps);
            l.ngram_at = d->arena_floats;
            d->arena_floats += (size_t) (c.ngram_taps - 1) * c.ngram * flat;
        }
        if (in.recurrent) {
            l.conv = up(in.conv, d->channels() * c.conv_kernel);
            l.dt = up(in.dt, c.v_heads);
            l.a = up(in.a, c.v_heads);
            l.ssm_norm = up(in.ssm_norm, c.state_size);
            l.past_at = d->arena_floats;
            d->arena_floats += d->channels() * (c.conv_kernel - 1);
            l.state_at = d->arena_floats;
            d->arena_floats += (size_t) c.v_heads * c.state_size * c.state_size;
        } else {
            const size_t q_dim = (size_t) c.n_head * c.head_dim, kv_dim = (size_t) c.n_head_kv * c.head_dim;
            l.q_norm = up(in.q_norm, c.full_norm ? q_dim : c.head_dim);
            l.k_norm = up(in.k_norm, c.full_norm ? kv_dim : c.head_dim);
            l.q_bias = up(in.q_bias, q_dim);
            l.k_bias = up(in.k_bias, kv_dim);
            l.v_bias = up(in.v_bias, kv_dim);
            l.router_bias = up(in.router_bias, c.n_expert);
        }
        d->layers.push_back(l);
    }
    ok = ok && cudaMalloc(&d->at_pos, 2 * sizeof(uint32_t)) == cudaSuccess && cudaMalloc(&d->arena, std::max<size_t>(d->arena_floats, 1) * sizeof(float)) == cudaSuccess &&
         cudaMalloc(&d->logits, (size_t) c.n_vocab * sizeof(float)) == cudaSuccess && d->reserve(128);
    if (multi && ok) {
        if (c.plain) multi->head_mix.norm = d->out_norm; else multi->head_mix = mixer(*head_mix);
        multi->host = experts;
        multi->stack = (uint32_t) layers.size() - (draft ? 1 : 0);
        if (draft) {
            HyMulti::Drafter& a = multi->drafter;
            a.join = draft->join;
            own(a.join);
            a.token_norm = up(draft->token_norm, c.n_embd);
            a.stream_norm = up(draft->stream_norm, flat);
            a.head = mixer(draft->head);
            ok = ok && cudaMalloc(&a.rows, HyMulti::kDraftRows * flat * sizeof(float)) == cudaSuccess;
            if (a.rows) d->owned.push_back(a.rows);
        }
        if (ok && c.ngram) {
            ok = cudaMalloc(&multi->tail, (size_t) (c.ngram_taps - 1) * c.ngram * flat * sizeof(float)) == cudaSuccess;
            if (ok) d->owned.push_back(multi->tail);
        }
        ok = ok && d->reserve(kHyStreamBlock) && d->reserve_kv(1, 0, scratch_stream());
    }
    if (!ok) { cudaGetLastError(); return nullptr; }
    hy_dev_reset(d.get());
    d->prepare_short_head(scratch_stream());
    if (multi && !multi->open_experts(layers.size())) { cudaGetLastError(); return nullptr; }
    return d.release();
}

void hy_dev_close(HyDev* d) { delete d; }

size_t hy_dev_draft_from(HyDev* d, size_t past) { return d->c.streams ? static_cast<HyMulti*>(d)->draft_from(past) : past; }
bool hy_dev_draft(HyDev* d, const float* rows, size_t n, size_t at, bool chained, uint32_t words, int32_t& token, float& sure) {
    return d->c.streams && static_cast<HyMulti*>(d)->draft(rows, n, at, chained, words, token, sure);
}

void hy_dev_embedded(HyDev* d, const float* rows, std::function<void()> later) {
    if (!d->c.streams) return;
    static_cast<HyMulti*>(d)->embedded_in = rows;
    static_cast<HyMulti*>(d)->embedded_later = std::move(later);
}

void hy_dev_reset(HyDev* d) {
    slot_use(0);
    cudaMemset(d->arena, 0, d->arena_floats * sizeof(float));
}

// Copies the recurrent state to a slot, or back.
static bool hy_slot(HyDev* d, size_t slot) {
    slot_use(0);
    if (d->saved.size() <= slot) d->saved.resize(slot + 1, nullptr);
    return d->saved[slot] || cudaHostAlloc((void**) &d->saved[slot], d->arena_floats * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
}
bool hy_dev_save(HyDev* d, size_t slot) {
    if (!hy_slot(d, slot)) return false;
    return cudaMemcpyAsync(d->saved[slot], d->arena, d->arena_floats * sizeof(float), cudaMemcpyDeviceToHost, scratch_stream()) == cudaSuccess;
}
bool hy_dev_load(HyDev* d, size_t slot) {
    slot_use(0);
    if (slot >= d->saved.size() || !d->saved[slot]) return false;
    return cudaMemcpyAsync(d->arena, d->saved[slot], d->arena_floats * sizeof(float), cudaMemcpyHostToDevice, scratch_stream()) == cudaSuccess;
}
static bool hy_spare(HyDev* d) { return d->spare || d->claim_memory(&d->spare, d->arena_floats * sizeof(float)); }

// The next block, of kHyGuess tokens at the most, can be taken back in part: hy_dev_replay leaves its first `keep` tokens.
bool hy_dev_note(HyDev* d) {
    slot_use(0);
    d->noting = d->open_notes() && hy_spare(d) &&
                cudaMemcpyAsync(d->spare, d->arena, d->arena_floats * sizeof(float), cudaMemcpyDeviceToDevice, scratch_stream()) == cudaSuccess;
    return d->noting;
}
bool hy_dev_replay(HyDev* d, size_t keep) {
    slot_use(0);
    return keep > 0 && keep <= kHyGuess && d->spare &&
           cudaMemcpyAsync(d->arena, d->spare, d->arena_floats * sizeof(float), cudaMemcpyDeviceToDevice, scratch_stream()) == cudaSuccess &&
           d->replay(keep, scratch_stream());
}

// cut in (0, n): the state after the first `cut` tokens also goes to `slot`.
int hy_dev_block(HyDev* d, const float* x, size_t n, size_t past, bool all, float* logits, size_t cut, size_t slot) {
    const bool split = cut > 0 && cut < n;
    if (split && (!hy_slot(d, slot) || !hy_spare(d))) return DESIREEIA_ERR_IO;
    d->cut = split ? cut : 0;
    d->copy = split ? d->spare : nullptr;
    const int rc = d->block(x, n, past, all, logits);
    d->copy = nullptr;
    d->noting = false;
    if (split && rc == DESIREEIA_OK)
        cudaMemcpyAsync(d->saved[slot], d->spare, d->arena_floats * sizeof(float), cudaMemcpyDeviceToHost, scratch_stream());
    return rc;
}

void hy_dev_resembling(HyDev* d, const std::vector<int32_t>& at) { if (d->c.streams) static_cast<HyMulti*>(d)->resembling = at; }

int hy_dev_guess(HyDev* d, const float* x, size_t n, size_t past, uint32_t wanted, std::vector<HyBest>& best, std::vector<float>& full) {
    const int got = d->guess(x, n, past, wanted, best, full);
    d->noting = false;
    return got;
}

bool hy_dev_short_head(const HyDev* d, uint32_t kk) { return d->head_bits && kk > 0 && kk <= 1024; }

// 0: not available for this model.
int hy_dev_candidates(HyDev* d, const float* x, size_t past, uint32_t kk, std::vector<int32_t>& ids, std::vector<float>& values,
                      std::vector<float>& full) {
    if (!hy_dev_short_head(d, kk)) return 0;
    return d->candidates(x, past, kk, ids, values, full);
}

bool hy_dev_reserve(HyDev* d, size_t positions, size_t used) {
    slot_use(0);
    if (positions) return d->reserve_kv(positions, used, scratch_stream());
    cudaDeviceSynchronize();
    d->drop_graph();
    for (HyDevLayer& l : d->layers) for (__half** p : {&l.kc, &l.vc}) { if (*p) cudaFree(*p); *p = nullptr; }
    d->kv_cap = 0;
    return true;
}

bool hy_dev_cache(HyDev* d, uint32_t layer, size_t n, uint16_t* k, uint16_t* v, bool write) {
    slot_use(0);
    if (layer >= d->layers.size() || n > d->kv_cap) return false;
    HyDevLayer& l = d->layers[layer];
    if (!l.kc || !l.vc) return false;
    const size_t bytes = n * d->c.n_head_kv * d->c.head_dim * sizeof(__half);
    cudaStream_t s = scratch_stream();
    if (write) { cudaMemcpyAsync(l.kc, k, bytes, cudaMemcpyHostToDevice, s); cudaMemcpyAsync(l.vc, v, bytes, cudaMemcpyHostToDevice, s); }
    else { cudaMemcpyAsync(k, l.kc, bytes, cudaMemcpyDeviceToHost, s); cudaMemcpyAsync(v, l.vc, bytes, cudaMemcpyDeviceToHost, s); }
    return cudaStreamSynchronize(s) == cudaSuccess && cudaGetLastError() == cudaSuccess;
}

uint64_t hy_dev_bytes(const HyDev* d) {
    uint64_t kv = 0;
    for (const HyDevLayer& l : d->layers) if (!l.m.recurrent) kv += 2 * d->kv_cap * d->c.n_head_kv * d->c.head_dim * sizeof(__half);
    return kv + d->arena_floats * sizeof(float);
}
