// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// Mixtures of experts of the usual shape, whole on the device: DenseForward hands them to the engine of cuda/hybrid_streams.inl.

#include "dense_forward.h"
#include "expert_tier.h"
#include "../core/gpu_split.h"
#include "../kv/kv_quant.h"
#include "../quant/quant.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace desireeia {

#ifdef DESIREEIA_CUDA_ENABLED

bool DenseForward::moe_ready_(ModelReader& rd) {
    if (moe_dev_ && attn_probe_on_) moe_leave_(true);
    if (moe_dev_) return true;
    if (moe_refused_ || attn_probe_on_ || !tier_) return false;
    // What this side has read so far goes along.
    std::vector<uint8_t> k, v;
    const size_t n = cache_cols_;
    if (n && !export_kv(n, k, v)) return false;
    moe_open_(rd);
    if (!moe_dev_) { moe_refused_ = true; return false; }
    if (n && !moe_import_(n, k.data(), v.data(), n)) { moe_leave_(false); moe_refused_ = true; return false; }
    // The cache of this side is not needed any more.
    cache_capacity_ = 0;
    kv_start_.clear();
    std::vector<uint8_t>().swap(k_cache_q_);
    std::vector<uint8_t>().swap(v_cache_q_);
    if (cuda_kv_ready_) cuda_kv_cache_release();
    cuda_kv_ready_ = false;
    return true;
}

void DenseForward::moe_open_(ModelReader& rd) {
    const DenseQuirks& u = quirks_;
    if (std::getenv("DESIREEIA_CUDA_NO_EXPERT_ENGINE") || cfg_.backend != DESIREEIA_BACKEND_CUDA || gpu_split::slots() > 1 || !cache_enabled_ ||
        !kv_quantized_ || kv_windowed_ || noncausal_ || cfg_.n_expert == 0 || u.mla || u.alibi || u.no_rope || u.rope_only_swa ||
        u.no_pre_norm || u.layer_norm || u.parallel_residual || u.attn_gate || u.sandwich_norm || u.gelu_tanh || !u.ffn_gated ||
        u.qk_norm_after_rope || cfg_.n_swa || cfg_.swa_pattern || !cfg_.swa_mask.empty() || cfg_.rope_ext_factor != 0.0f ||
        cfg_.rope_attn_factor != 1.0f || cfg_.clamp_kqv > 0.0f || cfg_.q_scale != 1.0f || cfg_.residual_scale != 1.0f ||
        !out_norm_b_.empty() || !lora_adapters_.empty() || cfg_.head_dim % 32) return;
    bool all = true;
    auto mat = [&](const MatVec& m, uint32_t rows, uint32_t cols) {
        HyMat d;
        if (m.empty()) return d;
        d.rows = rows;
        d.cols = cols;
        if (m.format == MatVecFormat::Float && m.f.size() == (size_t) rows * cols) { d.format = -1; d.w = m.f.data(); }
        else if (!mv_device_matrix(m, d.format, &d.w, &d.scale)) all = false;
        return d;
    };
    auto some = [](const std::vector<float>& v) { return v.empty() ? nullptr : v.data(); };
    // A bias the file does not have is loaded as zeros: nothing to add.
    auto bias = [](const std::vector<float>& v) {
        return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; }) ? v.data() : nullptr;
    };
    const uint32_t e = cfg_.n_embd, q_dim = cfg_.n_head * cfg_.head_dim, kv_dim = cfg_.n_head_kv * cfg_.head_dim;
    std::vector<HyLayer> layers;
    for (uint32_t il = 0; il < cfg_.n_layers; ++il) {
        const LayerWeights* w = get_layer(rd, il);
        if (!w || !w->bo.empty() || !w->attn_norm2.empty() || !w->attn_norm_b.empty() || !w->ffn_norm_b.empty()) return;
        HyLayer d;
        d.attn_norm = w->attn_norm.data();
        d.ffn_norm = w->ffn_norm.data();
        d.q = mat(w->wq, q_dim, e);
        d.k = mat(w->wk, kv_dim, e);
        d.v = mat(w->wv, kv_dim, e);
        d.out = mat(w->wo, e, q_dim);
        if (u.qkv_bias) { d.q_bias = bias(w->bq); d.k_bias = bias(w->bk); d.v_bias = bias(w->bv); }
        if (u.qk_norm) { d.q_norm = some(w->q_norm); d.k_norm = some(w->k_norm); }
        if (il >= cfg_.n_layer_dense_lead) {
            d.router = mat(w->router, cfg_.n_expert, e);
            d.router_bias = some(w->router_bias);
            if (!w->ffn_up_shexp.empty()) {
                d.gate = mat(w->ffn_gate_shexp, cfg_.n_ff_shexp, e);
                d.up = mat(w->ffn_up_shexp, cfg_.n_ff_shexp, e);
                d.down = mat(w->ffn_down_shexp, e, cfg_.n_ff_shexp);
            }
        } else {
            d.gate = mat(w->wff_gate, cfg_.n_ff, e);
            d.up = mat(w->wff_up, cfg_.n_ff, e);
            d.down = mat(w->wff_down, e, cfg_.n_ff);
        }
        if (!all) return;
        layers.push_back(d);
    }
    const HyMat head = mat(out_head_.empty() ? tok_embd_ : out_head_, cfg_.n_vocab, e);
    if (!all || head.format == -1) return;
    HyConfig c;
    c.n_vocab = cfg_.n_vocab; c.n_embd = e; c.n_ff = std::max(cfg_.n_ff, cfg_.n_ff_shexp);
    c.n_head = cfg_.n_head; c.n_head_kv = cfg_.n_head_kv; c.head_dim = cfg_.head_dim; c.n_rot = cfg_.n_rot;
    c.eps = cfg_.rms_eps;
    // The engine turns by position * base^(-2i/n_rot); a linear scale of the positions is not in it.
    if (cfg_.rope_freq_scale != 1.0f) return;
    c.rope_base = cfg_.rope_theta;
    c.streams = 1;
    c.plain = true;
    c.pool = 1;
    c.full_norm = u.qk_norm && u.qk_norm_full_width;
    c.raw_weights = !cfg_.moe_norm_w;
    c.sigmoid_router = cfg_.moe_sigmoid_gate;
    c.weight_scale = cfg_.moe_w_scale;
    c.n_expert = cfg_.n_expert; c.n_used = std::min(cfg_.n_expert_used, cfg_.n_expert); c.n_ff_expert = cfg_.n_ff_expert;
    moe_dev_ = hy_dev_open(c, layers, head, out_norm_.data(), nullptr, tier_.get());
    if (!moe_dev_) tier_->set_slots(tier_->default_slots());   // the other path uses the slots its own way
    if (std::getenv("DESIREEIA_EXPERT_LOG")) std::fprintf(stderr, "experts: %s\n", moe_dev_ ? "the whole model runs on the device" : "the device engine did not take the model");
}

void DenseForward::moe_leave_(bool keep_cache) {
    if (!moe_dev_) return;
    std::vector<uint8_t> k, v;
    const size_t n = cache_cols_;
    const bool have = keep_cache && n && moe_export_(n, k, v);
    hy_dev_close(moe_dev_);
    moe_dev_ = nullptr;
    if (!keep_cache) return;
    tier_->set_slots(tier_->default_slots());
    cache_cols_ = 0;
    grow_cache(std::max<size_t>(n, 512));
    if (have) import_kv(n, k.data(), v.data(), n);
}

bool DenseForward::moe_step_(const std::vector<float>& x, size_t n, std::vector<float>& last, std::vector<float>* all) {
    const size_t vocab = cfg_.n_vocab;
    if (topk_req_ && n == 1 && !all && out_b_.empty() && cfg_.logit_scale == 0.0f && hy_dev_short_head(moe_dev_, topk_req_)) {
        const int got = hy_dev_candidates(moe_dev_, x.data(), cache_cols_, topk_req_, topk_ids_, topk_vals_, last);
        if (got < 0) { last_fail_ = "the expert engine failed on the device"; return false; }
        ++cache_cols_;
        topk_done_ = got == 1;
        return true;
    }
    if (all) all->resize(n * vocab);
    last.resize(vocab);
    for (size_t done = 0; done < n;) {
        if (n > kHyGuess && prefill_interrupted((uint32_t) (done * cfg_.n_layers / n))) return false;
        const size_t now = std::min(kHyStreamBlock, n - done);
        float* const to = all ? all->data() + done * vocab : last.data();
        if (hy_dev_block(moe_dev_, x.data() + done * cfg_.n_embd, now, cache_cols_, all != nullptr, to, 0, 0) != DESIREEIA_OK) {
            last_fail_ = "the expert engine failed on the device";
            return false;
        }
        done += now;
        cache_cols_ += now;
    }
    if (all) std::copy_n(all->data() + (n - 1) * vocab, vocab, last.data());
    finish_logits(last);
    if (all) finish_logits(*all);
    return true;
}

// The blobs of a session are in the layout of the quantized cache, whoever reads them back.
bool DenseForward::moe_export_(size_t n, std::vector<uint8_t>& k, std::vector<uint8_t>& v) {
    const size_t d = cfg_.head_dim, heads = cfg_.n_head_kv, row = kv_q_row_bytes_, each = n * heads * row;
    k.assign(cfg_.n_layers * each, 0);
    v.assign(k.size(), 0);
    std::vector<uint16_t> kh(n * heads * d), vh(kh.size());
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (!hy_dev_cache(moe_dev_, l, n, kh.data(), vh.data(), false)) return false;
        ThreadPool::global().parallel_for_units(n * heads, [&](size_t from, size_t to) {
            std::vector<float> one(d);
            for (size_t i = from; i < to; ++i)
                for (int side = 0; side < 2; ++side) {
                    const uint16_t* h = (side ? vh : kh).data() + i * d;
                    for (size_t j = 0; j < d; ++j) one[j] = desireeia_compute_fp16_to_fp32(h[j]);
                    kv_quantize_row(one.data(), d, (side ? v : k).data() + l * each + i * row);
                }
        });
    }
    return true;
}

bool DenseForward::moe_import_(size_t n, const uint8_t* k, const uint8_t* v, size_t src_n) {
    const size_t d = cfg_.head_dim, heads = cfg_.n_head_kv, row = kv_q_row_bytes_;
    if (!hy_dev_reserve(moe_dev_, n, 0)) return false;
    std::vector<uint16_t> kh(n * heads * d), vh(kh.size());
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        ThreadPool::global().parallel_for_units(n * heads, [&](size_t from, size_t to) {
            std::vector<float> one(d);
            for (size_t i = from; i < to; ++i)
                for (int side = 0; side < 2; ++side) {
                    std::fill(one.begin(), one.end(), 0.0f);
                    kv_axpy_q8_0(one.data(), (side ? v : k) + (l * src_n * heads + i) * row, d, 1.0f);
                    uint16_t* h = (side ? vh : kh).data() + i * d;
                    for (size_t j = 0; j < d; ++j) h[j] = desireeia_compute_fp32_to_fp16(one[j]);
                }
        });
        if (!hy_dev_cache(moe_dev_, l, n, kh.data(), vh.data(), true)) return false;
    }
    cache_cols_ = n;
    return true;
}

#else

bool DenseForward::moe_ready_(ModelReader&) { return false; }
void DenseForward::moe_open_(ModelReader&) {}
void DenseForward::moe_leave_(bool) {}
bool DenseForward::moe_step_(const std::vector<float>&, size_t, std::vector<float>&, std::vector<float>*) { return false; }
bool DenseForward::moe_export_(size_t, std::vector<uint8_t>&, std::vector<uint8_t>&) { return false; }
bool DenseForward::moe_import_(size_t, const uint8_t*, const uint8_t*, size_t) { return false; }

#endif

}
