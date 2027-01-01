// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "hybrid_forward.h"
#include "core/thread_pool.h"
#include "../core/gpu_split.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <numeric>
#include <cstring>

namespace desireeia {

namespace {

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void rms_norm(const float* x, const float* w, float* y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

}

bool HybridForward::open(ModelReader& rd, const ModelMeta& meta, int32_t backend) {
    gpu_split::use_main();
    const std::string kp = meta.arch + ".";
    n_vocab_ = meta.n_vocab;
    // The block count includes the trailing blocks that only predict further tokens: they are not part of the stack.
    uint32_t n_layers = meta.n_layers, extra = 0;
    rd.meta_u32(kp + "nextn_predict_layers", extra);
    n_layers = extra < n_layers ? n_layers - extra : 0;
    uint32_t interval = 4;
    rd.meta_u32(kp + "embedding_length", n_embd_);
    rd.meta_u32(kp + "feed_forward_length", n_ff_);
    rd.meta_u32(kp + "context_length", n_ctx_train_);
    rd.meta_u32(kp + "attention.head_count", n_head_);
    rd.meta_u32(kp + "attention.head_count_kv", n_head_kv_);
    rd.meta_u32(kp + "attention.key_length", head_dim_);
    rd.meta_u32(kp + "rope.dimension_count", n_rot_);
    rd.meta_u32(kp + "ssm.conv_kernel", conv_kernel_);
    rd.meta_u32(kp + "ssm.state_size", state_size_);
    rd.meta_u32(kp + "ssm.group_count", k_heads_);
    rd.meta_u32(kp + "ssm.time_step_rank", v_heads_);
    rd.meta_u32(kp + "ssm.inner_size", inner_);
    rd.meta_u32(kp + "full_attention_interval", interval);
    rd.meta_f32(kp + "attention.layer_norm_rms_epsilon", eps_);
    rd.meta_f32(kp + "rope.freq_base", rope_base_);
    n_expert_ = meta.n_experts;
    if (n_expert_) {
        rd.meta_u32(kp + "expert_used_count", n_used_);
        rd.meta_u32(kp + "expert_feed_forward_length", n_ff_expert_);
        if (!rd.meta_u32(kp + "expert_shared_feed_forward_length", n_ff_)) n_ff_ = 0;
        if (n_used_ == 0 || n_used_ > n_expert_ || n_ff_expert_ == 0) {
            fail_ = "mixture model: missing expert metadata";
            return false;
        }
    }

    if (n_vocab_ == 0 || n_layers == 0 || n_embd_ == 0 || n_ff_ == 0 || n_head_ == 0 || n_head_kv_ == 0 ||
        n_head_ % n_head_kv_ != 0 || head_dim_ == 0 || n_rot_ == 0 || n_rot_ > head_dim_ || conv_kernel_ < 2 ||
        state_size_ == 0 || k_heads_ == 0 || v_heads_ == 0 || v_heads_ % k_heads_ != 0 ||
        inner_ != state_size_ * v_heads_ || interval == 0) {
        fail_ = "hybrid model: missing or inconsistent metadata";
        return false;
    }

    mv_set_backend(backend);
    on_cuda_ = backend == DESIREEIA_BACKEND_CUDA;
    auto matrix = [&](const std::string& name, uint32_t rows, uint32_t cols, MatVec& out) {
        if (mv_load(rd, name, rows, cols, out, true)) return true;
        fail_ = "cannot load " + name;
        return false;
    };
    auto vec = [&](const std::string& name, size_t n, std::vector<float>& out) {
        if (rd.read_tensor(name, out) && out.size() == n) return true;
        fail_ = "cannot load " + name;
        return false;
    };

    rd.meta_f32(kp + "expert_weights_scale", weight_scale_);
    const bool qwen4 = meta.arch == "qwen4exp";
    if (qwen4 && !open_qwen4(rd, meta)) return false;

    mv_load(rd, "output.weight", n_vocab_, n_embd_, head_, true); // absent: tied to the embeddings
    if ((head_.empty() || !embd_rows_.open(rd, "token_embd.weight", n_vocab_, n_embd_)) &&
        !matrix("token_embd.weight", n_vocab_, n_embd_, embd_)) return false;
    if (!qwen4 && !vec("output_norm.weight", n_embd_, out_norm_)) return false;
    // Two matrices on the same input, or the one the converter joined them into.
    auto pair = [&](const std::string& joined, uint32_t rows, const std::string& a, uint32_t a_rows, MatVec& am,
                    const std::string& b, MatVec& bm, MatVec& both, bool& is_joined) {
        TensorLocation at;
        is_joined = rd.locate_tensor(joined, at);
        if (is_joined) return matrix(joined, rows, n_embd_, both);
        return matrix(a, a_rows, n_embd_, am) && matrix(b, rows - a_rows, n_embd_, bm);
    };
    std::vector<uint32_t> pooled_layers;
    if (qwen4) rd.meta_u32_array(kp + "attention.compress_ratios", pooled_layers);

    const uint32_t qkv_dim = state_size_ * k_heads_ * 2 + inner_;
    layers_.clear();
    layers_.resize(n_layers);
    auto load_layer = [&](uint32_t i, Layer& l) {
        gpu_split::use_layer(std::min(i, n_layers - 1), n_layers);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "blk.%u.", i);
        const std::string p = buf;
        l.recurrent = i < n_layers && (i + 1) % interval != 0;
        const std::string ffn = n_expert_ ? "_shexp.weight" : ".weight";
        if (!qwen4 && (!vec(p + "attn_norm.weight", n_embd_, l.attn_norm) ||
                       !vec(p + "post_attention_norm.weight", n_embd_, l.ffn_norm))) return false;
        if (qwen4) {
            const uint32_t flat = streams_ * n_embd_;
            auto hyper = [&](const std::string& name, Mix& m) {
                TensorLocation at;
                m.joined = rd.locate_tensor(name + "_down_inject.weight", at);
                return vec(name + "_norm.weight", flat, m.norm) && matrix(name + "_up.weight", flat, mix_rank_, m.up) &&
                       (m.joined ? matrix(name + "_down_inject.weight", mix_rank_ + streams_, flat, m.down)
                                 : matrix(name + "_down.weight", mix_rank_, flat, m.down) &&
                                   matrix(name + "_inject.weight", streams_, flat, m.inject));
            };
            if (!hyper(p + "hc_attn", l.attn_mix) || !hyper(p + "hc_ffn", l.ffn_mix)) return false;
        }
        if (!matrix(p + "ffn_gate" + ffn, n_ff_, n_embd_, l.ffn_gate) ||
            !matrix(p + "ffn_up" + ffn, n_ff_, n_embd_, l.ffn_up) ||
            !matrix(p + "ffn_down" + ffn, n_embd_, n_ff_, l.ffn_down)) return false;
        // The gate stays as it is in the file: re-encoded for the device, its one row would cost a launch per token.
        const bool exact = streams_ > 0;
        if (n_expert_ && (!matrix(p + "ffn_gate_inp.weight", n_expert_, n_embd_, l.router) ||
                          !(exact ? mv_load(rd, p + "ffn_gate_inp_shexp.weight", 1, n_embd_, l.shared_gate, false)
                                  : matrix(p + "ffn_gate_inp_shexp.weight", 1, n_embd_, l.shared_gate)))) return false;
        if (l.recurrent) {
            if (!pair(p + "attn_qkv_gate.weight", qkv_dim + inner_, p + "attn_qkv.weight", qkv_dim, l.qkv,
                      p + "attn_gate.weight", l.z, l.qkv_gate, l.joined_qkv) ||
                !pair(p + "ssm_beta_alpha.weight", 2 * v_heads_, p + "ssm_beta.weight", v_heads_, l.beta,
                      p + "ssm_alpha.weight", l.alpha, l.beta_alpha, l.joined_beta) ||
                !matrix(p + "ssm_out.weight", n_embd_, inner_, l.out) ||
                !vec(p + "ssm_conv1d.weight", (size_t) qkv_dim * conv_kernel_, l.conv) ||
                !vec(p + "ssm_dt.bias", v_heads_, l.dt) ||
                !vec(p + "ssm_a", v_heads_, l.a) ||
                !vec(p + "ssm_norm.weight", state_size_, l.ssm_norm)) return false;
        } else {
            const uint32_t kv = n_head_kv_ * head_dim_;
            if (!matrix(p + "attn_q.weight", n_head_ * head_dim_ * 2, n_embd_, l.q) ||
                !matrix(p + "attn_k.weight", kv, n_embd_, l.k) ||
                !matrix(p + "attn_v.weight", kv, n_embd_, l.v) ||
                !matrix(p + "attn_output.weight", n_embd_, n_head_ * head_dim_, l.out) ||
                !vec(p + "attn_q_norm.weight", head_dim_, l.q_norm) ||
                !vec(p + "attn_k_norm.weight", head_dim_, l.k_norm)) return false;
            if (qwen4 && i < pooled_layers.size() && pooled_layers[i] > 0) {
                if (!matrix(p + "indexer.q_proj.weight", idx_heads_ * idx_dim_, n_embd_, l.index_q) ||
                    !matrix(p + "indexer.k_proj.weight", idx_dim_, n_embd_, l.index_k) ||
                    !vec(p + "indexer.q_norm.weight", idx_dim_, l.index_q_norm) ||
                    !vec(p + "indexer.k_norm.weight", idx_dim_, l.index_k_norm)) return false;
            }
        }
        std::vector<uint32_t> ngram_layers;
        if (qwen4 && rd.meta_u32_array(kp + "ple.layers", ngram_layers) &&
            std::find(ngram_layers.begin(), ngram_layers.end(), i) != ngram_layers.end()) {
            l.ngram = std::make_unique<Ngram>();
            Ngram& g = *l.ngram;
            const uint32_t heads = (ngram_ - 1) * heads_per_ngram_, flat = streams_ * n_embd_;
            if (!l.recurrent) { fail_ = "hybrid model: the n-gram layer must be linear attention"; return false; }
            if (!matrix(p + "ple_key.weight", flat, heads * ngram_dim_, g.key) ||
                !matrix(p + "ple_value.weight", n_embd_, heads * ngram_dim_, g.value) ||
                !vec(p + "ple_norm_key.weight", flat, g.norm_key) ||
                !vec(p + "ple_norm_query.weight", flat, g.norm_query) ||
                !vec(p + "ple_norm_conv.weight", flat, g.norm_conv) ||
                !vec(p + "ple_conv1d.weight", (size_t) flat * ngram_kernel_, g.conv)) return false;
        }
        return true;
    };
    for (uint32_t i = 0; i < n_layers; ++i) if (!load_layer(i, layers_[i])) return false;
    // The block that guesses further tokens. The model does without it when something in it is not as expected.
    drafter_.reset();
    const char* const no_draft = std::getenv("DESIREEIA_NO_DRAFT_BLOCK");
    if (qwen4 && extra == 1 && n_expert_ && on_cuda_ && gpu_split::slots() <= 1 && !std::getenv("DESIREEIA_HYBRID_HOST") &&
        !(no_draft && std::strcmp(no_draft, "0") != 0)) {
        auto d = std::make_unique<Drafter>();
        const std::string p = "blk." + std::to_string(n_layers) + ".", q = p + "nextn.";
        const uint32_t flat = streams_ * n_embd_;
        if (load_layer(n_layers, d->layer) && matrix(q + "eh_proj.weight", n_embd_, 2 * n_embd_, d->join) &&
            vec(q + "enorm.weight", n_embd_, d->token_norm) && vec(q + "hnorm.weight", flat, d->stream_norm) &&
            vec(q + "hc_head_norm.weight", flat, d->head.norm) && matrix(q + "hc_head_down.weight", mix_rank_, flat, d->head.down) &&
            matrix(q + "hc_head_up.weight", flat, mix_rank_, d->head.up)) drafter_ = std::move(d);
        if (std::getenv("DESIREEIA_EXPERT_LOG")) std::fprintf(stderr, "drafting block: %s\n", drafter_ ? "loaded" : fail_.c_str());
        fail_.clear();
    }
    if (n_expert_) {
        auto open_tier = [&](uint32_t count) {
            std::vector<uint32_t> all(count);
            std::iota(all.begin(), all.end(), 0u);
            return tier_.open(rd, all, n_embd_, n_ff_expert_, n_expert_, ExpertTier::vram_budget(), fail_);
        };
        if (drafter_ && !open_tier(n_layers + 1)) { drafter_.reset(); fail_.clear(); }
        if (!drafter_ && !open_tier(n_layers)) return false;
    }
    open_device();
    reset_cache();
    return true;
}

// Router over every expert, softmax, keep the best n_used_ and renormalise.
void HybridForward::experts(uint32_t layer, const float* x, size_t n, float* y) {
    std::vector<float> logits(n * n_expert_), weights(n * n_used_);
    std::vector<uint32_t> chosen(n * n_used_), order(n_expert_);
    mv_apply_batch(layers_[layer].router, n_expert_, n_embd_, x, n, logits.data());
    for (size_t t = 0; t < n; ++t) {
        const float* row = logits.data() + t * n_expert_;
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + n_used_, order.end(), [&](uint32_t a, uint32_t b) {
            return row[a] != row[b] ? row[a] > row[b] : a < b;
        });
        float total = 0.0f;
        for (uint32_t j = 0; j < n_used_; ++j) total += weights[t * n_used_ + j] = std::exp(row[order[j]] - row[order[0]]);
        for (uint32_t j = 0; j < n_used_; ++j) {
            weights[t * n_used_ + j] /= total;
            if (weight_scale_ != 0.0f) weights[t * n_used_ + j] *= weight_scale_;
            chosen[t * n_used_ + j] = order[j];
        }
    }
    tier_.run(layer, x, n, n_used_, chosen.data(), weights.data(), y);
}

void HybridForward::embed(uint32_t token, float* out) const {
    if (embd_.empty()) embd_rows_.row(token, out);
    else mv_row(embd_, n_embd_, token, out);
}

HybridForward::~HybridForward() { close_device(); }

void HybridForward::close_device() {
#ifdef DESIREEIA_CUDA_ENABLED
    if (dev_) hy_dev_close(dev_);
#endif
    dev_ = nullptr;
}

// Moves the whole model to the device when every matrix is already there. Otherwise the host path below runs, with the
// device only multiplying. DESIREEIA_HYBRID_HOST=1 forces that.
void HybridForward::open_device() {
    close_device();
#ifdef DESIREEIA_CUDA_ENABLED
    if (!on_cuda_ || !streams_ != !n_expert_ || gpu_split::slots() > 1 || std::getenv("DESIREEIA_HYBRID_HOST")) return;
    bool all = true;
    auto mat = [&](const MatVec& m, uint32_t rows, uint32_t cols) {
        HyMat d;
        d.rows = rows;
        d.cols = cols;
        if (streams_ && m.format == MatVecFormat::Float && m.f.size() == (size_t) rows * cols) {
            d.format = -1;
            d.w = m.f.data();
        } else if (!mv_device_matrix(m, d.format, &d.w, &d.scale)) {
            all = false;
        }
        return d;
    };
    const uint32_t flat = streams_ * n_embd_;
    auto mixer = [&](const Mix& m, bool share) {
        HyMix d;
        d.joined = m.joined;
        d.norm = m.norm.data();
        d.down = mat(m.down, mix_rank_ + (m.joined ? streams_ : 0), flat);
        d.up = mat(m.up, flat, mix_rank_);
        if (share && !m.joined) d.inject = mat(m.inject, streams_, flat);
        return d;
    };
    const uint32_t kv = n_head_kv_ * head_dim_;
    std::vector<HyLayer> layers;
    std::vector<const Layer*> blocks;
    for (const Layer& l : layers_) blocks.push_back(&l);
    if (drafter_) blocks.push_back(&drafter_->layer);
    for (const Layer* at : blocks) {
        const Layer& l = *at;
        if (l.joined_qkv != l.joined_beta || (l.joined_qkv && !streams_)) return;
        HyLayer d;
        d.joined = l.joined_qkv;
        d.recurrent = l.recurrent;
        d.gate = mat(l.ffn_gate, n_ff_, n_embd_);
        d.up = mat(l.ffn_up, n_ff_, n_embd_);
        d.down = mat(l.ffn_down, n_embd_, n_ff_);
        if (streams_) {
            d.attn_mix = mixer(l.attn_mix, true);
            d.ffn_mix = mixer(l.ffn_mix, true);
            d.router = mat(l.router, n_expert_, n_embd_);
            d.shared_gate = mat(l.shared_gate, 1, n_embd_);
        } else {
            d.attn_norm = l.attn_norm.data();
            d.ffn_norm = l.ffn_norm.data();
        }
        if (l.ngram) {
            const Ngram& g = *l.ngram;
            const uint32_t cols = (ngram_ - 1) * heads_per_ngram_ * ngram_dim_;
            d.ngram_key = mat(g.key, flat, cols);
            d.ngram_value = mat(g.value, n_embd_, cols);
            d.ngram_norm_key = g.norm_key.data();
            d.ngram_norm_query = g.norm_query.data();
            d.ngram_norm_conv = g.norm_conv.data();
            d.ngram_conv = g.conv.data();
        }
        if (l.recurrent && l.joined_qkv) {
            d.qkv = mat(l.qkv_gate, state_size_ * k_heads_ * 2 + 2 * inner_, n_embd_);
            d.beta = mat(l.beta_alpha, 2 * v_heads_, n_embd_);
        } else if (l.recurrent) {
            d.qkv = mat(l.qkv, state_size_ * k_heads_ * 2 + inner_, n_embd_);
            d.z = mat(l.z, inner_, n_embd_);
            d.beta = mat(l.beta, v_heads_, n_embd_);
            d.alpha = mat(l.alpha, v_heads_, n_embd_);
        }
        if (l.recurrent) {
            d.out = mat(l.out, n_embd_, inner_);
            d.conv = l.conv.data();
            d.dt = l.dt.data();
            d.a = l.a.data();
            d.ssm_norm = l.ssm_norm.data();
        } else {
            d.q = mat(l.q, n_head_ * head_dim_ * 2, n_embd_);
            d.k = mat(l.k, kv, n_embd_);
            d.v = mat(l.v, kv, n_embd_);
            d.out = mat(l.out, n_embd_, n_head_ * head_dim_);
            d.q_norm = l.q_norm.data();
            d.k_norm = l.k_norm.data();
            if (!l.index_k_norm.empty()) {
                d.index_q = mat(l.index_q, idx_heads_ * idx_dim_, n_embd_);
                d.index_k = mat(l.index_k, idx_dim_, n_embd_);
                d.index_q_norm = l.index_q_norm.data();
                d.index_k_norm = l.index_k_norm.data();
            }
        }
        if (!all && at != &layers_.back() && drafter_ && at == &drafter_->layer) { drafter_.reset(); all = true; break; }
        if (!all) return;
        layers.push_back(d);
    }
    const HyMat head = mat(head_.empty() ? embd_ : head_, n_vocab_, n_embd_);
    if (!all) return;
    HyConfig c;
    c.n_vocab = n_vocab_; c.n_embd = n_embd_; c.n_ff = n_ff_; c.n_head = n_head_; c.n_head_kv = n_head_kv_;
    c.head_dim = head_dim_; c.n_rot = n_rot_; c.conv_kernel = conv_kernel_; c.state_size = state_size_;
    c.k_heads = k_heads_; c.v_heads = v_heads_; c.inner = inner_; c.eps = eps_; c.rope_base = rope_base_;
    if (!streams_) {
        dev_ = hy_dev_open(c, layers, head, out_norm_.data());
        return;
    }
    c.streams = streams_; c.mix_rank = mix_rank_; c.n_expert = n_expert_; c.n_used = n_used_; c.n_ff_expert = n_ff_expert_;
    c.idx_heads = idx_heads_; c.idx_dim = idx_dim_; c.pool = pool_ ? pool_ : 1; c.top_k = top_k_; c.weight_scale = weight_scale_;
    c.ngram = ngram_; c.ngram_taps = ngram_kernel_; c.ngram_cols = ngram_ ? (ngram_ - 1) * heads_per_ngram_ * ngram_dim_ : 0;
    const HyMix top = mixer(head_mix_, false);
    HyDraft extra;
    if (all && drafter_) {
        extra.join = mat(drafter_->join, n_embd_, 2 * n_embd_);
        extra.token_norm = drafter_->token_norm.data();
        extra.stream_norm = drafter_->stream_norm.data();
        extra.head = mixer(drafter_->head, false);
        if (all) dev_ = hy_dev_open(c, layers, head, nullptr, &top, &tier_, &extra);
        if (!dev_) {
            if (std::getenv("DESIREEIA_EXPERT_LOG")) std::fprintf(stderr, "drafting block: no room for it on the device\n");
            drafter_.reset(); layers.pop_back(); all = true;
        }
    }
    if (all && !dev_) dev_ = hy_dev_open(c, layers, head, nullptr, &top, &tier_);
    if (!dev_) tier_.set_slots(tier_.default_slots());   // the host path uses the slots its own way
#endif
}

void HybridForward::reset_cache() {
#ifdef DESIREEIA_CUDA_ENABLED
    if (dev_) {
        hy_dev_reset(dev_);
        tokens_.clear();
        n_past_ = 0;
        checkpoints_.clear();
        return;
    }
#endif
    const size_t channels = (size_t) state_size_ * k_heads_ * 2 + inner_;
    for (Layer& l : layers_) {
        if (l.recurrent) {
            l.conv_state.assign(channels * (conv_kernel_ - 1), 0.0f);
            l.state.assign((size_t) v_heads_ * state_size_ * state_size_, 0.0f);
        } else {
            l.key_cache.clear();
            l.value_cache.clear();
            l.index_raw.clear();
            l.index_pooled.clear();
        }
        if (l.ngram) l.ngram->history.assign((size_t) (ngram_kernel_ - 1) * ngram_ * streams_ * n_embd_, 0.0f);
    }
    tokens_.clear();
    n_past_ = 0;
    checkpoints_.clear();
}

uint64_t HybridForward::kv_bytes() const {
#ifdef DESIREEIA_CUDA_ENABLED
    if (dev_) return hy_dev_bytes(dev_);
#endif
    uint64_t floats = 0;
    for (const Layer& l : layers_)
        floats += l.conv_state.size() + l.state.size() + l.key_cache.size() + l.value_cache.size() +
                  l.index_raw.size() + l.index_pooled.size() + (l.ngram ? l.ngram->history.size() : 0);
    return floats * sizeof(float);
}

void HybridForward::linear_attention(Layer& l, const float* x, size_t n, float* y) {
    const size_t s = state_size_;
    const size_t k_dim = s * k_heads_;
    const size_t channels = k_dim * 2 + inner_;
    std::vector<float> qkv(n * channels), z(n * inner_), beta(n * v_heads_), alpha(n * v_heads_),
        mixed(n * channels), core(n * inner_);

    auto split = [&](const MatVec& both, std::vector<float>& a, size_t na, std::vector<float>& b, size_t nb) {
        std::vector<float> joined(n * (na + nb));
        mv_apply_batch(both, na + nb, n_embd_, x, n, joined.data());
        for (size_t t = 0; t < n; ++t) {
            std::copy_n(joined.data() + t * (na + nb), na, a.data() + t * na);
            std::copy_n(joined.data() + t * (na + nb) + na, nb, b.data() + t * nb);
        }
    };
    if (l.joined_qkv) {
        split(l.qkv_gate, qkv, channels, z, inner_);
    } else {
        mv_apply_batch(l.qkv, channels, n_embd_, x, n, qkv.data());
        mv_apply_batch(l.z, inner_, n_embd_, x, n, z.data());
    }
    if (l.joined_beta) {
        split(l.beta_alpha, beta, v_heads_, alpha, v_heads_);
    } else {
        mv_apply_batch(l.beta, v_heads_, n_embd_, x, n, beta.data());
        mv_apply_batch(l.alpha, v_heads_, n_embd_, x, n, alpha.data());
    }

    // Depthwise causal convolution: kernel-1 previous inputs, then this one.
    const size_t hist = conv_kernel_ - 1;
    ThreadPool::global().parallel_for_units(n, [&](size_t first, size_t last) {
        for (size_t t = first; t < last; ++t) {
            float* dst = mixed.data() + t * channels;
            for (size_t ch = 0; ch < channels; ++ch) {
                const float* w = l.conv.data() + ch * conv_kernel_;
                float acc = 0.0f;
                for (size_t j = 0; j <= hist; ++j) {
                    // input of position t - hist + j: from this block, or from the previous one
                    const ptrdiff_t at = (ptrdiff_t) t - (ptrdiff_t) hist + (ptrdiff_t) j;
                    acc += w[j] * (at >= 0 ? qkv[(size_t) at * channels + ch]
                                           : l.conv_state[ch * hist + (size_t) ((ptrdiff_t) hist + at)]);
                }
                dst[ch] = silu(acc);
            }
            // Queries and keys are L2 normalised per head.
            for (size_t at = 0; at < k_dim * 2; at += s) {
                float ss = 0.0f;
                for (size_t i = 0; i < s; ++i) ss += dst[at + i] * dst[at + i];
                const float scale = 1.0f / std::sqrt(ss + (float) s * eps_);
                for (size_t i = 0; i < s; ++i) dst[at + i] *= scale;
            }
        }
    });
    for (size_t ch = 0; ch < channels; ++ch) {
        float* past = l.conv_state.data() + ch * hist;
        for (size_t j = 0; j < hist; ++j) {
            const ptrdiff_t at = (ptrdiff_t) n - (ptrdiff_t) hist + (ptrdiff_t) j;
            past[j] = at >= 0 ? qkv[(size_t) at * channels + ch] : past[(size_t) ((ptrdiff_t) hist + at)];
        }
    }

    // Each head owns its state: one unit of work per head, the block's tokens in order.
    const float q_scale = 1.0f / std::sqrt((float) s);
    ThreadPool::global().parallel_for_units(v_heads_, [&](size_t first, size_t last) {
        std::vector<float> delta(s), out(s);
        for (size_t h = first; h < last; ++h) {
            float* state = l.state.data() + h * s * s;
            for (size_t t = 0; t < n; ++t) {
                const float* row0 = mixed.data() + t * channels;
                // Key heads are shared by cycling through them.
                const float* q = row0 + (h % k_heads_) * s;
                const float* k = row0 + k_dim + (h % k_heads_) * s;
                const float* v = row0 + k_dim * 2 + h * s;
                const float decay = std::exp(softplus(alpha[t * v_heads_ + h] + l.dt[h]) * l.a[h]);
                const float rate = sigmoid(beta[t * v_heads_ + h]);
                // state = decay * state; state += k (rate * (v - k^T state))^T; y = q^T state
                std::memcpy(delta.data(), v, s * sizeof(float));
                for (size_t i = 0; i < s; ++i) {
                    float* row = state + i * s;
                    const float ki = k[i];
                    for (size_t j = 0; j < s; ++j) {
                        row[j] *= decay;
                        delta[j] -= ki * row[j];
                    }
                }
                for (size_t j = 0; j < s; ++j) delta[j] *= rate;
                std::fill(out.begin(), out.end(), 0.0f);
                for (size_t i = 0; i < s; ++i) {
                    float* row = state + i * s;
                    const float qi = q[i] * q_scale, ki = k[i];
                    for (size_t j = 0; j < s; ++j) {
                        row[j] += ki * delta[j];
                        out[j] += qi * row[j];
                    }
                }
                float* dst = core.data() + t * inner_ + h * s;
                rms_norm(out.data(), l.ssm_norm.data(), dst, s, eps_);
                for (size_t j = 0; j < s; ++j)
                    dst[j] *= streams_ ? sigmoid(z[t * inner_ + h * s + j]) : silu(z[t * inner_ + h * s + j]);
            }
        }
    });

    mv_apply_batch(l.out, n_embd_, inner_, core.data(), n, y);
}

void HybridForward::full_attention(Layer& l, const float* x, size_t n, float* y) {
    const size_t d = head_dim_;
    const size_t kv = (size_t) n_head_kv_ * d;
    const size_t q_cols = (size_t) n_head_ * d * 2;
    const size_t o_cols = (size_t) n_head_ * d;
    std::vector<float> qg(n * q_cols), k(n * kv), v(n * kv), k_new(n * kv), attended(n * o_cols);

    mv_apply_batch(l.q, q_cols, n_embd_, x, n, qg.data());
    mv_apply_batch(l.k, kv, n_embd_, x, n, k.data());
    mv_apply_batch(l.v, kv, n_embd_, x, n, v.data());

    // Rotary positions on the first n_rot values of the head, split in halves.
    const size_t half = n_rot_ / 2;
    std::vector<float> cs(n * half), sn(n * half);
    for (size_t t = 0; t < n; ++t) {
        for (size_t i = 0; i < half; ++i) {
            const float angle = (float) (n_past_ + t) * std::pow(rope_base_, -2.0f * (float) i / (float) n_rot_);
            cs[t * half + i] = std::cos(angle);
            sn[t * half + i] = std::sin(angle);
        }
    }
    auto rotate = [&](float* head, size_t t) {
        for (size_t i = 0; i < half; ++i) {
            const float a = head[i], b = head[i + half];
            head[i] = a * cs[t * half + i] - b * sn[t * half + i];
            head[i + half] = b * cs[t * half + i] + a * sn[t * half + i];
        }
    };

    for (size_t t = 0; t < n; ++t) {
        for (size_t h = 0; h < n_head_kv_; ++h) {
            float* dst = k_new.data() + t * kv + h * d;
            rms_norm(k.data() + t * kv + h * d, l.k_norm.data(), dst, d, eps_);
            rotate(dst, t);
        }
    }
    l.key_cache.insert(l.key_cache.end(), k_new.begin(), k_new.end());
    l.value_cache.insert(l.value_cache.end(), v.begin(), v.end());

    // Selective attention: every position leaves a raw index key; a finished
    // block is scored through the mean of its keys, turned to its first position.
    const bool selective = !l.index_k_norm.empty();
    const size_t id = idx_dim_, iq_cols = (size_t) idx_heads_ * idx_dim_;
    std::vector<float> iq;
    if (selective) {
        std::vector<float> raw(n * id);
        mv_apply_batch(l.index_k, id, n_embd_, x, n, raw.data());
        l.index_raw.insert(l.index_raw.end(), raw.begin(), raw.end());
        auto turn = [&](float* head, size_t pos) {
            for (size_t i = 0; i < half; ++i) {
                const float angle = (float) pos * std::pow(rope_base_, -2.0f * (float) i / (float) n_rot_);
                const float c = std::cos(angle), s = std::sin(angle), a = head[i], b = head[i + half];
                head[i] = a * c - b * s;
                head[i + half] = b * c + a * s;
            }
        };
        std::vector<float> mean(id);
        for (size_t b = l.index_pooled.size() / id; (b + 1) * pool_ <= n_past_ + n; ++b) {
            for (size_t i = 0; i < id; ++i) {
                float sum = 0.0f;
                for (size_t p = b * pool_; p < (b + 1) * pool_; ++p) sum += l.index_raw[p * id + i];
                mean[i] = sum / (float) pool_;
            }
            l.index_pooled.resize((b + 1) * id);
            float* dst = l.index_pooled.data() + b * id;
            rms_norm(mean.data(), l.index_k_norm.data(), dst, id, eps_);
            turn(dst, b * pool_);
        }
        iq.resize(n * iq_cols);
        mv_apply_batch(l.index_q, iq_cols, n_embd_, x, n, iq.data());
        for (size_t t = 0; t < n; ++t)
            for (size_t h = 0; h < idx_heads_; ++h) {
                float* head = iq.data() + t * iq_cols + h * id;
                rms_norm(head, l.index_q_norm.data(), head, id, eps_);
                turn(head, n_past_ + t);
            }
    }
    // The positions token t reads.
    auto visible = [&](size_t t, std::vector<uint32_t>& out, std::vector<float>& scores, std::vector<uint32_t>& order) {
        const size_t pos = n_past_ + t;
        const size_t blocks = selective ? (pos + 1) / pool_ : 0, keep = selective ? top_k_ / pool_ : 0;
        out.clear();
        if (!selective || blocks <= keep) {
            for (size_t p = 0; p <= pos; ++p) out.push_back((uint32_t) p);
            return;
        }
        scores.assign(blocks, 0.0f);
        for (size_t b = 0; b < blocks; ++b)
            for (size_t h = 0; h < idx_heads_; ++h) {
                const float* q = iq.data() + t * iq_cols + h * id;
                const float* k = l.index_pooled.data() + b * id;
                float dot = 0.0f;
                for (size_t i = 0; i < id; ++i) dot += q[i] * k[i];
                if (dot > 0.0f) scores[b] += dot;
            }
        order.resize(blocks);
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
        });
        std::sort(order.begin(), order.begin() + keep);
        for (size_t k = 0; k < keep; ++k)
            for (size_t p = 0; p < pool_; ++p) out.push_back((uint32_t) (order[k] * pool_ + p));
        for (size_t p = blocks * pool_; p <= pos; ++p) out.push_back((uint32_t) p);
    };

    const size_t group = n_head_ / n_head_kv_;
    const float scale = 1.0f / std::sqrt((float) d);
    ThreadPool::global().parallel_for_units(n * n_head_, [&](size_t first, size_t last) {
        std::vector<float> q(d), weights(n_past_ + n), scores;
        std::vector<uint32_t> read, order;
        size_t listed = (size_t) -1;
        for (size_t unit = first; unit < last; ++unit) {
            const size_t t = unit / n_head_, h = unit % n_head_;
            if (t != listed) visible(listed = t, read, scores, order); // causal: nothing after this token
            const size_t positions = read.size();
            // The joint projection holds, per head, the query then the output gate.
            const float* raw = qg.data() + t * q_cols + h * d * 2;
            rms_norm(raw, l.q_norm.data(), q.data(), d, eps_);
            rotate(q.data(), t);
            const size_t kh = h / group;
            float top = -INFINITY;
            for (size_t p = 0; p < positions; ++p) {
                const float* key = l.key_cache.data() + read[p] * kv + kh * d;
                float dot = 0.0f;
                for (size_t i = 0; i < d; ++i) dot += q[i] * key[i];
                weights[p] = dot * scale;
                top = std::max(top, weights[p]);
            }
            float total = 0.0f;
            for (size_t p = 0; p < positions; ++p) total += weights[p] = std::exp(weights[p] - top);
            float* out = attended.data() + t * o_cols + h * d;
            std::fill(out, out + d, 0.0f);
            for (size_t p = 0; p < positions; ++p) {
                const float w = weights[p] / total;
                const float* value = l.value_cache.data() + read[p] * kv + kh * d;
                for (size_t i = 0; i < d; ++i) out[i] += w * value[i];
            }
            for (size_t i = 0; i < d; ++i) out[i] *= sigmoid(raw[d + i]);
        }
    });

    mv_apply_batch(l.out, n_embd_, o_cols, attended.data(), n, y);
}

// Runs n tokens through every layer together. Appends nothing to `logits` but
// the rows asked for: all of them, or the last one.
void HybridForward::block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits) {
    if (streams_) {
        stream_block(ids, n, all, logits);
        return;
    }
    const size_t e = n_embd_;
    std::vector<float> x(n * e), normed(n * e), y(n * e);
    for (size_t t = 0; t < n; ++t) embed((uint32_t) ids[t], x.data() + t * e);

    for (Layer& l : layers_) {
        for (size_t t = 0; t < n; ++t) rms_norm(x.data() + t * e, l.attn_norm.data(), normed.data() + t * e, e, eps_);
        if (l.recurrent) linear_attention(l, normed.data(), n, y.data());
        else full_attention(l, normed.data(), n, y.data());
        for (size_t i = 0; i < n * e; ++i) x[i] += y[i];

        for (size_t t = 0; t < n; ++t) rms_norm(x.data() + t * e, l.ffn_norm.data(), normed.data() + t * e, e, eps_);
        feed_forward(l, normed.data(), n, y.data());
        for (size_t i = 0; i < n * e; ++i) x[i] += y[i];
    }
    n_past_ += n;
    if (n_expert_) tier_.step_done();

    const size_t from = all ? 0 : n - 1, rows = n - from;
    for (size_t t = from; t < n; ++t) rms_norm(x.data() + t * e, out_norm_.data(), normed.data() + t * e, e, eps_);
    head_logits(normed.data() + from * e, rows, logits);
}

void HybridForward::head_logits(const float* top, size_t rows, std::vector<float>& logits) {
    logits.assign(rows * n_vocab_, 0.0f);
    mv_apply_batch(head_.empty() ? embd_ : head_, n_vocab_, n_embd_, top, rows, logits.data());
}

void HybridForward::feed_forward(Layer& l, const float* normed, size_t n, float* y) {
    const size_t e = n_embd_;
    std::vector<float> gate(n * n_ff_), up(n * n_ff_);
    mv_apply_batch(l.ffn_gate, n_ff_, e, normed, n, gate.data());
    mv_apply_batch(l.ffn_up, n_ff_, e, normed, n, up.data());
    for (size_t i = 0; i < n * n_ff_; ++i) up[i] *= silu(gate[i]);
    mv_apply_batch(l.ffn_down, n_embd_, n_ff_, up.data(), n, y);
    if (!n_expert_) return;
    // The shared expert goes through its own sigmoid gate, then the routed ones are added.
    std::vector<float> open(n);
    mv_apply_batch(l.shared_gate, 1, e, normed, n, open.data());
    for (size_t t = 0; t < n; ++t) {
        const float g = sigmoid(open[t]);
        for (size_t i = 0; i < e; ++i) y[t * e + i] *= g;
    }
    experts((uint32_t) (&l - layers_.data()), normed, n, y);
}

// Metadata and shared tensors of the multi-stream layout.
bool HybridForward::open_qwen4(ModelReader& rd, const ModelMeta& meta) {
    const std::string kp = meta.arch + ".";
    rd.meta_u32(kp + "hyper_connection.count", streams_);
    rd.meta_u32(kp + "hyper_connection.low_rank", mix_rank_);
    rd.meta_u32(kp + "attention.indexer.head_count", idx_heads_);
    rd.meta_u32(kp + "attention.indexer.key_length", idx_dim_);
    rd.meta_u32(kp + "attention.indexer.top_k", top_k_);
    std::vector<uint32_t> ratios;
    rd.meta_u32_array(kp + "attention.compress_ratios", ratios);
    for (uint32_t r : ratios) {
        if (r == 0) continue;
        if (pool_ && r != pool_) { fail_ = "hybrid model: one block size only"; return false; }
        pool_ = r;
    }
    if (streams_ < 2 || mix_rank_ == 0 ||
        (pool_ && (pool_ == 1 || idx_heads_ == 0 || idx_dim_ < n_rot_ || top_k_ == 0 || top_k_ % pool_ != 0))) {
        fail_ = "hybrid model: missing or inconsistent stream or index metadata";
        return false;
    }
    const uint32_t flat = streams_ * n_embd_;
    if (!rd.read_tensor("output_hc_norm.weight", head_mix_.norm) || head_mix_.norm.size() != flat ||
        !mv_load(rd, "output_hc_down.weight", mix_rank_, flat, head_mix_.down, true) ||
        !mv_load(rd, "output_hc_up.weight", flat, mix_rank_, head_mix_.up, true)) {
        fail_ = "cannot load the output mixer";
        return false;
    }

    std::vector<uint32_t> ngram_layers;
    if (!rd.meta_u32_array(kp + "ple.layers", ngram_layers) || ngram_layers.empty()) return true;
    rd.meta_u32(kp + "ple.ngram_size", ngram_);
    rd.meta_u32(kp + "ple.heads_per_ngram", heads_per_ngram_);
    rd.meta_u32(kp + "ple.conv_kernel", ngram_kernel_);
    rd.meta_u32(kp + "ple.eos_token_id", ngram_eos_);
    rd.meta_u32(kp + "embedding_length_per_layer_input", ngram_dim_);
    // The integers may be stored in either width.
    auto wide = [&](const std::string& name, std::vector<uint64_t>& out) {
        if (rd.meta_u64_array(kp + name, out)) return true;
        std::vector<uint32_t> narrow;
        if (!rd.meta_u32_array(kp + name, narrow)) return false;
        out.assign(narrow.begin(), narrow.end());
        return true;
    };
    const size_t heads = ngram_ >= 2 ? (size_t) (ngram_ - 1) * heads_per_ngram_ : 0;
    if (!heads || !ngram_kernel_ || !ngram_dim_ || !wide("ple.layer_multipliers", multipliers_) ||
        !wide("ple.head_offsets", head_offsets_) || !wide("ple.head_vocab_sizes", head_sizes_) ||
        multipliers_.size() < ngram_ || head_offsets_.size() < heads || head_sizes_.size() < heads) {
        fail_ = "hybrid model: missing n-gram metadata";
        return false;
    }
    TensorLocation table;
    if (!rd.locate_tensor("per_layer_token_embd.weight", table) || table.rows == 0) {
        fail_ = "cannot find the n-gram table";
        return false;
    }
    ngram_rows_ = (uint32_t) table.rows;
    for (size_t h = 0; h < heads; ++h)
        if (!head_sizes_[h] || head_offsets_[h] + head_sizes_[h] > ngram_rows_) {
            fail_ = "hybrid model: n-gram table too short";
            return false;
        }
    std::vector<float> scale;
    if (rd.read_tensor("per_layer_token_embd.scale", scale)) {
        fail_ = "hybrid model: an FP8 n-gram table is not supported";
        return false;
    }
    if (!ngram_table_.open(rd, "per_layer_token_embd.weight", ngram_rows_, ngram_dim_, true)) {
        fail_ = "cannot load the n-gram table";
        return false;
    }
    return true;
}

// From the streams [t][streams][n_embd]: the sublayer input x, and the share of
// its output each stream takes back.
void HybridForward::mix(const Mix& m, const float* streams, size_t n, float* x, float* share) {
    const size_t h = streams_, e = n_embd_, flat = h * e, rank = mix_rank_;
    std::vector<float> normed(n * flat), low(n * rank), inject(n * h), gate(n * flat);
    for (size_t t = 0; t < n; ++t)
        for (size_t s = 0; s < h; ++s)
            rms_norm(streams + t * flat + s * e, m.norm.data() + s * e, normed.data() + t * flat + s * e, e, eps_);
    if (share && m.joined) {
        std::vector<float> both(n * (rank + h));
        mv_apply_batch(m.down, rank + h, flat, normed.data(), n, both.data());
        for (size_t t = 0; t < n; ++t) {
            std::copy_n(both.data() + t * (rank + h), rank, low.data() + t * rank);
            std::copy_n(both.data() + t * (rank + h) + rank, h, inject.data() + t * h);
        }
    } else {
        mv_apply_batch(m.down, rank, flat, normed.data(), n, low.data());
        if (share) mv_apply_batch(m.inject, h, flat, normed.data(), n, inject.data());
    }
    for (float& v : low) v = silu(v / (float) h);
    mv_apply_batch(m.up, flat, rank, low.data(), n, gate.data());
    for (size_t t = 0; t < n; ++t) {
        float* out = x + t * e;
        std::fill(out, out + e, 0.0f);
        for (size_t s = 0; s < h; ++s)
            for (size_t i = 0; i < e; ++i)
                out[i] += normed[t * flat + s * e + i] * sigmoid(gate[t * flat + s * e + i]);
        for (size_t i = 0; i < e; ++i) out[i] /= (float) h;
        if (share)
            for (size_t s = 0; s < h; ++s) share[t * h + s] = 2.0f * sigmoid(inject[t * h + s] / (float) h);
    }
}

// The hashed n-gram embedding, gated per stream and followed by a dilated
// causal convolution; both are added to the streams.
void HybridForward::ngram_add(Layer& l, const float* embedded, size_t n, float* streams) {
    Ngram& g = *l.ngram;
    const size_t h = streams_, e = n_embd_, flat = h * e;
    const size_t cols = (size_t) (ngram_ - 1) * heads_per_ngram_ * ngram_dim_;
    std::vector<float> key(n * flat), value(n * e), gated(n * flat), normed(n * flat), query(e), k(e);
    mv_apply_batch(g.key, flat, cols, embedded, n, key.data());
    mv_apply_batch(g.value, e, cols, embedded, n, value.data());
    for (size_t t = 0; t < n; ++t) {
        for (size_t s = 0; s < h; ++s) {
            rms_norm(key.data() + t * flat + s * e, g.norm_key.data() + s * e, k.data(), e, eps_);
            rms_norm(streams + t * flat + s * e, g.norm_query.data() + s * e, query.data(), e, eps_);
            float dot = 0.0f;
            for (size_t i = 0; i < e; ++i) dot += k[i] * query[i];
            dot /= std::sqrt((float) e);
            const float root = std::sqrt(std::max(std::fabs(dot), 1e-6f));
            const float open = sigmoid(dot > 0.0f ? root : dot < 0.0f ? -root : 0.0f);
            for (size_t i = 0; i < e; ++i) gated[t * flat + s * e + i] = value[t * e + i] * open;
            rms_norm(gated.data() + t * flat + s * e, g.norm_conv.data() + s * e, normed.data() + t * flat + s * e, e, eps_);
        }
    }
    const size_t dilation = ngram_, hist = (size_t) (ngram_kernel_ - 1) * dilation;
    ThreadPool::global().parallel_for_units(n, [&](size_t first, size_t last) {
        for (size_t t = first; t < last; ++t) {
            for (size_t c = 0; c < flat; ++c) {
                const float* w = g.conv.data() + c * ngram_kernel_;
                float acc = 0.0f;
                for (size_t j = 0; j < ngram_kernel_; ++j) {
                    const ptrdiff_t at = (ptrdiff_t) t - (ptrdiff_t) ((ngram_kernel_ - 1 - j) * dilation);
                    acc += w[j] * (at >= 0 ? normed[(size_t) at * flat + c]
                                           : g.history[(size_t) ((ptrdiff_t) hist + at) * flat + c]);
                }
                streams[t * flat + c] += gated[t * flat + c] + silu(acc);
            }
        }
    });
    std::vector<float> kept(hist * flat);
    for (size_t j = 0; j < hist; ++j) {
        const ptrdiff_t at = (ptrdiff_t) n - (ptrdiff_t) hist + (ptrdiff_t) j;
        const float* from = at >= 0 ? normed.data() + (size_t) at * flat : g.history.data() + (size_t) ((ptrdiff_t) hist + at) * flat;
        std::copy_n(from, flat, kept.data() + j * flat);
    }
    g.history.swap(kept);
}

// Table rows of each token: a hash of it with its predecessors, for every n-gram length; an end-of-sequence among them
// cuts the context. The n tokens are the last of tokens_.
std::vector<uint32_t> HybridForward::ngram_picks(size_t n) const {
    const size_t heads = (size_t) (ngram_ - 1) * heads_per_ngram_;
    std::vector<uint64_t> context(ngram_);
    std::vector<uint32_t> picked(n * heads);
    for (size_t t = 0; t < n; ++t) {
        const size_t pos = n_past_ + t;
        context[0] = (uint64_t) tokens_[pos];
        bool cut = false;
        for (size_t back = 1; back < ngram_; ++back) {
            const int64_t tok = !cut && pos >= back ? tokens_[pos - back] : -1;
            cut = cut || tok < 0 || tok == (int64_t) ngram_eos_;
            context[back] = cut ? (uint64_t) ngram_eos_ : (uint64_t) tok;
        }
        for (size_t len = 2; len <= ngram_; ++len) {
            uint64_t mixed = context[0] * multipliers_[0];
            for (size_t j = 1; j < len; ++j) mixed ^= context[j] * multipliers_[j];
            for (size_t g = 0; g < heads_per_ngram_; ++g) {
                const size_t head = (len - 2) * heads_per_ngram_ + g;
                picked[t * heads + head] = (uint32_t) (mixed % head_sizes_[head] + head_offsets_[head]);
            }
        }
    }
    return picked;
}

std::vector<float> HybridForward::ngram_rows(size_t n) {
    std::vector<float> embedded;
    if (!ngram_) return embedded;
    embedded.resize(n * (size_t) (ngram_ - 1) * heads_per_ngram_ * ngram_dim_);
    if (!ngram_table_.read(ngram_picks(n), embedded.data())) std::fprintf(stderr, "desireeia: the n-gram table could not be read\n");
    return embedded;
}

void HybridForward::stream_block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits) {
    const size_t h = streams_, e = n_embd_, flat = h * e;
    std::vector<float> streams(n * flat), x(n * e), y(n * e), share(n * h);
    for (size_t t = 0; t < n; ++t) {
        float* row = streams.data() + t * flat;
        embed((uint32_t) ids[t], row);
        for (size_t s = 1; s < h; ++s) std::copy_n(row, e, row + s * e);
    }
    tokens_.insert(tokens_.end(), ids, ids + n);

    const std::vector<float> embedded = ngram_rows(n);

    auto give_back = [&] {
        for (size_t t = 0; t < n; ++t)
            for (size_t s = 0; s < h; ++s)
                for (size_t i = 0; i < e; ++i) streams[t * flat + s * e + i] += share[t * h + s] * y[t * e + i];
    };
    for (Layer& l : layers_) {
        if (l.ngram) ngram_add(l, embedded.data(), n, streams.data());
        mix(l.attn_mix, streams.data(), n, x.data(), share.data());
        if (l.recurrent) linear_attention(l, x.data(), n, y.data());
        else full_attention(l, x.data(), n, y.data());
        give_back();
        mix(l.ffn_mix, streams.data(), n, x.data(), share.data());
        feed_forward(l, x.data(), n, y.data());
        give_back();
    }
    n_past_ += n;
    if (n_expert_) tier_.step_done();

    // The last mixer takes the place of the output norm.
    const size_t from = all ? 0 : n - 1, rows = n - from;
    std::vector<float> top(rows * e);
    mix(head_mix_, streams.data() + from * flat, rows, top.data(), nullptr);
    head_logits(top.data(), rows, logits);
}

// A device copy no checkpoint uses, dropping the oldest checkpoint when they are all taken.
size_t HybridForward::free_slot() {
    if (checkpoints_.size() >= kCheckpoints) checkpoints_.erase(checkpoints_.begin());
    size_t slot = 0;
    auto taken = [&] {
        for (const Checkpoint& o : checkpoints_) if (o.slot == slot) return true;
        return false;
    };
    while (taken()) ++slot;
    return slot;
}

void HybridForward::save_checkpoint() {
    while (!checkpoints_.empty() && checkpoints_.back().pos >= n_past_) checkpoints_.pop_back();
    Checkpoint c;
    c.pos = n_past_;
#ifdef DESIREEIA_CUDA_ENABLED
    if (dev_) {
        c.slot = free_slot();
        if (hy_dev_save(dev_, c.slot)) checkpoints_.push_back(std::move(c));
        return;
    }
#endif
    for (const Layer& l : layers_) {
        c.conv_state.push_back(l.conv_state);
        c.state.push_back(l.state);
        c.ngram.push_back(l.ngram ? l.ngram->history : std::vector<float>());
    }
    checkpoints_.push_back(std::move(c));
    if (checkpoints_.size() > kCheckpoints) checkpoints_.erase(checkpoints_.begin());
}

size_t HybridForward::usable_prefix(size_t n) const {
    if (n >= n_past_) return n_past_;
    size_t best = 0;
    for (const Checkpoint& c : checkpoints_) if (c.pos <= n) best = c.pos;
    return best;
}

void HybridForward::truncate_cache(size_t n) {
    if (n >= n_past_) return;
    for (const Checkpoint& c : checkpoints_) {
        if (c.pos != n) continue;
#ifdef DESIREEIA_CUDA_ENABLED
        if (dev_) { // the attention cache just gets overwritten from n on
            if (!hy_dev_load(dev_, c.slot)) break;
            if (streams_) tokens_.resize(n);
            n_past_ = n;
            while (checkpoints_.back().pos > n) checkpoints_.pop_back();
            return;
        }
#endif
        const size_t kv = (size_t) n_head_kv_ * head_dim_;
        for (size_t i = 0; i < layers_.size(); ++i) {
            Layer& l = layers_[i];
            if (l.recurrent) {
                l.conv_state = c.conv_state[i];
                l.state = c.state[i];
            } else {
                l.key_cache.resize(n * kv);
                l.value_cache.resize(n * kv);
                if (!l.index_k_norm.empty()) {
                    l.index_raw.resize(n * idx_dim_);
                    l.index_pooled.resize(n / pool_ * idx_dim_);
                }
            }
            if (l.ngram) l.ngram->history = c.ngram[i];
        }
        if (streams_) tokens_.resize(n);
        n_past_ = n;
        while (checkpoints_.back().pos > n) checkpoints_.pop_back();
        return;
    }
    reset_cache(); // no copy at that position: the caller asked usable_prefix first
}

int HybridForward::step_candidates(ModelReader& rd, const int32_t* tokens, size_t n_tokens, uint32_t kk,
                                   std::vector<int32_t>& ids, std::vector<float>& vals, std::vector<float>& logits) {
    (void) rd;
#ifdef DESIREEIA_CUDA_ENABLED
    if (!dev_ || n_tokens != 1 || tokens[0] < 0 || (uint32_t) tokens[0] >= n_vocab_) return 0;
    std::vector<float> x(n_embd_);
    embed((uint32_t) tokens[0], x.data());
    std::vector<float> embedded;
    if (streams_) {
        if (!hy_dev_short_head(dev_, kk)) return 0;
        tokens_.push_back(tokens[0]);
        embedded = ngram_rows(1);
        hy_dev_embedded(dev_, embedded.data());
    }
    const int got = hy_dev_candidates(dev_, x.data(), n_past_, kk, ids, vals, logits);
    if (got > 0) ++n_past_;
    if (got < 0) {
        fail_ = "the device ran out of memory or stopped: the next request runs on the host";
        close_device();
        reset_cache();
    }
    return got;
#else
    (void) tokens; (void) n_tokens; (void) kk; (void) ids; (void) vals; (void) logits;
    return 0;
#endif
}

size_t HybridForward::draft(int32_t last, size_t most, std::vector<int32_t>& out) {
    out.clear();
#ifdef DESIREEIA_CUDA_ENABLED
    if (!can_draft() || !most || last < 0 || (uint32_t) last >= n_vocab_ || tokens_.size() != n_past_) return 0;
    constexpr float kUnsure = 0.5f;                    // of all the guesses together
    const size_t from = hy_dev_draft_from(dev_, n_past_);
    if (from >= n_past_) return 0;
    size_t n = n_past_ - from, at = from;
    std::vector<float> x(n * n_embd_);
    for (size_t t = 0; t < n; ++t) embed((uint32_t) (from + t + 1 < n_past_ ? tokens_[from + t + 1] : last), x.data() + t * n_embd_);
    // The head is most of what a guess costs. Tokens are numbered by how common they are, more or less: where the text has
    // hardly any of the rare ones, it is not worth looking there. Other languages than English do have them.
    constexpr uint32_t kCommon = 98304;
    const size_t back = std::min<size_t>(tokens_.size(), 64);
    const auto rare = std::count_if(tokens_.end() - (std::ptrdiff_t) back, tokens_.end(), [&](auto t) { return (uint32_t) t >= kCommon; });
    const uint32_t words = rare > 1 ? 0 : kCommon;
    float all = 1.0f;
    // What it has not read yet goes in blocks no longer than those the device keeps every expert in place for.
    constexpr size_t kRead = 512;
    for (; n > kRead; n -= kRead, at += kRead) {
        int32_t token = -1;
        float sure = 0.0f;
        if (!hy_dev_draft(dev_, x.data(), kRead, at, false, words, token, sure)) return 0;
        x.erase(x.begin(), x.begin() + (std::ptrdiff_t) (kRead * n_embd_));
    }
    while (out.size() < most) {
        int32_t token = -1;
        float sure = 0.0f;
        if (!hy_dev_draft(dev_, x.data(), n, at, !out.empty(), words, token, sure) || token < 0 || (uint32_t) token >= n_vocab_ || (all *= sure) < kUnsure) break;
        out.push_back(token);
        at += n;
        n = 1;
        embed((uint32_t) token, x.data());
    }
#else
    (void) last; (void) most;
#endif
    return out.size();
}

size_t HybridForward::max_guess() const {
#ifdef DESIREEIA_CUDA_ENABLED
    if (dev_) return kHyGuess;
#endif
    return 0;
}

bool HybridForward::guess(ModelReader& rd, const int32_t* tokens, size_t n, uint32_t wanted, std::vector<HyBest>& best,
                          std::vector<float>& all_logits) {
    best.clear();
#ifdef DESIREEIA_CUDA_ENABLED
    if (n == 0 || n > max_guess() || !hy_dev_note(dev_)) return false;
    guess_from_ = n_past_;
    guessing_ = true;
    guess_wanted_ = wanted;
    guess_best_ = &best;
    if (streams_ && tokens_.size() >= n_past_) {
        // For every token: the latest place with the same four last tokens, and the latest with the same token.
        std::vector<int32_t> at;
        auto token = [&](size_t p) { return p < n_past_ ? tokens_[p] : tokens[p - n_past_]; };
        for (size_t i = 0; i < n; ++i) {
            const size_t p = n_past_ + i;
            int32_t same = -1, like = -1;
            for (size_t z = n_past_; z-- > 0 && like < 0;) {
                if (tokens_[z] != tokens[i]) continue;
                if (same < 0) same = (int32_t) z;
                if (z >= 3 && p >= 3 && token(z - 1) == token(p - 1) && token(z - 2) == token(p - 2) && token(z - 3) == token(p - 3)) like = (int32_t) z;
            }
            if (same >= 0) at.push_back(same);
            if (like >= 0) at.push_back(like);
        }
        hy_dev_resembling(dev_, at);
    }
    std::vector<float> last;
    const bool ok = step(rd, tokens, n, last, &all_logits);
    guessing_ = false;
    if (dev_) hy_dev_resembling(dev_, {});
    return ok;
#else
    (void) rd; (void) tokens; (void) n; (void) wanted; (void) all_logits;
    return false;
#endif
}

bool HybridForward::keep(size_t n) {
    if (n == n_past_) return true;
#ifdef DESIREEIA_CUDA_ENABLED
    if (dev_ && n > guess_from_ && n < n_past_ && hy_dev_replay(dev_, n - guess_from_)) {
        if (streams_) tokens_.resize(n);
        n_past_ = n;
        return true;
    }
#endif
    return false;
}

bool HybridForward::step(ModelReader& rd, const int32_t* tokens, size_t n_tokens,
                         std::vector<float>& last_logits, std::vector<float>* all_logits) {
    (void) rd; // every weight is resident after open()
    // The device pays a fixed price per matrix and block, so it gets long blocks.
    static const size_t env_block = std::getenv("DESIREEIA_HYBRID_BLOCK") ? (size_t) std::atoi(std::getenv("DESIREEIA_HYBRID_BLOCK")) : 0;
    const size_t kBlock = env_block ? env_block : (dev_ && streams_ ? kHyStreamBlock : on_cuda_ ? 512 : 64);
    constexpr size_t kTail = 32;
    cancelled_ = false;
    if (n_tokens == 0 || tokens == nullptr || layers_.empty()) return false;
    for (size_t p = 0; p < n_tokens; ++p) if (tokens[p] < 0 || (uint32_t) tokens[p] >= n_vocab_) return false;
    // Guessed tokens go in one block, straight to the caller: clearing and copying their logits would cost more than choosing.
    const bool direct = guessing_ && n_tokens <= kBlock;
    if (all_logits && !direct) all_logits->clear();
    std::vector<float> logits;
    for (size_t done = 0; done < n_tokens;) {
        if (hooks_ && hooks_->cancel && hooks_->cancel->load()) {
            cancelled_ = true;
            return false;
        }
        size_t n = std::min(kBlock, n_tokens - done);
        // Stop a little before the end of a long prompt: the next turn usually
        // shares everything but its last few template tokens.
        const bool tail_cut = n_tokens > kTail * 2 && done < n_tokens - kTail && done + n >= n_tokens - kTail;
        const size_t cut = tail_cut ? n_tokens - kTail - done : 0;
        if (tail_cut && !dev_) n = cut; // the device copies the state on its way
#ifdef DESIREEIA_CUDA_ENABLED
        if (dev_) {
            std::vector<float> x(n * n_embd_);
            auto rows_of = [&](size_t from, size_t to) {
                for (size_t t = from; t < to; ++t) embed((uint32_t) tokens[done + t], x.data() + t * n_embd_);
            };
            const bool prompt = n > kHyGuess;          // for a few tokens waking other threads costs more
            if (prompt) ThreadPool::global().parallel_for_units(n, rows_of); else rows_of(0, n);
            std::vector<float> embedded;
            std::vector<uint32_t> picks;
            std::future<bool> reading;                 // ends before what it reads and writes goes away
            if (streams_) {
                tokens_.insert(tokens_.end(), tokens + done, tokens + done + n);
                if (prompt && ngram_ && ngram_table_.direct()) {
                    // The device starts while the disk is read. The thread pool is not shared: should the direct way fail,
                    // the other one, which needs it, is for this thread.
                    picks = ngram_picks(n);
                    embedded.resize(picks.size() * ngram_dim_);
                    reading = std::async(std::launch::async, [&] { return ngram_table_.read_direct(picks, embedded.data()); });
                    hy_dev_embedded(dev_, embedded.data(), [&] {
                        if (!reading.get() && !ngram_table_.read(picks, embedded.data()))
                            std::fprintf(stderr, "desireeia: the n-gram table could not be read\n");
                    });
                } else {
                    embedded = ngram_rows(n);
                    hy_dev_embedded(dev_, embedded.data());
                }
            }
            if (!direct) logits.resize((all_logits ? n : 1) * (size_t) n_vocab_);
            const size_t slot = cut ? free_slot() : 0;
            if (direct ? hy_dev_guess(dev_, x.data(), n, n_past_, guess_wanted_, *guess_best_, *all_logits) < 0
                       : hy_dev_block(dev_, x.data(), n, n_past_, all_logits != nullptr, logits.data(), cut, slot) != DESIREEIA_OK) {
                fail_ = "the device ran out of memory or stopped: the next request runs on the host";
                close_device();
                reset_cache();
                return false;
            }
            if (cut > 0 && cut < n) {
                Checkpoint c;
                c.pos = n_past_ + cut;
                c.slot = slot;
                checkpoints_.push_back(std::move(c));
            }
            n_past_ += n;
        } else
#endif
        block(tokens + done, n, all_logits != nullptr, logits);
        done += n;
        if (all_logits && !direct) all_logits->insert(all_logits->end(), logits.begin(), logits.end());
        if (n_tokens > 1 && hooks_ && hooks_->progress) hooks_->progress(done, n_tokens, hooks_->user);
        if (tail_cut && !(dev_ && cut < n)) save_checkpoint();
    }
    if (direct) return true;
    last_logits.assign(logits.end() - (ptrdiff_t) n_vocab_, logits.end());
    if (n_tokens > 1 && !guessing_) save_checkpoint();
    return true;
}

}
