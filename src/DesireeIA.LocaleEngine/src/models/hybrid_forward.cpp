// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "hybrid_forward.h"
#include "core/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    const std::string kp = meta.arch + ".";
    n_vocab_ = meta.n_vocab;
    const uint32_t n_layers = meta.n_layers;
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

    if (!matrix("token_embd.weight", n_vocab_, n_embd_, embd_)) return false;
    mv_load(rd, "output.weight", n_vocab_, n_embd_, head_, true); // absent: tied to the embeddings
    if (!vec("output_norm.weight", n_embd_, out_norm_)) return false;

    const uint32_t qkv_dim = state_size_ * k_heads_ * 2 + inner_;
    layers_.assign(n_layers, Layer{});
    for (uint32_t i = 0; i < n_layers; ++i) {
        Layer& l = layers_[i];
        char buf[32];
        std::snprintf(buf, sizeof(buf), "blk.%u.", i);
        const std::string p = buf;
        l.recurrent = (i + 1) % interval != 0;
        const std::string ffn = n_expert_ ? "_shexp.weight" : ".weight";
        if (!vec(p + "attn_norm.weight", n_embd_, l.attn_norm) ||
            !vec(p + "post_attention_norm.weight", n_embd_, l.ffn_norm) ||
            !matrix(p + "ffn_gate" + ffn, n_ff_, n_embd_, l.ffn_gate) ||
            !matrix(p + "ffn_up" + ffn, n_ff_, n_embd_, l.ffn_up) ||
            !matrix(p + "ffn_down" + ffn, n_embd_, n_ff_, l.ffn_down)) return false;
        if (n_expert_ && (!matrix(p + "ffn_gate_inp.weight", n_expert_, n_embd_, l.router) ||
                          !matrix(p + "ffn_gate_inp_shexp.weight", 1, n_embd_, l.shared_gate))) return false;
        if (l.recurrent) {
            if (!matrix(p + "attn_qkv.weight", qkv_dim, n_embd_, l.qkv) ||
                !matrix(p + "attn_gate.weight", inner_, n_embd_, l.z) ||
                !matrix(p + "ssm_beta.weight", v_heads_, n_embd_, l.beta) ||
                !matrix(p + "ssm_alpha.weight", v_heads_, n_embd_, l.alpha) ||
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
        }
    }
    if (n_expert_) {
        std::vector<uint32_t> all(n_layers);
        std::iota(all.begin(), all.end(), 0u);
        if (!tier_.open(rd, all, n_embd_, n_ff_expert_, n_expert_, ExpertTier::vram_budget(), fail_)) return false;
    }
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
            chosen[t * n_used_ + j] = order[j];
        }
    }
    tier_.run(layer, x, n, n_used_, chosen.data(), weights.data(), y);
}

void HybridForward::reset_cache() {
    const size_t channels = (size_t) state_size_ * k_heads_ * 2 + inner_;
    for (Layer& l : layers_) {
        if (l.recurrent) {
            l.conv_state.assign(channels * (conv_kernel_ - 1), 0.0f);
            l.state.assign((size_t) v_heads_ * state_size_ * state_size_, 0.0f);
        } else {
            l.key_cache.clear();
            l.value_cache.clear();
        }
    }
    n_past_ = 0;
    checkpoints_.clear();
}

uint64_t HybridForward::kv_bytes() const {
    uint64_t floats = 0;
    for (const Layer& l : layers_) floats += l.conv_state.size() + l.state.size() + l.key_cache.size() + l.value_cache.size();
    return floats * sizeof(float);
}

void HybridForward::linear_attention(Layer& l, const float* x, size_t n, float* y) {
    const size_t s = state_size_;
    const size_t k_dim = s * k_heads_;
    const size_t channels = k_dim * 2 + inner_;
    std::vector<float> qkv(n * channels), z(n * inner_), beta(n * v_heads_), alpha(n * v_heads_),
        mixed(n * channels), core(n * inner_);

    mv_apply_batch(l.qkv, channels, n_embd_, x, n, qkv.data());
    mv_apply_batch(l.z, inner_, n_embd_, x, n, z.data());
    mv_apply_batch(l.beta, v_heads_, n_embd_, x, n, beta.data());
    mv_apply_batch(l.alpha, v_heads_, n_embd_, x, n, alpha.data());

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
    const size_t per_key_head = v_heads_ / k_heads_;
    const float q_scale = 1.0f / std::sqrt((float) s);
    ThreadPool::global().parallel_for_units(v_heads_, [&](size_t first, size_t last) {
        std::vector<float> delta(s), out(s);
        for (size_t h = first; h < last; ++h) {
            float* state = l.state.data() + h * s * s;
            for (size_t t = 0; t < n; ++t) {
                const float* row0 = mixed.data() + t * channels;
                const float* q = row0 + (h / per_key_head) * s;
                const float* k = row0 + k_dim + (h / per_key_head) * s;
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
                for (size_t j = 0; j < s; ++j) dst[j] *= silu(z[t * inner_ + h * s + j]);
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

    const size_t group = n_head_ / n_head_kv_;
    const float scale = 1.0f / std::sqrt((float) d);
    ThreadPool::global().parallel_for_units(n * n_head_, [&](size_t first, size_t last) {
        std::vector<float> q(d), weights(n_past_ + n);
        for (size_t unit = first; unit < last; ++unit) {
            const size_t t = unit / n_head_, h = unit % n_head_;
            const size_t positions = n_past_ + t + 1; // causal: nothing after this token
            // The joint projection holds, per head, the query then the output gate.
            const float* raw = qg.data() + t * q_cols + h * d * 2;
            rms_norm(raw, l.q_norm.data(), q.data(), d, eps_);
            rotate(q.data(), t);
            const size_t kh = h / group;
            float top = -INFINITY;
            for (size_t p = 0; p < positions; ++p) {
                const float* key = l.key_cache.data() + p * kv + kh * d;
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
                const float* value = l.value_cache.data() + p * kv + kh * d;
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
    const size_t e = n_embd_;
    std::vector<float> x(n * e), normed(n * e), y(n * e), gate(n * n_ff_), up(n * n_ff_);
    for (size_t t = 0; t < n; ++t) mv_row(embd_, n_embd_, (uint32_t) ids[t], x.data() + t * e);

    for (Layer& l : layers_) {
        for (size_t t = 0; t < n; ++t) rms_norm(x.data() + t * e, l.attn_norm.data(), normed.data() + t * e, e, eps_);
        if (l.recurrent) linear_attention(l, normed.data(), n, y.data());
        else full_attention(l, normed.data(), n, y.data());
        for (size_t i = 0; i < n * e; ++i) x[i] += y[i];

        for (size_t t = 0; t < n; ++t) rms_norm(x.data() + t * e, l.ffn_norm.data(), normed.data() + t * e, e, eps_);
        mv_apply_batch(l.ffn_gate, n_ff_, e, normed.data(), n, gate.data());
        mv_apply_batch(l.ffn_up, n_ff_, e, normed.data(), n, up.data());
        for (size_t i = 0; i < n * n_ff_; ++i) up[i] *= silu(gate[i]);
        mv_apply_batch(l.ffn_down, n_embd_, n_ff_, up.data(), n, y.data());
        if (n_expert_) {
            // The shared expert goes through its own sigmoid gate, then the routed ones are added.
            std::vector<float> open(n);
            mv_apply_batch(l.shared_gate, 1, e, normed.data(), n, open.data());
            for (size_t t = 0; t < n; ++t) {
                const float g = sigmoid(open[t]);
                for (size_t i = 0; i < e; ++i) y[t * e + i] *= g;
            }
            experts((uint32_t) (&l - layers_.data()), normed.data(), n, y.data());
        }
        for (size_t i = 0; i < n * e; ++i) x[i] += y[i];
    }
    n_past_ += n;
    if (n_expert_) tier_.tick();

    const size_t from = all ? 0 : n - 1, rows = n - from;
    for (size_t t = from; t < n; ++t) rms_norm(x.data() + t * e, out_norm_.data(), normed.data() + t * e, e, eps_);
    logits.assign(rows * n_vocab_, 0.0f);
    mv_apply_batch(head_.empty() ? embd_ : head_, n_vocab_, e, normed.data() + from * e, rows, logits.data());
}

void HybridForward::save_checkpoint() {
    constexpr size_t kKeep = 4;
    while (!checkpoints_.empty() && checkpoints_.back().pos >= n_past_) checkpoints_.pop_back();
    Checkpoint c;
    c.pos = n_past_;
    for (const Layer& l : layers_) {
        c.conv_state.push_back(l.conv_state);
        c.state.push_back(l.state);
    }
    checkpoints_.push_back(std::move(c));
    if (checkpoints_.size() > kKeep) checkpoints_.erase(checkpoints_.begin());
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
        const size_t kv = (size_t) n_head_kv_ * head_dim_;
        for (size_t i = 0; i < layers_.size(); ++i) {
            Layer& l = layers_[i];
            if (l.recurrent) {
                l.conv_state = c.conv_state[i];
                l.state = c.state[i];
            } else {
                l.key_cache.resize(n * kv);
                l.value_cache.resize(n * kv);
            }
        }
        n_past_ = n;
        while (checkpoints_.back().pos > n) checkpoints_.pop_back();
        return;
    }
    reset_cache(); // no copy at that position: the caller asked usable_prefix first
}

bool HybridForward::step(ModelReader& rd, const int32_t* tokens, size_t n_tokens,
                         std::vector<float>& last_logits, std::vector<float>* all_logits) {
    (void) rd; // every weight is resident after open()
    constexpr size_t kBlock = 64, kTail = 32;
    cancelled_ = false;
    if (n_tokens == 0 || tokens == nullptr || layers_.empty()) return false;
    for (size_t p = 0; p < n_tokens; ++p) if (tokens[p] < 0 || (uint32_t) tokens[p] >= n_vocab_) return false;
    if (all_logits) all_logits->clear();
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
        if (tail_cut) n = n_tokens - kTail - done;
        block(tokens + done, n, all_logits != nullptr, logits);
        done += n;
        if (all_logits) all_logits->insert(all_logits->end(), logits.begin(), logits.end());
        if (n_tokens > 1 && hooks_ && hooks_->progress) hooks_->progress(done, n_tokens, hooks_->user);
        if (tail_cut) save_checkpoint();
    }
    last_logits.assign(logits.end() - (ptrdiff_t) n_vocab_, logits.end());
    if (n_tokens > 1) save_checkpoint();
    return true;
}

}
