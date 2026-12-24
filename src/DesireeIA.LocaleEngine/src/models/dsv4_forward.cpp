// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "dsv4_forward.h"
#include "core/thread_pool.h"
#include "../core/gpu_split.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace desireeia {

namespace {

constexpr uint32_t kIndexedRatio = 4;

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// w == nullptr: no learned scale.
void rms_norm(const float* x, const float* w, float* y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

float dot(const float* a, const float* b, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

}

Dsv4Forward::Rotary Dsv4Forward::make_rotary(float base, float freq_scale, float ext_factor, uint32_t ctx_orig,
                                             float beta_fast, float beta_slow) const {
    const size_t half = n_rot_ / 2;
    float low = 0.0f, high = 0.0f;
    if (ext_factor != 0.0f) {
        const float two_pi = 6.28318530717958647692f;
        auto corr = [&](float beta) {
            return (float) n_rot_ * std::log((float) ctx_orig / (beta * two_pi)) / (2.0f * std::log(base));
        };
        // The ramp starts and ends on whole dimensions.
        low = std::max(0.0f, std::floor(corr(beta_fast)));
        high = std::min((float) n_rot_ - 1.0f, std::ceil(corr(beta_slow)));
    }
    Rotary r;
    r.freq.resize(half);
    for (size_t i = 0; i < half; ++i) {
        const float plain = std::pow(base, -2.0f * (float) i / (float) n_rot_);
        float ramp = 0.0f;
        if (ext_factor != 0.0f) {
            const float at = ((float) i - low) / std::max(0.001f, high - low);
            ramp = (1.0f - std::min(1.0f, std::max(0.0f, at))) * ext_factor;
        }
        r.freq[i] = freq_scale * plain * (1.0f - ramp) + plain * ramp;
    }
    return r;
}

// The last n_rot values of a head, in adjacent pairs.
void Dsv4Forward::rotate(float* head, uint32_t dim, size_t pos, const Rotary& rope, bool inverse) const {
    float* p = head + (dim - n_rot_);
    for (size_t i = 0; i < n_rot_ / 2; ++i) {
        const float angle = (float) pos * rope.freq[i];
        const float c = std::cos(angle), s = inverse ? -std::sin(angle) : std::sin(angle);
        const float a = p[2 * i], b = p[2 * i + 1];
        p[2 * i] = a * c - b * s;
        p[2 * i + 1] = b * c + a * s;
    }
}

bool Dsv4Forward::open(ModelReader& rd, const ModelMeta& meta, int32_t backend) {
    gpu_split::use_main();
    const std::string kp = meta.arch + ".";
    n_vocab_ = meta.n_vocab;
    n_expert_ = meta.n_experts;
    const uint32_t n_layers = meta.n_layers;
    uint32_t n_shared = 1, hash_layers = 0, gating = 4, norm_flag = 0, n_head_kv = 1;
    float base = 10000.0f, base_compressed = 10000.0f;
    rd.meta_u32(kp + "embedding_length", n_embd_);
    rd.meta_u32(kp + "context_length", n_ctx_train_);
    rd.meta_u32(kp + "attention.head_count", n_head_);
    rd.meta_u32(kp + "attention.head_count_kv", n_head_kv);
    rd.meta_u32(kp + "attention.key_length", head_dim_);
    rd.meta_u32(kp + "attention.q_lora_rank", q_rank_);
    rd.meta_u32(kp + "attention.sliding_window", window_);
    rd.meta_u32(kp + "attention.output_group_count", groups_);
    rd.meta_u32(kp + "attention.output_lora_rank", out_rank_);
    rd.meta_u32(kp + "attention.indexer.head_count", idx_heads_);
    rd.meta_u32(kp + "attention.indexer.key_length", idx_dim_);
    rd.meta_u32(kp + "attention.indexer.top_k", top_k_);
    rd.meta_f32(kp + "attention.layer_norm_rms_epsilon", eps_);
    rd.meta_u32(kp + "rope.dimension_count", n_rot_);
    rd.meta_f32(kp + "rope.freq_base", base);
    base_compressed = base;
    rd.meta_f32(kp + "attention.compress_rope_freq_base", base_compressed);
    rd.meta_u32(kp + "expert_used_count", n_used_);
    rd.meta_u32(kp + "expert_shared_count", n_shared);
    rd.meta_u32(kp + "expert_gating_func", gating);
    rd.meta_u32(kp + "expert_weights_norm", norm_flag);
    rd.meta_f32(kp + "expert_weights_scale", weight_scale_);
    rd.meta_f32(kp + "swiglu_clamp_exp", clamp_exp_);
    clamp_shexp_ = clamp_exp_;
    rd.meta_f32(kp + "swiglu_clamp_shexp", clamp_shexp_);
    rd.meta_u32(kp + "hyper_connection.count", n_hc_);
    rd.meta_u32(kp + "hyper_connection.sinkhorn_iterations", sinkhorn_);
    rd.meta_f32(kp + "hyper_connection.epsilon", hc_eps_);
    rd.meta_u32(kp + "hash_layer_count", hash_layers);
    weight_norm_ = norm_flag != 0;

    std::vector<uint32_t> per_layer_ff;
    if (!rd.meta_u32(kp + "expert_feed_forward_length", n_ff_expert_) &&
        rd.meta_u32_array(kp + "expert_feed_forward_length", per_layer_ff) && !per_layer_ff.empty()) {
        n_ff_expert_ = per_layer_ff[0];
        for (uint32_t v : per_layer_ff)
            if (v != n_ff_expert_) { fail_ = "deepseek4: experts of different widths are not supported"; return false; }
    }
    std::vector<uint32_t> ratios;
    if (!rd.meta_u32_array(kp + "attention.compress_ratios", ratios) || ratios.size() < n_layers) {
        fail_ = "deepseek4: missing compression ratios";
        return false;
    }
    n_ff_shared_ = n_ff_expert_ * n_shared;

    if (n_vocab_ == 0 || n_layers == 0 || n_embd_ == 0 || n_head_ == 0 || head_dim_ == 0 || q_rank_ == 0 ||
        window_ == 0 || groups_ == 0 || n_head_ % groups_ != 0 || out_rank_ == 0 || n_rot_ == 0 ||
        n_rot_ % 2 != 0 || n_rot_ > head_dim_ || n_expert_ == 0 || n_used_ == 0 || n_used_ > n_expert_ ||
        n_ff_expert_ == 0 || n_shared == 0 || n_hc_ == 0 || n_head_kv != 1 || gating != 4) {
        fail_ = "deepseek4: missing or unsupported metadata";
        return false;
    }

    // Rotary scaling applies to the compressed layers only.
    std::string scaling;
    float factor = 0.0f, ext_factor = -1.0f, beta_fast = 32.0f, beta_slow = 1.0f;
    uint32_t ctx_orig = n_ctx_train_;
    rd.meta_str(kp + "rope.scaling.type", scaling);
    rd.meta_f32(kp + "rope.scaling.factor", factor);
    rd.meta_f32(kp + "rope.scaling.yarn_ext_factor", ext_factor);
    rd.meta_f32(kp + "rope.scaling.yarn_beta_fast", beta_fast);
    rd.meta_f32(kp + "rope.scaling.yarn_beta_slow", beta_slow);
    rd.meta_u32(kp + "rope.scaling.original_context_length", ctx_orig);
    if (ext_factor < 0.0f) ext_factor = scaling == "yarn" ? 1.0f : 0.0f;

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
    const uint32_t streams = n_hc_ * n_embd_;
    auto hyper = [&](const std::string& p, HyperConnection& h) {
        const uint32_t outputs = (2 + n_hc_) * n_hc_;
        return matrix(p + "_fn.weight", outputs, streams, h.fn) && vec(p + "_base.weight", outputs, h.base) &&
               vec(p + "_scale.weight", 3, h.scale);
    };
    auto compressor = [&](const std::string& p, uint32_t width, uint32_t dim, uint32_t ratio, Compressor& c) {
        return matrix(p + "_kv.weight", width, n_embd_, c.kv) && matrix(p + "_gate.weight", width, n_embd_, c.gate) &&
               vec(p + "_ape.weight", (size_t) width * ratio, c.ape) && vec(p + "_norm.weight", dim, c.norm);
    };

    if (!matrix("token_embd.weight", n_vocab_, n_embd_, embd_) ||
        !matrix("output.weight", n_vocab_, n_embd_, head_) ||
        !vec("output_norm.weight", n_embd_, out_norm_) ||
        !matrix("output_hc_fn.weight", n_hc_, streams, out_hc_.fn) ||
        !vec("output_hc_base.weight", n_hc_, out_hc_.base) ||
        !vec("output_hc_scale.weight", 1, out_hc_.scale)) return false;

    const uint32_t group_in = n_head_ / groups_ * head_dim_;
    layers_.assign(n_layers, Layer{});
    for (uint32_t i = 0; i < n_layers; ++i) {
        gpu_split::use_layer(i, n_layers);
        Layer& l = layers_[i];
        char buf[32];
        std::snprintf(buf, sizeof(buf), "blk.%u.", i);
        const std::string p = buf;
        l.ratio = ratios[i];
        if (l.ratio != 0 && l.ratio != kIndexedRatio && l.ratio != 128) {
            fail_ = "deepseek4: unsupported compression ratio";
            return false;
        }
        if (!vec(p + "attn_norm.weight", n_embd_, l.attn_norm) ||
            !vec(p + "attn_sinks.weight", n_head_, l.sinks) ||
            !matrix(p + "attn_q_a.weight", q_rank_, n_embd_, l.q_a) ||
            !vec(p + "attn_q_a_norm.weight", q_rank_, l.q_a_norm) ||
            !matrix(p + "attn_q_b.weight", n_head_ * head_dim_, q_rank_, l.q_b) ||
            !matrix(p + "attn_kv.weight", head_dim_, n_embd_, l.kv) ||
            !vec(p + "attn_kv_a_norm.weight", head_dim_, l.kv_norm) ||
            !vec(p + "attn_output_a.weight", (size_t) groups_ * out_rank_ * group_in, l.output_a) ||
            !matrix(p + "attn_output_b.weight", n_embd_, groups_ * out_rank_, l.output_b) ||
            !hyper(p + "hc_attn", l.attn_hc) || !hyper(p + "hc_ffn", l.ffn_hc) ||
            !vec(p + "ffn_norm.weight", n_embd_, l.ffn_norm) ||
            !matrix(p + "ffn_gate_inp.weight", n_expert_, n_embd_, l.router) ||
            !matrix(p + "ffn_gate_shexp.weight", n_ff_shared_, n_embd_, l.shared_gate) ||
            !matrix(p + "ffn_up_shexp.weight", n_ff_shared_, n_embd_, l.shared_up) ||
            !matrix(p + "ffn_down_shexp.weight", n_embd_, n_ff_shared_, l.shared_down)) return false;
        if (l.ratio) {
            const uint32_t width = l.ratio == kIndexedRatio ? 2 * head_dim_ : head_dim_;
            if (!compressor(p + "attn_compressor", width, head_dim_, l.ratio, l.comp)) return false;
        }
        if (l.ratio == kIndexedRatio) {
            if (idx_heads_ == 0 || idx_dim_ < n_rot_ || top_k_ == 0) {
                fail_ = "deepseek4: missing index metadata";
                return false;
            }
            if (!compressor(p + "indexer_compressor", 2 * idx_dim_, idx_dim_, l.ratio, l.index) ||
                !matrix(p + "indexer.proj.weight", idx_heads_, n_embd_, l.index_proj) ||
                !matrix(p + "indexer.attn_q_b.weight", idx_heads_ * idx_dim_, q_rank_, l.index_q)) return false;
        }
        if (i < hash_layers) {
            std::vector<float> ids;
            if (!vec(p + "ffn_gate_tid2eid.weight", (size_t) n_vocab_ * n_used_, ids)) return false;
            l.hashed.resize(ids.size());
            for (size_t k = 0; k < ids.size(); ++k) {
                if (ids[k] < 0.0f || ids[k] >= (float) n_expert_) { fail_ = "deepseek4: expert id out of range"; return false; }
                l.hashed[k] = (uint32_t) ids[k];
            }
        } else if (!vec(p + "exp_probs_b.bias", n_expert_, l.bias)) {
            return false;
        }
    }
    std::vector<uint32_t> all(n_layers);
    std::iota(all.begin(), all.end(), 0u);
    tier_.set_clamp(clamp_exp_);
    if (!tier_.open(rd, all, n_embd_, n_ff_expert_, n_expert_, ExpertTier::vram_budget(), fail_)) return false;

    rope_plain_ = make_rotary(base, 1.0f, 0.0f, ctx_orig, beta_fast, beta_slow);
    rope_compressed_ = make_rotary(base_compressed, factor > 0.0f ? 1.0f / factor : 1.0f, ext_factor,
                                   ctx_orig, beta_fast, beta_slow);
    reset_cache();
    return true;
}

void Dsv4Forward::reset_cache() { truncate_cache(0); }

void Dsv4Forward::truncate_cache(size_t n) {
    for (Layer& l : layers_) {
        l.cache.resize(std::min(l.cache.size(), n * head_dim_));
        auto cut = [&](Compressor& c, size_t width, size_t dim) {
            c.state_kv.resize(std::min(c.state_kv.size(), n * width));
            c.score.resize(std::min(c.score.size(), n * width));
            c.entries.resize(l.ratio ? std::min(c.entries.size(), n / l.ratio * dim) : 0);
        };
        cut(l.comp, l.ratio == kIndexedRatio ? 2 * (size_t) head_dim_ : head_dim_, head_dim_);
        cut(l.index, 2 * (size_t) idx_dim_, idx_dim_);
    }
    n_past_ = std::min(n_past_, n);
}

uint64_t Dsv4Forward::kv_bytes() const {
    uint64_t floats = 0;
    for (const Layer& l : layers_)
        floats += l.cache.size() + l.comp.state_kv.size() + l.comp.score.size() + l.comp.entries.size() +
                  l.index.state_kv.size() + l.index.score.size() + l.index.entries.size();
    return floats * sizeof(float);
}

// From the streams: the sublayer input x, and what is needed to mix its output
// back (a gain per stream and a doubly stochastic matrix over the old streams).
void Dsv4Forward::mix_in(const HyperConnection& hc, const float* streams, size_t n, float* x, float* post,
                         float* comb) const {
    const size_t h = n_hc_, e = n_embd_, flat = h * e, outputs = (2 + h) * h;
    std::vector<float> normed(n * flat), m(n * outputs), sum(h);
    for (size_t t = 0; t < n; ++t) rms_norm(streams + t * flat, nullptr, normed.data() + t * flat, flat, eps_);
    mv_apply_batch(hc.fn, outputs, flat, normed.data(), n, m.data());
    for (size_t t = 0; t < n; ++t) {
        const float* mt = m.data() + t * outputs;
        float* xt = x + t * e;
        std::fill(xt, xt + e, 0.0f);
        for (size_t s = 0; s < h; ++s) {
            const float pre = sigmoid(mt[s] * hc.scale[0] + hc.base[s]) + hc_eps_;
            post[t * h + s] = 2.0f * sigmoid(mt[h + s] * hc.scale[1] + hc.base[h + s]);
            const float* in = streams + t * flat + s * e;
            for (size_t i = 0; i < e; ++i) xt[i] += pre * in[i];
        }
        float* c = comb + t * h * h; // [src][dst]
        for (size_t i = 0; i < h * h; ++i) c[i] = mt[2 * h + i] * hc.scale[2] + hc.base[2 * h + i];
        for (size_t src = 0; src < h; ++src) {
            float* row = c + src * h;
            const float top = *std::max_element(row, row + h);
            float total = 0.0f;
            for (size_t d = 0; d < h; ++d) total += row[d] = std::exp(row[d] - top);
            for (size_t d = 0; d < h; ++d) row[d] = row[d] / total + hc_eps_;
        }
        auto per_dst = [&] {
            for (size_t d = 0; d < h; ++d) {
                float total = hc_eps_;
                for (size_t src = 0; src < h; ++src) total += c[src * h + d];
                for (size_t src = 0; src < h; ++src) c[src * h + d] /= total;
            }
        };
        auto per_src = [&] {
            for (size_t src = 0; src < h; ++src) {
                float total = hc_eps_;
                for (size_t d = 0; d < h; ++d) total += c[src * h + d];
                for (size_t d = 0; d < h; ++d) c[src * h + d] /= total;
            }
        };
        per_dst();
        for (uint32_t it = 1; it < sinkhorn_; ++it) {
            per_src();
            per_dst();
        }
    }
}

// Block `block` of `ratio` positions as one entry: a softmax per channel over
// the positions; with overlap, the previous block's first halves join in.
void Dsv4Forward::compress(Compressor& c, uint32_t dim, uint32_t ratio, bool overlap, size_t block,
                           const Rotary& rope) {
    const size_t width = overlap ? 2 * (size_t) dim : dim;
    std::vector<float> out(dim), logit, value;
    const size_t first = overlap && block > 0 ? (block - 1) * ratio : block * ratio;
    const size_t last = (block + 1) * ratio;
    logit.resize(last - first);
    value.resize(last - first);
    for (size_t ch = 0; ch < dim; ++ch) {
        for (size_t p = first; p < last; ++p) {
            const size_t at = p * width + ch + (overlap && p >= block * ratio ? dim : 0);
            logit[p - first] = c.score[at];
            value[p - first] = c.state_kv[at];
        }
        const float top = *std::max_element(logit.begin(), logit.end());
        float total = 0.0f, acc = 0.0f;
        for (size_t i = 0; i < logit.size(); ++i) {
            const float w = std::exp(logit[i] - top);
            total += w;
            acc += w * value[i];
        }
        out[ch] = acc / total;
    }
    c.entries.resize((block + 1) * dim);
    float* dst = c.entries.data() + block * dim;
    rms_norm(out.data(), c.norm.data(), dst, dim, eps_);
    rotate(dst, dim, block * ratio, rope, false);
}

void Dsv4Forward::attention(Layer& l, const float* x, size_t n, float* y) {
    const size_t e = n_embd_, d = head_dim_, q_cols = (size_t) n_head_ * d;
    const Rotary& rope = l.ratio ? rope_compressed_ : rope_plain_;
    std::vector<float> qr(n * q_rank_), q(n * q_cols), kv(n * d), attended(n * q_cols);

    mv_apply_batch(l.q_a, q_rank_, e, x, n, qr.data());
    for (size_t t = 0; t < n; ++t) {
        float* row = qr.data() + t * q_rank_;
        rms_norm(row, l.q_a_norm.data(), row, q_rank_, eps_);
    }
    mv_apply_batch(l.q_b, q_cols, q_rank_, qr.data(), n, q.data());
    mv_apply_batch(l.kv, d, e, x, n, kv.data());
    for (size_t t = 0; t < n; ++t) {
        for (size_t h = 0; h < n_head_; ++h) {
            float* row = q.data() + t * q_cols + h * d;
            rms_norm(row, nullptr, row, d, eps_);
            rotate(row, d, n_past_ + t, rope, false);
        }
        float* row = kv.data() + t * d;
        rms_norm(row, l.kv_norm.data(), row, d, eps_);
        rotate(row, d, n_past_ + t, rope, false);
    }
    l.cache.insert(l.cache.end(), kv.begin(), kv.end());

    // Per-position states of the compressed blocks, then the blocks this read completed.
    auto extend = [&](Compressor& c, size_t width) {
        std::vector<float> state(n * width), score(n * width);
        mv_apply_batch(c.kv, width, e, x, n, state.data());
        mv_apply_batch(c.gate, width, e, x, n, score.data());
        for (size_t t = 0; t < n; ++t) {
            const float* ape = c.ape.data() + (n_past_ + t) % l.ratio * width;
            for (size_t i = 0; i < width; ++i) score[t * width + i] += ape[i];
        }
        c.state_kv.insert(c.state_kv.end(), state.begin(), state.end());
        c.score.insert(c.score.end(), score.begin(), score.end());
    };
    std::vector<float> iq, iw;
    const size_t i_cols = (size_t) idx_heads_ * idx_dim_;
    if (l.ratio) {
        const bool indexed = l.ratio == kIndexedRatio;
        extend(l.comp, indexed ? 2 * d : d);
        if (indexed) extend(l.index, 2 * (size_t) idx_dim_);
        for (size_t b = n_past_ / l.ratio; (b + 1) * l.ratio <= n_past_ + n; ++b) {
            compress(l.comp, head_dim_, l.ratio, indexed, b, rope);
            if (indexed) compress(l.index, idx_dim_, l.ratio, true, b, rope);
        }
        if (indexed) {
            iq.resize(n * i_cols);
            iw.resize(n * idx_heads_);
            mv_apply_batch(l.index_q, i_cols, q_rank_, qr.data(), n, iq.data());
            mv_apply_batch(l.index_proj, idx_heads_, e, x, n, iw.data());
            const float scale = 1.0f / std::sqrt((float) idx_dim_ * (float) idx_heads_);
            for (float& w : iw) w *= scale;
            for (size_t t = 0; t < n; ++t)
                for (size_t h = 0; h < idx_heads_; ++h)
                    rotate(iq.data() + t * i_cols + h * idx_dim_, idx_dim_, n_past_ + t, rope, false);
        }
    }

    const float q_scale = 1.0f / std::sqrt((float) d);
    ThreadPool::global().parallel_for_units(n, [&](size_t first, size_t last) {
        std::vector<const float*> seen;
        std::vector<float> weights, scores;
        std::vector<uint32_t> order;
        for (size_t t = first; t < last; ++t) {
            const size_t pos = n_past_ + t;
            seen.clear();
            for (size_t p = pos + 1 > window_ ? pos + 1 - window_ : 0; p <= pos; ++p)
                seen.push_back(l.cache.data() + p * d);
            const size_t blocks = l.ratio ? (pos + 1) / l.ratio : 0;
            if (l.ratio == kIndexedRatio && blocks > top_k_) {
                scores.assign(blocks, 0.0f);
                for (size_t b = 0; b < blocks; ++b)
                    for (size_t h = 0; h < idx_heads_; ++h) {
                        const float s = dot(iq.data() + t * i_cols + h * idx_dim_,
                                            l.index.entries.data() + b * idx_dim_, idx_dim_);
                        if (s > 0.0f) scores[b] += s * iw[t * idx_heads_ + h];
                    }
                order.resize(blocks);
                std::iota(order.begin(), order.end(), 0u);
                std::partial_sort(order.begin(), order.begin() + top_k_, order.end(), [&](uint32_t a, uint32_t b) {
                    return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
                });
                for (size_t k = 0; k < top_k_; ++k) seen.push_back(l.comp.entries.data() + order[k] * d);
            } else {
                for (size_t b = 0; b < blocks; ++b) seen.push_back(l.comp.entries.data() + b * d);
            }

            weights.resize(seen.size());
            for (size_t h = 0; h < n_head_; ++h) {
                const float* qh = q.data() + t * q_cols + h * d;
                float top = l.sinks[h];
                for (size_t p = 0; p < seen.size(); ++p) {
                    weights[p] = dot(qh, seen[p], d) * q_scale;
                    top = std::max(top, weights[p]);
                }
                // The sink takes its share of the probability and adds nothing.
                float total = std::exp(l.sinks[h] - top);
                for (size_t p = 0; p < seen.size(); ++p) total += weights[p] = std::exp(weights[p] - top);
                float* out = attended.data() + t * q_cols + h * d;
                std::fill(out, out + d, 0.0f);
                for (size_t p = 0; p < seen.size(); ++p) {
                    const float w = weights[p] / total;
                    for (size_t i = 0; i < d; ++i) out[i] += w * seen[p][i];
                }
                rotate(out, d, pos, rope, true);
            }
        }
    });

    // Low-rank output: one projection per group of heads, then a shared one.
    const size_t group_in = n_head_ / groups_ * d, mid = (size_t) groups_ * out_rank_;
    std::vector<float> low(n * mid);
    ThreadPool::global().parallel_for_units(n * mid, [&](size_t first, size_t last) {
        for (size_t u = first; u < last; ++u) {
            const size_t t = u / mid, r = u % mid, g = r / out_rank_;
            low[u] = dot(l.output_a.data() + r * group_in, attended.data() + t * q_cols + g * group_in, group_in);
        }
    });
    mv_apply_batch(l.output_b, e, mid, low.data(), n, y);
}

// Router over every expert: sqrt(softplus) scores, chosen with a per-expert
// bias (or taken from the token's table), plus the shared expert.
void Dsv4Forward::feed_forward(uint32_t layer, const int32_t* ids, const float* x, size_t n, float* y) {
    Layer& l = layers_[layer];
    std::vector<float> gate(n * n_ff_shared_), up(n * n_ff_shared_);
    mv_apply_batch(l.shared_gate, n_ff_shared_, n_embd_, x, n, gate.data());
    mv_apply_batch(l.shared_up, n_ff_shared_, n_embd_, x, n, up.data());
    for (size_t i = 0; i < gate.size(); ++i) {
        float g = gate[i], u = up[i];
        if (clamp_shexp_ > 1e-6f) {
            g = std::min(g, clamp_shexp_);
            u = std::max(-clamp_shexp_, std::min(u, clamp_shexp_));
        }
        up[i] = u * (g * sigmoid(g));
    }
    mv_apply_batch(l.shared_down, n_embd_, n_ff_shared_, up.data(), n, y);

    std::vector<float> logits(n * n_expert_), weights(n * n_used_), probs(n_expert_), sel(n_expert_);
    std::vector<uint32_t> chosen(n * n_used_), order(n_expert_);
    mv_apply_batch(l.router, n_expert_, n_embd_, x, n, logits.data());
    for (size_t t = 0; t < n; ++t) {
        for (size_t i = 0; i < n_expert_; ++i) probs[i] = std::sqrt(softplus(logits[t * n_expert_ + i]));
        uint32_t* pick = chosen.data() + t * n_used_;
        if (!l.hashed.empty()) {
            std::copy_n(l.hashed.data() + (size_t) ids[t] * n_used_, n_used_, pick);
        } else {
            for (size_t i = 0; i < n_expert_; ++i) sel[i] = probs[i] + l.bias[i];
            std::iota(order.begin(), order.end(), 0u);
            std::partial_sort(order.begin(), order.begin() + n_used_, order.end(), [&](uint32_t a, uint32_t b) {
                return sel[a] != sel[b] ? sel[a] > sel[b] : a < b;
            });
            std::copy_n(order.begin(), n_used_, pick);
        }
        float total = 0.0f;
        for (size_t j = 0; j < n_used_; ++j) total += weights[t * n_used_ + j] = probs[pick[j]];
        for (size_t j = 0; j < n_used_; ++j) {
            float& w = weights[t * n_used_ + j];
            if (weight_norm_) w /= std::max(total, 6.103515625e-5f);
            if (weight_scale_ != 0.0f) w *= weight_scale_;
        }
    }
    tier_.run(layer, x, n, n_used_, chosen.data(), weights.data(), y);
}

void Dsv4Forward::block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits) {
    const size_t e = n_embd_, h = n_hc_, flat = h * e;
    std::vector<float> streams(n * flat), next(n * flat), x(n * e), y(n * e), post(n * h), comb(n * h * h);
    for (size_t t = 0; t < n; ++t) {
        float* row = streams.data() + t * flat;
        mv_row(embd_, n_embd_, (uint32_t) ids[t], row);
        for (size_t s = 1; s < h; ++s) std::copy_n(row, e, row + s * e);
    }
    auto mix_out = [&] {
        for (size_t t = 0; t < n; ++t)
            for (size_t dst = 0; dst < h; ++dst) {
                float* out = next.data() + t * flat + dst * e;
                for (size_t i = 0; i < e; ++i) out[i] = post[t * h + dst] * y[t * e + i];
                for (size_t src = 0; src < h; ++src) {
                    const float c = comb[t * h * h + src * h + dst];
                    const float* in = streams.data() + t * flat + src * e;
                    for (size_t i = 0; i < e; ++i) out[i] += c * in[i];
                }
            }
        streams.swap(next);
    };
    for (uint32_t i = 0; i < layers_.size(); ++i) {
        Layer& l = layers_[i];
        mix_in(l.attn_hc, streams.data(), n, x.data(), post.data(), comb.data());
        for (size_t t = 0; t < n; ++t) rms_norm(x.data() + t * e, l.attn_norm.data(), x.data() + t * e, e, eps_);
        attention(l, x.data(), n, y.data());
        mix_out();
        mix_in(l.ffn_hc, streams.data(), n, x.data(), post.data(), comb.data());
        for (size_t t = 0; t < n; ++t) rms_norm(x.data() + t * e, l.ffn_norm.data(), x.data() + t * e, e, eps_);
        feed_forward(i, ids, x.data(), n, y.data());
        mix_out();
    }
    n_past_ += n;
    tier_.step_done();

    // The head mixes the streams back into one.
    const size_t first = all ? 0 : n - 1, count = n - first;
    std::vector<float> normed(count * flat), m(count * h), top(count * e, 0.0f);
    for (size_t t = 0; t < count; ++t)
        rms_norm(streams.data() + (first + t) * flat, nullptr, normed.data() + t * flat, flat, eps_);
    mv_apply_batch(out_hc_.fn, h, flat, normed.data(), count, m.data());
    for (size_t t = 0; t < count; ++t) {
        float* out = top.data() + t * e;
        for (size_t s = 0; s < h; ++s) {
            const float pre = sigmoid(m[t * h + s] * out_hc_.scale[0] + out_hc_.base[s]) + hc_eps_;
            const float* in = streams.data() + (first + t) * flat + s * e;
            for (size_t i = 0; i < e; ++i) out[i] += pre * in[i];
        }
        rms_norm(out, out_norm_.data(), out, e, eps_);
    }
    logits.resize(count * n_vocab_);
    mv_apply_batch(head_, n_vocab_, e, top.data(), count, logits.data());
}

bool Dsv4Forward::step(ModelReader& rd, const int32_t* tokens, size_t n_tokens,
                       std::vector<float>& last_logits, std::vector<float>* all_logits) {
    (void) rd; // every weight is resident after open()
    constexpr size_t kBlock = 64;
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
        const size_t n = std::min(kBlock, n_tokens - done);
        block(tokens + done, n, all_logits != nullptr, logits);
        done += n;
        if (all_logits) all_logits->insert(all_logits->end(), logits.begin(), logits.end());
        if (n_tokens > 1 && hooks_ && hooks_->progress) hooks_->progress(done, n_tokens, hooks_->user);
    }
    last_logits.assign(logits.end() - (ptrdiff_t) n_vocab_, logits.end());
    return true;
}

}
