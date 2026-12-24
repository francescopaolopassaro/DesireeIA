// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_DSV4_FORWARD_H
#define DESIREEIA_DSV4_FORWARD_H

#include "core/forward_iface.h"
#include "dense_forward.h"
#include "expert_tier.h"
#include <cstdint>
#include <vector>

namespace desireeia {

// DeepSeek V4 ("deepseek4"): four residual streams mixed around every
// sublayer by small learned matrices, multi-query attention with sinks over a
// sliding window of raw positions plus compressed blocks (4 positions each,
// chosen by a lightweight index, or 128 positions each), and a mixture FFN
// with a clamped gate and a shared expert.
class Dsv4Forward : public IForwardEngine {
public:
    bool open(ModelReader& rd, const ModelMeta& meta, int32_t backend);
    void reset_cache() override;
    bool step(ModelReader& rd, const int32_t* tokens, size_t n_tokens,
              std::vector<float>& last_logits, std::vector<float>* all_logits = nullptr) override;
    uint64_t kv_bytes() const override;
    bool weight_cache_enabled() const override { return true; }
    uint32_t trained_context_length() const override { return n_ctx_train_; }
    const std::string& last_fail() const override { return fail_; }
    void set_hooks(const StepHooks* hooks) override { hooks_ = hooks; }
    bool was_cancelled() const override { return cancelled_; }

    // Session reuse: every state is kept per position or per block, so any
    // prefix of what was read can be restored exactly.
    size_t cache_len() const { return n_past_; }
    size_t usable_prefix(size_t n) const { return n < n_past_ ? n : n_past_; }
    void truncate_cache(size_t n);

private:
    struct HyperConnection {
        MatVec fn;
        std::vector<float> base, scale;
    };
    // Per-position projections of a compressed block and the entries built so far.
    struct Compressor {
        MatVec kv, gate;
        std::vector<float> ape, norm;
        std::vector<float> state_kv, score; // [positions, width]
        std::vector<float> entries;         // [blocks, dim]
    };
    struct Layer {
        uint32_t ratio = 0;
        HyperConnection attn_hc, ffn_hc;
        std::vector<float> attn_norm, sinks, q_a_norm, kv_norm, ffn_norm, bias;
        MatVec q_a, q_b, kv, output_b;
        std::vector<float> output_a; // [groups * rank, group inputs]
        Compressor comp, index;
        MatVec index_proj, index_q;
        MatVec router, shared_gate, shared_up, shared_down;
        std::vector<uint32_t> hashed; // [vocab, experts used]
        std::vector<float> cache;     // [positions, head_dim], key and value at once
    };
    // Angle step per position of each rotated pair.
    struct Rotary { std::vector<float> freq; };

    void block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits);
    void mix_in(const HyperConnection& hc, const float* streams, size_t n, float* x, float* post, float* comb) const;
    void attention(Layer& l, const float* x, size_t n, float* y);
    void feed_forward(uint32_t layer, const int32_t* ids, const float* x, size_t n, float* y);
    void compress(Compressor& c, uint32_t dim, uint32_t ratio, bool overlap, size_t block, const Rotary& rope);
    void rotate(float* head, uint32_t dim, size_t pos, const Rotary& rope, bool inverse) const;
    Rotary make_rotary(float base, float freq_scale, float ext_factor, uint32_t ctx_orig,
                       float beta_fast, float beta_slow) const;

    uint32_t n_vocab_ = 0, n_embd_ = 0, n_head_ = 0, head_dim_ = 0, n_rot_ = 0, n_ctx_train_ = 0;
    uint32_t q_rank_ = 0, window_ = 0, groups_ = 0, out_rank_ = 0;
    uint32_t idx_heads_ = 0, idx_dim_ = 0, top_k_ = 0;
    uint32_t n_hc_ = 0, sinkhorn_ = 0;
    uint32_t n_expert_ = 0, n_used_ = 0, n_ff_expert_ = 0, n_ff_shared_ = 0;
    float eps_ = 1e-6f, hc_eps_ = 1e-6f, clamp_exp_ = 0.0f, clamp_shexp_ = 0.0f, weight_scale_ = 0.0f;
    bool weight_norm_ = false;
    Rotary rope_plain_, rope_compressed_;
    ExpertTier tier_;
    size_t n_past_ = 0;
    MatVec embd_, head_;
    std::vector<float> out_norm_;
    HyperConnection out_hc_;
    std::vector<Layer> layers_;
    std::string fail_;
    const StepHooks* hooks_ = nullptr;
    bool cancelled_ = false;
};

}

#endif
