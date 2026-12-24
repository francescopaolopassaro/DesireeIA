// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_HYBRID_FORWARD_H
#define DESIREEIA_HYBRID_FORWARD_H

#include "core/forward_iface.h"
#include "dense_forward.h"
#include "expert_tier.h"
#include <cstdint>
#include <vector>

namespace desireeia {

// Qwen3.5 dense ("qwen35"): most layers are linear attention (a gated delta
// net: a short causal convolution, then a per-head matrix state updated by
// every token), one in `full_attention_interval` is ordinary attention with a
// joint query+gate projection, rotary positions on part of the head and a
// per-channel sigmoid gate on the output. Every layer then has a SiLU gated
// FFN. Text only: the multi-axis rotary positions reduce to plain ones when
// there is no image.
class HybridForward : public IForwardEngine {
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

    // Session reuse. The recurrent state cannot be rewound token by token, so it
    // is copied at the end of every prompt read and a little before it.
    size_t cache_len() const { return n_past_; }
    size_t usable_prefix(size_t n) const;
    void truncate_cache(size_t n);

private:
    struct Layer {
        bool recurrent = false;
        std::vector<float> attn_norm, ffn_norm;
        MatVec ffn_gate, ffn_up, ffn_down, out; // with experts, the ffn_* are the shared one
        MatVec router, shared_gate;
        // linear attention
        MatVec qkv, z, beta, alpha;
        std::vector<float> conv, dt, a, ssm_norm;
        std::vector<float> conv_state; // [channels, kernel-1], oldest first
        std::vector<float> state;      // [heads, state_size, state_size]
        // full attention
        MatVec q, k, v;
        std::vector<float> q_norm, k_norm;
        std::vector<float> key_cache, value_cache; // [positions, kv_heads * head_dim]
    };

    struct Checkpoint {
        size_t pos = 0;
        std::vector<std::vector<float>> conv_state, state; // one entry per layer
    };

    void linear_attention(Layer& l, const float* x, size_t n, float* y);
    void full_attention(Layer& l, const float* x, size_t n, float* y);
    void block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits);
    void save_checkpoint();
    void experts(uint32_t layer, const float* x, size_t n, float* y);

    uint32_t n_vocab_ = 0, n_embd_ = 0, n_ff_ = 0, n_ctx_train_ = 0;
    uint32_t n_head_ = 0, n_head_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    uint32_t conv_kernel_ = 0, state_size_ = 0, k_heads_ = 0, v_heads_ = 0, inner_ = 0;
    float eps_ = 1e-6f, rope_base_ = 10000.0f;
    uint32_t n_expert_ = 0, n_used_ = 0, n_ff_expert_ = 0;
    ExpertTier tier_;
    size_t n_past_ = 0;
    MatVec embd_, head_;
    std::vector<float> out_norm_;
    std::vector<Layer> layers_;
    std::vector<Checkpoint> checkpoints_; // ascending positions
    std::string fail_;
    const StepHooks* hooks_ = nullptr;
    bool cancelled_ = false;
};

}

#endif
