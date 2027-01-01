// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_HYBRID_FORWARD_H
#define DESIREEIA_HYBRID_FORWARD_H

#include "core/forward_iface.h"
#include "dense_forward.h"
#include "expert_tier.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace desireeia {

// Qwen3.5 dense ("qwen35"): most layers are linear attention (a gated delta
// net: a short causal convolution, then a per-head matrix state updated by
// every token), one in `full_attention_interval` is ordinary attention with a
// joint query+gate projection, rotary positions on part of the head and a
// per-channel sigmoid gate on the output. Every layer then has a SiLU gated
// FFN. Text only: the multi-axis rotary positions reduce to plain ones when
// there is no image.
//
// The Qwen4 layout ("qwen4exp") is the same pair of layers with: several
// residual streams joined by low-rank hyper-connections in place of the two
// norms, a sigmoid output gate on the linear attention, attention that reads
// only the best-scoring blocks of positions plus the unfinished tail, and in
// one layer an embedding hashed from the last few tokens.
class HybridForward : public IForwardEngine {
public:
    ~HybridForward() override;
    bool open(ModelReader& rd, const ModelMeta& meta, int32_t backend);
    void reset_cache() override;
    bool step(ModelReader& rd, const int32_t* tokens, size_t n_tokens,
              std::vector<float>& last_logits, std::vector<float>* all_logits = nullptr) override;
    int step_candidates(ModelReader& rd, const int32_t* tokens, size_t n_tokens, uint32_t kk, std::vector<int32_t>& ids,
                        std::vector<float>& vals, std::vector<float>& logits) override;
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
    // Guessed tokens. guess() reads them all and gives the `wanted` largest logits of each in `best`, or all of them in
    // `all_logits` (`best` is then empty): always for wanted = 0, and when the largest are too many.
    // keep() takes back those after position n, which is
    // past the first of them. Only on the device; at most max_guess() tokens, 0 when not available.
    size_t max_guess() const;
    bool guess(ModelReader& rd, const int32_t* tokens, size_t n, uint32_t wanted, std::vector<HyBest>& best, std::vector<float>& all_logits);
    bool keep(size_t n);
    // Some models carry a block that guesses the tokens after the next. draft() asks it for up to `most` tokens after `last`,
    // which is not in the cache yet, and stops where the block is not sure. Only worth something when guess() then checks them.
    bool can_draft() const { return dev_ && drafter_; }
    size_t draft(int32_t last, size_t most, std::vector<int32_t>& out);

private:
    bool guessing_ = false;
    size_t guess_from_ = 0;
    uint32_t guess_wanted_ = 0;
    std::vector<HyBest>* guess_best_ = nullptr;
    // One hyper-connection: the streams are normed, a low-rank gate selects
    // what the sublayer reads and `inject` how much of its output each gets back.
    struct Mix {
        std::vector<float> norm; // [streams, n_embd]
        MatVec down, up, inject; // with `joined`, down holds the inject rows too
        bool joined = false;
    };
    // The n-gram embedding of one layer.
    struct Ngram {
        MatVec key, value;
        std::vector<float> norm_key, norm_query, norm_conv, conv;
        std::vector<float> history; // [(kernel-1) * dilation, streams * n_embd], oldest first
    };
    struct Layer {
        Mix attn_mix, ffn_mix;
        std::unique_ptr<Ngram> ngram;
        // selective attention
        MatVec index_q, index_k;
        std::vector<float> index_q_norm, index_k_norm;
        std::vector<float> index_raw, index_pooled; // [positions, dim], [blocks, dim]
        // tensors the converter may join
        MatVec qkv_gate, beta_alpha;
        bool joined_qkv = false, joined_beta = false;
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

    struct Drafter {
        Layer layer;
        MatVec join;                                    // [n_embd, 2 * n_embd]: the token that follows, then a stream
        std::vector<float> token_norm, stream_norm;
        Mix head;
    };
    std::unique_ptr<Drafter> drafter_;

    static constexpr size_t kCheckpoints = 4;
    struct Checkpoint {
        size_t pos = 0;
        std::vector<std::vector<float>> conv_state, state, ngram; // one entry per layer
        size_t slot = 0;                                          // or the device copy holding them
    };

    void linear_attention(Layer& l, const float* x, size_t n, float* y);
    void full_attention(Layer& l, const float* x, size_t n, float* y);
    void block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits);
    void save_checkpoint();
    size_t free_slot();
    void open_device();
    void close_device();
    bool open_qwen4(ModelReader& rd, const ModelMeta& meta);
    void feed_forward(Layer& l, const float* normed, size_t n, float* y);
    std::vector<uint32_t> ngram_picks(size_t n) const;   // the rows of the table that the next n tokens need
    std::vector<float> ngram_rows(size_t n);
    void stream_block(const int32_t* ids, size_t n, bool all, std::vector<float>& logits);
    void mix(const Mix& m, const float* streams, size_t n, float* x, float* share);
    void ngram_add(Layer& l, const float* embedded, size_t n, float* streams);
    void head_logits(const float* top, size_t rows, std::vector<float>& logits);
    void experts(uint32_t layer, const float* x, size_t n, float* y);

    uint32_t n_vocab_ = 0, n_embd_ = 0, n_ff_ = 0, n_ctx_train_ = 0;
    uint32_t n_head_ = 0, n_head_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    uint32_t conv_kernel_ = 0, state_size_ = 0, k_heads_ = 0, v_heads_ = 0, inner_ = 0;
    float eps_ = 1e-6f, rope_base_ = 10000.0f;
    uint32_t n_expert_ = 0, n_used_ = 0, n_ff_expert_ = 0;
    ExpertTier tier_;
    size_t n_past_ = 0;
    // Qwen4 only; streams_ == 0 otherwise.
    uint32_t streams_ = 0, mix_rank_ = 0;
    uint32_t pool_ = 0, idx_heads_ = 0, idx_dim_ = 0, top_k_ = 0;
    uint32_t ngram_ = 0, heads_per_ngram_ = 0, ngram_kernel_ = 0, ngram_dim_ = 0, ngram_eos_ = 0;
    std::vector<uint64_t> multipliers_, head_offsets_, head_sizes_;
    RowTable ngram_table_;
    uint32_t ngram_rows_ = 0;
    std::vector<int32_t> tokens_;
    Mix head_mix_;
    float weight_scale_ = 0.0f;
    MatVec embd_, head_;       // embd_ stays empty when the head is a matrix of its own: rows come from embd_rows_
    RowTable embd_rows_;
    void embed(uint32_t token, float* out) const;
    std::vector<float> out_norm_;
    std::vector<Layer> layers_;
    std::vector<Checkpoint> checkpoints_; // ascending positions
    struct HyDev* dev_ = nullptr;         // set: every layer runs on the device, which then owns all the state
    bool on_cuda_ = false;
    std::string fail_;
    const StepHooks* hooks_ = nullptr;
    bool cancelled_ = false;
};

}

#endif
