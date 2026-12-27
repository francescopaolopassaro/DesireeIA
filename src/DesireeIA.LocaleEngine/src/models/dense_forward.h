// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_DENSE_FORWARD_H
#define DESIREEIA_DENSE_FORWARD_H

#include "core/engine.h"
#include "core/arch_tags.h"
#include "core/forward_iface.h"
#include "prerouter.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <functional>
#include <vector>

namespace desireeia {

struct DenseConfig {
    uint32_t n_vocab = 0;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_rot = 0;
    uint32_t n_ff = 0;
    float rms_eps = 1e-6f;
    // LayerNorm epsilon (DenseQuirks::layer_norm), a separate metadata key
    // from rms_eps above: RMSNorm architectures never write this key, so
    // the default here never affects them.
    float norm_eps = 1e-5f;
    float rope_theta = 10000.0f;

    // Per-layer RoPE (gemma3 and similar sliding-window architectures).
    // gemma3 alternates "local" (sliding-window) and "global" layers with
    // a DIFFERENT RoPE base frequency. The pattern is `is_swa[il] = (il %
    // swa_pattern < swa_pattern-1)`, i.e. with swa_pattern=6: layers 0-4
    // are local, layer 5 is global, and so on. Local layers use
    // rope_theta_swa (default 10000, "rope.freq_base_swa" key if present)
    // and freq_scale 1.0; global layers use rope_theta ("rope.freq_base"
    // key) and freq_scale = 1/"rope.scaling.factor". Using a single theta
    // for every layer, as an earlier version of this code did, got 5 out
    // of 6 layers wrong and produced completely degenerate output.
    // swa_pattern == 0 disables all of this (the classic single-theta
    // behavior, correct for architectures without sliding-window attention).
    uint32_t swa_pattern = 0;
    uint32_t n_swa = 0;              // local window width (0 = no masking)
    float rope_theta_swa = 10000.0f;
    float rope_freq_scale = 1.0f;      // global layers
    float rope_freq_scale_swa = 1.0f;  // local layers

    // Explicit per-layer sliding-window flags, one entry per layer. Some
    // architectures don't repeat a fixed period at all and declare the
    // layout outright; when this is non-empty it REPLACES the period
    // formula below, which would otherwise get an arbitrary layout wrong
    // on most layers.
    std::vector<uint8_t> swa_mask;

    // Number of rotated dimensions on sliding-window layers, when it
    // differs from n_rot (which keeps its usual meaning: the count declared
    // by `rope.dimension_count`, used by every non-sliding-window layer).
    // 0 means the two are the same, which is the case for every
    // architecture that doesn't split them — so the default changes
    // nothing. Note this is independent of head_dim: a layer can rotate
    // only a PREFIX of each head and leave the rest untouched.
    uint32_t n_rot_swa = 0;

    bool layer_is_swa(uint32_t il) const {
        if (!swa_mask.empty()) {
            return il < swa_mask.size() && swa_mask[il] != 0;
        }
        return swa_pattern != 0 && (il % swa_pattern) < (swa_pattern - 1);
    }
    uint32_t layer_n_rot(uint32_t il) const {
        return (n_rot_swa != 0 && layer_is_swa(il)) ? n_rot_swa : n_rot;
    }
    float layer_rope_theta(uint32_t il) const {
        return layer_is_swa(il) ? rope_theta_swa : rope_theta;
    }
    float layer_rope_scale(uint32_t il) const {
        return layer_is_swa(il) ? rope_freq_scale_swa : rope_freq_scale;
    }

    // YaRN (extended-context RoPE, used by DeepSeek2 and its siblings).
    // With rope_ext_factor == 0 (the default) the YaRN branch is
    // completely disabled and the formula collapses exactly onto the
    // classic one already used by every other architecture (theta =
    // freq_scale*pos*base^-2j/n, mscale = rope_attn_factor multiplied
    // onto cos/sin) — zero regression risk for models that don't set
    // these fields.
    float rope_ext_factor = 0.0f;
    float rope_attn_factor = 1.0f;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;
    uint32_t n_ctx_orig_yarn = 0; // the model's trained context length ("context_length" key)

    // dims[0]/dims[1]: the range (in dimension-pair index, not raw
    // dimensions) over which the YaRN ramp transitions from interpolation
    // to extrapolation.
    void layer_rope_corr_dims(uint32_t il, float& lo, float& hi) const {
        if (rope_ext_factor == 0.0f || n_ctx_orig_yarn == 0) { lo = 0.0f; hi = 0.0f; return; }
        const float base = layer_rope_theta(il);
        auto corr_dim = [&](float n_rot_beta) {
            return (float) n_rot * logf((float) n_ctx_orig_yarn / (n_rot_beta * 2.0f * 3.14159265358979323846f)) / (2.0f * logf(base));
        };
        float start = floorf(corr_dim(rope_beta_fast));
        float end = ceilf(corr_dim(rope_beta_slow));
        lo = std::max(0.0f, start);
        hi = std::min((float) n_rot - 1.0f, end);
    }

    // desireeia_backend* from the plan (DESIREEIA_BACKEND_CPU=1/CUDA=2/...),
    // set by DenseForward::open(). Used only to route quantized kernels to
    // the CUDA backend when available (see matvec/matvec_batch in
    // dense_forward.cpp and docs/CUDAPiano.md); 0/CPU by default, path
    // unchanged when it's not CUDA or the DESIREEIA_CUDA_ENABLED build
    // flag is absent.
    int32_t backend = 0;

    // MoE (n_expert==0 -> classic dense layer, wff_*; n_expert>0 -> router
    // + ExpertStore, wff_* unused). See models/moe_route.h.
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_expert = 0; // can differ from n_ff (expert_feed_forward_length)
    bool moe_norm_w = true;   // false for a couple of architectures that skip renormalization
    float moe_w_scale = 1.0f;
    // "Dense-lead" layers (DeepSeek2 and siblings): the first
    // n_layer_dense_lead layers use the classic gated FFN even though
    // n_expert>0 globally (the MoE router only kicks in from that layer
    // onward).
    uint32_t n_layer_dense_lead = 0;
    // Shared expert (DeepSeek2 and siblings): besides the n_expert_used
    // routed experts, EVERY token also passes through a fixed gated FFN
    // block of width n_ff_expert*n_expert_shared, whose output gets ADDED
    // (not averaged) to the routed MoE output.
    uint32_t n_expert_shared = 0;
    bool moe_sigmoid_gate = false; // true for the sigmoid-gated MoE variant
    bool moe_has_sel_bias = false; // blk.N.exp_probs_b.bias present

    // MLA (DeepSeek2 and siblings): compressed-rank attention. See the
    // extended note on DenseQuirks::mla in arch_tags.h for the formula
    // derivation.
    uint32_t q_lora_rank = 0;  // 0 -> "lite" variant, Q projected directly (wq)
    uint32_t kv_lora_rank = 0;
    uint32_t n_embd_head_qk_rope = 0; // == n_rot
    uint32_t n_embd_head_qk_nope = 0; // n_embd_head_k_mla - n_embd_head_qk_rope
    uint32_t n_embd_head_v_mla = 0;
    float rope_yarn_log_mul = 0.0f; // extra mscale correction, MLA-only

    // Final scale applied to the logits before returning them (cohere2
    // and other architectures with a logit-scale metadata key). 0.0f
    // (default) means no scaling, since a real scale of 0 would zero out
    // the logits and never makes sense in practice — a safe sentinel for
    // "not set".
    float logit_scale = 0.0f;
    float q_scale = 1.0f;        // applied to Q: a declared attention scale in place of 1/sqrt(head_dim)
    float residual_scale = 1.0f; // on the attention and FFN outputs before they are added back
    float embd_mul = 0.0f;       // on the token embeddings; 0 = none
    uint32_t n_ff_shexp = 0;     // width of the expert every token goes through, 0 = none

    // ALiBi (bloom, mpt): the maximum slope used to derive the per-head
    // slope. With n_head_log2 = 1 << floor(log2(n_head)):
    //   m0 = 2^(-max_alibi_bias/n_head_log2), m1 = 2^(-max_alibi_bias/2/n_head_log2)
    //   slope(h) = h < n_head_log2 ? m0^(h+1) : m1^(2*(h-n_head_log2)+1)
    // final score = dot*scale - slope(h)*(query_pos - key_pos), applied
    // only to positions already allowed by the causal mask.
    float max_alibi_bias = 0.0f;

    // Clamps Q/K/V right after the projection (+bias), before qk_norm/RoPE
    // (mpt: attention.clamp_kqv, almost always absent/0 = disabled).
    float clamp_kqv = 0.0f;
};

// A weight matrix, in one of two representations:
// - quantized: `raw` holds the Q4_0 bytes exactly as stored on disk (18
//   bytes per 32-weight block), consumed directly by matmul_q4_0 without
//   ever materializing a float version (roughly 7x less RAM and memory
//   bandwidth).
// - float: `f` is the dequantized version, consumed by matmul_f32.
// The choice is automatic per tensor based on its actual on-disk format
// (see DenseForward::load_matrix): not every tensor in a model is
// necessarily in the same format.
enum class MatVecFormat { Float, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, Q8_K,
                          IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL };

// One loaded LoRA delta targeting a single weight tensor (Recover-LoRA
// style: the quantized base is frozen, a trained low-rank adapter recovers
// most of the quantization loss). Applied on top of the base matmul:
//   out = base_mm(x, W) + scale * B @ (A @ x)
// A is [rank, cols] row-major, B is [rows, rank] row-major — same
// row-major convention as every other weight in this engine (see MatVec).
// Both are always float: rank is small (dozens of values), so there is no
// quantized-kernel benefit and dequantizing once at load time is simplest.
struct LoraWeight {
    std::vector<float> a;
    std::vector<float> b;
    uint32_t rank = 0;
    float scale = 1.0f;
};

struct MatVec {
    std::vector<float> f;
    // Host copy of the quantized weights. Mutable because a GPU-resident
    // matrix may have released it (see `reload`) and a CPU path that needs it
    // again restores it on first use, through a const reference.
    mutable std::vector<uint8_t> raw;
    // Set when raw was released after the upload to VRAM: re-reads the tensor
    // from the model file with the same transformations applied at load.
    std::shared_ptr<std::function<bool(std::vector<uint8_t>&)>> reload;
    MatVecFormat format = MatVecFormat::Float;
    // One entry per currently-loaded LoRA adapter that targets this tensor.
    // Empty (the common case: no adapter loaded, or this adapter doesn't
    // touch this tensor) costs one vector-empty check on the hot path.
    std::vector<LoraWeight> lora;
#ifdef DESIREEIA_CUDA_ENABLED
    // Q8_0 weights already loaded on device (see backend_cuda.cu,
    // matmul_q8_0_cuda_upload_weights), populated by
    // DenseForward::load_matrix ONLY when this MatVec is part of the
    // persistent weight cache (cache_enabled_): nothing to gain from
    // loading to VRAM a buffer that will be reloaded from disk on the next
    // step anyway (scratch_/streaming path). shared_ptr with the
    // cuda_free_device deleter instead of a raw pointer: MatVec is
    // copied/reassigned by value elsewhere in the code (e.g. `lw =
    // LayerWeights{}` in load_lora) and a shared_ptr frees the device
    // buffer automatically on the last destruction, with no need for a
    // hand-written destructor/copy operator for this struct.
    std::shared_ptr<void> cuda_qs;
    std::shared_ptr<void> cuda_scale;
#endif
    bool empty() const { return f.empty() && raw.empty() && !reload; }
};

// A single layer's weights. Used both as a scratch buffer (weight cache
// disabled: reloaded/overwritten every step) and as a persistent cache
// slot (weight cache enabled: loaded once).
struct LayerWeights {
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> attn_norm_b; // DenseQuirks::layer_norm, dim n_embd, optional
    std::vector<float> ffn_norm_b;  // DenseQuirks::layer_norm, dim n_embd, optional
    // Optional second norm for the attention input (a rare large
    // checkpoint variant, DenseQuirks::parallel_residual): when present,
    // attention uses this instead of attn_norm's output (which then feeds
    // ONLY the FFN). Absent almost everywhere: read defensively, dim n_embd.
    std::vector<float> attn_norm2;
    std::vector<float> attn_norm2_b;
    MatVec wq;
    MatVec wk;
    MatVec wv;
    MatVec wo;
    std::vector<float> bq;
    std::vector<float> bk;
    std::vector<float> bv;
    std::vector<float> bo; // attention output projection bias
                           // (attn_output.bias), dim n_embd, optional.
                           // Present in several LayerNorm-based
                           // architectures, absent elsewhere: always read
                           // defensively (see load_layer_data), no
                           // dedicated quirk needed.
    MatVec wff_gate;
    MatVec wff_up;
    MatVec wff_down;
    std::vector<float> ffn_up_b;   // DenseQuirks::ffn_gated==false, dim n_ff, optional
    std::vector<float> ffn_down_b; // DenseQuirks::ffn_gated==false, dim n_embd, optional
    std::vector<float> q_norm;        // DenseQuirks::qk_norm, dim head_dim
    std::vector<float> k_norm;        // DenseQuirks::qk_norm, dim head_dim
    std::vector<float> post_attn_norm; // DenseQuirks::sandwich_norm, dim n_embd
    std::vector<float> post_ffn_norm;  // DenseQuirks::sandwich_norm, dim n_embd
    MatVec attn_gate; // DenseQuirks::attn_gate, shape [n_head, n_embd]:
                      // one output row per HEAD, not per channel
    MatVec router; // DenseConfig::n_expert>0, shape [n_expert, n_embd] (ffn_gate_inp)
    std::vector<float> router_bias; // DenseQuirks::moe_has_sel_bias, dim n_expert, optional

    // MoE experts, stacked. GGUF keeps every expert of a layer in one tensor
    // (blk.N.ffn_{gate,up,down}_exps.weight) with the experts laid out as
    // contiguous row ranges, so a single expert is a byte slice of it and
    // needs no read of its own.
    //
    // Kept here still quantized, for the same reason every other weight is:
    // the matmul kernels consume quantized bytes directly. The older path
    // fetched one expert at a time through ExpertStore, which reopened the
    // model file and dequantized the expert to float on every fetch — per
    // expert, per layer, per token, then ran the scalar float matmul on the
    // result. These stay empty when the stacked tensors aren't present, and
    // that older path still runs.
    MatVec wexp_gate;
    MatVec wexp_up;
    MatVec wexp_down;
    bool   exps_stacked = false;

    // MLA (DenseQuirks::mla).
    std::vector<float> attn_q_a_norm;  // dim q_lora_rank, only if q_lora_rank>0
    std::vector<float> attn_kv_a_norm; // dim kv_lora_rank
    MatVec wq_a; // n_embd -> q_lora_rank (only if q_lora_rank>0)
    MatVec wq_b; // q_lora_rank -> n_head*n_embd_head_k_mla (only if q_lora_rank>0)
    MatVec wq_lite; // n_embd -> n_head*n_embd_head_k_mla ("lite" variant, q_lora_rank==0)
    MatVec wkv_a_mqa; // n_embd -> kv_lora_rank + n_embd_head_qk_rope
    // wk_b/wv_b: one block per head, [n_embd_head_qk_nope|v_mla, kv_lora_rank]
    // each, kept as a vector of MatVec (one per head) since the
    // computation applies them as a batch of small per-head matmuls
    // rather than a single combined matrix.
    std::vector<MatVec> wk_b_h; // n_head elements, each [kv_lora_rank, n_embd_head_qk_nope]
    std::vector<MatVec> wv_b_h; // n_head elements, each [n_embd_head_v_mla, kv_lora_rank]

    // Shared-expert FFN (DeepSeek2 and siblings, DenseQuirks::mla + n_expert_shared>0).
    MatVec ffn_gate_shexp;
    MatVec ffn_up_shexp;
    MatVec ffn_down_shexp;
};

// Test-only: applies m's LoRA delta(s) into y (y += scale*B@(A@x) per
// adapter). Defined in dense_forward.cpp, used by tests/selftest.cpp to
// verify the math against a hand-built synthetic adapter, without needing
// a real trained adapter file.
void lora_apply_delta_for_test(const MatVec& m, size_t r, size_t c, const float* x, float* y);

// Float forward path for dense transformer architectures (grouped-query
// attention, NEOX RoPE, RMSNorm, gated FFN). Differences between model
// families (embedding scale, SiLU/GELU-tanh activation, bias on q/k/v)
// are parameterized through DenseQuirks rather than needing one class per
// architecture. Weights are streamed from the reader layer by layer,
// dequantized on demand (or cached in RAM if the model fits the planned
// budget, see open()); embeddings and the KV cache stay resident.
// Matrix helpers shared with the forward engines in their own files.
void mv_set_backend(int32_t backend);
int mv_cuda_format(const MatVec& m, const void** d_w);
// The same for any resident format; Q8_0 is format 0 with its scales apart. False when not on the device.
bool mv_device_matrix(const MatVec& m, int& format, const void** d_w, const void** d_scale);
// The kernel format for a tensor of this file type and row width, if there is one.
bool mv_format(int quant_type, uint32_t cols, MatVecFormat& fmt);

// A table read one row at a time, as it is in the file: only the pages of the rows in use are ever in memory.
class RowTable {
public:
    // `scattered`: rows are only taken with read(), many at a time and from all over a table larger than memory.
    bool open(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, bool scattered = false);
    bool empty() const { return !rows_; }
    // The rows one after the other in `out`.
    bool read(const std::vector<uint32_t>& rows, float* out);
    // The same without the thread pool, so that another thread can do it: only when direct(). When it fails, read() is still
    // to be called, and direct() is false from then on.
    bool read_direct(const std::vector<uint32_t>& rows, float* out);
    bool direct() const { return direct_ != nullptr; }
    bool row(uint32_t idx, float* out) const;
    // Asks for these rows to be read in together. Only a hint.
    void prefetch(const std::vector<uint32_t>& rows) const;
private:
    bool map();
    std::shared_ptr<class FileMap> map_;
    std::shared_ptr<class DirectReader> direct_; // set instead of the mapping, never together with it
    // The rows read last, one place for each: row + 1 or 0, and their bytes as in the file.
    static constexpr size_t kKept = (size_t) 1 << 19;
    static size_t row_slot(uint32_t row) { return (size_t) ((row * 2654435769u) >> 13); }
    struct Release { void operator()(void* p) const { std::free(p); } };
    std::unique_ptr<uint32_t[], Release> kept_;
    std::unique_ptr<uint8_t[], Release> kept_bytes_;
    std::string path_;
    uint64_t offset_ = 0;
    const uint8_t* data_ = nullptr;
    uint32_t rows_ = 0, cols_ = 0;
    size_t row_bytes_ = 0;
    int type_ = 0;
};
bool mv_load(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, MatVec& out, bool resident);
void mv_apply(const MatVec& m, size_t r, size_t c, const float* x, float* y);
void mv_apply_group(const MatVec* const* ms, const size_t* rows, float* const* ys, size_t n, size_t c, const float* x);
bool mv_row(const MatVec& m, uint32_t cols, uint32_t idx, float* out);
void mv_apply_batch(const MatVec& m, size_t r, size_t c, const float* x, size_t n_tok, float* y);
// A bare quantized block, e.g. one expert inside a stacked tensor.
void mv_apply_raw(MatVecFormat fmt, const uint8_t* data, size_t r, size_t c, const float* x, size_t n_tok, float* y);
// Device format code of weights the GPU reads as stored, 0 when there is none (or no GPU backend).
int mv_device_code(MatVecFormat fmt);
// File code of the table-based formats, 0 for any other.
int mv_iq_type(MatVecFormat fmt);
bool mv_apply_device(int code, const void* d_w, size_t r, size_t c, const float* x, size_t n_tok, float* y);

class ExpertTier;

class DenseForward : public IForwardEngine {
public:
    ~DenseForward() override;
    bool open(ModelReader& rd, const ModelMeta& meta, ArchKind arch, uint64_t ram_budget_mb,
              ExpertStore* experts, bool kv_quantized = false, int32_t backend = 0);
    void reset_cache() override;
    int step_candidates(ModelReader& rd, const int32_t* tokens, size_t n_tokens, uint32_t kk,
                        std::vector<int32_t>& ids, std::vector<float>& vals, std::vector<float>& logits) override;
#ifdef DESIREEIA_CUDA_ENABLED
    // Pipelined decode (engine_next_token): true when every decode step of
    // this model can run on the device from a token drawn there - all
    // layers on the fused device path, head on the device, Q8_0 embedding
    // rows resident on the device (tied embedding).
    bool pipeline_supported() const;
    // One decode step whose input is `token`, or with token < 0 the token
    // the previous step drew on the device, and whose next token is drawn
    // on the device (s). Queued, not waited for. 1 = launched; 0 = the
    // step ran but the head stayed on the host (logits filled, nothing
    // drawn); -1 = failure.
    int decode_launch(ModelReader& rd, int32_t token, const CudaSampleArgs& s, std::vector<float>& logits);
#endif
    void set_hooks(const StepHooks* hooks) override { hooks_ = hooks; }
    bool was_cancelled() const override { return cancelled_; }
    bool reserve_positions(size_t n) override;
    void release_cache() override;
    // If all_logits != nullptr, it's filled with n_tokens*n_vocab logits
    // (one per batch position, not just the last): used by speculative
    // decoding / prompt-lookup verification, which needs to compare the
    // model's prediction at EVERY position against the draft token that
    // follows it. The extra cost is only paid when requested (the output
    // projection is the model's largest matrix): a single batched call
    // instead of n_tokens separate ones.
    bool step(ModelReader& rd, const int32_t* tokens, size_t n_tokens,
              std::vector<float>& last_logits, std::vector<float>* all_logits = nullptr) override;
    const DenseConfig& config() const { return cfg_; }
    static int32_t argmax(const std::vector<float>& logits);

    // Truncates the KV cache to `new_cols` positions (used to discard
    // rejected drafts after speculative verification): bytes beyond
    // new_cols stay in the buffer but get overwritten by the next step()
    // calls, no explicit erasure needed.
    void truncate_cache(size_t new_cols) {
        if (new_cols > cache_cols_) return;
        // With the windowed cache a local layer only holds the last positions: a cut that would need rows already
        // dropped cannot be honoured (callers ask usable_prefix() first; this is the safety net).
        if (kv_windowed_ && new_cols != cache_cols_ && usable_prefix(new_cols) != new_cols) { cache_cols_ = 0; kv_set_base_(0); return; }
        cache_cols_ = new_cols;
    }
    // Windowed KV cache (quantized cache, models with local-attention layers): the local layers keep only the last
    // window of positions, the global ones all of them. True when this model runs that way.
    bool kv_windowed() const { return kv_windowed_; }
    // How many of the first n positions can be kept as the live cache: n itself, or 0 when a local layer no longer
    // holds the rows the position n would need (the whole prompt is then prefilled again).
    size_t usable_prefix(size_t n) const {
        if (!kv_windowed_ || n >= cache_cols_) return n;
        const size_t w1 = cfg_.n_swa > 0 ? cfg_.n_swa - 1 : 0;
        const size_t need = n > w1 ? n - w1 : 0;
        return need >= kv_local_base_ ? n : 0;
    }
    // Whether a snapshot whose local layers hold rows from `local_start` on can be restored at m positions.
    bool restorable_prefix(size_t m, size_t local_start) const {
        if (!kv_windowed_) return true;
        const size_t w1 = cfg_.n_swa > 0 ? (size_t) cfg_.n_swa - 1 : 0;
        return (m > w1 ? m - w1 : 0) >= local_start;
    }
    // First position the local layers still hold (0 when the cache is not windowed or nothing was dropped yet).
    size_t kv_local_base() const { return kv_windowed_ ? kv_local_base_ : 0; }
    // Positions that fit in the device/host cache for the global layers, and bytes of the whole allocation.
    size_t kv_total_bytes() const;
    // Session persistence (desireeia_session_save/load): bytes one position
    // occupies in ONE layer of the cache (0 when this cache layout cannot be
    // saved - MLA's latent cache), the first n positions of every layer
    // concatenated layer by layer, and the reverse, which also refreshes the
    // device mirror. Positions are read from the host copy, which holds every
    // prefilled position (the device-only writes are decode's).
    void rope_fill(std::vector<float>& cache, uint32_t il, size_t n_rot, uint32_t pos,
                   float theta, float scale) const;
    size_t kv_bytes_per_pos() const;
    bool kv_quantized() const { return kv_quantized_; }
    bool export_kv(size_t n, std::vector<uint8_t>& k, std::vector<uint8_t>& v, size_t* local_start = nullptr);
    bool import_kv(size_t n, const uint8_t* k, const uint8_t* v) { return import_kv(n, k, v, n); }
    // The first n positions of buffers laid out layer by layer with src_n positions per layer (src_n >= n).
    bool import_kv(size_t n, const uint8_t* k, const uint8_t* v, size_t src_n);
    size_t cache_len() const { return cache_cols_; }

    // Vision/multimodal support: overrides the embedding lookup for one
    // special token (the image placeholder). When step() encounters a token
    // equal to image_token, it consumes the next `embd_dim` floats from
    // embds instead of reading the model's own embedding row. The caller is
    // responsible for placing image_token in the token stream once per
    // vision embedding vector (consecutive or not — each occurrence
    // consumes one vector, in order).
    // Call with an empty embds to clear any previous override.
    void set_embedding_override(const std::vector<float>& embds, int32_t image_token) {
        embd_override_ = embds;
        embd_override_token_ = image_token;
        embd_override_cursor_ = 0;
    }

    // Bytes used by the resident K/V cache (tokens already processed, not
    // allocated capacity): used by engine_context_size.
    uint64_t kv_bytes() const override {
        if (kv_quantized_) {
            return (uint64_t) cache_cols_ * cfg_.n_layers * cfg_.n_head_kv * kv_q_row_bytes_ * 2;
        }
        return (uint64_t) cache_cols_ * cfg_.n_layers * cfg_.n_head_kv * cfg_.head_dim * 2 * sizeof(float);
    }
    bool weight_cache_enabled() const override { return cache_enabled_; }
    uint32_t trained_context_length() const override { return n_ctx_train_; }

    // Diagnostic only: which tensor/check made the last load_layer_data or
    // step() call fail. The ABI reports failures as a bare error code with no
    // detail, and finding the actual cause meant reading through native stdio
    // that doesn't reliably reach a caller across the DLL boundary (a mingw
    // CRT inside the DLL does not necessarily share the host process's
    // stdio buffering/handles) — this is the channel that does: the engine
    // already logs it through the caller-supplied LogFn on failure.
    const std::string& last_fail() const override { return last_fail_; }

    // LoRA adapters (see LoraWeight above). Loading is independent of
    // model loading/caching: an adapter can be attached after the model is
    // already open, and load_matrix() re-attaches its deltas to every
    // tensor it touches from then on — including on models where the
    // weight cache is disabled and layers are re-read every step.
    //
    // Scope: attention (wq/wk/wv/wo), dense/MLA FFN (wff_*, wq_a/wq_b/
    // wq_lite/wkv_a_mqa), shared-expert FFN. NOT covered: routed MoE
    // experts (wexp_*, a different code path/tensor layout — see
    // expert_ffn), the fused-QKV tensor (falcon, load_qkv_fused splits one
    // tensor into three and would need its own splitting logic), and
    // MLA's absorbed per-head wk_b_h/wv_b_h (always float, applied via a
    // dedicated fast path that bypasses matvec() entirely — see the note
    // at its call site). All of those are next-phase extensions, not
    // silently-wrong: an adapter simply has no effect on tensors outside
    // this scope.
    bool load_lora(const std::string& lora_gguf_path, float scale, std::string& err) override;
    void clear_lora() override;

    // Attention probe (see IForwardEngine). Off = untouched code paths. On, the GPU decode (fused graphs
    // included) adds one small kernel per layer and the draw stays on the host.
    bool set_attention_probe(bool on) override;
    bool attention_probe_shape(uint32_t& layers, uint32_t& heads, uint32_t& positions, uint32_t& total) const override;
    bool attention_probe_read(uint32_t layer, int32_t head, float* out, int32_t capacity, int32_t& n) override;

    // Prerouter routing prediction: predicts, from layer L's own data,
    // which experts layer L+1 is likely to route to, and fires the same
    // background-prefetch mechanism used by maybe_prefetch_experts one
    // layer earlier than the baseline (real, already-known selection)
    // trigger. Two independent sources of a prediction, either or both
    // usable: a trained head loaded per owner layer (this engine's own
    // GGUF tensor-naming convention — see load_prerouter's doc comment in
    // dense_forward.cpp), or a heuristic fallback ("layer L+1 routes to
    // the same experts layer L just used") for when no trained head
    // exists for a given owner layer. Off by default either way: loading
    // a head or enabling the heuristic is opt-in, and neither ever
    // affects correctness — a wrong/missing prediction just means the
    // normal (already-existing) fetch path runs when layer L+1 actually
    // computes its own router.
    bool load_prerouter(const std::string& path, std::string& err) override;
    void clear_prerouter() override;
    void set_prerouter_heuristic(bool on) override;

private:
    mutable std::string last_fail_;
    bool load_embd(ModelReader& rd);
    bool load_norms(ModelReader& rd);
    bool load_layer_data(ModelReader& rd, uint32_t il, LayerWeights& w);
    // rope_head_dim/rope_rot > 0: Q or K projection of an adjacent-pair RoPE
    // model, whose rows are reordered per head (see rope_adjacent_).
    bool load_matrix(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, MatVec& out,
                     uint32_t rope_head_dim = 0, uint32_t rope_rot = 0);
    // Adjacent-pair RoPE model (arch_rope_adjacent_pairs): within the first
    // n_rot dimensions of every Q and K head, row 2j moves to j and row 2j+1
    // to n_rot/2 + j. Rotating the reordered halves is exactly rotating the
    // original adjacent pairs, and q.k is unchanged because Q and K get the
    // same order - so every RoPE path (CPU, CUDA decode, CUDA prefill) stays
    // the split-half one. Applied to the Q/K weights, their biases, per-head
    // norms and LoRA deltas.
    bool rope_adjacent_ = false;
    const StepHooks* hooks_ = nullptr;
    bool cancelled_ = false;
    // Reports prefill progress (layers done) and answers whether a cancel
    // was asked; sets cancelled_ when it was.
    bool prefill_interrupted(uint32_t layers_done);
    uint32_t perm_head_dim_ = 0, perm_rot_ = 0;   // set while load_matrix handles a Q/K matrix
    // Looks up `name` in every loaded LoRA adapter and, if found (and
    // shape-compatible), appends a LoraWeight to out.lora. Called from
    // load_matrix() right after the base tensor is loaded, since that's
    // the one place rows/cols are already known for every named weight.
    void attach_lora_deltas(const std::string& name, uint32_t rows, uint32_t cols, MatVec& out);
    bool load_gate_up_fused(ModelReader& rd, const std::string& name,
                            uint32_t n_ff, uint32_t cols, MatVec& wgate, MatVec& wup);
    bool load_qkv_fused(ModelReader& rd, const std::string& name,
                         uint32_t q_dim, uint32_t kv_dim, uint32_t cols,
                         MatVec& wq, MatVec& wk, MatVec& wv);
    // Runs one MoE expert's gated FFN for the activation `xin`, writing the
    // expert's contribution (unweighted) into `out`.
    //
    // Prefers the stacked quantized tensors, where the expert is a byte slice
    // and the quantized kernels apply. Falls back to ExpertStore's
    // dequantized per-expert copies when a layer has no stacked tensors, so
    // checkpoints laid out differently keep working.
    //
    // ffn/ffn_gate are scratch of n_ff_expert; egate/eup/edown are scratch for
    // the fallback only. They are passed in rather than allocated here because
    // this runs once per selected expert per layer per token.
    bool expert_ffn(const LayerWeights& lw, uint32_t layer, uint32_t eidx,
                    const float* xin, bool gelu_act,
                    std::vector<float>& ffn, std::vector<float>& ffn_gate,
                    std::vector<float>& out,
                    std::vector<float>& egate, std::vector<float>& eup,
                    std::vector<float>& edown);
    const LayerWeights* get_layer(ModelReader& rd, uint32_t il);

    // Real overlap (baseline, no prediction): fires a background fetch for
    // `selected`'s experts of `layer` the instant the router resolves
    // them, before the expert_ffn loop below starts consuming them one at
    // a time. No-op when the layer's experts are already resident
    // (exps_stacked: no I/O in the hot path to hide latency behind) or
    // when there's no ExpertStore at all (dense/non-streamed models).
    void maybe_prefetch_experts(const LayerWeights& lw, uint32_t layer,
                                 const std::vector<std::pair<uint32_t, float>>& selected);

    // Predictive overlap (prerouter): called right after
    // maybe_prefetch_experts at each MoE call site, using layer l's own
    // hidden state and its real `selected` experts. See the doc comment
    // on the public load_prerouter override above.
    void maybe_predict_next_layer(uint32_t l, const float* hidden,
                                  const std::vector<std::pair<uint32_t, float>>& selected);
    // feat = concat[hidden (n_embd), one-hot(selected) (n_expert), one-hot(selected) (n_expert)].
    // The second one-hot block is Edge0's "previous token" feature slot;
    // this engine reuses the SAME (current-token) selection for it rather
    // than tracking cross-step state, a deliberate simplification (see
    // load_prerouter's doc comment) that affects prediction quality with
    // a real trained head, not the mechanism's correctness.
    void build_prerouter_feature(const float* hidden,
                                 const std::vector<std::pair<uint32_t, float>>& selected,
                                 std::vector<float>& out) const;
    // Guards on stack_experts_ (cheap, whole-model flag) instead of the
    // predicted layer's own LayerWeights, since checking the latter would
    // force get_layer() to load that layer early — defeating the point.
    void maybe_prefetch_predicted(uint32_t layer, const std::vector<uint32_t>& idxs);
    void grow_cache(size_t needed);
#ifdef DESIREEIA_CUDA_ENABLED
    // Whole prefill on device in chunks; false (nothing touched) when a layer
    // has a shape the device layer does not cover. See dense_forward.cpp.
    // all_rows: the caller needs every row of x back (all logits), not
    // only the last one.
    // ids: the tokens, when x is empty and the device reads the embeddings itself.
    bool prefill_cuda_layers(ModelReader& rd, std::vector<float>& x, uint32_t col0, size_t n_tokens,
                             bool all_rows, const int32_t* ids = nullptr);
#endif

    // Stores one position's freshly computed K and V (kv_dim floats each,
    // n_head_kv heads back to back) into whichever cache is active — float
    // or, when kv_quantized_, one Q8_0 row per kv-head. Shared by the
    // prefill (batched) and decode write sites so the branch on
    // kv_quantized_ exists in exactly one place.
    void write_kv_cache(uint32_t l, uint32_t pos, const float* k, const float* v);

    // MLA (DenseQuirks::mla): computes compressed-rank attention for ONE
    // token (position pos of layer l) and writes the result, already
    // projected through wo, into proj_out (n_embd elements) — called
    // identically from both the batch and decode branches of step(). See
    // the extended note in the .cpp for the formula derivation.
    void mla_attn_layer(const LayerWeights* lw, uint32_t l, uint32_t pos,
                         const float* xnp, float rope_th, float rope_sc,
                         float ext_factor, float attn_factor, float corr_lo, float corr_hi,
                         float kq_scale, float* proj_out);
    // Extracts row `idx` (one embedding) from tok_embd_, dequantizing only
    // that row on the fly if the tensor stayed quantized in RAM (not the
    // whole tensor, which would stay multiple gigabytes in float for a
    // large vocabulary).
    bool embed_row(uint32_t idx, float* out) const;

    DenseConfig cfg_;
    DenseQuirks quirks_;
    ExpertStore* experts_ = nullptr; // not owned, see ctx.cpp
    MatVec tok_embd_;

    // The output head, when the model ships one of its own ("output.weight").
    //
    // Plenty of architectures tie it to the input embedding and store no such
    // tensor, and this used to assume that was always the case — projecting
    // the logits through tok_embd_ unconditionally. For a model that does
    // carry a separate head that is silently the wrong matrix: the logits
    // come out finite and normally distributed, so nothing fails, and the
    // model simply predicts confident nonsense. Empty means tied, and then
    // tok_embd_ really is the right matrix.
    MatVec out_head_;

    std::vector<float> out_norm_;
    std::vector<float> out_norm_b_; // DenseQuirks::layer_norm, optional
    std::vector<float> out_b_;      // bias of the output head, optional
    // Decode on device, layers that differ: pos/cc_start and RoPE table of
    // every layer, sent once per token (CudaLayerArgs::dyn_all).
    std::vector<uint32_t> dev_dyn_all_;
    // step_candidates: requested count, and what the device head produced.
    uint32_t topk_req_ = 0;
    bool topk_done_ = false;
#ifdef DESIREEIA_CUDA_ENABLED
    // decode_launch: input from the device token, draw on the device.
    bool dev_token_in_ = false;
    const CudaSampleArgs* sample_args_ = nullptr;
    bool sample_launched_ = false;
#endif
    std::vector<int32_t> topk_ids_;
    std::vector<float> topk_vals_;
    std::vector<float> dev_rope_all_;

    // Absolute position (gpt2, mpt optionally): table [n_ctx_train,
    // n_embd], added to the token embedding BEFORE the first layer.
    // Empty if the "position_embd.weight" tensor doesn't exist in the
    // file (read defensively, not only for DenseQuirks::no_rope: mpt can
    // have it even while using ALiBi as its main mechanism).
    std::vector<float> pos_embd_;
    uint32_t n_ctx_train_ = 0;

    // Initial norm applied to the embeddings, ONCE before the first layer
    // (bloom, DenseQuirks::embd_norm).
    std::vector<float> tok_norm_;
    std::vector<float> tok_norm_b_;

    // Layer weight cache: when enabled (the dequantized model fits within
    // a conservative fraction of the planned RAM budget), each layer is
    // read/dequantized from disk once and reused on later steps.
    // Otherwise it falls back to the original behavior (re-dequantizes
    // scratch_ on every step, slower but with constant memory usage
    // independent of layer count).
    bool cache_enabled_ = false;
    // True while load_matrix is populating a MatVec that lives for the
    // whole session: the embedding and the output head (always
    // persistent, loaded once in open()) or a layer that enters the
    // weight cache (cache_enabled_). Used to decide whether it makes
    // sense to load the weights to VRAM (see MatVec::cuda_qs): on a
    // scratch buffer, reloaded from disk on every step, there would be
    // nothing to reuse.
    // cache_enabled_ CANNOT be used directly: it is computed AFTER
    // load_embd() in open(), so the embedding and the output head would
    // still see it as false — a measured bug, it cost 155 ms per token
    // (the output head reloaded to VRAM on every token).
    bool loading_persistent_ = false;
#ifdef DESIREEIA_CUDA_ENABLED
    // True when the device KV cache is allocated and aligned with the
    // host one (see write_kv_cache / grow_cache). If the allocation fails
    // it stays false and everything falls back to the CPU path, no
    // half-measures: a partial device copy would silently give wrong
    // results.
    bool cuda_kv_ready_ = false;
    // The device prefill writes the new KV rows on the device only (the
    // mirror copy to the host was a serial tail of ~0.6 GB on an 8k prompt):
    // the host cache is then stale until sync_host_kv() downloads it, which
    // happens only before a path that reads it on the host (export_kv and
    // grow_cache download on their own).
    bool kv_host_stale_ = false;
    void sync_host_kv();
    // Several models in one process share ONE set of device buffers (KV cache, scratch). Whoever is about to use them calls
    // this first: if another model held them, its rows are pulled home (when the host copy is behind) and this model's rows
    // are uploaded in their place. A no-op for the model that already owns them, so a single model pays nothing.
    void claim_device_kv();
    bool cuda_counted_ = false;           // counted in the number of live CUDA models (the backend shuts down with the last one)
    // Set while the batch (prefill) path is filling a layer: write_kv_cache
    // then updates the host cache only and skips the per-position device
    // mirror, because the batch path uploads the whole range in ONE copy
    // afterwards. Mirroring position by position there meant two async
    // copies per token per layer — ~43k tiny transfers for a 600-token
    // prompt, whose per-call cost lands on the critical path as soon as
    // anything synchronises.
    bool kv_mirror_deferred_ = false;
    // Filled by the DESIREEIA_CUDA_VERIFY debugging path only.
    std::vector<float> verify_proj_gpu_;
    uint32_t verify_layer_ = 0;
#endif
#ifndef DESIREEIA_CUDA_ENABLED
    void claim_device_kv() {}               // no device buffers to hand over in a CPU-only build
#endif
    // Whether MoE layers keep their experts stacked and quantized inside the
    // layer (fast, but only sound while layers stay resident) or go one
    // expert at a time through ExpertStore. Decided at load, from whether the
    // layer cache can hold the model — see the note where it is set.
    bool stack_experts_ = false;
    bool experts_fit_ = false; // every expert would fit in the RAM budget
    // Set instead of the stacked layers when the experts have their own store,
    // with copies of the most routed ones in VRAM (expert_tier.h).
    std::shared_ptr<ExpertTier> tier_;
    // Router and experts of one layer for n tokens: x and y are [token][n_embd].
    // The shared expert's output, added to y for n tokens.
    void shared_add(const LayerWeights& lw, const float* x, size_t n, float* y);
    // Output bias and logit scale.
    void finish_logits(std::vector<float>& logits) const;
    void tier_mix(const LayerWeights& lw, uint32_t layer, const float* x, size_t n, float* y);
    std::vector<LayerWeights> layer_cache_;
    LayerWeights scratch_;

    // KV cache: [layer][col][kv_dim]
    std::vector<float> k_cache_;
    std::vector<float> v_cache_;
    size_t cache_capacity_ = 0;
    size_t cache_cols_ = 0;

    // Windowed KV cache (see kv_windowed()). Layer regions are laid out one after the other, a local layer's region
    // is a fixed kv_local_cap_ positions long and holds the absolute positions [kv_local_base_, kv_local_base_+cap).
    // Everything that addresses the cache goes through kv_layer_off(): the byte offset of position 0 of the layer,
    // virtual for a local layer (start - base*pos_bytes, wrapping), so that "offset + pos*pos_bytes" is right for
    // every position the layer holds and the attention kernels did not have to change.
    bool kv_windowed_ = false;
    size_t kv_win_keep_ = 0;        // positions kept behind the current one when the local layers slide
    size_t kv_local_cap_ = 0;       // positions a local layer holds
    size_t kv_local_base_ = 0;      // first absolute position held by the local layers
    std::vector<uint8_t> kv_is_local_;
    std::vector<size_t> kv_start_;  // byte start of each layer's region (n_layers + 1 entries)
    static constexpr size_t kKvBlock = 1024;       // tokens per forward block when the cache is windowed
    bool more_blocks_ = false;                      // the block running is not the last of its prompt: nobody reads its logits
    size_t kv_pos_bytes_() const { return (size_t) cfg_.n_head_kv * kv_q_row_bytes_; }
    size_t kv_layer_cap_(uint32_t l) const { return (kv_windowed_ && kv_is_local_[l]) ? kv_local_cap_ : cache_capacity_; }
    bool reserve_device_kv_(size_t bytes);
    std::string arch_tag_;
    bool noncausal_ = false;    // text diffusion: every position attends to the whole block
    bool shift_logits_ = true;  // position i is predicted by the logits of i-1
    std::vector<std::pair<uint32_t, float>> route(const LayerWeights& lw, const std::vector<float>& logits) const;
public:
    bool diffusion() const { return noncausal_; }
    bool diffusion_shift_logits() const { return shift_logits_; }
private:
    void kv_layout_(size_t global_cap, std::vector<size_t>& starts) const;
    size_t layer_kv_off(uint32_t l) const;
    void kv_make_room_(size_t col0, size_t n_tokens);
    // Moves the base of the local layers. The decode graphs bake the layer offsets in, so they are dropped when it changes.
    void kv_set_base_(size_t base);

    // Attention probe state (diagnostics). Positions beyond kProbeMaxPos are not recorded.
    static constexpr uint32_t kProbeMaxPos = 16384;
    bool attn_probe_on_ = false;
    bool probe_dirty_ = false;               // the device buffer must be (re)configured before the next step
    uint32_t probe_pos_ = 0;                 // position of the token the capture belongs to
    std::vector<float> probe_cpu_;           // [layer][head][kProbeMaxPos] normalised weights, CPU-captured layers
    std::vector<uint8_t> probe_src_;         // per layer: 0 nothing, 1 CPU buffer, 2 device buffer
    bool probe_gpu_ = false;                 // the device probe is configured (quantized KV cache on CUDA)
    void probe_configure_();

    // A mixture of experts of the usual shape runs whole on the device, on the engine written for Qwen4: attention, router
    // and resident experts there, the others on the CPU or through the bus. That engine then owns the key/value cache.
    // Whatever it does not do (the attention probe, LoRA) takes the cache back here and goes on with the code of step().
    struct HyDev* moe_dev_ = nullptr;
    bool moe_refused_ = false;               // this model does not have the shape, or did not fit
    bool moe_ready_(ModelReader& rd);
    void moe_open_(ModelReader& rd);
    void moe_leave_(bool keep_cache);
    bool moe_step_(const std::vector<float>& x, size_t n, std::vector<float>& last, std::vector<float>* all);
    bool moe_export_(size_t n, std::vector<uint8_t>& k, std::vector<uint8_t>& v);
    bool moe_import_(size_t n, const uint8_t* k, const uint8_t* v, size_t src_n);

    // Q8_0-quantized KV cache, used instead of k_cache_/v_cache_ when
    // kv_quantized_ is set (see open()'s kv_quantized parameter). Roughly
    // 3.76x smaller than the float cache (34 bytes per 32-float sub-block vs
    // 128), which is real memory-bandwidth headroom on the path that reads
    // the cache once per token per position — see docs/performance_plan.md
    // item 2. Off (empty, k_cache_/v_cache_ used) unless the caller opts in:
    // this changes what decode actually computes, not just how it's stored,
    // and stays a deliberate choice rather than a silent default flip.
    //
    // Not used for MLA layers regardless of this flag: MLA's own compressed
    // latent cache (kv_lora_rank+rope wide, a few hundred floats) is already
    // far smaller than a classic per-head KV cache, so quantizing it on top
    // buys little, and MLA's absorbed-attention math was hard-won correctness
    // work this session — not something to put back at risk for a small gain.
    bool kv_quantized_ = false;
    std::vector<uint8_t> k_cache_q_;
    std::vector<uint8_t> v_cache_q_;
    // Whether tok_embd_/out_head_ were successfully locked resident (see
    // DESIREEIA_MLOCK in open()), so the destructor knows whether to unlock
    // them — a reload within the same process (Load/Dispose in the .NET
    // wrapper) must not leave a previous model's pages holding locked-memory
    // quota after that model is gone.
    bool mlocked_ = false;
    // Bytes one kv-head's quantized row occupies (kv_quant_row_bytes(head_dim)),
    // cached at open() time so the hot path never recomputes it.
    size_t kv_q_row_bytes_ = 0;

    // Vision/multimodal: embedding override installed by
    // set_embedding_override(). When a token equal to embd_override_token_
    // is embedded, the cursor advances by n_embd and its floats are used
    // verbatim (never fetched from tok_embd_). Empty override = feature off.
    std::vector<float> embd_override_;
    int32_t embd_override_token_ = -1;
    size_t embd_override_cursor_ = 0;

    // LoRA adapters. Each holds its own GGUF reader open for the lifetime
    // of the adapter (LoRA files are tiny — a handful of MB at most — so
    // keeping the reader alive to re-read A/B on every load_matrix() call
    // costs nothing next to the base weight streaming already happening).
    struct LoraAdapter {
        std::unique_ptr<ModelReader> reader;
        float alpha = 0.0f;      // adapter.lora.alpha metadata; 0 = not set
        float user_scale = 1.0f; // caller-supplied scale (desireeia_load_lora_adapter)
    };
    std::vector<LoraAdapter> lora_adapters_;

    // Prerouter: heads keyed by owner layer (predicts owner+1's routing).
    std::unordered_map<uint32_t, PrerouterHead> prerouter_heads_;
    bool prerouter_heuristic_ = false;
};

}

#endif
