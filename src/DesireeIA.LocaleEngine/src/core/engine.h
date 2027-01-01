// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_ENGINE_H
#define DESIREEIA_ENGINE_H

#include "desireeia/abi.h"
#include "ssd_tier/hybrid_tier.h"
#include "thread_pool.h"
#include <algorithm>
#include <condition_variable>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cstdint>

namespace desireeia {

#if defined(_WIN32) && defined(DESIREEIA_BUILD)
#define DESIREEIA_INTERNAL __declspec(dllexport)
#else
#define DESIREEIA_INTERNAL
#endif

// Splits `rows` independent rows across the global thread pool's workers
// (see thread_pool.h) and calls fn(start,end) on each sub-range. Used by
// the matmul kernels: every output row is independent of the others (same
// W/x read, exclusive write to y[start..end)), so parallelizing doesn't
// change the result, only how the work is distributed. The threads are
// persistent (created once per process): no spawn/join overhead on every
// matmul call.
template <typename Fn>
void parallel_rows(size_t rows, Fn&& fn) {
    ThreadPool::global().parallel_for(rows, std::forward<Fn>(fn));
}

// Like parallel_rows, but for a SMALL number of large, independent units —
// typically attention heads (8 or 16), where each unit is worth
// milliseconds.
//
// parallel_rows doesn't fit that case, for two reasons, both correct here:
// it runs inline below 64 units (a threshold meant to avoid paying dispatch
// cost on tiny matmuls), and it rounds slices up to 16 to align y[]
// writes to the cache line — with 8 heads they'd all land in a single
// slice, i.e. on one thread only. Here the slice is one unit, and there's
// no false sharing because each head writes a separate block of head_dim
// floats.
template <typename Fn>
void parallel_units(size_t units, Fn&& fn) {
    ThreadPool::global().parallel_for_units(units, std::forward<Fn>(fn));
}

using LogFn = std::function<void(int32_t, const char*)>;

desireeia_error probe_hardware(desireeia_hw_info& out);
// The most this board and this system can move over PCIe together, in GB/s, as the driver declares it; 0 when unknown.
double nvidia_link_speed(const char* pci_bus_id, double* memory = nullptr);
desireeia_plan build_plan(const desireeia_hw_info& hw, const std::string& model_path);

// Applies DESIREEIA_SSD_TIER=off|auto|always to `mode`, returning true when
// the variable was set to something recognised. Lets a benchmark force the
// tier either way without touching caller code.
bool env_ssd_tier_override(int32_t& mode);

struct ModelMeta {
    desireeia_format format = DESIREEIA_FORMAT_UNKNOWN;
    std::string arch;
    uint32_t n_vocab = 0;
    uint32_t n_ctx = 0;
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    std::string path;
    bool expert_model = false;
};

// Vocabulary and tokenizer metadata read from the format's KV pairs (e.g.
// GGUF tokenizer.ggml.*). tokenizer_tag is the raw value declared by the
// file (e.g. the standard third-party tag for SentencePiece); the mapping
// onto an internal algorithm happens elsewhere (see core/arch_tags.h) to
// respect the naming rule.
struct VocabData {
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> token_type;
    std::vector<std::string> merges;
    std::string tokenizer_tag;
    std::string pre_tag; // tokenizer.ggml.pre: how text is split before the merges
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t unk_id = -1;
    int32_t pad_id = -1;
    bool add_bos = true;
    // SentencePiece: prepend the space marker to the text being encoded
    // (tokenizer.ggml.add_space_prefix; Gemma declares false).
    bool add_space_prefix = true;
};

// A MoE expert isn't a single blob but 3 distinct matrices (gate/up/down of
// its FFN, same structure as the dense FFN but one per expert). ExpertPart
// selects which of the 3 to read/cache.
enum class ExpertPart : uint32_t { Gate = 0, Up = 1, Down = 2 };

// Where a tensor's bytes are, for readers whose model is one plain file.
struct TensorLocation {
    std::string path;
    uint64_t offset = 0, bytes = 0;
    int quant_type = 0;
    uint64_t ne0 = 0, rows = 0;
};

class ModelReader {
public:
    virtual ~ModelReader() = default;
    virtual bool open(const std::string& path, ModelMeta& meta) = 0;
    virtual bool read_tensor(const std::string& name, std::vector<float>& out) = 0;
    virtual bool locate_tensor(const std::string& name, TensorLocation& out) {
        (void) name; (void) out;
        return false;
    }
    virtual bool read_expert(uint32_t layer, uint32_t idx, ExpertPart part, std::vector<float>& out) = 0;
    virtual bool meta_u32(const std::string& key, uint32_t& out) {
        (void)key; (void)out;
        return false;
    }
    virtual bool meta_f32(const std::string& key, float& out) {
        (void)key; (void)out;
        return false;
    }
    virtual bool meta_str(const std::string& key, std::string& out) {
        (void)key; (void)out;
        return false;
    }
    // Small numeric arrays from the metadata (bool/int arrays), e.g. a
    // per-layer flag list. Only short arrays are kept by the reader: the
    // huge tokenizer arrays have their own dedicated path and never reach
    // this accessor. Every element is widened to uint32_t, which covers
    // the bool and small-integer element types these keys actually use.
    virtual bool meta_u32_array(const std::string& key, std::vector<uint32_t>& out) {
        (void)key; (void)out;
        return false;
    }
    // Short arrays of 64-bit integers (hash constants and table ranges).
    virtual bool meta_u64_array(const std::string& key, std::vector<uint64_t>& out) {
        (void)key; (void)out;
        return false;
    }
    virtual bool read_vocab(VocabData& out) {
        (void)out;
        return false;
    }
    // Reads the tensor's bytes exactly as they are on disk (still
    // quantized, no dequantization), plus type and shape. Used by the
    // matmul kernels that operate directly on the quantized format (e.g.
    // Q4_0 fused with int8 activations, see core/matmul.cpp) instead of
    // going through read_tensor's dequant-to-float path. Not every reader
    // implements it (default: fails, the caller falls back to read_tensor).
    virtual bool read_tensor_raw(const std::string& name, std::vector<uint8_t>& raw,
                                  int& quant_type, uint64_t& ne0, uint64_t& rows) {
        (void) name; (void) raw; (void) quant_type; (void) ne0; (void) rows;
        return false;
    }
};

class KvCache {
public:
    KvCache(uint32_t n_layers, uint32_t n_kv, bool compressed);
    void push(const std::vector<float>& keys, const std::vector<float>& vals);
    bool compressed() const { return compressed_; }
    uint64_t bytes() const;
private:
    uint32_t n_layers_;
    uint32_t n_kv_;
    bool compressed_;
    std::vector<std::vector<float>> keys_;
    std::vector<std::vector<float>> vals_;
};

struct ExpertRequest {
    uint32_t layer;
    uint32_t idx;
    ExpertPart part;
};

class ExpertStore {
public:
    ExpertStore(int32_t cache_count, LogFn log);
    ~ExpertStore();
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // The reader is not owned: it must stay valid for ExpertStore's whole
    // lifetime (in ctx.cpp both live inside the same EngineState).
    void set_reader(ModelReader* reader) { reader_ = reader; }
    void set_hybrid_tier(HybridTier* tier) { hybrid_tier_ = tier; }
    bool fetch(uint32_t layer, uint32_t idx, ExpertPart part, std::vector<float>& out);
    void fetch_union(const std::vector<ExpertRequest>& reqs, std::vector<float>& out_buffer,
                     std::vector<const float*>& out_ptrs);
    void prefetch_layer(uint32_t layer, const std::vector<uint32_t>& idxs);

    // Real overlap (unlike prefetch_layer above, which nobody ever calls
    // today): queues the indices requested for `layer` to a dedicated
    // background worker, which loads them (Gate/Up/Down) while the caller
    // keeps computing. Non-blocking. Only one pending slot: a more recent
    // request replaces the previous one if it hasn't started yet (only the
    // freshest prediction counts). Safe to call together with
    // fetch()/fetch_union() from the same "main" thread while the worker
    // runs: the cache structures share mtx_, the physical reads share
    // reader_mtx_ (never two concurrent reads on the same reader, but the
    // metadata cache and the caller's computation never wait on the
    // worker's I/O).
    void prefetch_async(uint32_t layer, const std::vector<uint32_t>& idxs);

    void set_prefetch_depth(int32_t depth) { prefetch_depth_ = depth > 0 ? depth : 1; }
    void set_pin_enabled(bool on) { pin_enabled_ = on; }
    void set_usage_file(const std::string& path) { usage_file_ = path; }
    void load_usage();
    void save_usage();
private:
    struct Entry {
        uint64_t key;
        std::vector<float> data;
        uint32_t hits;
        bool pinned;
    };
    // layer (16 bit) | idx (32 bit) | part (2 bit): wide margins to avoid
    // collisions on real models (thousands of layers/experts, only 3 parts).
    static uint64_t make_key(uint32_t layer, uint32_t idx, ExpertPart part) {
        return (static_cast<uint64_t>(layer) << 48) | (static_cast<uint64_t>(idx) << 8) |
               static_cast<uint64_t>(part);
    }
    // Reads (real I/O) WITHOUT holding mtx_: only reader_mtx_, so it never
    // blocks the other thread's cache operations during a slow read. Each
    // caller re-acquires mtx_ to insert the result into map_/order_ after
    // returning.
    bool load_data(uint64_t key, std::vector<float>& out);
    // Inserts (or updates) `key` into map_/order_ with LRU eviction that
    // skips pinned entries — the same policy as fetch()'s "miss" branch,
    // factored out here because both fetch() and the prefetch_async worker
    // need it. The caller must already hold mtx_.
    void insert_locked(uint64_t key, std::vector<float>&& data);
    void prefetch_worker_loop();

    ModelReader* reader_ = nullptr;
    HybridTier* hybrid_tier_ = nullptr;
    int32_t cache_count_;
    int32_t prefetch_depth_ = 1;
    bool pin_enabled_ = true;
    std::string usage_file_;
    LogFn log_;

    // Protects map_/order_/usage_. Never held during a read (I/O).
    std::mutex mtx_;
    std::list<Entry> order_;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    std::unordered_map<uint64_t, uint32_t> usage_;

    // Serializes the physical reads (reader_/hybrid_tier_) between the
    // calling thread and the prefetch worker: no concurrent read on the
    // same reader, so GgufReader/HybridTier's internal thread-safety
    // doesn't need to be verified/guaranteed. The gain is the overlap
    // between the worker's I/O and the caller's computation, not parallel
    // I/O between the two of them.
    std::mutex reader_mtx_;

    // Background worker for prefetch_async: only one pending slot.
    std::thread worker_;
    std::mutex qmtx_;
    std::condition_variable qcv_;
    bool worker_stop_ = false;
    bool has_pending_ = false;
    uint32_t pending_layer_ = 0;
    std::vector<uint32_t> pending_idxs_;
};

DESIREEIA_INTERNAL ModelReader* make_gguf_reader();
DESIREEIA_INTERNAL ModelReader* make_st_reader();

// HybridModelReader wraps an existing ModelReader with HybridTier SSD caching.
// All read_tensor/read_tensor_raw calls are intercepted: if the tensor is
// already in the SSD-tier RAM cache, it is served from there; otherwise it
// is read through the underlying reader AND cached for future reads.
// Takes ownership of the inner reader (deletes it on destruction).
class HybridModelReader : public ModelReader {
public:
    HybridModelReader(ModelReader* inner, HybridTier* tier)
        : inner_(inner), tier_(tier) {}
    ~HybridModelReader() override { delete inner_; }

    bool open(const std::string& path, ModelMeta& meta) override {
        return inner_->open(path, meta);
    }

    bool read_tensor(const std::string& name, std::vector<float>& out) override {
        if (tier_ && tier_->gguf_available()) {
            if (tier_->read_tensor(name, out)) return true;
        }
        return inner_->read_tensor(name, out);
    }

    bool read_expert(uint32_t layer, uint32_t idx, ExpertPart part,
                     std::vector<float>& out) override {
        if (tier_ && tier_->gguf_available()) {
            return tier_->read_expert(layer, idx, static_cast<uint32_t>(part), out);
        }
        return inner_->read_expert(layer, idx, part, out);
    }

    bool locate_tensor(const std::string& name, TensorLocation& out) override {
        return inner_->locate_tensor(name, out);
    }
    bool meta_u32(const std::string& key, uint32_t& out) override {
        return inner_->meta_u32(key, out);
    }
    bool meta_f32(const std::string& key, float& out) override {
        return inner_->meta_f32(key, out);
    }
    bool meta_str(const std::string& key, std::string& out) override {
        return inner_->meta_str(key, out);
    }
    bool read_vocab(VocabData& out) override {
        return inner_->read_vocab(out);
    }
    bool read_tensor_raw(const std::string& name, std::vector<uint8_t>& raw,
                          int& quant_type, uint64_t& ne0, uint64_t& rows) override {
        if (tier_ && tier_->gguf_available()) {
            if (tier_->read_tensor_raw(name, raw, quant_type, ne0, rows)) return true;
        }
        return inner_->read_tensor_raw(name, raw, quant_type, ne0, rows);
    }

private:
    ModelReader* inner_;
    HybridTier* tier_;
};

namespace vision { struct VisionGGUFContext; }

struct EngineState {
    ModelMeta meta;
    std::vector<int32_t> tokens;
    KvCache* kv = nullptr;
    ExpertStore* experts = nullptr;
    HybridTier* hybrid = nullptr;
    ModelReader* reader = nullptr;
    desireeia_plan plan;
    LogFn log;
    std::string last_error;
    std::string usage_file;

    // Vision encoder for multimodal models (LLaVA, MiniCPM-V, etc.)
    // Loaded from the same GGUF file when clip.vision.* metadata is present.
    vision::VisionGGUFContext* vision = nullptr;
};

desireeia_ctx* engine_create(const char* model_path, const desireeia_plan& plan, LogFn log);
void engine_destroy(desireeia_ctx* ctx);
bool engine_predict(desireeia_ctx* ctx, const int32_t* tokens, size_t n_tokens, int32_t& out_token);
bool engine_next_token(desireeia_ctx* ctx, int32_t& out_token);
// Conversation session: engine_predict keeps the K/V of the prefix shared
// with the previous call and prefills only the new tail (see EngineContext::
// kv_tokens). reset drops the session; set_session_reuse: 0 = off (old
// always-full-prefill behavior), 1 = exact (default: reuses only prefilled
// positions, output identical to a full prefill), 2 = also decoded tokens;
// last_reused_tokens reports how many prompt tokens the last engine_predict
// took from the cache.
bool engine_session_reset(desireeia_ctx* ctx);
// 0.1.2: cancellation, progress, per-context logger, cache sizing, errors.
void engine_cancel(desireeia_ctx* ctx);
bool engine_was_cancelled(const desireeia_ctx* ctx);
void engine_set_progress(desireeia_ctx* ctx, void (*cb)(uint64_t, uint64_t, void*), void* user);
void engine_set_log(desireeia_ctx* ctx, LogFn log);
bool engine_reserve(desireeia_ctx* ctx, size_t n_positions);
bool engine_trim(desireeia_ctx* ctx);
std::string engine_last_error(const desireeia_ctx* ctx);
// Session persistence: saves the first n_prefix prefilled positions (0 = all
// of them) of the KV cache with their tokens; load restores them, after
// which a prompt starting with the same tokens reuses them instead of
// prefilling (a fixed system prompt costs only the file read). The file
// carries an identity of the model and of the cache layout and is refused
// when either differs. out_tokens: positions restored.
bool engine_session_save(desireeia_ctx* ctx, const char* path, size_t n_prefix, std::string& err);
bool engine_session_load(desireeia_ctx* ctx, const char* path, size_t& out_tokens, std::string& err);
// Same, as a byte image in memory: lets the host encrypt it before it ever
// reaches the disk (the file variants just write/read this image).
size_t engine_session_image_size(desireeia_ctx* ctx, size_t n_prefix);   // 0 = nothing to save
bool engine_session_serialize(desireeia_ctx* ctx, size_t n_prefix, std::vector<uint8_t>& out, std::string& err);
bool engine_session_deserialize(desireeia_ctx* ctx, const uint8_t* data, size_t size, size_t& out_tokens,
                                std::string& err);
bool engine_set_session_reuse(desireeia_ctx* ctx, int mode);
size_t engine_last_reused_tokens(const desireeia_ctx* ctx);
size_t engine_context_size(const desireeia_ctx* ctx);
// The model's own trained/declared max context length (GGUF
// "<arch>.context_length"), 0 if unknown. Informational only - the engine's
// KV cache grows dynamically and is not capped by this value.
uint32_t engine_context_length_trained(const desireeia_ctx* ctx);
// Token-level tool-call constraint (core/tool_grammar.h); empty open_tag
// turns it off.
// JSON-schema constraint on the whole output; an empty schema turns it off. false + error when the schema is unusable.
bool engine_set_json_schema(desireeia_ctx* ctx, const std::string& schema, std::string& error);
// Speculative decoding from the text itself: 0 turns it off, else the longest guess tried per round.
bool engine_set_speculation(desireeia_ctx* ctx, int32_t max_draft);
bool engine_speculation_info(desireeia_ctx* ctx, uint64_t& rounds, uint64_t& proposed, uint64_t& accepted);
// Teacher-forced log-probability (and entropy, nats) of tokens[from .. n) given what precedes them.
bool engine_score_tokens(desireeia_ctx* ctx, const int32_t* tokens, size_t n, size_t from, float* out_logprob, float* out_entropy);
bool engine_set_logit_bias(desireeia_ctx* ctx, const int32_t* ids, const float* bias, size_t n);
bool engine_set_tool_constraint(desireeia_ctx* ctx, const std::string& open_tag, const std::string& close_tag,
                                const std::vector<std::string>& tool_names);
// Full OpenAI-shaped messages (tool role, assistant tool_calls) and tool
// definitions as JSON, rendered through the model's own template.
bool engine_apply_chat_template_json(const desireeia_ctx* ctx, const std::string& messages_json,
                                     const std::string& tools_json, bool add_assistant, std::string& out);
bool engine_tokenize(desireeia_ctx* ctx, const std::string& text, bool add_bos, std::vector<int32_t>& out_ids);
bool engine_token_piece(desireeia_ctx* ctx, int32_t id, std::string& out);
// which: 0=BOS 1=EOS 2=UNK 3=PAD (desireeia_special_token in abi.h).
bool engine_special_token_id(const desireeia_ctx* ctx, int which, int32_t& out_id);
// true if `id` is an end-of-generation token (EOS, <end_of_turn>, ...).
bool engine_is_eog_token(const desireeia_ctx* ctx, int32_t id);

// BERT (encoder-only, ArchKind::Bert): per-token embedding for the whole
// sequence in a single call (no state between calls, unlike
// engine_predict/engine_next_token). out_embd filled with
// n_tokens*embd_dim floats; out_embd_dim receives the model's embedding
// width (so the caller can find the per-token boundaries).
// false if the loaded model is not a BERT encoder (DESIREEIA_ERR_NOT_SUPPORTED
// in the ABI) or if ctx/tokens are not valid.
bool engine_embed(desireeia_ctx* ctx, const int32_t* tokens, size_t n_tokens,
                   std::vector<float>& out_embd, uint32_t& out_embd_dim);

// Decision model (a directory holding an encoder plus a typed decision
// head, see models/decision_model.h): runs a JSON request of typed
// questions over a state and returns the JSON answers. false when the
// loaded model is not a decision model (DESIREEIA_ERR_NOT_SUPPORTED in the
// ABI, signalled by supported=false) or when the request is invalid
// (error describes why).
bool engine_decide(desireeia_ctx* ctx, const std::string& request_json,
                   std::string& response_json, std::string& error, bool& supported);

// Sampling (see core/sampler.h and desireeia_sampling in abi.h).
bool engine_set_sampling(desireeia_ctx* ctx, const desireeia_sampling& params);
bool engine_get_sampling(const desireeia_ctx* ctx, desireeia_sampling& out);
bool engine_set_sampling_ext(desireeia_ctx* ctx, const desireeia_sampling_ext& params);
bool engine_get_sampling_ext(const desireeia_ctx* ctx, desireeia_sampling_ext& out);
bool engine_set_reasoning_budget(desireeia_ctx* ctx, int32_t max_tokens, const std::string& open_tag,
                                 const std::string& close_tag);
bool engine_set_confidence_tracking(desireeia_ctx* ctx, bool enabled);
bool engine_get_token_stats(const desireeia_ctx* ctx, float& logprob, float& entropy, float& max_prob);
// The k most likely tokens of the last drawn token (needs confidence tracking). k = 0 turns it off.
bool engine_set_top_candidates(desireeia_ctx* ctx, int32_t k);
bool engine_get_top_candidates(const desireeia_ctx* ctx, int32_t* ids, float* logprobs, int32_t capacity, int32_t& n);
// Prefix store: K/V of earlier prompts kept in host memory (budget 0 = off).
bool engine_set_prefix_cache(desireeia_ctx* ctx, uint64_t budget_bytes, int32_t min_tokens);
// The kept prompts on disk (one file each) and back; load needs the store switched on (its budget caps what is read).
bool engine_prefix_cache_save(desireeia_ctx* ctx, const char* dir, int32_t& written, std::string& err);
bool engine_prefix_cache_load(desireeia_ctx* ctx, const char* dir, int32_t& loaded, std::string& err);
bool engine_prefix_cache_info(desireeia_ctx* ctx, uint64_t& bytes, int32_t& entries, uint64_t& hits, uint64_t& restored_tokens);
// Attention probe: where the model looked when it decoded the last token (see desireeia_set_attention_probe).
bool engine_set_attention_probe(desireeia_ctx* ctx, bool enabled);
bool engine_attention_shape(desireeia_ctx* ctx, uint32_t& layers, uint32_t& heads, uint32_t& positions, uint32_t& total);
bool engine_attention_read(desireeia_ctx* ctx, uint32_t layer, int32_t head, float* out, int32_t capacity, int32_t& n);

// LoRA adapters (Recover-LoRA). Forwards to IForwardEngine::load_lora/
// clear_lora — DESIREEIA_ERR_NOT_SUPPORTED-equivalent (returns false) for
// models with no generative forward engine (BERT encoders) or one that
// doesn't implement it (see forward_iface.h's default).
bool engine_load_lora(desireeia_ctx* ctx, const char* lora_gguf_path, float scale, std::string& err);
bool engine_clear_lora(desireeia_ctx* ctx);

// Prerouter routing prediction. Same not-supported-by-default contract as
// the LoRA calls above (see forward_iface.h).
bool engine_load_prerouter(desireeia_ctx* ctx, const char* path, std::string& err);
bool engine_clear_prerouter(desireeia_ctx* ctx);
bool engine_set_prerouter_heuristic(desireeia_ctx* ctx, bool enabled);

// Chat template (see core/chat_template.h). Applies the format detected
// at model load time to the messages passed in, producing the text to
// tokenize. Returns false only if ctx is invalid: an unrecognized format
// still falls back to ChatML (never an error).
bool engine_apply_chat_template(const desireeia_ctx* ctx,
                                const char** roles, const char** contents, size_t n_messages,
                                bool add_assistant, std::string& out);

DESIREEIA_INTERNAL int quantized_matmul(const std::vector<float>& a, const std::vector<float>& b,
                     size_t M, size_t K, size_t N, std::vector<float>& out);

// Prefill attention on the CPU over a Q8_0 KV cache (core/attn_cpu.cpp):
// q_all/out [n_tok][q_dim], K/V rows at base + pos*pos_bytes + kv_head*row_bytes,
// n_swa 0 = full causal attention. DESIREEIA_ERR_NOT_SUPPORTED when head_dim
// is not a multiple of 32.
DESIREEIA_INTERNAL int attention_prefill_cpu_q8(const float* q_all, float* out, uint32_t n_tok, uint32_t n_head,
                                                uint32_t hpk, uint32_t hd, uint32_t q_dim, const uint8_t* kbase,
                                                const uint8_t* vbase, size_t row_bytes, size_t pos_bytes,
                                                uint32_t pos0, uint32_t n_swa, float inv_d);

DESIREEIA_INTERNAL void quantize_q8_0(const float* src, size_t n, std::vector<int8_t>& q,
                   std::vector<float>& scales, std::vector<uint8_t>& signs);

// y = W * x, with W as raw Q4_0 rows (not dequantized: 18 bytes per
// 32-weight block) and x quantized internally into int8 Q8_0-style blocks
// (activation), int4xint8 dot product. Avoids ever materializing W in
// float. rows = W's rows (output dimension), cols = columns (input
// dimension, must be a multiple of 32). y must have room for `rows`
// elements.
DESIREEIA_INTERNAL int matmul_q4_0(const uint8_t* q4_data, size_t rows, size_t cols,
                                 const float* x, float* y);

// Like matmul_q4_0 but for Q8_0: no nibble to unpack, the weights are
// already int8 (32-wide blocks, 1 fp16 scale per block) — direct dot
// product with the activation, also quantized Q8_0, same scheme. Added
// because it was discovered via the profiler (Phase 9): Q8_0 tensors
// (e.g. Qwen2.5-Coder in Q8_0) were falling back to the float path
// (matmul_f32, ~3x slower), no dedicated kernel existed. cols must be a
// multiple of 32.
DESIREEIA_INTERNAL int matmul_q8_0(const uint8_t* q8_data, size_t rows, size_t cols,
                                 const float* x, float* y);

constexpr size_t kHyStreamBlock = 2048;    // tokens of a prompt block when experts pass through the device
// Device format code of Q8_0 as it is in the file, scale and weights together: experts only. Elsewhere Q8_0 is 0, in two buffers.
#define DESIREEIA_CUDA_FMT_Q8_0_FILE 16
// Who enters and who leaves the slots of a layer.
struct HySwap { uint32_t layer, in, out; };
// The experts as the device engine sees them: their bytes, which of them have a slot in VRAM, and the CPU for the others.
struct HyExpertHost {
    virtual ~HyExpertHost() = default;
    // part: 0 gate, 1 up, 2 down
    virtual int code(uint32_t layer, int part) const = 0;          // device format, 0 when it has none
    virtual const uint8_t* bytes(uint32_t layer, uint32_t e, int part, size_t& n) const = 0;
    virtual void set_slots(uint64_t total) = 0;
    // Touches every expert in the background, if they all fit in memory: the first prompts would pay for it otherwise.
    virtual void warm() = 0;
    virtual uint32_t quota(uint32_t layer) const = 0;
    virtual bool used(uint32_t layer, uint32_t e, uint32_t times) = 0;   // true: it gets a slot from now on
    virtual void forget(uint32_t layer, uint32_t e) = 0;                 // it did not get there
    virtual void withhold(uint32_t layer, uint32_t slots) = 0;           // that many slots of the quota are not there for now
    // An expert just routed that has no slot: true when it takes that of `out`, used clearly less, from now on.
    virtual bool replaces(uint32_t layer, uint32_t e, uint32_t& out) = 0;
    virtual void fade() = 0;                                             // once per step
    // The experts without a slot that the layer has used most lately, `most` at the most, best first.
    virtual std::vector<uint32_t> likely(uint32_t layer, size_t most) const = 0;
    virtual void want(uint32_t layer, const uint32_t* experts, size_t n) = 0;
    // After a block of n tokens, `counts` of them for each expert: who should be resident now, already so in the table.
    virtual std::vector<HySwap> settle(uint32_t layer, const uint32_t* counts, size_t n) = 0;
    // Experts on the CPU, y [tokens][n_embd] += weight * expert(x [tokens][n_embd]). The same threads first run
    // before(0) to before(n_before - 1): work somebody else is waiting for.
    struct Job { uint32_t expert; const uint32_t* tokens; const float* weights; uint32_t n; };
    virtual void host_sum(uint32_t layer, const float* x, const Job* jobs, size_t n_jobs, float* y,
                          const std::function<void(size_t)>& before = {}, size_t n_before = 0) = 0;
};

// The largest logits of a token, in no order.
struct HyBest { std::vector<int32_t> ids; std::vector<float> values; };

#ifdef DESIREEIA_CUDA_ENABLED
// CUDA backend (see docs/CUDAPiano.md and src/cuda/backend_cuda.cu).
// matmul_q8_0_cuda: same contract/same math as matmul_q8_0, executed on
// device, uploading the ENTIRE weight matrix on every call — measured 28x
// slower than the CPU (see log in CUDAPiano.md), kept only as a fallback
// for tensors outside the persistent weight cache.
DESIREEIA_INTERNAL int matmul_q8_0_cuda(const uint8_t* q8_data, size_t rows, size_t cols,
                                      const float* x, float* y);

// Device-resident Q8_0 weights: uploaded ONCE (when the tensor enters the
// persistent weight cache, see DenseForward::load_matrix), then reused for
// the whole session by matmul_q8_0_cuda_resident instead of being
// reloaded on every token. Returns false if the device allocation/upload
// fails (out_d_qs/out_d_scale stay nullptr); the pointers must be freed
// with cuda_free_device when the tensor leaves the cache.
DESIREEIA_INTERNAL bool matmul_q8_0_cuda_upload_weights(const uint8_t* q8_data, size_t rows, size_t cols,
                                                       void** out_d_qs, void** out_d_scale);

// Formats the CUDA backend can decode directly in VRAM, kept as small
// integers so the header does not have to depend on MatVecFormat.
#define DESIREEIA_CUDA_FMT_Q4_0 1
#define DESIREEIA_CUDA_FMT_Q4_1 2
#define DESIREEIA_CUDA_FMT_Q5_0 3
#define DESIREEIA_CUDA_FMT_Q5_1 4
#define DESIREEIA_CUDA_FMT_Q4_K 5
#define DESIREEIA_CUDA_FMT_Q5_K 6
#define DESIREEIA_CUDA_FMT_Q6_K 7
#define DESIREEIA_CUDA_FMT_IQ2_XXS 8
#define DESIREEIA_CUDA_FMT_IQ2_XS 9
#define DESIREEIA_CUDA_FMT_IQ2_S 10
#define DESIREEIA_CUDA_FMT_IQ3_XXS 11
#define DESIREEIA_CUDA_FMT_IQ3_S 12
#define DESIREEIA_CUDA_FMT_IQ4_XS 13
#define DESIREEIA_CUDA_FMT_IQ4_NL 14
#define DESIREEIA_CUDA_FMT_F32 15

// Uploads a weight matrix in whatever representation its format wants:
// K-quants keep their native packed blocks (out_d_scale stays null), Q8_0
// goes through matmul_q8_0_cuda_upload_weights above.
DESIREEIA_INTERNAL bool cuda_upload_weights(int format, const uint8_t* data, size_t rows, size_t cols,
                                           void** out_d_qs, void** out_d_scale);
DESIREEIA_INTERNAL int matmul_kquant_cuda_resident(int format, const void* d_w, size_t rows, size_t cols,
                                                  const float* x, float* y);
// Several resident matrices read the SAME activation (q/k/v, gate/up): one upload, one quantization, one synchronisation.
struct CudaKQuantJob { int format; const void* d_w; size_t rows; float* y; };
DESIREEIA_INTERNAL int matmul_kquant_cuda_resident_same_x(const CudaKQuantJob* jobs, size_t n, size_t cols, const float* x);
// Batched (prefill) form: n_tok activation columns in one episode, each
// weight read once for all of them instead of once per column. y is
// [token][row]. Returns NOT_SUPPORTED for formats without a batched
// kernel, so the caller falls back to its per-column path.
// Same result for any format the tensor-core path covers (d_scale: Q8_0 only, else null).
DESIREEIA_INTERNAL int matmul_gemm_cuda_batch(int format, const void* d_w, const void* d_scale, size_t rows,
                                             size_t cols, const float* x, size_t n_tok, float* y);
DESIREEIA_INTERNAL int matmul_kquant_cuda_batch(int format, const void* d_w, size_t rows, size_t cols,
                                               const float* x, size_t n_tok, float* y);
// Prefill attention for a whole batch: one block per (token, head) pair,
// reading the device KV cache the per-token preparation loop has already
// filled. q_all and out_all are [token][q_dim] on the host. Pass n_swa = 0
// on layers without a sliding window. Returns NOT_SUPPORTED when the shape
// doesn't fit, leaving the caller on its CPU path.
DESIREEIA_INTERNAL int cuda_attention_batch(const float* q_all, float* out_all,
                                           uint32_t n_tokens, uint32_t n_head,
                                           uint32_t heads_per_kv, uint32_t head_dim,
                                           uint32_t q_dim, size_t row_bytes,
                                           size_t pos_bytes, size_t layer_off,
                                           uint32_t col0, uint32_t n_swa);
DESIREEIA_INTERNAL void cuda_free_device(void* p);
DESIREEIA_INTERNAL void cuda_backend_shutdown();
DESIREEIA_INTERNAL int cuda_head_forward(int format, const void* d_qs, const void* d_scale, const float* norm_w,
                                         size_t n_embd, float eps, size_t rows, float* y);
DESIREEIA_INTERNAL int cuda_fetch_x(float* dst, size_t n);
// cuda_head_forward keeping only the kk largest logits (kk <= 256): ids and
// values, largest first, lower id first on ties.
DESIREEIA_INTERNAL int cuda_head_forward_topk(int format, const void* d_qs, const void* d_scale, const float* norm_w,
                                              size_t n_embd, float eps, size_t rows, uint32_t kk,
                                              int32_t* ids, float* vals);
// Pipelined decode: the next token is drawn on the device, where the next
// step's embedding reads it, so the host never sits between two tokens.
// The draw replicates Sampler::sample_candidates step by step; `u` is the
// uniform number the host sampler would have drawn (generate_canonical of
// the same generator), so the random sequence is the one of the host path.
struct CudaSampleArgs {
    float temperature; int32_t top_k; float top_p;
    float penalty_repeat; float penalty_freq; float penalty_present; int32_t penalty_last_n;
    uint32_t kk;          // candidates taken from the logits (superset of what the draw needs)
    float logit_scale;    // applied to the candidates when non-zero, as the host path does
    float u;              // uniform draw in [0, 1) for temperature > 0
    int append_input;     // append the step's input token (on the device) to the history first
    uint32_t slot;        // readback slot (0..3) the drawn token is copied to
};
// Head + top-k + draw, queued behind the step's layers; no synchronisation.
DESIREEIA_INTERNAL int cuda_head_forward_sample(int format, const void* d_qs, const void* d_scale, const float* norm_w,
                                                size_t n_embd, float eps, size_t rows, const CudaSampleArgs& s);
// Waits for the token drawn into `slot` and returns it.
DESIREEIA_INTERNAL int cuda_sample_wait(uint32_t slot, int32_t& token);
// Replaces the device history the penalties read with the last `n` tokens.
DESIREEIA_INTERNAL int cuda_sample_history(const int32_t* hist, size_t n);
DESIREEIA_INTERNAL int matmul_q8_0_cuda_resident(const void* d_qs, const void* d_scale, size_t rows, size_t cols,
                                                const float* x, float* y);

// Group of matvecs that share the SAME activation (Q/K/V read attn_norm's
// output, gate/up read ffn_norm's). Running them one at a time costs a
// synchronization each: here the activation is quantized and uploaded
// ONCE, n kernels are launched on the same stream, and there's ONLY ONE
// synchronization at the end. With 252 matvecs per token, the fixed
// per-call latency (~40 us, measured) is one of the dominant costs, so
// reducing the NUMBER of synchronizations matters more than making the
// single kernel faster.
struct CudaQ80Job {
    const void* d_qs;   // weights already on device (MatVec::cuda_qs)
    const void* d_scale;
    size_t rows;
    float* y;           // host destination
};
DESIREEIA_INTERNAL int matmul_q8_0_cuda_resident_group(const CudaQ80Job* jobs, size_t n,
                                                      size_t cols, const float* x);

// Gated FFN block entirely on device: up and gate, activation (act_gelu=0
// -> silu, 1 -> gelu tanh, the same two variants as the CPU path), Q8_0
// requantization of the intermediate, and the down projection. One single
// H2D, one D2H, one synchronization. The intermediate (n_ff elements)
// never comes back to the host: it's born and dies inside the FFN.
DESIREEIA_INTERNAL int matmul_q8_0_cuda_ffn_gated(const void* d_up_qs, const void* d_up_scale,
                                                 const void* d_gate_qs, const void* d_gate_scale,
                                                 const void* d_down_qs, const void* d_down_scale,
                                                 size_t n_ff, size_t n_embd,
                                                 const float* x, float* out, int act_gelu);

// --- KV cache on device (mirror of k_cache_/v_cache_) ---
// Same layout as the host, [layer][pos][kv_head][head_dim]: the device
// copy is written at the single existing write point
// (DenseForward::write_kv_cache), so it can never diverge regardless of
// which path (prefill, decode, CPU fallback) produced k and v.
DESIREEIA_INTERNAL bool cuda_kv_cache_reserve(size_t total_bytes);
// Frees the device KV cache (desireeia_trim_cache).
DESIREEIA_INTERNAL void cuda_kv_cache_release();

// A model split across GPUs: one slot per share, each with its device. Weights
// are uploaded on the current slot and later calls follow them there. The KV
// bounds (n + 1 byte offsets) say which part of the cache each slot holds.
DESIREEIA_INTERNAL void cuda_slots_configure(const int* devices, int n);
DESIREEIA_INTERNAL int cuda_slots_max();
DESIREEIA_INTERNAL void cuda_slot_use(int slot);
DESIREEIA_INTERNAL void cuda_kv_set_bounds(const size_t* bounds, int n);
// GPUs visible to the engine, and one's name/memory/capability.
DESIREEIA_INTERNAL int32_t cuda_gpu_count();
DESIREEIA_INTERNAL bool cuda_probe_gpu(int32_t index, char* name, size_t name_len, uint64_t& total,
                                        uint64_t& free_bytes, int32_t& cc_major, int32_t& cc_minor,
                                        int32_t& sms);
DESIREEIA_INTERNAL bool cuda_kv_cache_upload(const void* k_host, const void* v_host,
                                            size_t total_bytes);
// Pulls the device cache back to the host. Required before any host-side
// re-layout of the cache, because the whole-layer fused path writes the KV
// cache on device only and leaves the host copy stale.
DESIREEIA_INTERNAL bool cuda_kv_cache_download(void* k_host, void* v_host,
                                              size_t total_bytes);
DESIREEIA_INTERNAL bool cuda_kv_cache_write(size_t byte_off, const void* k, const void* v,
                                           size_t bytes);
// Moves `bytes` inside the device cache (the two ranges may overlap), for K and V alike.
DESIREEIA_INTERNAL bool cuda_kv_cache_move(size_t dst_off, size_t src_off, size_t bytes);

// Gemma 4 whole-token device episode (backend_cuda.cu, models/gemma4_forward.cpp).
struct G4DevMat { int format = 0; const void* d_w = nullptr; uint32_t rows = 0, cols = 0; };
struct G4DevLayer {
    G4DevMat wq, wk, wv, wo, gate, up, down, ple_gate, ple_proj;
    bool owns = false, has_v = false, swa = false, use_factors = false;
    uint32_t hd = 0, nh = 0, nk = 0, ff = 0, rot = 0, cap = 0, n_swa = 0, src = 0;
    float base = 0.0f, out_scale = 1.0f;
    float *d_attn_norm = nullptr, *d_q_norm = nullptr, *d_k_norm = nullptr, *d_post_attn = nullptr, *d_ffn_norm = nullptr,
          *d_post_ffn = nullptr, *d_ple_post = nullptr;
};
DESIREEIA_INTERNAL bool g4_dev_init(uint32_t n_layers, uint32_t E, uint32_t P, uint32_t n_vocab, float eps, float softcap,
                                    uint32_t cap_global, uint32_t max_cols, uint32_t max_q, uint32_t max_ff, uint32_t max_kv,
                                    const G4DevMat& head, const float* out_norm, const float* factors, size_t n_factors);
DESIREEIA_INTERNAL bool g4_dev_set_layer(uint32_t l, const G4DevLayer& in, const float* attn_norm, const float* q_norm,
                                         const float* k_norm, const float* post_attn, const float* ffn_norm, const float* post_ffn,
                                         const float* ple_post);
DESIREEIA_INTERNAL int g4_dev_token(const float* x_in, const float* ple_in, uint32_t pos, float* logits_out);
DESIREEIA_INTERNAL void g4_dev_free();
// Hybrid engine on the device (cuda/hybrid_dev.inl, models/hybrid_forward.cpp). format 0 is Q8_0, with its scales apart.
// format -1: w is a float matrix in host memory, copied by hy_dev_open.
struct HyMat { int format = 0; const void* w = nullptr; const void* scale = nullptr; uint32_t rows = 0, cols = 0; };
struct HyConfig {
    uint32_t n_vocab = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    uint32_t conv_kernel = 0, state_size = 0, k_heads = 0, v_heads = 0, inner = 0;
    float eps = 0.0f, rope_base = 0.0f;
    // several streams per token (0: one), experts, selective attention, n-gram embedding
    uint32_t streams = 0, mix_rank = 0, n_expert = 0, n_used = 0, n_ff_expert = 0;
    uint32_t idx_heads = 0, idx_dim = 0, pool = 0, top_k = 0, ngram = 0, ngram_taps = 0, ngram_cols = 0;
    float weight_scale = 0.0f;
    // The usual mixture of experts: one stream, norms and residuals in place of the mixers, attention without a gate.
    bool plain = false;
    bool full_norm = false;            // the norms of queries and keys span all the heads
    bool raw_weights = false;          // the weights of the chosen experts are not brought to a sum of one
    bool sigmoid_router = false;       // each expert is scored by itself
};
struct HyMix { HyMat down, inject, up; const float* norm = nullptr; bool joined = false; };
struct HyLayer {                       // the vectors are host memory, copied by hy_dev_open
    bool recurrent = false;
    HyMat gate, up, down, out, qkv, z, beta, alpha, q, k, v;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *conv = nullptr, *dt = nullptr, *a = nullptr, *ssm_norm = nullptr,
                *q_norm = nullptr, *k_norm = nullptr;
    bool joined = false;               // qkv holds qkv and z, beta holds beta and alpha
    HyMix attn_mix, ffn_mix;
    HyMat router, shared_gate, index_q, index_k, ngram_key, ngram_value;
    const float *q_bias = nullptr, *k_bias = nullptr, *v_bias = nullptr;   // optional
    const float* router_bias = nullptr;                                    // host memory: moves the choice, not the weights
    const float *index_q_norm = nullptr, *index_k_norm = nullptr, *ngram_norm_key = nullptr, *ngram_norm_query = nullptr,
                *ngram_norm_conv = nullptr, *ngram_conv = nullptr;
};
struct HyDev;
// What surrounds the block that guesses the token after the next: it reads the streams of a position joined with the embedding of
// the token that follows. The block itself is the last of the layers.
struct HyDraft { HyMat join; const float *token_norm = nullptr, *stream_norm = nullptr; HyMix head; };
DESIREEIA_INTERNAL HyDev* hy_dev_open(const HyConfig& c, const std::vector<HyLayer>& layers, const HyMat& head, const float* out_norm,
                                      const HyMix* head_mix = nullptr, HyExpertHost* experts = nullptr, const HyDraft* draft = nullptr);
// Guessing with that block, `past` tokens being in the cache. First: the first position it has still to read, `past` when it cannot
// guess. Then a call for positions [at, at + n), the last of them past - 1, with the embeddings of the tokens that follow each;
// and, `chained`, one more token at a time, each after the one just guessed. sure: the probability the block gives its guess.
DESIREEIA_INTERNAL size_t hy_dev_draft_from(HyDev* d, size_t past);
DESIREEIA_INTERNAL bool hy_dev_draft(HyDev* d, const float* rows, size_t n, size_t at, bool chained, uint32_t words, int32_t& token, float& sure);
// The n-gram rows of the tokens of the next call. With `later` they need not be there yet: it is called, once, when the first
// layer that uses them is reached, and returns when they are.
DESIREEIA_INTERNAL void hy_dev_embedded(HyDev* d, const float* rows, std::function<void()> later = {});
// Whether hy_dev_candidates can answer for kk tokens.
DESIREEIA_INTERNAL bool hy_dev_short_head(const HyDev* d, uint32_t kk);
DESIREEIA_INTERNAL void hy_dev_close(HyDev* d);
DESIREEIA_INTERNAL void hy_dev_reset(HyDev* d);
DESIREEIA_INTERNAL bool hy_dev_save(HyDev* d, size_t slot);
DESIREEIA_INTERNAL bool hy_dev_load(HyDev* d, size_t slot);
constexpr size_t kHyGuess = 16;          // a token and fifteen guesses
DESIREEIA_INTERNAL bool hy_dev_note(HyDev* d);
DESIREEIA_INTERNAL bool hy_dev_replay(HyDev* d, size_t keep);
DESIREEIA_INTERNAL int hy_dev_block(HyDev* d, const float* x, size_t n, size_t past, bool all, float* logits,
                                    size_t cut, size_t slot);
// Earlier positions where the text was like that of the next block: their experts are likely to serve again. Empty: no idea.
DESIREEIA_INTERNAL void hy_dev_resembling(HyDev* d, const std::vector<int32_t>& at);
// A block of guessed tokens, after hy_dev_note. 1: the `wanted` largest logits of each token, or a few more, in no order.
// 2: all of them in `full`, for wanted = 0 or when the largest are too many. -1: failed.
DESIREEIA_INTERNAL int hy_dev_guess(HyDev* d, const float* x, size_t n, size_t past, uint32_t wanted, std::vector<HyBest>& best,
                                    std::vector<float>& full);
DESIREEIA_INTERNAL int hy_dev_candidates(HyDev* d, const float* x, size_t past, uint32_t kk, std::vector<int32_t>& ids,
                                         std::vector<float>& values, std::vector<float>& full);
DESIREEIA_INTERNAL uint64_t hy_dev_bytes(const HyDev* d);
// Room for that many positions in the key/value cache; 0 gives all of it back. `used` positions are kept.
DESIREEIA_INTERNAL bool hy_dev_reserve(HyDev* d, size_t positions, size_t used);
// The first n positions of a layer's cache, FP16 [position][kv heads][head_dim], to host memory or from it. Waits.
DESIREEIA_INTERNAL bool hy_dev_cache(HyDev* d, uint32_t layer, size_t n, uint16_t* k, uint16_t* v, bool write);
// Drops every captured graph (another model is taking over the device).
DESIREEIA_INTERNAL void cuda_drop_graphs();
// Only what holds the offsets of the KV cache: the norms and biases of the layers stay.
DESIREEIA_INTERNAL void cuda_drop_kv_offsets();
// Tells the decode attention which kernel to use for the next step: grouped (long contexts) or per head (short ones).
DESIREEIA_INTERNAL void cuda_set_attention_long(bool long_context);
// Device -> host for a byte range (waits): snapshot of the first positions of each layer without moving the rest.
DESIREEIA_INTERNAL bool cuda_kv_cache_read(size_t byte_off, void* k, void* v, size_t bytes);

// Causal attention (GQA) + output projection in a single episode: q goes
// up once, attention reads the KV cache already on device and its output
// feeds wo's matvec without returning to the host. Only proj comes down.
// Arguments for the fused attention episode: Q/K/V projections, biases,
// RoPE, KV-cache write, attention and output projection, all on device,
// with a single host synchronisation. Weight pointers are the resident
// device copies (MatVec::cuda_qs / cuda_scale). Bias pointers may be null.
struct CudaQkvAttnArgs {
    const void* wq_qs; const void* wq_scale;
    const void* wk_qs; const void* wk_scale;
    const void* wv_qs; const void* wv_scale;
    const void* wo_qs; const void* wo_scale;
    const float* bq; const float* bk; const float* bv;   // optional
    const float* attn_in;      // host, n_embd (already normalised)
    const float* rope_cache;   // host, n_rot; null disables RoPE
    float* proj;               // host, n_embd (output)
    uint8_t* host_k_row;       // host KV cache slot for this position
    uint8_t* host_v_row;       // kept in sync with the device copy
    size_t n_embd; size_t q_dim; size_t kv_dim;
    uint32_t n_head; uint32_t n_head_kv; uint32_t heads_per_kv;
    uint32_t head_dim; uint32_t n_rot;
    size_t kv_layer_off;       // byte offset of this layer in the KV cache
    uint32_t cc_start; uint32_t pos;
};
DESIREEIA_INTERNAL int cuda_qkv_attention_out(const CudaQkvAttnArgs& args);

// A whole dense layer on device, captured once per layer as a CUDA graph:
// norms, Q/K/V, RoPE, KV write, attention, output projection, both
// residuals and the gated feed-forward. Only x goes up and only the new x
// comes down. One submission and one synchronisation per layer.
struct CudaLayerArgs {
    const void* wq_qs; const void* wq_scale;
    const void* wk_qs; const void* wk_scale;
    const void* wv_qs; const void* wv_scale;
    const void* wo_qs; const void* wo_scale;
    const void* wgate_qs; const void* wgate_scale;
    const void* wup_qs; const void* wup_scale;
    const void* wdown_qs; const void* wdown_scale;
    // Optional per-head attention gate (one matrix ROW per head). Null
    // when the architecture has none, which is every architecture but the
    // hybrid sliding-window one.
    const void* wag_qs; const void* wag_scale;
    const float* bq; const float* bk; const float* bv;   // optional
    const float* attn_norm_w; const float* ffn_norm_w;
    // Optional per-layer norms: QK-norm on Q and K before RoPE, and the
    // sandwich norms applied to the attention and FFN outputs before their
    // residuals. Null when the architecture does not use them.
    const float* q_norm_w; const float* k_norm_w;
    const float* post_attn_norm_w; const float* post_ffn_norm_w;
    const float* x;            // host, n_embd (layer input)
    const float* rope_cache;   // host, n_rot; null disables RoPE
    float* x_out;              // host, n_embd (layer output)
    size_t n_embd; size_t q_dim; size_t kv_dim; size_t n_ff;
    uint32_t n_head; uint32_t n_head_kv; uint32_t heads_per_kv;
    uint32_t head_dim; uint32_t n_rot;
    size_t kv_layer_off;
    uint32_t cc_start; uint32_t pos;
    float rms_eps; int act_gelu;
    // Per-matrix device format id (0 = Q8_0, otherwise DESIREEIA_CUDA_FMT_*).
    // Models mix formats — a Q4_K_M file typically has Q4_K for most
    // tensors and Q6_K for a few — so each matrix carries its own.
    int fmt_q; int fmt_k; int fmt_v; int fmt_o;
    int fmt_gate; int fmt_up; int fmt_down; int fmt_ag;
    // x is uploaded only for the first layer of a token and downloaded
    // only after the last: in between it stays on device, so the layers
    // chain with a single synchronisation per token.
    int upload_x; int download_x;
    // Set when this layer's pos/cc_start and RoPE table must be sent:
    // once per token for a uniform model, per layer when sliding-window
    // layers give different windows or RoPE bases.
    int upload_dyn;
    // Models whose layers differ in window or RoPE base: the pos/cc_start
    // pairs ([n_slots][2]) and RoPE tables ([n_slots][rope_stride]) of ALL
    // layers, sent once with the first layer; this layer reads slot
    // layer_slot. Null keeps the single shared slot above.
    const uint32_t* dyn_all; const float* rope_all;
    uint32_t n_slots; uint32_t rope_stride; uint32_t layer_slot;
    // With upload_x: build x on the device from the token the previous step
    // drew (pipelined decode) instead of copying a.x. Embedding rows in the
    // format fmt_embd (0 = Q8_0: int8 [rows][n_embd], fp16 scales
    // [rows][n_embd/32]), times embd_mul when that is non-zero.
    int x_from_token; int fmt_embd;
    const void* embd_qs; const void* embd_scale; float embd_mul;
    // Layers of the token when all of them run on this device and none can leave it (pipelined decode); 0 otherwise.
    // Their graphs are then launched as one with the first layer, and the calls of the others only keep count.
    uint32_t n_run;
};
// Whether x_from_token can read an embedding table of this format.
DESIREEIA_INTERNAL bool cuda_embeds(int fmt, size_t n_embd);
DESIREEIA_INTERNAL int cuda_layer_forward(const CudaLayerArgs& args);

// Same layer as CudaLayerArgs, for n_tok consecutive tokens of a prefill
// chunk at positions [pos0, pos0 + n_tok). The prefill runs LAYER BY
// LAYER: every chunk of the prompt through layer l, then layer l+1. The
// whole prompt's activations (x/x_out, [n_total][n_embd]) stay on device:
// upload_x on the first call, download_x on the last. The chunk is rows
// [x_row0, x_row0 + n_tok) of them. rope_caches is [n_total][n_rot] (null
// disables RoPE), sent when upload_rope is set. prepare_weights (first
// chunk of each layer) expands the layer's matrices for the tensor cores
// once for the whole prompt. host_kcache/host_vcache receive the KV rows
// written, so the host copy of the cache never goes stale.
struct CudaLayerBatchArgs {
    const void* wq_qs; const void* wq_scale;
    const void* wk_qs; const void* wk_scale;
    const void* wv_qs; const void* wv_scale;
    const void* wo_qs; const void* wo_scale;
    const void* wgate_qs; const void* wgate_scale;
    const void* wup_qs; const void* wup_scale;
    const void* wdown_qs; const void* wdown_scale;
    const void* wag_qs; const void* wag_scale;
    const float* bq; const float* bk; const float* bv;
    const float* attn_norm_w; const float* ffn_norm_w;
    const float* q_norm_w; const float* k_norm_w;
    const float* post_attn_norm_w; const float* post_ffn_norm_w;
    const float* x;            // host, [n_total][n_embd] (first call)
    float* x_out;              // host, [n_total][n_embd] (last call)
    uint32_t x_out_row0;       // last call: rows before this one are not downloaded
    const float* rope_caches;  // host, [n_total][n_rot]; null disables RoPE
    void* host_kcache; void* host_vcache;   // host KV cache base (mirror target)
    size_t n_embd; size_t q_dim; size_t kv_dim; size_t n_ff;
    uint32_t n_head; uint32_t n_head_kv; uint32_t heads_per_kv;
    uint32_t head_dim; uint32_t n_rot;
    size_t kv_layer_off;
    uint32_t pos0; uint32_t n_tok; uint32_t n_swa;   // n_swa = 0 on full-attention layers
    uint32_t x_row0; uint32_t n_total;              // chunk offset in the prompt, prompt length
    float rms_eps; int act_gelu;
    int fmt_q; int fmt_k; int fmt_v; int fmt_o;
    int fmt_gate; int fmt_up; int fmt_down; int fmt_ag;
    int upload_x; int download_x; int upload_rope; int prepare_weights;
    // With upload_x: the tokens [n_total] whose embeddings are x, read on the device from the table (as CudaLayerArgs has it)
    // instead of copying a.x. Null: a.x.
    const int32_t* ids;
    const void* embd_qs; const void* embd_scale; int fmt_embd; float embd_mul;
    // Last call of a block that others follow: nothing comes back. Waits for the block before, so that one is queued at most.
    int tail;                 // the last layer, when not all of its rows are read: 1 only the last row of the block is, 2 none (0: all)
    int pace;
    // Which of up to 4 device RoPE tables this layer uses: a model that
    // alternates bases (local/global layers) builds and sends each distinct
    // table once per prompt instead of at every change.
    int rope_slot;
};
DESIREEIA_INTERNAL int cuda_layer_forward_batch(const CudaLayerBatchArgs& args);
DESIREEIA_INTERNAL int cuda_prefill_chunk_tokens();

// Attention probe (diagnostics): raw decode scores per [layer][head][position] in a device buffer.
// configure(false, ...) frees it. read copies one layer's [n_head][max_pos] block to the host.
DESIREEIA_INTERNAL bool cuda_attention_probe_configure(bool enabled, uint32_t n_layers, uint32_t n_head, uint32_t max_pos,
                                                       size_t layer_stride_bytes);
// host_out: [n_head][count] raw scores of the first `count` positions of the layer
DESIREEIA_INTERNAL bool cuda_attention_probe_read(uint32_t layer, float* host_out, uint32_t count);
DESIREEIA_INTERNAL int cuda_attention_out(const void* d_wo_qs, const void* d_wo_scale,
                                         const float* q, uint32_t n_head, uint32_t heads_per_kv,
                                         uint32_t head_dim, uint32_t kv_dim,
                                         size_t layer_off, uint32_t cc_start, uint32_t pos,
                                         size_t n_embd, size_t q_dim, float* proj,
                                         int kv_quantized, size_t row_bytes);
#endif

DESIREEIA_INTERNAL int matmul_q8_0_batch(const uint8_t* q8_data, size_t rows, size_t cols,
                                       const float* x, size_t n_tok, float* y);

// "Legacy" GGUF formats (a single 32-weight block, no super-block):
// Q4_1 (4-bit, asymmetric: y=q*d+m), Q5_0 (5-bit via a 32-bit qh field,
// symmetric: y=(q-16)*d), Q5_1 (5-bit via qh, asymmetric: y=q*d+m). Rare
// in modern GGUF files (K-quants are preferred) but a legitimate part of
// the format — no reason to leave them stuck on the float fallback if a
// tensor uses one of them.
DESIREEIA_INTERNAL int matmul_q4_1(const uint8_t* data, size_t rows, size_t cols, const float* x, float* y);
DESIREEIA_INTERNAL int matmul_q4_1_batch(const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);
DESIREEIA_INTERNAL int matmul_q5_0(const uint8_t* data, size_t rows, size_t cols, const float* x, float* y);
DESIREEIA_INTERNAL int matmul_q5_0_batch(const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);
DESIREEIA_INTERNAL int matmul_q5_1(const uint8_t* data, size_t rows, size_t cols, const float* x, float* y);
DESIREEIA_INTERNAL int matmul_q5_1_batch(const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);

// Q8_K: 256-wide super-block, a single float scale per block (no fp16, no
// min term), weights already int8 — the simplest of the K-quants.
DESIREEIA_INTERNAL int matmul_q8_k(const uint8_t* data, size_t rows, size_t cols, const float* x, float* y);
DESIREEIA_INTERNAL int matmul_q8_k_batch(const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);

// Q2_K: 256-wide super-block, 2-bit weights, 4-bit scale+min per 16-wide
// sub-block (asymmetric, same scale/min principle as Q4_K but finer
// granularity and without Q4_K's 6-bit get_scale_min_k4 trick).
DESIREEIA_INTERNAL int matmul_q2_k(const uint8_t* data, size_t rows, size_t cols, const float* x, float* y);
DESIREEIA_INTERNAL int matmul_q2_k_batch(const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);

// Q3_K: 256-wide super-block, 3-bit weights (2 bits from qs + 1 bit from
// hmask, -4 when the hmask bit is off), 6-bit scale per 16-wide sub-block
// (symmetric, offset -32, no min term). The scale-unpacking formula (12
// bytes -> 16 6-bit values) was verified against dequantize_row_q3_K in
// quant.cpp, not reinvented.
DESIREEIA_INTERNAL int matmul_q3_k(const uint8_t* data, size_t rows, size_t cols, const float* x, float* y);
// The table-based formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL), by their code in the file.
// Rows r0 to r1 of one of them times an activation already in int8, on the calling thread. y[0] is row r0.
// The same for two activations, unpacking the weights once. False when the format has no kernel for it.
DESIREEIA_INTERNAL bool matmul_iq_rows2(int qtype, const uint8_t* data, size_t r0, size_t r1, size_t cols, const int8_t* const* xq, const float* const* xs, float* const* y);
DESIREEIA_INTERNAL void matmul_iq_rows(int qtype, const uint8_t* data, size_t r0, size_t r1, size_t cols, const int8_t* xq, const float* xs, float* y);
// The same for Q4_K, where has_q4_k_rows(). The activation is that of quantize_q8_0, a scale for every 32 values, and `sums`
// comes from activation_sums: the minimums of the format need it.
DESIREEIA_INTERNAL bool has_q4_k_rows();
DESIREEIA_INTERNAL void matmul_q4_k_rows(const uint8_t* data, size_t r0, size_t r1, size_t cols, const int8_t* xq, const float* xs, const float* sums, float* y);
inline void activation_sums(const int8_t* xq, const float* xs, size_t cols, float* sums) {
    for (size_t b = 0; b < cols / 32; ++b) {
        int32_t sum = 0;
        for (size_t j = 0; j < 32; ++j) sum += xq[b * 32 + j];
        sums[b] = xs[b] * (float) sum;
    }
}
DESIREEIA_INTERNAL int matmul_iq_batch(int qtype, const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);
DESIREEIA_INTERNAL int matmul_q3_k_batch(const uint8_t* data, size_t rows, size_t cols, const float* x, size_t n_tok, float* y);

// Like matmul_q4_0 but for the Q4_K super-block format (256-weight
// blocks, 6-bit scale+min per 32-wide sub-block, asymmetric
// quantization). cols must be a multiple of 256.
DESIREEIA_INTERNAL int matmul_q4_k(const uint8_t* q4k_data, size_t rows, size_t cols,
                                 const float* x, float* y);

// Like matmul_q4_k but for the Q6_K super-block format (256 weights per
// block, symmetric 6-bit quantization, int8 scale per 16-wide sub-block,
// no "min" term). cols must be a multiple of 256.
DESIREEIA_INTERNAL int matmul_q6_k(const uint8_t* q6k_data, size_t rows, size_t cols,
                                 const float* x, float* y);

// Like matmul_q4_k but for the Q5_K super-block format (256 weights per
// block, 6-bit scale+min per 32-wide sub-block like Q4_K, but 5-bit
// weights: 4 bits from qs + 1 high bit from qh). cols must be a multiple
// of 256.
DESIREEIA_INTERNAL int matmul_q5_k(const uint8_t* q5k_data, size_t rows, size_t cols,
                                 const float* x, float* y);
DESIREEIA_INTERNAL int matmul_q5_k_batch(const uint8_t* q5k_data, size_t rows, size_t cols,
                                       const float* x, size_t n_tok, float* y);

// Q8_K-style activation quantization (one float scale per 256-wide
// super-block, see the note in matmul.cpp) shared by Q4_K/Q5_K/Q6_K:
// exposed so dense_forward.cpp can quantize a layer's input activation
// ONCE and reuse it for all of that layer's K-quant matrices that read
// from the same activation (wq/wk/wv/wo, ffn_gate/ffn_up), instead of
// doing it redundantly inside every matmul_qX_k call.
DESIREEIA_INTERNAL void quantize_q8_k_super(const float* x, size_t cols, std::vector<int8_t>& q, std::vector<float>& dscale);

// Q8_K activation quantization (one scale every 256) exposed with the
// per-32 arrays expected by the kernels: the scale is replicated across
// the super-block's 8 slots. This is the prerequisite for the integer
// accumulation in matmul_q4_k_core — see the extended comment on its
// definition in matmul.cpp.
DESIREEIA_INTERNAL void quantize_act_q8k_rep(const float* x, size_t cols, std::vector<int8_t>& q,
                                          std::vector<float>& xscale32, std::vector<int32_t>& xsum32);

// "Pre-quantized" variants (Phase "eliminate redundant re-quantization",
// 2026-09-07): like matmul_q4_k/matmul_q6_k but take the activation
// already quantized (quantize_q8_k_super) instead of quantizing it
// internally. xsum (Q4_K only, which has the "min" term) is the sum of
// the quantized activations per 32-wide sub-block, computable with the
// same scheme already used in matmul_q4_k.
// One matrix in a fused group (see matmul_fused_pq). All jobs in a group share
// the same pre-quantized activation and write to disjoint outputs.
enum class FusedPqFormat { Q4_K, Q6_K };

struct FusedPqJob {
    FusedPqFormat  format = FusedPqFormat::Q4_K;
    const uint8_t* data   = nullptr;
    size_t         rows   = 0;
    size_t         cols   = 0;
    const int8_t*  xq     = nullptr;
    const float*   xscale = nullptr;
    const int32_t* xsum   = nullptr;  // Q4_K only; ignored for Q6_K.
    float*         y      = nullptr;
};

// True when every job is a shape and format the fused path can handle, and
// there are at least two of them (one job has nothing to fuse with).
DESIREEIA_INTERNAL bool fused_pq_supported(const FusedPqJob* jobs, size_t n_jobs);

// Computes all the jobs in a SINGLE parallel dispatch instead of one each.
// Independent matrices that read the same activation — Q/K/V, or FFN gate/up —
// have no reason to be separate parallel regions, and every region ends with a
// barrier where all threads wait for the slowest. Fewer regions means fewer
// chances for a descheduled worker to stall the rest.
DESIREEIA_INTERNAL int matmul_fused_pq(const FusedPqJob* jobs, size_t n_jobs);

DESIREEIA_INTERNAL int matmul_q4_k_pq(const uint8_t* q4k_data, size_t rows, size_t cols,
                                    const int8_t* xq, const float* dscale, const int32_t* xsum, float* y);
DESIREEIA_INTERNAL int matmul_q6_k_pq(const uint8_t* q6k_data, size_t rows, size_t cols,
                                    const int8_t* xq, const float* dscale, float* y);

// ============================================================
// Vision / Multimodal support
// ============================================================

// Load vision encoder from the GGUF file's clip.vision.* metadata.
// Called automatically during engine_create when vision metadata is detected.
// Returns true if a vision encoder was loaded.
bool engine_load_vision(desireeia_ctx* ctx);

// Encode an image into embeddings using the loaded vision encoder.
// out_embd receives the projected embeddings suitable for text model injection.
// Returns true on success.
bool engine_encode_image(desireeia_ctx* ctx, const DesireeAIImage& image,
                         std::vector<float>& out_embd, uint32_t& out_dim);

// Get the number of tokens the vision encoder produces per image.
int32_t engine_vision_token_count(desireeia_ctx* ctx);

// Resolved image placeholder token id (from the model's vocabulary), or -1.
int32_t engine_vision_image_token(desireeia_ctx* ctx);

// Check if the loaded model has a vision encoder.
bool engine_has_vision(desireeia_ctx* ctx);

// Multimodal prefill: run the model on a token stream where the image
// placeholder token appears once per vision embedding vector, replacing each
// occurrence's embedding with its vector from embd. See the note in ctx.cpp.
bool engine_predict_vision(desireeia_ctx* ctx, const int32_t* tokens, size_t n_tokens,
                           const float* embd, size_t n_embd, int32_t image_token,
                           int32_t& out_token);

// "Batch" variants (Phase 8, prefill): like the matmul_qX_k above but
// with n_tok activation columns instead of just one. x is n_tok
// contiguous blocks of `cols` floats (one token after another), y is
// n_tok contiguous blocks of `rows` floats. The gain over calling the
// single-column version n_tok times: the raw weight bytes (and their
// nibble->int8 decode) are read/decoded ONCE per row and reused for every
// column, instead of being reloaded from memory/decoded n_tok times.
// Mathematically identical to the same call repeated n_tok times (no
// reordering across different columns).
DESIREEIA_INTERNAL int matmul_q4_0_batch(const uint8_t* q4_data, size_t rows, size_t cols,
                                       const float* x, size_t n_tok, float* y);
DESIREEIA_INTERNAL int matmul_q4_k_batch(const uint8_t* q4k_data, size_t rows, size_t cols,
                                       const float* x, size_t n_tok, float* y);
DESIREEIA_INTERNAL int matmul_q6_k_batch(const uint8_t* q6k_data, size_t rows, size_t cols,
                                       const float* x, size_t n_tok, float* y);

}

#endif
