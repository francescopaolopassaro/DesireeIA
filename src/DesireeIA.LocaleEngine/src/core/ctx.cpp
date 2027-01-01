// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "engine.h"
#include "desireeia/abi.h"
#include "core/arch_tags.h"
#include "core/chat_template.h"
#include "core/jinja.h"
#include "core/sampler.h"
#include "core/tool_grammar.h"
#include "core/json_grammar.h"
#include "core/thread_pool.h"
#include "models/dense_forward.h"
#include "models/ssm_forward.h"
#include "models/hybrid_forward.h"
#include "models/dsv4_forward.h"
#include "models/gemma4_forward.h"
#include "models/bert_forward.h"
#include "models/decision_model.h"
#include "vision/vision_gguf.h"
#include "ssd_tier/hybrid_tier.h"
#include "tokenizer/tokenizer.h"
#include "gpu_split.h"
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <deque>
#include <filesystem>
#include <atomic>
#include <mutex>
#include <set>
#include <system_error>

namespace desireeia {

struct EngineContext {
    EngineState st;
    // Forward engine: DenseForward for attention-based architectures,
    // SsmForward for Mamba2 (see ArchKind::Mamba2 and the extended note on
    // core/forward_iface.h). The two classes share no state: only the
    // pointer is unified behind the minimal interface.
    IForwardEngine* gf = nullptr;
    // BERT (encoder-only, ArchKind::Bert): does NOT implement IForwardEngine —
    // it doesn't generate a "next token", has no logits over a vocabulary, and
    // has no KV cache to reset. Separate field, mutually exclusive with gf
    // (a model is either generative or an encoder, never both here).
    BertForward* bert = nullptr;
    // Decision model (encoder + typed decision head, non-autoregressive).
    // Its own backend: set only when the path is a decision-model
    // directory, in which case none of the fields above is used.
    DecisionModel* decision = nullptr;
    // Last decision request and its answer: the two-call buffer convention
    // of the ABI asks the same question twice, and the second call must not
    // run the model again.
    std::string decide_req;
    std::string decide_resp;
    Tokenizer tok;
    bool has_tok = false;
    int32_t last_token = -1;
    bool has_session = false;
    std::mutex mtx;
    // desireeia_cancel: set from any thread, read by the forward engine at
    // layer boundaries; cleared when a predict starts. hooks points at it.
    std::atomic<bool> cancel{false};
    StepHooks hooks;

    // Phase 0 (real inference engine): special token ids read from the
    // model's vocabulary, persisted here (VocabData is local to
    // engine_create) so desireeia_special_token_id can expose them to
    // whoever generates (to stop at EOS) or builds a chat template.
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t unk_id = -1;
    int32_t pad_id = -1;

    // The full set of END-OF-GENERATION (EOG) tokens, not just `eos_id`.
    // Chat models end their turn with dedicated tokens other than <eos> —
    // gemma uses <end_of_turn>, for example. Stopping only on eos_id left
    // the model repeating <end_of_turn> forever after it had already
    // answered correctly.
    std::set<int32_t> eog_ids;

    // Sampling. Greedy by default (temperature 0), i.e. the behavior that
    // existed before and that the end-to-end tests expect; becomes real
    // sampling as soon as the caller raises the temperature.
    Sampler sampler;

    // Token-level tool-call constraint (core/tool_grammar.h) and the
    // decoded piece of every vocabulary entry it filters on, built once on
    // first use (the mask needs every piece at every constrained step).
    ToolCallConstraint tool;
    // DRY OFF INSIDE A TOOL CALL THE MODEL WRITES AS TEXT. An edit call repeats, within the same answer, most of
    // the text it replaces; DRY (which breaks "same sentence over and over" loops) would push the replacement
    // away from the original. The token constraint already suspends DRY, but a caller that parses the calls
    // itself does not set one: this follows the generated text instead, only while DRY is on.
    std::string dry_tail;
    bool in_tool_text = false;
    // LOOP STOP: where this generation starts in `history`, and whether the guard is on (DESIREEIA_NO_LOOP_STOP=1
    // switches it off).
    size_t gen_start_idx = 0;
    bool loop_stop = std::getenv("DESIREEIA_NO_LOOP_STOP") == nullptr;
    // Whole-output constraint from a JSON schema (core/json_grammar.h). When set it
    // takes the place of the tool-call constraint: it uses the same piece tables.
    JsonSchemaConstraint json;
    // The vocabulary as byte tries for the JSON mask: every token, and only the tokens that are not safe inside any string (those that
    // hold a quote, a backslash or a control byte) - inside a string the others are allowed without asking the automaton.
    PieceTrie json_trie_all, json_trie_special;
    bool json_tries_ready = false;
    size_t json_trie_size = 0;
    // Masks already worked out for a document state (see JsonSchemaConstraint::state_key); cleared when the schema changes.
    std::unordered_map<uint64_t, std::vector<uint8_t>> json_mask_cache;
    // Speculative decoding from the text itself (desireeia_set_speculation): 0 = off, else the longest guess tried.
    int spec_max_draft = 0;
    std::deque<int32_t> spec_out;            // tokens already decided by a round, handed out by the next calls
    int spec_cooldown = 0;                   // tokens still to decode the normal way after the gate closed
    int spec_dry = 0, spec_rounds = 0;
    int64_t spec_align = -1;                 // where in the history the text being copied is expected to continue (-1 = not following any)
    double spec_gain = 1.5;
    // The same for the guesses of the model's own drafting block, where it has one.
    int draft_cooldown = 0, draft_rounds = 0;
    size_t spec_held = 0;                    // tokens the last copied guess got right
    double draft_gain = 2.0;
    uint64_t spec_rounds_total = 0, spec_proposed = 0, spec_accepted = 0;
    // Per-token logit bias (desireeia_set_logit_bias): empty = off.
    std::vector<std::pair<int32_t, float>> bias;
    std::vector<std::string> tool_pieces;
    std::vector<uint8_t> tool_is_eog;
    std::vector<uint8_t> tool_plain;   // piece is safe inside any JSON string

    // Reasoning budget (desireeia_set_reasoning_budget): after rb_max tokens
    // inside the thinking block the engine writes rb_close itself and the
    // model goes on with its answer. rb_state: 0 = waiting for rb_open,
    // 1 = thinking, 2 = closed.
    int32_t rb_max = 0;
    std::string rb_open, rb_close;
    int rb_state = 0;
    int32_t rb_count = 0;
    std::string rb_tail;
    std::deque<int32_t> rb_forced;

    // Chat prompt format, detected at load time (see engine_create): from
    // the GGUF's chat_template when present, otherwise from the
    // per-architecture default.
    ChatTemplateKind chat_template = ChatTemplateKind::Unknown;
    // The model's own Jinja template, compiled at load (core/jinja.h):
    // rendered first, with chat_template above as the fallback when it is
    // absent or raises.
    std::shared_ptr<jinja::Template> jinja_template;

    // Prompt Lookup Decoding: full history of tokens already in the KV
    // cache (prompt plus confirmed generations), used to look up an
    // n-gram continuation to verify in one batch; a queue of tokens
    // already checked/accepted but not yet returned to the caller
    // (desireeia_next_token returns them one at a time).
    std::vector<int32_t> history;
    std::vector<float> decode_logits;   // engine_next_token's logits, reused across tokens
    std::vector<int32_t> cand_ids;      // ... or only its largest ones (step_candidates)
    std::vector<float> cand_vals;
    std::vector<float> spec_logits;     // of every token of a speculative round, reused across rounds
    std::vector<HyBest> spec_best;      // ... or only the largest of each
    std::deque<int32_t> pending;

    // Conversation session (KV prefix reuse). `kv_tokens` is EXACTLY the
    // token sequence whose K/V are in the cache right now (prompt plus every
    // generated token already fed back through step()); `kv_valid` says
    // whether that correspondence still holds. At the next engine_predict
    // the new prompt is compared with kv_tokens: the common prefix stays in
    // the cache and only the new tail is prefilled. A chat that re-sends its
    // whole history every turn (the normal chat-API pattern) then costs one
    // prefill of the NEW messages instead of the whole conversation again.
    // Invalidated by anything that makes the cached K/V no longer a function
    // of the token ids alone: image embeddings, LoRA changes, a failed step.
    std::vector<int32_t> kv_tokens;
    bool kv_valid = false;
    // How many leading kv_tokens got their K/V from a PREFILL (batched step).
    // Tokens appended by decode steps are computed by the single-token path,
    // whose floating-point results differ slightly from the batched one:
    // reusing them is correct but not bit-identical to a full prefill (greedy
    // can pick a different word at a near tie — measured on gemma3-4b). The
    // default "exact" mode therefore reuses only prefilled positions: output
    // identical to a full prefill, and in a chat that is still the whole
    // history except the last answer (which the app re-tokenizes anyway).
    size_t kv_prefilled = 0;
    // 0 = off (always full prefill), 1 = exact (default), 2 = also reuse
    // decoded tokens (faster, not bit-identical).
    int session_mode = 1;
    size_t last_reused = 0;

    // Prefix store (opt-in, desireeia_set_prefix_cache): the K/V of prompts that the live session is about to
    // lose, kept in host memory so that coming back to them (another chat, another role, a subagent that starts
    // from the same system prompt) restores the cache instead of prefilling it again. An entry is the K/V of
    // exactly the tokens it lists, taken from a prefill - so what is restored is what a full prefill would have
    // computed, bit for bit. Entries are found by the longest prefix they share with the new prompt, and the
    // least recently used are dropped when the byte budget is exceeded. Budget 0 = off: nothing below runs.
    struct PrefixEntry {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> k, v;     // layer-major, tokens.size() positions per layer (the session image layout)
        uint64_t stamp = 0;
        size_t local_start = 0;        // windowed cache: first position whose rows the local layers hold in this entry
        size_t bytes() const { return k.size() + v.size() + tokens.size() * sizeof(int32_t); }
    };
    std::vector<PrefixEntry> prefix_store;
    uint64_t prefix_budget = 0;
    int32_t prefix_min_tokens = 64;    // shorter prefixes are not worth keeping
    uint64_t prefix_clock = 0, prefix_hits = 0, prefix_restored_tokens = 0, prefix_saved_entries = 0;

    // Pipelined decode (CUDA): while the caller holds the token returned
    // last, the step that consumes it is already running and has drawn the
    // next token on the device. `pipe` says such a step is in flight;
    // its input is last_token, its draw landed in readback slot pipe_slot,
    // and pipe_rng is the generator before that draw. drain_pipeline()
    // undoes it (cache position, generator) before anything else runs.
    bool pipe = false;
    uint32_t pipe_slot = 0;
    std::mt19937 pipe_rng;
};

#ifdef DESIREEIA_CUDA_ENABLED
// Contexts alive in the process: the device state of the pipelined decode
// (token, history, readback slots) is shared, so it is used only while a
// single context exists.
static std::atomic<int> g_live_contexts{0};
#endif

// Stops a pipelined decode: waits for the step in flight and rewinds what
// it consumed (the cache position of last_token, the generator draw), so
// the context is exactly where a non-pipelined decode would have left it.
static void drain_pipeline(EngineContext* c) {
#ifdef DESIREEIA_CUDA_ENABLED
    if (!c || !c->pipe) return;
    int32_t discarded = -1;
    cuda_sample_wait(c->pipe_slot, discarded);
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    if (df && df->cache_len() > 0) df->truncate_cache(df->cache_len() - 1);
    c->sampler.set_rng_state(c->pipe_rng);
    c->pipe = false;
#else
    (void) c;
#endif
}

// Length of the prefix of `tokens` that can be kept from the cache. At least
// one token is always left to prefill: the logits for the next token come
// from the last processed position, and the cache does not keep them.
static size_t reusable_prefix(const EngineContext* c, const int32_t* tokens, size_t n_tokens) {
    if (c->session_mode == 0 || !c->kv_valid || n_tokens < 2) return 0;
    const DenseForward* df = dynamic_cast<const DenseForward*>(c->gf);
    const HybridForward* hf = dynamic_cast<const HybridForward*>(c->gf);
    const Dsv4Forward* v4 = dynamic_cast<const Dsv4Forward*>(c->gf);
    if (!df && !hf && !v4) return 0;   // recurrent state (SSM) cannot be rewound to a position
    size_t cached = c->session_mode == 2 ? c->kv_tokens.size() : c->kv_prefilled;
    size_t limit = std::min({cached, c->kv_tokens.size(), n_tokens - 1,
                           df ? df->cache_len() : hf ? hf->cache_len() : v4->cache_len()});
    size_t n = 0;
    while (n < limit && c->kv_tokens[n] == tokens[n]) ++n;
    // windowed cache: the local layers may no longer hold the rows the cut needs; then the prompt is prefilled again
    return df ? df->usable_prefix(n) : hf ? hf->usable_prefix(n) : v4->usable_prefix(n);
}

static void invalidate_session(EngineContext* c) {
    c->kv_tokens.clear();
    c->kv_prefilled = 0;
    c->kv_valid = false;
}

// ---- prefix store ---------------------------------------------------------

static size_t prefix_store_bytes(const EngineContext* c) {
    size_t t = 0;
    for (const auto& e : c->prefix_store) t += e.bytes();
    return t;
}

static size_t common_prefix_len(const std::vector<int32_t>& a, const int32_t* b, size_t nb) {
    const size_t lim = std::min(a.size(), nb);
    size_t n = 0;
    while (n < lim && a[n] == b[n]) ++n;
    return n;
}

static void prefix_store_trim(EngineContext* c) {
    while (!c->prefix_store.empty() && prefix_store_bytes(c) > c->prefix_budget) {
        size_t lru = 0;
        for (size_t i = 1; i < c->prefix_store.size(); ++i)
            if (c->prefix_store[i].stamp < c->prefix_store[lru].stamp) lru = i;
        c->prefix_store.erase(c->prefix_store.begin() + (std::ptrdiff_t) lru);
    }
}

// Keeps the live session's prompt before a new prompt overwrites it. Only when something real would be lost
// (more than `prefix_min_tokens` positions beyond what the new prompt reuses) and it is not already covered by
// a stored entry that starts with the same tokens.
static void prefix_store_save_live(EngineContext* c, size_t reuse) {
    if (c->prefix_budget == 0 || !c->kv_valid) return;
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    if (!df || df->kv_bytes_per_pos() == 0) return;
    const size_t n = std::min({c->kv_prefilled, c->kv_tokens.size(), df->cache_len()});
    if (n < (size_t) c->prefix_min_tokens || n < reuse + (size_t) c->prefix_min_tokens) return;
    for (auto& e : c->prefix_store) {
        if (e.tokens.size() >= n && std::equal(c->kv_tokens.begin(), c->kv_tokens.begin() + (std::ptrdiff_t) n, e.tokens.begin())) {
            e.stamp = ++c->prefix_clock;   // already kept (it, or something longer that starts the same way)
            return;
        }
    }
    EngineContext::PrefixEntry e;
    e.tokens.assign(c->kv_tokens.begin(), c->kv_tokens.begin() + (std::ptrdiff_t) n);
    if (!df->export_kv(n, e.k, e.v, &e.local_start)) return;
    if (e.bytes() > c->prefix_budget) return;   // a single prompt larger than the whole budget is not kept
    e.stamp = ++c->prefix_clock;
    // entries that are a prefix of the new one are redundant now
    c->prefix_store.erase(std::remove_if(c->prefix_store.begin(), c->prefix_store.end(), [&](const EngineContext::PrefixEntry& o) {
        return o.tokens.size() <= n && std::equal(o.tokens.begin(), o.tokens.end(), e.tokens.begin());
    }), c->prefix_store.end());
    c->prefix_store.push_back(std::move(e));
    ++c->prefix_saved_entries;
    prefix_store_trim(c);
}

// Whether an entry saved with the local layers holding rows from `local_start` can be restored at m positions.
static bool df_restorable(const EngineContext* c, size_t m, size_t local_start) {
    const DenseForward* df = dynamic_cast<const DenseForward*>(c->gf);
    return df && df->restorable_prefix(m, local_start);
}

// The longest stored prefix of `tokens` (leaving at least one token to prefill), or npos-like 0.
static size_t prefix_store_find(const EngineContext* c, const int32_t* tokens, size_t n_tokens, size_t& entry) {
    size_t best = 0;
    entry = 0;
    if (c->prefix_budget == 0 || n_tokens < 2) return 0;
    for (size_t i = 0; i < c->prefix_store.size(); ++i) {
        const size_t n = std::min(common_prefix_len(c->prefix_store[i].tokens, tokens, n_tokens), n_tokens - 1);
        if (n > best && df_restorable(c, n, c->prefix_store[i].local_start)) { best = n; entry = i; }
    }
    return best >= (size_t) c->prefix_min_tokens ? best : 0;
}

// Loads the first `m` positions of a stored entry into the cache.
static bool prefix_store_restore(EngineContext* c, size_t entry, size_t m) {
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    if (!df || entry >= c->prefix_store.size()) return false;
    auto& e = c->prefix_store[entry];
    const size_t bpp = df->kv_bytes_per_pos();
    const size_t N = e.tokens.size();
    if (bpp == 0 || m == 0 || m > N) return false;
    // layer-major layout: a shorter prefix is the first m positions of every layer, read in place
    if (!df->import_kv(m, e.k.data(), e.v.data(), N)) return false;
    c->kv_tokens.assign(e.tokens.begin(), e.tokens.begin() + (std::ptrdiff_t) m);
    c->kv_prefilled = m;
    c->kv_valid = true;
    e.stamp = ++c->prefix_clock;
    return true;
}

namespace {
// Looks for the LATEST occurrence (most recent = most likely for repeated
// local patterns, e.g. code) of the sequence [last kNgramLen-1 tokens of
// history, last_token] elsewhere in history, and returns what followed it
// as a candidate continuation (up to max_draft tokens). No draft model
// involved: this is the "Prompt Lookup Decoding" technique (n-gram),
// useful especially when the output repeats material already seen in the
// context (typical of code/structured documents). If nothing is found,
// returns false and the caller falls back to normal single-token decode
// (no regression: the extra cost is one linear scan over history).
bool find_ngram_continuation(const std::vector<int32_t>& history, int32_t last_token,
                              size_t ngram_len, size_t max_draft,
                              std::vector<int32_t>& out_continuation) {
    std::vector<int32_t> ext = history;
    ext.push_back(last_token);
    if (ext.size() < ngram_len + 1) return false;
    const size_t trivial_start = ext.size() - ngram_len;
    for (size_t start = trivial_start; start-- > 0; ) {
        bool match = true;
        for (size_t j = 0; j < ngram_len; ++j) {
            if (ext[start + j] != ext[trivial_start + j]) { match = false; break; }
        }
        if (match) {
            const size_t cont_start = start + ngram_len;
            for (size_t k = 0; k < max_draft && cont_start + k < ext.size() - 1; ++k) {
                out_continuation.push_back(ext[cont_start + k]);
            }
            if (!out_continuation.empty()) return true;
        }
    }
    return false;
}
}

namespace {

ModelReader* make_reader(desireeia_format fmt) {
    switch (fmt) {
        case DESIREEIA_FORMAT_GGUF:
            return make_gguf_reader();
        case DESIREEIA_FORMAT_SAFETENSORS:
            return make_st_reader();
        default:
            return nullptr;
    }
}

desireeia_plan resolve_plan(const char* model_path, desireeia_plan plan) {
    bool unconfigured = plan.n_threads <= 0 || plan.ram_budget_mb == 0;
    if (unconfigured) {
        desireeia_hw_info hw;
        std::memset(&hw, 0, sizeof(hw));
        if (probe_hardware(hw) == DESIREEIA_OK) {
            desireeia_plan auto_plan = build_plan(hw, model_path ? model_path : "");
            if (plan.n_threads <= 0) plan.n_threads = auto_plan.n_threads;
            if (plan.ram_budget_mb == 0) plan.ram_budget_mb = auto_plan.ram_budget_mb;
            if (plan.format == DESIREEIA_FORMAT_UNKNOWN) plan.format = auto_plan.format;
            if (plan.expert_cache_count == 0) plan.expert_cache_count = auto_plan.expert_cache_count;
            if (plan.backend == 0) plan.backend = auto_plan.backend;
            if (plan.dense_quant == DESIREEIA_QUANT_F32 && auto_plan.dense_quant != DESIREEIA_QUANT_F32) {
                plan.dense_quant = auto_plan.dense_quant;
            }
            if (plan.expert_quant == DESIREEIA_QUANT_F32 && auto_plan.expert_quant != DESIREEIA_QUANT_F32) {
                plan.expert_quant = auto_plan.expert_quant;
            }
            plan.expert_pin_enabled = auto_plan.expert_pin_enabled;
            plan.expert_prefetch_depth = auto_plan.expert_prefetch_depth;
            plan.batch_union_enabled = auto_plan.batch_union_enabled;
            plan.dual_ssd_enabled = auto_plan.dual_ssd_enabled;
            plan.expert_prefetch_enabled = auto_plan.expert_prefetch_enabled;
            plan.kv_compression_enabled = auto_plan.kv_compression_enabled;
            // Only taken from the auto plan when the caller left the plan
            // unconfigured; a caller that fills the plan in keeps full
            // control of the tier, including turning it off outright.
            plan.ssd_tier_mode = auto_plan.ssd_tier_mode;
            plan.ssd_tier_cache_mb = auto_plan.ssd_tier_cache_mb;
        }
    }
    // Applied last, and regardless of whether the caller configured the plan:
    // it is the escape hatch for measuring the tier, and it would be useless
    // if a filled-in plan could shadow it.
    env_ssd_tier_override(plan.ssd_tier_mode);
    return plan;
}

std::string sidecar_path(const std::string& model_path, const char* suffix) {
    return model_path + suffix;
}

// Size of the model file in bytes, or 0 if it can't be determined.
uint64_t model_file_bytes(const char* path) {
    if (!path || path[0] == '\0') return 0;
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? 0 : static_cast<uint64_t>(size);
}

constexpr uint64_t kMiB = 1024ull * 1024ull;

// What a load is expected to cost in RAM, split into the parts that behave
// differently. Everything is in bytes.
struct TierBudget {
    uint64_t budget = 0;          // What the plan says we may use in total.
    uint64_t system_reserve = 0;  // Left to the OS so the machine stays usable.
    uint64_t runtime_reserve = 0; // KV cache, activations, per-layer scratch.
    uint64_t weight_ceiling = 0;  // What is left over for weights.
    uint64_t model_bytes = 0;     // What the weights actually cost.
    bool     feasible = true;     // False when not even the reserves fit.
};

// Reads an architecture-scoped metadata key ("<arch>.embedding_length" and
// friends), falling back to `fallback` when the file does not carry it.
uint32_t meta_dim(ModelReader* reader, const std::string& arch,
                  const char* suffix, uint32_t fallback) {
    uint32_t v = 0;
    if (reader && reader->meta_u32(arch + suffix, v) && v > 0) return v;
    return fallback;
}

// Estimates what this model needs beyond its weights, and how much of the
// budget that leaves for the weights themselves.
//
// The three parts are estimated separately because they scale differently and
// a single flat percentage gets all three wrong at once. A small model on a
// large machine wants almost no reserve and should stay entirely in RAM; a
// long-context model can spend more on its KV cache than on its weights. The
// old "70% of the budget is for weights" rule was blind to both.
TierBudget plan_tier_budget(const desireeia_plan& plan, const ModelMeta& meta,
                            ModelReader* reader, const char* model_path) {
    TierBudget b;
    b.budget = plan.ram_budget_mb * kMiB;
    b.model_bytes = model_file_bytes(model_path);

    // System reserve: an eighth of the budget, but never less than 512 MiB
    // (below that the machine starts paging under us) and never more than
    // 4 GiB (past that we are just refusing to use RAM we were given).
    b.system_reserve = b.budget / 8;
    if (b.system_reserve < 512 * kMiB) b.system_reserve = 512 * kMiB;
    if (b.system_reserve > 4096 * kMiB) b.system_reserve = 4096 * kMiB;

    const uint32_t layers = meta.n_layers > 0 ? meta.n_layers : 1;
    const uint32_t n_embd = meta_dim(reader, meta.arch, ".embedding_length", 4096);
    const uint32_t n_head = meta_dim(reader, meta.arch, ".attention.head_count", 32);
    const uint32_t n_head_kv =
        meta_dim(reader, meta.arch, ".attention.head_count_kv", n_head);
    const uint32_t head_dim = n_head > 0 ? n_embd / n_head : 128;

    // Context we actually plan to hold. Files routinely advertise a maximum
    // far past what a session uses, and sizing the reserve for 128k context
    // would push every model onto the SSD tier for a cache nobody fills.
    uint32_t n_ctx = meta.n_ctx > 0 ? meta.n_ctx : 4096;
    if (n_ctx > 8192) n_ctx = 8192;

    // K and V, one entry per layer per position: Q8_0 (34 bytes per 32
    // values) when the plan compresses the cache - the default - float32
    // otherwise. The float32 figure was used for both, reserving ~3.8x the
    // real cache and pushing weights off RAM for memory never used.
    const uint64_t kv_values = 2ull * layers * n_ctx * static_cast<uint64_t>(n_head_kv) * head_dim;
    const uint64_t kv_bytes = plan.kv_compression_enabled ? (kv_values * 34 + 31) / 32
                                                          : kv_values * sizeof(float);

    // Activations: a handful of live vectors of width n_embd, plus the logits
    // row over the vocabulary. Small next to the rest, but not nothing for a
    // 256k vocabulary.
    const uint64_t act_bytes =
        (16ull * n_embd + 2ull * (meta.n_vocab > 0 ? meta.n_vocab : 32000)) * sizeof(float);

    // Scratch for dequantizing weights on the way in: two layers' worth, so a
    // layer can be prepared while the previous one is still in use.
    const uint64_t layer_bytes = b.model_bytes / layers;
    const uint64_t scratch_bytes = 2ull * layer_bytes;

    b.runtime_reserve = kv_bytes + act_bytes + scratch_bytes;

    const uint64_t reserved = b.system_reserve + b.runtime_reserve;
    if (reserved >= b.budget) {
        b.feasible = false;
        b.weight_ceiling = 0;
    } else {
        b.weight_ceiling = b.budget - reserved;
    }
    return b;
}

// How many BYTES of raw quantized weights the tier may hold in RAM.
//
// This is the tier's real working set. An explicit ssd_tier_cache_mb wins;
// otherwise it gets what the budget leaves for weights after the system and
// runtime reserves, which is by construction the amount that can be held
// without pushing the machine into paging.
uint64_t tier_cache_bytes(const desireeia_plan& plan, const ModelMeta& meta,
                          ModelReader* reader, const char* model_path, LogFn log) {
    uint64_t bytes = plan.ssd_tier_cache_mb * kMiB;
    if (bytes == 0) {
        const TierBudget b = plan_tier_budget(plan, meta, reader, model_path);
        bytes = b.weight_ceiling;
    }
    // Small enough and the tier re-reads the same layer every token, which is
    // worse than not caching at all because it also pays the bookkeeping.
    if (bytes < 64 * kMiB) bytes = 64 * kMiB;

    if (log) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "ssd tier: raw weight cache %llu MiB",
                      (unsigned long long) (bytes / kMiB));
        log(5, msg);
    }
    return bytes;
}

// How many tensor slots the tier may hold in RAM.
//
// The tier's cache is counted in entries, not bytes, so the byte budget has
// to be turned into a slot count. Tensors within a model are close enough in
// size that an average works: a transformer layer carries roughly nine of
// them (attention projections, norms, the FFN matrices), which is the divisor
// below. Getting this wrong in either direction is expensive — too few slots
// and every layer is re-read from SSD each token, too many and the cache
// evicts the rest of the process.
int32_t tier_cache_slots(const desireeia_plan& plan, const ModelMeta& meta,
                         ModelReader* reader, const char* model_path, LogFn log) {
    const TierBudget b = plan_tier_budget(plan, meta, reader, model_path);

    // An explicit cache size wins; 0 means "work it out from the budget".
    uint64_t cache_bytes = plan.ssd_tier_cache_mb * kMiB;
    if (cache_bytes == 0) cache_bytes = b.weight_ceiling;
    if (cache_bytes == 0) cache_bytes = 256 * kMiB;

    const uint32_t layers = meta.n_layers > 0 ? meta.n_layers : 1;
    const uint64_t avg_tensor = b.model_bytes / (static_cast<uint64_t>(layers) * 9ull + 4ull);

    int32_t slots = plan.expert_cache_count > 0 ? plan.expert_cache_count : 256;
    if (avg_tensor > 0) {
        uint64_t n = cache_bytes / avg_tensor;
        if (n < 16) n = 16;              // Below this the tier cannot hold a layer.
        if (n > 65536) n = 65536;
        slots = static_cast<int32_t>(n);
    }

    if (log) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "ssd tier: cache %llu MiB, avg tensor %llu KiB -> %d slots",
                      (unsigned long long) (cache_bytes / kMiB),
                      (unsigned long long) (avg_tensor / 1024ull), slots);
        log(5, msg);
    }
    return slots;
}

// Decides whether the SSD tier should actually be constructed for this load.
//
// OFF and ALWAYS are literal. AUTO is the interesting one: it engages only
// when the weights do not fit what is left of the budget after the reserves,
// which is exactly the case the tier exists for. A model that fits stays
// entirely on the RAM path and pays nothing for the tier being available.
bool resolve_ssd_tier(const desireeia_plan& plan, const ModelMeta& meta,
                      ModelReader* reader, const char* model_path, LogFn log) {
    switch (plan.ssd_tier_mode) {
        case DESIREEIA_SSD_TIER_OFF:
            return false;
        case DESIREEIA_SSD_TIER_ALWAYS:
            return true;
        default:
            break;
    }

    const TierBudget b = plan_tier_budget(plan, meta, reader, model_path);
    if (b.model_bytes == 0 || b.budget == 0) {
        // Unknown size or no budget: assume it fits rather than forcing
        // everyone onto the slower path over a stat() that failed.
        return false;
    }

    // Reserves alone overrun the budget. Streaming the weights is the only
    // way this load has a chance, so engage the tier and say plainly why —
    // silently continuing on the RAM path here means thrashing later.
    if (!b.feasible) {
        if (log) {
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "ssd tier (auto): reserves %llu MiB exceed budget %llu MiB "
                          "(system %llu + runtime %llu) -> streaming weights",
                          (unsigned long long) ((b.system_reserve + b.runtime_reserve) / kMiB),
                          (unsigned long long) (b.budget / kMiB),
                          (unsigned long long) (b.system_reserve / kMiB),
                          (unsigned long long) (b.runtime_reserve / kMiB));
            log(4, msg);
        }
        return true;
    }

    const bool needs_tier = b.model_bytes > b.weight_ceiling;
    if (log) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "ssd tier (auto): weights %llu MiB, budget %llu MiB "
                      "(system %llu, runtime %llu, free for weights %llu) -> %s",
                      (unsigned long long) (b.model_bytes / kMiB),
                      (unsigned long long) (b.budget / kMiB),
                      (unsigned long long) (b.system_reserve / kMiB),
                      (unsigned long long) (b.runtime_reserve / kMiB),
                      (unsigned long long) (b.weight_ceiling / kMiB),
                      needs_tier ? "on" : "off");
        log(5, msg);
    }
    return needs_tier;
}

}

desireeia_ctx* engine_create(const char* model_path, const desireeia_plan& plan, LogFn log) {
    EngineContext* ctx = new EngineContext;
    ctx->st.plan = resolve_plan(model_path, plan);
    // Configure the global thread pool with the plan's thread count
    // BEFORE any step()/matvec call (that's when ThreadPool::global() gets
    // constructed the first time, lazily): this makes it possible to
    // compare throughput at a fixed, known thread count. If already
    // configured in this process (from an earlier create() call), this
    // has no effect — see ThreadPool::set_thread_override.
    ThreadPool::set_thread_override(ctx->st.plan.n_threads);
    ctx->st.log = log;
    ctx->st.meta.path = model_path;
    ctx->st.last_error.clear();
    ctx->st.usage_file = sidecar_path(model_path ? model_path : "", ".desireeia_usage");

    // A decision-model directory has its own loader and shares nothing with
    // the paths below; every other model path falls through unchanged.
    if (model_path && DecisionModel::is_decision_dir(model_path)) {
        DecisionModel* dm = new DecisionModel;
        std::string derr;
        if (!dm->open(model_path, derr)) {
            if (log) log(3, ("decision model: " + derr).c_str());
            delete dm;
            delete ctx;
            return nullptr;
        }
        ctx->decision = dm;
        // The auto plan sizes the pool for token-by-token decoding, which is
        // memory-bound and stops scaling after a handful of threads. An encoder
        // pass is compute-bound and keeps scaling with every core, so unless the
        // caller fixed a thread count it gets all of them (measured: a 1000-token
        // input takes 6.8 s on the auto count and 2.6 s on every logical core).
        if (plan.n_threads <= 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            if (hw > 0) ThreadPool::set_thread_override((int) hw);
        }
        // The encoder goes to the GPU when the plan leaves the backend open (or asks
        // for CUDA) and a device with room is there; anything else keeps the CPU.
        // DESIREEIA_DECISION_CPU=1 forces the CPU (used to compare the two paths).
        {
            const char* force_cpu = std::getenv("DESIREEIA_DECISION_CPU");
            const bool backend_ok = plan.backend == 0 || plan.backend == DESIREEIA_BACKEND_CUDA;
            if (backend_ok && !(force_cpu && force_cpu[0] == '1')) {
                std::string gerr;
                if (dm->enable_gpu(gerr)) {
                    if (log) log(5, dm->gpu_head_ready() ? "decision model: encoder and head run on the GPU"
                                                         : "decision model: encoder runs on the GPU, the head on the CPU");
                } else if (log && gerr != "no CUDA device" && gerr != "this build has no CUDA backend") {
                    log(4, ("decision model: GPU not used (" + gerr + "), running on the CPU").c_str());
                }
            }
        }
#ifdef DESIREEIA_CUDA_ENABLED
        g_live_contexts.fetch_add(1);
#endif
        return reinterpret_cast<desireeia_ctx*>(ctx);
    }

    auto* reader = make_reader(ctx->st.plan.format);
    if (!reader) {
        delete ctx;
        return nullptr;
    }

    ModelMeta meta;
    if (!reader->open(model_path, meta)) {
        delete reader;
        delete ctx;
        return nullptr;
    }
    ctx->st.reader = reader;
    ctx->st.meta = meta;

    uint32_t n_kv = meta.n_layers > 0 ? meta.n_layers : 1;
    ctx->st.kv = new KvCache(meta.n_layers, n_kv, ctx->st.plan.kv_compression_enabled != 0);
    ctx->st.experts = new ExpertStore(ctx->st.plan.expert_cache_count, log);
    ctx->st.experts->set_reader(reader);
    ctx->st.experts->set_prefetch_depth(ctx->st.plan.expert_prefetch_depth);
    ctx->st.experts->set_pin_enabled(ctx->st.plan.expert_pin_enabled != 0);
    ctx->st.experts->set_usage_file(ctx->st.usage_file);
    ctx->st.experts->load_usage();

    // SSD tier: opt-in, and in AUTO mode only when the model actually needs
    // it. When it stays off, nothing is constructed and nothing sits on the
    // tensor read path — the RAM/CPU path is byte-for-byte what it was
    // before this feature existed. That matters: the wrapper below adds a
    // lookup to every read_tensor/read_tensor_raw call, which is cheap when
    // the layer weight cache is on (one hit per layer at load) but is paid
    // per token when the model is too big for that cache.
    if (resolve_ssd_tier(ctx->st.plan, meta, reader, model_path, log)) {
        HybridTierConfig hcfg;
        hcfg.gguf_path = model_path ? model_path : "";
        hcfg.usage_file = ctx->st.usage_file;
        hcfg.ram_capacity = tier_cache_slots(ctx->st.plan, meta, reader, model_path, log);
        hcfg.ram_bytes_max = tier_cache_bytes(ctx->st.plan, meta, reader, model_path, log);
        hcfg.prefetch_enabled = ctx->st.plan.expert_prefetch_enabled != 0;
        hcfg.prefetch_depth = ctx->st.plan.expert_prefetch_depth;

        const char* mirror_env = std::getenv("DESIREEIA_MODEL_MIRROR");
        if (mirror_env && mirror_env[0] != '\0') {
            hcfg.mirror_path = mirror_env;
        }

        ctx->st.hybrid = new HybridTier(hcfg, log);
        // The tier reads misses through the real reader rather than parsing
        // the model file itself, so its view of the file is identical to the
        // engine's by construction.
        ctx->st.hybrid->set_source(reader);
        ctx->st.experts->set_hybrid_tier(ctx->st.hybrid);

        // Wrap the reader so every tensor read goes through the tier
        // (read_tensor, read_tensor_raw, read_expert). The wrapper calls the
        // tier first; the tier falls back to `reader` on a miss. No recursion:
        // the tier holds the inner reader, not the wrapper.
        if (ctx->st.hybrid->gguf_available()) {
            auto* hybrid_reader = new HybridModelReader(reader, ctx->st.hybrid);
            ctx->st.reader = hybrid_reader;
            // Point ExpertStore at the wrapped reader too, so MoE expert
            // fetches are served by the same tier.
            ctx->st.experts->set_reader(hybrid_reader);
            if (log) log(5, "ssd tier: enabled, tensor reads served through SSD tier");
        } else if (log) {
            log(4, "ssd tier: requested but model file not readable, staying on RAM path");
        }
    } else if (log) {
        log(5, "ssd tier: off, weights served from the RAM/CPU path");
    }

    VocabData vocab;
    if (reader->read_vocab(vocab)) {
        ctx->has_tok = ctx->tok.load(vocab);
        ctx->bos_id = vocab.bos_id;
        ctx->eos_id = vocab.eos_id;
        ctx->unk_id = vocab.unk_id;
        ctx->pad_id = vocab.pad_id;

        // Build the EOG set by token name: the names below are the ones
        // that mark end-of-turn/end-of-text across the most common model
        // families. eos_id is always included.
        static const char* kEogNames[] = {
            "<end_of_turn>", "<eos>", "</s>", "<|endoftext|>", "<|end_of_text|>",
            "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<EOT>", "[EOT]", "[EOS]",
            "<end_of_utterance>", "<|end|>", "<|user|>", "<|observation|>",
        };
        if (vocab.eos_id >= 0) ctx->eog_ids.insert(vocab.eos_id);
        for (size_t i = 0; i < vocab.tokens.size(); ++i) {
            for (const char* name : kEogNames) {
                if (vocab.tokens[i] == name) {
                    ctx->eog_ids.insert((int32_t) i);
                    break;
                }
            }
        }
        if (log) log(ctx->has_tok ? 5 : 4,
                      ctx->has_tok ? "tokenizer ready" : "tokenizer kind not implemented");
    }

    // Chat template detection: an explicit chat_template in the model's
    // metadata, when present, wins over the per-architecture default,
    // because a single architecture can have several historical format
    // variants (e.g. an older vs. newer prompt convention, or several
    // Mistral variants) that the architecture tag alone can't distinguish.
    {
        std::string tmpl_str;
        if (reader->meta_str("tokenizer.chat_template", tmpl_str) && !tmpl_str.empty()) {
            ctx->chat_template = detect_chat_template(tmpl_str);
            try {
                ctx->jinja_template = std::make_shared<jinja::Template>(tmpl_str);
            } catch (const std::exception& e) {
                if (log) log(4, (std::string("chat template not compiled, using the built-in format: ") + e.what()).c_str());
            }
        }
        if (ctx->chat_template == ChatTemplateKind::Unknown) {
            ctx->chat_template = chat_template_for_arch(detect_arch(meta.arch));
        }
    }

    // Why the model cannot run is also what the calls on this context report.
    auto init_failed = [&](const std::string& why) {
        ctx->st.last_error = why;
        if (log) log(3, why.c_str());
    };
    const ArchKind arch_kind = detect_arch(meta.arch);
    if (meta.format == DESIREEIA_FORMAT_GGUF && arch_kind == ArchKind::Bert) {
        BertForward* bf = new BertForward;
        if (bf->open(*reader, meta, ctx->st.plan.ram_budget_mb)) {
            ctx->bert = bf;
            if (log) log(5, "bert encoder ready");
        } else {
            delete bf;
            init_failed("bert encoder init failed");
        }
    } else if (meta.format == DESIREEIA_FORMAT_GGUF && arch_kind == ArchKind::Gemma4) {
        Gemma4Forward* g4 = new Gemma4Forward;
        if (g4->open(*reader, meta, ctx->st.plan.backend)) {
            ctx->gf = g4;
            ctx->hooks.cancel = &ctx->cancel;
            ctx->gf->set_hooks(&ctx->hooks);
            if (log) log(5, "gemma4 forward ready");
        } else {
            init_failed(("gemma4 forward init failed: " + g4->last_fail()).c_str());
            delete g4;
        }
    } else if (meta.format == DESIREEIA_FORMAT_GGUF && arch_kind == ArchKind::Mamba2) {
        SsmForward* sf = new SsmForward;
        if (sf->open(*reader, meta, ctx->st.plan.ram_budget_mb)) {
            ctx->gf = sf;
            ctx->hooks.cancel = &ctx->cancel;
            ctx->gf->set_hooks(&ctx->hooks);
            if (log) {
                log(5, sf->weight_cache_enabled()
                    ? "ssm forward ready (layer weight cache enabled)"
                    : "ssm forward ready (on-demand layer weights)");
            }
        } else {
            delete sf;
            init_failed("ssm forward init failed");
        }
    } else if (meta.format == DESIREEIA_FORMAT_GGUF && arch_kind == ArchKind::Qwen35) {
        HybridForward* hf = new HybridForward;
        if (hf->open(*reader, meta, (int32_t) ctx->st.plan.backend)) {
            ctx->gf = hf;
            ctx->hooks.cancel = &ctx->cancel;
            ctx->gf->set_hooks(&ctx->hooks);
            if (log) log(5, "hybrid forward ready");
        } else {
            init_failed(("hybrid forward init failed: " + hf->last_fail()).c_str());
            delete hf;
        }
    } else if (meta.format == DESIREEIA_FORMAT_GGUF && arch_kind == ArchKind::DeepSeek4) {
        Dsv4Forward* v4 = new Dsv4Forward;
        if (v4->open(*reader, meta, (int32_t) ctx->st.plan.backend)) {
            ctx->gf = v4;
            ctx->hooks.cancel = &ctx->cancel;
            ctx->gf->set_hooks(&ctx->hooks);
            if (log) log(5, "deepseek4 forward ready");
        } else {
            init_failed(("deepseek4 forward init failed: " + v4->last_fail()).c_str());
            delete v4;
        }
    } else if (meta.format == DESIREEIA_FORMAT_GGUF && arch_kind != ArchKind::Unknown) {
        DenseForward* df = new DenseForward;
        if (df->open(*reader, meta, arch_kind, ctx->st.plan.ram_budget_mb, ctx->st.experts,
                     ctx->st.plan.kv_compression_enabled != 0, ctx->st.plan.backend)) {
            ctx->gf = df;
            ctx->hooks.cancel = &ctx->cancel;
            ctx->gf->set_hooks(&ctx->hooks);
            if (log) {
                log(5, df->weight_cache_enabled()
                    ? "dense float forward ready (layer weight cache enabled)"
                    : "dense float forward ready (on-demand layer weights)");
            }
        } else {
            delete df;
            init_failed("dense forward init failed");
        }
    } else {
        init_failed("model architecture not supported by forward path");
    }

    if (log) {
        log(5, "model configured with tiered expert cache");
    }

    // Vision encoder automatic detection: if the GGUF carries clip.vision.*
    // metadata and vision tensors, load them into ctx->st.vision so the
    // multimodal path (engine_predict_vision / desireeia_vision_encode) works
    // without the caller having to do anything extra.
    {
        const auto ctxp = reinterpret_cast<desireeia_ctx*>(ctx);
        if (engine_load_vision(ctxp) && log) {
            if (log) log(5, "vision encoder loaded from model file");
        }
    }

#ifdef DESIREEIA_CUDA_ENABLED
    g_live_contexts.fetch_add(1);
#endif
    return reinterpret_cast<desireeia_ctx*>(ctx);
}

void engine_destroy(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return;
    {
        std::lock_guard<std::mutex> lk(c->mtx);
        drain_pipeline(c);
    }
#ifdef DESIREEIA_CUDA_ENABLED
    g_live_contexts.fetch_sub(1);
#endif
    if (c->st.experts) c->st.experts->save_usage();
    if (c->st.hybrid) c->st.hybrid->save_usage();
    delete c->gf;
    delete c->bert;
    delete c->decision;
    delete c->st.kv;
    delete c->st.experts;
    delete c->st.hybrid;
    // If HybridModelReader wraps the original reader, it's deleted via
    // HybridModelReader. Otherwise delete the bare reader.
    delete c->st.reader;
    delete c;
}

bool engine_embed(desireeia_ctx* ctx, const int32_t* tokens, size_t n_tokens,
                   std::vector<float>& out_embd, uint32_t& out_embd_dim) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->bert || !c->st.reader || n_tokens == 0) return false;
    out_embd_dim = c->bert->config().n_embd;
    return c->bert->encode(*c->st.reader, tokens, n_tokens, out_embd);
}

bool engine_decide(desireeia_ctx* ctx, const std::string& request_json,
                   std::string& response_json, std::string& error, bool& supported) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    supported = false;
    if (!c || !c->decision) return false;
    supported = true;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->decide_req.empty() && c->decide_req == request_json) {
        response_json = c->decide_resp;
        return true;
    }
    if (!c->decision->decide(request_json, response_json, error)) return false;
    c->decide_req = request_json;
    c->decide_resp = response_json;
    return true;
}


// ---- tool-call constraint -------------------------------------------------

static void tool_build_pieces(EngineContext* c, size_t vocab) {
    c->tool_pieces.assign(vocab, std::string());
    c->tool_is_eog.assign(vocab, 0);
    c->tool_plain.assign(vocab, 0);
    for (size_t id = 0; id < vocab; ++id) {
        if (c->has_tok) c->tok.piece(static_cast<int32_t>(id), c->tool_pieces[id]);
        c->tool_is_eog[id] = c->eog_ids.count(static_cast<int32_t>(id)) ? 1 : 0;
        const std::string& p = c->tool_pieces[id];
        bool plain = !p.empty() && !c->tool_is_eog[id];
        for (unsigned char ch : p) {
            if (ch == '"' || ch == 0x5C || ch < 0x20) { plain = false; break; }
        }
        c->tool_plain[id] = plain;
    }
}

// Masks every token the constraint rejects. If that would mask the whole
// vocabulary the grammar is at a dead end: it gives up for this generation
// rather than forcing an arbitrary token.
static void tool_mask(EngineContext* c, std::vector<float>& logits) {
    if (c->tool_pieces.size() != logits.size()) tool_build_pieces(c, logits.size());
    const bool use_json = c->json.constraining();
    uint64_t json_key = 0;
    if (use_json) {
        json_key = c->json.state_key();
        auto hit = c->json_mask_cache.find(json_key);
        if (hit != c->json_mask_cache.end() && hit->second.size() == logits.size()) {
            const std::vector<uint8_t>& cached = hit->second;
            for (size_t id = 0; id < logits.size(); ++id) if (!cached[id]) logits[id] = -1e30f;
            return;
        }
    }
    if (use_json) {
        // The tries: built once per vocabulary, on the first constrained step.
        if (!c->json_tries_ready || c->json_trie_size != logits.size()) {
            std::vector<uint8_t> inc_all(logits.size(), 0), inc_special(logits.size(), 0);
            for (size_t id = 0; id < logits.size(); ++id) {
                if (c->tool_is_eog[id] || c->tool_pieces[id].empty()) continue;
                inc_all[id] = 1;
                if (!c->tool_plain[id]) inc_special[id] = 1;
            }
            c->json_trie_all.build(c->tool_pieces, inc_all);
            c->json_trie_special.build(c->tool_pieces, inc_special);
            c->json_trie_size = logits.size();
            c->json_tries_ready = true;
        }
        std::vector<uint8_t> keep(logits.size(), 0);
        if (c->json.in_plain_string()) {
            for (size_t id = 0; id < logits.size(); ++id) if (c->tool_plain[id]) keep[id] = 1;
            c->json.mask(c->json_trie_special, keep);
        } else {
            c->json.mask(c->json_trie_all, keep);
        }
        const bool can_end = c->json.allows(std::string(), true);
        size_t kept = 0;
        for (size_t id = 0; id < logits.size(); ++id) {
            if (c->tool_is_eog[id]) keep[id] = can_end ? 1 : 0;
            kept += keep[id];
        }
        if (kept == 0) { c->json.give_up(); return; }
        for (size_t id = 0; id < logits.size(); ++id) if (!keep[id]) logits[id] = -1e30f;
        if (c->json_mask_cache.size() >= 48) c->json_mask_cache.clear();
        c->json_mask_cache.emplace(json_key, std::move(keep));
        return;
    }
    auto allows = [&](const std::string& p, bool eog) { return use_json ? c->json.allows(p, eog) : c->tool.allows(p, eog); };
    // A piece whose first byte is rejected is rejected: 256 checks up front
    // skip the full automaton walk for almost the whole vocabulary.
    bool first_ok[256];
    for (int b = 0; b < 256; ++b) first_ok[b] = allows(std::string(1, static_cast<char>(b)), false);
    // Inside a free-form string (most of a call: argument values) a plain
    // piece is accepted without walking the automaton at all.
    const bool plain_string = use_json ? c->json.in_plain_string() : c->tool.in_plain_string();
    std::vector<uint8_t> keep(logits.size(), 0);
    size_t kept = 0;
    for (size_t id = 0; id < logits.size(); ++id) {
        const std::string& piece = c->tool_pieces[id];
        bool ok;
        if (plain_string && c->tool_plain[id]) {
            ok = true;
        } else if (c->tool_is_eog[id]) {
            ok = allows(piece, true);
        } else {
            ok = !piece.empty() && first_ok[static_cast<unsigned char>(piece[0])] && allows(piece, false);
        }
        keep[id] = ok;
        kept += ok;
    }
    if (kept == 0) {
        if (use_json) c->json.give_up(); else c->tool.give_up();
        return;
    }
    for (size_t id = 0; id < logits.size(); ++id) {
        if (!keep[id]) logits[id] = -1e30f;
    }
    if (use_json) {
        if (c->json_mask_cache.size() >= 48) c->json_mask_cache.clear();   // bounded: a vocabulary-sized mask each
        c->json_mask_cache.emplace(json_key, std::move(keep));
    }
}

static void dry_track(EngineContext* c, int32_t token) {
    if ((c->sampler.ext().dry_multiplier <= 0.0f && !c->loop_stop) || !c->has_tok || c->eog_ids.count(token)) return;
    std::string piece;
    c->tok.piece(token, piece);
    if (piece.empty()) return;
    c->dry_tail += piece;
    // The LAST tag in the tail decides: an opening one means inside a call, a closing one outside.
    static const char* const kOpen[] = {"<tool_call", "<function", "<|tool_call", "[TOOL_CALLS"};
    static const char* const kClose[] = {"</tool_call>", "</function>", "<|/tool_call", "<tool_call|>"};
    size_t open_at = std::string::npos, close_at = std::string::npos;
    for (const char* t : kOpen) {
        const size_t p = c->dry_tail.rfind(t);
        if (p != std::string::npos && (open_at == std::string::npos || p > open_at)) open_at = p;
    }
    for (const char* t : kClose) {
        const size_t p = c->dry_tail.rfind(t);
        if (p != std::string::npos && (close_at == std::string::npos || p > close_at)) close_at = p;
    }
    if (open_at != std::string::npos || close_at != std::string::npos) {
        if (close_at == std::string::npos) c->in_tool_text = true;
        else if (open_at == std::string::npos) c->in_tool_text = false;
        else c->in_tool_text = open_at > close_at;
    }
    // Only a tag's length is ever needed to find one split across pieces.
    if (c->dry_tail.size() > 32) c->dry_tail.erase(0, c->dry_tail.size() - 32);
}

static void tool_accept(EngineContext* c, int32_t token) {
    dry_track(c, token);
    if (c->json.configured()) {
        if (c->eog_ids.count(token)) return;
        std::string piece;
        if (c->has_tok) c->tok.piece(token, piece);
        c->json.accept(piece);
        return;
    }
    if (!c->tool.configured()) return;
    if (c->eog_ids.count(token)) {
        c->tool.accept(std::string());
        return;
    }
    std::string piece;
    if (c->has_tok) c->tok.piece(token, piece);
    c->tool.accept(piece);
}

// ---- loop stop ------------------------------------------------------------
//
// A REPLY THAT HAS STARTED REPEATING ITSELF EXACTLY IS OVER. When the last 3*p generated tokens are the same p tokens
// three times in a row (12 <= p <= 256), the token about to be emitted is replaced by end-of-generation: the caller
// stops as it does at any end, with the text written so far. No logit is touched, so a reply that is not looping is
// identical with or without this; a tool call written as text (in_tool_text) and constrained output are exempt —
// a file can legitimately hold the same block three times. Seen with Spark X2.6 at temperature 0:
// "Il cliente: "Un cappuccino, per favore." / Il barista: …" until the caller's watchdog ended it.
static bool loop_detected(const EngineContext* c, int32_t next) {
    const std::vector<int32_t>& h = c->history;
    const size_t n = h.size() + 1;                      // the history plus the token about to be emitted
    const size_t start = std::min(c->gen_start_idx, h.size());
    if (n < start + 36) return false;
    const size_t gen = n - start;
    auto at = [&](size_t i) { return i == h.size() ? next : h[i]; };
    for (size_t p = 12; p <= 256 && 3 * p <= gen; ++p) {
        if (at(n - 1) != at(n - 1 - p)) continue;      // cheap reject: most periods fail on the last token
        bool same = true;
        for (size_t k = 1; k <= 2 * p; ++k) {
            if (at(n - k) != at(n - k - p)) { same = false; break; }
        }
        if (same) return true;
    }
    return false;
}

// Replaces OUT with end-of-generation when the reply is looping. True when it did.
static bool loop_guard(EngineContext* c, int32_t& out) {
    if (!c->loop_stop || c->eog_ids.empty() || c->in_tool_text || c->tool.constraining() || c->json.constraining()) return false;
    if (c->eog_ids.count(out) || !loop_detected(c, out)) return false;
    if (c->st.log) c->st.log(2, "loop stop: the reply repeated the same tokens three times; ended it");
    out = *c->eog_ids.begin();
    return true;
}

static void bias_apply(const EngineContext* c, std::vector<float>& logits) {
    for (const auto& kv : c->bias) {
        if (kv.first >= 0 && (size_t) kv.first < logits.size()) logits[(size_t) kv.first] += kv.second;
    }
}

// ---- reasoning budget -------------------------------------------------

static bool rb_active(const EngineContext* c) {
    return c->rb_max > 0 && !c->rb_open.empty() && !c->rb_close.empty() && c->has_tok;
}

// Start of a generation: the prompt may already end inside the thinking
// block (the generation prompt of reasoning models opens it).
static void rb_reset(EngineContext* c, const int32_t* prompt, size_t n) {
    c->rb_state = 0;
    c->rb_count = 0;
    c->rb_forced.clear();
    c->rb_tail.clear();
    if (!rb_active(c)) return;
    std::string tail;
    for (size_t i = n > 16 ? n - 16 : 0; i < n; ++i) {
        std::string pc;
        c->tok.piece(prompt[i], pc);
        tail += pc;
    }
    const size_t po = tail.rfind(c->rb_open);
    const size_t pc2 = tail.rfind(c->rb_close);
    if (po != std::string::npos && (pc2 == std::string::npos || pc2 < po)) c->rb_state = 1;
}

static void rb_accept(EngineContext* c, int32_t token) {
    if (!rb_active(c) || c->rb_state == 2) return;
    std::string pc;
    c->tok.piece(token, pc);
    c->rb_tail += pc;
    const size_t keep = std::max(c->rb_open.size(), c->rb_close.size()) + 32;
    if (c->rb_tail.size() > keep * 2) c->rb_tail.erase(0, c->rb_tail.size() - keep);
    if (c->rb_state == 0) {
        if (c->rb_tail.find(c->rb_open) != std::string::npos) {
            c->rb_state = 1;
            c->rb_count = 0;
            c->rb_tail.clear();
        }
    } else {
        ++c->rb_count;
        if (c->rb_tail.find(c->rb_close) != std::string::npos) c->rb_state = 2;
    }
}

// Called with the token just drawn: past the budget it is replaced by the
// closing tag (one token per call), so the thinking ends here.
static void rb_apply(EngineContext* c, int32_t& token) {
    if (!rb_active(c) || c->tool.constraining() || c->json.constraining()) return;
    if (c->rb_state == 1 && c->rb_forced.empty() && c->rb_count >= c->rb_max) {
        for (int32_t id : c->tok.encode(c->rb_close + "\n\n", false)) c->rb_forced.push_back(id);
        if (c->st.log) c->st.log(1, "reasoning budget reached: closing the thinking block");
    }
    if (!c->rb_forced.empty()) {
        token = c->rb_forced.front();
        c->rb_forced.pop_front();
    }
    rb_accept(c, token);
}

// ---- speculative decoding from the text itself ------------------------------------------------------
//
// An agent that edits a file writes, token after token, text it has just read: the old lines of a replacement, a function it
// is renaming, a block it repeats. When the last few tokens of the answer also occur earlier in the context, what followed them
// there is a good guess for what follows now. The guess is checked, not trusted: the guessed tokens and the one before them go
// through the model in ONE batched pass, which gives the model's own choice at every position; the guess is kept up to the first
// position where the model chose differently, and the model's choice there is the next token. So the text is the one the
// model would have written; what changes is that several tokens cost one pass. (The batched pass and the one-token decode do
// their sums in a different order, so at a near-tie the two can pick differently, as a prefill and a decode already can.)
//
// With a temperature it is just as exact: at every position the token is DRAWN from the model's distribution as usual, and the
// guess is kept only if the draw came out equal to it, so each token has the probability it would have had one at a time.
//
// Only when nothing needs to look at every token on its own: no constraint, no bias, no probe, no confidence tracking. A gate keeps it from costing anything where the text does not repeat: after a few rounds that gained
// less than they cost it switches off for a while, and the pipelined GPU path takes over again.

namespace {
constexpr size_t kSpecNgram = 4;        // tokens that must match earlier text while a copy is under way
constexpr size_t kSpecNgramStart = 6;   // to begin one: shorter runs are common phrases, and a wrong guess costs a pass
constexpr size_t kSpecMinDraft = 3;     // shorter guesses are not worth a batched pass
constexpr double kSpecGainHybrid = 1.5; // extra tokens a round must bring where a pass of a few tokens costs more
constexpr int kSpecCooldown = 48;       // tokens decoded the normal way after the gate closes
constexpr size_t kDraftMost = 7;        // tokens asked of the model's own drafting block
constexpr double kDraftGain = 0.5;      // extra tokens one of its rounds must bring
constexpr int kSpecDryLimit = 24;       // tokens in a row without any guess before the place in the source is forgotten

// A guess for what follows `h + [last]`: the continuation of an earlier occurrence of its last few tokens. When a copy is under way
// (`align` says where the source is expected to continue) the occurrence nearest to that place wins: in code the same four tokens recur
// with different continuations, and the latest occurrence is then usually the wrong one; without a copy, the latest wins.
// `cont_out` is where the chosen continuation starts in the history.
bool spec_draft(const std::vector<int32_t>& h, int32_t last, size_t max_draft, int64_t align, std::vector<int32_t>& out, int64_t& cont_out) {
    const size_t L = h.size() + 1;
    const size_t ngram = align < 0 ? kSpecNgramStart : kSpecNgram;
    if (L < ngram + 1) return false;
    auto at = [&](size_t i) { return i < h.size() ? h[i] : last; };
    const size_t tail = L - ngram;
    int64_t best = -1, best_dist = INT64_MAX;
    int seen = 0;
    for (size_t start = tail; start-- > 0; ) {
        bool match = true;
        for (size_t j = 0; j < ngram; ++j) {
            if (at(start + j) != at(tail + j)) { match = false; break; }
        }
        if (!match) continue;
        const int64_t cont = (int64_t) (start + ngram);
        if (cont >= (int64_t) L - 1) continue;                // nothing after it that is not the tail itself
        if (align < 0) { best = cont; break; }                 // no copy under way: the latest occurrence
        const int64_t dist = cont > align ? cont - align : align - cont;
        if (dist < best_dist) { best_dist = dist; best = cont; }
        if (++seen >= 64) break;
    }
    if (best < 0) return false;
    out.clear();
    for (size_t k = 0; k < max_draft && (size_t) best + k < L - 1; ++k) out.push_back(at((size_t) best + k));
    cont_out = best;
    return out.size() >= kSpecMinDraft;
}
}

static bool spec_possible(const EngineContext* c) {
    if (c->spec_max_draft <= 0) return false;
    if (c->sampler.track_stats() || c->sampler.force_host()) return false;
    if (c->tool.constraining() || c->tool.armed() || c->json.constraining() || !c->bias.empty() || rb_active(c)) return false;
    if (const HybridForward* hf = dynamic_cast<const HybridForward*>(c->gf)) return hf->max_guess() > kSpecMinDraft;
    return dynamic_cast<const DenseForward*>(c->gf) != nullptr;
}

static bool draft_possible(const EngineContext* c) {
    const HybridForward* hf = c->draft_cooldown > 0 ? nullptr : dynamic_cast<const HybridForward*>(c->gf);
    return hf && hf->can_draft();
}

// 1 = a round was run (out_token set, the rest queued), 0 = the pass failed, -1 = no guess this time (nothing was done).
static int spec_round(EngineContext* c, int32_t& out_token) {
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    HybridForward* hf = dynamic_cast<HybridForward*>(c->gf);
    const size_t longest = hf ? std::min<size_t>((size_t) c->spec_max_draft, hf->max_guess() - 1) : (size_t) c->spec_max_draft;
    std::vector<int32_t> draft;
    int64_t cont = 0;
    if (!df && !hf) return -1;
    const bool copied = c->spec_cooldown == 0 && spec_draft(c->history, c->last_token, longest, c->spec_align, draft, cont);
    bool follow = copied;
    if (c->spec_align < 0) c->spec_held = 0;
    // Where a block of its own guesses too, a copy begins short and grows while it holds.
    if (copied && hf && hf->can_draft()) draft.resize(std::min(draft.size(), std::max<size_t>(kDraftMost, 2 * c->spec_held)));
    if (draft_possible(c) && (!copied || c->spec_held < kSpecMinDraft)) {
        // The model's own block has its say before a copy begins, or goes on after going wrong: one that it contradicts is most often
        // wrong, and long.
        std::vector<int32_t> own;
        hf->draft(c->last_token, std::min(longest, kDraftMost), own);
        const size_t both = std::min(own.size(), draft.size());
        if (!copied || !both || !std::equal(own.begin(), own.begin() + both, draft.begin())) {
            draft.swap(own);
            follow = false;
        }
    }
    if (draft.empty() || (!copied && !draft_possible(c))) return -1;
    const size_t m = draft.size();
    std::vector<int32_t> in;
    in.reserve(m + 1);
    in.push_back(c->last_token);
    in.insert(in.end(), draft.begin(), draft.end());

    const size_t base = df ? df->cache_len() : hf->cache_len();
    std::vector<float> last_logits, &all = c->spec_logits;
    std::vector<HyBest>& best = c->spec_best;
    best.clear();
    // The largest logits are enough when the penalties can only lower them, whatever the round adds to the history.
    Sampler::DeviceParams need;
    const uint32_t wanted = hf && c->sampler.device_params(need) ? need.kk : 0;
    const bool read = df ? c->gf->step(*c->st.reader, in.data(), in.size(), last_logits, &all) : hf->guess(*c->st.reader, in.data(), in.size(), wanted, best, all);
    if (!read || (best.empty() ? all.size() % (m + 1) != 0 : best.size() != m + 1)) {
        c->st.last_error = "dense forward: speculative pass failed";
        if (!c->gf->last_fail().empty()) c->st.last_error += " (" + c->gf->last_fail() + ")";
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        invalidate_session(c);
        return 0;
    }
    const size_t V = all.size() / (m + 1);

    // The model's own choice at each position, in the context the previous choices made; stop at the first disagreement.
    c->history.push_back(c->last_token);                 // consumed, as in the one-token path
    if (c->kv_valid) c->kv_tokens.push_back(c->last_token);
    std::vector<int32_t> outs;
    outs.reserve(m + 1);
    std::vector<float> row(best.empty() ? V : 0);
    size_t accepted = 0;
    for (size_t i = 0; i <= m; ++i) {
        if (best.empty()) std::memcpy(row.data(), all.data() + i * V, V * sizeof(float));
        const int32_t tok = best.empty() ? c->sampler.sample(row, c->history)
                                         : c->sampler.sample_candidates(best[i].ids, best[i].values, c->history);
        outs.push_back(tok);
        if (i < m && tok == draft[i]) {
            ++accepted;
            c->history.push_back(tok);                   // the guess was right: it is consumed too
            if (c->kv_valid) c->kv_tokens.push_back(tok);
            continue;
        }
        break;
    }
    // The pass wrote m + 1 positions; the ones that count are the consumed token and the accepted guesses.
    if (df) df->truncate_cache(base + 1 + accepted);
    else if (!hf->keep(base + 1 + accepted)) {
        c->st.last_error = "hybrid forward: a guess could not be taken back";
        invalidate_session(c);
        return 0;
    }

    out_token = outs[0];
    for (size_t k = 1; k < outs.size(); ++k) c->spec_out.push_back(outs[k]);
    c->last_token = outs.back();

    ++c->spec_rounds_total;
    c->spec_proposed += m;
    c->spec_accepted += accepted;
    if (!follow) {
        if (c->spec_align >= 0) c->spec_align += (int64_t) accepted;
        c->draft_gain = 0.9 * c->draft_gain + 0.1 * (double) accepted;
        if (++c->draft_rounds >= 8 && c->draft_gain < kDraftGain) {
            c->draft_cooldown = kSpecCooldown;
            c->draft_rounds = 0;
            c->draft_gain = 2.0;
        }
        return 1;
    }
    // the copy goes on after the slot the model just filled (right or not: a renamed word keeps the source in step)
    c->spec_align = cont + (int64_t) accepted + 1;
    c->spec_held = accepted;
    // the gate: how many extra tokens a round brings, smoothed; a pass costs a bit more than a one-token step
    c->spec_gain = 0.6 * c->spec_gain + 0.4 * (double) accepted;
    if (++c->spec_rounds >= 3 && c->spec_gain < (hf ? kSpecGainHybrid : 0.7)) {
        c->spec_cooldown = kSpecCooldown;
        c->spec_rounds = 0;
        c->spec_gain = 1.5;
    }
    return 1;
}

// Whether there is a guess to check at this token. Looking for one costs nothing next to a decode, so a text that does not
// repeat keeps the pipelined path all along.
static bool spec_ready(EngineContext* c) {
    if (!spec_possible(c)) return false;
    if (c->spec_cooldown > 0) return draft_possible(c);
    std::vector<int32_t> draft;
    int64_t cont = 0;
    const HybridForward* hf = dynamic_cast<const HybridForward*>(c->gf);
    const size_t longest = hf ? std::min<size_t>((size_t) c->spec_max_draft, hf->max_guess() - 1) : (size_t) c->spec_max_draft;
    if (spec_draft(c->history, c->last_token, longest, c->spec_align, draft, cont)) { c->spec_dry = 0; return true; }
    if (c->spec_align >= 0) ++c->spec_align;                 // a plain token: the source moves on with it
    if (++c->spec_dry >= kSpecDryLimit) { c->spec_dry = 0; c->spec_align = -1; }
    return draft_possible(c);
}

static bool tool_needs_host(const EngineContext* c) {
    return rb_active(c) || !c->bias.empty() || c->json.constraining() || (c->tool.configured() && (c->tool.constraining() || c->tool.armed()));
}

bool engine_score_tokens(desireeia_ctx* ctx, const int32_t* tokens, size_t n, size_t from,
                         float* out_logprob, float* out_entropy) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !tokens || !out_logprob) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    DenseForward* df = c->gf ? dynamic_cast<DenseForward*>(c->gf) : nullptr;
    HybridForward* hf = c->gf ? dynamic_cast<HybridForward*>(c->gf) : nullptr;
    if ((!df && !hf) || !c->st.reader || from < 1 || from >= n) return false;
    c->cancel.store(false, std::memory_order_relaxed);
    // A scoring pass is not part of a generation: whatever was in flight is over, and the cache is about to hold
    // this text (kept in kv_tokens at the end, so a following predict can reuse its head).
    c->has_session = false;
    c->pending.clear();
    c->spec_out.clear();
    const size_t reuse = reusable_prefix(c, tokens, from);      // context positions [0, from - 1)
    if (reuse > 0 && df) df->truncate_cache(reuse);
    else if (reuse > 0) hf->truncate_cache(reuse);
    else c->gf->reset_cache();
    invalidate_session(c);

    const size_t last = n - 1;                                  // tokens [0, last) are consumed; token i + 1 is scored by row i
    size_t pos = reuse;
    std::vector<float> scratch, all;
    auto fail = [&](const char* what) {
        c->st.last_error = c->gf->was_cancelled() ? "scoring cancelled" : what;
        if (!c->gf->was_cancelled() && !c->gf->last_fail().empty()) c->st.last_error += " (" + c->gf->last_fail() + ")";
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        c->gf->reset_cache();
        return false;
    };
    if (pos < from - 1) {
        if (!c->gf->step(*c->st.reader, tokens + pos, from - 1 - pos, scratch)) return fail("dense forward: scoring prefill failed");
        pos = from - 1;
    }
    constexpr size_t kChunk = 64;                               // 64 rows of the whole vocabulary at a time
    while (pos < last) {
        const size_t m = std::min(kChunk, last - pos);
        if (!c->gf->step(*c->st.reader, tokens + pos, m, scratch, &all)) return fail("dense forward: scoring failed");
        if (all.size() % m != 0) return fail("dense forward: scoring returned an unexpected shape");
        const size_t V = all.size() / m;
        const size_t base = pos;
        parallel_units(m, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const float* x = all.data() + r * V;
                float mx = x[0];
                for (size_t i = 1; i < V; ++i) mx = std::max(mx, x[i]);
                double sum = 0.0, wsum = 0.0;
                for (size_t i = 0; i < V; ++i) {
                    const double e = std::exp((double) x[i] - (double) mx);
                    sum += e;
                    wsum += e * ((double) x[i] - (double) mx);
                }
                const double lse = std::log(sum);                // log-sum-exp relative to mx
                const int32_t target = tokens[base + r + 1];
                const size_t o = base + r + 1 - from;
                out_logprob[o] = (target >= 0 && (size_t) target < V) ? (float) (((double) x[target] - (double) mx) - lse) : -INFINITY;
                if (out_entropy) out_entropy[o] = (float) (lse - wsum / sum);   // nats
            }
        });
        pos += m;
    }
    c->kv_tokens.assign(tokens, tokens + last);
    c->kv_prefilled = last;
    c->kv_valid = true;
    return true;
}

// Logit bias: added to the logits of the listed tokens before every draw (host path, whole vocabulary).
bool engine_set_speculation(desireeia_ctx* ctx, int32_t max_draft) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || max_draft < 0 || max_draft > 32) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->spec_max_draft = max_draft;
    c->spec_cooldown = 0; c->spec_dry = 0; c->spec_rounds = 0; c->spec_gain = 1.5; c->spec_align = -1;
    c->draft_cooldown = 0; c->draft_rounds = 0; c->draft_gain = 2.0; c->spec_held = 0;
    if (max_draft == 0) c->spec_out.clear();
    return true;
}

bool engine_speculation_info(desireeia_ctx* ctx, uint64_t& rounds, uint64_t& proposed, uint64_t& accepted) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    rounds = c->spec_rounds_total; proposed = c->spec_proposed; accepted = c->spec_accepted;
    return true;
}

bool engine_set_logit_bias(desireeia_ctx* ctx, const int32_t* ids, const float* bias, size_t n) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || (n && (!ids || !bias))) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->bias.clear();
    for (size_t i = 0; i < n; ++i) c->bias.emplace_back(ids[i], bias[i]);
    return true;
}

bool engine_set_json_schema(desireeia_ctx* ctx, const std::string& schema, std::string& error) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->json_mask_cache.clear();
    if (!c->json.configure(schema, error)) return false;
    return true;
}

bool engine_set_tool_constraint(desireeia_ctx* ctx, const std::string& open_tag, const std::string& close_tag,
                                const std::vector<std::string>& tool_names) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->tool.configure(open_tag, close_tag, tool_names);
    return true;
}

// Text diffusion: the prompt is followed by a block of mask tokens, and each step
// runs the whole sequence once and writes in the masked positions it is surest of.
// The finished block is then handed out one token at a time through spec_out.
static bool diffusion_predict(EngineContext* c, DenseForward* df, const int32_t* tokens, size_t n_tokens,
                              int32_t& out_token) {
    auto fail = [&](const std::string& why) {
        c->st.last_error = "diffusion: " + why;
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        df->reset_cache();
        invalidate_session(c);
        return false;
    };
    auto env_or = [](const char* name, int fallback) {
        const char* v = std::getenv(name);
        const int n = v ? std::atoi(v) : 0;
        return n > 0 ? n : fallback;
    };
    uint32_t mask_id = 0;
    if (!c->st.reader->meta_u32("tokenizer.ggml.mask_token_id", mask_id)) return fail("the model declares no mask token");
    const size_t block = (size_t) env_or("DESIREEIA_DIFFUSION_LENGTH", 128);
    const int steps = env_or("DESIREEIA_DIFFUSION_STEPS", 64);
    const float eps = 1e-3f;
    const bool greedy = c->sampler.params().temperature <= 0.0f;

    std::vector<int32_t> seq(tokens, tokens + n_tokens);
    seq.resize(n_tokens + block, (int32_t) mask_id);
    std::vector<float> last, all, row;
    const std::vector<int32_t> no_history;
    for (int step = 0; step < steps; ++step) {
        std::vector<size_t> masked;
        for (size_t i = n_tokens; i < seq.size(); ++i) if (seq[i] == (int32_t) mask_id) masked.push_back(i);
        if (masked.empty()) break;
        df->reset_cache();
        if (!df->step(*c->st.reader, seq.data(), seq.size(), last, &all)) {
            return fail(df->was_cancelled() ? "cancelled" : "forward failed (" + df->last_fail() + ")");
        }
        const size_t n_vocab = all.size() / seq.size();
        struct Pick { float confidence; size_t pos; int32_t token; };
        std::vector<Pick> picks;
        picks.reserve(masked.size());
        for (const size_t pos : masked) {
            const float* lg = all.data() + (df->diffusion_shift_logits() && pos > 0 ? pos - 1 : pos) * n_vocab;
            size_t best = 0;
            for (size_t v = 1; v < n_vocab; ++v) if (lg[v] > lg[best]) best = v;
            int32_t token = (int32_t) best;
            if (!greedy) {
                row.assign(lg, lg + n_vocab);
                token = c->sampler.sample(row, no_history);
            }
            double sum = 0.0;
            for (size_t v = 0; v < n_vocab; ++v) sum += std::exp((double) lg[v] - lg[best]);
            picks.push_back({ (float) (std::exp((double) lg[token] - lg[best]) / sum), pos, token });
        }
        // How many to write in: a schedule linear in time, all of the rest at the last step.
        const float t = 1.0f - (float) step / steps * (1.0f - eps);
        const float s = 1.0f - (float) (step + 1) / steps * (1.0f - eps);
        const size_t count = step < steps - 1 ? (size_t) (masked.size() * (1.0f - s / t)) : masked.size();
        std::stable_sort(picks.begin(), picks.end(),
                         [](const Pick& a, const Pick& b) { return a.confidence > b.confidence; });
        for (size_t i = 0; i < count && i < picks.size(); ++i) seq[picks[i].pos] = picks[i].token;
    }
    df->reset_cache();

    invalidate_session(c);              // nothing in the cache can be reused
    c->has_session = true;
    c->pending.clear();
    c->spec_out.clear();
    for (size_t i = n_tokens; i < seq.size(); ++i) {
        c->spec_out.push_back(seq[i]);
        if (c->eog_ids.count(seq[i])) break;
    }
    // A block with no end token still has to end the generation.
    if ((c->spec_out.empty() || !c->eog_ids.count(c->spec_out.back())) && c->eos_id >= 0) c->spec_out.push_back(c->eos_id);
    if (c->spec_out.empty()) return fail("nothing generated");
    out_token = c->spec_out.front();
    c->spec_out.pop_front();
    return true;
}

static bool spec_possible(const EngineContext* c);
static bool draft_possible(const EngineContext* c);

bool engine_predict(desireeia_ctx* ctx, const int32_t* tokens, size_t n_tokens, int32_t& out_token) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (!c->gf || !c->st.reader || n_tokens == 0) return false;
    c->cancel.store(false, std::memory_order_relaxed);

    c->st.tokens.assign(tokens, tokens + n_tokens);
    if (DenseForward* df = dynamic_cast<DenseForward*>(c->gf); df && df->diffusion())
        return diffusion_predict(c, df, tokens, n_tokens, out_token);

    // Session: keep the K/V of the prefix shared with the previous call and
    // prefill only what is new; with no shared prefix this is the old full
    // reset + prefill.
    size_t reuse = reusable_prefix(c, tokens, n_tokens);
    if (c->prefix_budget > 0 && c->session_mode != 0) {
        // The live prompt is about to be overwritten: keep it if it is worth it, then see whether the prefix store
        // holds more of the NEW prompt than the live session does.
        prefix_store_save_live(c, reuse);
        size_t entry = 0;
        const size_t stored = prefix_store_find(c, tokens, n_tokens, entry);
        if (stored > reuse) {
            const size_t live_cached = c->kv_valid ? reuse : 0;
            c->gf->reset_cache();
            if (prefix_store_restore(c, entry, stored)) {
                reuse = stored;
                ++c->prefix_hits;
                c->prefix_restored_tokens += stored - live_cached;
            } else {
                invalidate_session(c);
                reuse = 0;
            }
        }
    }
    if (reuse == 0) c->gf->reset_cache();
    else if (HybridForward* hf = dynamic_cast<HybridForward*>(c->gf)) hf->truncate_cache(reuse);
    else if (Dsv4Forward* v4 = dynamic_cast<Dsv4Forward*>(c->gf)) v4->truncate_cache(reuse);
    else static_cast<DenseForward*>(c->gf)->truncate_cache(reuse);
    c->last_reused = reuse;

    std::vector<float> logits;
    if (!c->gf->step(*c->st.reader, tokens + reuse, n_tokens - reuse, logits)) {
        c->st.last_error = c->gf->was_cancelled() ? "prefill cancelled" : "dense forward: prefill failed";
        if (!c->gf->was_cancelled() && !c->gf->last_fail().empty()) c->st.last_error += " (" + c->gf->last_fail() + ")";
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        c->gf->reset_cache();
        invalidate_session(c);
        return false;
    }
    c->kv_tokens.assign(tokens, tokens + n_tokens);
    // Positions [0, reuse) keep the provenance they had (in exact mode they
    // were prefilled); [reuse, n_tokens) were just prefilled.
    c->kv_prefilled = n_tokens;
    c->kv_valid = true;
    // The history for the repetition penalties is the prompt itself: the
    // first generated token must not repeat what's already written.
    c->history.assign(tokens, tokens + n_tokens);
    c->tool.reset();
    c->json.reset();
    c->spec_align = -1;
    c->sampler.set_generation_start(n_tokens);
    c->sampler.set_dry_suspended(false);
    c->dry_tail.clear();
    c->in_tool_text = false;
    c->gen_start_idx = (size_t) n_tokens;
    rb_reset(c, tokens, n_tokens);
    if (!c->bias.empty()) bias_apply(c, logits);
    if (c->json.constraining()) tool_mask(c, logits);
    out_token = c->sampler.sample(logits, c->history);
    rb_apply(c, out_token);
    tool_accept(c, out_token);
    c->last_token = out_token;
    c->has_session = true;
    c->pending.clear();
    c->spec_out.clear();
    // The drafting block reads the prompt now: it is part of reading it, not of writing the answer.
    if (spec_possible(c) && draft_possible(c)) {
        std::vector<int32_t> first;
        static_cast<HybridForward*>(c->gf)->draft(out_token, 1, first);
    }
    return true;
}

// Phase 9 - Prompt Lookup Decoding: verifies up to kMaxDraft candidate
// tokens (found via n-gram repetition in the history generated so far) in
// A SINGLE batched pass (Phase 8), instead of one token at a time.
// Implemented and measured (2026-09-07) on gemma3-4b Q4_K_M with a generic,
// non-repetitive prompt: NEGATIVE RESULT, not enabled by default.
// Real trace (kNgramLen=3, kMaxDraft=4): most rounds find only K=1-2 with a
// very low acceptance rate (accepted=0 or 1 almost always, never more than
// 1 observed). Since the verification cost scales with K (the lm_head,
// ~525MB for gemma3-4b, is still read/decoded once but the dot-product has
// to be computed for every K column), a K=2 round with accepted<=1 gains
// nothing and costs more than a normal single-token decode: measured decode
// throughput 4.42 tok/s vs 7.3 tok/s baseline (worse, not better). The
// technique remains valid in theory for highly repetitive workloads
// (code-edit, RAG that repeats the context), but needs an adaptive gate
// (e.g. tracking the recent acceptance rate and disabling speculation
// when it drops below a threshold) before it can be left on by default:
// not implemented in this session, see Phase 9 in engine_gap_analysis.md.
// The infrastructure below (step() with all_logits, DenseForward::
// truncate_cache, find_ngram_continuation above) remains available and
// tested regardless, for when the gate gets added.
#ifdef DESIREEIA_CUDA_ENABLED
// Pipelined decode: 1 token returned, 0 failure, -1 not applicable (nothing
// done). Each call returns the token the step in flight drew, after
// queueing the next step - which consumes that token straight from the
// device and draws the one after - so the GPU never waits for the host.
static int next_token_pipelined(EngineContext* c, int32_t& out_token) {
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    Sampler::DeviceParams dp{};
    if (!c->pipe && (!df || g_live_contexts.load() != 1 || !df->pipeline_supported() ||
                     !c->sampler.device_params(dp))) {
        return -1;
    }
    if (c->pipe && !c->sampler.device_params(dp)) { drain_pipeline(c); return -1; }
    auto args = [&](int append_input, uint32_t slot) {
        CudaSampleArgs a{};
        a.temperature = dp.temperature; a.top_k = dp.top_k; a.top_p = dp.top_p;
        a.penalty_repeat = dp.penalty_repeat; a.penalty_freq = dp.penalty_freq;
        a.penalty_present = dp.penalty_present; a.penalty_last_n = dp.penalty_last_n;
        a.kk = dp.kk;
        a.u = dp.temperature > 0.0f ? c->sampler.draw_uniform() : 0.0f;
        a.append_input = append_input;
        a.slot = slot;
        return a;
    };
    auto fail = [&](const char* what) {
        c->st.last_error = std::string("dense forward: ") + what;
        if (!c->gf->last_fail().empty()) c->st.last_error += " (" + c->gf->last_fail() + ")";
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        c->pipe = false;
        invalidate_session(c);
        return 0;
    };
    uint32_t cur_slot;
    const int32_t tk = c->last_token;
    if (!c->pipe) {
        // First pipelined token: the step consuming last_token (known on the
        // host) draws on the device, then the pipeline starts.
        c->history.push_back(tk);
        if (cuda_sample_history(c->history.data(), c->history.size()) != DESIREEIA_OK) {
            c->history.pop_back();
            return -1;
        }
        const std::mt19937 before = c->sampler.rng_state();
        const CudaSampleArgs a = args(0, 0);
        const int r = df->decode_launch(*c->st.reader, tk, a, c->decode_logits);
        if (r == 0) {                                // ran, but drew nothing: sample on the host
            c->sampler.set_rng_state(before);
            if (c->kv_valid) c->kv_tokens.push_back(tk);
            out_token = c->sampler.sample(c->decode_logits, c->history);
            c->last_token = out_token;
            return 1;
        }
        if (r < 0) { c->history.pop_back(); return fail("decode failed"); }
        if (c->kv_valid) c->kv_tokens.push_back(tk);
        cur_slot = 0;
    } else {
        // The step in flight consumed last_token: it is part of the sequence now.
        c->history.push_back(tk);
        if (c->kv_valid) c->kv_tokens.push_back(tk);
        cur_slot = c->pipe_slot;
        c->pipe = false;
    }
    // Queue the next step: its input is the token being drawn in cur_slot.
    const uint32_t next_slot = (cur_slot + 1) & 3;
    const std::mt19937 before = c->sampler.rng_state();
    const CudaSampleArgs a = args(1, next_slot);
    std::vector<float> unused;
    const int r = df->decode_launch(*c->st.reader, -1, a, unused);
    if (r == 1) {
        c->pipe = true;
        c->pipe_slot = next_slot;
        c->pipe_rng = before;
    } else {
        c->sampler.set_rng_state(before);            // no step in flight: the draw did not happen
        if (r < 0) {
            int32_t ignore = -1;
            cuda_sample_wait(cur_slot, ignore);
            return fail("decode failed");
        }
    }
    int32_t tok = -1;
    if (cuda_sample_wait(cur_slot, tok) != DESIREEIA_OK) return fail("reading the drawn token failed");
    out_token = tok;
    c->last_token = tok;
    return 1;
}
#endif

bool engine_next_token(desireeia_ctx* ctx, int32_t& out_token) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->gf || !c->st.reader || !c->has_session) return false;

    // Tokens a speculative round already decided: nothing to compute, the cache and the history are already past them.
    if (!c->spec_out.empty()) {
        out_token = c->spec_out.front();
        c->spec_out.pop_front();
        return true;
    }
    if (DenseForward* df = dynamic_cast<DenseForward*>(c->gf); df && df->diffusion()) return false;   // block used up
    if (c->spec_cooldown > 0) { --c->spec_cooldown; if (c->spec_align >= 0) ++c->spec_align; }
    if (c->draft_cooldown > 0) --c->draft_cooldown;

    const bool guess = spec_ready(c);
#ifdef DESIREEIA_CUDA_ENABLED
    if (!guess && !tool_needs_host(c)) {
        const int r = next_token_pipelined(c, out_token);
        if (r == 1) {
            tool_accept(c, out_token);
            // The step in flight was launched with the looping token: drain it so the cache matches what the caller got.
            if (loop_guard(c, out_token)) { drain_pipeline(c); return true; }
            // The step already in flight drew the next token unconstrained:
            // undo it so that token is drawn under the mask.
            if (tool_needs_host(c)) drain_pipeline(c);
        }
        if (r >= 0) return r == 1;                  // -1: not applicable, the step-by-step path below
    } else {
        drain_pipeline(c);
    }
#endif
    if (guess) {
        const int r = spec_round(c, out_token);
        if (r >= 0) return r == 1;
    }
    int32_t tk = c->last_token;
    // Reused across tokens: a whole vocabulary (~1 MB) allocated and zeroed
    // on every token was measurable next to the sampling itself.
    std::vector<float>& logits = c->decode_logits;
    // `tk` (the token just consumed) enters the history BEFORE sampling:
    // it's exactly the immediate repetition that the penalties need to
    // be able to see.
    c->history.push_back(tk);
    // When the sampler can work from the largest logits alone, the engine
    // selects them on the device and only those come back (not the whole
    // vocabulary); the token drawn is the same.
    int got = 0;
    // The mask needs the whole vocabulary, not just the top candidates.
    const bool constrained = c->tool.constraining() || c->json.constraining();
    const bool masking = constrained || !c->bias.empty();
    const uint32_t kk = masking ? 0 : c->sampler.candidates_needed(c->history);
    if (kk) got = c->gf->step_candidates(*c->st.reader, &tk, 1, kk, c->cand_ids, c->cand_vals, logits);
    const bool ok = got == 0 ? c->gf->step(*c->st.reader, &tk, 1, logits) : got > 0;
    if (!ok) {
        c->history.pop_back();
        c->st.last_error = "dense forward: decode failed";
        if (!c->gf->last_fail().empty()) c->st.last_error += " (" + c->gf->last_fail() + ")";
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        invalidate_session(c);
        return false;
    }
    // The token just consumed is now in the cache too.
    if (c->kv_valid) c->kv_tokens.push_back(tk);
    if (masking && got != 1) {
        bias_apply(c, logits);
        if (constrained) tool_mask(c, logits);
    }
    c->sampler.set_dry_suspended(c->tool.constraining() || c->json.constraining() || c->in_tool_text);
    out_token = got == 1 ? c->sampler.sample_candidates(c->cand_ids, c->cand_vals, c->history)
                         : c->sampler.sample(logits, c->history);
    rb_apply(c, out_token);
    tool_accept(c, out_token);
    loop_guard(c, out_token);
    c->last_token = out_token;
    return true;
}

bool engine_set_sampling(desireeia_ctx* ctx, const desireeia_sampling& p) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    SamplerParams sp;
    sp.temperature     = p.temperature;
    sp.top_k           = p.top_k;
    sp.top_p           = p.top_p;
    sp.penalty_repeat  = p.penalty_repeat;
    sp.penalty_freq    = p.penalty_freq;
    sp.penalty_present = p.penalty_present;
    sp.penalty_last_n  = p.penalty_last_n;
    sp.seed            = p.seed;
    c->sampler.configure(sp);
    return true;
}

bool engine_set_sampling_ext(desireeia_ctx* ctx, const desireeia_sampling_ext& p) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    SamplerExt e;
    e.min_p           = p.min_p < 0.0f ? 0.0f : p.min_p;
    e.dry_multiplier  = p.dry_multiplier < 0.0f ? 0.0f : p.dry_multiplier;
    e.dry_base        = p.dry_base > 1.0f ? p.dry_base : 1.75f;
    e.dry_allowed_len = p.dry_allowed_length > 0 ? p.dry_allowed_length : 2;
    e.dry_last_n      = p.dry_last_n;
    c->sampler.configure_ext(e);
    return true;
}

bool engine_get_sampling_ext(const desireeia_ctx* ctx, desireeia_sampling_ext& out) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    const SamplerExt& e = c->sampler.ext();
    out.min_p = e.min_p;
    out.dry_multiplier = e.dry_multiplier;
    out.dry_base = e.dry_base;
    out.dry_allowed_length = e.dry_allowed_len;
    out.dry_last_n = e.dry_last_n;
    return true;
}

bool engine_set_reasoning_budget(desireeia_ctx* ctx, int32_t max_tokens, const std::string& open_tag,
                                 const std::string& close_tag) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->rb_max = max_tokens > 0 ? max_tokens : 0;
    c->rb_open = open_tag;
    c->rb_close = close_tag;
    c->rb_state = 0;
    c->rb_count = 0;
    c->rb_forced.clear();
    c->rb_tail.clear();
    return true;
}

bool engine_set_confidence_tracking(desireeia_ctx* ctx, bool enabled) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->sampler.set_track_stats(enabled);
    return true;
}

bool engine_get_token_stats(const desireeia_ctx* ctx, float& logprob, float& entropy, float& max_prob) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    const TokenStats& t = c->sampler.last_stats();
    if (!t.valid) return false;
    logprob = t.logprob;
    entropy = t.entropy;
    max_prob = t.max_prob;
    return true;
}

bool engine_set_top_candidates(desireeia_ctx* ctx, int32_t k) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || k < 0 || k > TokenStats::kTopMax) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    c->sampler.set_track_top((int) k);
    return true;
}

bool engine_get_top_candidates(const desireeia_ctx* ctx, int32_t* ids, float* logprobs, int32_t capacity, int32_t& n) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c || !ids || !logprobs || capacity < 0) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    const TokenStats& t = c->sampler.last_stats();
    if (!t.valid || t.top_n <= 0) return false;
    n = std::min<int32_t>(t.top_n, capacity);
    for (int32_t i = 0; i < n; ++i) { ids[i] = t.top_id[i]; logprobs[i] = t.top_lp[i]; }
    return true;
}

bool engine_set_prefix_cache(desireeia_ctx* ctx, uint64_t budget_bytes, int32_t min_tokens) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    if (budget_bytes > 0 && !dynamic_cast<DenseForward*>(c->gf)) return false;   // recurrent state cannot be rewound to a position
    c->prefix_budget = budget_bytes;
    c->prefix_min_tokens = min_tokens < 16 ? 16 : min_tokens;
    if (budget_bytes == 0) {
        c->prefix_store.clear(); c->prefix_store.shrink_to_fit();
        c->prefix_hits = c->prefix_restored_tokens = c->prefix_saved_entries = 0;   // off = a clean slate
    }
    else prefix_store_trim(c);
    return true;
}

bool engine_prefix_cache_info(desireeia_ctx* ctx, uint64_t& bytes, int32_t& entries, uint64_t& hits, uint64_t& restored_tokens) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    bytes = prefix_store_bytes(c);
    entries = (int32_t) c->prefix_store.size();
    hits = c->prefix_hits;
    restored_tokens = c->prefix_restored_tokens;
    return true;
}

bool engine_set_attention_probe(desireeia_ctx* ctx, bool enabled) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    if (!c->gf) return false;
    if (!c->gf->set_attention_probe(enabled)) return false;
    c->sampler.set_force_host(enabled);   // no draw ahead of the probe: each token is read before the next is decoded
    return true;
}

bool engine_attention_shape(desireeia_ctx* ctx, uint32_t& layers, uint32_t& heads, uint32_t& positions, uint32_t& total) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->gf) return false;
    return c->gf->attention_probe_shape(layers, heads, positions, total);
}

bool engine_attention_read(desireeia_ctx* ctx, uint32_t layer, int32_t head, float* out, int32_t capacity, int32_t& n) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->gf) return false;
    return c->gf->attention_probe_read(layer, head, out, capacity, n);
}

bool engine_get_sampling(const desireeia_ctx* ctx, desireeia_sampling& out) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    const SamplerParams& sp = c->sampler.params();
    out.temperature     = sp.temperature;
    out.top_k           = sp.top_k;
    out.top_p           = sp.top_p;
    out.penalty_repeat  = sp.penalty_repeat;
    out.penalty_freq    = sp.penalty_freq;
    out.penalty_present = sp.penalty_present;
    out.penalty_last_n  = sp.penalty_last_n;
    out.seed            = sp.seed;
    return true;
}

bool engine_load_lora(desireeia_ctx* ctx, const char* lora_gguf_path, float scale, std::string& err) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !lora_gguf_path) { err = "invalid argument"; return false; }
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (!c->gf) {
        err = "model has no generative forward engine (LoRA requires a dense/MLA model, not a BERT encoder)";
        return false;
    }
    // Different weights = the cached K/V no longer match the tokens.
    invalidate_session(c);
    if (!c->gf->load_lora(lora_gguf_path, scale, err)) {
        if (c->st.log) c->st.log(3, err.c_str());
        return false;
    }
    return true;
}

bool engine_clear_lora(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (c->gf) c->gf->clear_lora();
    invalidate_session(c);
    return true;
}

bool engine_session_reset(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (c->gf) c->gf->reset_cache();
    invalidate_session(c);
    c->has_session = false;
    c->pending.clear();
    c->spec_out.clear();
    c->last_reused = 0;
    return true;
}

namespace {
constexpr uint32_t kSessionMagic = 0x564B5344;   // "DSKV"
constexpr uint32_t kSessionVersion = 1;

// Paths cross the ABI as UTF-8; on Windows the narrow CRT functions read
// them in the ANSI code page, so a user folder with an accent would fail.
std::FILE* open_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
    wchar_t wmode[8] = {};
    for (size_t i = 0; mode[i] && i < 7; ++i) wmode[i] = (wchar_t) mode[i];
    return _wfopen(std::filesystem::u8path(path).c_str(), wmode);
#else
    return std::fopen(path.c_str(), mode);
#endif
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// Identity of the loaded model: file size, the first 64 KB (GGUF header and
// metadata) and the shape the cache depends on. Cheap enough to compute on
// every save/load, strict enough that a different model - or the same name
// with other weights - never restores a cache it did not produce.
uint64_t model_identity(const EngineContext* c, const DenseForward* df) {
    uint64_t h = 1469598103934665603ULL;
    std::FILE* f = open_utf8(c->st.meta.path, "rb");
    if (f) {
        std::fseek(f, 0, SEEK_END);
        const long long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        h = fnv1a(h, &size, sizeof(size));
        std::vector<uint8_t> head(64 * 1024);
        const size_t got = std::fread(head.data(), 1, head.size(), f);
        h = fnv1a(h, head.data(), got);
        std::fclose(f);
    }
    h = fnv1a(h, c->st.meta.arch.data(), c->st.meta.arch.size());
    const uint64_t shape[4] = { c->st.meta.n_layers, c->st.meta.n_vocab,
                                (uint64_t) df->kv_bytes_per_pos(), df->kv_quantized() ? 1u : 0u };
    return fnv1a(h, shape, sizeof(shape));
}
} // namespace

// Layout of a session image (little-endian, as every supported target):
//   u32 magic "DSKV" | u32 version | u64 model identity | u64 bytes per
//   position per layer | u64 n | i32 tokens[n] | K layer by layer | V same.
constexpr size_t kSessionHeader = 4 + 4 + 8 + 8 + 8;

size_t engine_session_image_size(desireeia_ctx* ctx, size_t n_prefix) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    const DenseForward* df = dynamic_cast<const DenseForward*>(c->gf);
    if (!df || df->kv_bytes_per_pos() == 0 || !c->kv_valid || c->kv_prefilled == 0) return 0;
    size_t n = std::min(c->kv_prefilled, df->cache_len());
    if (n_prefix > 0) n = std::min(n, n_prefix);
    return kSessionHeader + n * sizeof(int32_t) + 2 * (size_t) c->st.meta.n_layers * n * df->kv_bytes_per_pos();
}

bool engine_session_serialize(desireeia_ctx* ctx, size_t n_prefix, std::vector<uint8_t>& out, std::string& err) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) { err = "invalid argument"; return false; }
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    if (!df || df->kv_bytes_per_pos() == 0) { err = "this model's cache cannot be saved"; return false; }
    if (!c->kv_valid || c->kv_prefilled == 0) { err = "no prefilled session to save"; return false; }
    size_t n = std::min(c->kv_prefilled, df->cache_len());
    if (n_prefix > 0) n = std::min(n, n_prefix);

    std::vector<uint8_t> k, v;
    if (!df->export_kv(n, k, v)) { err = "cache export failed"; return false; }
    const uint64_t id = model_identity(c, df);
    const uint64_t bpp = df->kv_bytes_per_pos();
    const uint64_t n64 = n;
    out.resize(kSessionHeader + n * sizeof(int32_t) + k.size() + v.size());
    uint8_t* p = out.data();
    auto put = [&p](const void* src, size_t bytes) { std::memcpy(p, src, bytes); p += bytes; };
    put(&kSessionMagic, 4);
    put(&kSessionVersion, 4);
    put(&id, 8);
    put(&bpp, 8);
    put(&n64, 8);
    put(c->kv_tokens.data(), n * sizeof(int32_t));
    put(k.data(), k.size());
    put(v.data(), v.size());
    return true;
}

bool engine_session_deserialize(desireeia_ctx* ctx, const uint8_t* data, size_t size, size_t& out_tokens,
                                std::string& err) {
    out_tokens = 0;
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || (!data && size > 0)) { err = "invalid argument"; return false; }
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    if (!df || df->kv_bytes_per_pos() == 0) { err = "this model's cache cannot be restored"; return false; }
    if (size < kSessionHeader) { err = "truncated session data"; return false; }
    uint32_t magic = 0, version = 0;
    uint64_t id = 0, bpp = 0, n = 0;
    const uint8_t* p = data;
    auto get = [&p](void* dst, size_t bytes) { std::memcpy(dst, p, bytes); p += bytes; };
    get(&magic, 4);
    get(&version, 4);
    get(&id, 8);
    get(&bpp, 8);
    get(&n, 8);
    if (magic != kSessionMagic || version != kSessionVersion) { err = "not a session file of this engine version"; return false; }
    if (id != model_identity(c, df)) { err = "session saved for a different model or cache layout"; return false; }
    if (bpp != df->kv_bytes_per_pos() || n == 0 || n > (1ull << 24)) { err = "session cache layout mismatch"; return false; }
    const size_t layer_bytes = (size_t) c->st.meta.n_layers * n * bpp;
    if (size != kSessionHeader + n * sizeof(int32_t) + 2 * layer_bytes) { err = "truncated session data"; return false; }
    std::vector<int32_t> tokens(n);
    get(tokens.data(), n * sizeof(int32_t));
    const uint8_t* k = p;
    const uint8_t* v = p + layer_bytes;
    if (!df->import_kv(n, k, v)) { err = "cache import failed (memory?)"; return false; }
    c->kv_tokens = std::move(tokens);
    c->kv_prefilled = n;
    c->kv_valid = true;
    c->has_session = false;   // nothing to continue from until the next predict
    c->pending.clear();
    c->spec_out.clear();
    c->last_reused = 0;
    out_tokens = n;
    return true;
}

bool engine_session_save(desireeia_ctx* ctx, const char* path, size_t n_prefix, std::string& err) {
    if (!path) { err = "invalid argument"; return false; }
    std::vector<uint8_t> image;
    if (!engine_session_serialize(ctx, n_prefix, image, err)) return false;
    const std::string tmp = std::string(path) + ".tmp";
    std::FILE* f = open_utf8(tmp, "wb");
    if (!f) { err = "cannot create " + tmp; return false; }
    bool ok = std::fwrite(image.data(), 1, image.size(), f) == image.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    const auto tmp_p = std::filesystem::u8path(tmp);
    if (!ok) { std::filesystem::remove(tmp_p, ec); err = "write failed: " + tmp; return false; }
    // rename replaces an existing file atomically on every platform
    // (MoveFileEx with REPLACE_EXISTING on Windows).
    std::filesystem::rename(tmp_p, std::filesystem::u8path(path), ec);
    if (ec) { std::filesystem::remove(tmp_p, ec); err = "cannot rename to " + std::string(path); return false; }
    return true;
}

// ---- prefix store on disk -------------------------------------------------
// One file per kept prompt, in the session image layout (so the same checks apply: magic, version, model identity and
// cache layout), named after a hash of its tokens. Lets the most used prompts (a chat app's system prompt) survive a restart.

static uint64_t prefix_tokens_hash(const std::vector<int32_t>& t) {
    uint64_t h = 1469598103934665603ull;
    for (int32_t v : t) { h ^= (uint32_t) v; h *= 1099511628211ull; }
    return h;
}

bool engine_prefix_cache_save(desireeia_ctx* ctx, const char* dir, int32_t& written, std::string& err) {
    written = 0;
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !dir) { err = "invalid argument"; return false; }
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    const DenseForward* df = dynamic_cast<const DenseForward*>(c->gf);
    if (!df || df->kv_bytes_per_pos() == 0) { err = "this model's cache cannot be saved"; return false; }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::u8path(dir), ec);
    if (ec) { err = "cannot create " + std::string(dir); return false; }
    const uint64_t id = model_identity(c, df);
    const uint64_t bpp = df->kv_bytes_per_pos();
    for (const auto& e : c->prefix_store) {
        const uint64_t n64 = e.tokens.size();
        char name[64];
        std::snprintf(name, sizeof(name), "%016llx.dskv", (unsigned long long) prefix_tokens_hash(e.tokens));
        const std::string path = (std::filesystem::u8path(dir) / name).u8string();
        const std::string tmp = path + ".tmp";
        std::FILE* f = open_utf8(tmp, "wb");
        if (!f) { err = "cannot create " + tmp; return false; }
        bool ok = std::fwrite(&kSessionMagic, 4, 1, f) == 1 && std::fwrite(&kSessionVersion, 4, 1, f) == 1 &&
                  std::fwrite(&id, 8, 1, f) == 1 && std::fwrite(&bpp, 8, 1, f) == 1 && std::fwrite(&n64, 8, 1, f) == 1 &&
                  std::fwrite(e.tokens.data(), sizeof(int32_t), e.tokens.size(), f) == e.tokens.size() &&
                  std::fwrite(e.k.data(), 1, e.k.size(), f) == e.k.size() && std::fwrite(e.v.data(), 1, e.v.size(), f) == e.v.size();
        ok = (std::fclose(f) == 0) && ok;
        if (!ok) { std::filesystem::remove(std::filesystem::u8path(tmp), ec); err = "write failed: " + tmp; return false; }
        std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(path), ec);
        if (ec) { std::filesystem::remove(std::filesystem::u8path(tmp), ec); err = "cannot rename to " + path; return false; }
        ++written;
    }
    return true;
}

bool engine_prefix_cache_load(desireeia_ctx* ctx, const char* dir, int32_t& loaded, std::string& err) {
    loaded = 0;
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !dir) { err = "invalid argument"; return false; }
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(c);
    const DenseForward* df = dynamic_cast<const DenseForward*>(c->gf);
    if (!df || df->kv_bytes_per_pos() == 0) { err = "this model's cache cannot be restored"; return false; }
    if (c->prefix_budget == 0) { err = "the prefix store is off: set a budget first"; return false; }
    std::error_code ec;
    const auto root = std::filesystem::u8path(dir);
    if (!std::filesystem::is_directory(root, ec)) return true;   // nothing saved yet is not an error
    const uint64_t id = model_identity(c, df);
    const uint64_t want_bpp = df->kv_bytes_per_pos();
    const size_t layers = c->st.meta.n_layers;
    for (const auto& de : std::filesystem::directory_iterator(root, ec)) {
        if (de.path().extension() != ".dskv") continue;
        std::FILE* f = open_utf8(de.path().u8string(), "rb");
        if (!f) continue;
        uint32_t magic = 0, version = 0;
        uint64_t fid = 0, bpp = 0, n = 0;
        bool ok = std::fread(&magic, 4, 1, f) == 1 && std::fread(&version, 4, 1, f) == 1 && std::fread(&fid, 8, 1, f) == 1 &&
                  std::fread(&bpp, 8, 1, f) == 1 && std::fread(&n, 8, 1, f) == 1;
        // Files of another model, another cache layout or another engine version are left alone, not an error.
        ok = ok && magic == kSessionMagic && version == kSessionVersion && fid == id && bpp == want_bpp && n > 0 && n < (1ull << 24);
        EngineContext::PrefixEntry e;
        if (ok) {
            e.tokens.resize((size_t) n);
            e.k.resize(layers * (size_t) n * (size_t) bpp);
            e.v.resize(e.k.size());
            ok = std::fread(e.tokens.data(), sizeof(int32_t), e.tokens.size(), f) == e.tokens.size() &&
                 std::fread(e.k.data(), 1, e.k.size(), f) == e.k.size() && std::fread(e.v.data(), 1, e.v.size(), f) == e.v.size();
        }
        std::fclose(f);
        if (!ok || e.bytes() > c->prefix_budget) continue;
        bool known = false;
        for (const auto& o : c->prefix_store)
            if (o.tokens.size() >= e.tokens.size() && std::equal(e.tokens.begin(), e.tokens.end(), o.tokens.begin())) { known = true; break; }
        if (known) continue;
        e.stamp = ++c->prefix_clock;
        c->prefix_store.push_back(std::move(e));
        ++loaded;
        prefix_store_trim(c);
    }
    return true;
}

bool engine_session_load(desireeia_ctx* ctx, const char* path, size_t& out_tokens, std::string& err) {
    out_tokens = 0;
    if (!path) { err = "invalid argument"; return false; }
    std::FILE* f = open_utf8(path, "rb");
    if (!f) { err = "cannot open " + std::string(path); return false; }
    std::vector<uint8_t> image;
    uint8_t buf[1 << 16];
    size_t got;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) image.insert(image.end(), buf, buf + got);
    std::fclose(f);
    return engine_session_deserialize(ctx, image.data(), image.size(), out_tokens, err);
}

void engine_cancel(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (c) c->cancel.store(true, std::memory_order_relaxed);   // no lock: a predict holds it
}

bool engine_was_cancelled(const desireeia_ctx* ctx) {
    const EngineContext* c = reinterpret_cast<const EngineContext*>(ctx);
    return c && c->gf && c->gf->was_cancelled();
}

void engine_set_progress(desireeia_ctx* ctx, void (*cb)(uint64_t, uint64_t, void*), void* user) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mtx);
    c->hooks.progress = cb;
    c->hooks.user = user;
}

void engine_set_log(desireeia_ctx* ctx, LogFn log) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mtx);
    c->st.log = std::move(log);
}

bool engine_reserve(desireeia_ctx* ctx, size_t n_positions) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    return c->gf && c->gf->reserve_positions(n_positions);
}

bool engine_trim(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (!c->gf) return false;
    c->gf->release_cache();
    invalidate_session(c);
    return true;
}

std::string engine_last_error(const desireeia_ctx* ctx) {
    const EngineContext* c = reinterpret_cast<const EngineContext*>(ctx);
    return c ? c->st.last_error : std::string();
}

bool engine_set_session_reuse(desireeia_ctx* ctx, int mode) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || mode < 0 || mode > 2) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    c->session_mode = mode;
    if (mode == 0) invalidate_session(c);
    return true;
}

size_t engine_last_reused_tokens(const desireeia_ctx* ctx) {
    const EngineContext* c = reinterpret_cast<const EngineContext*>(ctx);
    return c ? c->last_reused : 0;
}

bool engine_load_prerouter(desireeia_ctx* ctx, const char* path, std::string& err) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !path) { err = "invalid argument"; return false; }
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (!c->gf) {
        err = "model has no generative forward engine (prerouter requires a dense/MLA MoE model)";
        return false;
    }
    if (!c->gf->load_prerouter(path, err)) {
        if (c->st.log) c->st.log(3, err.c_str());
        return false;
    }
    return true;
}

bool engine_clear_prerouter(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (c->gf) c->gf->clear_prerouter();
    return true;
}

bool engine_set_prerouter_heuristic(desireeia_ctx* ctx, bool enabled) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (c->gf) c->gf->set_prerouter_heuristic(enabled);
    return true;
}

// Renders the model's Jinja template. The tokenizer adds BOS itself, so a
// leading bos_token the template printed is dropped (it would be doubled).
static bool render_jinja(const EngineContext* c, const jinja::Value& messages, const jinja::Value* tools,
                         bool add_assistant, std::string& out) {
    if (!c->jinja_template) return false;
    std::string bos, eos;
    if (c->has_tok) {
        if (c->bos_id >= 0) c->tok.piece(c->bos_id, bos);
        if (c->eos_id >= 0) c->tok.piece(c->eos_id, eos);
    }
    jinja::Value vars = jinja::Value::object();
    vars.set("messages", messages);
    vars.set("add_generation_prompt", jinja::Value(add_assistant));
    vars.set("bos_token", jinja::Value(bos));
    vars.set("eos_token", jinja::Value(eos));
    if (tools && !tools->is_none() && !tools->is_undefined()) vars.set("tools", *tools);
    try {
        out = c->jinja_template->render(vars);
    } catch (const std::exception& e) {
        if (c->st.log) c->st.log(4, (std::string("chat template failed, using the built-in format: ") + e.what()).c_str());
        return false;
    }
    if (!bos.empty() && out.compare(0, bos.size(), bos) == 0) out.erase(0, bos.size());
    return true;
}

bool engine_apply_chat_template(const desireeia_ctx* ctx,
                                const char** roles, const char** contents, size_t n_messages,
                                bool add_assistant, std::string& out) {
    const EngineContext* c = reinterpret_cast<const EngineContext*>(ctx);
    if (!c) return false;
    std::vector<ChatMessage> chat;
    chat.reserve(n_messages);
    jinja::Value messages = jinja::Value::array();
    for (size_t i = 0; i < n_messages; ++i) {
        chat.push_back({roles[i] ? roles[i] : "", contents[i] ? contents[i] : ""});
        messages.arr().push_back(jinja::Value::object({{"role", jinja::Value(chat.back().role)},
                                                       {"content", jinja::Value(chat.back().content)}}));
    }
    if (render_jinja(c, messages, nullptr, add_assistant, out)) return true;
    out = apply_chat_template(c->chat_template, chat, add_assistant);
    return true;
}

bool engine_apply_chat_template_json(const desireeia_ctx* ctx, const std::string& messages_json,
                                     const std::string& tools_json, bool add_assistant, std::string& out) {
    const EngineContext* c = reinterpret_cast<const EngineContext*>(ctx);
    if (!c) return false;
    jinja::Value messages, tools;
    try {
        messages = jinja::parse_json(messages_json);
        if (!tools_json.empty()) tools = jinja::parse_json(tools_json);
    } catch (const std::exception& e) {
        if (c->st.log) c->st.log(3, (std::string("chat template: bad JSON: ") + e.what()).c_str());
        return false;
    }
    if (!messages.is_array()) return false;
    if (render_jinja(c, messages, tools.is_undefined() ? nullptr : &tools, add_assistant, out)) return true;
    // Built-in formats only know system/user/assistant: tool results become
    // a user turn and assistant tool calls their <tool_call> text.
    std::vector<ChatMessage> chat;
    for (const auto& m : messages.arr()) {
        std::string role = m.get("role").to_string();
        std::string content = m.get("content").is_string() ? m.get("content").str() : std::string();
        if (role == "tool") {
            content = "[Tool result: " + m.get("name").to_string() + "]\n" + content;
            role = "user";
        } else if (role == "assistant" && m.get("tool_calls").is_array()) {
            for (const auto& call : m.get("tool_calls").arr()) {
                const jinja::Value fn = call.get("function");
                jinja::Value obj = jinja::Value::object({{"name", fn.get("name")}, {"arguments", fn.get("arguments")}});
                content += "<tool_call>\n" + obj.to_json() + "\n</tool_call>";
            }
        }
        chat.push_back({role, content});
    }
    out = apply_chat_template(c->chat_template, chat, add_assistant);
    return true;
}

size_t engine_context_size(const desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    size_t n = 0;
    // c->st.kv is the legacy KvCache (never populated by the current
    // forward path); the real K/V cache lives inside DenseForward.
    if (c->gf) n += (size_t) c->gf->kv_bytes();
    else if (c->st.kv) n += c->st.kv->bytes();
    return n;
}

uint32_t engine_context_length_trained(const desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mtx);
    return c->gf ? c->gf->trained_context_length() : 0;
}

bool engine_tokenize(desireeia_ctx* ctx, const std::string& text, bool add_bos, std::vector<int32_t>& out_ids) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->has_tok) return false;
    out_ids = c->tok.encode(text, add_bos);
    return true;
}

bool engine_token_piece(desireeia_ctx* ctx, int32_t id, std::string& out) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->has_tok) return false;
    return c->tok.piece(id, out);
}

bool engine_is_eog_token(const desireeia_ctx* ctx, int32_t id) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    return c->eog_ids.count(id) != 0;
}

bool engine_special_token_id(const desireeia_ctx* ctx, int which, int32_t& out_id) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    if (!c->has_tok) return false;
    switch (which) {
        case 0: out_id = c->bos_id; return true;
        case 1: out_id = c->eos_id; return true;
        case 2: out_id = c->unk_id; return true;
        case 3: out_id = c->pad_id; return true;
        default: return false;
    }
}

// ============================================================
// Vision / Multimodal
// ============================================================

bool engine_load_vision(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !c->st.reader) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));

    if (c->st.vision) return true;  // Already loaded.

    auto* vision = new vision::VisionGGUFContext;
    if (!vision::vision_load_from_gguf(*vision, *c->st.reader)) {
        delete vision;
        return false;
    }

    // Resolve the image placeholder token id: the GGUF converter usually
    // records the token STRING in clip.vision.image_token; fall back to
    // the standard LLaVA/MiniCPM placeholders when the key is absent.
    // Lookup is exact-string against the model's own vocabulary.
    if (vision->image_token_id <= 0 && c->has_tok) {
        std::string probe;
        if (!c->st.reader->meta_str("clip.vision.image_token", probe) || probe.empty()) {
            probe.clear();
        }
        const std::vector<std::string> candidates = probe.empty()
            ? std::vector<std::string>{"<image>", "<image_pad>", "<img>", "<span>"}
            : std::vector<std::string>{probe};
        for (const std::string& cand : candidates) {
            const int32_t id = c->tok.token_to_id(cand);
            if (id >= 0) { vision->image_token_id = id; break; }
        }
    }

    c->st.vision = vision;
    return true;
}

bool engine_has_vision(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    return c->st.vision && c->st.vision->initialized;
}

int32_t engine_vision_token_count(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c || !c->st.vision) return 0;
    std::lock_guard<std::mutex> lk(c->mtx);
    return vision::vision_get_token_count(*c->st.vision);
}

int32_t engine_vision_image_token(desireeia_ctx* ctx) {
    EngineContext* c = reinterpret_cast<EngineContext*>(const_cast<desireeia_ctx*>(ctx));
    if (!c || !c->st.vision) return -1;
    std::lock_guard<std::mutex> lk(c->mtx);
    return c->st.vision->image_token_id;
}

bool engine_encode_image(desireeia_ctx* ctx, const DesireeAIImage& image,
                         std::vector<float>& out_embd, uint32_t& out_dim) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c || !c->st.vision || !c->st.vision->initialized) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    gpu_split::use_main();   // the encoder lives on the main GPU
    if (!image.data || image.width == 0 || image.height == 0) return false;

    if (!vision::vision_encode_image(*c->st.vision, image, out_embd)) return false;
    out_dim = static_cast<uint32_t>(vision::vision_get_output_dim(*c->st.vision));
    return true;
}

// Predict with multimodal input: the token stream contains the image
// placeholder(s), and `embd`/`n_embd` are the vision encoder outputs
// (one n_embd-sized vector per image placeholder occurrence, in order).
// The forward engine replaces the placeholder token embedding with each
// vector, so the model sees the image as if its patches were tokens.
bool engine_predict_vision(desireeia_ctx* ctx, const int32_t* tokens, size_t n_tokens,
                           const float* embd, size_t n_embd, int32_t image_token,
                           int32_t& out_token) {
    EngineContext* c = reinterpret_cast<EngineContext*>(ctx);
    if (!c) return false;
    std::lock_guard<std::mutex> lk(c->mtx);
    drain_pipeline(const_cast<EngineContext*>(c));
    if (!c->gf || !c->st.reader || n_tokens == 0) return false;
    if (embd == nullptr || n_embd == 0) return false;

    DenseForward* df = dynamic_cast<DenseForward*>(c->gf);
    if (!df) {
        c->st.last_error = "vision predict: model is not a dense forward engine";
        return false;
    }

    // Size sanity: every image placeholder occurrence in the stream must
    // consume exactly n_embd / (embedding dim) vectors. We check a simpler
    // invariant: the override must not underflow.
    const uint32_t n_embd_dim = df->config().n_embd;
    if (n_embd_dim == 0 || n_embd % n_embd_dim != 0) {
        c->st.last_error = "vision predict: embedding buffer misaligned";
        return false;
    }

    // The caller may ask us to resolve the placeholder from the model's
    // vision metadata/vocabulary (see engine_load_vision).
    if (image_token < 0) {
        if (c->st.vision && c->st.vision->image_token_id > 0) {
            image_token = c->st.vision->image_token_id;
        } else {
            c->st.last_error = "vision predict: no image placeholder token known";
            return false;
        }
    }

    df->set_embedding_override(std::vector<float>(embd, embd + n_embd), image_token);

    // Image embeddings are not a function of the token ids: the next text
    // prompt must not reuse these K/V even if its token ids match.
    invalidate_session(c);
    c->last_reused = 0;
    c->st.tokens.assign(tokens, tokens + n_tokens);
    c->gf->reset_cache();
    std::vector<float> logits;
    if (!c->gf->step(*c->st.reader, tokens, n_tokens, logits)) {
        c->st.last_error = "dense forward: vision prefill failed";
        if (!c->gf->last_fail().empty()) c->st.last_error += " (" + c->gf->last_fail() + ")";
        if (c->st.log) c->st.log(3, c->st.last_error.c_str());
        return false;
    }
    c->history.assign(tokens, tokens + n_tokens);
    c->tool.reset();
    c->json.reset();
    c->spec_align = -1;
    c->sampler.set_generation_start(n_tokens);
    c->sampler.set_dry_suspended(false);
    c->dry_tail.clear();
    c->in_tool_text = false;
    c->gen_start_idx = (size_t) n_tokens;
    rb_reset(c, tokens, n_tokens);
    if (!c->bias.empty()) bias_apply(c, logits);
    if (c->json.constraining()) tool_mask(c, logits);
    out_token = c->sampler.sample(logits, c->history);
    rb_apply(c, out_token);
    tool_accept(c, out_token);
    c->last_token = out_token;
    c->has_session = true;
    c->pending.clear();
    c->spec_out.clear();
    return true;
}

}