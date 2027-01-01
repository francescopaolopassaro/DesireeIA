// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "expert_tier.h"
#include "core/engine.h"
#include "quant/quant.h"
#ifdef DESIREEIA_CUDA_ENABLED
#include "../cuda/cuda_compat.h"
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <thread>

namespace desireeia {

void ExpertResidency::init(uint32_t n_layers, uint32_t n_expert, uint64_t total_slots, const Rule& rule) {
    rule_ = rule;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    steps_ = 0;
    in_.assign((size_t) n_layers * n_expert, 0);
    use_.assign(in_.size(), 0.0f);
    held_.assign(n_layers, 0);
    quota_.assign(n_layers, 0);
    withheld_.assign(n_layers, 0);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const uint64_t q = total_slots / n_layers + (l < total_slots % n_layers ? 1 : 0);
        quota_[l] = (uint32_t) std::min<uint64_t>(q, n_expert);
    }
}

bool ExpertResidency::record(uint32_t layer, uint32_t e) {
    const size_t at = (size_t) layer * n_expert_ + e;
    use_[at] += 1.0f;
    if (in_[at] || held_[layer] >= quota_[layer] - withheld_[layer]) return false;
    in_[at] = 1;
    ++held_[layer];
    return true;
}

void ExpertResidency::forget(uint32_t layer, uint32_t e) {
    const size_t at = (size_t) layer * n_expert_ + e;
    if (in_[at]) { in_[at] = 0; --held_[layer]; }
}

std::vector<ExpertSwap> ExpertResidency::tick() {
    std::vector<ExpertSwap> swaps;
    if (++steps_ % rule_.every != 0) return swaps;
    std::vector<std::pair<float, uint32_t>> cand, vict;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        for (uint32_t e = 0; e < n_expert_; ++e) {
            const size_t at = (size_t) l * n_expert_ + e;
            if (in_[at]) vict.emplace_back(use_[at], e);
            else if (use_[at] >= rule_.min_use) cand.emplace_back(use_[at], e);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(vict.begin(), vict.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < std::min(cand.size(), vict.size()); ++i) {
            if (cand[i].first < vict[i].first + rule_.gain) break;
            swaps.push_back({l, cand[i].second, vict[i].second, cand[i].first - vict[i].first});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const ExpertSwap& a, const ExpertSwap& b) { return a.gain > b.gain; });
    if (swaps.size() > rule_.max_swaps) swaps.resize(rule_.max_swaps);
    for (const ExpertSwap& s : swaps) {
        in_[(size_t) s.layer * n_expert_ + s.out] = 0;
        in_[(size_t) s.layer * n_expert_ + s.in] = 1;
    }
    for (float& u : use_) u *= rule_.decay;
    return swaps;
}

uint32_t ExpertResidency::replace(uint32_t layer, uint32_t e) {
    const size_t base = (size_t) layer * n_expert_;
    if (in_[base + e] || use_[base + e] < rule_.min_use) return kNone;
    uint32_t least = kNone;
    for (uint32_t i = 0; i < n_expert_; ++i)
        if (in_[base + i] && (least == kNone || use_[base + i] < use_[base + least])) least = i;
    if (least == kNone || use_[base + e] < use_[base + least] + rule_.gain) return kNone;
    in_[base + least] = 0;
    in_[base + e] = 1;
    return least;
}

void ExpertResidency::fade() {
    for (float& u : use_) u *= rule_.decay;
}

std::vector<uint32_t> ExpertResidency::likely(uint32_t layer, size_t most) const {
    const size_t base = (size_t) layer * n_expert_;
    std::vector<uint32_t> out;
    for (uint32_t e = 0; e < n_expert_; ++e) if (!in_[base + e] && use_[base + e] > 0.0f) out.push_back(e);
    std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
        return use_[base + a] != use_[base + b] ? use_[base + a] > use_[base + b] : a < b;
    });
    if (out.size() > most) out.resize(most);
    return out;
}

std::vector<ExpertSwap> ExpertResidency::settle(uint32_t layer, const uint32_t* counts, size_t n) {
    std::vector<ExpertSwap> swaps;
    const size_t base = (size_t) layer * n_expert_;
    const uint32_t quota = std::min(quota_[layer] - withheld_[layer], n_expert_);
    // The counts are worth as much as those of the last few dozen single tokens.
    const float fade = std::pow(rule_.decay, (float) n / (float) rule_.every), worth = std::min(1.0f, 32.0f / (float) n);
    std::vector<uint32_t> order(n_expert_), gone;
    for (uint32_t e = 0; e < n_expert_; ++e) {
        order[e] = e;
        use_[base + e] = use_[base + e] * fade + worth * (float) counts[e];
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return use_[base + a] != use_[base + b] ? use_[base + a] > use_[base + b] : a < b;
    });
    for (uint32_t i = quota; i < n_expert_; ++i) if (in_[base + order[i]]) gone.push_back(order[i]);
    for (uint32_t i = 0; i < quota; ++i) {
        const uint32_t e = order[i];
        if (in_[base + e] || !counts[e]) continue;      // only what is at hand: the block just brought it to the device
        const bool room = held_[layer] < quota;
        if (!room && gone.empty()) break;
        swaps.push_back({layer, e, room ? kNone : gone.back(), 0.0f});
        if (room) ++held_[layer];
        else { in_[base + gone.back()] = 0; gone.pop_back(); }
        in_[base + e] = 1;
    }
    return swaps;
}

namespace {

// The product of the `rows` rows starting at `first_row`, on the CPU.
void host_product(MatVecFormat format, const uint8_t* data, size_t row_bytes, size_t first_row, size_t rows,
                  size_t cols, const float* x, size_t n, float* y) {
    mv_apply_raw(format, data + first_row * row_bytes, rows, cols, x, n, y);
}

}

bool ExpertTier::mappable(ModelReader& rd, uint32_t layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    for (const char* name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
        TensorLocation at;
        MatVecFormat fmt;
        if (!rd.locate_tensor(p + name, at) || !mv_format(at.quant_type, (uint32_t) at.ne0, fmt)) return false;
    }
    return true;
}

const FileMap* ExpertTier::file(const std::string& path) {
    auto it = maps_.find(path);
    if (it == maps_.end()) it = maps_.emplace(path, FileMap::open(path)).first;
    return it->second.get();
}

bool ExpertTier::load(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, Matrix& out) {
    TensorLocation at;
    MatVecFormat fmt;
    const FileMap* map = map_ && rd.locate_tensor(name, at) ? file(at.path) : nullptr;
    if (map && at.ne0 == cols && at.rows == rows && mv_format(at.quant_type, cols, fmt) && at.offset + at.bytes <= map->size()) {
        out.map = map;
        out.data = map->data() + at.offset;
        out.row_bytes = (size_t) (at.bytes / rows);
        out.format = fmt;
        out.mapped = true;
        return true;
    }
    if (!mv_load(rd, name, rows, cols, out.owned, false)) return false;
    out.format = out.owned.format;
    if (out.format == MatVecFormat::Float) {
        out.data = reinterpret_cast<const uint8_t*>(out.owned.f.data());
        out.row_bytes = out.owned.f.size() / rows * sizeof(float);
    } else {
        out.data = out.owned.raw.data();
        out.row_bytes = out.owned.raw.size() / rows;
    }
    return true;
}

uint64_t ExpertTier::vram_budget() {
    if (const char* mb = std::getenv("DESIREEIA_EXPERT_VRAM_MB")) return (uint64_t) std::max(0ll, std::atoll(mb)) << 20;
#ifdef DESIREEIA_CUDA_ENABLED
    constexpr uint64_t kReserve = 2048ull << 20;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > kReserve) return free_b - kReserve;
    cudaGetLastError();
#endif
    return 0;
}

bool ExpertTier::open(ModelReader& rd, const std::vector<uint32_t>& layers, uint32_t n_embd, uint32_t n_ff,
                      uint32_t n_expert, uint64_t vram_bytes, std::string& fail) {
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    n_expert_ = n_expert;
    if (layers.empty()) return true;
    layers_.assign((size_t) layers.back() + 1, Layer{});
    map_.reset();
    maps_.clear();
    steps_ = 1;
    last_read_.assign((size_t) (layers.back() + 1) * n_expert, 0);
    TensorLocation first;
    const std::string front = "blk." + std::to_string(layers.front()) + ".";
    TensorLocation joined_at;
    const bool joined = rd.locate_tensor(front + "ffn_gate_up_exps.weight", joined_at);
    if (joined) map_ = FileMap::open(joined_at.path);
    else if (rd.locate_tensor(front + "ffn_up_exps.weight", first)) map_ = FileMap::open(first.path);
    for (uint32_t i : layers) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "blk.%u.", i);
        const std::string p = buf;
        Layer& l = layers_[i];
        l.stride = joined ? (size_t) n_ff * 2 : n_ff;
        l.up_first = joined ? n_ff : 0;
        const bool gates = joined
            ? load(rd, p + "ffn_gate_up_exps.weight", 2 * n_ff * n_expert, n_embd, l.gate)
            : load(rd, p + "ffn_gate_exps.weight", n_ff * n_expert, n_embd, l.gate) &&
              load(rd, p + "ffn_up_exps.weight", n_ff * n_expert, n_embd, l.up);
        if (joined && gates) {
            l.up.data = l.gate.data;
            l.up.row_bytes = l.gate.row_bytes;
            l.up.format = l.gate.format;
            l.up.mapped = l.gate.mapped;
            l.up.map = l.gate.map;
        }
        if (!gates || !load(rd, p + "ffn_down_exps.weight", n_embd * n_expert, n_ff, l.down)) {
            fail = "cannot load the experts of " + p;
            return false;
        }
        l.slots.resize(n_expert);
        // VRAM slots only for formats the device reads as they are in the file.
        const Matrix* const parts[3] = {&l.gate, &l.up, &l.down};
        for (int part = 0; part < 3; ++part)
            l.format[part] = parts[part]->format == MatVecFormat::Q8_0 && mv_device_code(MatVecFormat::Q4_K) ? DESIREEIA_CUDA_FMT_Q8_0_FILE
                                                                                                          : mv_device_code(parts[part]->format);
    }

    // Slots are sized for the largest expert of the model.
    uint64_t blob = 0;
    for (uint32_t i : layers) {
        const Layer& l = layers_[i];
        if (!own_slots(l)) continue;
        blob = std::max<uint64_t>(blob, (uint64_t) n_ff * (l.gate.row_bytes + l.up.row_bytes) +
                                        (uint64_t) n_embd * l.down.row_bytes);
    }
    uint64_t slots = blob ? vram_bytes / blob : 0;
    // A resident expert runs on the device from this many tokens on. Fixed, not
    // timed: CPU and device round differently, so a choice that changes between
    // runs changes the text. DESIREEIA_EXPERT_MIN_BATCH raises it.
    min_batch_ = 1;
    if (const char* v = std::getenv("DESIREEIA_EXPERT_MIN_BATCH")) min_batch_ = (size_t) std::max(1, std::atoi(v));
    if (std::getenv("DESIREEIA_EXPERT_LOG"))
        std::fprintf(stderr, "expert slots: %llu in VRAM, device used from %zu tokens per expert\n",
                     (unsigned long long) slots, min_batch_);
    // With room for only some experts, which ones are on the device follows the
    // requests served so far, and CPU and device round differently: the same
    // prompt can then be answered differently. DESIREEIA_DETERMINISTIC=1 keeps
    // every expert on the CPU in that case.
    const char* fixed = std::getenv("DESIREEIA_DETERMINISTIC");
    if (fixed && std::strcmp(fixed, "0") != 0 && slots / layers_.size() < n_expert) slots = 0;
    // The policy counts mixture layers only; map them in order.
    slots_ = slots;
    policy_.init((uint32_t) layers_.size(), n_expert, slots);
    return true;
}

bool ExpertTier::upload(uint32_t layer, uint32_t e) {
#ifdef DESIREEIA_CUDA_ENABLED
    Layer& l = layers_[layer];
    if (!own_slots(l)) return false;
    Slot s;
    auto put = [&](const Matrix& m, int fmt, size_t first_row, size_t rows, size_t cols, std::shared_ptr<void>& out) {
        void* d = nullptr;
        void* scale = nullptr;
        cuda_slot_use(0);   // the VRAM budget of the expert slots is that of the main GPU
        if (!cuda_upload_weights(fmt, m.data + first_row * m.row_bytes, rows, cols, &d, &scale)) return false;
        out = std::shared_ptr<void>(d, [](void* p) { cuda_free_device(p); });
        return true;
    };
    if (!put(l.gate, l.format[0], (size_t) e * l.stride, n_ff_, n_embd_, s.gate) ||
        !put(l.up, l.format[1], (size_t) e * l.stride + l.up_first, n_ff_, n_embd_, s.up) ||
        !put(l.down, l.format[2], (size_t) e * n_embd_, n_embd_, n_ff_, s.down))
        return false;
    l.slots[e] = std::move(s);
    return true;
#else
    (void) layer; (void) e;
    return false;
#endif
}

// up = up * silu(gate)
void ExpertTier::activate(const float* gate, float* up, size_t n) const {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i], u = up[i];
        if (clamp_ > 1e-6f) {
            g = std::min(g, clamp_);
            u = std::max(-clamp_, std::min(u, clamp_));
        }
        up[i] = u * (g / (1.0f + std::exp(-g)));
    }
}

bool ExpertTier::product(uint32_t layer, uint32_t e, bool on_device, const float* x, size_t n, float* out) {
    Layer& l = layers_[layer];
    std::vector<float> gate(n * n_ff_), up(n * n_ff_);
    if (on_device) {
#ifdef DESIREEIA_CUDA_ENABLED
        const Slot& s = l.slots[e];
        if (!mv_apply_device(l.format[0], s.gate.get(), n_ff_, n_embd_, x, n, gate.data()) ||
            !mv_apply_device(l.format[1], s.up.get(), n_ff_, n_embd_, x, n, up.data()))
            return false;
        activate(gate.data(), up.data(), n * n_ff_);
        return mv_apply_device(l.format[2], s.down.get(), n_embd_, n_ff_, up.data(), n, out);
#else
        return false;
#endif
    }
    auto host = [&](const Matrix& w, size_t first_row, size_t rows, size_t cols, const float* in, float* dst) {
        host_product(w.format, w.data, w.row_bytes, first_row, rows, cols, in, n, dst);
    };
    host(l.gate, (size_t) e * l.stride, n_ff_, n_embd_, x, gate.data());
    host(l.up, (size_t) e * l.stride + l.up_first, n_ff_, n_embd_, x, up.data());
    activate(gate.data(), up.data(), n * n_ff_);
    host(l.down, (size_t) e * n_embd_, n_embd_, n_ff_, up.data(), out);
    return true;
}

void ExpertTier::run(uint32_t layer, const float* x, size_t n, size_t k, const uint32_t* chosen,
                     const float* weights, float* y) {
    Layer& l = layers_[layer];
    // Tokens that routed to the same expert are multiplied together.
    std::vector<std::vector<std::pair<uint32_t, float>>> use(n_expert_);
    for (size_t t = 0; t < n; ++t)
        for (size_t j = 0; j < k; ++j) use[chosen[t * k + j]].emplace_back((uint32_t) t, weights[t * k + j]);

    // Ask for every routed expert at once: one by one they would arrive as
    // page faults, in sequence.
    if (map_) {
        std::unordered_map<const FileMap*, std::vector<std::pair<uint64_t, uint64_t>>> ranges;
        auto want = [&](const Matrix& w, size_t first_row, size_t rows) {
            if (!w.mapped) return;
            ranges[w.map].emplace_back((uint64_t) (w.data - w.map->data()) + first_row * w.row_bytes, (uint64_t) rows * w.row_bytes);
        };
        for (uint32_t e = 0; e < n_expert_; ++e) {
            if (use[e].empty() || l.slots[e].gate) continue;
            // An expert read recently is still in memory, and asking for it
            // again costs more than the reading it would save.
            uint32_t& seen = last_read_[(size_t) layer * n_expert_ + e];
            const bool recent = seen && steps_ - seen < kStillResident;
            seen = steps_;
            if (recent) continue;
            want(l.gate, (size_t) e * l.stride, n_ff_);
            want(l.up, (size_t) e * l.stride + l.up_first, n_ff_);
            want(l.down, (size_t) e * n_embd_, n_embd_);
        }
        for (const auto& r : ranges) r.first->prefetch(r.second);
    }

    std::vector<float> xs, out;
    for (uint32_t e = 0; e < n_expert_; ++e) {
        const auto& who = use[e];
        if (who.empty()) continue;
        const size_t m = who.size();
        bool took_slot = false;
        for (size_t i = 0; i < m; ++i) took_slot = policy_.record(layer, e) || took_slot;
        if (took_slot && !upload(layer, e)) policy_.forget(layer, e);

        xs.resize(m * n_embd_);
        for (size_t i = 0; i < m; ++i)
            std::copy_n(x + (size_t) who[i].first * n_embd_, n_embd_, xs.data() + i * n_embd_);
        out.resize(m * n_embd_);

        const bool on_device = min_batch_ && m >= min_batch_ && policy_.resident(layer, e) && l.slots[e].gate;
        (on_device ? hits_ : misses_) += m;
        if (!on_device || !product(layer, e, true, xs.data(), m, out.data()))
            product(layer, e, false, xs.data(), m, out.data());
        for (size_t i = 0; i < m; ++i) {
            float* dst = y + (size_t) who[i].first * n_embd_;
            for (size_t j = 0; j < n_embd_; ++j) dst[j] += who[i].second * out[i * n_embd_ + j];
        }
    }
}

const uint8_t* ExpertTier::bytes(uint32_t layer, uint32_t e, int part, size_t& n) const {
    const Layer& l = layers_[layer];
    const Matrix& m = part == 0 ? l.gate : part == 1 ? l.up : l.down;
    const size_t rows = part == 2 ? n_embd_ : n_ff_;
    const size_t first = part == 2 ? (size_t) e * n_embd_ : (size_t) e * l.stride + (part == 1 ? l.up_first : 0);
    n = rows * m.row_bytes;
    return m.data + first * m.row_bytes;
}

bool ExpertTier::used(uint32_t layer, uint32_t e, uint32_t times) {
    bool took = false;
    for (uint32_t i = 0; i < times; ++i) took = policy_.record(layer, e) || took;
    return took;
}

void ExpertTier::warm() {
    uint64_t total = 0;
    size_t n = 0;
    for (const Layer& l : layers_)
        if (l.gate.mapped) for (int part = 0; part < 3; ++part) { bytes((uint32_t) (&l - layers_.data()), 0, part, n); total += (uint64_t) n * n_expert_; }
    // Clean pages of the file, which the system takes back when it needs them: a small margin is enough. Where they do
    // not all fit, as many of each layer as there is room for.
    constexpr uint64_t kMargin = 2ull << 30;
    const uint64_t room = FileMap::free_memory();
    if (!total || !warmers_.empty() || room <= kMargin) return;
    const uint32_t each = (uint32_t) std::min<uint64_t>(n_expert_, (uint64_t) ((double) n_expert_ * (double) (room - kMargin) / (double) total));
    warm_all_ = each == n_expert_;
    if (std::getenv("DESIREEIA_EXPERT_LOG"))
        std::fprintf(stderr, "experts read ahead: %u of %u per layer (%.1f GB in all, %.1f GB free)\n", each, n_expert_, total / 1073741824.0, room / 1073741824.0);
    static constexpr uint32_t kThreads = 4;
    warming_ = kThreads;
    for (uint32_t i = 0; i < kThreads; ++i)
        warmers_.emplace_back([this, i, each] {
            volatile uint8_t sink = 0;
            for (uint32_t layer = i; layer < layers_.size(); layer += kThreads) {
                if (!layers_[layer].gate.mapped) continue;
                for (uint32_t e = 0; e < each; ++e)
                    for (int part = 0; part < 3; ++part) {
                        if (stop_.load(std::memory_order_relaxed)) return;
                        size_t count = 0;
                        const uint8_t* at = bytes(layer, e, part, count);
                        for (size_t b = 0; b < count; b += 4096) sink = at[b];
                    }
            }
            (void) sink;
            --warming_;
        });
}

ExpertTier::~ExpertTier() {
    stop_ = true;
    for (std::thread& t : warmers_) t.join();
}

std::vector<HySwap> ExpertTier::settle(uint32_t layer, const uint32_t* counts, size_t n) {
    std::vector<HySwap> out;
    for (const ExpertSwap& s : policy_.settle(layer, counts, n)) out.push_back({s.layer, s.in, s.out});
    return out;
}

void ExpertTier::want(uint32_t layer, const uint32_t* experts, size_t n) {
    if (!map_) return;
    std::unordered_map<const FileMap*, std::vector<std::pair<uint64_t, uint64_t>>> ranges;
    const Layer& l = layers_[layer];
    const bool warm = warm_all_ && warming_.load(std::memory_order_relaxed) == 0;
    for (size_t i = 0; i < n; ++i) {
        // An expert read recently is still in memory, and asking for it again costs more than the reading it would save.
        uint32_t& seen = last_read_[(size_t) layer * n_expert_ + experts[i]];
        const bool recent = warm ? steps_ - seen < kStillWarm : seen && steps_ - seen < kStillResident;
        seen = steps_;
        if (recent) continue;
        for (int part = 0; part < 3; ++part) {
            const Matrix& m = part == 0 ? l.gate : part == 1 ? l.up : l.down;
            size_t count = 0;
            const uint8_t* at = bytes(layer, experts[i], part, count);
            if (m.mapped) ranges[m.map].emplace_back((uint64_t) (at - m.map->data()), (uint64_t) count);
        }
    }
    for (const auto& r : ranges) r.first->prefetch(r.second);
}

// All the experts in one go of the pool: first the gate and up rows of each, then its down rows, which wait for the
// former. The pieces are handed out in that order, so whoever waits does so for a thread already at work.
void ExpertTier::host_sum(uint32_t layer, const float* x, const Job* jobs, size_t n_jobs, float* y,
                          const std::function<void(size_t)>& before, size_t n_before) {
    constexpr size_t kPlainRows = 32;                   // up to here the products of the other formats stay on this thread
    const Layer& l = layers_[layer];
    // The formats whose rows are multiplied by an activation quantized once for the whole expert.
    auto type_of = [](MatVecFormat m) { return m == MatVecFormat::Q4_K && has_q4_k_rows() ? (int) DESIREEIA_QTYPE_Q4_K : mv_iq_type(m); };
    const int types[3] = {type_of(l.gate.format), type_of(l.up.format), type_of(l.down.format)};
    const size_t in_rows = types[0] && types[1] ? 64 : kPlainRows, out_rows = types[2] ? 128 : kPlainRows;
    const size_t in_parts = (n_ff_ + in_rows - 1) / in_rows, out_parts = (n_embd_ + out_rows - 1) / out_rows;
    const size_t e = n_embd_, f = n_ff_;

    struct Work { std::vector<float> gate, up, out, xs, scale, xsums, sums; std::vector<int8_t> xq, q; std::atomic<size_t> left{0}; std::atomic<bool> ready{false}; };
    std::vector<Work> work(n_jobs);
    auto quantize = [](const float* from, size_t cols, size_t n, std::vector<int8_t>& q, std::vector<float>& scale, std::vector<float>& sums) {
        std::vector<int8_t> q1;
        std::vector<float> s1;
        std::vector<uint8_t> unused;
        q.resize(n * cols);
        scale.resize(n * (cols / 32));
        sums.resize(n * (cols / 32));
        for (size_t t = 0; t < n; ++t) {
            quantize_q8_0(from + t * cols, cols, q1, s1, unused);
            std::copy(q1.begin(), q1.begin() + cols, q.begin() + t * cols);
            std::copy(s1.begin(), s1.begin() + cols / 32, scale.begin() + t * (cols / 32));
            activation_sums(q1.data(), s1.data(), cols, sums.data() + t * (cols / 32));
        }
    };
    // A few tokens for all: the input of each is quantized once, here, and the pool wakes up only once.
    constexpr uint32_t kShared = 16;
    struct Shared { std::vector<int8_t> q; std::vector<float> scale, sums; } shared[kShared];
    bool one = types[0] || types[1];
    for (size_t k = 0; k < n_jobs && one; ++k) for (uint32_t t = 0; t < jobs[k].n; ++t) one = one && jobs[k].tokens[t] < kShared;
    if (one) for (size_t k = 0; k < n_jobs; ++k) for (uint32_t t = 0; t < jobs[k].n; ++t) {
        const uint32_t at = jobs[k].tokens[t];
        if (shared[at].q.empty()) quantize(x + (size_t) at * e, e, 1, shared[at].q, shared[at].scale, shared[at].sums);
    }
    auto prepare = [&](size_t from, size_t to) {
        std::vector<float> row;
        for (size_t k = from; k < to; ++k) {
            Work& w = work[k];
            const size_t n = jobs[k].n;
            w.gate.resize(n * f); w.up.resize(n * f); w.out.resize(n * e);
            w.left.store(2 * in_parts, std::memory_order_relaxed);
            if (one || (!types[0] && !types[1])) continue;
            row.resize(n * e);
            for (size_t t = 0; t < n; ++t) std::copy_n(x + (size_t) jobs[k].tokens[t] * e, e, row.data() + t * e);
            quantize(row.data(), e, n, w.xq, w.xs, w.xsums);
        }
    };
    if (one) prepare(0, n_jobs); else ThreadPool::global().parallel_for_units(n_jobs, prepare);
    const size_t first = n_jobs * 2 * in_parts;
    ThreadPool::global().parallel_for_units(n_before + first + n_jobs * out_parts, [&](size_t from, size_t to) {
        for (size_t unit = from; unit < to; ++unit) {
            if (unit < n_before) { before(unit); continue; }
            const size_t i = unit - n_before;
            const bool down = i >= first;
            const size_t each = down ? out_parts : 2 * in_parts, k = (down ? i - first : i) / each, at = (down ? i - first : i) % each;
            const int part = down ? 2 : (int) (at / in_parts);
            const size_t rows = down ? e : f, cols = down ? f : e, step = down ? out_rows : in_rows;
            const size_t r0 = (down ? at : at % in_parts) * step, r1 = std::min(r0 + step, rows);
            const Job& job = jobs[k];
            Work& w = work[k];
            if (down) while (!w.ready.load(std::memory_order_acquire)) std::this_thread::yield();
            const Matrix& m = part == 0 ? l.gate : part == 1 ? l.up : l.down;
            size_t bytes_all = 0;
            const uint8_t* data = bytes(layer, job.expert, part, bytes_all);
            float* dst = (part == 0 ? w.gate : part == 1 ? w.up : w.out).data();
            auto input = [&](size_t t, const int8_t*& xq, const float*& xs) {
                const Shared* const in = one && !down ? &shared[job.tokens[t]] : nullptr;
                xq = in ? in->q.data() : (down ? w.q : w.xq).data() + t * cols;
                xs = in ? in->scale.data() : (down ? w.scale : w.xs).data() + t * (cols / 32);
            };
            for (size_t t = 0; t < job.n; ++t) {
                float* to_rows = dst + t * rows + r0;
                if (types[part]) {
                    const Shared* const in = one && !down ? &shared[job.tokens[t]] : nullptr;
                    const size_t block = t * (cols / 32);
                    const int8_t* xq;
                    const float* xs;
                    input(t, xq, xs);
                    if (t + 1 < job.n) {
                        const int8_t* q2[2] = {xq, nullptr};
                        const float* s2[2] = {xs, nullptr};
                        float* const y2[2] = {to_rows, to_rows + rows};
                        input(t + 1, q2[1], s2[1]);
                        if (matmul_iq_rows2(types[part], data, r0, r1, cols, q2, s2, y2)) { ++t; continue; }
                    }
                    const float* sums = in ? in->sums.data() : (down ? w.sums : w.xsums).data() + block;
                    if (types[part] == DESIREEIA_QTYPE_Q4_K) matmul_q4_k_rows(data, r0, r1, cols, xq, xs, sums, to_rows);
                    else matmul_iq_rows(types[part], data, r0, r1, cols, xq, xs, to_rows);
                } else
                    mv_apply_raw(m.format, data + r0 * m.row_bytes, r1 - r0, cols, down ? w.up.data() + t * f : x + (size_t) job.tokens[t] * e, 1, to_rows);
            }
            if (down || w.left.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            activate(w.gate.data(), w.up.data(), job.n * f);
            if (types[2]) quantize(w.up.data(), f, job.n, w.q, w.scale, w.sums);
            w.ready.store(true, std::memory_order_release);
        }
    });
    for (size_t k = 0; k < n_jobs; ++k)
        for (size_t t = 0; t < jobs[k].n; ++t) {
            float* to = y + (size_t) jobs[k].tokens[t] * e;
            const float* add = work[k].out.data() + t * e;
            for (size_t j = 0; j < e; ++j) to[j] += jobs[k].weights[t] * add[j];
        }
}

void ExpertTier::step_done() {
    ++steps_;
    for (const ExpertSwap& s : policy_.tick()) {
        layers_[s.layer].slots[s.out] = Slot{}; // frees its VRAM first
        if (upload(s.layer, s.in)) ++swaps_;
        else policy_.forget(s.layer, s.in);
    }
}

}
