// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "expert_tier.h"
#include "core/engine.h"
#ifdef DESIREEIA_CUDA_ENABLED
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>

namespace desireeia {

void ExpertResidency::init(uint32_t n_layers, uint32_t n_expert, uint64_t total_slots) {
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    steps_ = 0;
    in_.assign((size_t) n_layers * n_expert, 0);
    use_.assign(in_.size(), 0.0f);
    held_.assign(n_layers, 0);
    quota_.assign(n_layers, 0);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const uint64_t q = total_slots / n_layers + (l < total_slots % n_layers ? 1 : 0);
        quota_[l] = (uint32_t) std::min<uint64_t>(q, n_expert);
    }
}

bool ExpertResidency::record(uint32_t layer, uint32_t e) {
    const size_t at = (size_t) layer * n_expert_ + e;
    use_[at] += 1.0f;
    if (in_[at] || held_[layer] >= quota_[layer]) return false;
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
    if (++steps_ % kEvery != 0) return swaps;
    std::vector<std::pair<float, uint32_t>> cand, vict;
    for (uint32_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        for (uint32_t e = 0; e < n_expert_; ++e) {
            const size_t at = (size_t) l * n_expert_ + e;
            if (in_[at]) vict.emplace_back(use_[at], e);
            else if (use_[at] >= kMinUse) cand.emplace_back(use_[at], e);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(vict.begin(), vict.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < std::min(cand.size(), vict.size()); ++i) {
            if (cand[i].first < vict[i].first + kMinGain) break;
            swaps.push_back({l, cand[i].second, vict[i].second, cand[i].first - vict[i].first});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const ExpertSwap& a, const ExpertSwap& b) { return a.gain > b.gain; });
    if (swaps.size() > kMaxSwaps) swaps.resize(kMaxSwaps);
    for (const ExpertSwap& s : swaps) {
        in_[(size_t) s.layer * n_expert_ + s.out] = 0;
        in_[(size_t) s.layer * n_expert_ + s.in] = 1;
    }
    for (float& u : use_) u *= kDecay;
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

bool ExpertTier::load(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, Matrix& out) {
    TensorLocation at;
    MatVecFormat fmt;
    if (map_ && rd.locate_tensor(name, at) && at.ne0 == cols && at.rows == rows &&
        mv_format(at.quant_type, cols, fmt) && at.offset + at.bytes <= map_->size()) {
        out.data = map_->data() + at.offset;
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
        }
        if (!gates || !load(rd, p + "ffn_down_exps.weight", n_embd * n_expert, n_ff, l.down)) {
            fail = "cannot load the experts of " + p;
            return false;
        }
        l.slots.resize(n_expert);
        // VRAM slots only for formats the device reads as they are in the file.
        l.format[0] = mv_device_code(l.gate.format);
        l.format[1] = mv_device_code(l.up.format);
        l.format[2] = mv_device_code(l.down.format);
    }

    // Slots are sized for the largest expert of the model.
    uint64_t blob = 0;
    for (uint32_t i : layers) {
        const Layer& l = layers_[i];
        if (!l.format[0] || !l.format[1] || !l.format[2]) continue;
        blob = std::max<uint64_t>(blob, (uint64_t) n_ff * (l.gate.row_bytes + l.up.row_bytes) +
                                        (uint64_t) n_embd * l.down.row_bytes);
    }
    uint64_t slots = blob ? vram_bytes / blob : 0;
    min_batch_ = 0;
    if (slots) {
        if (const char* v = std::getenv("DESIREEIA_EXPERT_MIN_BATCH")) min_batch_ = (size_t) std::max(1, std::atoi(v));
        else min_batch_ = measure(layers.front());
        if (!min_batch_) slots = 0;
    }
    // The policy counts mixture layers only; map them in order.
    policy_.init((uint32_t) layers_.size(), n_expert, slots);
    return true;
}

bool ExpertTier::upload(uint32_t layer, uint32_t e) {
#ifdef DESIREEIA_CUDA_ENABLED
    Layer& l = layers_[layer];
    if (!l.format[0] || !l.format[1] || !l.format[2]) return false;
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

bool ExpertTier::product(uint32_t layer, uint32_t e, bool on_device, const float* x, size_t n, float* out) {
    Layer& l = layers_[layer];
    std::vector<float> gate(n * n_ff_), up(n * n_ff_);
    auto activate = [&] {
        for (size_t i = 0; i < n * n_ff_; ++i) {
            float g = gate[i], u = up[i];
            if (clamp_ > 1e-6f) {
                g = std::min(g, clamp_);
                u = std::max(-clamp_, std::min(u, clamp_));
            }
            up[i] = u * (g / (1.0f + std::exp(-g)));
        }
    };
    if (on_device) {
#ifdef DESIREEIA_CUDA_ENABLED
        const Slot& s = l.slots[e];
        if (!mv_apply_device(l.format[0], s.gate.get(), n_ff_, n_embd_, x, n, gate.data()) ||
            !mv_apply_device(l.format[1], s.up.get(), n_ff_, n_embd_, x, n, up.data()))
            return false;
        activate();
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
    activate();
    host(l.down, (size_t) e * n_embd_, n_embd_, n_ff_, up.data(), out);
    return true;
}

size_t ExpertTier::measure(uint32_t layer) {
    if (!upload(layer, 0)) return 0;
    static constexpr size_t kSizes[] = {1, 8, 64};
    std::vector<float> x(kSizes[2] * n_embd_), out(x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i * 2654435761u % 201) - 100) / 100.0f;
    auto best_of = [&](bool on_device, size_t n) {
        double best = 1e30;
        for (int rep = 0; rep < 4; ++rep) { // the first one only warms up
            const auto t0 = std::chrono::steady_clock::now();
            if (!product(layer, 0, on_device, x.data(), n, out.data())) return 1e30;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (rep) best = std::min(best, s);
        }
        return best;
    };
    size_t from = 0;
    for (int i = 2; i >= 0; --i) { // the device has to win from that size upwards
        if (best_of(true, kSizes[i]) >= 0.85 * best_of(false, kSizes[i])) break;
        from = kSizes[i];
    }
    layers_[layer].slots[0] = Slot{};
    if (std::getenv("DESIREEIA_EXPERT_LOG"))
        std::fprintf(stderr, "expert slots: device used from %zu tokens per expert (0 = never)\n", from);
    return from;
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
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        auto want = [&](const Matrix& w, size_t first_row, size_t rows) {
            if (!w.mapped) return;
            ranges.emplace_back((uint64_t) (w.data - map_->data()) + first_row * w.row_bytes, (uint64_t) rows * w.row_bytes);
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
        map_->prefetch(ranges);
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

void ExpertTier::tick() {
    ++steps_;
    for (const ExpertSwap& s : policy_.tick()) {
        layers_[s.layer].slots[s.out] = Slot{}; // frees its VRAM first
        if (upload(s.layer, s.in)) ++swaps_;
        else policy_.forget(s.layer, s.in);
    }
}

}
