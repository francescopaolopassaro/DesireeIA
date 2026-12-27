// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// Which mixture-of-experts weights sit in VRAM: a fixed number of slots per
// layer, usage counts that fade, and a swap only when a missing expert has been
// routed clearly more often than the least used resident one. Every expert
// stays in host memory, quantized; a slot is a second copy on the device.

#ifndef DESIREEIA_EXPERT_TIER_H
#define DESIREEIA_EXPERT_TIER_H

#include "dense_forward.h"
#include "core/engine.h"
#include "core/file_map.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <atomic>
#include <thread>
#include <vector>

namespace desireeia {

struct ExpertSwap { uint32_t layer, in, out; float gain; };

// The policy alone: no weights, no device.
class ExpertResidency {
public:
    // Every `every` steps the counts fade by `decay`, and an expert replaces another when its count is higher by `gain`.
    struct Rule { float decay, gain, min_use; uint32_t every, max_swaps; };
    static constexpr Rule kSlowCopies = {0.7f, 1.5f, 2.0f, 4, 96};
    // For copies that go on in the background. From routing traces: 75% of the experts found in VRAM against 67%.
    static constexpr Rule kFreeCopies = {0.95f, 0.3f, 0.5f, 1, 48};

    void init(uint32_t n_layers, uint32_t n_expert, uint64_t total_slots, const Rule& rule = kSlowCopies);
    bool resident(uint32_t layer, uint32_t e) const { return in_[(size_t) layer * n_expert_ + e] != 0; }
    // Counts one routing. True when the expert just took a free slot.
    bool record(uint32_t layer, uint32_t e);
    // Call once per step. Every kEvery steps returns the swaps to make (already
    // applied to the table) and fades the counts.
    std::vector<ExpertSwap> tick();
    // A block of n tokens went through: the most used experts of the layer take its slots. Returns the changes, already
    // applied; `out` is kNone where a slot was free.
    std::vector<ExpertSwap> settle(uint32_t layer, const uint32_t* counts, size_t n);
    static constexpr uint32_t kNone = ~0u;
    // The least used resident expert of the layer when `e` is ahead of it by the gain, already swapped; or kNone.
    uint32_t replace(uint32_t layer, uint32_t e);
    void fade();
    std::vector<uint32_t> likely(uint32_t layer, size_t most) const;
    void forget(uint32_t layer, uint32_t e); // the copy to the device failed
    uint32_t quota(uint32_t layer) const { return quota_[layer]; }
    void withhold(uint32_t layer, uint32_t slots) { withheld_[layer] = std::min(slots, quota_[layer]); }

private:
    Rule rule_ = kSlowCopies;
    uint32_t n_layers_ = 0, n_expert_ = 0, steps_ = 0;
    std::vector<uint8_t> in_;
    std::vector<float> use_;
    std::vector<uint32_t> quota_, held_, withheld_;
};

// The experts of every mixture layer: weights, router results in, sum out.
class ExpertTier : public HyExpertHost {
public:
    // For the device engine, which keeps the VRAM copies itself.
    int code(uint32_t layer, int part) const override { return layers_[layer].format[part]; }
    const uint8_t* bytes(uint32_t layer, uint32_t e, int part, size_t& n) const override;
    void set_slots(uint64_t total) override { policy_.init((uint32_t) layers_.size(), n_expert_, total, ExpertResidency::kFreeCopies); }
    void warm() override;
    ~ExpertTier();
    uint32_t quota(uint32_t layer) const override { return policy_.quota(layer); }
    uint64_t default_slots() const { return slots_; }
    bool used(uint32_t layer, uint32_t e, uint32_t times) override;
    void forget(uint32_t layer, uint32_t e) override { policy_.forget(layer, e); }
    void withhold(uint32_t layer, uint32_t slots) override { policy_.withhold(layer, slots); }
    bool replaces(uint32_t layer, uint32_t e, uint32_t& out) override { return (out = policy_.replace(layer, e)) != ExpertResidency::kNone; }
    void fade() override { ++steps_; policy_.fade(); }
    std::vector<uint32_t> likely(uint32_t layer, size_t most) const override { return policy_.likely(layer, most); }
    std::vector<HySwap> settle(uint32_t layer, const uint32_t* counts, size_t n) override;
    void want(uint32_t layer, const uint32_t* experts, size_t n) override;
    void host_sum(uint32_t layer, const float* x, const Job* jobs, size_t n_jobs, float* y,
                  const std::function<void(size_t)>& before, size_t n_before) override;

    bool open(ModelReader& rd, const std::vector<uint32_t>& layers, uint32_t n_embd, uint32_t n_ff,
              uint32_t n_expert, uint64_t vram_bytes, std::string& fail);
    // Bound on the gate and value of every expert (0: none). Set before open().
    void set_clamp(float limit) { clamp_ = limit; }
    // For each of the n tokens, `chosen` experts with their weights
    // ([token][k]); adds the weighted expert outputs into y ([token][n_embd]).
    void run(uint32_t layer, const float* x, size_t n, size_t k, const uint32_t* chosen, const float* weights, float* y);
    void step_done();
    // Whether the experts of this layer can be read straight from the file.
    static bool mappable(ModelReader& rd, uint32_t layer);
    bool mapped() const { return map_ != nullptr; }
    // VRAM for the slots: DESIREEIA_EXPERT_VRAM_MB when set, otherwise what is
    // free now less a reserve for the rest of the model and its cache.
    static uint64_t vram_budget();
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t swaps() const { return swaps_; }

private:
    struct Slot { std::shared_ptr<void> gate, up, down; };
    // One stacked expert matrix: its rows sit in the file mapping, or in
    // `owned` when the tensor cannot be used as it is on disk.
    struct Matrix {
        MatVec owned;
        const uint8_t* data = nullptr;
        size_t row_bytes = 0;
        MatVecFormat format = MatVecFormat::Float;
        bool mapped = false;
        const FileMap* map = nullptr;   // the file it is in, when mapped
    };
    // Each matrix has its own quantization: files mix them between layers.
    struct Layer { Matrix gate, up, down; size_t stride = 0, up_first = 0; std::vector<Slot> slots; int format[3] = {0, 0, 0}; };

    bool load(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, Matrix& out);

    // Whether run() can keep experts of this layer in VRAM: every matrix in a format its products read.
    static bool own_slots(const Layer& l) {
        for (int f : l.format) if (!f || f == DESIREEIA_CUDA_FMT_Q8_0_FILE) return false;
        return true;
    }
    bool upload(uint32_t layer, uint32_t e);
    // One expert over n inputs, on the CPU or with its VRAM copy.
    void activate(const float* gate, float* up, size_t n) const;
    bool product(uint32_t layer, uint32_t e, bool on_device, const float* x, size_t n, float* out);
    uint32_t n_embd_ = 0, n_ff_ = 0, n_expert_ = 0;
    float clamp_ = 0.0f;
    std::vector<std::thread> warmers_;
    std::atomic<uint32_t> warming_{0};             // threads of warm() still reading
    bool warm_all_ = false;                        // and they read every expert
    std::atomic<bool> stop_{false};
    std::vector<Layer> layers_; // indexed by model layer
    std::shared_ptr<FileMap> map_;                                  // null: experts are not read from the file
    std::unordered_map<std::string, std::shared_ptr<FileMap>> maps_; // a model may be split into several files
    const FileMap* file(const std::string& path);
    static constexpr uint32_t kStillResident = 64; // steps
    static constexpr uint32_t kStillWarm = 4096;   // steps, once warm() has read them all
    std::vector<uint32_t> last_read_; // step of each expert's last host read, 0 = never
    uint32_t steps_ = 1;
    ExpertResidency policy_;
    size_t min_batch_ = 0;
    uint64_t slots_ = 0;
    uint64_t hits_ = 0, misses_ = 0, swaps_ = 0;
};

}

#endif
