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
#include "core/file_map.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace desireeia {

struct ExpertSwap { uint32_t layer, in, out; float gain; };

// The policy alone: no weights, no device.
class ExpertResidency {
public:
    static constexpr float kDecay = 0.7f, kMinGain = 1.5f, kMinUse = 2.0f;
    static constexpr uint32_t kEvery = 4, kMaxSwaps = 96;

    void init(uint32_t n_layers, uint32_t n_expert, uint64_t total_slots);
    bool resident(uint32_t layer, uint32_t e) const { return in_[(size_t) layer * n_expert_ + e] != 0; }
    // Counts one routing. True when the expert just took a free slot.
    bool record(uint32_t layer, uint32_t e);
    // Call once per step. Every kEvery steps returns the swaps to make (already
    // applied to the table) and fades the counts.
    std::vector<ExpertSwap> tick();
    void forget(uint32_t layer, uint32_t e); // the copy to the device failed

private:
    uint32_t n_layers_ = 0, n_expert_ = 0, steps_ = 0;
    std::vector<uint8_t> in_;
    std::vector<float> use_;
    std::vector<uint32_t> quota_, held_;
};

// The experts of every mixture layer: weights, router results in, sum out.
class ExpertTier {
public:
    bool open(ModelReader& rd, const std::vector<uint32_t>& layers, uint32_t n_embd, uint32_t n_ff,
              uint32_t n_expert, uint64_t vram_bytes, std::string& fail);
    // Bound on the gate and value of every expert (0: none). Set before open().
    void set_clamp(float limit) { clamp_ = limit; }
    // For each of the n tokens, `chosen` experts with their weights
    // ([token][k]); adds the weighted expert outputs into y ([token][n_embd]).
    void run(uint32_t layer, const float* x, size_t n, size_t k, const uint32_t* chosen, const float* weights, float* y);
    void tick();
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
    };
    // Each matrix has its own quantization: files mix them between layers.
    struct Layer { Matrix gate, up, down; size_t stride = 0, up_first = 0; std::vector<Slot> slots; int format[3] = {0, 0, 0}; };

    bool load(ModelReader& rd, const std::string& name, uint32_t rows, uint32_t cols, Matrix& out);

    bool upload(uint32_t layer, uint32_t e);
    // One expert over n inputs, on the CPU or with its VRAM copy.
    bool product(uint32_t layer, uint32_t e, bool on_device, const float* x, size_t n, float* out);
    // Smallest group of tokens for which the device beats the CPU on this
    // machine, timed on one expert; 0 when it never does.
    size_t measure(uint32_t layer);

    uint32_t n_embd_ = 0, n_ff_ = 0, n_expert_ = 0;
    float clamp_ = 0.0f;
    std::vector<Layer> layers_; // indexed by model layer
    std::shared_ptr<FileMap> map_;
    static constexpr uint32_t kStillResident = 64; // steps
    std::vector<uint32_t> last_read_; // step of each expert's last host read, 0 = never
    uint32_t steps_ = 1;
    ExpertResidency policy_;
    size_t min_batch_ = 0;
    uint64_t hits_ = 0, misses_ = 0, swaps_ = 0;
};

}

#endif
