// How a model is divided across GPUs: whole layers, each with its part of the
// KV cache. Without CUDA, or with one GPU, everything is one slot and these
// calls do nothing.
//
// DESIREEIA_SPLIT_MODE   layer (default) | none
// DESIREEIA_MAIN_GPU     device used with "none" (default 0)
// DESIREEIA_TENSOR_SPLIT share of each device, e.g. "3,1" (default: by free memory)
// DESIREEIA_GPU_VIRTUAL  N: split into N slots that all sit on the main GPU
#pragma once
#include <cstddef>
#include <cstdint>

namespace desireeia {
namespace gpu_split {

int slots();
int layer_slot(uint32_t il, uint32_t n_layers);
// Makes the slot current: weights uploaded from here on belong to it.
void use_layer(uint32_t il, uint32_t n_layers);
void use_main();
// The output head shares the slot of the last layer, where its input is.
inline void use_output(uint32_t n_layers) { use_layer(n_layers ? n_layers - 1 : 0, n_layers); }

} // namespace gpu_split
} // namespace desireeia
