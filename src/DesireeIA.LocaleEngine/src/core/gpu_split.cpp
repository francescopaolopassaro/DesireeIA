#include "gpu_split.h"
#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace desireeia {
namespace gpu_split {
namespace {

struct Plan {
    std::vector<float> upto{1.0f};   // cumulative share at the end of each slot, 0..1
};

Plan make_plan() {
    Plan plan;
#ifdef DESIREEIA_CUDA_ENABLED
    const int count = cuda_gpu_count();
    if (count <= 0) return plan;

    int main_gpu = 0;
    if (const char* e = std::getenv("DESIREEIA_MAIN_GPU")) main_gpu = std::atoi(e);
    if (main_gpu < 0 || main_gpu >= count) main_gpu = 0;

    const char* mode = std::getenv("DESIREEIA_SPLIT_MODE");
    const bool split = !(mode && std::strcmp(mode, "none") == 0);
    const char* virt = std::getenv("DESIREEIA_GPU_VIRTUAL");

    std::vector<int> devices;
    if (split && virt && std::atoi(virt) > 1) {
        devices.assign((size_t) std::min(std::atoi(virt), cuda_slots_max()), main_gpu);
    } else if (split && count > 1) {
        for (int i = 0; i < std::min(count, cuda_slots_max()); ++i) devices.push_back(i);
    } else {
        devices.push_back(main_gpu);
    }

    std::vector<float> share;
    if (const char* e = std::getenv("DESIREEIA_TENSOR_SPLIT")) {
        for (const char* p = e; *p && share.size() < devices.size();) {
            char* end = nullptr;
            const float v = std::strtof(p, &end);
            if (end == p) break;
            share.push_back(std::max(v, 0.0f));
            p = *end ? end + 1 : end;
        }
        share.resize(devices.size(), 0.0f);
    }
    if (std::all_of(share.begin(), share.end(), [](float x) { return x == 0.0f; })) {
        share.clear();
        for (int d : devices) {
            char name[128];
            uint64_t total = 0, free_bytes = 0;
            int32_t major = 0, minor = 0, sms = 0;
            cuda_probe_gpu(d, name, sizeof(name), total, free_bytes, major, minor, sms);
            share.push_back((float) free_bytes);
        }
    }

    float sum = 0.0f;
    for (float& v : share) { sum += v; v = sum; }
    for (size_t i = 0; i < share.size(); ++i)
        share[i] = sum != 0.0f ? share[i] / sum : (float) (i + 1) / (float) share.size();

    cuda_slots_configure(devices.data(), (int) devices.size());
    if (std::getenv("DESIREEIA_GPU_LOG")) {
        float from = 0.0f;
        for (size_t i = 0; i < devices.size(); ++i) {
            std::fprintf(stderr, "desireeia: slot %zu on GPU %d, %.1f%% of the layers\n", i, devices[i],
                         100.0f * (share[i] - from));
            from = share[i];
        }
    }
    plan.upto = std::move(share);
#endif
    return plan;
}

const Plan& plan() {
    static const Plan p = make_plan();
    return p;
}

} // namespace

int slots() { return (int) plan().upto.size(); }

int layer_slot(uint32_t il, uint32_t n_layers) {
    const std::vector<float>& upto = plan().upto;
    const float at = (float) il / (float) (n_layers + 1);   // the output counts as one layer more
    const size_t s = (size_t) (std::upper_bound(upto.begin(), upto.end(), at) - upto.begin());
    return (int) std::min(s, upto.size() - 1);
}

void use_layer(uint32_t il, uint32_t n_layers) {
#ifdef DESIREEIA_CUDA_ENABLED
    const int s = layer_slot(il, n_layers);
    cuda_slot_use(s);
#else
    (void) il; (void) n_layers;
#endif
}

void use_main() {
#ifdef DESIREEIA_CUDA_ENABLED
    (void) plan();
    cuda_slot_use(0);
#endif
}

} // namespace gpu_split
} // namespace desireeia
