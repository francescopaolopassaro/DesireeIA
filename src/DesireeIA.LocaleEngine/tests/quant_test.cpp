// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.
//
// Every product of every weight format against the exact one: the weights are expanded to floats and multiplied in
// double precision. Blocks are random bytes with sensible scales, so every bit pattern is exercised. The products round
// the activation to 8 bits, which costs a few thousandths; a wrong bit, scale or block order costs far more.
#include "core/engine.h"
#include "core/file_map.h"
#include "quant/convert.h"
#include "quant/quant.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#ifndef DESIREEIA_CUDA_ENABLED                          // the codes of the device, unused without one
enum { DESIREEIA_CUDA_FMT_IQ2_XXS = -1, DESIREEIA_CUDA_FMT_IQ2_XS = -1, DESIREEIA_CUDA_FMT_IQ2_S = -1, DESIREEIA_CUDA_FMT_IQ3_XXS = -1,
       DESIREEIA_CUDA_FMT_IQ3_S = -1, DESIREEIA_CUDA_FMT_IQ4_XS = -1, DESIREEIA_CUDA_FMT_IQ4_NL = -1 };
#endif

using namespace desireeia;

namespace {

constexpr double kLimit = 0.012;
int failed = 0, passed = 0;

struct Format { const char* name; int type; int cuda; int scale_at; int min_at; };
// scale_at / min_at: byte offsets of the half-precision scale and minimum of a block
const Format kFormats[] = {
    {"Q4_0", DESIREEIA_QTYPE_Q4_0, 1, 0, -1}, {"Q4_1", DESIREEIA_QTYPE_Q4_1, 2, 0, 2},
    {"Q5_0", DESIREEIA_QTYPE_Q5_0, 3, 0, -1}, {"Q5_1", DESIREEIA_QTYPE_Q5_1, 4, 0, 2},
    {"Q4_K", DESIREEIA_QTYPE_Q4_K, 5, 0, 2},  {"Q5_K", DESIREEIA_QTYPE_Q5_K, 6, 0, 2},
    {"Q6_K", DESIREEIA_QTYPE_Q6_K, 7, 208, -1}, {"Q8_0", DESIREEIA_QTYPE_Q8_0, 0, 0, -1},
    {"Q2_K", DESIREEIA_QTYPE_Q2_K, -1, 80, 82}, {"Q3_K", DESIREEIA_QTYPE_Q3_K, -1, 108, -1},
    {"IQ2_XXS", DESIREEIA_QTYPE_IQ2_XXS, DESIREEIA_CUDA_FMT_IQ2_XXS, 0, -1},
    {"IQ2_XS", DESIREEIA_QTYPE_IQ2_XS, DESIREEIA_CUDA_FMT_IQ2_XS, 0, -1},
    {"IQ2_S", DESIREEIA_QTYPE_IQ2_S, DESIREEIA_CUDA_FMT_IQ2_S, 0, -1},
    {"IQ3_XXS", DESIREEIA_QTYPE_IQ3_XXS, DESIREEIA_CUDA_FMT_IQ3_XXS, 0, -1},
    {"IQ3_S", DESIREEIA_QTYPE_IQ3_S, DESIREEIA_CUDA_FMT_IQ3_S, 0, -1},
    {"IQ4_XS", DESIREEIA_QTYPE_IQ4_XS, DESIREEIA_CUDA_FMT_IQ4_XS, 0, -1},
    {"IQ4_NL", DESIREEIA_QTYPE_IQ4_NL, DESIREEIA_CUDA_FMT_IQ4_NL, 0, -1},
};

void check(const char* format, const char* path, size_t rows, size_t cols, size_t n, int rc,
           const std::vector<double>& want, const std::vector<float>& got) {
    if (rc == DESIREEIA_ERR_NOT_SUPPORTED) return;
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        err += (got[i] - want[i]) * (got[i] - want[i]);
        ref += want[i] * want[i];
    }
    const double rel = std::sqrt(err / ref);
    const bool ok = rc == DESIREEIA_OK && rel < kLimit;       // false for NaN too
    ok ? ++passed : ++failed;
    std::printf("%-7s %-16s %5zux%-5zu n=%-4zu error %.5f %s\n", format, path, rows, cols, n, rel, ok ? "ok" : "FAILED");
}

int cpu_product(int type, const uint8_t* w, size_t rows, size_t cols, const float* x, size_t n, float* y) {
    switch (type) {
        case DESIREEIA_QTYPE_Q4_0: return matmul_q4_0_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q4_1: return matmul_q4_1_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q5_0: return matmul_q5_0_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q5_1: return matmul_q5_1_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q2_K: return matmul_q2_k_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q3_K: return matmul_q3_k_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q4_K: return matmul_q4_k_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q5_K: return matmul_q5_k_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q6_K: return matmul_q6_k_batch(w, rows, cols, x, n, y);
        case DESIREEIA_QTYPE_Q8_0: return matmul_q8_0_batch(w, rows, cols, x, n, y);
    }
    return matmul_iq_batch(type, w, rows, cols, x, n, y);
}

void run(const Format& f, size_t rows, size_t cols, size_t n, std::mt19937& rng) {
    const size_t block = (size_t) desireeia_blck_size(f.type), bytes = desireeia_type_size(f.type);
    if (cols % block != 0) return;
    std::vector<uint8_t> w(rows * (cols / block) * bytes);
    for (auto& b : w) b = (uint8_t) rng();
    // halves between 2^-9 and 2^-8, minimums of either sign where the format subtracts nothing by itself
    auto half = [&](bool negative) { return (uint16_t) ((negative ? 0x8000u : 0u) | (6u << 10) | (rng() & 0x3ffu)); };
    const bool k_quant = block == 256;
    for (size_t b = 0; b < w.size(); b += bytes) {
        const uint16_t d = half(!k_quant && (rng() & 1));
        std::memcpy(&w[b + f.scale_at], &d, 2);
        if (f.min_at >= 0) {
            const uint16_t m = half(!k_quant && (rng() & 1));
            std::memcpy(&w[b + f.min_at], &m, 2);
        }
    }
    std::vector<float> dense(rows * cols), x(n * cols);
    if (desireeia_dequantize_row(f.type, w.data(), dense.data(), (int64_t) dense.size()) != DESIREEIA_OK) { ++failed; return; }
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    std::vector<double> want(n * rows);
    for (size_t t = 0; t < n; ++t)
        for (size_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (size_t c = 0; c < cols; ++c) s += (double) dense[r * cols + c] * x[t * cols + c];
            want[t * rows + r] = s;
        }
    std::vector<float> got(n * rows);
    check(f.name, "cpu", rows, cols, n, cpu_product(f.type, w.data(), rows, cols, x.data(), n, got.data()), want, got);
    if (f.type == DESIREEIA_QTYPE_Q4_K && has_q4_k_rows()) {
        // the way the experts of a MoE model take: slices of rows, one activation quantized for all of them
        std::vector<int8_t> xq;
        std::vector<float> xs, sums(cols / 32);
        std::vector<uint8_t> unused;
        for (size_t t = 0; t < n; ++t) {
            quantize_q8_0(x.data() + t * cols, cols, xq, xs, unused);
            activation_sums(xq.data(), xs.data(), cols, sums.data());
            for (size_t r = 0; r < rows; r += 100)
                matmul_q4_k_rows(w.data(), r, std::min(r + 100, rows), cols, xq.data(), xs.data(), sums.data(), got.data() + t * rows + r);
        }
        check(f.name, "cpu rows", rows, cols, n, DESIREEIA_OK, want, got);
    }
#ifdef DESIREEIA_CUDA_ENABLED
    if (f.cuda < 0) return;
    void *dw = nullptr, *ds = nullptr, *unused = nullptr;
    const bool up = f.cuda == 0 ? matmul_q8_0_cuda_upload_weights(w.data(), rows, cols, &dw, &ds)
                                : cuda_upload_weights(f.cuda, w.data(), rows, cols, &dw, &unused);
    if (!up) { std::printf("%s: no device, skipped\n", f.name); return; }
    if (n == 1) {
        const int rc = f.cuda == 0 ? matmul_q8_0_cuda_resident(dw, ds, rows, cols, x.data(), got.data())
                                   : matmul_kquant_cuda_resident(f.cuda, dw, rows, cols, x.data(), got.data());
        check(f.name, "device one", rows, cols, n, rc, want, got);
    } else {
        check(f.name, "device batch", rows, cols, n, matmul_kquant_cuda_batch(f.cuda, dw, rows, cols, x.data(), n, got.data()), want, got);
        check(f.name, "device cores", rows, cols, n, matmul_gemm_cuda_batch(f.cuda, dw, ds, rows, cols, x.data(), n, got.data()), want, got);
    }
    cuda_free_device(dw);
    if (ds) cuda_free_device(ds);
#endif
}

// Pieces scattered over a file, read straight from the disk: across pages, up to its last byte, and past its end.
void direct_reads(std::mt19937& rng) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("desireeia_direct_" + std::to_string(rng()) + std::to_string(std::random_device{}()) + ".bin");
    std::vector<uint8_t> all(3 * 1024 * 1024 + 777);
    for (uint8_t& b : all) b = (uint8_t) rng();
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(all.data()), (std::streamsize) all.size());
    if (auto r = desireeia::DirectReader::open(path.string())) {
        for (const size_t bytes : {(size_t) 72, (size_t) 4096})
            for (const size_t n : {(size_t) 1, (size_t) 16, (size_t) 5000}) {
                std::vector<uint64_t> at(n);
                for (uint64_t& a : at) a = rng() % (all.size() - bytes + 1);
                at.back() = all.size() - bytes;
                std::vector<std::atomic<int>> seen(n);
                std::atomic<int> wrong{0};
                const bool ok = r->read(at, bytes, [&](size_t i, const uint8_t* from) {
                    ++seen[i];
                    if (std::memcmp(from, all.data() + at[i], bytes) != 0) ++wrong;
                });
                for (auto& s : seen) if (s != 1) ++wrong;
                if (ok && wrong == 0) ++passed;
                else { ++failed; std::printf("FAIL direct reads: %zu of %zu bytes, %d wrong\n", n, bytes, wrong.load()); }
            }
        if (!r->read({all.size() - 10}, 72, [](size_t, const uint8_t*) {}) && !desireeia::DirectReader::open(path.string() + ".none")) ++passed;
        else { ++failed; std::printf("FAIL direct reads past the end\n"); }
    } else std::printf("direct reads: not on this system, skipped\n");
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

// The formats rewritten at load time: the same weights must come out. (Rounding 32 normal values to 8 bits costs about 0.5%.)
void conversions(std::mt19937& rng) {
    struct { const char* name; int type; int to; int scale_at; double limit; } const all[] = {
        {"Q1_0", DESIREEIA_QTYPE_Q1_0, DESIREEIA_QTYPE_Q4_0, 0, 0.0},       {"Q2_0", DESIREEIA_QTYPE_Q2_0, DESIREEIA_QTYPE_Q4_0, 0, 0.0},
        {"TQ1_0", DESIREEIA_QTYPE_TQ1_0, DESIREEIA_QTYPE_Q4_0, 52, 0.0},    {"TQ2_0", DESIREEIA_QTYPE_TQ2_0, DESIREEIA_QTYPE_Q4_0, 64, 0.0},
        {"MXFP4", DESIREEIA_QTYPE_MXFP4, DESIREEIA_QTYPE_Q5_0, -1, 0.0},    {"NVFP4", DESIREEIA_QTYPE_NVFP4, DESIREEIA_QTYPE_Q8_0, -1, 0.006},
        {"IQ1_S", DESIREEIA_QTYPE_IQ1_S, DESIREEIA_QTYPE_Q5_0, 0, 0.0005},  {"IQ1_M", DESIREEIA_QTYPE_IQ1_M, DESIREEIA_QTYPE_Q6_K, -2, 0.0005},
        {"Q8_1", DESIREEIA_QTYPE_Q8_1, DESIREEIA_QTYPE_Q8_0, 0, 0.0},       {"F16", DESIREEIA_QTYPE_F16, DESIREEIA_QTYPE_Q8_0, -3, 0.006},
        {"BF16", DESIREEIA_QTYPE_BF16, DESIREEIA_QTYPE_Q8_0, -3, 0.006},    {"F32", DESIREEIA_QTYPE_F32, DESIREEIA_QTYPE_Q8_0, -3, 0.006},
    };
    const size_t cols = 1024, rows = 64;
    std::normal_distribution<float> normal;
    for (const auto& f : all) {
        const size_t from_row = desireeia_row_size(f.type, (int64_t) cols), size = desireeia_type_size(f.type);
        std::vector<uint8_t> w(rows * from_row);
        for (auto& b : w) b = (uint8_t) rng();
        for (size_t b = 0; b < w.size(); b += size) {
            const uint16_t d = (uint16_t) ((6u << 10) | (rng() & 0x3ffu));
            if (f.scale_at >= 0) std::memcpy(&w[b + f.scale_at], &d, 2);
            if (f.scale_at == -2)                             // IQ1_M: a nibble of the scale on top of each of four words
                for (int k = 0; k < 4; ++k) w[b + 49 + 2 * k] = (uint8_t) ((w[b + 49 + 2 * k] & 0x0F) | (((d >> (4 * k)) & 0xF) << 4));
            if (f.type == DESIREEIA_QTYPE_MXFP4) w[b] = (uint8_t) (115 + rng() % 12);
            if (f.type == DESIREEIA_QTYPE_NVFP4) for (int k = 0; k < 4; ++k) w[b + k] = (uint8_t) (0x38 + rng() % 16);
            const float v = normal(rng) * 0.02f;
            const uint16_t h = desireeia_fp32_to_fp16(v);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            const uint16_t bf = (uint16_t) (bits >> 16);
            if (f.type == DESIREEIA_QTYPE_F16) std::memcpy(&w[b], &h, 2);
            if (f.type == DESIREEIA_QTYPE_BF16) std::memcpy(&w[b], &bf, 2);
            if (f.type == DESIREEIA_QTYPE_F32) std::memcpy(&w[b], &v, 4);
        }
        std::vector<uint8_t> out(desireeia_row_size(f.to, (int64_t) cols));
        std::vector<float> want(cols), got(cols), room(cols);
        bool ok = fast_type_for(f.type, cols, true) == f.to;
        double err = 0.0, ref = 0.0;
        for (size_t r = 0; r < rows && ok; ++r) {
            ok = convert_row(f.type, &w[r * from_row], f.to, out.data(), cols, room.data()) &&
                 desireeia_dequantize_row(f.type, &w[r * from_row], want.data(), (int64_t) cols) == DESIREEIA_OK &&
                 desireeia_dequantize_row(f.to, out.data(), got.data(), (int64_t) cols) == DESIREEIA_OK;
            for (size_t c = 0; c < cols; ++c) { err += (double) (got[c] - want[c]) * (got[c] - want[c]); ref += (double) want[c] * want[c]; }
        }
        const double rel = ref > 0.0 ? std::sqrt(err / ref) : 1.0;
        ok = ok && rel <= f.limit;
        ok ? ++passed : ++failed;
        std::printf("%-7s rewritten        error %.6f %s\n", f.name, rel, ok ? "ok" : "FAILED");
    }
}

} // namespace

int main() {
    std::mt19937 rng(7);
    const size_t shapes[][3] = {{1024, 1024, 1}, {130, 512, 1}, {1024, 1024, 32}, {896, 896, 40}, {512, 2048, 200}, {4864, 896, 16}, {260, 8192, 300}, {69, 1024, 130},
                               {131, 2048, 3}, {131, 2048, 7}, {1000, 2048, 12}, {17, 512, 13}};
    for (const Format& f : kFormats)
        for (const auto& s : shapes) run(f, s[0], s[1], s[2], rng);
    direct_reads(rng);
    conversions(rng);
    std::printf("passed=%d failed=%d\n", passed, failed);
    return failed ? 1 : 0;
}
