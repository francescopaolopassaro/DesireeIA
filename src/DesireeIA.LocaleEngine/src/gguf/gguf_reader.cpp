// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "../core/engine.h"
#include "../core/file_map.h"
#include "../quant/quant.h"
#include <fstream>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace desireeia {

namespace {
constexpr uint32_t GGUF_MAGIC = 0x46554747;
constexpr uint32_t GGUF_MAGIC_V3 = 0x47554746;

template <typename T>
static bool read_at(std::istream& f, T& out) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_string(std::istream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_at(f, len)) return false;
    out.resize(len);
    if (len > 0 && !f.read(out.data(), static_cast<std::streamsize>(len))) {
        return false;
    }
    return true;
}

constexpr size_t gguf_type_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7:             return 1;          // U8, I8, BOOL
        case 2: case 3:                     return 2;          // U16, I16
        case 4: case 5: case 6:             return 4;          // U32, I32, F32
        case 10: case 11: case 12:          return 8;          // U64, I64, F64
        default:                            return 0;
    }
}

bool skip_gguf_value(std::istream& f, uint32_t type) {
    size_t sz = gguf_type_size(type);
    if (sz > 0) {
        f.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
        return true;
    }
    if (type == 8) {                                    // STRING
        uint64_t len = 0;
        if (!read_at(f, len)) return false;
        f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        return true;
    }
    if (type == 9) {                                    // ARRAY
        uint32_t elem = 0;
        if (!read_at(f, elem)) return false;
        uint64_t n = 0;
        if (!read_at(f, n)) return false;
        for (uint64_t i = 0; i < n; ++i) {
            if (!skip_gguf_value(f, elem)) return false;
        }
        return true;
    }
    return false;
}

struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;      // from the start of the file it is in, once open() is done
    uint32_t file = 0;
};

bool read_tensor_info(std::istream& f, TensorInfo& t) {
    if (!read_string(f, t.name)) return false;
    uint32_t n_dims = 0;
    if (!read_at(f, n_dims)) return false;
    t.dims.resize(n_dims);
    for (uint32_t i = 0; i < n_dims; ++i) {
        if (!read_at(f, t.dims[i])) return false;
    }
    if (!read_at(f, t.type)) return false;
    if (!read_at(f, t.offset)) return false;
    return true;
}

// Upper bound on the length of a metadata array kept in memory. Per-layer
// flag arrays are at most a few hundred entries; anything longer is a data
// array that has no business being cached here.
constexpr uint64_t kMetaArrayMax = 4096;

// A model split into several files is named <model>-00001-of-00003.gguf, and so on.
std::string split_path(const std::string& path, uint32_t part) {
    constexpr size_t kTail = sizeof("-00001-of-00001.gguf") - 1;
    if (path.size() < kTail) return {};
    const size_t at = path.size() - kTail;
    if (path[at] != '-' || path.compare(at + 6, 4, "-of-") != 0 || path.compare(at + 15, 5, ".gguf") != 0) return {};
    for (size_t i : {1, 2, 3, 4, 5, 10, 11, 12, 13, 14})
        if (path[at + i] < '0' || path[at + i] > '9') return {};
    char number[16];
    std::snprintf(number, sizeof(number), "%05u", part);
    return path.substr(0, at + 1) + number + path.substr(at + 6);
}

uint64_t tensor_count(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}
}

class GgufReader final : public ModelReader {
public:
    bool open(const std::string& given, ModelMeta& meta) override {
        // Any part of a split model names the whole of it: the metadata is in the first.
        const std::string first = split_path(given, 1);
        const std::string path = first.empty() ? given : first;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;

        uint32_t magic = 0;
        if (!read_at(f, magic)) return false;
        if (magic != GGUF_MAGIC) return false;

        meta.format = DESIREEIA_FORMAT_GGUF;
        meta.path = path;
        paths_.assign(1, path);
        files_.clear();

        uint32_t version = 0;
        if (!read_at(f, version)) return false;
        version_ = version;

        uint64_t n_tensors = 0;
        if (!read_at(f, n_tensors)) return false;

        uint64_t n_kv = 0;
        if (!read_at(f, n_kv)) return false;

        std::string arch;
        uint64_t n_tokens = 0;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            if (!read_string(f, key)) return false;
            uint32_t type = 0;
            if (!read_at(f, type)) return false;

            // Every string is kept (meta_str). This branch used to keep only
            // the two it needed and `continue` - the later type-8 branch that
            // stores them was unreachable, so meta_str failed for EVERY key:
            // rope.scaling.type (YaRN never enabled: Qwen2.5 wrote broken
            // text), tokenizer.chat_template, adapter.type, the vision keys.
            if (type == 8) {
                std::string val;
                if (!read_string(f, val)) return false;
                if (key == "general.architecture") arch = val;
                if (key == "tokenizer.ggml.model") vocab_.tokenizer_tag = val;
                if (key == "tokenizer.ggml.pre") vocab_.pre_tag = val;
                kv_string_[key] = std::move(val);
                continue;
            }
            if (type == 9) {
                uint32_t elem = 0;
                uint64_t n = 0;
                if (!read_at(f, elem)) return false;
                if (!read_at(f, n)) return false;

                if (key == "tokenizer.ggml.tokens" && elem == 8) {
                    n_tokens = n;
                    vocab_.tokens.resize((size_t) n);
                    for (uint64_t a = 0; a < n; ++a) {
                        if (!read_string(f, vocab_.tokens[(size_t) a])) return false;
                    }
                    continue;
                }
                if (key == "tokenizer.ggml.merges" && elem == 8) {
                    vocab_.merges.resize((size_t) n);
                    for (uint64_t a = 0; a < n; ++a) {
                        if (!read_string(f, vocab_.merges[(size_t) a])) return false;
                    }
                    continue;
                }
                if (key == "tokenizer.ggml.scores" && elem == 6) {
                    vocab_.scores.resize((size_t) n);
                    for (uint64_t a = 0; a < n; ++a) {
                        if (!read_at(f, vocab_.scores[(size_t) a])) return false;
                    }
                    continue;
                }
                if (key == "tokenizer.ggml.token_type" && (elem == 5 || elem == 4)) {
                    vocab_.token_type.resize((size_t) n);
                    for (uint64_t a = 0; a < n; ++a) {
                        int32_t v = 0;
                        if (!read_at(f, v)) return false;
                        vocab_.token_type[(size_t) a] = v;
                    }
                    continue;
                }
                if (key == "tokenizer.ggml.tokens") n_tokens = n;
                // Short numeric arrays are kept: some architectures declare
                // per-layer behaviour as an array of flags (one entry per
                // layer) rather than as a period, and that array is the only
                // place the information exists. The length cap keeps this
                // from ever latching onto a vocabulary-sized array, and the
                // element types accepted are the ones such keys use.
                if (n > 0 && n <= kMetaArrayMax && key.rfind("tokenizer.", 0) != 0 &&
                    (elem == 7 || elem == 0 || elem == 1 || elem == 2 ||
                     elem == 3 || elem == 4 || elem == 5)) {
                    std::vector<uint32_t> vals((size_t) n, 0);
                    bool ok = true;
                    for (uint64_t a = 0; a < n && ok; ++a) {
                        switch (elem) {
                            case 7: case 0: { uint8_t  v = 0; ok = read_at(f, v); vals[(size_t) a] = v; break; }
                            case 1:         { int8_t   v = 0; ok = read_at(f, v); vals[(size_t) a] = (uint32_t) (int32_t) v; break; }
                            case 2:         { uint16_t v = 0; ok = read_at(f, v); vals[(size_t) a] = v; break; }
                            case 3:         { int16_t  v = 0; ok = read_at(f, v); vals[(size_t) a] = (uint32_t) (int32_t) v; break; }
                            default:        { uint32_t v = 0; ok = read_at(f, v); vals[(size_t) a] = v; break; }
                        }
                    }
                    if (!ok) return false;
                    kv_arr_[key] = std::move(vals);
                    continue;
                }
                if (n > 0 && n <= kMetaArrayMax && key.rfind("tokenizer.", 0) != 0 && (elem == 10 || elem == 11)) {
                    std::vector<uint64_t> vals((size_t) n, 0);
                    for (uint64_t a = 0; a < n; ++a) if (!read_at(f, vals[(size_t) a])) return false;
                    kv_arr64_[key] = std::move(vals);
                    continue;
                }
                for (uint64_t a = 0; a < n; ++a) {
                    if (!skip_gguf_value(f, elem)) return false;
                }
                continue;
            }
            if (type == 10) {
                uint64_t v = 0;
                if (!read_at(f, v)) return false;
                kv_int_[key] = v;
                continue;
            }
            if (type == 11) {
                int64_t v = 0;
                if (!read_at(f, v)) return false;
                kv_int_[key] = static_cast<uint64_t>(v);
                continue;
            }
            if (type == 0 || type == 2) {
                uint16_t v = 0;
                if (type == 2 && !read_at(f, v)) return false;
                if (type == 0) {
                    uint8_t b = 0;
                    if (!read_at(f, b)) return false;
                    v = b;
                }
                kv_int_[key] = v;
                continue;
            }
            if (type == 4 || type == 5) {
                uint32_t v = 0;
                if (!read_at(f, v)) return false;
                kv_int_[key] = v;
                continue;
            }
            if (type == 6) {
                float v = 0.0f;
                if (!read_at(f, v)) return false;
                kv_float_[key] = v;
                continue;
            }
            if (type == 7) {
                uint8_t v = 0;
                if (!read_at(f, v)) return false;
                kv_int_[key] = v;
                continue;
            }
            if (!skip_gguf_value(f, type)) return false;
        }

        auto get_i32 = [this](const std::string& k, int32_t def) -> int32_t {
            auto it = kv_int_.find(k);
            return it != kv_int_.end() ? static_cast<int32_t>(it->second) : def;
        };
        vocab_.bos_id = get_i32("tokenizer.ggml.bos_token_id", -1);
        vocab_.eos_id = get_i32("tokenizer.ggml.eos_token_id", -1);
        vocab_.unk_id = get_i32("tokenizer.ggml.unknown_token_id", -1);
        vocab_.pad_id = get_i32("tokenizer.ggml.padding_token_id", -1);
        vocab_.add_bos = get_i32("tokenizer.ggml.add_bos_token", 1) != 0;
        vocab_.add_space_prefix = get_i32("tokenizer.ggml.add_space_prefix", 1) != 0;

        if (!arch.empty()) {
            auto it = kv_int_.find(arch + ".block_count");
            if (it != kv_int_.end()) {
                meta.n_layers = static_cast<uint32_t>(it->second);
            }
            auto exp_it = kv_int_.find(arch + ".expert_count");
            if (exp_it != kv_int_.end() && exp_it->second > 0) {
                meta.n_experts = static_cast<uint32_t>(exp_it->second);
            }
        }

        tensors_.clear();
        tensors_.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            if (!read_tensor_info(f, t)) return false;
            name_to_idx_[t.name] = tensors_.size();
            tensors_.push_back(t);
        }

        uint64_t alignment = 32;
        auto al_it = kv_int_.find("general.alignment");
        if (al_it != kv_int_.end() && al_it->second > 0 && (al_it->second & (al_it->second - 1)) == 0) {
            alignment = al_it->second;
        }
        const uint64_t pos = static_cast<uint64_t>(f.tellg());
        // GGUF v2+ stores tensor offsets relative to the data section start,
        // which is the position after the tensor infos padded to the alignment
        const uint64_t data_start = version_ >= 2 ? ((pos + alignment - 1) / alignment) * alignment : 0;
        for (TensorInfo& t : tensors_) t.offset += data_start;
        auto parts = kv_int_.find("split.count");
        for (uint32_t i = 2; parts != kv_int_.end() && i <= parts->second; ++i)
            if (!open_part(split_path(path, i), alignment)) return false;

        meta.expert_model = meta.n_experts > 0;
        if (!arch.empty()) {
            meta.arch = arch;
            meta.n_vocab = static_cast<uint32_t>(n_tokens);
        }
        return true;
    }

    bool read_tensor_raw(const std::string& name, std::vector<uint8_t>& raw,
                          int& quant_type, uint64_t& ne0, uint64_t& rows) override {
        auto it = name_to_idx_.find(name);
        if (it == name_to_idx_.end()) return false;
        const TensorInfo& t = tensors_[it->second];
        if (t.dims.empty()) return false;

        const size_t row_bytes = desireeia_row_size((int) t.type, (int64_t) t.dims[0]);
        if (row_bytes == 0) return false;

        rows = t.dims.size() > 1 ? tensor_count(std::vector<uint64_t>(t.dims.begin() + 1, t.dims.end())) : 1;
        ne0 = t.dims[0];
        quant_type = (int) t.type;

        raw.resize(row_bytes * rows);
        return read_file(t.file, t.offset, raw.data(), raw.size());
    }

    bool locate_tensor(const std::string& name, TensorLocation& out) override {
        auto it = name_to_idx_.find(name);
        if (it == name_to_idx_.end()) return false;
        const TensorInfo& t = tensors_[it->second];
        if (t.dims.empty()) return false;
        const size_t row_bytes = desireeia_row_size((int) t.type, (int64_t) t.dims[0]);
        if (row_bytes == 0) return false;
        out.path = paths_[t.file];
        out.offset = t.offset;
        out.rows = t.dims.size() > 1 ? tensor_count(std::vector<uint64_t>(t.dims.begin() + 1, t.dims.end())) : 1;
        out.bytes = row_bytes * out.rows;
        out.ne0 = t.dims[0];
        out.quant_type = (int) t.type;
        return true;
    }

    bool read_tensor(const std::string& name, std::vector<float>& out) override {
        auto it = name_to_idx_.find(name);
        if (it == name_to_idx_.end()) return false;
        const TensorInfo& t = tensors_[it->second];
        uint64_t n = tensor_count(t.dims);
        if (n == 0) { out.clear(); return true; }

        size_t row = desireeia_row_size((int)t.type, (int64_t)t.dims[0]);
        if (row == 0) return false;

        uint64_t rows = t.dims.size() > 1 ? tensor_count(std::vector<uint64_t>(t.dims.begin() + 1, t.dims.end())) : 1;
        std::vector<unsigned char> raw(row * rows);
        if (!read_file(t.file, t.offset, raw.data(), raw.size())) return false;

        int64_t ne0 = (int64_t)t.dims[0];
        int64_t per_row = (int64_t)desireeia_row_size((int)t.type, ne0);
        out.resize(n);
        const unsigned char* p = raw.data();
        int64_t off = 0;
        for (uint64_t r = 0; r < rows; ++r) {
            int rc = desireeia_dequantize_row((int)t.type, p, out.data() + off, ne0);
            if (rc != 0) return false;
            p += per_row;
            off += ne0;
        }
        return true;
    }

    // MoE tensor convention: blk.N.ffn_{gate,up,down}_exps.weight, shape
    // [n_embd, n_ff, n_expert] for gate/up and [n_ff, n_embd, n_expert] for
    // down (dims[0] = row width, dims[1] = rows per expert, dims[2] =
    // n_expert, experts contiguous in rows [idx*dims[1], (idx+1)*dims[1])).
    // Only the requested expert's sub-block is read, not the whole tensor.
    bool read_expert(uint32_t layer, uint32_t idx, ExpertPart part, std::vector<float>& out) override {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "blk.%u.", layer);
        std::string name = buf;
        switch (part) {
            case ExpertPart::Gate: name += "ffn_gate_exps.weight"; break;
            case ExpertPart::Up:   name += "ffn_up_exps.weight";   break;
            case ExpertPart::Down: name += "ffn_down_exps.weight"; break;
        }

        auto it = name_to_idx_.find(name);
        if (it == name_to_idx_.end()) return false;
        const TensorInfo& t = tensors_[it->second];
        if (t.dims.size() != 3) return false;

        const uint64_t rows_per_expert = t.dims[1];
        const uint64_t n_expert = t.dims[2];
        if (idx >= n_expert) return false;

        const size_t row = desireeia_row_size((int) t.type, (int64_t) t.dims[0]);
        if (row == 0) return false;

        const uint64_t row_start = idx * rows_per_expert;

        std::vector<unsigned char> raw(row * rows_per_expert);
        if (!read_file(t.file, t.offset + row_start * row, raw.data(), raw.size())) return false;

        const int64_t ne0 = (int64_t) t.dims[0];
        out.resize((size_t)(ne0 * (int64_t) rows_per_expert));
        const unsigned char* p = raw.data();
        int64_t off = 0;
        for (uint64_t r = 0; r < rows_per_expert; ++r) {
            int rc = desireeia_dequantize_row((int) t.type, p, out.data() + off, ne0);
            if (rc != 0) return false;
            p += row;
            off += ne0;
        }
        return true;
    }

    bool meta_u32(const std::string& key, uint32_t& out) override {
        auto it = kv_int_.find(key);
        if (it == kv_int_.end()) return false;
        out = static_cast<uint32_t>(it->second);
        return true;
    }

    bool meta_f32(const std::string& key, float& out) override {
        auto it = kv_float_.find(key);
        if (it == kv_float_.end()) return false;
        out = it->second;
        return true;
    }

    bool meta_str(const std::string& key, std::string& out) override {
        auto it = kv_string_.find(key);
        if (it == kv_string_.end()) return false;
        out = it->second;
        return true;
    }

    bool meta_u32_array(const std::string& key, std::vector<uint32_t>& out) override {
        auto it = kv_arr_.find(key);
        if (it == kv_arr_.end()) return false;
        out = it->second;
        return true;
    }

    bool meta_u64_array(const std::string& key, std::vector<uint64_t>& out) override {
        auto it = kv_arr64_.find(key);
        if (it == kv_arr64_.end()) return false;
        out = it->second;
        return true;
    }

    bool read_vocab(VocabData& out) override {
        if (vocab_.tokens.empty()) return false;
        out = vocab_;
        return true;
    }

private:
    // Weights: from a handle kept open, opened at the first use.
    bool read_file(uint32_t file, uint64_t offset, void* to, size_t bytes) {
        std::shared_ptr<FileReader> r;
        {
            std::lock_guard<std::mutex> lock(files_mtx_);
            if (files_.size() < paths_.size()) files_.resize(paths_.size());
            if (!files_[file]) files_[file] = FileReader::open(paths_[file]);
            r = files_[file];
        }
        return r && r->read(offset, to, bytes);
    }

    // The tensors of a further file of a split model.
    bool open_part(const std::string& path, uint64_t alignment) {
        std::ifstream f(path, std::ios::binary);
        uint32_t magic = 0, version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (path.empty() || !f || !read_at(f, magic) || magic != GGUF_MAGIC || !read_at(f, version) || !read_at(f, n_tensors) ||
            !read_at(f, n_kv)) return false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t type = 0;
            if (!read_string(f, key) || !read_at(f, type) || !skip_gguf_value(f, type)) return false;
        }
        const size_t from = tensors_.size();
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            if (!read_tensor_info(f, t)) return false;
            t.file = (uint32_t) paths_.size();
            name_to_idx_[t.name] = tensors_.size();
            tensors_.push_back(std::move(t));
        }
        const uint64_t pos = static_cast<uint64_t>(f.tellg());
        const uint64_t data_start = version >= 2 ? ((pos + alignment - 1) / alignment) * alignment : 0;
        for (size_t i = from; i < tensors_.size(); ++i) tensors_[i].offset += data_start;
        paths_.push_back(path);
        return true;
    }

    std::vector<std::string> paths_;
    std::vector<std::shared_ptr<FileReader>> files_;
    std::mutex files_mtx_;
    uint32_t version_ = 1;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;
    std::unordered_map<std::string, uint64_t> kv_int_;
    std::unordered_map<std::string, float> kv_float_;
    std::unordered_map<std::string, std::string> kv_string_;
    std::unordered_map<std::string, std::vector<uint32_t>> kv_arr_;
    std::unordered_map<std::string, std::vector<uint64_t>> kv_arr64_;
    VocabData vocab_;
};

ModelReader* make_gguf_reader() {
    return new GgufReader;
}

}
