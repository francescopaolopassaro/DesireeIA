// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#include "bpe_tokenizer.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>
#include <unordered_map>

namespace desireeia {

namespace {

std::string utf8_encode_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
    return out;
}

// Standard GPT2 byte<->"visible" unicode table: every byte 0..255 is
// mapped to a codepoint that, once re-encoded as UTF-8, is the character
// used in the BPE vocabulary pieces in GGUF files.
const std::array<std::string, 256>& byte_to_unicode() {
    static const std::array<std::string, 256> table = [] {
        std::array<std::string, 256> t;
        std::array<bool, 256> assigned{};
        int n = 0;
        auto put = [&](int b) { t[b] = utf8_encode_cp((uint32_t) b); assigned[b] = true; };
        for (int b = '!'; b <= '~'; ++b) put(b);
        for (int b = 0xA1; b <= 0xAC; ++b) put(b);
        for (int b = 0xAE; b <= 0xFF; ++b) put(b);
        for (int b = 0; b < 256; ++b) {
            if (!assigned[b]) {
                t[b] = utf8_encode_cp((uint32_t) (256 + n));
                n++;
            }
        }
        return t;
    }();
    return table;
}

std::string map_bytes(const std::string& raw) {
    const auto& tbl = byte_to_unicode();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) out += tbl[b];
    return out;
}


size_t utf8_len(unsigned char c0) {
    if ((c0 & 0x80) == 0x00) return 1;
    if ((c0 & 0xE0) == 0xC0) return 2;
    if ((c0 & 0xF0) == 0xE0) return 3;
    if ((c0 & 0xF8) == 0xF0) return 4;
    return 1;
}

// Inverse of map_bytes: from the "visible" characters of the BPE
// vocabulary back to the real bytes. Needed for detokenization — without
// it, pieces came back raw and the output literally showed the GPT2
// markers (Ġ for space, Ċ for newline) instead of the actual text.
const std::unordered_map<std::string, unsigned char>& unicode_to_byte() {
    static const std::unordered_map<std::string, unsigned char> table = [] {
        std::unordered_map<std::string, unsigned char> m;
        const auto& tbl = byte_to_unicode();
        for (int b = 0; b < 256; ++b) m[tbl[b]] = (unsigned char) b;
        return m;
    }();
    return table;
}

std::string unmap_bytes(const std::string& mapped) {
    const auto& tbl = unicode_to_byte();
    std::string out;
    out.reserve(mapped.size());
    for (size_t i = 0; i < mapped.size();) {
        size_t len = utf8_len((unsigned char) mapped[i]);
        if (i + len > mapped.size()) len = 1;
        const std::string ch = mapped.substr(i, len);
        auto it = tbl.find(ch);
        if (it != tbl.end()) {
            out += (char) it->second;
        } else {
            // Not a character from the GPT2 map (e.g. a special token like
            // <|im_end|>): leave it as is.
            out += ch;
        }
        i += len;
    }
    return out;
}

bool is_ascii_alpha(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
bool is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Approximate pre-tokenization of the GPT2 pattern: handles common English
// contractions, then groups letters / digits / other / spaces into
// separate chunks, with the optional leading space attached to the
// following chunk (as in the original pattern). Full Unicode categories
// (\p{L}, \p{N}) are not implemented: every byte >=0x80 (part of a
// multi-byte UTF-8 sequence) is treated as a "letter" as an approximation
// (known gap).
std::vector<std::string> pre_tokenize(const std::string& text) {
    std::vector<std::string> chunks;
    static const char* contractions[] = { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        bool matched = false;
        for (const char* c : contractions) {
            const size_t len = std::char_traits<char>::length(c);
            if (i + len <= n && text.compare(i, len, c) == 0) {
                chunks.push_back(text.substr(i, len));
                i += len;
                matched = true;
                break;
            }
        }
        if (matched) continue;

        size_t start = i;
        bool has_leading_space = false;
        if (text[i] == ' ' && i + 1 < n && !is_space((unsigned char) text[i + 1])) {
            has_leading_space = true;
            i++;
        }
        if (i >= n) { chunks.push_back(text.substr(start)); break; }

        unsigned char c0 = (unsigned char) text[i];
        if (is_ascii_alpha(c0) || c0 >= 0x80) {
            size_t j = i;
            while (j < n) {
                unsigned char cc = (unsigned char) text[j];
                if (is_ascii_alpha(cc) || cc >= 0x80) j += utf8_len(cc);
                else break;
            }
            chunks.push_back(text.substr(start, j - start));
            i = j;
        } else if (is_ascii_digit(c0)) {
            size_t j = i;
            while (j < n && is_ascii_digit((unsigned char) text[j])) j++;
            chunks.push_back(text.substr(start, j - start));
            i = j;
        } else if (is_space(c0)) {
            size_t j = i;
            while (j < n && is_space((unsigned char) text[j])) j++;
            chunks.push_back(text.substr(start, j - start));
            i = j;
        } else {
            size_t j = i;
            while (j < n) {
                unsigned char cc = (unsigned char) text[j];
                if (!is_ascii_alpha(cc) && !is_ascii_digit(cc) && !is_space(cc) && cc < 0x80) j++;
                else break;
            }
            if (j == i) j++; // ensures progress on unexpected bytes
            chunks.push_back(text.substr(start, j - start));
            i = j;
        }
        (void) has_leading_space;
    }
    return chunks;
}

// Byte length and class of the character at i. Above ASCII, the Latin-1,
// general and CJK punctuation and symbol blocks count as punctuation and every
// other character as a letter.
bool is_unicode_punct(const std::string& text, size_t i) {
    const unsigned char c = (unsigned char) text[i];
    const size_t len = utf8_len(c);
    if (len == 1 || i + len > text.size()) return false;
    uint32_t v = c & (0x7Fu >> len);
    for (size_t k = 1; k < len; ++k) v = (v << 6) | ((unsigned char) text[i + k] & 0x3Fu);
    return (v >= 0xA1 && v <= 0xBF && v != 0xAA && v != 0xB5 && v != 0xBA && v != 0xB2 && v != 0xB3 &&
            v != 0xB9 && !(v >= 0xBC && v <= 0xBE)) || v == 0xD7 || v == 0xF7 ||
           (v >= 0x2010 && v <= 0x2BFF) || (v >= 0x3001 && v <= 0x303F) || (v >= 0xFF01 && v <= 0xFF0F) ||
           (v >= 0xFF1A && v <= 0xFF20) || v >= 0x1F000;
}

// The split used by GLM-4 (digits three at a time) and Qwen (one at a time):
//   'contraction | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
//   | ␠?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Unlike the split above, a space never joins a number and digits go three at
// a time. As above, every byte >= 0x80 counts as a letter.
std::vector<std::string> pre_tokenize_split3(const std::string& text, size_t max_digits) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    auto next = [&](size_t i) { return i < n ? std::min(n, i + utf8_len((unsigned char) text[i])) : n; };
    // Superscripts and fractions of Latin-1 are numbers too.
    auto digit = [&](size_t i) {
        if (i >= n) return false;
        if (is_ascii_digit((unsigned char) text[i])) return true;
        if ((unsigned char) text[i] != 0xC2 || i + 1 >= n) return false;
        const unsigned char c = (unsigned char) text[i + 1];
        return c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
    };
    auto letter = [&](size_t i) {
        return i < n && !digit(i) && (is_ascii_alpha((unsigned char) text[i]) ||
                                      ((unsigned char) text[i] >= 0x80 && !is_unicode_punct(text, i)));
    };
    auto space = [&](size_t i) { return i < n && is_space((unsigned char) text[i]); };
    auto newline = [&](size_t i) { return i < n && (text[i] == '\n' || text[i] == '\r'); };
    auto other = [&](size_t i) { return i < n && !letter(i) && !digit(i) && !space(i); };
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        if (text[i] == '\'' && i + 1 < n) {
            const char a = (char) (text[i + 1] | 0x20);
            const char b = i + 2 < n ? (char) (text[i + 2] | 0x20) : 0;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) j = i + 3;
            else if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
        }
        if (j == i) {
            if (letter(i) || (!digit(i) && !newline(i) && letter(next(i)))) {
                j = next(i);
                while (letter(j)) j = next(j);
            } else if (digit(i)) {
                for (size_t k = 0; k < max_digits && digit(j); ++k) j = next(j);
            } else if (other(i) || (text[i] == ' ' && other(i + 1))) {
                j = next(i);
                while (other(j)) j = next(j);
                while (newline(j)) ++j;
            } else {
                size_t end = i, after_newline = i;
                while (space(end)) { if (newline(end)) after_newline = end + 1; ++end; }
                if (after_newline > i) j = after_newline;
                else j = (end < n && end - i > 1) ? end - 1 : end;
            }
        }
        chunks.push_back(text.substr(i, j - i));
        i = j;
    }
    return chunks;
}

// The DeepSeek split: digits in threes and CJK runs first, then in what is left
//   punct[A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ␠?[\p{P}\p{S}]+[\r\n]* | spaces
// Above ASCII, the general and CJK punctuation blocks count as punctuation and
// every other character as a letter.
std::vector<std::string> pre_tokenize_deepseek(const std::string& text) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    auto code = [&](size_t i) -> uint32_t {
        const unsigned char c = (unsigned char) text[i];
        const size_t len = utf8_len(c);
        if (len == 1 || i + len > n) return c;
        uint32_t v = c & (0x7Fu >> len);
        for (size_t k = 1; k < len; ++k) v = (v << 6) | ((unsigned char) text[i + k] & 0x3Fu);
        return v;
    };
    auto next = [&](size_t i) { return std::min(n, i + utf8_len((unsigned char) text[i])); };
    auto cjk = [&](size_t i) {
        if (i >= n) return false;
        const uint32_t v = code(i);
        return (v >= 0x4E00 && v <= 0x9FA5) || (v >= 0x3040 && v <= 0x30FF);
    };
    auto digit = [&](size_t i) { return i < n && is_ascii_digit((unsigned char) text[i]); };
    auto space = [&](size_t i) { return i < n && is_space((unsigned char) text[i]); };
    auto newline = [&](size_t i) { return i < n && (text[i] == '\n' || text[i] == '\r'); };
    auto punct = [&](size_t i) {
        if (i >= n) return false;
        const unsigned char c = (unsigned char) text[i];
        if (c < 0x80) return !is_ascii_alpha(c) && !is_ascii_digit(c) && !is_space(c) && c > 0x20;
        const uint32_t v = code(i);
        return v == 0xA1 || v == 0xAB || v == 0xBB || v == 0xBF || (v >= 0x2010 && v <= 0x2BFF) ||
               (v >= 0x3001 && v <= 0x303F) || (v >= 0xFF01 && v <= 0xFF0F) || (v >= 0xFF1A && v <= 0xFF20);
    };
    auto letter = [&](size_t i) { return i < n && !space(i) && !digit(i) && !cjk(i) && !punct(i) && (unsigned char) text[i] > 0x20; };
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        if (digit(i)) {
            while (j < i + 3 && digit(j)) ++j;
        } else if (cjk(i)) {
            while (cjk(j)) j = next(j);
        } else if (punct(i) && (unsigned char) text[i] < 0x80 && i + 1 < n && is_ascii_alpha((unsigned char) text[i + 1])) {
            j = i + 1;
            while (j < n && is_ascii_alpha((unsigned char) text[j])) ++j;
        } else if (letter(i) || (!newline(i) && !punct(i) && letter(next(i)))) {
            j = next(i);
            while (letter(j)) j = next(j);
        } else if (punct(i) || (text[i] == ' ' && punct(i + 1))) {
            j = next(i);
            while (punct(j)) j = next(j);
            while (newline(j)) ++j;
        } else if (space(i)) {
            size_t end = i, after_newline = i;
            while (space(end)) { if (newline(end)) after_newline = end + 1; ++end; }
            if (after_newline > i) j = after_newline;
            else j = (end < n && !digit(end) && !cjk(end) && end - i > 1) ? end - 1 : end;
        } else {
            j = next(i);
        }
        chunks.push_back(text.substr(i, j - i));
        i = j;
    }
    return chunks;
}

// Every digit on its own, the text between digits split as usual.
std::vector<std::string> pre_tokenize_digits(const std::string& text) {
    std::vector<std::string> chunks;
    size_t from = 0;
    auto flush = [&](size_t to) {
        if (to > from) for (std::string& c : pre_tokenize(text.substr(from, to - from))) chunks.push_back(std::move(c));
    };
    for (size_t i = 0; i < text.size(); ++i) {
        if (!is_ascii_digit((unsigned char) text[i])) continue;
        flush(i);
        chunks.push_back(text.substr(i, 1));
        from = i + 1;
    }
    flush(text.size());
    return chunks;
}

}

bool BpeTokenizer::load(const VocabData& vocab) {
    if (vocab.tokens.empty()) return false;
    id_to_piece_ = vocab.tokens;
    piece_to_id_.clear();
    for (size_t i = 0; i < vocab.tokens.size(); ++i) {
        piece_to_id_[vocab.tokens[i]] = (int32_t) i;
    }
    merge_rank_.clear();
    for (size_t i = 0; i < vocab.merges.size(); ++i) {
        merge_rank_[vocab.merges[i]] = (int32_t) i;
    }
    bos_id_ = vocab.bos_id;
    eos_id_ = vocab.eos_id;
    unk_id_ = vocab.unk_id;
    add_bos_default_ = vocab.add_bos;
    raw_ = vocab.tokenizer_tag == "gemma4";
    // digits per chunk of the three-way split; 0: the generic split
    split3_ = vocab.pre_tag == "glm4" || vocab.pre_tag == "glm5" ? 3
            : vocab.pre_tag == "qwen2" || vocab.pre_tag == "qwen35" || vocab.pre_tag == "qwen4" ? 1 : 0;
    deepseek_ = vocab.pre_tag == "deepseek-v3";
    whole_words_ = vocab.pre_tag == "qwen4"; // a word that is a token is not rebuilt from merges
    split_digits_ = vocab.pre_tag == "starcoder" || vocab.pre_tag == "refact" || vocab.pre_tag == "smollm" ||
                    vocab.pre_tag == "codeshell" || vocab.pre_tag == "exaone" || vocab.pre_tag == "command-r";
    if (raw_) add_bos_default_ = true; // the model is trained with it whatever the file declares

    // GGUF token types: 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED. These three
    // types are recognized as atomic BEFORE ordinary pre-tokenization/BPE
    // merging, instead of being split apart like normal text.
    special_tokens_.clear();
    if (vocab.token_type.size() == vocab.tokens.size()) {
        for (size_t i = 0; i < vocab.tokens.size(); ++i) {
            const int32_t tt = vocab.token_type[i];
            if (tt == 2 || tt == 3 || tt == 4) {
                special_tokens_.emplace_back(vocab.tokens[i], (int32_t) i);
            }
        }
        // Longest first: if a special token were ever a prefix of another
        // (doesn't happen in known formats, but it costs nothing to guard
        // against), the longest match must win.
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }
    return true;
}

int32_t BpeTokenizer::token_to_id(const std::string& piece) const {
    for (const auto& st : special_tokens_) {
        if (st.first == piece) return st.second;
    }
    auto it = piece_to_id_.find(piece);
    return it == piece_to_id_.end() ? -1 : it->second;
}

bool BpeTokenizer::piece(int32_t id, std::string& out) const {
    if (id < 0 || (size_t) id >= id_to_piece_.size()) return false;
    // Detokenization: inverse of the byte->"visible" unicode GPT2 map
    // applied in encode(). Without it, the output would literally contain
    // the markers (Ġ instead of space, Ċ instead of newline).
    if (raw_) {
        const std::string& t = id_to_piece_[(size_t) id];
        // byte token "<0xNN>"
        if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
            auto hex = [](char ch) { return ch >= '0' && ch <= '9' ? ch - '0' : (ch | 32) >= 'a' && (ch | 32) <= 'f' ? (ch | 32) - 'a' + 10 : -1; };
            const int hi = hex(t[3]), lo = hex(t[4]);
            if (hi >= 0 && lo >= 0) { out.assign(1, (char) (hi * 16 + lo)); return true; }
        }
        out.clear();
        for (size_t i = 0; i < t.size();) {
            if (i + 2 < t.size() && (unsigned char) t[i] == 0xE2 && (unsigned char) t[i + 1] == 0x96 && (unsigned char) t[i + 2] == 0x81) { out += ' '; i += 3; }
            else out += t[i++];
        }
        return true;
    }
    out = unmap_bytes(id_to_piece_[(size_t) id]);
    return true;
}

std::vector<std::string> BpeTokenizer::bpe_merge(const std::string& chunk_mapped) const {
    std::vector<std::string> symbols;
    for (size_t i = 0; i < chunk_mapped.size();) {
        size_t len = utf8_len((unsigned char) chunk_mapped[i]);
        if (i + len > chunk_mapped.size()) len = 1;
        symbols.push_back(chunk_mapped.substr(i, len));
        i += len;
    }
    if (symbols.empty()) return symbols;

    for (;;) {
        int best_rank = -1;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const std::string key = symbols[i] + " " + symbols[i + 1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && (best_rank < 0 || it->second < best_rank)) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank < 0) break;
        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + (long) best_idx + 1);
    }
    return symbols;
}

namespace {
// Applies the ordinary BPE pipeline (pre-tokenization -> byte map -> merge
// -> lookup) to a stretch of text that does NOT contain special tokens.
void encode_plain(const std::string& text,
                  const std::unordered_map<std::string, int32_t>& piece_to_id,
                  int32_t unk_id,
                  const std::function<std::vector<std::string>(const std::string&)>& bpe_merge_fn,
                  std::vector<int32_t>& out, bool raw, int split3, bool split_digits, bool deepseek, bool whole_words) {
    if (raw) {
        std::string norm;
        for (char ch : text) { if (ch == ' ') norm += "\xE2\x96\x81"; else norm += ch; }
        for (size_t i = 0; i < norm.size();) {
            const bool nl = norm[i] == '\n';
            size_t j = i;
            while (j < norm.size() && (norm[j] == '\n') == nl) ++j;
            const std::string chunk = norm.substr(i, j - i);
            i = j;
            auto whole = piece_to_id.find(chunk);
            if (nl && whole != piece_to_id.end()) { out.push_back(whole->second); continue; }
            for (const std::string& sym : bpe_merge_fn(chunk)) {
                auto it = piece_to_id.find(sym);
                if (it != piece_to_id.end()) { out.push_back(it->second); continue; }
                bool all = true;
                std::vector<int32_t> bytes;
                for (unsigned char b : sym) {
                    char nm[8];
                    std::snprintf(nm, sizeof(nm), "<0x%02X>", b);
                    auto bt = piece_to_id.find(nm);
                    if (bt == piece_to_id.end()) { all = false; break; }
                    bytes.push_back(bt->second);
                }
                if (all) out.insert(out.end(), bytes.begin(), bytes.end());
                else if (unk_id >= 0) out.push_back(unk_id);
            }
        }
        return;
    }
    for (const std::string& chunk : split3 ? pre_tokenize_split3(text, (size_t) split3) : deepseek ? pre_tokenize_deepseek(text) : split_digits ? pre_tokenize_digits(text) : pre_tokenize(text)) {
        const std::string mapped = map_bytes(chunk);
        if (split3 == 3 || whole_words) {
            auto whole = piece_to_id.find(mapped);
            if (whole != piece_to_id.end()) { out.push_back(whole->second); continue; }
        }
        for (const std::string& sym : bpe_merge_fn(mapped)) {
            auto it = piece_to_id.find(sym);
            if (it != piece_to_id.end()) {
                out.push_back(it->second);
            } else if (unk_id >= 0) {
                out.push_back(unk_id);
            }
        }
    }
}
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (!ready()) return out;

    // A model that declares tokenizer.ggml.add_bos_token = false gets NO
    // automatic BOS, whatever the caller asked for: its prompt format
    // already places the opening marker itself, and prepending a second
    // one puts a token the model never saw in that position at the very
    // start of every prompt. add_bos_default_ carries that declaration
    // (read in load(); it defaults to true, so models that say nothing,
    // or say true, behave exactly as before).
    if (add_bos && add_bos_default_ && bos_id_ >= 0) out.push_back(bos_id_);

    auto merge_fn = [this](const std::string& s) { return bpe_merge(s); };

    if (special_tokens_.empty()) {
        encode_plain(text, piece_to_id_, unk_id_, merge_fn, out, raw_, split3_, split_digits_, deepseek_, whole_words_);
        return out;
    }

    // Linear scan: at every position, try the longest special token that
    // matches (special_tokens_ is sorted by decreasing length). Plain text
    // between two special tokens (or before the first / after the last) is
    // accumulated and only run through the ordinary BPE pipeline once the
    // stretch closes — not character by character, otherwise merges
    // between adjacent bytes would be lost.
    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (const auto& st : special_tokens_) {
            const std::string& s = st.first;
            if (!s.empty() && text.compare(pos, s.size(), s) == 0) {
                matched_id = st.second;
                matched_len = s.size();
                break; // sorted by decreasing length: the first one is the longest
            }
        }
        if (matched_id < 0) {
            ++pos;
            continue;
        }
        if (pos > plain_start) {
            encode_plain(text.substr(plain_start, pos - plain_start), piece_to_id_, unk_id_, merge_fn, out, raw_, split3_, split_digits_, deepseek_, whole_words_);
        }
        out.push_back(matched_id);
        pos += matched_len;
        plain_start = pos;
    }
    if (plain_start < text.size()) {
        encode_plain(text.substr(plain_start), piece_to_id_, unk_id_, merge_fn, out, raw_, split3_, split_digits_, deepseek_, whole_words_);
    }
    return out;
}

}
