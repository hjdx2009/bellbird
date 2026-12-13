// Shared graph-bound QNN context cache identity helper (C++17, zero external dependencies).
// Binds every cached `.qnnctx` to:
//   - model fingerprint (16 bytes)
//   - subgraph ID (e.g. "voxcpm2.locdit.b1")
//   - Hexagon HTP architecture (HAL-authoritative)
//   - ORT API version + QNN HTP runtime library identity
//   - full source ONNX graph bytes (+ external `.onnx.data` bytes if present)
#pragma once

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace voice_qnn {

inline bool file_readable_regular(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(path.c_str(), R_OK) == 0;
}

inline std::string join_path_simple(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

inline std::string hex_fingerprint16(const uint8_t fp[16]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (size_t i = 0; i < 16; ++i) {
        out[2 * i] = kHex[(fp[i] >> 4) & 0x0F];
        out[2 * i + 1] = kHex[fp[i] & 0x0F];
    }
    return out;
}

// Self-contained FIPS 180-4 SHA-256.
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes_ += len;
        size_t off = 0;
        if (buf_len_ > 0 && buf_len_ < 64) {
            const size_t take = std::min(len, static_cast<size_t>(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_, data + off, buf_len_);
        }
    }

    void update_str(const std::string& s) {
        const uint64_t n = static_cast<uint64_t>(s.size());
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((n >> (8 * i)) & 0xFFu);
        update(le, 8);
        if (!s.empty()) {
            update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        }
    }

    bool update_file(const std::string& path) {
        struct stat st {};
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::vector<uint8_t> chunk(1u << 20);  // 1 MiB streaming buffer
        while (true) {
            f.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
            const std::streamsize got = f.gcount();
            if (got > 0) {
                update(chunk.data(), static_cast<size_t>(got));
            }
            if (f.bad()) {
                return false;
            }
            if (f.eof()) {
                break;
            }
            if (!f) {
                return false;
            }
        }
        return true;
    }

    bool update_file_fingerprint(const std::string& path) {
        struct stat st {};
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        const uint64_t sz = static_cast<uint64_t>(st.st_size);
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((sz >> (8 * i)) & 0xFFu);
        update(le, 8);
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint8_t sample[4096];
        f.read(reinterpret_cast<char*>(sample), sizeof(sample));
        if (f.bad()) return false;
        const std::streamsize first_got = f.gcount();
        if (first_got > 0) update(sample, static_cast<size_t>(first_got));
        if (st.st_size > static_cast<off_t>(sizeof(sample))) {
            f.clear();
            f.seekg(st.st_size - static_cast<off_t>(sizeof(sample)), std::ios::beg);
            if (!f) return false;
            f.read(reinterpret_cast<char*>(sample), sizeof(sample));
            if (f.bad()) return false;
            const std::streamsize tail_got = f.gcount();
            if (tail_got != static_cast<std::streamsize>(sizeof(sample))) return false;
            update(sample, static_cast<size_t>(tail_got));
        }
        return true;
    }

    std::string final_hex(size_t hex_chars = 64) {
        const uint64_t total_bits = total_bytes_ * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0u;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        update(be, 8);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 8; ++i) {
            const uint32_t v = state_[i];
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = kHex[(v >> (28 - 4 * j)) & 0xFu];
            }
        }
        if (hex_chars < out.size()) out.resize(hex_chars);
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

inline std::string compute_graph_export_identity(
    const std::string& runtime_dir,
    const uint8_t      model_fp[16],
    const std::string& subgraph_id,
    uint16_t           hexagon_arch,
    uint32_t           ort_api_version,
    const std::string& source_onnx_path
) {
    Sha256 h;
    h.update_str("VOICE_QNN_GRAPH_ID_V3");
    h.update(model_fp, 16);
    h.update_str(subgraph_id);
    h.update_str("v" + std::to_string(static_cast<unsigned>(hexagon_arch)));
    h.update_str("ort_api_" + std::to_string(ort_api_version));
    if (!h.update_file_fingerprint(join_path_simple(runtime_dir, "libQnnHtp.so"))) {
        return std::string();
    }
    if (!h.update_file(source_onnx_path)) {
        return std::string();
    }
    const std::string ext_data = source_onnx_path + ".data";
    if (file_readable_regular(ext_data)) {
        h.update_str("ext_data");
        if (!h.update_file(ext_data)) {
            return std::string();
        }
    }
    return h.final_hex(16);
}

inline std::string build_qnn_cache_filename(
    const uint8_t      model_fp[16],
    const std::string& subgraph_id,
    uint16_t           hexagon_arch,
    const std::string& graph_id16
) {
    char fname[256];
    std::snprintf(fname, sizeof(fname), "%s_%s_v%u_%s_v3.qnnctx",
                  hex_fingerprint16(model_fp).c_str(), subgraph_id.c_str(),
                  static_cast<unsigned>(hexagon_arch), graph_id16.c_str());
    return std::string(fname);
}

inline bool is_safe_manifest_filename(const std::string& name) {
    if (name.empty() || name.size() > 160 || name[0] == '.') return false;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c >= 0x7f) return false;
    }
    return true;
}

inline bool is_lower_hex_of_len(const std::string& s, size_t n) {
    if (s.size() != n) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline std::string sha256_file_hex(const std::string& path) {
    Sha256 h;
    if (!h.update_file(path)) return std::string();
    return h.final_hex(64);
}

// Minimal strict JSON DOM + parser for `accel_bundle_manifest.json` (zero external deps).
struct MiniJson {
    enum class Kind { Null, Bool, Int, String, Object, Array };
    Kind kind = Kind::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    std::string str_val;
    std::map<std::string, MiniJson> obj_val;
    std::vector<MiniJson> arr_val;

    const MiniJson* get(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj_val.find(k);
        return (it == obj_val.end()) ? nullptr : &it->second;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src) : s_(src) {}

    bool parse(MiniJson* out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_value(MiniJson* out, int depth) {
        if (depth > 16 || pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '[') return parse_array(out, depth + 1);
        if (c == '"') {
            out->kind = MiniJson::Kind::String;
            return parse_string(&out->str_val);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out->kind = MiniJson::Kind::Bool;
            out->bool_val = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out->kind = MiniJson::Kind::Bool;
            out->bool_val = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out->kind = MiniJson::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_int(out);
        }
        return false;
    }

    bool parse_string(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out->clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return false;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"': out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/': out->push_back('/'); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    default: return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }

    bool parse_int(MiniJson* out) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            return false;
        }
        try {
            out->int_val = std::stoll(s_.substr(start, pos_ - start));
            out->kind = MiniJson::Kind::Int;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool parse_object(MiniJson* out, int depth) {
        ++pos_;  // '{'
        out->kind = MiniJson::Kind::Object;
        out->obj_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(&key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            skip_ws();
            MiniJson val;
            if (!parse_value(&val, depth)) return false;
            if (out->obj_val.find(key) != out->obj_val.end()) return false;  // reject duplicate keys
            out->obj_val.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool parse_array(MiniJson* out, int depth) {
        ++pos_;  // '['
        out->kind = MiniJson::Kind::Array;
        out->arr_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            MiniJson val;
            if (!parse_value(&val, depth)) return false;
            out->arr_val.push_back(std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }
};

// Verify `accel_bundle_manifest.json` in `bundle_dir` before opening any precompiled `.ctx.onnx`.
// Enforces model_fp, backend_id, target_tag, subgraph_id, and full SHA-256 of every listed file
// (including primary `.ctx.onnx`, optional `.pf16.ctx.onnx`, and `.bin` sidecars).
inline bool verify_precompiled_bundle_manifest(
    const std::string& bundle_dir,
    const uint8_t      model_fp[16],
    const std::string& expected_backend_id,
    const std::string& expected_target_tag,
    const std::string& subgraph_id,
    const std::string& primary_ctx_filename,
    const std::string& optional_pf16_filename,
    std::string*       err_out
) {
    const std::string manifest_path = join_path_simple(bundle_dir, "accel_bundle_manifest.json");
    if (!file_readable_regular(manifest_path)) {
        if (err_out) *err_out = "missing precompiled graph identity manifest: " + manifest_path;
        return false;
    }
    struct stat st {};
    if (::stat(manifest_path.c_str(), &st) != 0 || st.st_size <= 0 || st.st_size > 1024 * 1024) {
        if (err_out) *err_out = "invalid manifest size: " + manifest_path;
        return false;
    }
    std::ifstream f(manifest_path, std::ios::binary);
    if (!f) {
        if (err_out) *err_out = "failed to open manifest: " + manifest_path;
        return false;
    }
    std::string raw(static_cast<size_t>(st.st_size), '\0');
    f.read(&raw[0], st.st_size);
    if (!f || f.gcount() != st.st_size) {
        if (err_out) *err_out = "failed to read manifest: " + manifest_path;
        return false;
    }

    MiniJson root;
    MiniJsonParser parser(raw);
    if (!parser.parse(&root) || root.kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "malformed JSON in accel_bundle_manifest.json";
        return false;
    }

    const MiniJson* sv = root.get("schema_version");
    const MiniJson* bid = root.get("backend_id");
    const MiniJson* ttag = root.get("target_tag");
    const MiniJson* mfp = root.get("model_fp");
    const MiniJson* sgs = root.get("subgraphs");
    if (!sv || sv->kind != MiniJson::Kind::Int || sv->int_val != 1) {
        if (err_out) *err_out = "accel_bundle_manifest.json: unsupported schema_version";
        return false;
    }
    if (!bid || bid->kind != MiniJson::Kind::String || bid->str_val != expected_backend_id) {
        if (err_out) *err_out = "accel_bundle_manifest.json: backend_id mismatch";
        return false;
    }
    if (!ttag || ttag->kind != MiniJson::Kind::String || ttag->str_val != expected_target_tag) {
        if (err_out) *err_out = "accel_bundle_manifest.json: target_tag mismatch";
        return false;
    }
    const std::string expected_fp = hex_fingerprint16(model_fp);
    if (!mfp || mfp->kind != MiniJson::Kind::String || mfp->str_val != expected_fp) {
        if (err_out) *err_out = "accel_bundle_manifest.json: model_fp mismatch (refusing cross-model precompiled graph)";
        return false;
    }
    if (!sgs || sgs->kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing subgraphs object";
        return false;
    }
    const MiniJson* sg_entry = sgs->get(subgraph_id);
    if (!sg_entry || sg_entry->kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: subgraph '" + subgraph_id + "' not registered";
        return false;
    }
    const MiniJson* files = sg_entry->get("files");
    if (!files || files->kind != MiniJson::Kind::Object || files->obj_val.empty()) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing files map for '" + subgraph_id + "'";
        return false;
    }
    if (files->get(primary_ctx_filename) == nullptr) {
        if (err_out) *err_out = "accel_bundle_manifest.json: primary context '" + primary_ctx_filename + "' not listed";
        return false;
    }
    if (!optional_pf16_filename.empty() && files->get(optional_pf16_filename) == nullptr) {
        if (err_out) *err_out = "accel_bundle_manifest.json: sibling pf16 context '" + optional_pf16_filename + "' not listed";
        return false;
    }

    for (const auto& kv : files->obj_val) {
        const std::string& fname = kv.first;
        const MiniJson& digest = kv.second;
        if (!is_safe_manifest_filename(fname) ||
            digest.kind != MiniJson::Kind::String ||
            !is_lower_hex_of_len(digest.str_val, 64)) {
            if (err_out) *err_out = "accel_bundle_manifest.json: invalid file/sha256 entry for '" + fname + "'";
            return false;
        }
        const std::string actual = sha256_file_hex(join_path_simple(bundle_dir, fname));
        if (actual.empty() || actual != digest.str_val) {
            if (err_out) *err_out = "accel_bundle_manifest.json: SHA-256 mismatch for '" + fname + "'";
            return false;
        }
    }
    return true;
}

}  // namespace voice_qnn
