// ============================================================================
// gemma4-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for mlx-community/gemma-4-31b-it-8bit + Q4_0 DFlash2 + 6-Gram + SoloSpec CLI
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) Native
// SentencePiece BPE Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / Zero-RSS GPU
// Batched Top-K (1 <= K <= 64) + Unified Bayes Tree + Ragged R* c2..c4 Batch.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "spm_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace gemma4;

static constexpr int32_t TOK_EOS             = 1;
static constexpr int32_t TOK_TOOL_CALL_OPEN  = 48;    // <|tool_call>
static constexpr int32_t TOK_TOOL_CALL_CLOSE = 49;    // <tool_call|>
static constexpr int32_t TOK_TOOL_RESP       = 50;    // <|tool_response>
static constexpr int32_t TOK_ESCAPE          = 52;    // <|"|>
static constexpr int32_t TOK_TURN_END        = 106;
static constexpr int32_t TOK_CHANNEL_OPEN    = 100;   // <|channel>
static constexpr int32_t TOK_CHANNEL_CLOSE   = 101;   // <channel|>
static constexpr int32_t TOK_THOUGHT_WORD    = 45518; // "thought"
static constexpr int32_t TOK_NEWLINE         = 107;   // "\n"

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS || t == TOK_TOOL_RESP || t == TOK_TURN_END;
}

static bool dir_exists(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = false;
    bool stream = false;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[gemma4-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[gemma4-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            SpmDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            SpmDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("in_thinking")) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (SpmDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                SpmDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!SpmDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Gemma-4 <|channel>thought\n...<channel|> + <|tool_call>...<tool_call|> Parser
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string args_json;
};

static bool g4_is_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

static bool g4_looks_like_next_key(const std::string& s, size_t after_comma) {
    size_t p = after_comma;
    SpmDetokenizer::skip_ws(s, p);
    if (p >= s.size()) return false;
    if (s.compare(p, 5, "<|\"|>") == 0) {
        size_t end = s.find("<|\"|>", p + 5);
        if (end == std::string::npos) return false;
        p = end + 5;
        SpmDetokenizer::skip_ws(s, p);
        return p < s.size() && s[p] == ':';
    }
    if (s[p] == '"') {
        std::string tmp;
        if (!SpmDetokenizer::parse_json_string(s, p, tmp)) return false;
        SpmDetokenizer::skip_ws(s, p);
        return p < s.size() && s[p] == ':';
    }
    size_t start = p;
    while (p < s.size()) {
        unsigned char c = (unsigned char)s[p];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
            ++p;
        } else {
            break;
        }
    }
    if (p == start) return false;
    SpmDetokenizer::skip_ws(s, p);
    return p < s.size() && s[p] == ':';
}

static std::string g4_parse_value(const std::string& s, size_t& p, bool in_object);

static std::string g4_parse_object(const std::string& s, size_t& p) {
    if (p >= s.size() || s[p] != '{') return "{}";
    ++p;
    std::string out = "{";
    bool first = true;
    while (p < s.size()) {
        SpmDetokenizer::skip_ws(s, p);
        if (p >= s.size()) break;
        if (s[p] == '}') { ++p; break; }
        if (s[p] == ',') { ++p; continue; }
        std::string key;
        if (s.compare(p, 5, "<|\"|>") == 0) {
            p += 5;
            size_t end = s.find("<|\"|>", p);
            if (end == std::string::npos) { key = s.substr(p); p = s.size(); }
            else { key = s.substr(p, end - p); p = end + 5; }
        } else if (s[p] == '"') {
            SpmDetokenizer::parse_json_string(s, p, key);
        } else {
            size_t start = p;
            while (p < s.size() && s[p] != ':' && s[p] != '}' && s[p] != ',') ++p;
            key = s.substr(start, p - start);
            while (!key.empty() && (key.back() == ' ' || key.back() == '\t' || key.back() == '\r' || key.back() == '\n')) key.pop_back();
        }
        SpmDetokenizer::skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') break;
        ++p;
        SpmDetokenizer::skip_ws(s, p);
        std::string val = g4_parse_value(s, p, true);
        if (!first) out.push_back(',');
        first = false;
        out.push_back('"');
        out.append(json_escape(key));
        out.append("\":");
        out.append(val);
        SpmDetokenizer::skip_ws(s, p);
        if (p < s.size() && s[p] == ',') ++p;
    }
    out.push_back('}');
    return out;
}

static std::string g4_parse_array(const std::string& s, size_t& p) {
    if (p >= s.size() || s[p] != '[') return "[]";
    ++p;
    std::string out = "[";
    bool first = true;
    while (p < s.size()) {
        SpmDetokenizer::skip_ws(s, p);
        if (p >= s.size()) break;
        if (s[p] == ']') { ++p; break; }
        if (s[p] == ',') { ++p; continue; }
        std::string val = g4_parse_value(s, p, false);
        if (!first) out.push_back(',');
        first = false;
        out.append(val);
        SpmDetokenizer::skip_ws(s, p);
        if (p < s.size() && s[p] == ',') ++p;
    }
    out.push_back(']');
    return out;
}

static std::string g4_parse_value(const std::string& s, size_t& p, bool in_object) {
    SpmDetokenizer::skip_ws(s, p);
    if (p >= s.size()) return "\"\"";
    if (s.compare(p, 5, "<|\"|>") == 0) {
        p += 5;
        size_t end = s.find("<|\"|>", p);
        std::string raw;
        if (end == std::string::npos) { raw = s.substr(p); p = s.size(); }
        else { raw = s.substr(p, end - p); p = end + 5; }
        return "\"" + json_escape(raw) + "\"";
    }
    if (s[p] == '"') {
        std::string raw;
        if (SpmDetokenizer::parse_json_string(s, p, raw)) {
            return "\"" + json_escape(raw) + "\"";
        }
        return "\"\"";
    }
    if (s[p] == '{') return g4_parse_object(s, p);
    if (s[p] == '[') return g4_parse_array(s, p);

    size_t start = p;
    while (p < s.size()) {
        char c = s[p];
        if (c == '}' || c == ']') break;
        if (c == ',') {
            if (!in_object || g4_looks_like_next_key(s, p + 1)) break;
        }
        ++p;
    }
    std::string raw = s.substr(start, p - start);
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n')) raw.pop_back();
    if (raw == "true" || raw == "false" || raw == "null") return raw;
    if (g4_is_json_number(raw)) return raw;
    return "\"" + json_escape(raw) + "\"";
}

static bool parse_gemma4_single_call(const std::string& raw, ParsedToolCall& out) {
    size_t p = 0;
    SpmDetokenizer::skip_ws(raw, p);
    if (raw.compare(p, 5, "call:") == 0) p += 5;
    if (raw.compare(p, 12, "default_api:") == 0) p += 12;
    size_t lb = raw.find('{', p);
    if (lb == std::string::npos) return false;
    std::string name = raw.substr(p, lb - p);
    while (!name.empty() && (name.back() == ' ' || name.back() == '\t' || name.back() == '\r' || name.back() == '\n')) name.pop_back();
    if (name.empty()) return false;
    size_t q = lb;
    out.name = std::move(name);
    out.args_json = g4_parse_object(raw, q);
    return true;
}

static void extract_fallback_gemma4_calls(std::string& content, std::vector<ParsedToolCall>& out) {
    if (!out.empty() || content.empty()) return;
    size_t pos = 0;
    std::string cleaned;
    bool found_any = false;
    while (pos < content.size()) {
        size_t cp = content.find("call:", pos);
        if (cp == std::string::npos) {
            cleaned.append(content, pos, std::string::npos);
            break;
        }
        size_t p = cp + 5;
        if (content.compare(p, 12, "default_api:") == 0) p += 12;
        size_t name_start = p;
        while (p < content.size()) {
            unsigned char c = (unsigned char)content[p];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == ':') ++p;
            else break;
        }
        if (p == name_start || p >= content.size() || content[p] != '{') {
            cleaned.append(content, pos, (cp + 5) - pos);
            pos = cp + 5;
            continue;
        }
        std::string name = content.substr(name_start, p - name_start);
        size_t q = p;
        std::string args_json = g4_parse_object(content, q);
        cleaned.append(content, pos, cp - pos);
        out.push_back(ParsedToolCall{std::move(name), std::move(args_json)});
        found_any = true;
        pos = q;
    }
    if (found_any) {
        while (!cleaned.empty() && (cleaned.back() == ' ' || cleaned.back() == '\t' || cleaned.back() == '\r' || cleaned.back() == '\n')) cleaned.pop_back();
        content = std::move(cleaned);
    }
}

static std::string format_gemma4_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool is_stream = false) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append("{");
        if (is_stream) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"").append(gen_hex_id("call_", 12))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].args_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct Gemma4ThinkState {
    bool in_think = false;
    bool in_tool_call = false;
    int expect_hdr = 0;
    StreamDetok detok;
    std::string tool_buf;
    std::vector<std::string> completed_tool_calls;

    explicit Gemma4ThinkState(bool starts_in_think) : in_think(starts_in_think) {}

    // Returns {delta_text, is_reasoning, switched_channel_flushed_prev}
    template <typename EmitFn>
    void push_token(int32_t tid, const SpmDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_TOOL_CALL_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) {
                if (in_tool_call) tool_buf.append(tail);
                else emit_fn(tail, in_think);
            }
            detok.clear();
            if (in_tool_call && !tool_buf.empty()) {
                completed_tool_calls.push_back(tool_buf);
            }
            tool_buf.clear();
            in_tool_call = true;
            return;
        }
        if (tid == TOK_TOOL_CALL_CLOSE) {
            if (in_tool_call) {
                tool_buf.append(detok.flush());
                detok.clear();
                if (!tool_buf.empty()) {
                    completed_tool_calls.push_back(tool_buf);
                    tool_buf.clear();
                }
                in_tool_call = false;
            }
            return;
        }
        if (in_tool_call) {
            if (tid == TOK_ESCAPE) {
                tool_buf.append(detok.flush());
                detok.clear();
                tool_buf.append("<|\"|>");
                return;
            }
            std::string d = detok.push_bytes(tbl->bytes_of(tid));
            if (!d.empty()) tool_buf.append(d);
            return;
        }
        if (tid == TOK_CHANNEL_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_think = true;
            expect_hdr = 2;
            return;
        }
        if (tid == TOK_CHANNEL_CLOSE) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_think = false;
            expect_hdr = 0;
            return;
        }
        if (in_think) {
            if (expect_hdr == 2 && tid == TOK_THOUGHT_WORD) {
                expect_hdr = 1;
                return;
            }
            if (expect_hdr >= 1 && tid == TOK_NEWLINE) {
                expect_hdr = 0;
                return;
            }
            expect_hdr = 0;
            std::string d = detok.push_bytes(tbl->bytes_of(tid));
            if (!d.empty()) emit_fn(d, true);
        } else {
            std::string d = detok.push_bytes(tbl->bytes_of(tid));
            if (!d.empty()) emit_fn(d, false);
        }
    }

    template <typename EmitFn>
    void flush_all(EmitFn&& emit_fn) {
        std::string tail = detok.flush();
        detok.clear();
        if (in_tool_call) {
            tool_buf.append(tail);
            if (!tool_buf.empty()) {
                completed_tool_calls.push_back(tool_buf);
                tool_buf.clear();
            }
            in_tool_call = false;
        } else if (!tail.empty()) {
            emit_fn(tail, in_think);
        }
    }
};

// ============================================================================
// Request / Event Queue & Dedicated C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[64] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    bool is_multimodal = false;
    MMPrefillInput mm;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool in_thinking = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_for(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
};

class NativeEngineWorker {
public:
    Gemma4Engine* eng = nullptr;
    uint32_t max_slots = Gemma4Engine::MAX_SLOTS;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};
    std::atomic<bool> stop_flag{false};

    struct TokGuard {
        NativeEngineWorker* w;
        explicit TokGuard(NativeEngineWorker* w_) : w(w_) { w->inflight_tok.fetch_add(1, std::memory_order_relaxed); }
        ~TokGuard() { w->inflight_tok.fetch_sub(1, std::memory_order_release); w->pend_cv.notify_one(); }
    };

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};

    void start(Gemma4Engine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min(slots, (uint32_t)Gemma4Engine::MAX_SLOTS);
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back(i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        auto st = eng->dflash_stats();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        eng->set_slot_busy((int)sid, false);
        active.erase(sid);
        free_slots.push_back(sid);
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> to_admit;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !pending.empty() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Zero-penalty burst coalescing: 0.00 ms on c1 (open_conns<=1 & inflight_tok==0); packs c2..c8 bursts!
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min((uint32_t)free_slots.size(), std::max(oc, 1u));
                if (pending.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 14 : 4);
                    while (!stop_flag.load() && pending.size() < free_slots.size()) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min((uint32_t)free_slots.size(), std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && to_admit.size() < free_slots.size()) {
                    auto req = pending.front();
                    pending.pop_front();
                    if (!req->cancelled.load(std::memory_order_relaxed)) to_admit.push_back(std::move(req));
                }
            }
            if (to_admit.empty()) break;

            // Elastic FA page-pool backpressure: if active slots hold too many pages, defer large requests cleanly
            uint32_t avail_pages = eng->fa_reclaimable_pages();
            uint32_t reserved_pages = 0u;
            std::vector<std::shared_ptr<GenRequest>> deferred;
            std::vector<std::shared_ptr<GenRequest>> bat_reqs;
            std::vector<std::shared_ptr<GenRequest>> single_reqs;
            uint32_t bat_toks = 0u;
            for (auto& req : to_admit) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (plen == 0 || plen >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    req->push_event(done);
                    continue;
                }
                uint32_t need_pg = (plen + Gemma4Engine::FA_PAGE_TOKENS - 1u) / Gemma4Engine::FA_PAGE_TOKENS;
                uint32_t margin = (!active.empty() || reserved_pages > 0u) ? 1u : 0u;
                if (reserved_pages + need_pg + margin > avail_pages) {
                    if (!active.empty() || reserved_pages > 0u) {
                        deferred.push_back(std::move(req));
                        continue;
                    }
                }
                reserved_pages += need_pg;
                if (!req->is_multimodal && plen <= 256u && bat_toks + plen <= Gemma4Engine::PREFILL_CHUNK && !eng->has_prefix_hit(req->prompt_ids)) {
                    bat_reqs.push_back(std::move(req));
                    bat_toks += plen;
                } else {
                    single_reqs.push_back(std::move(req));
                }
            }
            if (!deferred.empty()) {
                std::lock_guard<std::mutex> lk(pend_mu);
                for (auto it = deferred.rbegin(); it != deferred.rend(); ++it) {
                    pending.push_front(std::move(*it));
                }
            }
            if (bat_reqs.empty() && single_reqs.empty()) break;
            if (bat_reqs.size() == 1u) {
                single_reqs.insert(single_reqs.begin(), std::move(bat_reqs[0]));
                bat_reqs.clear();
            }

            if (bat_reqs.size() >= 2u) {
                uint32_t n_bat = (uint32_t)bat_reqs.size();
                int32_t  sids[Gemma4Engine::MAX_SLOTS];
                float    temps[Gemma4Engine::MAX_SLOTS];
                int32_t  top_ks[Gemma4Engine::MAX_SLOTS];
                float    top_ps[Gemma4Engine::MAX_SLOTS];
                uint64_t rngs[Gemma4Engine::MAX_SLOTS];
                int32_t  first_toks[Gemma4Engine::MAX_SLOTS];
                std::vector<const std::vector<int32_t>*> prompts(n_bat);
                std::vector<ActiveSlot> sls(n_bat);

                for (uint32_t i = 0; i < n_bat; ++i) {
                    uint32_t sid = free_slots.front();
                    free_slots.erase(free_slots.begin());
                    eng->set_slot_busy((int)sid, true);
                    auto& req = bat_reqs[i];
                    uint32_t plen = (uint32_t)req->prompt_ids.size();
                    ActiveSlot& sl = sls[i];
                    sl.slot_id = sid;
                    sl.req = req;
                    sl.prompt_tokens = plen;
                    sl.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)plen);
                    sids[i] = (int32_t)sid;
                    prompts[i] = &req->prompt_ids;
                    temps[i] = req->temperature;
                    top_ks[i] = req->top_k;
                    top_ps[i] = req->top_p;
                    rngs[i] = sl.rng;
                }

                eng->prefill_batch_cold(sids, prompts, eng->dflash_enabled(), temps, top_ks, top_ps, rngs, first_toks);

                std::vector<uint32_t> snap_sids;
                for (uint32_t i = 0; i < n_bat; ++i) {
                    ActiveSlot& sl = sls[i];
                    sl.rng = rngs[i];
                    sl.cached_tokens = 0;
                    sl.cur_tok = first_toks[i];
                    bool done_now = false;
                    if (first_toks[i] < 0) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = sl.prompt_tokens;
                        done.finish_length = true;
                        sl.req->push_event(done);
                        done_now = true;
                    } else {
                        done_now = handle_tokens(sl, &first_toks[i], 1);
                        if (sl.prompt_tokens >= 128u && sl.prompt_tokens <= Gemma4Engine::PFX_MAX_CTX) {
                            snap_sids.push_back(sl.slot_id);
                        }
                    }
                    if (done_now) {
                        eng->set_slot_busy((int)sl.slot_id, false);
                        free_slots.push_back(sl.slot_id);
                    } else {
                        active[sl.slot_id] = std::move(sl);
                    }
                }
                for (uint32_t sid : snap_sids) eng->commit_pending_prefix_snapshot((int)sid);
                sync_stats();
            }

            for (auto& req : single_reqs) {
                uint32_t sid = free_slots.front();
                free_slots.erase(free_slots.begin());
                eng->set_slot_busy((int)sid, true);
                uint32_t plen = (uint32_t)req->prompt_ids.size();

                ActiveSlot sl;
                sl.slot_id = sid;
                sl.req = req;
                sl.prompt_tokens = plen;
                sl.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)plen);

                uint32_t cached = 0;
                double pf_ms = 0.0;
                int32_t first_tok = -1;
                if (req->is_multimodal) {
                    req->mm.input_ids = std::move(req->prompt_ids);
                    first_tok = eng->prefill_slot_multimodal(
                        (int)sid, req->mm, eng->dflash_enabled(),
                        req->temperature, req->top_k, req->top_p, sl.rng, &pf_ms
                    );
                    // Free multimodal BF16 payload immediately after prefill to keep RSS minimal!
                    req->mm.mm_embeds_bf16.clear(); req->mm.mm_embeds_bf16.shrink_to_fit();
                    req->mm.mm_positions.clear();   req->mm.mm_positions.shrink_to_fit();
                    req->mm.bidir_spans.clear();    req->mm.bidir_spans.shrink_to_fit();
                    req->mm.input_ids.clear();      req->mm.input_ids.shrink_to_fit();
                    cached = 0;
                } else {
                    first_tok = eng->prefill_slot_cached(
                        (int)sid, req->prompt_ids, eng->dflash_enabled(),
                        req->temperature, req->top_k, req->top_p, sl.rng, &cached, &pf_ms
                    );
                }
                sl.cached_tokens = cached;
                sl.cur_tok = first_tok;

                bool done_now = false;
                if (first_tok < 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = cached;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    done_now = true;
                } else {
                    done_now = handle_tokens(sl, &first_tok, 1);
                    if (!req->is_multimodal && plen >= 128u && plen <= Gemma4Engine::PFX_MAX_CTX) {
                        eng->commit_pending_prefix_snapshot((int)sid);
                    }
                }
                sync_stats();
                if (done_now) {
                    eng->set_slot_busy((int)sid, false);
                    free_slots.push_back(sid);
                } else {
                    active[sid] = std::move(sl);
                }
            }
            if (!deferred.empty()) break;
        }
    }

    int step_c1_slot(ActiveSlot& sl, int rem_tokens, int32_t* out_buf, int* out_cnt) {
        *out_cnt = 0;
        if (rem_tokens <= 0) return 0;
        int slot = (int)sl.slot_id;
        uint32_t slen = eng->seq_len(slot);
        uint32_t room = (slen + 1u < eng->max_ctx()) ? (eng->max_ctx() - slen - 1u) : 0u;
        if (room == 0u || !eng->ensure_fa_pages(slot, slen + 1u)) return -3;

        // 1. Zero-Cost Escalating 6-Gram Prompt-Lookup Hybrid (0.00ms draft on refactors; 100% lossless!)
        if (eng->ngram_enabled() && rem_tokens >= 8 && room >= 66u) {
            std::vector<int32_t> em;
            em.reserve(64);
            int32_t bonus = 0;
            if (eng->ngram_try_step_slot(slot, sl.cur_tok, sl.req->temperature, sl.req->top_k, sl.req->top_p,
                                         sl.rng, (uint32_t)std::min<int>(rem_tokens, 64), em, bonus)) {
                int cnt = std::min<int>((int)em.size(), std::min<int>(rem_tokens, 64));
                for (int i = 0; i < cnt; ++i) out_buf[i] = em[i];
                *out_cnt = cnt;
                sl.cur_tok = bonus;
                return 0;
            }
        }

        // 2. Lossless Unified Bayes-Optimal Linear+Tree DFlash2 + Exact GPU Batched Top-K!
        if (eng->dflash_enabled() && rem_tokens >= 2 && room >= 10u) {
            std::vector<int32_t> em;
            em.reserve(8);
            int32_t bonus = eng->dflash2_step_slot(
                slot, sl.cur_tok, sl.req->temperature, sl.req->top_k, sl.req->top_p, sl.rng, em
            );
            if (bonus < 0 || em.empty()) return -3;
            int cnt = std::min<int>((int)em.size(), rem_tokens);
            for (int i = 0; i < cnt; ++i) out_buf[i] = em[i];
            *out_cnt = cnt;
            sl.cur_tok = bonus;
            return 0;
        }

        // 3. Pure AR fallback (--draft-mode none or near max_ctx)
        int32_t sid = slot, nxt = -1;
        eng->forward_batch_decode(&sid, &sl.cur_tok, 1u, &nxt);
        if (nxt < 0) return -3;
        if (sl.req->temperature > 0.0f) {
            auto dist = Gemma4Engine::build_filtered_dist(
                eng->last_logits(0), Gemma4Config::VOCAB_SIZE,
                sl.req->temperature, sl.req->top_k, sl.req->top_p, nxt
            );
            nxt = Gemma4Engine::sample_dist(dist, sl.rng);
        }
        sl.cur_tok = nxt;
        out_buf[0] = nxt;
        *out_cnt = 1;
        return 0;
    }

    void run() {
        mm_set_qos_interactive();
        int32_t sids[Gemma4Engine::MAX_SLOTS];
        int32_t anchors[Gemma4Engine::MAX_SLOTS];
        float   temps[Gemma4Engine::MAX_SLOTS];
        int32_t top_ks[Gemma4Engine::MAX_SLOTS];
        float   top_ps[Gemma4Engine::MAX_SLOTS];
        uint64_t rngs[Gemma4Engine::MAX_SLOTS];
        int32_t out_batch[Gemma4Engine::MAX_SLOTS * 8];
        int32_t cnts[Gemma4Engine::MAX_SLOTS];

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                int32_t out_buf[64];
                int n_em = 0;
                int rc = step_c1_slot(sl, rem, out_buf, &n_em);
                sync_stats();
                if (rc != 0 || n_em <= 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    release_slot_id(sid);
                } else if (handle_tokens(sl, out_buf, n_em)) {
                    release_slot_id(sid);
                }
            } else {
                uint32_t n_act = 0;
                bool all_df_room = eng->dflash_enabled();
                std::vector<uint32_t> oom_sids;
                for (auto& kv : active) {
                    if (n_act >= max_slots) break;
                    uint32_t sid = kv.first;
                    auto& sl = kv.second;
                    uint32_t slen = eng->seq_len((int)sid);
                    if (slen + 1u >= eng->max_ctx() || !eng->ensure_fa_pages((int)sid, slen + 1u)) {
                        oom_sids.push_back(sid);
                        continue;
                    }
                    if (slen + 10u >= eng->max_ctx() || eng->df_len((int)sid) != slen) all_df_room = false;
                    sids[n_act]    = (int32_t)sid;
                    anchors[n_act] = sl.cur_tok;
                    temps[n_act]   = sl.req->temperature;
                    top_ks[n_act]  = sl.req->top_k;
                    top_ps[n_act]  = sl.req->top_p;
                    rngs[n_act]    = sl.rng;
                    ++n_act;
                }
                for (uint32_t sid : oom_sids) {
                    auto& sl = active[sid];
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    release_slot_id(sid);
                }
                if (n_act == 0u) continue;
                if (n_act == 1u) continue; // Re-enter single-slot fast path on next iteration!
                if (all_df_room) {
                    eng->dflash2_batch_step_k7(sids, anchors, temps, top_ks, top_ps, rngs, n_act, out_batch, cnts);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto& sl = active[sid];
                        sl.rng = rngs[i];
                        int cnt = cnts[i];
                        if (cnt <= 0) {
                            StreamEvent done;
                            done.type = StreamEvent::DONE;
                            done.prompt_tokens = sl.prompt_tokens;
                            done.cached_tokens = sl.cached_tokens;
                            done.gen_tokens = sl.gen_tokens;
                            done.finish_length = true;
                            sl.req->push_event(done);
                            release_slot_id(sid);
                            continue;
                        }
                        sl.cur_tok = out_batch[i * 8u + (uint32_t)(cnt - 1)];
                        if (handle_tokens(sl, out_batch + i * 8u, cnt)) {
                            release_slot_id(sid);
                        }
                    }
                } else {
                    int32_t argmax_ids[Gemma4Engine::MAX_SLOTS] = {};
                    eng->forward_batch_decode(sids, anchors, n_act, argmax_ids);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto& sl = active[sid];
                        int32_t nxt = argmax_ids[i];
                        if (nxt < 0) {
                            StreamEvent done;
                            done.type = StreamEvent::DONE;
                            done.prompt_tokens = sl.prompt_tokens;
                            done.cached_tokens = sl.cached_tokens;
                            done.gen_tokens = sl.gen_tokens;
                            done.finish_length = true;
                            sl.req->push_event(done);
                            release_slot_id(sid);
                            continue;
                        }
                        if (sl.req->temperature > 0.0f) {
                            auto dist = Gemma4Engine::build_filtered_dist(
                                eng->last_logits(i), Gemma4Config::VOCAB_SIZE,
                                sl.req->temperature, sl.req->top_k, sl.req->top_p, nxt
                            );
                            nxt = Gemma4Engine::sample_dist(dist, sl.rng);
                        }
                        sl.cur_tok = nxt;
                        if (handle_tokens(sl, &nxt, 1)) {
                            release_slot_id(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Gemma4Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    SpmDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    mm_sidecar::Client* mm_client = nullptr;
    std::string model_name = "gemma-4-31b-it-metal";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

static constexpr size_t MAX_HTTP_HEADER_BYTES = 256ull * 1024ull;
static constexpr size_t MAX_HTTP_BODY_BYTES   = 256ull * 1024ull * 1024ull; // 256 MiB (262K prompts + 10+ base64 images)

enum class HttpReadStatus { OK, CLOSED, TOO_LARGE, BAD_REQUEST };

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static HttpReadStatus read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > MAX_HTTP_HEADER_BYTES) return HttpReadStatus::TOO_LARGE;
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return HttpReadStatus::CLOSED;
        buf.append(tmp, (size_t)r);
    }
    if (hdr_end > MAX_HTTP_HEADER_BYTES) return HttpReadStatus::TOO_LARGE;
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return HttpReadStatus::BAD_REQUEST;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return HttpReadStatus::BAD_REQUEST;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
                if (content_length > MAX_HTTP_BODY_BYTES) return HttpReadStatus::TOO_LARGE;
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                if (buf.size() > 64u) return HttpReadStatus::BAD_REQUEST;
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return HttpReadStatus::CLOSED;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz > MAX_HTTP_BODY_BYTES || req.body.size() + csz > MAX_HTTP_BODY_BYTES) {
                return HttpReadStatus::TOO_LARGE;
            }
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return HttpReadStatus::CLOSED;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return HttpReadStatus::CLOSED;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        req.body.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return HttpReadStatus::CLOSED;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return HttpReadStatus::OK;
}

static std::string make_health_json(ServerCtx* sc, bool include_status) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 0.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    bool mm_up = sc->mm_client && sc->mm_client->is_running();
    char buf[768];
    if (include_status) {
        snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"gemma4-31b-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"fa_pool_tokens\":%u,\"vision_sidecar_running\":%s,"
            "\"dflash2\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots, sc->eng->max_ctx(), sc->eng->fa_pool_tokens(),
            mm_up ? "true" : "false",
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    } else {
        snprintf(buf, sizeof(buf),
            "{\"engine\":\"gemma4-31b-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"fa_pool_tokens\":%u,\"vision_sidecar_running\":%s,"
            "\"dflash2\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots, sc->eng->max_ctx(), sc->eng->fa_pool_tokens(),
            mm_up ? "true" : "false",
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    }
    return std::string(buf);
}

static bool parse_chat_or_mm(
    ServerCtx* sc, const std::string& body, const char* tok_endpoint, const char* mm_endpoint,
    ParsedPrompt& pp, bool& is_mm, MMPrefillInput& mm_out
) {
    is_mm = false;
    if (sc->mm_client && mm_sidecar::has_multimodal_content(body)) {
        auto mmr = sc->mm_client->encode_raw_request(body, mm_endpoint);
        if (!mmr.ok) {
            pp.ok = false;
            pp.error = mmr.error.empty() ? "multimodal encoder error" : mmr.error;
            return false;
        }
        pp.ids          = std::move(mmr.input_ids);
        pp.in_thinking  = mmr.parsed.in_thinking;
        pp.stream       = mmr.parsed.stream;
        pp.max_tokens   = std::max(1, mmr.parsed.max_tokens);
        pp.temperature  = mmr.parsed.temperature;
        pp.top_p        = mmr.parsed.top_p;
        pp.top_k        = mmr.parsed.top_k;
        pp.req_model    = std::move(mmr.parsed.model);
        pp.stop_strings = std::move(mmr.parsed.stop_strings);
        if (mmr.parsed.has_seed) {
            pp.seed = mmr.parsed.seed;
        } else {
            pp.seed = (pp.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if (mmr.num_mm_tokens > 0u) {
            is_mm = true;
            mm_out.mm_positions      = std::move(mmr.mm_positions);
            mm_out.mm_embeds_bf16    = std::move(mmr.mm_embeds_bf16);
            mm_out.hidden_size       = mmr.hidden_size;
            mm_out.embeds_post_scale = mmr.embeds_post_scale;
            mm_out.bidir_spans.clear();
            mm_out.bidir_spans.reserve(mmr.bidir_spans.size());
            for (const auto& sp : mmr.bidir_spans) {
                mm_out.bidir_spans.emplace_back(sp.start, sp.end);
            }
        }
        pp.ok = !pp.ids.empty();
        if (!pp.ok) pp.error = "empty multimodal prompt";
        return pp.ok;
    }
    pp = sc->tok_client->parse_and_tokenize(body, tok_endpoint);
    return pp.ok;
}

static bool validate_prompt_and_clamp(int fd, ServerCtx* sc, const HttpRequest& req, ParsedPrompt& pp, bool& sent_resp_ok) {
    uint32_t max_ctx = sc->eng->max_ctx();
    if (pp.ids.empty()) {
        sent_resp_ok = send_http_json(fd, 400, "Bad Request",
            "{\"error\":{\"message\":\"Empty prompt after tokenization\",\"type\":\"invalid_request_error\"}}",
            req.keep_alive);
        return false;
    }
    if (pp.ids.size() >= max_ctx) {
        char ebuf[256];
        snprintf(ebuf, sizeof(ebuf),
            "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens)\",\"type\":\"invalid_request_error\"}}",
            pp.ids.size(), max_ctx);
        sent_resp_ok = send_http_json(fd, 400, "Bad Request", std::string(ebuf), req.keep_alive);
        return false;
    }
    int max_avail = (int)(max_ctx - (uint32_t)pp.ids.size());
    if (pp.max_tokens > max_avail) pp.max_tokens = std::max(1, max_avail);
    return true;
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[640];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"gemma4-31b-metal\"},"
        "{\"id\":\"mlx-community/gemma-4-31b-it-8bit\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"gemma4-31b-metal\"}"
        "]}",
        json_escape(sc->model_name).c_str(), now, now);
    return std::string(buf);
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        bool is_mm = false;
        MMPrefillInput mm_in;
        if (!parse_chat_or_mm(sc, req.body, "openai", "/v1/chat/completions", pp, is_mm, mm_in)) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"" + json_escape(pp.error) + "\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
        }
        bool sent_ok = false;
        if (!validate_prompt_and_clamp(fd, sc, req, pp, sent_ok)) return sent_ok;
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->is_multimodal = is_mm;
        if (is_mm) greq->mm = std::move(mm_in);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    Gemma4ThinkState ts(greq->in_thinking);
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 15000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = ts.in_think;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    if (!cur_delta.empty() && is_r != cur_is_reason) flush_delta();
                    cur_is_reason = is_r;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    ts.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string sse_tail;
                ts.flush_all([&](const std::string& tail, bool is_r) {
                    sse_tail.append("data: {\"id\":\"").append(req_id)
                        .append("\",\"object\":\"chat.completion.chunk\",\"created\":").append(std::to_string(created))
                        .append(",\"model\":\"").append(esc_model)
                        .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) { sse_tail.append("\"role\":\"assistant\","); first_delta = false; }
                    sse_tail.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"")
                        .append(json_escape(tail)).append("\"},\"finish_reason\":null}]}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        if (!ts.completed_tool_calls.empty()) {
            std::vector<ParsedToolCall> parsed_calls;
            for (const auto& rc : ts.completed_tool_calls) {
                ParsedToolCall ptc;
                if (parse_gemma4_single_call(rc, ptc)) parsed_calls.push_back(std::move(ptc));
            }
            if (!parsed_calls.empty()) {
                finish_reason = "tool_calls";
                std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + esc_model +
                    "\",\"choices\":[{\"index\":0,\"delta\":{";
                if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
                tc_chunk.append("\"tool_calls\":").append(format_gemma4_tool_calls_json(parsed_calls, true))
                        .append("},\"finish_reason\":null}]}\n\n");
                if (!send_chunk(fd, tc_chunk)) return false;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                ts.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            ts.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::vector<ParsedToolCall> parsed_calls;
    for (const auto& rc : ts.completed_tool_calls) {
        ParsedToolCall ptc;
        if (parse_gemma4_single_call(rc, ptc)) parsed_calls.push_back(std::move(ptc));
    }
    extract_fallback_gemma4_calls(content_acc, parsed_calls);
    if (!parsed_calls.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!parsed_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_gemma4_tool_calls_json(parsed_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"" + json_escape(pp.error) + "\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
        }
        bool sent_ok = false;
        if (!validate_prompt_and_clamp(fd, sc, req, pp, sent_ok)) return sent_ok;
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = false;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 15000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    std::shared_ptr<GenRequest> greq;
    uint32_t init_pt = 0;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        bool is_mm = false;
        MMPrefillInput mm_in;
        if (!parse_chat_or_mm(sc, req.body, "anthropic", "/v1/messages", pp, is_mm, mm_in)) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(pp.error) + "\"}}",
                req.keep_alive);
        }
        bool sent_ok = false;
        if (!validate_prompt_and_clamp(fd, sc, req, pp, sent_ok)) return sent_ok;
        init_pt = (uint32_t)pp.ids.size();
        greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->is_multimodal = is_mm;
        if (is_mm) greq->mm = std::move(mm_in);
        greq->max_tokens = pp.max_tokens;
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        sc->worker->submit(greq);
    }

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    Gemma4ThinkState ts(greq->in_thinking);
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string(init_pt) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 15000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = ts.in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    int bt = is_r ? 0 : 1;
                    if (!cur_delta.empty() && bt != delta_btype) flush_delta();
                    delta_btype = bt;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    ts.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                ts.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            ts.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    struct ConnGuard {
        NativeEngineWorker* w;
        explicit ConnGuard(NativeEngineWorker* w_) : w(w_) { w->open_conns.fetch_add(1, std::memory_order_relaxed); }
        ~ConnGuard() { w->open_conns.fetch_sub(1, std::memory_order_release); w->pend_cv.notify_one(); }
    } cg(sc->worker);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        HttpReadStatus rs = read_http_request(fd, rbuf, req);
        if (rs == HttpReadStatus::TOO_LARGE) {
            send_http_json(fd, 413, "Payload Too Large",
                "{\"error\":{\"message\":\"Request body exceeds 256 MiB limit\",\"type\":\"invalid_request_error\"}}", false);
            break;
        }
        if (rs == HttpReadStatus::BAD_REQUEST) {
            send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"Malformed HTTP request\",\"type\":\"invalid_request_error\"}}", false);
            break;
        }
        if (rs != HttpReadStatus::OK) break;
        bool ok = false;
        if (req.method == "GET" && req.path == "/health") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, true), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/stats") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, false), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir    = getenv("GEMMA4_MODEL_DIR")    ? getenv("GEMMA4_MODEL_DIR")    : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : "");
    std::string dflash_dir   = getenv("GEMMA4_DFLASH_DIR")   ? getenv("GEMMA4_DFLASH_DIR")   : (getenv("DRAFT_DIR") ? getenv("DRAFT_DIR") : "");
    std::string solospec_dir = getenv("GEMMA4_SOLOSPEC_DIR") ? getenv("GEMMA4_SOLOSPEC_DIR") : "";
    std::string draft_mode   = getenv("GEMMA4_DRAFT_MODE")   ? getenv("GEMMA4_DRAFT_MODE")   : "auto";
    std::string model_name   = getenv("GEMMA4_MODEL_NAME")   ? getenv("GEMMA4_MODEL_NAME")   : "gemma-4-31b-it-metal";
    std::string host         = getenv("GEMMA4_HOST")         ? getenv("GEMMA4_HOST")         : (getenv("HOST") ? getenv("HOST") : "0.0.0.0");
    int port                 = getenv("GEMMA4_PORT")         ? atoi(getenv("GEMMA4_PORT"))   : (getenv("PORT") ? atoi(getenv("PORT")) : 8113);
    uint32_t max_ctx         = getenv("GEMMA4_MAX_CTX")      ? (uint32_t)atoi(getenv("GEMMA4_MAX_CTX")) : (getenv("MAX_CTX") ? (uint32_t)atoi(getenv("MAX_CTX")) : 262144u);
    uint32_t def_slots       = 8u;
    {
        char brand[128] = {};
        size_t blen = sizeof(brand) - 1;
        if (::sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 &&
            std::strstr(brand, "Ultra") != nullptr) {
            def_slots = (uint32_t)Gemma4Engine::MAX_SLOTS; // 16 lazy KV slots on M5 Ultra (+0.00 GiB cold RSS!)
        }
    }
    uint32_t slots           = getenv("GEMMA4_SLOTS")        ? (uint32_t)atoi(getenv("GEMMA4_SLOTS"))   : def_slots;
    std::string shader_path;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--dflash-dir" || a == "--draft-dir") dflash_dir = next();
        else if (a == "--solospec-dir") solospec_dir = next();
        else if (a == "--draft-mode") draft_mode = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--shader" || a == "--metallib") shader_path = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    setenv("GEMMA4_DRAFT_MODE", draft_mode.c_str(), 1);
    if (!solospec_dir.empty()) setenv("GEMMA4_SOLOSPEC_DIR", solospec_dir.c_str(), 1);

    if (shader_path.empty()) {
        std::string cand_lib = repo_dir + "/build/gemma4.metallib";
        std::string cand_src = repo_dir + "/metal/kernels_gemma4.metal";
        shader_path = (access(cand_lib.c_str(), R_OK) == 0) ? cand_lib : cand_src;
    }

    std::string eff_df   = (dir_exists(dflash_dir) && (draft_mode != "none")) ? dflash_dir : "";
    std::string eff_solo = dir_exists(solospec_dir) ? solospec_dir : "";

    auto t0 = std::chrono::steady_clock::now();

    // Move 37 R6: 3-Way Parallel Cold-Start (SpmDetokenizer || tokenizer_helper.py || Metal engine weight load)!
    SpmDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::string py_bin = getenv("GEMMA4_PYTHON") ? getenv("GEMMA4_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread detok_thr([&]() { detok_ok.store(detok.load(model_dir + "/tokenizer.json")); });
    std::thread tok_thr([&]() { tok_ok.store(tok_client.start(py_bin, helper_py, model_dir)); });

    Gemma4Engine eng;
    bool eng_ok = eng.init(model_dir, shader_path, eff_df, max_ctx, slots, eff_solo);
    detok_thr.join();
    tok_thr.join();

    if (!eng_ok) {
        fprintf(stderr, "[gemma4-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!detok_ok.load() || !tok_ok.load()) {
        fprintf(stderr, "[gemma4-http] FATAL: tokenizer init failed (detok=%d, helper=%d, model_dir=%s)\n",
                (int)detok_ok.load(), (int)tok_ok.load(), model_dir.c_str());
        tok_client.stop();
        return 1;
    }

    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir = model_dir;
    mm_cfg.family = "gemma4";
    mm_sidecar::Client mm_client(mm_cfg); // Lazy: never spawns until first multimodal request!

    NativeEngineWorker worker;
    worker.start(&eng, slots);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.mm_client = &mm_client;
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[gemma4-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, fa_pool_tok=%u, mode=%s, df=%d, solo=%d, vision=lazy-sidecar)\n",
            host.c_str(), port, ready_s, worker.max_slots, eng.max_ctx(), eng.fa_pool_tokens(), draft_mode.c_str(),
            eng.dflash_enabled() ? 1 : 0, eng.solospec_ready() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    mm_client.stop();
    tok_client.stop();
    return 0;
}
