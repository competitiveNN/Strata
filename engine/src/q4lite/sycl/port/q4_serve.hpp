// src/q4lite/sycl/port/q4_serve.hpp - `strata-q4-lite --serve` for the SYCL port.
//
// Same line protocol as the upstream engine/src/q4lite/q4_serve.hpp, so Strata's
// Python server (terminal/serve/server.py) wraps it with the OpenAI-compatible
// HTTP API unchanged:
//
//   stdout, at start:  INFO engine=... arch=qwen4exp_q4_lite backend=sycl ...
//                      then exactly one   READY <max_context> stop
//   stdin, per request: GEN <max_new> [key=value ...] id,id,...
//   stdout, per request: PP <done> <total> <ms> <tok/s>   (one per prefill chunk)
//                         T <id>                            (one per decoded token)
//                         STAT ...
//                         DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <finish> ...
//   stdin, any time:    STOP (end the request)   QUIT (exit)
//
// The port has no MTP drafter, no picture reader and no Loop adapter: the
// protocol reports spec=off images=0 loop=0 and the sampler is plain
// temperature / top-k / top-p / min-p over the engine's logits.
#pragma once

#include "q4_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {
namespace port_serve {

inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// stdin on its own thread: STOP is seen while a request runs
class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") { state->stop.store(true); continue; }
                const bool quit = line == "QUIT";
                { std::lock_guard<std::mutex> lk(state->mutex); state->lines.push_back(std::move(line)); }
                state->ready.notify_one();
                if (quit) break;
            }
            { std::lock_guard<std::mutex> lk(state->mutex); state->eof = true; }
            state->ready.notify_all();
        }).detach();
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    int loop_passes = 0;
    std::vector<int> ids;
};

// "GEN <max_new> [key=value ...] <ids>"
inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") { err = "expected: GEN <max_new> [key=value ...] <ids>"; return false; }
    r.max_new = std::atoi(w[1].c_str());
    size_t k = 2;
    for (; k < w.size(); ++k) {
        const std::string& t = w[k];
        if (t.find('=') == std::string::npos) break;
        const std::string key = t.substr(0, t.find('='));
        const std::string val = t.substr(t.find('=') + 1);
        if (key == "temperature") r.temperature = std::atof(val.c_str());
        else if (key == "top_p") r.top_p = std::atof(val.c_str());
        else if (key == "top_k") r.top_k = std::atoi(val.c_str());
        else if (key == "min_p") r.min_p = std::atof(val.c_str());
        else if (key == "seed") r.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "penalty_repeat") r.pen_repeat = std::atof(val.c_str());
        else if (key == "penalty_freq") r.pen_freq = std::atof(val.c_str());
        else if (key == "penalty_present") r.pen_present = std::atof(val.c_str());
        else if (key == "penalty_last_n") r.pen_last_n = std::atoi(val.c_str());
        else if (key == "pen_from") r.pen_from = std::atoi(val.c_str());
        else if (key == "loop_passes") r.loop_passes = std::atoi(val.c_str());
    }
    for (; k < w.size(); ++k) {
        const std::string& t = w[k];
        size_t p = 0;
        while (p < t.size()) {
            const size_t c = t.find(',', p);
            const std::string one = t.substr(p, c == std::string::npos ? std::string::npos : c - p);
            if (!one.empty()) r.ids.push_back(std::atoi(one.c_str()));
            if (c == std::string::npos) break;
            p = c + 1;
        }
    }
    return true;
}

// The sampler: greedy at temperature 0, else temperature + top-k + top-p + min-p.
inline int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng) {
    std::vector<int> idx(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) idx[static_cast<size_t>(i)] = i;
    const float temp = q.temperature <= 0.0f ? 0.0f : q.temperature;
    if (temp == 0.0f) return idx[static_cast<size_t>(std::max_element(lg, lg + V) - lg)];
    std::vector<float> scaled(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) scaled[static_cast<size_t>(i)] = lg[i] / temp;
    const int K = q.top_k > 0 && q.top_k < V ? q.top_k : V;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return scaled[static_cast<size_t>(a)] > scaled[static_cast<size_t>(b)]; });
    const float mx = scaled[static_cast<size_t>(idx[0])];
    std::vector<float> p(static_cast<size_t>(K));
    double sum = 0.0;
    for (int i = 0; i < K; ++i) { p[static_cast<size_t>(i)] = std::exp(static_cast<double>(scaled[static_cast<size_t>(idx[static_cast<size_t>(i)])]) - mx); sum += p[static_cast<size_t>(i)]; }
    if (sum <= 0.0) return idx[0];
    for (int i = 0; i < K; ++i) p[static_cast<size_t>(i)] = static_cast<float>(p[static_cast<size_t>(i)] / sum);
    if (q.min_p > 0.0f) {
        const float cut = p[0] * q.min_p;
        double keep = 0.0;
        for (int i = 0; i < K; ++i) { if (p[static_cast<size_t>(i)] < cut) p[static_cast<size_t>(i)] = 0.0f; keep += p[static_cast<size_t>(i)]; }
        if (keep > 0.0) for (int i = 0; i < K; ++i) p[static_cast<size_t>(i)] = static_cast<float>(p[static_cast<size_t>(i)] / keep);
    }
    if (q.top_p > 0.0f && q.top_p < 1.0f) {
        std::vector<int> order(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return p[static_cast<size_t>(a)] > p[static_cast<size_t>(b)]; });
        double cum = 0.0;
        for (int i = 0; i < K; ++i) {
            cum += p[static_cast<size_t>(order[static_cast<size_t>(i)])];
            if (cum >= q.top_p) {
                for (int j = i + 1; j < K; ++j) p[static_cast<size_t>(order[static_cast<size_t>(j)])] = 0.0f;
                break;
            }
        }
        double tot = 0.0;
        for (int i = 0; i < K; ++i) tot += p[static_cast<size_t>(i)];
        if (tot > 0.0) for (int i = 0; i < K; ++i) p[static_cast<size_t>(i)] = static_cast<float>(p[static_cast<size_t>(i)] / tot);
    }
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng);
    double acc = 0.0;
    for (int i = 0; i < K; ++i) { acc += p[static_cast<size_t>(i)]; if (r <= acc) return idx[static_cast<size_t>(i)]; }
    return idx[0];
}

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base, tier = "A";
    int layers = 40, vocab = 248320;
    std::vector<int> eos = {248046, 248044};
};

}  // namespace port_serve

// The serve loop: the engine is initialised and idle. Returns the process exit code.
inline int q4_serve(Q4Engine& E, const port_serve::ServeCfg& cfg) {
    using namespace port_serve;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=sycl model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=0 host_ranks=0 spec=off images=0 loop=0",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str());
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line, err;
    std::vector<int> tok;
    int fed = 0;
    std::vector<float> lg;
    std::vector<int> cnt;
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) { proto("ERR %s", perr.c_str()); continue; }
        in.stop.store(false);
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        bool bad_id = false;
        for (int t : q.ids) bad_id = bad_id || t < 0 || t >= V;
        if (bad_id) { proto("ERR token id out of range (vocab %d)", V); continue; }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        // ---- prefix reuse: the resident state is a prefix of this prompt
        int common = 0;
        { const int m = std::min<int>(static_cast<int>(tok.size()), T0); while (common < m && tok[common] == q.ids[common]) ++common; }
        int start = 0;
        if (fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;
        if (start == 0) { E.reset(); fed = 0; }
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);
        // ---- prefill, in chunks
        const double t0 = now_s();
        int done = start;
        bool cancelled = false;
        lg.clear();
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (done - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }
        // ---- decode
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V)) { finish = "nonfinite"; break; }
            bool finite = true;
            for (int i = 0; i < V; ++i) if (!std::isfinite(lg[static_cast<size_t>(i)])) { finite = false; break; }
            if (!finite) { finish = "nonfinite"; break; }
            const int next = pick(lg.data(), V, q, rng);
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (!E.forward(&next, 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f",
              made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, T0, prompt_ms, decode_ms, finish, start);
    }
    return 0;
}

}  // namespace strata::q4lite
