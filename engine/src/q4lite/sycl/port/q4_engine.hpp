// src/q4lite/q4_engine.hpp - the Qwen4-35B-A3B forward pass on the GPU (Mode A: every weight resident).
//
// Supports plain / chunked prefill & decode, speculative verify (checkpoint / rollback + GPU top-1 fast path for MTP),
// Dual-Coda Recurrent Loop Adapter (L12..27 core + L28..39 coda), Vision embedding injection + 3D M-RoPE, and Q8_1 decode.
#pragma once

#include "q4_model.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::kernels { class PleTable; }

namespace strata::q4lite {

class LoopAdapter;
struct Q4VisionSpan;

struct EngineOptions {
    int max_tokens = 256;        // tokens per forward() call
    int max_ctx = 8192;          // KV rows per attention layer
    int logits_rows = 0;         // rows of the logits buffer: 0 = max_tokens
    bool act_q8 = false;         // decode projections on Q8_1 + dp4a activations (N < moe_tc_min_n)
    bool capture = false;        // keep named intermediates on the host (tests): captures()
    int device = 0;
    int moe_tc_min_n = 16;       // routed experts of batches with at least this many tokens: grouped XMX/TC kernels
    int loop_passes = 0;         // >= 2 enables Dual-Coda Loop Adapter passes (2 = 1 extra pass, 3 = 2 extra passes)
};

class Mixers;

class Q4Engine {
public:
    Q4Engine();
    ~Q4Engine();
    Q4Engine(const Q4Engine&) = delete;
    Q4Engine& operator=(const Q4Engine&) = delete;

    bool init(GpuModel& model, const EngineOptions& opt, strata::kernels::PleTable* ple, std::string& err, const LoopAdapter* loop = nullptr);
    void destroy();

    // Enable a 2-GPU layer split: this engine (stage 0, device opt.device) runs layers [0, split);
    // model2 (a full copy on device2) runs [split, n_layers) + head. split in [1, n_layers).
    bool enable_split(GpuModel& model2, int device2, int split, strata::kernels::PleTable* ple, std::string& err);

    // Enable 2-way tensor/expert parallelism: both devices run every layer; each holds half the
    // routed experts and the per-MoE routed output is all-reduced (host-staged, no P2P) each layer.
    bool enable_tp(GpuModel& model2, int device2, strata::kernels::PleTable* ple, std::string& err);

    void reset();
    int pos() const { return pos_; }

    // Standard forward: runs ids[0..N) at positions pos .. pos+N-1; copies last n_logits rows [n_logits][V] to `logits` when non-null.
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err);

    // Multimodal forward: replaces placeholder rows in [chunk_start, chunk_start + N) with Vision embeddings before hc_repeat.
    bool forward_multimodal(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                            int n_logits, std::vector<float>* logits, std::string& err);

    // Fast GPU-argmax forward: runs ids[0..N), computes top-1 token id on GPU for all N positions (`out_top1` [N]), copying only 4*N bytes D2H.
    bool forward_top1(const int* ids, int N, std::vector<int>& out_top1, std::string& err);

    // Speculative verify support (MTP): snapshot before a verify window of N <= 16 tokens, then commit first n_keep tokens.
    void checkpoint();
    bool rollback(int n_keep, std::string& err);

    // Multimodal 3D M-RoPE [cells * 3] table management (nullptr when cleared)
    bool set_mrope_table(const int32_t* h_tab_3d, int cells, std::string& err);
    void clear_mrope_table();

    // Residual streams [rows][hc*D] after layer 39 of the last forward()
    bool last_streams(std::vector<float>& out, int rows, std::string& err);
    const float* device_last_streams() const;
    int last_stream_device() const { return (split_ >= 0 && !tp_) ? dev2_ : opt.device; }

    const std::map<std::string, std::vector<float>>& captures() const { return cap_; }
    EngineOptions opt;
    double last_forward_ms = 0;

    // TP=2 only: accumulated host-staged cross-device traffic time (ms) and forward count.
    void tp_timings(double& ar_ms, double& hb_ms, long& n) const { ar_ms = tp_ar_ms_; hb_ms = tp_hb_ms_; n = tp_n_; }
    void tp_reset_timings() { tp_ar_ms_ = 0; tp_hb_ms_ = 0; tp_n_ = 0; }

private:
    struct Impl;

    bool forward_impl(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                      int n_logits, std::vector<float>* logits, std::vector<int>* top1_out, std::string& err);
    bool init_impl(Impl& I, GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, const LoopAdapter* loop, std::string& err);
    bool tp_allreduce(float* d0, float* d1, size_t nf, cudaStream_t s0, cudaStream_t s1, std::string& err);

    std::unique_ptr<Impl> p_;
    GpuModel* m_ = nullptr;
    int pos_ = 0;
    std::map<std::string, std::vector<float>> cap_;
    friend class Mixers;

    // 2-GPU layer split (pipeline): stage 0 runs layers [0, split_), stage 1 runs [split_, n_layers)+head.
    // split_ < 0 disables it (single device). Both stages hold a full model copy on their own device.
    int split_ = -1;
    int dev2_ = -1;
    std::unique_ptr<Impl> p2_;
    GpuModel* m2_ = nullptr;
    int pos2_ = 0;
    float* split_stage_ = nullptr;  // pinned host staging for the cross-device boundary
    bool tp_ = false;               // 2-way tensor/expert parallel (both devices run every layer)
    float* tp_stage_ = nullptr;     // pinned host staging for the per-MoE all-reduce (2 * N * D floats)
    double tp_ar_ms_ = 0;           // accumulated all-reduce time (host-staged PCIe round trips)
    double tp_hb_ms_ = 0;           // accumulated h-broadcast time
    long tp_n_ = 0;                 // TP forwards counted
};

}  // namespace strata::q4lite
