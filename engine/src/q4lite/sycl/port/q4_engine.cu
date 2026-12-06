// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"

#include "q4_glue.hpp"
#include "q4_loop.hpp"
#include "q4_mixers.hpp"
#include "q4_moe.hpp"
#include "q4_stageprof.hpp"
#include "q4_vision.hpp"
#include "ling32_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;


namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), (n ? n : 1) * sizeof(T)), what, err);
}

struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
};

void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx,
                const void* d_act_in, bool act_q8, float* d_gu, void* d_act_mid, float* d_ye, cudaStream_t s) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;
    if (!act_q8 && use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, static_cast<const float*>(d_act_in),
                               0.0f, false, d_gu, d_ye, ms.ctr, m.d_slab_ptrs, s);
    } else if (!act_q8 && grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, static_cast<const float*>(d_act_in), d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act_mid, false, s, m.d_slab_ptrs);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, static_cast<const float*>(d_act_mid), d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act_in, act_q8, d_gu, s, m.d_slab_ptrs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act_mid, act_q8, s, m.d_slab_ptrs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act_mid, act_q8, d_ye, s, m.d_slab_ptrs);
    }
}

}  // namespace

struct Q4Engine::Impl {
    cudaStream_t s = nullptr;
    std::unique_ptr<Mixers> mix;
    strata::kernels::PleTable* ple = nullptr;
    const LoopAdapter* loop = nullptr;

    PleHash hash;
    int32_t ple_ctx[2] = {};
    int32_t ple_ctx_save[2] = {};
    bool after_think = false;
    bool after_think_save = false;
    bool verify_pending = false;
    int pos_save = 0;
    std::vector<int> ids_verify;

    // Device buffers
    int* d_ids = nullptr;
    int* d_top1 = nullptr;
    int* ridx = nullptr;
    int32_t* d_mrope = nullptr;

    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr;
    float *gu = nullptr, *act = nullptr, *ye = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr;
    float *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_hist_save = nullptr, *ple_tmp = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;
    L::Q8Blk *q8_hd = nullptr, *q8_moe = nullptr;

    // Loop buffers (allocated only when loop_passes >= 2)
    float *loop_entry12 = nullptr, *loop_exit = nullptr, *loop_mixed = nullptr;
    float *loop_rmix = nullptr, *loop_rlora = nullptr, *loop_dy = nullptr, *d_loop_omega = nullptr;
    float* loop_omega_pinned = nullptr;

    // Pinned host staging for zero-sync async PLE H2D
    float* ple_pinned = nullptr;
    std::vector<uint32_t> ple_rows;

    MoeScratch moe;
    bool has_ple = false;
    int V = 0;
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init_impl(Impl& I, GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, const LoopAdapter* loop, std::string& err) {
    const Q4Cfg& c = model.cfg;
    L::g_tc_min_n = o.moe_tc_min_n;
    I.V = c.V;
    I.ple = ple;
    I.loop = (o.loop_passes >= 2) ? loop : nullptr;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;

    const size_t M = static_cast<size_t>(o.max_tokens), D = c.D, HD = c.hcD();
    const size_t max_q8_cols = std::max({HD, D, static_cast<size_t>(c.ple_dim)});
    bool ok =
        dalloc(&I.d_ids, M, "ids", err) &&
        dalloc(&I.d_top1, M, "top1", err) &&
        dalloc(&I.h, M * HD, "h", err) &&
        dalloc(&I.hn, M * HD, "hn", err) &&
        dalloc(&I.u, M * HD, "u", err) &&
        dalloc(&I.x, M * D, "x", err) &&
        dalloc(&I.y, M * D, "y", err) &&
        dalloc(&I.t, M * c.hc_rank, "t", err) &&
        dalloc(&I.raw, M * c.hc, "raw", err) &&
        dalloc(&I.xr, M * D, "xr", err) &&
        dalloc(&I.rlog, M * c.n_exp, "rlog", err) &&
        dalloc(&I.rw, M * c.top_k, "rw", err) &&
        dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
        dalloc(&I.sh_g, M * c.I_shared, "sh_g", err) &&
        dalloc(&I.sh_u, M * c.I_shared, "sh_u", err) &&
        dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) &&
        dalloc(&I.sh_y, M * D, "sh_y", err) &&
        dalloc(&I.sg, M, "sg", err) &&
        dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) &&
        dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) &&
        dalloc(&I.ye, M * c.top_k * D, "ye", err) &&
        dalloc(&I.lg, static_cast<size_t>(o.logits_rows) * c.V, "logits", err) &&
        dalloc(&I.xlast, static_cast<size_t>(o.logits_rows) * D, "xlast", err) &&
        dalloc(&I.rot, M * HD, "rot", err) &&
        dalloc(&I.trot, M * c.hc_rank, "trot", err) &&
        dalloc(&I.shr, M * c.I_shared, "shr", err) &&
        dalloc(&I.q8_hd, M * (max_q8_cols / 64), "q8_hd", err) &&
        dalloc(&I.q8_moe, M * c.top_k * (c.I_moe / 64), "q8_moe", err);
    if (!ok) return false;

    I.has_ple = false;
    for (const Layer& l : model.layers) I.has_ple = I.has_ple || l.ple.present;
    if (I.has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        const size_t hist_len = HD * (c.ple_conv_k - 1) * c.ngram;
        ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) &&
             dalloc(&I.ple_embr, M * pe, "ple_embr", err) &&
             dalloc(&I.ple_key, M * HD, "ple_key", err) &&
             dalloc(&I.ple_kn, M * HD, "ple_kn", err) &&
             dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
             dalloc(&I.ple_val, M * D, "ple_val", err) &&
             dalloc(&I.ple_gv, M * HD, "ple_gv", err) &&
             dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
             dalloc(&I.ple_hist, hist_len, "ple_hist", err) &&
             dalloc(&I.ple_hist_save, hist_len, "ple_hist_save", err) &&
             dalloc(&I.ple_tmp, hist_len, "ple_tmp", err) &&
             cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.ple_pinned), M * pe * sizeof(float)), "ple_pinned", err);
        if (!ok) return false;
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }

    if (I.loop) {
        ok = dalloc(&I.loop_entry12, M * HD, "loop_entry12", err) &&
             dalloc(&I.loop_exit, M * HD, "loop_exit", err) &&
             dalloc(&I.loop_mixed, M * HD, "loop_mixed", err) &&
             dalloc(&I.loop_rmix, M * LoopAdapter::kRankMix, "loop_rmix", err) &&
             dalloc(&I.loop_rlora, M * LoopAdapter::kRankLora, "loop_rlora", err) &&
             dalloc(&I.loop_dy, M * D, "loop_dy", err) &&
             dalloc(&I.d_loop_omega, 12 * M, "loop_omega", err) &&
             cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.loop_omega_pinned), 12 * M * sizeof(float)), "loop_omega_pinned", err);
        if (!ok) return false;
    }

    if (!gpu::moe_init(o.device)) { err = "moe_init failed"; return false; }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return false;
    cudaMemset(I.moe.ctr, 0, 32 * sizeof(int));
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return false; }

    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, o, err)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return false;
    }
    return true;
}

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err, const LoopAdapter* loop) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    if (!loop || !loop->loaded()) opt.loop_passes = 0;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    if (!init_impl(*p_, model, opt, ple, loop, err)) return false;
    reset();
    return true;
}

bool Q4Engine::enable_split(GpuModel& model2, int device2, int split, strata::kernels::PleTable* ple, std::string& err) {
    if (!m_ || split < 1 || split >= m_->cfg.n_layers) { err = "enable_split: split out of range"; return false; }
    if (opt.loop_passes >= 2) { err = "enable_split: loop adapter not supported with a layer split"; return false; }
    p2_.reset(new Impl);
    m2_ = &model2;
    dev2_ = device2;
    split_ = split;
    pos2_ = 0;
    EngineOptions o2 = opt;
    o2.device = device2;
    o2.loop_passes = 0;
    if (!cu_ok(cudaSetDevice(device2), "cudaSetDevice", err)) return false;
    if (!init_impl(*p2_, model2, o2, ple, nullptr, err)) return false;
    const size_t HD = static_cast<size_t>(m_->cfg.hcD());
    const size_t hist = HD * static_cast<size_t>(std::max(0, m_->cfg.ple_conv_k - 1)) * static_cast<size_t>(m_->cfg.ngram);
    const size_t cap = std::max(static_cast<size_t>(opt.max_tokens) * HD, hist) + HD;
    if (cudaMallocHost(reinterpret_cast<void**>(&split_stage_), cap * sizeof(float)) != cudaSuccess) {
        err = "split staging alloc failed";
        return false;
    }
    reset();
    return true;
}

bool Q4Engine::enable_tp(GpuModel& model2, int device2, strata::kernels::PleTable* ple, std::string& err) {
    if (!m_ || m2_ || &model2 == m_) { err = "enable_tp: model2 must be a distinct full copy"; return false; }
    if (opt.loop_passes >= 2) { err = "enable_tp: loop adapter not supported with TP"; return false; }
    p2_.reset(new Impl);
    m2_ = &model2;
    dev2_ = device2;
    split_ = -1;
    tp_ = true;
    pos2_ = 0;
    EngineOptions o2 = opt;
    o2.device = device2;
    o2.loop_passes = 0;
    if (!cu_ok(cudaSetDevice(device2), "cudaSetDevice", err)) return false;
    if (!init_impl(*p2_, model2, o2, ple, nullptr, err)) return false;
    const size_t cap = 2ull * static_cast<size_t>(opt.max_tokens) * static_cast<size_t>(m_->cfg.top_k) * static_cast<size_t>(m_->cfg.D);
    if (cudaMallocHost(reinterpret_cast<void**>(&tp_stage_), cap * sizeof(float)) != cudaSuccess) {
        err = "tp staging alloc failed";
        return false;
    }
    reset();
    return true;
}

// Host-staged all-reduce of the per-MoE routed expert slots (N x top_k x D) across the two devices (no P2P).
// The caller drains both streams first, so the measured time is pure PCIe transfer.
bool Q4Engine::tp_allreduce(float* d0, float* d1, size_t nf, cudaStream_t, cudaStream_t, std::string& err) {
    const size_t bytes = nf * sizeof(float);
    float* h0 = tp_stage_;
    float* h1 = tp_stage_ + nf;
    // Host-staged copies on the default queues only (proven pattern, like the layer split).
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    if (!cu_ok(cudaMemcpy(h0, d0, bytes, cudaMemcpyDeviceToHost), "tp D2H0", err)) return false;
    if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
    if (!cu_ok(cudaMemcpy(h1, d1, bytes, cudaMemcpyDeviceToHost), "tp D2H1", err)) return false;
    for (size_t i = 0; i < nf; ++i) h0[i] += h1[i];
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    if (!cu_ok(cudaMemcpy(d0, h0, bytes, cudaMemcpyHostToDevice), "tp H2D0", err)) return false;
    if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
    if (!cu_ok(cudaMemcpy(d1, h0, bytes, cudaMemcpyHostToDevice), "tp H2D1", err)) return false;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    return true;
}

void Q4Engine::destroy() {
    if (p2_) {
        Impl& J = *p2_;
        if (J.mix) { J.mix->destroy(); J.mix.reset(); }
        gpu::grouped_free(J.moe.gw);
        if (J.moe.ctr) { cudaFree(J.moe.ctr); J.moe.ctr = nullptr; }
        float** fp2[] = {&J.h, &J.hn, &J.u, &J.x, &J.y, &J.t, &J.raw, &J.xr, &J.rlog, &J.rw, &J.sh_g, &J.sh_u, &J.sh_a, &J.sh_y, &J.sg,
                         &J.gu, &J.act, &J.ye, &J.ple_emb, &J.ple_key, &J.ple_kn, &J.ple_qn, &J.ple_val, &J.ple_gv, &J.ple_gvn,
                         &J.ple_hist, &J.ple_hist_save, &J.ple_tmp, &J.lg, &J.xlast, &J.rot, &J.trot, &J.shr, &J.ple_embr};
        for (float** q : fp2) if (*q) { cudaFree(*q); *q = nullptr; }
        if (J.q8_hd) { cudaFree(J.q8_hd); J.q8_hd = nullptr; }
        if (J.q8_moe) { cudaFree(J.q8_moe); J.q8_moe = nullptr; }
        if (J.ple_pinned) { cudaFreeHost(J.ple_pinned); J.ple_pinned = nullptr; }
        if (J.d_ids) { cudaFree(J.d_ids); J.d_ids = nullptr; }
        if (J.d_top1) { cudaFree(J.d_top1); J.d_top1 = nullptr; }
        if (J.ridx) { cudaFree(J.ridx); J.ridx = nullptr; }
        if (J.s) { cudaStreamDestroy(J.s); J.s = nullptr; }
        p2_.reset();
        m2_ = nullptr;
    }
    if (split_stage_) { cudaFreeHost(split_stage_); split_stage_ = nullptr; }
    if (tp_stage_) { cudaFreeHost(tp_stage_); tp_stage_ = nullptr; }
    tp_ = false;
    if (!p_) return;
    Impl& I = *p_;
    clear_mrope_table();
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    gpu::grouped_free(I.moe.gw);
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_g, &I.sh_u, &I.sh_a, &I.sh_y, &I.sg,
                    &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val, &I.ple_gv, &I.ple_gvn,
                    &I.ple_hist, &I.ple_hist_save, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr,
                    &I.loop_entry12, &I.loop_exit, &I.loop_mixed, &I.loop_rmix, &I.loop_rlora, &I.loop_dy, &I.d_loop_omega};
    for (float** q : fp) if (*q) { cudaFree(*q); *q = nullptr; }
    if (I.q8_hd) { cudaFree(I.q8_hd); I.q8_hd = nullptr; }
    if (I.q8_moe) { cudaFree(I.q8_moe); I.q8_moe = nullptr; }
    if (I.ple_pinned) { cudaFreeHost(I.ple_pinned); I.ple_pinned = nullptr; }
    if (I.loop_omega_pinned) { cudaFreeHost(I.loop_omega_pinned); I.loop_omega_pinned = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.d_top1) { cudaFree(I.d_top1); I.d_top1 = nullptr; }
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    m_ = nullptr;
}

void Q4Engine::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.verify_pending = false;
    I.after_think = false;
    I.ids_verify.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    cudaSetDevice(opt.device);
    if (I.ple_hist && m_) {
        cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    }
    if (I.mix) I.mix->reset();
    cudaStreamSynchronize(I.s);
    if (p2_) {
        Impl& J = *p2_;
        pos2_ = 0;
        J.verify_pending = false;
        J.after_think = false;
        J.ids_verify.clear();
        J.ple_ctx[0] = J.ple_ctx[1] = m2_ ? m2_->cfg.eos_id : 248044;
        cudaSetDevice(dev2_);
        if (J.ple_hist && m2_) {
            cudaMemsetAsync(J.ple_hist, 0, sizeof(float) * m2_->cfg.hcD() * (m2_->cfg.ple_conv_k - 1) * m2_->cfg.ngram, J.s);
        }
        if (J.mix) J.mix->reset();
        cudaStreamSynchronize(J.s);
        cudaSetDevice(opt.device);
    }
}

bool Q4Engine::set_mrope_table(const int32_t* h_tab_3d, int cells, std::string& err) {
    Impl& I = *p_;
    clear_mrope_table();
    if (!h_tab_3d || cells <= 0) return true;
    if (!dalloc(&I.d_mrope, static_cast<size_t>(cells) * 3, "mrope_table", err)) return false;
    if (!cu_ok(cudaMemcpy(I.d_mrope, h_tab_3d, static_cast<size_t>(cells) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice), "mrope H2D", err)) return false;
    strata::kernels::mrope_table_set(I.d_mrope);
    return true;
}

void Q4Engine::clear_mrope_table() {
    if (!p_) return;
    strata::kernels::mrope_table_set(nullptr);
    if (p_->d_mrope) { cudaFree(p_->d_mrope); p_->d_mrope = nullptr; }
}

void Q4Engine::checkpoint() {
    Impl& I = *p_;
    I.verify_pending = true;
    I.pos_save = pos_;
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    I.after_think_save = I.after_think;
    cudaSetDevice(opt.device);
    if (I.ple_hist && I.ple_hist_save && m_) {
        const size_t bytes = sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram;
        cudaMemcpyAsync(I.ple_hist_save, I.ple_hist, bytes, cudaMemcpyDeviceToDevice, I.s);
    }
    if (I.mix) I.mix->checkpoint();
    if (p2_) {
        Impl& J = *p2_;
        J.verify_pending = true;
        J.pos_save = pos2_;
        J.ple_ctx_save[0] = J.ple_ctx[0];
        J.ple_ctx_save[1] = J.ple_ctx[1];
        J.after_think_save = J.after_think;
        cudaSetDevice(dev2_);
        if (J.ple_hist && J.ple_hist_save && m2_) {
            const size_t bytes = sizeof(float) * m2_->cfg.hcD() * (m2_->cfg.ple_conv_k - 1) * m2_->cfg.ngram;
            cudaMemcpyAsync(J.ple_hist_save, J.ple_hist, bytes, cudaMemcpyDeviceToDevice, J.s);
        }
        if (J.mix) J.mix->checkpoint();
        cudaSetDevice(dev2_);
    }
}

bool Q4Engine::rollback(int n_keep, std::string& err) {
    Impl& I = *p_;
    if (!I.verify_pending) return true;
    if (n_keep < 0 || n_keep > static_cast<int>(I.ids_verify.size())) {
        err = "Q4Engine::rollback: n_keep out of range";
        return false;
    }
    const Q4Cfg& c = m_->cfg;
    cudaSetDevice(opt.device);
    if (I.ple_hist && I.ple_hist_save && I.ple) {
        const size_t bytes = sizeof(float) * c.hcD() * (c.ple_conv_k - 1) * c.ngram;
        cudaMemcpyAsync(I.ple_hist, I.ple_hist_save, bytes, cudaMemcpyDeviceToDevice, I.s);
        if (n_keep > 0) {
            gpu::ple_hist_advance(I.ple_gvn, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);
        }
    }
    I.ple_ctx[0] = I.ple_ctx_save[0];
    I.ple_ctx[1] = I.ple_ctx_save[1];
    I.after_think = I.after_think_save;
    for (int i = 0; i < n_keep; ++i) {
        const int tok = I.ids_verify[static_cast<size_t>(i)];
        I.ple_ctx[0] = I.ple_ctx[1];
        I.ple_ctx[1] = tok;
        if (tok == LoopAdapter::kThinkCloseId) I.after_think = true;
    }
    pos_ = I.pos_save + n_keep;
    I.verify_pending = false;
    if (!I.mix->rollback(I.pos_save, n_keep, err)) return false;
    if (p2_) {
        Impl& J = *p2_;
        cudaSetDevice(dev2_);
        if (J.ple_hist && J.ple_hist_save && J.ple) {
            const size_t bytes = sizeof(float) * m2_->cfg.hcD() * (m2_->cfg.ple_conv_k - 1) * m2_->cfg.ngram;
            cudaMemcpyAsync(J.ple_hist, J.ple_hist_save, bytes, cudaMemcpyDeviceToDevice, J.s);
            if (n_keep > 0) gpu::ple_hist_advance(J.ple_gvn, J.ple_hist, J.ple_tmp, n_keep, m2_->cfg.hcD(), m2_->cfg.ple_conv_k, m2_->cfg.ngram, J.s);
        }
        J.ple_ctx[0] = J.ple_ctx_save[0];
        J.ple_ctx[1] = J.ple_ctx_save[1];
        J.after_think = J.after_think_save;
        for (int i = 0; i < n_keep; ++i) {
            const int tok = J.ids_verify[static_cast<size_t>(i)];
            J.ple_ctx[0] = J.ple_ctx[1];
            J.ple_ctx[1] = tok;
            if (tok == LoopAdapter::kThinkCloseId) J.after_think = true;
        }
        pos2_ = J.pos_save + n_keep;
        J.verify_pending = false;
        if (!J.mix->rollback(J.pos_save, n_keep, err)) return false;
        cudaSetDevice(dev2_);
    }
    return true;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    const size_t HD = m_->cfg.hcD();
    Impl& I = (tp_ || !p2_) ? *p_ : *p2_;
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), I.h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

const float* Q4Engine::device_last_streams() const { return (tp_ || !p2_) ? p_->h : p2_->h; }

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err) {
    return forward_impl(ids, N, nullptr, 0, 0, n_logits, logits, nullptr, err);
}

bool Q4Engine::forward_multimodal(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                                  int n_logits, std::vector<float>* logits, std::string& err) {
    return forward_impl(ids, N, spans, n_spans, chunk_start, n_logits, logits, nullptr, err);
}

bool Q4Engine::forward_top1(const int* ids, int N, std::vector<int>& out_top1, std::string& err) {
    return forward_impl(ids, N, nullptr, 0, 0, N, nullptr, &out_top1, err);
}

bool Q4Engine::forward_impl(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                            int n_logits, std::vector<float>* logits, std::vector<int>* top1_out, std::string& err) {
    Impl& I0 = *p_;
    const Q4Cfg& c = m_->cfg;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }
    if (n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits too large"; return false; }
    if (I0.verify_pending) I0.ids_verify.assign(ids, ids + N);
    if (p2_ && p2_->verify_pending) p2_->ids_verify.assign(ids, ids + N);

    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    const bool use_q8 = opt.act_q8 && (opt.moe_tc_min_n <= 0 || N < opt.moe_tc_min_n);
    cap_.clear();

    auto capture = [&](Impl& I, cudaStream_t s, int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };

    auto run_layer = [&](const GpuModel& m, Impl& I, cudaStream_t s, int pos, int il, int pass, const LoopLoraPair* lora, const float* d_omega, bool tp_pre, bool skip_attn = false) -> bool {
        const Layer& Ly = m.layers[il];
        if (pass == 0 && opt.capture) capture(I, s, il, "h_in", I.h, HD);

        if (!skip_attn && pass == 0 && Ly.ple.present && I.ple) {
            if (use_q8) {
                L::quant_q8(I.ple_emb, I.q8_hd, N, c.ple_dim, true, s);
                gemv_dense(Ly.ple.key, I.q8_hd, true, N, I.ple_key, HD, s);
                gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, s);
                gemv_dense(Ly.ple.value, I.q8_hd, true, N, I.ple_val, D, s);
            } else {
                L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, s);
                gemv_dense(Ly.ple.key, I.ple_embr, false, N, I.ple_key, HD, s);
                gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, s);
                gemv_dense(Ly.ple.value, I.ple_embr, false, N, I.ple_val, D, s);
            }
            gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, s);
            gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, s);
            gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, s);
            gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, s);
            if (opt.capture) capture(I, s, il, "after_ple", I.h, HD);
            sp_mark(N, s, "ple");
        }

        for (int sub = 0; sub < 2; ++sub) {
            if (skip_attn && sub == 0) continue;
            const HcWeights& hw = sub == 0 ? Ly.hc_attn : Ly.hc_mlp;
            const bool fuse_rot = !opt.capture;
            if (fuse_rot) {
                gpu::hc_norm_rot(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, I.rot, I.q8_hd, use_q8, s);
                const void* hn_rot = use_q8 ? static_cast<const void*>(I.q8_hd) : static_cast<const void*>(I.rot);
                gemv_dense(hw.down, hn_rot, use_q8, N, I.t, c.hc_rank, s);
                gemv_dense(hw.inject, hn_rot, use_q8, N, I.raw, c.hc, s);
                gpu::hc_down_act_rot(I.t, N, c.hc_rank, c.hc, I.trot, I.q8_hd, use_q8, s);
                const void* t_rot = use_q8 ? static_cast<const void*>(I.q8_hd) : static_cast<const void*>(I.trot);
                gemv_dense(hw.up, t_rot, use_q8, N, I.u, HD, s);
                gpu::hc_mix_rot(I.u, I.hn, N, c.hc, D, I.x, I.xr, I.q8_hd, use_q8, s);
            } else {
                gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
                if (use_q8) {
                    L::quant_q8(I.hn, I.q8_hd, N, HD, true, s);
                    gemv_dense(hw.down, I.q8_hd, true, N, I.t, c.hc_rank, s);
                    gemv_dense(hw.inject, I.q8_hd, true, N, I.raw, c.hc, s);
                    gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                    L::quant_q8(I.t, I.q8_hd, N, c.hc_rank, true, s);
                    gemv_dense(hw.up, I.q8_hd, true, N, I.u, HD, s);
                } else {
                    L::fwht128(I.hn, I.rot, N, HD, s);
                    gemv_dense(hw.down, I.rot, false, N, I.t, c.hc_rank, s);
                    gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                    L::fwht128(I.t, I.trot, N, c.hc_rank, s);
                    gemv_dense(hw.up, I.trot, false, N, I.u, HD, s);
                    gemv_dense(hw.inject, I.rot, false, N, I.raw, c.hc, s);
                }
                gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
            }
            if (pass == 0 && opt.capture) capture(I, s, il, sub == 0 ? "attn_x" : "mlp_x", I.x, D);
            sp_mark(N, s, "hc_mix");

            if (sub == 0) {
                const void* act_rot = nullptr;
                if (fuse_rot) {
                    act_rot = use_q8 ? static_cast<const void*>(I.q8_hd) : static_cast<const void*>(I.xr);
                } else if (use_q8) {
                    L::quant_q8(I.x, I.q8_hd, N, D, true, s);
                    act_rot = I.q8_hd;
                } else {
                    L::fwht128(I.x, I.xr, N, D, s);
                    act_rot = I.xr;
                }
                const bool okm = Ly.is_full ? I.mix->attn(il, I.x, act_rot, use_q8, N, pos, I.y, s, err, pass)
                                            : I.mix->gdn(il, I.x, act_rot, use_q8, N, pos, I.y, s, err, pass);
                if (!okm) return false;
                sp_mark(N, s, Ly.is_full ? "qsa_out_proj" : "gdn_out_proj");
                if (lora) I.loop->apply_lora_attn(*lora, I.x, d_omega, N, I.y, I.loop_rlora, I.loop_dy, s);
                if (pass == 0 && opt.capture) capture(I, s, il, "mixer_y", I.y, D);
            } else {
                const MoeLayer& e = Ly.moe;
                gpu::gemv2_f32(e.gate, c.n_exp, I.rlog, e.sh_gate_w, 1, I.sg, D, I.x, N, s);
                gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, s);
                sp_mark(N, s, "moe_router");
                if (tp_pre) {
                    // TP: the routed experts are sharded, so a pair whose expert lives on the peer
                    // device is never written; zero the slots so the all-reduce sums them as 0.
                    if (!cu_ok(cudaMemsetAsync(I.ye, 0, static_cast<size_t>(N) * c.top_k * D * sizeof(float), s), "tp ye zero", err)) return false;
                }

                if (use_q8) {
                    if (!fuse_rot) L::quant_q8(I.x, I.q8_hd, N, D, true, s);
                    gemv_dense(e.sh_gate, I.q8_hd, true, N, I.sh_g, c.I_shared, s);
                    gemv_dense(e.sh_up, I.q8_hd, true, N, I.sh_u, c.I_shared, s);
                    gpu::swiglu_f32(I.sh_g, I.sh_u, N * c.I_shared, I.sh_a, s);
                    sp_mark(N, s, "moe_shared_gu");
                    sp_mark(N, s, "moe_experts");
                    moe_routed(m, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.q8_hd, true, I.gu, I.q8_moe, I.ye, s);
                    L::quant_q8(I.sh_a, I.q8_hd, N, c.I_shared, true, s);
                    gemv_dense(e.sh_down, I.q8_hd, true, N, I.sh_y, D, s);
                    sp_mark(N, s, "moe_shared_down");
                } else {
                    if (!fuse_rot) L::fwht128(I.x, I.xr, N, D, s);
                    if (opt.moe_tc_min_n > 0 && N >= opt.moe_tc_min_n) {
                        gemv_dense(e.sh_gate, I.xr, false, N, I.sh_g, c.I_shared, s);
                        gemv_dense(e.sh_up, I.xr, false, N, I.sh_u, c.I_shared, s);
                        gpu::swiglu_f32(I.sh_g, I.sh_u, N * c.I_shared, I.sh_a, s);
                    } else {
                        L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s);
                    }
                    L::fwht128(I.sh_a, I.shr, N, c.I_shared, s);
                    gemv_dense(e.sh_down, I.shr, false, N, I.sh_y, D, s);
                    sp_mark(N, s, "moe_shared");
                    sp_mark(N, s, "moe_experts");
                    moe_routed(m, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.xr, false, I.gu, I.act, I.ye, s);
                }
                if (!tp_pre) {
                    gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, s);
                    sp_mark(N, s, "moe_merge");
                    if (lora) I.loop->apply_lora_mlp(*lora, I.x, d_omega, N, I.y, I.loop_rlora, I.loop_dy, s);
                    if (pass == 0 && opt.capture) {
                    capture(I, s, il, "moe_y", I.y, D);
                    cudaStreamSynchronize(s);
                    std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
                    std::vector<float> rwv(ri.size());
                    cudaMemcpy(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost);
                    cudaMemcpy(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    std::vector<float> rf(ri.begin(), ri.end());
                    cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
                    cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
                    }
                }
            }
            if (sub == 0 || !tp_pre) {
                gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, s);
                sp_mark(N, s, "hc_inject");
                if (pass == 0 && opt.capture) capture(I, s, il, sub == 0 ? "h_attn" : "h_out", I.h, HD);
            }
        }
        return true;
    };

    // TP post: the MoE merge + hc_inject that run_layer(tp_pre=true) deferred (after the all-reduce).
    auto run_layer_post = [&](Impl& I, cudaStream_t s, int il, int pass) -> bool {
        const Q4Cfg& c = m_->cfg;
        const int D = c.D, HD = c.hcD();
        gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, s);
        if (pass == 0 && opt.capture) capture(I, s, il, "moe_y", I.y, D);
        gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, s);
        if (pass == 0 && opt.capture) capture(I, s, il, "h_out", I.h, HD);
        return true;
    };

    auto run_range = [&](const GpuModel& m, Impl& I, int dev, int& pos, int begin, int end, bool do_embed, bool do_head) -> bool {
        if (!cu_ok(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
        cudaStream_t s = I.s;

        if (I.has_ple && I.ple) {
            I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_pinned, err)) {
                err = "PLE gather: " + err;
                return false;
            }
            if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_pinned, static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err))
                return false;
        }

        if (do_embed) {
            if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
            if (!m.embed.p) { err = "embed_tokens is not on the device"; return false; }
            sp_begin(N, s);
            L::embed_s8k(m.embed.p, D, I.d_ids, N, I.x, s);
            L::fwht128(I.x, I.xr, N, D, s);
            if (spans && n_spans > 0) {
                for (size_t si = 0; si < n_spans; ++si) {
                    const Q4VisionSpan& sp = spans[si];
                    const int ov0 = std::max(chunk_start, sp.start_pos);
                    const int ov1 = std::min(chunk_start + N, sp.start_pos + sp.n_tokens);
                    if (ov1 > ov0) {
                        const float* src = sp.embeds.data() + static_cast<size_t>(ov0 - sp.start_pos) * D;
                        float* dst = I.xr + static_cast<size_t>(ov0 - chunk_start) * D;
                        if (!cu_ok(cudaMemcpyAsync(dst, src, static_cast<size_t>(ov1 - ov0) * D * sizeof(float), cudaMemcpyHostToDevice, s), "vision embed H2D", err))
                            return false;
                    }
                }
            }
            gpu::hc_repeat(I.xr, N, c.hc, D, I.h, s);
            sp_mark(N, s, "embed");
            capture(I, s, -1, "embed", I.x, D);
        }

        for (int il = begin; il < end; ++il) {
            if (!run_layer(m, I, s, pos, il, 0, nullptr, nullptr, false)) return false;
        }

        if (do_head) {
            const HcWeights& hw = m.mixer;
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
            if (use_q8) {
                L::quant_q8(I.hn, I.q8_hd, N, HD, true, s);
                gemv_dense(hw.down, I.q8_hd, true, N, I.t, c.hc_rank, s);
                gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                L::quant_q8(I.t, I.q8_hd, N, c.hc_rank, true, s);
                gemv_dense(hw.up, I.q8_hd, true, N, I.u, HD, s);
            } else {
                L::fwht128(I.hn, I.rot, N, HD, s);
                gemv_dense(hw.down, I.rot, false, N, I.t, c.hc_rank, s);
                gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                L::fwht128(I.t, I.trot, N, c.hc_rank, s);
                gemv_dense(hw.up, I.trot, false, N, I.u, HD, s);
            }
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
            capture(I, s, c.n_layers, "mixer_out", I.x, D);
            if (n_logits > 0) {
                const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
                if (use_q8) {
                    L::quant_q8(xl, I.q8_hd, n_logits, D, true, s);
                    gemv_dense(m.head, I.q8_hd, true, n_logits, I.lg, c.V, s);
                } else {
                    L::fwht128(xl, I.xlast, n_logits, D, s);
                    gemv_dense(m.head, I.xlast, false, n_logits, I.lg, c.V, s);
                }
                if (top1_out) {
                    top1_out->resize(static_cast<size_t>(n_logits));
                    gpu::argmax_rows(I.lg, n_logits, c.V, I.d_top1, s);
                    if (!cu_ok(cudaMemcpyAsync(top1_out->data(), I.d_top1, static_cast<size_t>(n_logits) * sizeof(int), cudaMemcpyDeviceToHost, s), "top1 D2H", err))
                        return false;
                }
                if (logits) {
                    logits->resize(static_cast<size_t>(n_logits) * c.V);
                    if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err))
                        return false;
                }
            }
            sp_mark(N, s, "final_mixer");
        }

        if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        sp_mark(N, s, "head_and_top1");
        for (int i = 0; i < N; ++i) {
            I.ple_ctx[0] = I.ple_ctx[1];
            I.ple_ctx[1] = ids[i];
            if (ids[i] == LoopAdapter::kThinkCloseId) I.after_think = true;
        }
        pos += N;
        return true;
    };

    if (tp_ && p2_ && m2_ && !I0.loop) {
        Impl& I1 = *p2_;
        const size_t nf = static_cast<size_t>(N) * static_cast<size_t>(c.top_k) * static_cast<size_t>(D);
        for (int d = 0; d < 2; ++d) {
            Impl& I = d == 0 ? I0 : I1;
            const GpuModel& m = d == 0 ? *m_ : *m2_;
            if (!cu_ok(cudaSetDevice(d == 0 ? opt.device : dev2_), "cudaSetDevice", err)) return false;
            cudaStream_t s = I.s;
            if (I.has_ple && I.ple) {
                I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
                if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_pinned, err)) { err = "PLE gather: " + err; return false; }
                if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_pinned, static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) return false;
            }
            if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
            if (!m.embed.p) { err = "embed_tokens is not on the device"; return false; }
            L::embed_s8k(m.embed.p, D, I.d_ids, N, I.x, s);
            L::fwht128(I.x, I.xr, N, D, s);
            gpu::hc_repeat(I.xr, N, c.hc, D, I.h, s);
        }
        for (int il = 0; il < c.n_layers; ++il) {
            if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
            if (!run_layer(*m_, I0, I0.s, pos_, il, 0, nullptr, nullptr, true)) return false;
            // broadcast I0.h -> I1.h (host-staged) so device 1 runs MoE on identical activations
            {
                if (!cu_ok(cudaStreamSynchronize(I0.s), "tp h sync", err)) return false;
                const auto tb = std::chrono::steady_clock::now();
                const size_t hb = static_cast<size_t>(N) * static_cast<size_t>(HD) * sizeof(float);
                if (!cu_ok(cudaMemcpy(tp_stage_, I0.h, hb, cudaMemcpyDeviceToHost), "tp h D2H", err)) return false;
                if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
                if (!cu_ok(cudaMemcpy(I1.h, tp_stage_, hb, cudaMemcpyHostToDevice), "tp h H2D", err)) return false;
                if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
                tp_hb_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
            }
            if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
            if (!run_layer(*m2_, I1, I1.s, pos2_, il, 0, nullptr, nullptr, true, true)) return false;  // skip_attn
            {
                if (!cu_ok(cudaStreamSynchronize(I0.s), "tp ar sync0", err)) return false;
                if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
                if (!cu_ok(cudaStreamSynchronize(I1.s), "tp ar sync1", err)) return false;
                if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
                const auto ta = std::chrono::steady_clock::now();
                if (!tp_allreduce(I0.ye, I1.ye, nf, I0.s, I1.s, err)) return false;
                tp_ar_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
            }
            if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
            if (!run_layer_post(I0, I0.s, il, 0)) return false;
            if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
            if (!run_layer_post(I1, I1.s, il, 0)) return false;
            if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
        }
        if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
        {
            Impl& I = I0;
            cudaStream_t s = I.s;
            const HcWeights& hw = m_->mixer;
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, s);
            if (use_q8) {
                L::quant_q8(I.hn, I.q8_hd, N, HD, true, s);
                gemv_dense(hw.down, I.q8_hd, true, N, I.t, c.hc_rank, s);
                gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                L::quant_q8(I.t, I.q8_hd, N, c.hc_rank, true, s);
                gemv_dense(hw.up, I.q8_hd, true, N, I.u, HD, s);
            } else {
                L::fwht128(I.hn, I.rot, N, HD, s);
                gemv_dense(hw.down, I.rot, false, N, I.t, c.hc_rank, s);
                gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, s);
                L::fwht128(I.t, I.trot, N, c.hc_rank, s);
                gemv_dense(hw.up, I.trot, false, N, I.u, HD, s);
            }
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, s);
            if (n_logits > 0) {
                const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
                if (use_q8) {
                    L::quant_q8(xl, I.q8_hd, n_logits, D, true, s);
                    gemv_dense(m_->head, I.q8_hd, true, n_logits, I.lg, c.V, s);
                } else {
                    L::fwht128(xl, I.xlast, n_logits, D, s);
                    gemv_dense(m_->head, I.xlast, false, n_logits, I.lg, c.V, s);
                }
                if (top1_out) {
                    top1_out->resize(static_cast<size_t>(n_logits));
                    gpu::argmax_rows(I.lg, n_logits, c.V, I.d_top1, s);
                    if (!cu_ok(cudaMemcpyAsync(top1_out->data(), I.d_top1, static_cast<size_t>(n_logits) * sizeof(int), cudaMemcpyDeviceToHost, s), "top1 D2H", err)) return false;
                }
                if (logits) {
                    logits->resize(static_cast<size_t>(n_logits) * c.V);
                    if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
                }
            }
            if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        }
        if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
        for (int d = 0; d < 2; ++d) {
            Impl& I = d == 0 ? I0 : I1;
            for (int i = 0; i < N; ++i) {
                I.ple_ctx[0] = I.ple_ctx[1];
                I.ple_ctx[1] = ids[i];
                if (ids[i] == LoopAdapter::kThinkCloseId) I.after_think = true;
            }
        }
        pos_ += N;
        pos2_ += N;
        ++tp_n_;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    if (split_ < 0 || !p2_ || !m2_ || I0.loop) {
        if (!run_range(*m_, I0, opt.device, pos_, 0, c.n_layers, true, true)) return false;
    } else {
        Impl& I1 = *p2_;
        if (!run_range(*m_, I0, opt.device, pos_, 0, split_, true, false)) return false;
        I1.ple_ctx[0] = I0.ple_ctx[0];
        I1.ple_ctx[1] = I0.ple_ctx[1];
        I1.after_think = I0.after_think;
        const size_t HDs = static_cast<size_t>(HD);
        const size_t hb_bytes = static_cast<size_t>(N) * HDs * sizeof(float);
        const bool carry_hist = I0.ple_hist && I1.ple_hist && c.ple_conv_k > 1;
        const size_t hist_bytes = HDs * static_cast<size_t>(c.ple_conv_k - 1) * static_cast<size_t>(c.ngram) * sizeof(float);
        if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
        if (!cu_ok(cudaMemcpy(split_stage_, I0.h, hb_bytes, cudaMemcpyDeviceToHost), "split h D2H", err)) return false;
        float* hp = split_stage_ + static_cast<size_t>(N) * HDs;
        if (carry_hist && !cu_ok(cudaMemcpy(hp, I0.ple_hist, hist_bytes, cudaMemcpyDeviceToHost), "split ple_hist D2H", err)) return false;
        if (!cu_ok(cudaSetDevice(dev2_), "cudaSetDevice", err)) return false;
        if (!cu_ok(cudaMemcpy(I1.h, split_stage_, hb_bytes, cudaMemcpyHostToDevice), "split h H2D", err)) return false;
        if (carry_hist && !cu_ok(cudaMemcpy(I1.ple_hist, hp, hist_bytes, cudaMemcpyHostToDevice), "split ple_hist H2D", err)) return false;
        if (!run_range(*m2_, I1, dev2_, pos2_, split_, c.n_layers, false, true)) return false;
    }

    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite
