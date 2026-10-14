// src/kernels/verify_kernels_parity.cpp - the #879 guard's logits scanner against a host replay of its contract:
// every (row, block) word of `flags` is 1 when that slice of the row's n floats holds a NaN or an infinity, else 0.
//
// The guard's whole point is that a poisoned window is caught instead of served: qNaN, sNaN, +Inf and -Inf must all
// set the flag, ordinary values (including -0, subnormals and FLT_MAX) must not, and the write is unconditional so
// a mapped host word needs no clearing between windows.
//
// n is varied across a multiple of kNonfiniteBlocks, a non-multiple (the last block is partial) and a row narrower
// than one block; the rows are varied across 1..kVerifyMaxT. GPU, synthetic, no model.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/verify_kernels.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace k = strata::kernels;

namespace {
sycl::queue &q = dpct::get_in_order_queue();

void ck(dpct::err0 e, const char *w) {
}

// queues_wait_and_throw returns void; DPCT_CHECK_ERROR only covers the err0-returning calls.
void wait_all() {
    dpct::get_current_device().queues_wait_and_throw();
}

// the expected word for (row, block): 1 when any element of flags' slice is not finite.
uint32_t want(const float *logits, int row, int block, int n) {
    const int per_block = (n + k::kNonfiniteBlocks - 1) / k::kNonfiniteBlocks;
    const int lo = block * per_block, hi = (n < lo + per_block) ? n : lo + per_block;
    for (int v = lo; v < hi; ++v) {
        const float x = logits[(size_t) row * n + v];
        if (!(x == x) || x == std::numeric_limits<float>::infinity() ||
            x == -std::numeric_limits<float>::infinity())
            return 1u;
    }
    return 0u;
}
}  // namespace

int main(int argc, char **argv) {
    const bool verbose = argc > 1 && !std::strcmp(argv[1], "--selftest");
    (void) verbose;
    int cases = 0, bad = 0;

    const int NB = k::kNonfiniteBlocks;
    for (int n_rows = 1; n_rows <= k::kVerifyMaxT; ++n_rows) {
        for (int variant = 0; variant < 4; ++variant) {
            const int n = variant == 0 ? 8 * NB          // exactly NB whole blocks
                         : variant == 1 ? 8 * NB + 37    // the last block is partial
                         : variant == 2 ? NB / 2 + 1     // narrower than one block: per_block is 1
                                        : 2 * NB;
            float *d_logits = (float *) sycl::malloc_device((size_t) n_rows * n * 4, q);
            uint32_t *d_flags = (uint32_t *) sycl::malloc_device((size_t) n_rows * NB * 4, q);
            std::vector<float> h((size_t) n_rows * n);
            std::vector<uint32_t> got((size_t) n_rows * NB);

            // every row carries one non-finite value at a position derived from the row and the variant, so the
            // shapes tested are "one bad row, several clean rows" and "every row bad" alike.
            for (int r = 0; r < n_rows; ++r) {
                for (int v = 0; v < n; ++v) {
                    const int p = (r * 131 + v * 17) % 97;
                    h[(size_t) r * n + v] = (float) p - 48.0f;
                    if (p == 96) h[(size_t) r * n + v] = -0.0f;              // -0 must stay clean
                    if (p == 95) h[(size_t) r * n + v] = 1e-40f;            // subnormal must stay clean
                    if (p == 94) h[(size_t) r * n + v] = std::numeric_limits<float>::max();
                }
                const int at = (r * 53 + variant * 29 + 7) % n;
                const float badval = (r % 4 == 0)    ? std::numeric_limits<float>::quiet_NaN()
                                     : (r % 4 == 1)  ? std::numeric_limits<float>::signaling_NaN()
                                     : (r % 4 == 2)  ? std::numeric_limits<float>::infinity()
                                                     : -std::numeric_limits<float>::infinity();
                h[(size_t) r * n + at] = badval;
            }

            // a stale pattern first: the kernel must overwrite every word, clean rows' words included.
            ck(DPCT_CHECK_ERROR(
                   dpct::get_in_order_queue().memset(d_flags, 0xCD, (size_t) n_rows * NB * 4).wait()),
               "stale");
            ck(DPCT_CHECK_ERROR(
                   dpct::get_in_order_queue().memcpy(d_logits, h.data(), h.size() * 4).wait()),
               "up");

            k::logits_nonfinite_rows(d_logits, n_rows, n, d_flags, nullptr);
            wait_all();

            ck(DPCT_CHECK_ERROR(
                   dpct::get_in_order_queue().memcpy(got.data(), d_flags, got.size() * 4).wait()),
               "down");

            bool ok = true;
            for (int r = 0; r < n_rows && ok; ++r)
                for (int b = 0; b < NB; ++b)
                    ok = got[(size_t) r * NB + b] == want(h.data(), r, b, n);
            ++cases;
            if (!ok) {
                std::printf("    *** n_rows=%d n=%d: the flags differ from the host replay ***\n", n_rows, n);
                for (int r = 0; r < n_rows; ++r) {
                    for (int b = 0; b < NB; ++b) {
                        const uint32_t w = want(h.data(), r, b, n);
                        if (got[(size_t) r * NB + b] != w)
                            std::printf("      row %d block %d: got %u want %u\n", r, b,
                                        got[(size_t) r * NB + b], w);
                    }
                }
                ++bad;
            }

            sycl::free(d_logits, q);
            sycl::free(d_flags, q);
        }
    }

    std::printf("logits_nonfinite_rows: %d cases, %d failures\n", cases, bad);
    if (bad) return 1;
    std::printf("logits_nonfinite_rows_parity OK\n");
    return 0;
}
