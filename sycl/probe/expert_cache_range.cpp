// #539: THE EXPERT CACHE'S LAYER RANGE.  A layer split's stage owns a RANGE of the model's layers, and its
// slots must be laid out over THAT range: over the whole model, the first stage reserved half its slots for
// layers it never runs (measured on 2x Intel Arc B580: 3,504 slots, 1,971 reachable) and its quota was
// computed over 48 layers instead of its own 27.
//
// The device part here is a few KiB; what is checked is the LAYOUT: the quota over the range, the layer's
// position in it, a layer outside the range owning nothing, and the range surviving `open()`'s own `close()`.
#include <sycl/sycl.hpp>

#include "strata/core/expert_cache.hpp"
#include "strata/sycl_queue.hpp"

#include <cstdio>
#include <string>
#include <vector>

using strata::core::ExpertCache;
using strata::core::kNotResident;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    auto& q = *strata::q_of(nullptr);
    (void) q;
    const int64_t n_layers = 48, n_expert = 8;

    // 1. The whole model (the default, and what every unsplit caller gets): the R4.2g layout, unchanged.
    {
        ExpertCache cache;
        std::string err;
        if (!cache.open(96, n_layers, n_expert, 256, err)) {
            std::printf("FAIL: open the whole-model cache: %s\n", err.c_str());
            return 1;
        }
        cache.set_per_layer_admission(true);
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            const int64_t want_hi = (l == n_layers - 1) ? 96 : (l + 1) * 2;
            check(lo == l * 2 && hi == want_hi, "the whole model: the layout is the old one");
        }
        check(cache.layer_count() == n_layers, "the whole model: the range is the whole model");
        check(cache.layer_base() == 0, "the whole model: the range starts at layer 0");
        cache.close();
    }

    // 2. A range: the stage's own layers.  The quota is over the range (210 / 21 = 10 a layer), the layers
    // outside it own nothing, and the range survives `open()` (which starts with `close()`).
    {
        ExpertCache cache;
        std::string err;
        cache.set_layer_range(27, 21);
        check(cache.layer_base() == 27 && cache.layer_count() == 21, "the range is what was set");
        if (!cache.open(210, n_layers, n_expert, 256, err)) {
            std::printf("FAIL: open the ranged cache: %s\n", err.c_str());
            return 1;
        }
        check(cache.layer_base() == 27 && cache.layer_count() == 21, "the range survived open()");
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            if (l < 27 || l >= 48) {
                check(lo == 0 && hi == 0, "a layer outside the range owns nothing");
                continue;
            }
            const int64_t rel = l - 27;
            const int64_t want_hi = (rel == 20) ? 210 : (rel + 1) * 10;
            check(lo == rel * 10 && hi == want_hi, "a layer in the range owns its slice of the range");
        }
        // The admission follows the range: a layer of the other stage cannot take a slot.
        cache.set_per_layer_admission(true);
        for (int64_t l = 0; l < 27; ++l)
            check(cache.admit(l, 0) == kNotResident, "a layer outside the range cannot admit");
        for (int64_t l = 27; l < n_layers; ++l) {
            const int64_t lo = (l - 27) * 10;
            for (int64_t e = 0; e < n_expert; ++e) {
                const int32_t slot = cache.admit(l, e);
                if (e < 10)
                    check(slot == (int32_t) (lo + e), "an expert is admitted into its layer's own slice");
                else
                    check(slot == kNotResident, "a layer's quota is its own: no more than the slice");
            }
        }
        cache.close();
    }

    // 3. A sized cache (a native pack's per-layer blobs) over a range: the same layout.  The engine builds
    // the sized arena LAYER-MAJOR - q copies of each layer's blob, the range's layers in order - so a range of
    // 21 layers with 4 slots each is 84 slots and layer 27's four slots are the first four of the arena.
    {
        ExpertCache cache;
        std::string err;
        const int64_t base = 27, count = 21, q = 4;
        std::vector<int64_t> slot_bytes;
        for (int64_t l = base; l < base + count; ++l)
            for (int64_t s = 0; s < q; ++s) slot_bytes.push_back(1024);
        cache.set_layer_range(base, count);
        if (!cache.open_sized(slot_bytes, n_layers, n_expert, err)) {
            std::printf("FAIL: open_sized the ranged cache: %s\n", err.c_str());
            return 1;
        }
        int64_t lo = 0, hi = 0;
        cache.layer_slot_range(base, lo, hi);
        check(lo == 0 && hi == q, "a sized cache: the first layer of the range owns the first slice");
        cache.layer_slot_range(base + count - 1, lo, hi);
        check(lo == q * (count - 1) && hi == q * count, "a sized cache: the last layer of the range owns the rest");
        cache.layer_slot_range(base - 1, lo, hi);
        check(lo == 0 && hi == 0, "a sized cache: a layer outside the range owns nothing");
        // The admission follows the arena: the experts of a layer land in that layer's own slots.
        cache.set_per_layer_admission(true);
        for (int64_t l = base; l < base + count; ++l) {
            for (int64_t e = 0; e < n_expert; ++e) {
                const int32_t slot = cache.admit(l, e);
                if (e < q)
                    check(slot == (int32_t) ((l - base) * q + e), "a sized cache: an expert lands in its layer's slots");
                else
                    check(slot == kNotResident, "a sized cache: a layer's quota is its own");
            }
        }
        cache.close();
    }

    // 4. The range is the OWNER's, not the arena's: a cache that is closed and opened again keeps it.
    {
        ExpertCache cache;
        std::string err;
        cache.set_layer_range(27, 21);
        if (!cache.open(210, n_layers, n_expert, 256, err)) {
            std::printf("FAIL: open for the reopen check: %s\n", err.c_str());
            return 1;
        }
        cache.close();
        if (!cache.open(210, n_layers, n_expert, 256, err)) {
            std::printf("FAIL: reopen: %s\n", err.c_str());
            return 1;
        }
        check(cache.layer_base() == 27 && cache.layer_count() == 21, "the range survives a close and an open");
        cache.close();
    }

    std::printf("expert cache layer range: %d failures\n", failures);
    return failures != 0;
}
