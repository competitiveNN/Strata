// src/core/peer_experts.cpp (SYCL port) - MINIMAL STUB
// The peer tier (--peer-device) is not yet functional on SYCL/Level Zero.
// This stub compiles but returns "not implemented" so the engine can link.
#include "strata/core/peer_experts.hpp"
#include "strata/core/device.hpp"
#include <string>

namespace strata::core {

std::atomic<bool> g_portable{false};

void set_peer_portable(bool) {}
bool peer_portable() { return false; }

PeerExperts::~PeerExperts() { close(); }

void PeerExperts::close() {
    device_ = -1;
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>&,
                       const ExpertCache&, ExpertSource&, int64_t, int64_t,
                       int, int64_t, std::string& err) {
    err = "SYCL PeerExperts not implemented (--peer-device unsupported)";
    return false;
}

bool PeerExperts::launch(int64_t, const float*, const int32_t*, int64_t, int64_t, const int32_t*,
                         std::string& err, float*) {
    err = "SYCL PeerExperts::launch not implemented";
    return false;
}

bool PeerExperts::finish(float*, std::string& err) {
    err = "SYCL PeerExperts::finish not implemented";
    return false;
}

bool PeerExperts::adapt(const float*, const int32_t*, int, std::string& err) {
    err = "SYCL PeerExperts::adapt not implemented";
    return false;
}

void PeerExperts::apply_pending(bool) {}

} // namespace strata::core
