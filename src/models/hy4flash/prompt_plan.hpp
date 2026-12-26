// src/models/hy4flash/prompt_plan.hpp - sharing one expert ring fill across long-context NVFP4 prompt steps.
#pragma once

#include "basalt/ggml/ggml.h"
#include "models/hy4flash/pack.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::hy4flash::prompt_plan {

// Keep the long-context workaround for the NVFP4 down product, including when multiple steps share the same weights.
constexpr int64_t kLongContext = 262144;
constexpr int kStep = 8192;
constexpr int kPair = 2 * kStep;
constexpr int kWide = 4 * kStep;

constexpr int preferred_rows(int total, int ring_rows) {
    if (total >= kPair + ring_rows) return kWide;
    return total >= kStep + ring_rows ? kPair : kStep;
}

constexpr int launch_rows(int64_t context, int rows) {
    return context > kLongContext ? std::min(kStep, rows) : rows;
}

inline bool grouped_fp4(const Geometry& g, const ExpertLayer& el) {
    return g.n_latent == 1536 && g.n_ff_exp == 1536 && g.n_expert == 512 && g.n_used == 16 &&
           el.present && el.gu_type == GGML_TYPE_NVFP4 && el.d_type == GGML_TYPE_NVFP4;
}

inline bool grouped_pack(const Geometry& g, const std::vector<ExpertLayer>& layers) {
    if (g.n_dense < 0 || g.n_dense >= g.n_layers || (int) layers.size() != g.n_layers) return false;
    for (int l = g.n_dense; l < g.n_layers; ++l)
        if (!grouped_fp4(g, layers[(size_t) l])) return false;
    return true;
}

// A final step below ring_rows may use a different expert path (including CPU experts). Leave it independent.
constexpr int chunk_rows(int capacity, int remaining, int ring_rows, bool shared) {
    const int n = std::min(capacity, remaining);
    const int tail = n % kStep;
    return shared && n > kStep && tail < ring_rows ? n - tail : n;
}

}  // namespace basalt::models::hy4flash::prompt_plan
