// Save the ranking shared by the serving slots when all requests have drained.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/profile_learning.hpp"
#include "basalt/log.hpp"

namespace basalt::core {

class ProfileWriter {
    using Clock = std::chrono::steady_clock;
    Clock::time_point saved_at_ = Clock::now();
    int64_t saved_lookups_ = 0;

public:
    // The split cards own consecutive slices of the routed layers. The dense prefix has no profile entries.
    template<class Model, class Options>
    void save(const Model& model, const Options& opt, int layers, int experts, bool exiting) {
        const auto& path = opt.expert_profile_save;
        if (path.empty()) return;
        const auto now = Clock::now();
        if (!exiting && !profile_save_due(true, opt.expert_profile_save_min, saved_at_, now)) return;
        int64_t lookups = 0;
        for (int card = 0; card < model.cards(); ++card) {
            const auto& tier = model.shared_tier(card).tier;
            if (!tier) return;
            lookups += tier->lookups() + tier->offloaded();
        }
        if (lookups == saved_lookups_) return;
        saved_at_ = now;
        std::vector<std::pair<int32_t, int32_t>> pairs;
        pairs.reserve((size_t) layers * experts);
        for (int card = 0; card < model.cards(); ++card) model.shared_tier(card).tier->append_profile(pairs);
        std::string err;
        if (pairs.size() != (size_t) layers * experts) {
            log::warn("basalt serve", "the expert profile was not saved: incomplete layer coverage");
        } else if (write_expert_profile(path, opt.paths.front(), layers, experts, pairs, err)) {
            saved_lookups_ = lookups;
            log::info("basalt serve", "expert profile saved to %s (%s)", path.c_str(), exiting ? "exit" : "periodic");
        } else {
            log::warn("basalt serve", "expert profile save failed: %s", err.c_str());
        }
    }
};

}  // namespace basalt::core
