// src/models/hy4flash/session_moe_prompt.cpp - Session prompt MoE: the fp4 and mmq paths, publishing and waiting for ids, read-ahead, expert groups and rows, and the joiner.
#include "models/hy4flash/session_internal.hpp"
#include "models/hy4flash/prompt_plan.hpp"
#include "models/hy4flash/kernels/resident_plan.hpp"

namespace basalt::models::hy4flash {

// GPU-grouped 2-term W4A8 FP4 routed experts (all NE experts in one launch, zero host sync on router ids).
void Session::moe_prompt_fp4(int l, int tl, int R, const kernels::NativeExpertLayout& lay, const uint8_t* const* ptrs, bool ringed) {
    namespace fp4 = basalt::prefill::fp4;
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    cudaStream_t st = stream_;
    const int slot = tl & 1;
    const double t1 = now_ms();
    cudaEventSynchronize(h_done_[slot]);
    for (int e = 0; e < NE; ++e) h_fp4_blobs_[slot][e] = (unsigned long long) (uintptr_t) ptrs[e];
    if (ringed) cudaStreamWaitEvent(st, ring_copied_[slot], 0);
    cudaMemcpyAsync(fp4_blobs_[slot], h_fp4_blobs_[slot], (size_t) NE * sizeof(unsigned long long), cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[slot], st);

    // All steps consume the same pointer table. Sort and reduce locally, reusing scratch in stream order.
    // The copy worker may recycle the ring slot only after the last down product has finished.
    const int step = prompt_plan::launch_rows(m_.context(), R);
    for (int off = 0; off < R; off += step) {
        const int n = std::min(R - off, step);
        const int64_t np = (int64_t) n * K;
        const size_t out_b = ((size_t) np * std::max(F, L) * 2 + 255) & ~(size_t) 255;
        const size_t a4h_b = (fp4::a4_bytes(np, 2 * F, NE) + 255) & ~(size_t) 255;
        uint16_t* h16 = reinterpret_cast<uint16_t*>(pair_rows_);
        void* a4h = (out_b + a4h_b <= pair_rows_bytes_)
                        ? (reinterpret_cast<uint8_t*>(pair_rows_) + out_b)
                        : reinterpret_cast<uint8_t*>(gu_);
        void* a4x = h_;

        fp4::quantize_tokens(xlat_ + (size_t) off * L, n, L, L, a4x, fp4_gsx_, st, /*two=*/true);
        bk::moe_sort(ids_ + (size_t) off * K, n, K, NE, fp4_sort_scr_, fp4_bounds_, fp4_tok_, fp4_dst_, fp4_exp_, st);
        fp4::plan_blocks(fp4_bounds_, NE, fp4_tile_off_, fp4_blk_off_, st);

        fp4::Product gu;
        gu.blobs = fp4_blobs_[slot];
        gu.blk_off = fp4_blk_off_;
        gu.blocks = fp4::max_blocks(np, NE);
        gu.n = NE;
        gu.w_rows = 2 * F;
        gu.w_cols = L;
        gu.a4 = a4x;
        gu.gs = fp4_gsx_;
        gu.bounds = fp4_bounds_;
        gu.ids = fp4_tok_;
        gu.tokens = n;
        gu.swiglu = true;
        gu.tail_off = (size_t) el.blob_bytes - 16;
        gu.swiglu_limit = g_.clamp_exp[(size_t) l];
        gu.dst_f16 = h16;
        gu.ld_dst = F;
        gu.two = true;
        fp4::run(gu, st);

        fp4::quantize_f16(h16, fp4_bounds_, fp4_tile_off_, NE, a4h, fp4_gsh_, F, F, np, st);

        fp4::Product dn = gu;
        dn.swiglu = false;
        dn.ids = nullptr;
        dn.w_off = lay.down_off;
        dn.w_rows = L;
        dn.w_cols = F;
        dn.a4 = a4h;
        dn.gs = fp4_gsh_;
        dn.tile_off = fp4_tile_off_;
        dn.dst_f16 = h16;
        dn.dst_ids = fp4_dst_;
        dn.ld_dst = L;
        fp4::run(dn, st);

        weighted_sum_tokens_f16(h16, rw_ + (size_t) off * K, n, K, L, lat_out_ + (size_t) off * L, st);
    }
    if (ringed) cudaEventRecord(ring_done_[slot], st);
    const double t2 = now_ms();
    t_issue_ms_ += t2 - t1;
    t_moe_ms_ += t2 - t1;
}

// The routed experts of a prompt chunk, by expert: each used expert's blob is staged on the card (a copy from its slot, its
// pinned RAM or the second card), its rows (the pairs routed to it, with their activations quantised for MMQ) go through the
// gate/up product, the clamped SwiGLU and the down product, and a pair's output row is kept for the weighted sum.
bool Session::moe_prompt(int l, int tl, int R, const kernels::NativeExpertLayout& lay, std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    if (layer_fp4_prompt(l, R)) {
        const bool ringed = ring_ && R >= kRingRows && tier_ && ring_ready(tl, R);
        const int slot = tl & 1;
        const uint8_t* ring_base = ringed ? ring_ + (size_t) slot * (size_t) ring_cap_ * stride_ : nullptr;
        const std::vector<int32_t>& rpos = ring_pos_[slot];
        const int NE = g_.n_expert;
        const uint8_t* ptrs[512];
        bool all_gpu = true;
        for (int e = 0; e < NE; ++e) {
            const uint8_t* p = tier_->locate(tl, e).dev;
            if (!p && ringed && (size_t) e < rpos.size() && rpos[(size_t) e] >= 0)
                p = ring_base + (size_t) rpos[(size_t) e] * stride_;
            if (!p) {
                all_gpu = false;
                break;
            }
            ptrs[e] = p;
        }
        if (all_gpu) {
            moe_prompt_fp4(l, tl, R, lay, ptrs, ringed);
            return true;
        }
    }
    if (m_.context() > prompt_plan::kLongContext && R > prompt_plan::kStep) {
        err = "the long-context NVFP4 prompt requires a complete expert ring";
        return false;
    }
    if (!mmq::fits(el.gu_type, 2 * F) || !mmq::fits(el.d_type, L)) {
        err = "the prompt MMQ path does not cover this layer's expert formats";
        return false;
    }
    if (loaded_.insert({el.gu_type + 100 * card_, 2 * F}).second) mmq::load(el.gu_type, 2 * F);
    if (loaded_.insert({el.d_type + 100 * card_, L}).second) mmq::load(el.d_type, L);
    cudaStream_t st = stream_;
    const size_t n_pairs = (size_t) R * K;
    const double t0 = now_ms();
    if (hid_pin_) {
        cudaEventSynchronize(ids_done_);
    } else {
        hid_.resize(n_pairs);
        cudaStreamSynchronize(st);
        sc_->stage_at = 0;   // the stream has drained: what was staged is read
        basalt::core::device_copy(hid_.data(), ids_, n_pairs * 4, cudaMemcpyDeviceToHost);
    }
    const int32_t* const hids = hid_pin_ ? hid_pin_ : hid_.data();
    const double t1 = now_ms();
    t_pre_ms_ += t1 - t0;
    const int NE = g_.n_expert;
    by_off_.assign((size_t) NE + 1, 0);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = hids[p];
        if (e < 0 || e >= NE) {
            err = "the router returned expert " + std::to_string(e);
            return false;
        }
        ++by_off_[(size_t) e + 1];
    }
    for (int e = 0; e < NE; ++e) by_off_[(size_t) e + 1] += by_off_[(size_t) e];
    by_cur_ = by_off_;
    by_pairs_.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) by_pairs_[(size_t) by_cur_[(size_t) hids[p]]++] = (int32_t) p;
    auto by_count = [&](int e) -> int64_t { return (int64_t) (by_off_[(size_t) e + 1] - by_off_[(size_t) e]); };
    bool ringed = ring_ && R >= kRingRows && tier_ && ring_ready(tl, R);
    // the second card's experts: in a ringed chunk the ones planned with the ring copy (their staging may have started), else
    // the ones its link prices lower for this routing
    prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
    std::vector<uint8_t> away;
    if (share && ringed && (size_t) tl < away_.size()) away = away_[(size_t) tl];
    else if (share) away = plan_away(tl, by_off_);
    std::vector<int> used, peer;
    used.reserve((size_t) NE);
    peer.reserve((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        const bool any = by_count(e) > 0;
        if (!away.empty() && away[(size_t) e]) {
            if (ringed || any) peer.push_back(e);
        } else if (any) {
            used.push_back(e);
        }
    }
    const double t2 = now_ms();
    t_build_ms_ += t2 - t1;
    const int buf = tl & 1;
    const bool pinned_host = h_tok_[buf] && h_bnd_[buf] && h_map_[buf] && h_w_gu_[buf] && h_w_dn_[buf];
    if (pinned_host) cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = pinned_host ? h_map_[buf] : (map_h_.resize(n_pairs), map_h_.data());
    size_t bnd_off = 0, ptr_off = 0;
    int64_t pos = 0;
    // a short chunk: the CPU takes RAM experts with few rows (DeepSeek's prefill_ffn rule), their rows after the second card's
    CpuShare cpu;
    if (!ringed && !plan_cpu(tl, R, by_off_, by_pairs_, used, cpu, err)) return false;
    if (!cpu.jobs.empty()) {
        int64_t at = 0;
        for (int e : used) at += by_count(e);
        for (int e : peer) at += by_count(e);
        cpu.at = at;
        for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
        n_cpu_rows_ += (int64_t) cpu.pair.size();
    }
    bool peer_running = false;
    struct PeerGuard {
        prefill::PeerShare* share;
        bool& running;
        cudaStream_t st;
        ~PeerGuard() {
            if (running && share) {
                std::string ignore;
                share->join(st, ignore);
                running = false;
            }
        }
    } peer_guard{share, peer_running, st};
    if (!peer.empty()) {   // its rows after the main card's
        int64_t at = 0;
        for (int e : used) at += by_count(e);
        std::vector<std::vector<int32_t>> tok(peer.size());
        std::vector<prefill::PeerShare::Expert> ex;
        ex.reserve(peer.size());
        int64_t end = at;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
            tok[i].reserve((size_t) (i1 - i0));
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = by_pairs_[(size_t) idx];
                tok[i].push_back(p / K);
                map_h[(size_t) p] = (int32_t) end++;
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            x1.tok = tok[i].data();
            x1.n = (int) tok[i].size();
            ex.push_back(x1);
        }
        if (!share->run(share_layer(tl), xlat_, R, ex, pair_rows_ + (size_t) at * L, st, err)) return false;
        peer_running = true;
        n_peer_rows_ += end - at;
    }
    if (ringed && tl + 1 < tier_n_c_ && ring_layer_[(tl + 1) & 1] == tl + 1) stage_away(tl + 1);
    auto launch = [&](Stage& B, const uint8_t* blobs, const void* const* w_gu, const void* const* w_dn, int nb, int64_t rows,
                      int64_t max_rows, const int32_t* tok_h, const int32_t* bnd_h) {
        if (pinned_host) {
            cudaMemcpyAsync(B.tok, tok_h, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(B.bounds, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        } else {
            put_i32(B.tok, tok_h, (size_t) rows);
            put_i32(B.bounds, bnd_h, (size_t) (nb + 1));
        }
        if (xq_lat_) mmq::gather_q8(xq_lat_, R, B.tok, xq1_, rows, L, st);
        else mmq::quantize(xlat_, B.tok, xq1_, el.gu_type, L, L, rows, st);
        mmq::Product p;
        p.w = w_gu ? nullptr : blobs;
        p.w_ptrs = w_gu;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) F;
        p.w_cols = L;
        p.expert_bytes = stride_;
        p.n = nb;
        p.xq = xq1_;
        p.bounds = B.bounds;
        p.ids = pair_ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        mmq_->run(p, st);
        // an NVFP4 blob's per-expert scales (its last 16 bytes), which the MMQ products leave out
        mmq::ClampedTails tails;
        if (el.gu_type == kTypeNvfp4) {
            tails.ptrs = (const uint8_t* const*) w_gu;
            tails.blobs = w_gu ? nullptr : blobs;
            tails.stride = stride_;
            tails.tail_off = (size_t) el.blob_bytes - 16;
            tails.bounds = B.bounds;
            tails.n = nb;
        }
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, g_.clamp_exp[(size_t) l], st,
                                     el.gu_type == kTypeNvfp4 ? &tails : nullptr, /*exact_exp=*/true);
        mmq::Product d;
        d.w = w_dn ? nullptr : (blobs + lay.down_off);
        d.w_ptrs = w_dn;
        d.type = el.d_type;
        d.w_rows = L;
        d.w_cols = F;
        d.expert_bytes = stride_;
        d.n = nb;
        d.xq = xq2_;
        d.bounds = B.bounds;
        d.ids = pair_ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = pair_rows_;
        d.ld_dst = L;
        mmq_->run(d, st);
        cudaEventRecord(B.done, st);
        pos += rows;
    };
    if (ringed) {
        const int slot = tl & 1;
        cudaStreamWaitEvent(st, ring_copied_[slot], 0);
        const uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        const std::vector<int32_t>& rpos = ring_pos_[slot];
        std::vector<int> in_ring, rest;
        in_ring.reserve(used.size());
        for (int e : used) {
            if ((size_t) e < rpos.size() && rpos[(size_t) e] >= 0) in_ring.push_back(e);
            else rest.push_back(e);
        }
        for (size_t b0 = 0; b0 < in_ring.size();) {
            const int p0 = rpos[(size_t) in_ring[b0]];
            size_t b1 = b0;
            int64_t rows = 0, max_rows = 0;
            while (b1 < in_ring.size() && rpos[(size_t) in_ring[b1]] < p0 + kStageExperts) {
                const int64_t c = by_count(in_ring[b1]);
                if (b1 > b0 && rows + c > kLaunchRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++b1;
            }
            const int nb = rpos[(size_t) in_ring[b1 - 1]] - p0 + 1;
            int32_t* tok_h = pinned_host ? (h_tok_[buf] + pos) : nullptr;
            int32_t* bnd_h = pinned_host ? (h_bnd_[buf] + bnd_off) : nullptr;
            int32_t tok_n = 0;
            if (pinned_host) {
                bnd_h[0] = 0;
            } else {
                tok_buf_.clear();
                bounds_buf_.clear();
                bounds_buf_.push_back(0);
            }
            size_t cur = b0;
            for (int q = 0; q < nb; ++q) {
                if (cur < b1 && rpos[(size_t) in_ring[cur]] == p0 + q) {
                    const int e = in_ring[cur];
                    const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                    for (int32_t idx = i0; idx < i1; ++idx) {
                        const int32_t p = by_pairs_[(size_t) idx];
                        if (pinned_host) {
                            map_h[(size_t) p] = (int32_t) (pos + tok_n);
                            tok_h[tok_n++] = p / K;
                        } else {
                            map_h[(size_t) p] = (int32_t) (pos + (int64_t) tok_buf_.size());
                            tok_buf_.push_back(p / K);
                        }
                    }
                    ++cur;
                }
                if (pinned_host) bnd_h[q + 1] = tok_n;
                else bounds_buf_.push_back((int32_t) tok_buf_.size());
            }
            launch(stage_[launch_++ & 1], base + (size_t) p0 * stride_, nullptr, nullptr, nb, rows, max_rows,
                   pinned_host ? tok_h : tok_buf_.data(), pinned_host ? bnd_h : bounds_buf_.data());
            if (pinned_host) bnd_off += (size_t) (nb + 1);
            b0 = b1;
        }
        cudaEventRecord(ring_done_[slot], st);
        used = std::move(rest);
    }
    // Zero-copy VRAM experts: launch directly via device pointer arrays (w_ptrs) with no D2D staging copies.
    if (!used.empty() && pinned_host && layer_zero_copy(el)) {
        std::vector<int> vram_used, stage_used;
        vram_used.reserve(used.size());
        for (int e : used) {
            if (tier_->locate(tl, e).dev) vram_used.push_back(e);
            else stage_used.push_back(e);
        }
        for (size_t b0 = 0; b0 < vram_used.size();) {
            int nb = 0;
            int64_t rows = 0, max_rows = 0;
            while (b0 + (size_t) nb < vram_used.size() && nb < kStageExperts) {
                const int64_t c = by_count(vram_used[b0 + (size_t) nb]);
                if (nb > 0 && rows + c > kZeroCopyRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++nb;
            }
            Stage& B = stage_[launch_++ & 1];
            const void** const wg_h = h_w_gu_[buf] + ptr_off;
            const void** const wd_h = h_w_dn_[buf] + ptr_off;
            int32_t* const tok_h = h_tok_[buf] + pos;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
            int32_t tok_n = 0;
            bnd_h[0] = 0;
            for (int q = 0; q < nb; ++q) {
                const int e = vram_used[b0 + (size_t) q];
                const uint8_t* dev = tier_->locate(tl, e).dev;
                wg_h[q] = dev;
                wd_h[q] = dev + lay.down_off;
                const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                for (int32_t idx = i0; idx < i1; ++idx) {
                    const int32_t p = by_pairs_[(size_t) idx];
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                }
                bnd_h[q + 1] = tok_n;
            }
            cudaMemcpyAsync(B.w_gu, wg_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(B.w_dn, wd_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, st);
            launch(B, nullptr, B.w_gu, B.w_dn, nb, rows, max_rows, tok_h, bnd_h);
            ptr_off += (size_t) nb;
            bnd_off += (size_t) (nb + 1);
            b0 += (size_t) nb;
        }
        used = std::move(stage_used);
    }
    if (!used.empty() && ring_) ring_wait_idle();   // ensure the ring worker is not touching copy_ concurrently
    for (size_t b0 = 0; b0 < used.size();) {
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
            const int64_t c = by_count(used[b0 + (size_t) nb]);
            if (nb > 0 && rows + c > kLaunchRows) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ & 1];
        cudaStreamWaitEvent(copy_, B.done, 0);   // the device buffers of the launch before last are free
        std::vector<std::pair<int, uint8_t*>> file;   // only the pack holds them
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            uint8_t* dst = B.blobs + stride_ * (size_t) q;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
                ++n_stage_dev_;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                ++n_stage_bus_;
            } else if (src.peer) {
                ++n_stage_peer_;
                core::PeerExperts* pe = tier_->peer_for(tl);
                cudaMemcpyPeerAsync(dst, m_.device(), src.peer, pe->device(), el.blob_bytes, copy_);
            } else {
                file.emplace_back(e, dst);
            }
        }
        if (!file.empty() && !copy_from_file(tl, file, copy_, err)) return false;
        cudaEventRecord(B.copied, copy_);
        int32_t* tok_h = pinned_host ? (h_tok_[buf] + pos) : nullptr;
        int32_t* bnd_h = pinned_host ? (h_bnd_[buf] + bnd_off) : nullptr;
        int32_t tok_n = 0;
        if (pinned_host) {
            bnd_h[0] = 0;
        } else {
            tok_buf_.clear();
            bounds_buf_.clear();
            bounds_buf_.push_back(0);
        }
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = by_pairs_[(size_t) idx];
                if (pinned_host) {
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                } else {
                    map_h[(size_t) p] = (int32_t) (pos + (int64_t) tok_buf_.size());
                    tok_buf_.push_back(p / K);
                }
            }
            if (pinned_host) bnd_h[q + 1] = tok_n;
            else bounds_buf_.push_back((int32_t) tok_buf_.size());
        }
        cudaStreamWaitEvent(st, B.copied, 0);
        launch(B, B.blobs, nullptr, nullptr, nb, rows, max_rows, pinned_host ? tok_h : tok_buf_.data(),
               pinned_host ? bnd_h : bounds_buf_.data());
        if (pinned_host) bnd_off += (size_t) (nb + 1);
        b0 += (size_t) nb;
    }
    const double t3 = now_ms();
    t_issue_ms_ += t3 - t2;
    const double tw0 = now_ms();
    if (peer_running) {
        peer_running = false;
        if (!share->join(st, err)) return false;
    }
    const double tw1 = now_ms();
    t_peer_wait_ms_ += tw1 - tw0;
    if (!cpu.jobs.empty()) {
        cpu.join();
        t_cpu_wait_ms_ += now_ms() - tw1;
        put_f32(pair_rows_ + (size_t) cpu.at * L, cpu_rows_, d_cpu_rows_, (int64_t) cpu.pair.size() * L);
    }
    if (pinned_host) {
        cudaMemcpyAsync(pair_map_, map_h, n_pairs * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
    } else {
        // put_i32 copies map_h synchronously into mapped stage_h_ (and auto-drains only if stage_h_ wraps),
        // so no stream sync is needed here — moe_tail and layer l+1 can queue immediately onto st.
        put_i32(pair_map_, map_h, n_pairs);
    }
    weighted_sum_tokens(pair_rows_, pair_map_, rw_, R, K, L, lat_out_, st);
    t_moe_ms_ += now_ms() - t1;
    return true;
}

// Rows g0..g0+G of the latent, their ids, to the mapped staging, behind the sequence word the host waits on; and the rows
// quantised for the card's experts.
void Session::publish(int g0, int G) {
    const int K = g_.n_used, L = g_.n_latent;
    bk::doorbell_publish(xlat_ + (size_t) g0 * L, ids_ + (size_t) g0 * K, nullptr, (int64_t) G * L, (int64_t) G * K, d_x_, d_ids_,
                         nullptr, d_words_, stream_);
    ++sc_->seq_want;
    bk::native_quantize_q8_1(xlat_ + (size_t) g0 * L, ex_xq_, L, G, stream_);
}

// The published ids have landed (the stream goes on meanwhile); a launch that failed never writes them.
bool Session::await_ids(std::string& err, bool queued) {
    const volatile uint32_t* seq = queued ? &sc_->queue_host->ready : h_words_;
    uint32_t& want = queued ? sc_->queue_seq : sc_->seq_want;
    if (*seq == want) {
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }
    (void) cudaStreamQuery(stream_);   // flush the driver queue before spinning
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < (1 << 22); ++s) {
            if (*seq == want) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return true;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(stream_);
    if (*seq == want) return true;
    err = "the router's ids did not arrive";
    want = *seq;
    return false;
}

void Session::read_ahead(int l, uint32_t word, cudaStream_t st) {
    if (ra_.empty()) {   // every layer's ranges, once
        // Cap read-ahead to 7/12 of the card's L2 cache
        // so the tail of the prefetch does not evict its own head or active KV/expert lines.
        int l2 = 0;
        uint64_t cap = kReadAheadBytes;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, m_.card_device(card_)) == cudaSuccess && l2 > 0)
            cap = std::min<uint64_t>(kReadAheadBytes, ((uint64_t) l2 * 7 / 12) & ~15ull);
        ra_.resize((size_t) g_.n_layers);
        for (int k = 0; k < g_.n_layers; ++k) {
            L2Ranges& r = ra_[(size_t) k];
            uint64_t left = cap;
            int n = 0;
            const auto add = [&](const DevTensor* t) {
                if (t == nullptr || n == kL2Ranges || ((uintptr_t) t->ptr & 15) != 0) return;
                r.p[n] = t->ptr;
                r.n[n] = std::min<uint64_t>(t->bytes, left) & ~15ull;
                left -= r.n[n];
                n += r.n[n] > 0;
            };
            if (k + 1 < g_.n_layers) {
                if (m_.card_of(k + 1) == m_.card_of(k)) {
                    add(T(k + 1, "attn_gate.weight"));
                    add(T(k + 1, "attn_output.weight"));
                }
            } else if (m_.card_of(k) == m_.head_card()) {
                add(m_.tensor("output.weight"));
            }
        }
    }
    if (ra_[(size_t) l].n[0] == 0) return;
    cudaEventRecord(ra_ev_, st);
    cudaStreamWaitEvent(ra_st_, ra_ev_, 0);
    l2_read_ahead(ra_[(size_t) l], ra_mark_, word, ra_st_);
}

// The routed experts of rows g0..g0+G of a layer, as DeepSeek's decode places them: the tier is asked once per distinct
// expert of the group; the second card's share is raised first, then the CPU pool starts on the RAM experts, the card
// runs its slot hits and then the bus fetches, and the weighted sum is queued behind a word the host writes once the
// CPU's and the second card's rows landed. The host does not wait here: join_moe, called once the next layer's work is
// queued, finishes the CPU share and writes the word.
// A session's own window (up to 8 rows) plans its group as DeepSeek's decode does; a batch window's group of more rows
// asks the tier once for all of them, so each expert's weights are read once for every row that routed to it.
bool Session::moe_group(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
    if (G > kMaxWindow) return moe_rows<WidePut>(l, tl, lay, g0, G, err);
    return moe_rows<WindowPut>(l, tl, lay, g0, G, err);
}

template <class Put>
bool Session::moe_rows(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
    using Plan = decltype(Put::plan);
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const int K = g_.n_used, L = g_.n_latent;
    if (G * K > Plan::kEntries) {
        err = "a window of " + std::to_string(G) + " rows exceeds the expert plan";
        return false;
    }
    cudaStream_t st = stream_;
    if (g0 > 0) publish(g0, G);
    if (!join_moe(err)) return false;
    Pending& pd = pend_;
    pd.reset();
    pd.on = true;
    pend_card_ = card_;   // its joiner binds to the device this layer ran on
    pd.tl = tl;
    pd.tier = tier_.get();   // the joiner reads these as they are here, not as a later set_card leaves them
    pd.stream = stream_;
    pd.words = h_words_;
    // Drain and land this layer's own pending promotions before arming the peer's wait kernel and looking up the
    // router's ids; background promotion pieces for other layers are pumped behind mark_gap() after the sum so
    // copy_stream_ uses the inter-layer attention/head gap instead of contending with this layer's fetch_stream_.
    tier_->pump(tl, 0);
    // the second card's share goes out while the head runs: its kernels wait on the card for the plan
    core::PeerExperts* peer = tier_->peer_for(tl);
    if (peer) {
        kernels::NativeExpertLayout limited = lay;
        limited.swiglu_limit = g_.clamp_exp[(size_t) l];
        if (!peer->arm(limited, h_x_, G, K, core::policy::peer_groups(G), err)) return false;
        pd.peer = peer;
    }
    // pump() has completed this layer's pending promotions. The ID producer
    // and the Q8 activation are already queued on st. Only experts in this
    // window may be read. lookup stamps those before fetch can claim a victim.
    // Keep the short-window host planner. A wide window can amortize the mapped queue.
    const bool tail_overlap = lossy_ && lossy_->route_tail_skip() == 13 && lossy_->route_prior() == 0.0f;
    const bool early = sc_->queue_device && (size_t) tl < sc_->resident_host.size() &&
                       G >= 5 && G <= kMaxWindow && G <= 8 && K == 16 && !peer && !tier_->peer() &&
                       !split_ && (!lossy_ || tail_overlap) && !big_bufs_ && !diag(l) && !tier_->reads_open() &&
                       !tier_->tier_failed() && !tier_->keeping_for_prompt() && !tier_->spill().experts && bsegs_.size() <= 1 &&
                       prompt_plan::grouped_fp4(g_, el);
    if (early) {
        // A physical remap can change pointers without changing slot IDs. The tier checks
        // both. Only changed addresses travel to the GPU after the first visit.
        ResidentMap& map = sc_->resident_host[(size_t) tl];
        const uint8_t** table = sc_->resident_device + (size_t) tl * 512;
        ResidentDelta delta{};
        delta.n = tier_->resident_changes(tl, map.blob, delta.ids, 32);
        if (delta.n > 32) {
            put_words(&map, table, (int) (sizeof(map) / 4), st);
            delta.n = 0;
        } else {
            for (int i = 0; i < delta.n; ++i) delta.values[i] = map.blob[delta.ids[i]];
        }
        auto* p = static_cast<Plan*>(ex_plan_);
        dispatch_resident(table, delta, sc_->queue_device, ++sc_->queue_seq, ids_ + (size_t) g0 * K, G * K,
                          p->ptr, p->start, p->ng, p->dst, p->tok, st, tail_overlap);
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) l], p->ptr, p->start, p->ng, p->dst, p->tok,
                                               G * K, G * K, ex_xq_, ex_scr_, ex_rows_, st);
        if (time_joins_) {
            static thread_local bool seen = false;
            if (!seen) basalt::log::info("basalt hy4flash", "persistent GPU expert table and mapped dispatch queue active");
            seen = true;
        }
    }
    if (!await_ids(err, early)) {
        pd.on = false;
        return false;
    }
    // the window's distinct experts in the order they first appear, each with its entries in row order (start: their
    // ranges, CSR); -1 is an entry --route-tail-skip dropped (no rows)
    int32_t uniq[core::ExpertTier::kMaxK];
    int uidx[kLookupK], nu = 0;
    int* start = pd.start;
    if (early) {
        const ExpertQueue& q = *sc_->queue_host;
        nu = q.nu;
        // The same stream published both activation and IDs before ringing this queue.
        bool valid = h_words_[0] == sc_->seq_want && nu > 0 && nu <= G * K && q.start[0] == 0 && q.start[nu] <= G * K;
        int dropped = -1;
        for (int i = 0; valid && i < nu; ++i) {
            if (tail_overlap && q.uniq[i] == -1) {
                valid = dropped < 0 && q.start[i] == q.start[i + 1] && !q.dev[i];
                dropped = i;
                continue;
            }
            valid = q.start[i] < q.start[i + 1] && q.start[i + 1] <= G * K && (unsigned) q.uniq[i] < 512;
            for (int j = q.start[i]; valid && j < q.start[i + 1]; ++j) {
                const int r = q.row[j];
                valid = (unsigned) r < (unsigned) (G * K) && q.group[r] == i && h_ids_[r] == q.uniq[i] &&
                        q.tok[j] == r / K && (j == q.start[i] || q.row[j - 1] < r);
            }
        }
        if (valid && dropped >= 0) {
            int skipped = 0;
            for (int r = 0; valid && r < G * K; ++r) {
                if (h_ids_[r] != -1) continue;
                valid = q.group[r] == dropped;
                ++skipped;
            }
            valid = valid && skipped > 0 && q.start[nu] + skipped == G * K;
        } else if (valid) valid = q.start[nu] == G * K;
        if (!valid) {
            cudaStreamSynchronize(st);
            pd.on = false;
            err = "invalid GPU expert queue";
            return false;
        }
        std::copy_n(q.uniq, nu, uniq);
        std::copy_n(q.start, nu + 1, start);
        std::copy_n(q.row, start[nu], pd.row);
        std::copy_n(q.tok, start[nu], pd.tok);
        std::copy_n(q.group, G * K, uidx);
    } else {
        if (slot_of_.size() != (size_t) g_.n_expert + 1) slot_of_.assign((size_t) g_.n_expert + 1, -1);
        for (int r = 0; r < G * K; ++r) {
            const int32_t e = h_ids_[r];
            if ((e < 0 && !(e == -1 && lossy_)) || e >= g_.n_expert) {
                for (int u = 0; u < nu; ++u) slot_of_[(size_t) uniq[u] + 1] = -1;
                err = "the router picked expert " + std::to_string(e);
                return false;
            }
            int16_t& u = slot_of_[(size_t) e + 1];
            if (u < 0) {
                u = (int16_t) nu;
                uniq[nu] = e;
                start[++nu] = 0;
            }
            uidx[r] = u;
            if (e != -1) ++start[u + 1];
        }
        start[0] = 0;
        for (int u = 0; u < nu; ++u) {
            slot_of_[(size_t) uniq[u] + 1] = -1;
            start[u + 1] += start[u];
        }
        {
            int fill[core::ExpertTier::kMaxK];
            std::copy(start, start + nu, fill);
            for (int r = 0; r < G * K; ++r) {
                if (h_ids_[r] == -1) continue;
                const int j = fill[uidx[r]]++;
                pd.tok[j] = r / K;
                pd.row[j] = r;
            }
        }
    }
    core::ExpertTier::Lookup& lk = pd.lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    if (early) {
        for (int i = 0; i < nu; ++i) {
            if (sc_->queue_host->dev[i] != lk.dev[i]) {
                cudaStreamSynchronize(st);
                pd.on = false;
                err = "GPU-first expert placement disagrees with the settled host tier";
                return false;
            }
        }
    }
    // When three or more first touches would be stranded on the CPU, let the existing
    // link policy consider the most reused one. Never promote it if the bus declines.
    int extra = -1, cold = 0;
    if (!peer && !tier_->peer() && !split_ && !big_bufs_ && G <= 4 && (!lossy_ || tail_overlap) && !diag(l) &&
        !tier_->reads_open() && !tier_->tier_failed() && !tier_->spill().experts && prompt_plan::grouped_fp4(g_, el)) {
        for (int i = 0; i < nu; ++i) {
            if (lk.dev[i] || lk.peer[i] || lk.again[i] || lk.dropped[i] || lk.reading[i]) continue;
            ++cold;
            if (extra < 0 || start[i + 1] - start[i] > start[extra + 1] - start[extra]) extra = i;
        }
    }
    if (cold >= 3) {
        lk.again[extra] = true;
        if (tail_overlap && time_joins_) {
            static thread_local bool noted = false;
            if (!noted) basalt::log::info("basalt hy4flash", "short-window admission active with tail skipping");
            noted = true;
        }
    }
    core::ExpertTier::FetchBoundary boundary;
    // Split only completed fetches. Tail-skipped entries have no device pointer
    // and remain on zero_row() in the original router order for both groups.
    const bool split_fetch = !peer && !tier_->peer() && !split_ && (!lossy_ || tail_overlap) && !big_bufs_ && !diag(l) &&
                             !tier_->reads_open() && !tier_->spill().experts && G <= kMaxWindow && G <= 8 &&
                             prompt_plan::grouped_fp4(g_, el);
    const bool adaptive = split_fetch && !m_.flags().reproducible && !m_.flags().diag_tier_frozen;
    const int n_fetched = G > kMaxWindow ? tier_->fetch_rows(tl, lk, start)
                          : split_fetch ? tier_->fetch_split(tl, lk, boundary, adaptive && G > 1 ? start : nullptr)
                                        : tier_->fetch(tl, lk);
    if (tier_->tier_failed()) {
        err = "the expert tier could not complete the requested transfers";
        return false;
    }
    if (cold >= 3) lk.again[extra] = false;
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < G * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(tl, h_ids_, kind, err)) return false;
        pd.peer_raised = true;
    }
    bool on_peer = false;
    for (int i = 0; i < nu; ++i) {
        pd.cpu = pd.cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        pd.reading = pd.reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    if (pd.cpu || pd.reading || on_peer) pd.word = ++sc_->join_seq;   // the weighted sum waits for the host's rows
    // a promotion only queues its copies (they go out at a later pump), so it is decided now and the copies start behind
    // this layer's sum; experts still being read from the file are decided once they landed
    if (pd.cpu && !pd.reading) tier_->promote(tl, lk);
    // then the CPU's share: it takes longest, and the pool's workers run it while the card's share launches
    if (pd.cpu) tier_->start_cpu_rows(tl, h_x_, lk, start, pd.tok, pd.row, h_rows_);
    // On a single card the CPU jobs and their fetch event are already published.
    // Let the joiner drain the pool while this thread builds the device plans.
    const auto hand_join = [&] {
        if (!joiner_.joinable()) joiner_ = std::thread([this] { joiner_loop(); });
        {
            std::lock_guard<std::mutex> g(jm_);
            jwork_ = true;
            jdone_.store(false, std::memory_order_relaxed);
        }
        pd.joiner = true;
        jcv_.notify_one();
    };
    if (adaptive && use_joiner_ && pd.cpu && pd.word && !pd.reading) hand_join();
    // the card's share: the experts its slots hold, then the fetched ones once their copies landed; the plans travel in
    // kernel parameters, in stream order
    const auto make_plan = [&](Plan& p, bool fetched, int& ne, int last = -1, bool tail = false) {
        int ng = 0;
        ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            if (last >= 0 && (i == last) != tail) continue;
            p.ptr[ng] = (unsigned long long) lk.dev[i];
            p.start[ng] = ne;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                p.dst[ne] = pd.row[j];
                p.tok[ne] = pd.tok[j];
                ++ne;
            }
            ++ng;
        }
        p.start[ng] = ne;
        p.ng[0] = ng;
        return ng;
    };
    const auto launch = [&](void* dev, int ng, int ne) {
        Plan* dp = (Plan*) dev;
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) l], dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ng, ne,
                                               ex_xq_, ex_scr_, ex_rows_, st);
    };
    Put& put = *(Put*) put_host(sizeof(Put));
    int ne = 0;
    for (int r = 0; r < G * K; ++r)
        put.rows[r] = (unsigned long long) (lk.dev[uidx[r]]       ? ex_rows_ + (size_t) r * L
                                              : lk.dropped[uidx[r]] ? tier_->zero_row()
                                                                    : d_rows_ + (size_t) r * L);
    if (early) {
        // The original entry order and destination table are mandatory for
        // weighted_sum_window. Fetched hits still run later on the same stream.
        put_words(put.rows, (uint8_t*) ex_plan_ + offsetof(Put, rows), G * K * 2, st);
    } else {
        const int nhits = make_plan(put.plan, false, ne);
        put_words(&put, ex_plan_, (int) ((offsetof(Put, rows) + (size_t) G * K * 8) / 4), st);
        if (nhits) launch(ex_plan_, nhits, ne);
    }
    if (pd.word) read_ahead(l, pd.word, st);
    if (n_fetched) {
        Plan& p2 = put.plan;   // put_words copied the first plan into its launch's parameters
        // Direct fetches of at least two experts can start work on all but the last
        // while that final copy is in flight. Both groups write their original rows.
        // Plan and scratch reuse are ordered on st. The final wait still covers all copies.
        if (boundary.prefix) {
            const int count = make_plan(p2, true, ne, boundary.last);
            if (count != n_fetched - 1 || !ne || (unsigned) boundary.last >= (unsigned) nu ||
                !lk.fetched[boundary.last] || !lk.dev[boundary.last]) {
                err = "inconsistent prefix of fetched experts";
                return false;
            }
            put_words(&p2, ex_plan2_, (int) (sizeof(Plan) / 4), st);
            if (const cudaError_t rc = cudaStreamWaitEvent(st, boundary.prefix, 0); rc != cudaSuccess) {
                err = std::string("waiting for expert prefix: ") + cudaGetErrorString(rc);
                return false;
            }
            launch(ex_plan2_, count, ne);
            if (time_joins_) {
                static thread_local bool logged = false;
                if (!logged) basalt::log::info("basalt hy4flash", "overlapping fetched experts with the last copy");
                logged = true;
            }
        }
        const int ng = make_plan(p2, true, ne, boundary.last, true);
        // The prefix and tail plans share storage on st. Only the grouped
        // tail case can hide its plan upload behind the last pending copy.
        const bool stage = tail_overlap && boundary.prefix;
        if (stage) put_words(&p2, ex_plan2_, (int) (sizeof(Plan) / 4), st);
        if (!tier_->await_fetch(st, err)) return false;
        if (!stage) put_words(&p2, ex_plan2_, (int) (sizeof(Plan) / 4), st);
        launch(ex_plan2_, ng, ne);
        tier_->release_fetch(st);
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    if (pd.word) {
        const bool timed = time_joins_ && pd.cpu && !peer && !pd.reading;
        if (timed) ++timed_groups_;
        wait_word_mark(d_words_ + 1, pd.word, ra_mark_, st, timed ? (uint64_t*) (ra_mark_ + 2) : nullptr);
    }
    const float* const* rows = (const float* const*) ((uint8_t*) ex_plan_ + offsetof(Put, rows));
    weighted_sum_window(rows, rw_ + (size_t) g0 * K, G, K, L, lat_out_ + (size_t) g0 * L, st);
    if (!pd.reading) {
        tier_->mark_gap(st);   // the promotions' copies start behind the sum, using the next layer's attention/head gap
        tier_->pump(-1, 2 + G);
    }
    // Peers and other dispatch paths still hand off after their work is queued.
    if (use_joiner_ && pd.word && !pd.reading && !pd.joiner) hand_join();
    return true;
}

void* Session::put_host(size_t bytes) {
    if (put_room_.size() * 8 < bytes) put_room_.resize((bytes + 7) / 8);
    return put_room_.data();
}

void Session::joiner_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(jm_);
            jcv_.wait(lk, [this] { return jwork_ || jstop_; });
            if (jstop_ && !jwork_) return;
            jwork_ = false;
        }
        cudaSetDevice(m_.card_device(pend_card_));   // the pending layer's card (the split runs layers on both)
        std::string e;
        jok_ = join_body(e);
        jerr_ = e;
        jdone_.store(true, std::memory_order_release);
    }
}

// The CPU's and the second card's share of the last group placed: the pool's rows land, the experts read from the file
// run, the second card's rows land, and the word its weighted sum waits for is written. On every way out, so the stream
// never waits for good.
bool Session::join_moe(std::string& err) {
    if (!pend_.on) return true;
    if (pend_.joiner) {   // handed to the joiner: its result
        while (!jdone_.load(std::memory_order_acquire)) platform::cpu_relax();
        pend_.on = false;
        pend_.joiner = false;
        if (!jok_ && err.empty()) err = jerr_;
        return jok_;
    }
    const bool ok = join_body(err);
    pend_.on = false;
    return ok;
}

}  // namespace basalt::models::hy4flash
