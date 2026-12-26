// src/models/hy4flash/context_policy_test.cpp - the context sizes and the refusal rule.
#include "models/hy4flash/context_policy.hpp"

#include <cstdio>

using namespace basalt::models::hy4flash::ctxp;
using basalt::models::hy4flash::KvRow;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-52s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    // 12 sparse layers: 13,824 B of rows per position (design: 14.5 GB at 1M, BF16)
    check(cache_bytes(1 << 20, 12) >= 12ull * (1 << 20) * 1152 && cache_bytes(1 << 20, 12) < 16ull << 30, "1M positions: BF16 rows plus fp16 pooled keys");
    check(ring_bytes(512, 30) == 30ull * 512 * 1152, "window rings");
    check(cache_bytes(1 << 20, 12, KvRow::Fp8) < 10ull << 30 && cache_bytes(1 << 20, 12, KvRow::Fp8) > 8ull << 30, "1M positions: FP8 rows (656 B) and fp16 pooled keys");
    check(cache_bytes(4, 1, KvRow::Int8) == 4 * 704 + 2 * 256, "INT8 rows and pooled keys");
    check(cache_bytes(4, 1, KvRow::Nvfp4) == 4 * 416 + 2 * 256, "NVFP4 rows and pooled keys");
    check(cache_bytes(4, 1, KvRow::F32) == 4 * 2304 + 2 * 256, "F32 rows and pooled keys");
    for (auto row : {KvRow::Fp16, KvRow::Fp8, KvRow::Int8, KvRow::Nvfp4, KvRow::F32})
        check(basalt::models::hy4flash::kv_row_format(kv_row_name(row)) == row, kv_row_name(row));
    const uint64_t gib = 1ull << 30;
    check(plan_context(8192, 1 << 20, 20 * gib, 12).context == 8192, "8K fits");
    check(plan_context(1 << 20, 1 << 20, 20 * gib, 12).context == (1 << 20), "1M accepted: only the first 32,768 positions are backed");
    check(!plan_context(1 << 20, 1 << 20, gib / 2, 12).error.empty(), "refused when the first positions do not fit");
    check(!placement_error(0, true, false, true), "one card accepts host KV");
    check(placement_error(0, true, false, false), "host KV refuses peer and split");
    check(placement_error(1, false, false, true), "no partial resident prefix");
    check(placement_error(0, true, true, true), "no automatic host spill");
    check(!placement_error(0, false, false, false), "device KV keeps the multi-card modes");
    for (auto row : {KvRow::Fp16, KvRow::Fp8, KvRow::Int8, KvRow::Nvfp4, KvRow::F32}) {
        for (int64_t n : {4108, 14163, 131072, 253000, 1 << 20}) {
            const uint64_t host = host_cache_bytes(n, 12, row, 1, 1);
            check(context_bytes(n, 12, row, true) + host == context_bytes(n, 12, row),
                  "moving rows leaves all indexer keys and scores on the card");
            check(host_cache_bytes(n, 12, row, 2, 1) == 2 * host, "every slot has its own rows");
        }
    }
    check(host_cache_bytes(1 << 20, 12, KvRow::Nvfp4, 1, 2 << 20) == (4992ull << 20), "host NVFP4 at 1M");
    check(host_cache_bytes(1024, 12, KvRow::Nvfp4, 1, 2 << 20) == (24ull << 20), "host pages round per layer");
    check(plan_context(1 << 20, 1 << 20, gib / 2, 12, KvRow::Fp16, true).context == 1 << 20,
          "the first positions require only keys and workspace in VRAM");
    check(stage_fits(128, 128, 416, 256 * 416), "an exact fit stages every row");
    check(!stage_fits(128, 128, 416, 256 * 416 - 1), "short scratch reads mapped rows directly");
    // A layer split: each card only backs the sparse layers it runs, so the caller passes each card's own count.
    {
        const int total = 12, on_card0 = 5, on_card1 = total - on_card0;
        const uint64_t room = 3 * gib;
        check(plan_context(1 << 19, 1 << 20, room, on_card0).context == (1 << 19) &&
              plan_context(1 << 19, 1 << 20, room, on_card1).context == (1 << 19),
              "split: each card counts only its own sparse layers");
        check(!plan_context(1 << 19, 1 << 20, 1024 * 1024, total).error.empty(),
              "split: the per-card plan refuses when that card's layers do not fit");
    }
    check(!plan_context(512, 1 << 20, 40 * gib, 12).error.empty(), "below the least refused");
    check(!plan_context(2 << 20, 1 << 20, 40 * gib, 12).error.empty(), "past the native maximum refused");
    return failures ? 1 : 0;
}
