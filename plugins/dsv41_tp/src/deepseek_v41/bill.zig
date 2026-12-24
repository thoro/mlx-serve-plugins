//! DeepSeek-V4.1's memory bill: its compressed caches per token, the keys a prefill query reads, and the prompt
//! pass's working set (`dsv41_mod.prefillBytes`).
//! copied_from: mlx-serve src/plugins/deepseek_v41/bill.zig at 60ae12c3 (trimmed).

const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const cfg_mod = @import("config.zig");
const dsv41_mod = @import("deepseek_v41.zig");

const PREFILL_RUNTIME_FLOOR_BYTES = @import("mlx_serve").bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES;

/// A prompt pass's working set (`dsv41_mod.prefillBytes`) over the plugin's config. A step may hold a whole prompt, which
/// the plugin reads in chunks of its own.
pub fn prefillAt(c: *const cfg_mod.Config, seq: u64, chunk: u64) u64 {
    return dsv41_mod.prefillBytes(c, kvPerToken(c), seq, @min(chunk, dsv41_mod.prompt_chunk), PREFILL_RUNTIME_FLOOR_BYTES);
}

/// The table's `bill`: only the KV sources' compressed latents and index keys grow per token (bf16); the windows
/// are a fixed ring per slot inside the module's state.
pub fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    _ = shape;
    out.* = .{ .kv_per_token = kvPerToken(cfg_mod.of(p)), .prefill_attn_keys = &attnKeys, .prefill_bytes = &prefillBytes };
}

pub fn kvPerToken(c: *const cfg_mod.Config) u64 {
    var sum: u64 = 0;
    for (0..c.num_hidden_layers) |l| {
        const r: u64 = c.dsv4_compress_ratios[l];
        if (r == 0 or (c.dsv41_kv_sources >> @intCast(l)) & 1 == 0) continue;
        sum += c.head_dim / r;
        if ((c.dsv41_index_sources >> @intCast(l)) & 1 != 0) sum += c.dsv4_index_head_dim / r;
    }
    return sum * 2;
}

/// Every layer reads its window plus the indexer's top-k compressed entries, plus the sink.
fn attnKeys(p: *const abi.Parsed, seq: u64) callconv(.c) u64 {
    const c = cfg_mod.of(p);
    return @min(seq, @as(u64, c.sliding_window) + c.dsv4_index_topk + 1);
}

fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 {
    _ = kv_bits;
    _ = warm;
    return prefillAt(cfg_mod.of(p), seq, chunk);
}

test "dsv41_tp bill: a prompt read in one step is billed by the plugin's chunks" {
    const t = std.testing;
    // A rank of the release.
    const c: cfg_mod.Config = .{ .hidden_size = 5120, .head_dim = 512, .num_hidden_layers = 40, .num_attention_heads = 32, .num_experts_per_tok = 6, .moe_intermediate_size = 2304, .sliding_window = 128, .dsv4_index_topk = 512, .dsv41_candidate_block_size = 8, .dsv4_hc_mult = 4, .dsv4_n_dspark_target_layers = 3 };
    const chunk = dsv41_mod.prompt_chunk;
    try t.expect(prefillAt(&c, 120_432, chunk / 2) < prefillAt(&c, 120_432, chunk));
    try t.expectEqual(prefillAt(&c, 120_432, chunk), prefillAt(&c, 120_432, 120_432));
}
