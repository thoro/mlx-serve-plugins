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

/// The plugin cuts a prompt itself (`dsv41_mod.chunkEnd`), whatever the launch asks for. Without these the host bills a
/// prompt it hands over whole as one chunk, by the in-tree model's formula.
pub const passes: abi.PassHooks = .{ .widest = &widest, .chunk = &chunkRows };

fn widest(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    _ = .{ p, budget, context, explicit, ladder };
    return dsv41_mod.prompt_chunk;
}

fn chunkRows(p: *const abi.Parsed, rows: u64, pinned: u32) callconv(.c) u32 {
    _ = .{ p, pinned };
    return @intCast(@min(rows, dsv41_mod.prompt_chunk));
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

test "dsv41_tp bill: the host bills a prompt it hands over whole by the plugin's chunks" {
    const t = std.testing;
    const table = &@import("../../plugin.zig").table;
    // The host asks a model for its prompt bill only where the table has pass hooks.
    const hooks = table.passHooks() orelse return error.NoPassHooks;
    // A rank of the release.
    var c: cfg_mod.Config = .{ .hidden_size = 5120, .head_dim = 512, .num_hidden_layers = 40, .num_attention_heads = 32, .num_experts_per_tok = 6, .moe_intermediate_size = 2304, .sliding_window = 128, .dsv4_index_topk = 512, .dsv41_candidate_block_size = 8, .dsv4_hc_mult = 4, .dsv4_n_dspark_target_layers = 3 };
    const p: abi.Parsed = .{ .private = &c };
    var b: abi.Bill = .{};
    table.bill(&p, &.{ .context = 306_049 }, &b);
    const chunk = hooks.widest(&p, 1, 1 << 20, 2048, 8192);
    try t.expectEqual(dsv41_mod.prompt_chunk, chunk);
    try t.expectEqual(9000, hooks.chunk(&p, 9000, chunk));
    try t.expectEqual(chunk, hooks.chunk(&p, 306_049, chunk));
    const bytes = b.prefill_bytes.?;
    try t.expect(bytes(&p, 306_049, chunk / 2, 16, 0) < bytes(&p, 306_049, chunk, 16, 0));
    try t.expectEqual(bytes(&p, 306_049, chunk, 16, 0), bytes(&p, 306_049, 306_049, 16, 0));
    try t.expect(bytes(&p, 306_049, 306_049, 16, 0) < 21 << 30);
}
