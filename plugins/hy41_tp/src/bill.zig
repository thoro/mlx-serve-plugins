//! What a prompt needs beside the weights, for the host's admission and for the width of a pass (MLX-free).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config = @import("../config.zig");
const Config = config.Config;

pub fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{ .kv_per_token = cached(c, 1, 0), .fixed_slot_bytes = cached(c, 0, p.cache.sliding_ring), .prefill_bytes = &promptBytes };
}

/// The caches' bytes with `tokens` rows in each that keeps them all and `ring` in each window. A rank of a pair holds them whole too.
pub fn cached(c: *const Config, tokens: u64, ring: u64) u64 {
    var sum: u64 = 0;
    for (0..c.num_hidden_layers) |i| {
        const e = config.entry(c, i);
        sum += 2 * (e.k_dim + e.v_dim) * if (e.kind == .full) tokens else ring;
    }
    return sum;
}

/// The most one layer pass over `rows` rows allocates with `seq` tokens cached, with `heads` attention heads here and a stream of
/// `size`-byte numbers: every head's keys and values of all tokens, as `kv_b`'s product and once more joined with the shared key; two copies
/// of the indexer's F32 score of each row and group; the inner and outer rows of the chosen experts.
pub fn passBytes(c: *const Config, heads: u64, size: u64, seq: u64, rows: u64) u64 {
    const stored: u64 = c.qk_nope_head_dim + c.v_head_dim;
    const expanded = heads * size * (3 * stored + c.qk_rope_head_dim);
    const scores = rows * 8 * c.index_n_heads / c.compressed_indexer_compress_ratio;
    const experts = c.num_experts_per_tok * (3 * size * c.moe_intermediate_size + 4 * c.routed_expert_hidden_size);
    return seq * (expanded + scores) + rows * experts;
}

/// A rank's bill: the original fits on no single Mac.
fn promptBytes(p: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
    const c = config.of(p);
    const rows = @min(seq, chunk);
    return (cached(c, seq, p.cache.sliding_ring + rows) + passBytes(c, c.num_attention_heads / 2, 2, seq, rows) + kit.bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES) * 5 / 4;
}

/// The launch's chunk or the engine's, halved until a pass of it fits `room`.
pub fn widestPass(p: *const abi.Parsed, room: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    var rows = if (explicit != 0) explicit else ladder;
    while (rows > 64 and promptBytes(p, context, rows, 0, 0) > room) rows /= 2;
    return rows;
}

pub fn passRows(_: *const abi.Parsed, _: u64, widest: u32) callconv(.c) u32 {
    return widest;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");

test "hy41_tp: the bill counts the rows each layer caches, and a pass narrows until its bytes fit" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    var b: abi.Bill = .{};
    bill(&p, &.{}, &b);
    try testing.expectEqual(2 * 3 * (64 + 8 + 16), b.kv_per_token);
    try testing.expectEqual(2 * 3 * (64 + 8 + 3) * (24 + 2048), b.fixed_slot_bytes);
    const need = b.prefill_bytes.?(&p, 1 << 20, 1024, 0, 0);
    try testing.expectEqual(1024, widestPass(&p, need, 1 << 20, 0, 1024));
    try testing.expectEqual(512, widestPass(&p, need - 1, 1 << 20, 0, 1024));
    try testing.expectEqual(1024, widestPass(&p, need, 1 << 20, 4096, 512));
    try testing.expectEqual(64, widestPass(&p, 0, 1 << 20, 0, 1024));
}
