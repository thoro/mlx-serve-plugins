//! What a prompt needs beside the weights, for the host's admission and for the width of a pass (MLX-free).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config = @import("../config.zig");
const Config = config.Config;
const TensorCut = kit.weights.shard.TensorCut;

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

/// The most one pass over `rows` rows allocates beside the caches with `seq` tokens cached. MLX runs ahead of its frees, so several steps'
/// F32 arrays are alive at once. Counted: three score matrices of the widest layer and three of its indexer's, what a layer reads of each
/// cached token three times, and each number a row has in the layer's widest arrays four times.
pub fn passBytes(c: *const Config, seq: u64, rows: u64) u64 {
    const f32s = 4;
    const indexed = seq * (3 * f32s * (c.num_attention_heads + c.index_n_heads / c.compressed_indexer_compress_ratio) + 16);
    const window = @min(seq, rows + c.sliding_window) * 3 * f32s * c.swa_num_attention_heads;
    const latent: u64 = c.kv_lora_rank + c.qk_rope_head_dim;
    const experts: u64 = c.num_experts_per_tok * (4 * c.moe_intermediate_size + c.routed_expert_hidden_size);
    const vectors = c.engram_layer_ids.len * (c.engram_max_ngram_size - 1) * c.engram_n_embed_per_ngram;
    const row = c.hc_mult * c.hidden_size + experts + c.swa_num_attention_heads * latent + vectors;
    return rows * (@max(indexed, window) + 4 * f32s * row) + seq * 3 * f32s * (latent + c.index_head_dim);
}

/// The bill of the whole model: a rank of a pair needs less, and the host does not say which of them asks.
fn promptBytes(p: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
    const c = config.of(p);
    const rows = @min(seq, chunk);
    return (cached(c, seq, p.cache.sliding_ring + rows) + passBytes(c, seq, rows) + kit.bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES) * 5 / 4;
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

/// The bytes rank `rank` of a pair holds of the pack in `dir`, from the files' headers: a whole tensor counts with the part it cuts, one
/// already cut for a rank with all of its bytes.
pub fn rankBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, p: *const abi.Parsed, rank: u32) !u64 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var sum: u64 = 0;
    var files = d.iterate();
    while (try files.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var f = try d.openFile(io, entry.name, .{});
        defer f.close(io);
        var buf: [8192]u8 = undefined;
        var r = f.reader(io, &buf);
        const len = try r.interface.takeInt(u64, .little);
        if (len > max_header) return error.InvalidSafetensors;
        sum += try headerBytes(arena.allocator(), try r.interface.readAlloc(arena.allocator(), @intCast(len)), p, rank);
    }
    return sum;
}

const max_header = 100_000_000;
const Tensor = struct { dtype: []const u8, shape: []const u64, data_offsets: [2]u64 };

fn headerBytes(a: std.mem.Allocator, json: []const u8, p: *const abi.Parsed, rank: u32) !u64 {
    const doc = try std.json.parseFromSliceLeaky(std.json.ArrayHashMap(std.json.Value), a, json, .{});
    const meta = doc.map.get("__metadata__") orelse std.json.Value{ .object = .empty };
    const cut: TensorCut = try .parse(a, text(meta, TensorCut.part_key), text(meta, TensorCut.cut_key));
    var sum: u64 = 0;
    var it = doc.map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (!config.reads(p, name)) continue;
        const t = try std.json.parseFromValueLeaky(Tensor, a, kv.value_ptr.*, .{ .ignore_unknown_fields = true });
        const bytes = try std.math.sub(u64, t.data_offsets[1], t.data_offsets[0]);
        const own = if (cut.names.contains(name)) null else try config.partOf(config.of(p), name, t.shape, rank);
        const held = if (own) |x| @divExact(bytes, x.len) * (x.to - x.from) else bytes;
        // BF16 in the pack, F32 in the forward.
        sum += if (config.wide(name) and std.mem.eql(u8, t.dtype, "BF16")) 2 * held else held;
    }
    return sum;
}

fn text(meta: std.json.Value, key: []const u8) ?[]const u8 {
    const v = (if (meta == .object) meta.object.get(key) else null) orelse return null;
    return if (v == .string) v.string else null;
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
    try testing.expectEqual(2 * (3 * (64 + 8 + 3) + 2 * 16) * (24 + 2048), b.fixed_slot_bytes);
    const need = b.prefill_bytes.?(&p, 1 << 20, 1024, 0, 0);
    try testing.expectEqual(1024, widestPass(&p, need, 1 << 20, 0, 1024));
    try testing.expectEqual(512, widestPass(&p, need - 1, 1 << 20, 0, 1024));
    try testing.expectEqual(1024, widestPass(&p, need, 1 << 20, 4096, 512));
    try testing.expectEqual(64, widestPass(&p, 0, 1 << 20, 0, 1024));
}
