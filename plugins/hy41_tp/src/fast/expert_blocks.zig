//! Sorted affine gathers from the same blocks as the decode plan.
//! The kit owns the arithmetic. Match every address in its text, including both copies in fetch and fetch_tail.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const mm = kit.blocks.moe.gather_qmm_nax;
const mlx = kit.mlx;
const source = kit.mlx_kernels.source;
const Array = l.Array;
const Graph = l.Graph;

fn edits(comptime input: []const u8, comptime changes: []const struct { usize, []const u8, []const u8 }) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(10_000_000);
        var text: []const u8 = input;
        for (changes) |change| {
            const count, const from, const to = change;
            if (std.mem.count(u8, text, from) != count) @compileError("expert loader has changed: " ++ from);
            var buffer: [text.len + count * to.len - count * from.len:0]u8 = undefined;
            _ = std.mem.replace(u8, text, from, to, &buffer);
            const next = buffer;
            text = &next;
        }
        return text[0..text.len :0];
    }
}

// Both constructors start at a multiple of 32 rows, including the up half. The largest loader slice is 64
// values, aligned to its own width, so no thread's contiguous run of words crosses a block boundary.
pub const header = edits(mm.NAX_HEADER, &.{
    .{ 2, "w_off * (K * kBits / 8) +\n                                   col * kBits / 8", "(w_off / 32) * 32 * (K / 2) + (w_off % 32) * (32 * HY_TB)" },
    .{ 2, "q.advance(w_off * (K / Q::kGroup));", "q.advance((w_off / 32) * 32 * (K / 64) + (w_off % 32) * HY_TB);" },
    .{ 2, "src + kb * (G::kBK * kBits / 32)", "src + ((kb * G::kBK + col) / (64 * HY_TB)) * (256 * HY_TB) + ((kb * G::kBK + col) % (64 * HY_TB)) / 8" },
    .{ 2, "q.params((kb * G::kBK + col + g * kGV) / Q::kGroup)", "q.params(((kb * G::kBK + col + g * kGV) / (64 * HY_TB)) * (32 * HY_TB) + ((kb * G::kBK + col + g * kGV) / 64) % HY_TB)" },
});

const prefix = "#define HY_TB 1\n";
var pair_kernel: l.Kernel = .{
    .name = "hy41tp_blocks_sorted_pair",
    .inputs = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "row_wt" },
    .outputs = &.{"y"},
    .header = prefix ++ header ++ source("kernels/moe/gather_qmm_nax_mapped_header.metal"),
    .body = "typedef bfloat T;\n" ++ source("kernels/moe/gather_qmm_nax_mapped.metal"),
};
var sorted_kernel: l.Kernel = .{
    .name = "hy41tp_blocks_sorted_down",
    .inputs = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" },
    .outputs = &.{"y"},
    .header = prefix ++ header,
    .body = "typedef bfloat T;\n" ++ source("kernels/moe/gather_qmm_nax.metal"),
};

// The kit's guards are private. Exercise them through its public reader, comparing a small generated
// bank against the new reader once per specialization. No part of a model or its graph is cached.
const Check = struct { plan: mm.Plan, paired: bool, align_k: bool, align_n: bool, limit: c_int };
var checked: std.AutoHashMapUnmanaged(Check, bool) = .empty;

fn canary(parent: *Graph, key: Check, per: c_int, k: c_int, table: Array) !bool {
    var g = parent.scope();
    defer g.deinit();
    const m = 8 * std.math.clamp(per, 2, 128);
    const n: c_int = if (key.align_n) 64 else 96;
    const width = if (key.paired) 2 * n else n;
    if (!std.meta.eql(key.plan, mm.plan(m, 8, k, n, key.paired))) return false;
    var seed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(seed);
    try mlx.check(mlx.mlx_random_key(&seed, 4141));
    const ws = [_]c_int{ 8, width, @divExact(k, 8) };
    const ss = [_]c_int{ 8, width, @divExact(k, 64) };
    const xs = [_]c_int{ m, 1, k };
    const w: l.Packed = .{
        .w = try g.call(mlx.mlx_random_bits, .{ &ws, ws.len, @as(c_int, 4), seed }),
        .scales = try g.call(mlx.mlx_random_normal, .{ &ss, ss.len, .bfloat16, @as(f32, 0), @as(f32, 0.01), seed }),
        .biases = try g.call(mlx.mlx_random_normal, .{ &ss, ss.len, .bfloat16, @as(f32, -0.02), @as(f32, 0.05), seed }),
    };
    const x = try g.call(mlx.mlx_random_normal, .{ &xs, xs.len, .bfloat16, @as(f32, 0), @as(f32, 0.2), seed });
    var selected: [1024]u32 = undefined;
    const data = selected[0..@intCast(m)];
    for (data, 0..) |*id, i| id.* = @intCast(i * 8 / data.len);
    const ids = try g.fromSlice(u32, data, &.{m});
    const row = if (key.paired) try g.arange(0, @floatFromInt(m), 1, .uint32) else null;
    const reference = if (row) |r|
        try mm.sortedGateUpFused(x, r, w.w, w.scales, w.biases, ids, table, @intCast(key.limit), 4, 64, false, true, g.s)
    else
        try mm.sortedGatherPrompt(x, w.w, w.scales, w.biases, ids, 4, 64, false, true, g.s);
    const want = try g.adopt(reference orelse return false);
    const got = try launch(&g, x, try @import("experts.zig").inBlocks(&g, w), ids, row, table, key.limit, key.plan);
    const same = try g.call(mlx.mlx_array_equal, .{ try g.call(mlx.mlx_view, .{ want, .uint16 }), try g.call(mlx.mlx_view, .{ got, .uint16 }), false });
    try kit.mlx_ops.eval(same);
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, same));
    return ok;
}

pub fn sorted(g: *Graph, x: Array, w: l.Packed, ids: Array, row: ?Array, table: Array, limit: c_int) !?Array {
    if (!mm.promptSupported(x, w.w, w.scales, w.biases, ids, 4, 64, false, row)) return null;
    if (row != null and !l.is(table, .bfloat16, &.{65536})) return null;
    const paired = row != null;
    const e, const width, _ = kit.mlx_ops.shape(w.w)[0..3].*;
    const n = if (paired) @divExact(width, 2) else width;
    const k = kit.mlx_ops.shape(x)[2];
    const m = kit.mlx_ops.shape(ids)[0];
    const p = mm.plan(m, e, k, n, paired);
    const key: Check = .{ .plan = p, .paired = paired, .align_k = @rem(k, p.bk) == 0, .align_n = @rem(n, 64) == 0, .limit = limit };
    const ok = checked.get(key) orelse blk: {
        const pending = mlx.errorPending();
        const pass = canary(g, key, @divTrunc(m, e), k, table) catch fail: {
            mlx.dropLatchedErrorUnless(pending);
            break :fail false;
        };
        try checked.put(std.heap.c_allocator, key, pass);
        if (!pass) kit.log.warn("hy41_tp: sorted blocks declined, paired={} bm={d} bk={d}\n", .{ paired, p.bm, p.bk });
        break :blk pass;
    };
    if (!ok) return null;
    return try launch(g, x, w, ids, row, table, limit, p);
}

// As the kit's mmConfig for affine 4-bit prompt calls. A paired bank has the up half behind the gate.
fn launch(g: *Graph, x: Array, w: l.Packed, ids: Array, row: ?Array, table: Array, limit: c_int, p: mm.Plan) !Array {
    const e, const width, _ = kit.mlx_ops.shape(w.w)[0..3].*;
    const n = if (row != null) @divExact(width, 2) else width;
    const k = kit.mlx_ops.shape(x)[2];
    const m = kit.mlx_ops.shape(ids)[0];
    const t = try mm.scanTiles(ids, m, e, p.bm, g.s);
    defer t.deinit();
    const cols = @divTrunc(width + 63, 64);
    const gx = if (p.gx == 0) cols else p.gx;
    const gy = if (p.gx == 0) t.max_tiles else @divTrunc(t.max_tiles + gx - 1, gx) * cols;
    const z = @divExact(p.bm, 32);
    const at: l.Grid = .{ .grid = .{ gx * 32, gy * 2, z }, .group = 32, .tall = 2, .deep = z };
    const ints = [_]l.Int{
        .{ "GS", 64 },                                      .{ "BITS", 4 },                                   .{ "MX", 0 },    .{ "SCHED", @intFromBool(p.sched == .db) },
        .{ "ALIGN_N", @intFromBool(@rem(width, 64) == 0) }, .{ "ALIGN_K", @intFromBool(@rem(k, p.bk) == 0) }, .{ "BM", p.bm }, .{ "BK", p.bk },
        .{ "GX", p.gx },                                    .{ "PAD", p.pad },
    };
    const out = [_]l.Out{.{ &.{ m, 1, n }, .bfloat16 }};
    if (row) |map| {
        const params = try g.fromSlice(i32, &.{ width, k, n }, &.{3});
        const args = [_]Array{ x, w.w, w.scales, w.biases, w.w, w.scales, w.biases, t.tiles, t.count, params, table, map, table, table, mm.wtArg(.{}) };
        const both = ints ++ [_]l.Int{ .{ "EPI", limit + 1 }, .{ "ESC", 0 }, .{ "WEIGHTED", 0 } };
        return (try l.launch(g, &pair_kernel, &args, at, &both, 1, out))[0];
    }
    const params = try g.fromSlice(i32, &.{ width, k }, &.{2});
    return (try l.launch(g, &sorted_kernel, &.{ x, w.w, w.scales, w.biases, t.tiles, t.count, params }, at, &ints, 1, out))[0];
}
