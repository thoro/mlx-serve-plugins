//! Readers of the primary expert banks when their only layout is 32 rows by tile_inputs.
//! Keep the kit's arithmetic, including its vector reduction and the sorted tail loads.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const expert_words = @import("expert_words.zig");
const mv = kit.blocks.moe.gather_qmv;
const mm = kit.blocks.moe.gather_qmm_nax;
const mlx = kit.mlx;
const source = kit.mlx_kernels.source;
const scalar = kit.blocks.linear.verify_qmm.cachedScalarInt;
const Array = l.Array;
const Graph = l.Graph;

pub const height = 8;
pub const tile_inputs = 64;

/// Number of consecutive quantization groups of one row in a block.
pub fn groups(k: c_int) c_int {
    return if (@rem(k, tile_inputs) == 0) tile_inputs / 64 else 1;
}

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

fn vectorText(comptime text: []const u8, comptime gate: bool, comptime row: bool) [:0]const u8 {
    const ix = if (row) "int(lane) + 32 * i" else "pack";
    const count = if (gate) 2 else 1;
    return edits(text, &.{
        .{ 1, "(size_t)n * (size_t)K_by_w;", "(size_t)(n / 32u) * 32 * (size_t)K_by_w + (n % 32u) * (8 * TB);" },
        .{ 1, "(size_t)n * (size_t)K_by_gs;", "(size_t)(n / 32u) * 32 * (size_t)K_by_gs + (n % 32u) * TB;" },
        .{ count, ", wbase, " ++ ix ++ ")", ", wbase, ((" ++ ix ++ ") / (8 * TB)) * (256 * TB) + ((" ++ ix ++ ") % (8 * TB)))" },
        .{ 2 * count, "gbase + (size_t)gi]", "gbase + (size_t)(gi / TB) * (32 * TB) + gi % TB]" },
    });
}

// Only wider blocks need another stride in the matrix unit's input tensor.
pub fn wideKernel(comptime plain: l.Kernel) l.Kernel {
    var k = plain;
    k.name = "hy41tp_blocks_wide";
    k.body = edits(plain.body, &.{
        .{ 1, "// BLOCKED, 4 bits: the bank is `inBlocks`'s: 32 rows of 64 inputs lie together, 1 KB, and their 32 scales, so a tile's step reads one run and not 32.", "// BLOCKED, 4 bits: number of adjacent groups of 64 inputs per row in one block of 32 rows.\nconstexpr int TB = BLOCKED ? BLOCKED : 1;" },
        .{ 1, "BLOCKED ? k * 1024 : 0", "BLOCKED ? (k / TB) * (1024 * TB) : 0" },
        .{ 1, "BLOCKED ? GS : K", "BLOCKED ? GS * TB : K" },
        .{ 1, "BLOCKED ? 0 : k * GS", "BLOCKED ? (k % TB) * GS : k * GS" },
        .{ 1, "k * 32 + fn + e + 3 * (e & 4)", "(k / TB) * (32 * TB) + (fn + e + 3 * (e & 4)) * TB + k % TB" },
    });
    return k;
}

var gate_kernel: l.Kernel = .{
    .name = "hy41tp_blocks_gate",
    .inputs = &mv.GQMV_GATEUP_INPUTS_AFFINE,
    .outputs = &.{"y"},
    .header = mv.GQMV_AFFINE_HEADER,
    .body = "typedef bfloat T;\n" ++ vectorText(mv.GQMV_GATEUP_SOURCES[0], true, false),
};
var down_kernel: l.Kernel = .{
    .name = "hy41tp_blocks_down",
    .inputs = &.{ "x", "w_q", "scales", "biases", "inds", "K_size", "N_size" },
    .outputs = &.{"y"},
    .header = mv.GQMV_AFFINE_HEADER,
    .body = "typedef bfloat T;\n" ++ vectorText(mv.GQMV_SOURCES[0][1], false, false),
};

pub fn rowKernel(comptime plain: l.Kernel) l.Kernel {
    var k = plain;
    k.name = "hy41tp_blocks_down_row";
    k.body = vectorText(plain.body, false, true);
    return k;
}

// Four adjacent leaves share a lane from four rows up. Match the M5 reduction tree.
fn downFold(slots: c_int) c_int {
    return if (slots >= 4 * 16) 4 else 1;
}

// Null leaves the load's normal policy in force until the first control prompt.
pub var few_rows: ?bool = null;

fn fewGrid(gated: bool, k: c_int, n: c_int, slots: c_int) ?l.Grid {
    if (few_rows == false) return null;
    if (tile_inputs != 64 or slots < 16 or slots > 128 or @rem(slots, 16) != 0) return null;
    if (gated) {
        if (k != 1536 or n != 768) return null;
        const tall: c_int = if (slots == 16) 4 else if (slots == 32) 8 else 16;
        return .{ .grid = .{ 32, n, slots }, .group = 32, .tall = tall };
    }
    if (k != 768 or n != 1536) return null;
    const fold = downFold(slots);
    return .{ .grid = .{ 32, @divExact(n, fold), slots }, .group = 32, .tall = @divExact(16, fold) };
}

var few_gate: l.Kernel = .{
    .name = "hy41tp_few_gate",
    .inputs = &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab" },
    .outputs = &.{"y"},
    .header = mv.GQMV_AFFINE_HEADER,
    .body = @embedFile("kernels/expert_few_gu.metal"),
};
var few_down: l.Kernel = .{
    .name = "hy41tp_few_down",
    .inputs = &.{ "x", "w_q", "scales", "biases", "inds" },
    .outputs = &.{"y"},
    .header = mv.GQMV_AFFINE_HEADER,
    .body = @embedFile("kernels/expert_few_down.metal"),
};

pub fn gateUp(g: *Graph, x: Array, gate: [3]Array, up: [3]Array, twice: Array, n: c_int, limit: c_int) !Array {
    const r, const k = kit.mlx_ops.shape(x)[0..2].*;
    const top = kit.mlx_ops.shape(twice)[1];
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, .bfloat16, std.heap.c_allocator);
    if (fewGrid(true, k, n, r * top)) |at| {
        return (try l.launch(g, &few_gate, &.{ x, gate[0], gate[1], gate[2], up[0], up[1], up[2], twice, table }, at, &.{
            .{ "INNER", k }, .{ "OUTER", n }, .{ "TOPK", top }, .{ "LIMIT", limit },
        }, 1, .{.{ &.{ r, top, n }, .bfloat16 }}))[0];
    }
    return (try l.launch(g, &gate_kernel, &.{ x, gate[0], gate[1], gate[2], up[0], up[1], up[2], twice, table, scalar(k), scalar(n), table, table }, .{ .grid = .{ 32, n, r * top }, .group = 32, .tall = height }, &.{
        .{ "TB", groups(k) }, .{ "GS", 64 }, .{ "BITS", 4 }, .{ "KP", @divExact(k, 8) }, .{ "TOPK", top }, .{ "ONE_ROW", 0 }, .{ "LIMIT", limit }, .{ "GSCALE", 0 }, .{ "USCALE", 0 },
    }, 1, .{.{ &.{ r, top, n }, .bfloat16 }}))[0];
}

// Shared by the one-row warm-up and the few-row path. Preserve the old generic launch on a failed warm-up.
pub fn fewDown(g: *Graph, x: Array, w: l.Packed, ids: Array) !?Array {
    const m = kit.mlx_ops.shape(ids)[0];
    const n = kit.mlx_ops.shape(w.w)[1];
    const k = kit.mlx_ops.shape(w.scales)[2] * 64;
    const at = fewGrid(false, k, n, m) orelse return null;
    return (try l.launch(g, &few_down, &.{ x, w.w, w.scales, w.biases, ids }, at, &.{
        .{ "INNER", k }, .{ "OUTER", n }, .{ "FOLD", downFold(m) },
    }, 1, .{.{ &.{ m, n }, .bfloat16 }}))[0];
}

pub fn down(g: *Graph, x: Array, w: l.Packed, ids: Array) !Array {
    if (@import("experts.zig").down_row_ready) if (try fewDown(g, x, w, ids)) |parts| return parts;
    const m = kit.mlx_ops.shape(ids)[0];
    const n = kit.mlx_ops.shape(w.w)[1];
    const k = kit.mlx_ops.shape(w.scales)[2] * 64;
    return (try l.launch(g, &down_kernel, &.{ x, w.w, w.scales, w.biases, ids, scalar(k), scalar(n) }, .{ .grid = .{ 32, n, m }, .group = 32, .tall = height }, &.{ .{ "TB", groups(k) }, .{ "GS", 64 }, .{ "BITS", 4 }, .{ "ACT2", 0 } }, 1, .{.{ &.{ m, n }, .bfloat16 }}))[0];
}

// Both constructors start at a multiple of 32 rows, including the up half. The largest loader slice is 64
// values, aligned to its own width, so no thread's contiguous run of words crosses a block boundary.
pub const header = edits(mm.NAX_HEADER, &.{
    .{ 2, "w_off * (K * kBits / 8) +\n                                   col * kBits / 8", "(w_off / 32) * 32 * (K / 2) + (w_off % 32) * (32 * HY_TB)" },
    .{ 2, "q.advance(w_off * (K / Q::kGroup));", "q.advance((w_off / 32) * 32 * (K / 64) + (w_off % 32) * HY_TB);" },
    .{ 2, "src + kb * (G::kBK * kBits / 32)", "src + ((kb * G::kBK + col) / (64 * HY_TB)) * (256 * HY_TB) + ((kb * G::kBK + col) % (64 * HY_TB)) / 8" },
    .{ 2, "q.params((kb * G::kBK + col + g * kGV) / Q::kGroup)", "q.params(((kb * G::kBK + col + g * kGV) / (64 * HY_TB)) * (32 * HY_TB) + ((kb * G::kBK + col + g * kGV) / 64) % HY_TB)" },
});

fn Readers(comptime tb: c_int) type {
    return struct {
        const prefix = std.fmt.comptimePrint("#define HY_TB {d}\n", .{tb});
        var pair_kernel: l.Kernel = .{
            .name = "hy41tp_blocks_sorted_pair" ++ std.fmt.comptimePrint("{d}", .{tb}),
            .inputs = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "row_wt" },
            .outputs = &.{"y"},
            .header = prefix ++ header ++ source("kernels/moe/gather_qmm_nax_mapped_header.metal"),
            .body = "typedef bfloat T;\n" ++ source("kernels/moe/gather_qmm_nax_mapped.metal"),
        };
        var sorted_kernel: l.Kernel = .{
            .name = "hy41tp_blocks_sorted_down" ++ std.fmt.comptimePrint("{d}", .{tb}),
            .inputs = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" },
            .outputs = &.{"y"},
            .header = prefix ++ header,
            .body = "typedef bfloat T;\n" ++ source("kernels/moe/gather_qmm_nax.metal"),
        };
    };
}

// The kit's guards are private. Exercise them through its public reader, comparing a small generated
// bank against the new reader once per specialization. No part of a model or its graph is cached.
const Check = struct { plan: mm.Plan, paired: bool, tb: c_int, align_k: bool, align_n: bool, limit: c_int };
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
    const got = try launch(&g, x, if (key.tb == 1) try @import("experts.zig").inBlocks(&g, w) else try @import("experts.zig").onlyBlocks(&g, w), ids, row, table, key.limit, key);
    const same = try g.call(mlx.mlx_array_equal, .{ try g.call(mlx.mlx_view, .{ want, .uint16 }), try g.call(mlx.mlx_view, .{ got, .uint16 }), false });
    try kit.mlx_ops.eval(same);
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, same));
    return ok;
}

pub fn sorted(g: *Graph, only: bool, x: Array, w: l.Packed, ids: Array, row: ?Array, table: Array, limit: c_int) !?Array {
    if (!mm.promptSupported(x, w.w, w.scales, w.biases, ids, 4, 64, false, row)) return null;
    if (row != null and !l.is(table, .bfloat16, &.{65536})) return null;
    const paired = row != null;
    const e, const width, _ = kit.mlx_ops.shape(w.w)[0..3].*;
    const n = if (paired) @divExact(width, 2) else width;
    const k = kit.mlx_ops.shape(x)[2];
    const m = kit.mlx_ops.shape(ids)[0];
    const p = mm.plan(m, e, k, n, paired);
    const key: Check = .{ .plan = p, .paired = paired, .tb = if (only) groups(k) else 1, .align_k = @rem(k, p.bk) == 0, .align_n = @rem(n, 64) == 0, .limit = limit };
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
    return try launch(g, x, w, ids, row, table, limit, key);
}

/// Whether the matrix unit reads the packed codes of a prompt's experts, in calls of up to `codes_rows` rows. Else threads unpack them first. The two
/// round differently.
pub var codes = false;
pub const codes_rows = 2560;
const codes_slots = 64;

var codes_kernel: l.Kernel = .{
    .name = "hy41tp_expert_codes",
    .inputs = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "sigtab", "rmap", "words", "low" },
    .outputs = &.{"y"},
    .header = @import("experts.zig").nax_header ++ expert_words.header,
    .body = @embedFile("kernels/expert_codes.metal"),
};

/// The parts of the sorted slots `ids` from both products, BF16 `[S, 1, k]`: `x` `[R, 1, k]` by `pair`, an expert's gate and up rows, and that by
/// `back`. Banks in blocks of 64 inputs. `both`: their scales and biases in one word each, same numbers.
pub fn coded(g: *Graph, x: Array, pair: l.Packed, back: l.Packed, both: ?expert_words.Pair, ids: Array, row: Array, table: Array, limit: c_int) !Array {
    comptime std.debug.assert(tile_inputs == 64);
    const e, const width, _ = kit.mlx_ops.shape(pair.w)[0..3].*;
    const k = kit.mlx_ops.shape(x)[2];
    const n = @divExact(width, 2);
    const m = kit.mlx_ops.shape(ids)[0];
    const t = try mm.scanTiles(ids, m, e, codes_slots, g.s);
    defer t.deinit();
    const tall = codes_slots / 16;
    // Two arrays that the text does not read without WORDS.
    const none: expert_words.Words = .{ .words = ids, .low = t.count, .apart = 0 };
    const one = if (both) |b| [_]expert_words.Words{ b.gate_up, b.down } else [_]expert_words.Words{ none, none };
    var act = x;
    for ([_]l.Packed{ pair, back }, [_][2]c_int{ .{ k, n }, .{ n, k } }, [_]c_int{ 32, 64 }, one, 0..) |p, by, wide, w, i| {
        const at: l.Grid = .{ .grid = .{ @divExact(by[1], wide) * 32, t.max_tiles, tall }, .group = 32, .deep = tall };
        const ints = [_]l.Int{ .{ "K", by[0] }, .{ "N", by[1] }, .{ "GATED", @intFromBool(i == 0) }, .{ "LIMIT", limit }, .{ "TALL", tall }, .{ "DEEP", 1 }, .{ "WORDS", @intFromBool(both != null) }, .{ "APART", @intFromBool(w.apart > 0) } };
        act = (try l.launch(g, &codes_kernel, &.{ act, p.w, p.scales, p.biases, t.tiles, t.count, table, row, w.words, w.low }, at, &ints, 1, .{.{ &.{ m, 1, by[1] }, .bfloat16 }}))[0];
    }
    return act;
}

// As the kit's mmConfig for affine 4-bit prompt calls. A paired bank has the up half behind the gate.
fn launch(g: *Graph, x: Array, w: l.Packed, ids: Array, row: ?Array, table: Array, limit: c_int, key: Check) !Array {
    const p = key.plan;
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
        return (try l.launch(g, if (key.tb == 1) &Readers(1).pair_kernel else &Readers(tile_inputs / 64).pair_kernel, &args, at, &both, 1, out))[0];
    }
    const params = try g.fromSlice(i32, &.{ width, k }, &.{2});
    return (try l.launch(g, if (key.tb == 1) &Readers(1).sorted_kernel else &Readers(tile_inputs / 64).sorted_kernel, &.{ x, w.w, w.scales, w.biases, t.tiles, t.count, params }, at, &ints, 1, out))[0];
}

test "hy41_tp few rows: whole rank tiles cover every slot and leave other input strides alone" {
    const t = std.testing;
    for ([_][2]c_int{ .{ 1536, 768 }, .{ 768, 1536 } }) |shape| {
        const k, const n = shape;
        const gated = k == 1536;
        try t.expect(fewGrid(!gated, k, n, 16) == null);
        for ([_]c_int{ 0, 15, 17, 144 }) |slots| try t.expect(fewGrid(gated, k, n, slots) == null);
        for (1..9) |r| {
            const slots = @as(c_int, @intCast(r)) * 16;
            const at = fewGrid(gated, k, n, slots) orelse return error.RankShapeDeclined;
            try t.expectEqual(32, at.group);
            try t.expectEqual(32, at.grid[0]);
            const fold: c_int = if (k == 768 and r >= 4) 4 else 1;
            const tall: c_int = if (k == 768) (if (r >= 4) 4 else 16) else if (r == 1) 4 else if (r == 2) 8 else 16;
            try t.expectEqual(tall, at.tall);
            try t.expectEqual(n, at.grid[1] * fold);
            try t.expectEqual(slots, at.grid[2]);
            try t.expectEqual(0, @rem(at.grid[1], at.tall));
            try t.expect(at.tall > 0 and at.tall <= 32);
            try t.expect(fewGrid(gated, k - 64, n, slots) == null);
            try t.expect(fewGrid(gated, k, n - 32, slots) == null);
        }
    }
}
