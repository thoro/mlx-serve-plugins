//! The experts' products from a pack without loss, 12 bits a number: 1 to 8 rows by vectors, more by the round's plan, a prompt's by its sorted tiles.
//! Nothing calls them yet: `experts.half` takes them once the loader hands over `Bank`s (`packed12.zig`).

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const experts = @import("experts.zig");
const mm = kit.blocks.moe.gather_qmm_nax;
const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;
const topk = experts.topk;

/// A bank `[experts, rows, k]` as the kernels read it. A number is its BF16 sign and mantissa in a byte and a code of 4 bits, the exponent
/// less `base`; code 15 marks an outlier, which keeps its true sign and mantissa in the byte and stands whole in the list.
pub const Bank = struct {
    /// U8 `[experts, rows / 32, k / 64, 2048]`: blocks of 32 rows by 64 inputs, row after row.
    sign_mant: Array,
    /// U8 `[experts, rows / 32, k / 64, 1024]`: two codes a byte, the first in the low half.
    exps: Array,
    /// U32 `[experts * rows + 1]`: where the outliers of each ROW of the matrix begin in the list; the last entry is their count.
    offsets: Array,
    /// U32 `[count + 1]`: an outlier's input, ascending within its row.
    cols: Array,
    /// BF16 `[count + 1]`: its number.
    escapes: Array,
    /// At most 239, so that a code of 15 is still a finite exponent.
    base: c_int,
};

var few_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_few",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "inds", "sigtab" },
    .outputs = &.{"y"},
    .body = @embedFile("kernels/expert12_few.metal"),
};

const tile_text = @embedFile("kernels/expert12_tile.metal");
var tile_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_tile",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "ids", "lim", "plan" },
    .outputs = &.{"out"},
    .body = tile_text,
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

const plan_pass =
    \\  const uint s0 = plan[1 + v], all = plan[2 + v] - s0;
    \\  const device uint* slots = plan + 2 + S + s0;
    \\  const uint eid = ids[slots[0]];
    \\  const auto slot_of = [&](uint j) { return slots[j]; };
    \\  const auto row_of = [&](uint slot) { return GATED ? slot / TOPK : slot; };
;
/// A tile of `gather_qmm_nax.scanTiles`: its first sorted slot, its expert, its slots. The slots lie in a row, and `rmap` names a slot's row of `x`.
const sorted_pass =
    \\  const uint4 tile = ((const device uint4*)tiles)[v];
    \\  const uint all = tile.z, eid = tile.y;
    \\  const auto slot_of = [&](uint j) { return tile.x + j; };
    \\  const auto row_of = [&](uint slot) { return GATED ? rmap[slot] : slot; };
;
/// The same text over a prompt's sorted tiles.
var sorted_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_sorted",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "tiles", "tile_count", "lim", "rmap" },
    .outputs = &.{"out"},
    .body = l.edited(l.edited(tile_text, "const uint S = ids_shape[0] * TOPK, passes = plan[0];  // PASSES", "const uint passes = tile_count[0];  // PASSES"), plan_pass, sorted_pass),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};
/// Slots of an expert that share an unpacked tile in a prompt's pass: four SIMD groups a threadgroup.
const sorted_rows = 64;
/// Threadgroups of a prompt's launch, each takes every 320th item: four a core of an M5 Ultra. Not timed yet.
const sorted_groups = 320;

const stream = @import("expert_blocks.zig");
/// The lines of `expert_stream.metal` that make its loader of 4-bit codes, and this pack's loader in their place.
const stream_codes =
    \\Q gate{scales, biases}, up{scales, biases};
    \\gate.advance(row0 * (K / 64));
    \\const size_t row1 = GATED ? row0 + N : row0;
    \\up.advance(row1 * (K / 64));
    \\const device uchar* codes = (const device uchar*)w;
    \\TileLoader<Q, G, GATED> loader(codes + row0 * (K / 2), codes + row1 * (K / 2), K, gate, up, loads ? thread_at : 0);
;
const stream_pack =
    \\const size_t row1 = GATED ? row0 + N : row0;
    \\Loader12<G, GATED, BASE, LANES> loader(sign_mant, exps, offsets, cols, escapes, row0, row1, K, loads ? thread_at : 0);
;
const stream_header = "#define HY_TB 1\n" ++ stream.header ++ kit.mlx_kernels.source("kernels/moe/gather_qmm_nax_mapped_header.metal") ++ @embedFile("kernels/expert_feed.metal") ++
    @embedFile("kernels/expert12_loader.metal");
/// `expert_stream.metal`'s frame over this pack: a tile of 96 slots by 64 outputs a group and one unpacked weight tile of 128 inputs in
/// threadgroup memory, which the matrix unit reads itself while the loader threads fetch the next step's bytes. Both launches of a layer against
/// `sorted_kernel`, cold on an M5 Ultra (30 Dec): 4,074 us for 6,850 at 2,048 rows, 3,118 for 4,668 at 1,024, 2,558 for 3,565 at 512.
var stream_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_stream",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "tiles", "tile_count", "sigtab", "rmap" },
    .outputs = &.{"y"},
    .header = stream_header,
    .body = l.edited(@embedFile("kernels/expert_stream.metal"), stream_codes, stream_pack),
};

/// 1 to 8 rows of 16 slots, a SIMD group an output: `expert_blocks.fewGrid`'s grid for gate and up.
fn fewGrid(k: c_int, n: c_int, slots: c_int) ?l.Grid {
    if (slots < topk or slots > 8 * topk or @rem(slots, topk) != 0 or @rem(k, 256) != 0 or @rem(n, 32) != 0) return null;
    return .{ .grid = .{ 32, n, slots }, .group = 32, .tall = if (slots == topk) 4 else if (slots == 2 * topk) 8 else 16 };
}

fn few(g: *Graph, x: Array, b: *const Bank, ids: Array, at: l.Grid, k: c_int, n: c_int, gated: bool, limit: c_int, out: []const c_int) !Array {
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, .bfloat16, std.heap.c_allocator);
    return (try l.launch(g, &few_kernel, &.{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, ids, table }, at, &.{
        .{ "INNER", k }, .{ "OUTER", n }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(gated) }, .{ "LIMIT", limit }, .{ "BASE", b.base },
    }, 1, .{.{ out, .bfloat16 }}))[0];
}

/// Gate and up of the rows `x` BF16 `[r, k]` for the picks `ids` U32 `[r, 16]`, clamped and through SiLU: `[r, 16, n]`. `b`'s rows are an
/// expert's `n` gate rows, then its `n` up rows. Null where the vectors do not serve.
pub fn fewGateUp(g: *Graph, x: Array, b: *const Bank, ids: Array, n: c_int, limit: c_int) !?Array {
    const r, const k = shape(x)[0..2].*;
    const at = fewGrid(k, n, r * topk) orelse return null;
    return try few(g, x, b, ids, at, k, n, true, limit, &.{ r, topk, n });
}

/// Each slot's row `x` BF16 `[m, k]` times the `n` rows of its expert `ids` U32 `[m]`: `[m, n]`.
pub fn fewDown(g: *Graph, x: Array, b: *const Bank, ids: Array, n: c_int) !?Array {
    const m, const k = shape(x)[0..2].*;
    const at = fewGrid(k, n, m) orelse return null;
    return try few(g, x, b, ids, at, k, n, false, 0, &.{ m, n });
}

/// One product by the plan `by` (`experts.plan` of `ids` U32 `[r, 16]`): `x` is `[r, k]` where `gated`, else a row for each slot.
pub fn product(g: *Graph, x: Array, b: *const Bank, ids: Array, by: Array, n: c_int, gated: bool, limit: f32) !Array {
    const r = shape(ids)[0];
    const k = shape(x)[1];
    const tiles: c_int = if (gated) 2 else 1;
    const bank = @divExact(shape(b.offsets)[0] - 1, tiles * n);
    const lim = try g.fromSlice(f32, &.{limit}, &.{1});
    return (try l.launch(g, &tile_kernel, &.{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, ids, lim, by }, .{
        .grid = .{ experts.itemsOf(.{ .r = r, .k = k, .n = n, .experts = bank }, n) * 32, 1, 1 },
        .group = 32,
    }, &.{ .{ "K", k }, .{ "N", n }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(gated) }, .{ "BASE", b.base }, .{ "SGS", 1 } }, 1, .{.{ &.{ r * topk, n }, .bfloat16 }}))[0];
}

/// One product over a prompt's slots sorted by expert, as `expert_blocks.sorted` takes them: `ids` U32 `[m]` ascending; `x` BF16 `[.., k]`, of
/// which `row` U32 `[m]` names each slot's row (gate and up), or a row a sorted slot (down, `row` null). `[m, 1, n]` in the sorted order.
pub fn sorted(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32) !Array {
    const m = shape(ids)[0];
    const sh = shape(x);
    const k = sh[sh.len - 1];
    const tiles: c_int = if (row != null) 2 else 1;
    const made = try mm.scanTiles(ids, m, @divExact(shape(b.offsets)[0] - 1, tiles * n), sorted_rows, g.s);
    defer made.deinit();
    const lim = try g.fromSlice(f32, &.{limit}, &.{1});
    return (try l.launch(g, &sorted_kernel, &.{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, made.tiles, made.count, lim, row orelse ids }, .{
        .grid = .{ sorted_groups * sorted_rows * 2, 1, 1 },
        .group = sorted_rows * 2,
    }, &.{ .{ "K", k }, .{ "N", n }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(row != null) }, .{ "BASE", b.base }, .{ "SGS", sorted_rows / 16 } }, 1, .{.{ &.{ m, 1, n }, .bfloat16 }}))[0];
}

/// Slots of a tile of `streamed`, as the 4-bit stream's.
const stream_rows = 96;

/// Whether a prompt's `m` sorted slots over `e` experts go by `streamed`: 12 to 128 slots an expert, which are 385 to 4,096 rows over 512
/// experts, inputs in whole steps of 128, outputs in whole tiles of 64, and a whole `limit`, which that frame's activation holds as a
/// constant. The 4-bit stream begins at 28 slots because the kit's small steps win below; this pack has only `sorted` there, and both
/// launches of a layer took 28 to 29 % less than `sorted`'s at 400, 512, 640 and 768 rows as well (M5 Ultra, cold, 30 Dec). Past 2,048
/// rows it has not been timed.
pub fn streams(m: c_int, e: c_int, k: c_int, n: c_int, limit: f32) bool {
    const each = @divTrunc(m, e);
    return each >= 12 and each <= 128 and @rem(k, 128) == 0 and @rem(n, 64) == 0 and limit >= 1 and limit == @floor(limit);
}

/// `sorted` in `expert_stream.metal`'s frame, where `streams` says so: the same arguments, the same `[m, 1, n]`. The words are those of
/// that frame over the same rows as plain BF16. The down product has `sorted`'s words; gate and up take the frame's activation, the SiLU
/// table of the 4-bit launches at these widths, where `sorted` has its own.
pub fn streamed(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32) !Array {
    const width = if (row != null) 2 * n else n;
    return streamedBy(g, x, b, ids, row, n, limit, lanesAt(shape(ids)[0], @divExact(shape(b.offsets)[0] - 1, width)));
}

/// Which of the loader's two forms unpacks: two numbers a 32-bit lane from 24 slots an expert (768 rows over 512 experts), where it is the
/// quicker one; below it the form of the sorted tiles. The same words.
fn lanesAt(m: c_int, e: c_int) bool {
    return @divTrunc(m, e) >= 24;
}

/// `streamed` with the loader's form named: each form is a text of its own, so a warm-up launches both.
pub fn streamedBy(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32, lanes: bool) !Array {
    const m = shape(ids)[0];
    const sh = shape(x);
    const k = sh[sh.len - 1];
    const width = if (row != null) 2 * n else n;
    const made = try mm.scanTiles(ids, m, @divExact(shape(b.offsets)[0] - 1, width), stream_rows, g.s);
    defer made.deinit();
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, .bfloat16, std.heap.c_allocator);
    // The kit's grid of 32 tiles a line: a group of threads for each tile and each 64 of the outputs.
    const deep = @divExact(stream_rows, 32);
    const at: l.Grid = .{ .grid = .{ 32 * 32, @divTrunc(made.max_tiles + 31, 32) * @divExact(width, 64) * 2, deep }, .group = 32, .tall = 2, .deep = deep };
    // The down pass has its rows sorted already and does not read `rmap`.
    const ints = [_]l.Int{ .{ "K", k }, .{ "N", n }, .{ "GATED", @intFromBool(row != null) }, .{ "LIMIT", @intFromFloat(limit) }, .{ "BM", stream_rows }, .{ "GX", 32 }, .{ "BASE", b.base }, .{ "LANES", @intFromBool(lanes) } };
    const args = [_]Array{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, made.tiles, made.count, table, row orelse ids };
    return (try l.launch(g, &stream_kernel, &args, at, &ints, 1, .{.{ &.{ m, 1, n }, .bfloat16 }}))[0];
}

/// One product of a prompt by the faster launch for its width: `streamed` where `streams`, else `sorted`.
pub fn prompt(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32) !Array {
    const sh = shape(x);
    const e = @divExact(shape(b.offsets)[0] - 1, if (row != null) 2 * n else n);
    return if (streams(shape(ids)[0], e, sh[sh.len - 1], n, limit)) streamed(g, x, b, ids, row, n, limit) else sorted(g, x, b, ids, row, n, limit);
}

/// Both products over the latent rows `x` BF16 `[r, k]`: each slot's part, `[r * 16, k]`, as `experts.passes` gives it.
pub fn passes(g: *Graph, x: Array, gate_up: *const Bank, down: *const Bank, ids: Array, by: Array, n: c_int, limit: f32) !Array {
    return product(g, try product(g, x, gate_up, ids, by, n, true, limit), down, ids, by, shape(x)[1], false, limit);
}

// ── tests ──

const t = std.testing;
const tk = @import("testkit.zig");
const mlx = kit.mlx;
const spec = kit.testing.kernel_contract.spec;

/// A made-up bank on the host: its numbers, and the same numbers as the kernels read them.
const Made = struct {
    rows: usize,
    k: usize,
    numbers: []u16,
    sign_mant: []u8,
    exps: []u8,
    offsets: []u32,
    cols: []u32,
    escapes: []u16,

    const base = 109;
    /// Zeros, a number below the window and one above it, the smallest number.
    const strange = [_]u16{ 0, 0x8000, 60 << 7 | 0x33, (base + 15) << 7 | 0x8055, 1, 108 << 7 | 0x807f };

    /// `count` experts of `rows` by `k`. Outliers: each row's first and last number where `row % 5 == 0`, both sides of a block's edge,
    /// 70 in a run (more than a SIMD group has lanes), and one in about 700 anywhere.
    fn init(host: *tk.Host, count: usize, rows: usize, k: usize) !Made {
        const m: Made = .{
            .rows = rows,
            .k = k,
            .numbers = try host.alloc(u16, count * rows * k),
            .sign_mant = try host.alloc(u8, count * rows * k),
            .exps = try host.alloc(u8, count * rows * k / 2),
            .offsets = try host.alloc(u32, count * rows + 1),
            .cols = undefined,
            .escapes = undefined,
        };
        const r = host.prng.random();
        for (m.numbers, 0..) |*v, i| {
            const bits = r.int(u32);
            v.* = @intCast((bits & 0x807f) | (base + (bits >> 16) % 15) << 7);
            const row = i / k % rows;
            const col = i % k;
            const planted = (row % 5 == 0 and (col == 0 or col == k - 1)) or (row % 32 == 31 and (col == 63 or col == 64)) or (row == 7 and col >= 100 and col < 170);
            if (planted or (bits >> 8 & 0xff == 0 and (bits >> 20) % 3 == 0)) v.* = strange[(bits >> 24) % strange.len];
        }
        @memset(m.exps, 0);
        var list: std.ArrayList(u32) = .empty;
        var whole: std.ArrayList(u16) = .empty;
        const a = host.arena.allocator();
        for (m.numbers, 0..) |v, i| {
            const row = i / k;
            const col = i % k;
            if (col == 0) m.offsets[row] = @intCast(list.items.len);
            const exponent: i32 = v >> 7 & 0xff;
            const out = exponent < base or exponent > base + 14;
            const code: u8 = if (out) 15 else @intCast(exponent - base);
            // Block (row / 32, col / 64) of the expert, in it row by row.
            const block = (row / 32) * (k / 64) + col / 64;
            const in_block = (row % 32) * 64 + col % 64;
            m.sign_mant[block * 2048 + in_block] = @intCast((v >> 8 & 0x80) | (v & 0x7f));
            m.exps[block * 1024 + in_block / 2] |= code << @intCast(4 * (in_block % 2));
            if (out) {
                try list.append(a, @intCast(col));
                try whole.append(a, v);
            }
        }
        m.offsets[count * rows] = @intCast(list.items.len);
        try list.append(a, 0);
        try whole.append(a, 0);
        var made = m;
        made.cols = list.items;
        made.escapes = whole.items;
        return made;
    }

    fn at(m: *const Made, row: usize, col: usize) f64 {
        return spec.fromBf16(m.numbers[row * m.k + col]);
    }

    fn dot(m: *const Made, row: usize, x: []const f64) f64 {
        var sum: f64 = 0;
        for (x, 0..) |v, j| sum += v * m.at(row, j);
        return sum;
    }

    fn bank(m: *const Made, g: *Graph) !Bank {
        const blocks: c_int = @intCast(m.numbers.len / 2048);
        return .{
            .sign_mant = try g.adopt(mlx.mlx_array_new_data(m.sign_mant.ptr, &[2]c_int{ blocks, 2048 }, 2, .uint8)),
            .exps = try g.adopt(mlx.mlx_array_new_data(m.exps.ptr, &[2]c_int{ blocks, 1024 }, 2, .uint8)),
            .offsets = try g.fromSlice(u32, m.offsets, &.{@intCast(m.offsets.len)}),
            .cols = try g.fromSlice(u32, m.cols, &.{@intCast(m.cols.len)}),
            .escapes = try g.adopt(mlx.mlx_array_new_data(m.escapes.ptr, &[1]c_int{@intCast(m.escapes.len)}, 1, .bfloat16)),
            .base = base,
        };
    }
};

const bank_size = 20;
const inner = 512;
const outer = 256;
const clamp_at = 10;

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// How many of `got`'s words are not the BF16 number nearest to `want`'s.
fn misses(got: []const u16, want: []const f64) usize {
    var count: usize = 0;
    for (got, want) |u, w| count += @intFromBool(u != spec.toBf16(@floatCast(w)));
    return count;
}

fn picks(host: *tk.Host, rows: usize) ![]u32 {
    const ids = try host.alloc(u32, rows * topk);
    var order: [bank_size]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    for (0..rows) |r| {
        host.prng.random().shuffle(u32, &order);
        @memcpy(ids[r * topk ..][0..topk], order[0..topk]);
    }
    return ids;
}

test "hy41_tp lossless: a made-up bank lists every number that has no code, row by row" {
    var host = tk.Host.init(12);
    defer host.deinit();
    const m = try Made.init(&host, 3, 64, 256);
    var listed: usize = 0;
    for (m.numbers, 0..) |v, i| {
        const row = i / m.k;
        const exponent: i32 = v >> 7 & 0xff;
        if (exponent >= Made.base and exponent <= Made.base + 14) continue;
        try t.expect(listed >= m.offsets[row] and listed < m.offsets[row + 1]);
        try t.expectEqual(i % m.k, m.cols[listed]);
        try t.expectEqual(v, m.escapes[listed]);
        listed += 1;
    }
    try t.expectEqual(listed, m.offsets[3 * 64]);
    // The run of 70 in row 7 is there, and rows without any.
    try t.expect(m.offsets[8] - m.offsets[7] >= 70);
    var none: usize = 0;
    for (m.offsets[0 .. 3 * 64], m.offsets[1..]) |from, to| none += @intFromBool(from == to);
    try t.expect(none > 0);
}

test "hy41_tp gpu lossless: 1 to 8 rows from 12 bits give the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(12);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    for ([_]usize{ 1, 3, 8 }) |rows| {
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        const ids = try picks(&host, rows);
        const x = try host.normal(rows * inner, 1);
        const act = try host.normal(rows * topk * outer, 1);
        const gu = try gate_up.bank(&g);
        const dn = try down.bank(&g);
        const ids_array = try g.fromSlice(u32, ids, &.{ r, topk });
        const slots = try g.fromSlice(u32, ids, &.{r * topk});
        const got_act = try tk.words(&g, (try fewGateUp(&g, try tk.bf16Array(&g, x, &.{ r, inner }), &gu, ids_array, outer, clamp_at)) orelse return error.Declined);
        const got = try tk.words(&g, (try fewDown(&g, try tk.bf16Array(&g, act, &.{ r * topk, outer }), &dn, slots, inner)) orelse return error.Declined);

        const want_act = try host.alloc(f64, got_act.len);
        const want = try host.alloc(f64, got.len);
        const wide = try host.alloc(f64, inner);
        for (ids, 0..) |e, slot| {
            for (wide, x[slot / topk * inner ..][0..inner]) |*o, v| o.* = v;
            for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
                o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
            for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
            for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
        }
        // Gate and up round to BF16 before the activation. The down product is the sum itself: nearly every word is the nearest BF16 number.
        try t.expect(tk.distance(got_act, want_act) < 0.01);
        try t.expect(tk.distance(got, want) < 0.002);
        try t.expect(misses(got, want) * 100 < got.len);

        // Without the lines behind the loop a row with outliers is wrong.
        const own = few_kernel;
        defer few_kernel = own;
        few_kernel = try host.faulty(&own, "j < end; j += 32", "j < 0; j += 32");
        const bad = try tk.words(&g, (try fewDown(&g, try tk.bf16Array(&g, act, &.{ r * topk, outer }), &dn, slots, inner)) orelse return error.Declined);
        try t.expect(misses(bad, want) * 100 > bad.len);
    }
}

test "hy41_tp gpu lossless: the round's plan from 12 bits gives the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(13);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    for ([_]usize{ 2, 17, 40 }) |rows| {
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        const ids = try picks(&host, rows);
        const x = try host.normal(rows * inner, 1);
        const act = try host.normal(rows * topk * outer, 1);
        const gu = try gate_up.bank(&g);
        const dn = try down.bank(&g);
        const ids_array = try g.fromSlice(u32, ids, &.{ r, topk });
        const by = try experts.plan(&g, ids_array, r, bank_size);
        const x_array = try tk.bf16Array(&g, x, &.{ r, inner });
        const act_array = try tk.bf16Array(&g, act, &.{ r * topk, outer });
        const got_act = try tk.words(&g, try product(&g, x_array, &gu, ids_array, by, outer, true, clamp_at));
        const got = try tk.words(&g, try product(&g, act_array, &dn, ids_array, by, inner, false, clamp_at));
        const both = try tk.words(&g, try passes(&g, x_array, &gu, &dn, ids_array, by, outer, clamp_at));

        const want_act = try host.alloc(f64, got_act.len);
        const want = try host.alloc(f64, got.len);
        const want_both = try host.alloc(f64, got.len);
        const wide = try host.alloc(f64, inner);
        for (ids, 0..) |e, slot| {
            for (wide, x[slot / topk * inner ..][0..inner]) |*o, v| o.* = v;
            for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
                o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
            for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
            for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
            for (wide[0..outer], got_act[slot * outer ..][0..outer]) |*o, v| o.* = spec.fromBf16(v);
            for (want_both[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
        }
        try t.expect(tk.distance(got_act, want_act) < 0.002);
        try t.expect(tk.distance(got, want) < 0.002);
        try t.expect(misses(got, want) * 100 < got.len);
        // The second product reads the first one's BF16 words.
        try t.expect(misses(both, want_both) * 100 < both.len);

        // Without the cursor a row with outliers is wrong.
        const own = tile_kernel;
        defer tile_kernel = own;
        tile_kernel = try host.faulty(&own, "while (at[t] < end[t] && ", "while (at[t] > end[t] && ");
        const bad = try tk.words(&g, try product(&g, act_array, &dn, ids_array, by, inner, false, clamp_at));
        try t.expect(misses(bad, want) * 100 > bad.len);
    }
}

test "hy41_tp gpu lossless: a prompt's sorted tiles from 12 bits give the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(14);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    // 80 slots an expert: a tile of 64 and one of 16, which three of the four SIMD groups sit out.
    const rows = 100;
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const ids = try picks(&host, rows);
    const by_expert = try host.alloc(u32, ids.len);
    const from_row = try host.alloc(u32, ids.len);
    var count: usize = 0;
    for (0..bank_size) |e| for (ids, 0..) |id, slot| if (id == e) {
        by_expert[count] = id;
        from_row[count] = @intCast(slot / topk);
        count += 1;
    };
    const x = try host.normal(rows * inner, 1);
    const act = try host.normal(ids.len * outer, 1);
    const gu = try gate_up.bank(&g);
    const dn = try down.bank(&g);
    const m: c_int = @intCast(ids.len);
    const sorted_ids = try g.fromSlice(u32, by_expert, &.{m});
    const act_array = try tk.bf16Array(&g, act, &.{ m, 1, outer });
    const got_act = try tk.words(&g, try sorted(&g, try tk.bf16Array(&g, x, &.{ rows, 1, inner }), &gu, sorted_ids, try g.fromSlice(u32, from_row, &.{m}), outer, clamp_at));
    const got = try tk.words(&g, try sorted(&g, act_array, &dn, sorted_ids, null, inner, clamp_at));

    const want_act = try host.alloc(f64, got_act.len);
    const want = try host.alloc(f64, got.len);
    const wide = try host.alloc(f64, inner);
    for (by_expert, from_row, 0..) |e, row, slot| {
        for (wide, x[row * inner ..][0..inner]) |*o, v| o.* = v;
        for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
            o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
        for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
        for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
    }
    try t.expect(tk.distance(got_act, want_act) < 0.002);
    try t.expect(tk.distance(got, want) < 0.002);
    try t.expect(misses(got, want) * 100 < got.len);

    // Without the cursor's write a row with outliers is wrong.
    const own = sorted_kernel;
    defer sorted_kernel = own;
    sorted_kernel = try host.faulty(&own, "if (col / 4 / PART == int(sg)) to[col]", "if (col / 4 / PART > 64) to[col]");
    const bad = try tk.words(&g, try sorted(&g, act_array, &dn, sorted_ids, null, inner, clamp_at));
    try t.expect(misses(bad, want) * 100 > bad.len);
}

test "hy41_tp lossless: a prompt of 385 to 4,096 rows takes the stream's frame, with a whole limit" {
    for ([_]struct { c_int, bool }{ .{ 383, false }, .{ 385, true }, .{ 895, true }, .{ 2048, true }, .{ 4096, true }, .{ 4128, false } }) |c| {
        try t.expectEqual(c[1], streams(16 * c[0], 512, 1536, 768, 10));
        try t.expectEqual(c[1], streams(16 * c[0], 512, 768, 1536, 10));
    }
    try t.expect(!streams(16 * 2048, 512, 1536, 768, 9.5) and !streams(16 * 2048, 512, 1536, 768, 0) and !streams(16 * 2048, 512, 1600, 768, 10) and !streams(16 * 2048, 512, 1536, 760, 10));
}

test "hy41_tp gpu lossless: a prompt's tiles in the stream's frame from 12 bits give the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(15);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    // About 120 slots an expert: a tile of 96 and a short one, whose last rows no thread multiplies.
    const rows = 150;
    try t.expect(streams(rows * topk, bank_size, inner, outer, clamp_at) and streams(rows * topk, bank_size, outer, inner, clamp_at));
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const ids = try picks(&host, rows);
    const by_expert = try host.alloc(u32, ids.len);
    const from_row = try host.alloc(u32, ids.len);
    var count: usize = 0;
    for (0..bank_size) |e| for (ids, 0..) |id, slot| if (id == e) {
        by_expert[count] = id;
        from_row[count] = @intCast(slot / topk);
        count += 1;
    };
    const x = try host.normal(rows * inner, 1);
    const act = try host.normal(ids.len * outer, 1);
    const gu = try gate_up.bank(&g);
    const dn = try down.bank(&g);
    const m: c_int = @intCast(ids.len);
    const sorted_ids = try g.fromSlice(u32, by_expert, &.{m});
    const act_array = try tk.bf16Array(&g, act, &.{ m, 1, outer });
    const x_array = try tk.bf16Array(&g, x, &.{ rows, 1, inner });
    const rmap = try g.fromSlice(u32, from_row, &.{m});
    // 120 slots an expert take the loader's lanes; the other form is asked for by name below.
    try t.expect(lanesAt(m, bank_size) and !lanesAt(16 * 640, 512) and lanesAt(16 * 768, 512));
    const got_act = try tk.words(&g, try prompt(&g, x_array, &gu, sorted_ids, rmap, outer, clamp_at));
    const got = try tk.words(&g, try prompt(&g, act_array, &dn, sorted_ids, null, inner, clamp_at));

    const want_act = try host.alloc(f64, got_act.len);
    const want = try host.alloc(f64, got.len);
    const wide = try host.alloc(f64, inner);
    for (by_expert, from_row, 0..) |e, row, slot| {
        for (wide, x[row * inner ..][0..inner]) |*o, v| o.* = v;
        for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
            o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
        for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
        for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
    }
    // Gate and up round to BF16 before the table's activation. The down product is the sum itself.
    try t.expect(tk.distance(got_act, want_act) < 0.01);
    try t.expect(tk.distance(got, want) < 0.002);
    try t.expect(misses(got, want) * 100 < got.len);
    // The down product has the words of the sorted tiles, each one: the same sums in the same order.
    try t.expectEqualSlices(u16, try tk.words(&g, try sorted(&g, act_array, &dn, sorted_ids, null, inner, clamp_at)), got);
    // The loader's other form gives the same words in both products.
    try t.expectEqualSlices(u16, got_act, try tk.words(&g, try streamedBy(&g, x_array, &gu, sorted_ids, rmap, outer, clamp_at, false)));
    try t.expectEqualSlices(u16, got, try tk.words(&g, try streamedBy(&g, act_array, &dn, sorted_ids, null, inner, clamp_at, false)));

    // Without the list's write a row with outliers is wrong.
    const own = stream_kernel;
    defer stream_kernel = own;
    stream_kernel.handle = null;
    stream_kernel.name = "hy41tp_expert12_stream_fault";
    const write = "if (j >= 0) dst[j] = escapes[at];";
    try t.expectEqual(1, std.mem.count(u8, own.header, write));
    const cut = std.mem.indexOf(u8, own.header, write).?;
    stream_kernel.header = try std.fmt.allocPrintSentinel(host.arena.allocator(), "{s}if (j >= 4096) dst[j] = escapes[at];{s}", .{ own.header[0..cut], own.header[cut + write.len ..] }, 0);
    for ([_]bool{ true, false }) |lanes| {
        const bad = try tk.words(&g, try streamedBy(&g, act_array, &dn, sorted_ids, null, inner, clamp_at, lanes));
        try t.expect(misses(bad, want) * 100 > bad.len);
    }
}
