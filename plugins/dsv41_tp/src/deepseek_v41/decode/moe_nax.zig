//! A rank's experts on the matrix units, for calls of up to 128 rows: up to sixteen slots of an expert a pass, its
//! weights read and decoded once for all of them. The sums round in another order than `moe_fp4`'s, so this is for a
//! speed mode only (`DSV41TP_MOE_NAX=1`).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const fp4 = @import("moe_fp4.zig");

const A = mlx.mlx_array;

pub const max_rows = 128;

/// The most rows of a draft group: thirty-two requests with five drafts each.
pub const draft_rows = 160;
/// Slots a pass, and rows a shared pass: the matrix unit's tile.
const span = 16;

const HEADER = fp4.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_nax_header.metal");
const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_nax_up.metal");
const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_nax_down.metal");
const UP_INS = fp4.UP_INS ++ [_][*:0]const u8{"plan"};

pub const Kernels = struct {
    up: mlx.mlx_fast_metal_kernel,
    down: mlx.mlx_fast_metal_kernel,

    pub fn deinit(self: Kernels) void {
        inline for (.{ self.up, self.down }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }
};

pub fn build() !Kernels {
    const up = try dsv41.buildKernel("dsv41tp_dec_moe_nax_up", &UP_INS, &.{"out"}, UP_SOURCE, HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(up);
    return .{ .up = up, .down = try dsv41.buildKernel("dsv41tp_dec_moe_nax_down", &fp4.TWIN_DOWN_INS, &.{"parts"}, DOWN_SOURCE, HEADER) };
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Threads a threadgroup. Small groups and one simdgroup an item: fewer, longer-walking groups were slower without voting.
const threads = 64;

/// Simdgroups in flight a core where gate/up pulls its items. Fewer leave the memory idle, more finish later (M5 Ultra).
const in_flight = 24;

/// The groups that pull, or 0 where the cores are unknown or the items too few.
fn pullers(items: usize, cores: usize) usize {
    const groups = cores * in_flight * 32 / threads;
    return if (groups * threads / 32 < items) groups else 0;
}

/// `[rows, topk + 1, n]`, as `moe_fp4.moeUp` lays it out.
pub fn runUp(sc: *dsv41.Scope, kern: fp4.Kernels, nax: Kernels, g: fp4.Up, x: A, idx: A, wts: A, plan: A) !A {
    std.debug.assert(g.rows <= draft_rows and g.k % 128 == 0 and g.n % 16 == 0);
    const most = groupsOf(g, g.n / 16);
    const pull = pullers(most * threads / 32, @import("mlx_serve").mlx_device.device().gpu_cores);
    const groups = if (pull > 0) pull else most;
    return fp4.twinLaunch(sc, nax.up, &.{ x, g.w, g.s, g.sw, g.ss, idx, wts, kern.lim, plan }, &.{ ci(g.rows), ci(g.topk + 1), ci(g.n) }, .bfloat16, .{ groups * threads, 1 }, threads, &.{
        .{ "K", g.k }, .{ "N", g.n }, .{ "TOPK", g.topk }, .{ "PULL", @intFromBool(pull > 0) },
    }, true);
}

/// Rows `fused` takes: at 32 and fewer the M9 launches are about as fast.
pub fn serves(rows: usize) bool {
    return rows > 32 and rows <= max_rows;
}

/// The same for a draft group.
pub fn servesDraft(rows: usize) bool {
    return rows > 32 and rows <= draft_rows;
}

var logged = false;

/// `moe_fp4.fused` on the matrix units. Null where the layer is not in the served formats.
pub fn fused(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: fp4.Kernels, nax: Kernels, ly: *const dsv41.Layer, h: A, idx: A, wts: A, unit: *const dsv41.Split) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    const g = fp4.upArgs(m, ly, h, idx, wts, draft_rows) orelse return null;
    const d = fp4.downArgs(ly, g.rows, g.n, g.topk, unit.pre, unit, draft_rows) orelse return null;
    const bank = ly.experts.down.w;
    if (g.experts == 0 or g.experts > 1024 or mlx.getShape(bank)[0] != ci(g.experts)) return null;
    if (g.k % 128 != 0 or g.n % 128 != 0 or d.n % 32 != 0) return null;
    const plan = try fp4.runTwinPlan(sc, kern, idx, g, span);
    const parts = try runDown(sc, nax, g, d, try runUp(sc, kern, nax, g, h, idx, wts, plan), idx, plan);
    const y = try fp4.runTwinSum(sc, kern, g.rows, g.topk, d.n, d.hc, parts, unit.pre, unit.post, unit.comb);
    if (!logged) {
        logged = true;
        log.info("[dsv41-moe-nax] engaged rows={d} topk={d} experts={d} rank={d}\n", .{ g.rows, g.topk, g.experts, m.tp.rank });
    }
    return try sc.reshape(y, &.{ ci(g.rows), ci(g.k) });
}

/// The most groups the routes can fill, `per` items a pass.
fn groupsOf(g: fp4.Up, per: usize) usize {
    const passes = @min(g.rows * g.topk, g.experts + g.rows * g.topk / span) + (g.rows + span - 1) / span;
    const sgs = threads / 32;
    return (passes * per + sgs - 1) / sgs;
}

/// The slot sums `[rows * (topk + 1), n]` in f32 `moe_fp4.runTwinSum` adds up.
pub fn runDown(sc: *dsv41.Scope, nax: Kernels, g: fp4.Up, d: fp4.Down, act: A, idx: A, plan: A) !A {
    std.debug.assert(g.rows <= draft_rows and d.k % 128 == 0 and d.n % 32 == 0);
    const groups = groupsOf(g, d.n / 32);
    return fp4.twinLaunch(sc, nax.down, &.{ act, d.w, d.s, d.sw, d.ss, idx, plan }, &.{ ci(g.rows * (g.topk + 1)), ci(d.n) }, .float32, .{ groups * threads, 1 }, threads, &.{
        .{ "K", d.k }, .{ "N", d.n }, .{ "TOPK", g.topk },
    }, true);
}

const Part = enum { up, down, whole };

/// What one arm made: M9 cuts at its own 64 rows, so up to three pieces.
const Out = struct {
    parts: [(draft_rows + fp4.twin_rows - 1) / fp4.twin_rows]A = undefined,
    n: usize = 0,

    fn add(self: *Out, a: A) void {
        self.parts[self.n] = a;
        self.n += 1;
    }

    fn joined(self: *const Out, sc: *dsv41.Scope) !A {
        return if (self.n == 1) self.parts[0] else sc.concat(self.parts[0..self.n], 0);
    }
};

const Inputs = struct { x: A, act: A, idx: A, wts: A };

/// The launches the model runs today, up to the slot sums; `down` reads `in.act`, `whole` its own gate/up.
fn runM9(sc: *dsv41.Scope, kern: fp4.Kernels, g: fp4.Up, d: fp4.Down, in: Inputs, idx: A, part: Part) !Out {
    var out: Out = .{};
    var lo: usize = 0;
    while (lo < g.rows) {
        const hi = @min(g.rows, lo + fp4.twin_rows);
        var h = g;
        h.rows = hi - lo;
        const ids = try sc.slice(idx, 0, lo, hi);
        var y = try sc.slice(in.act, 0, lo, hi);
        if (part != .down) y = try fp4.runTwinUp(sc, kern, h, try sc.slice(in.x, 0, lo, hi), ids, try sc.slice(in.wts, 0, lo, hi), try fp4.runTwinPlan(sc, kern, ids, h, 4));
        if (part != .up) {
            const pass = fp4.downPass(h.rows);
            y = try fp4.runTwinDown(sc, kern, d, h, y, ids, try fp4.runTwinPlan(sc, kern, ids, h, pass.span), pass);
        }
        out.add(y);
        lo = hi;
    }
    return out;
}

fn runNax(sc: *dsv41.Scope, kern: fp4.Kernels, nax: Kernels, g: fp4.Up, d: fp4.Down, in: Inputs, idx: A, part: Part) !Out {
    const plan = try fp4.runTwinPlan(sc, kern, idx, g, span);
    const y = if (part == .down) in.act else try runUp(sc, kern, nax, g, in.x, idx, in.wts, plan);
    var out: Out = .{};
    out.add(if (part == .up) y else try runDown(sc, nax, g, d, y, idx, plan));
    return out;
}

const topk = 6;
const experts = 384;

/// Skewed routes (expert rank i drawn by 1 / (i + 4)^1.25: 139 experts at 64 rows, the release trace has 140), the ranks
/// scattered over the bank. `keep`: only the most routed `keep` experts stay; a lost pick goes to one of them by its count.
fn draw(rnd: std.Random, routes: [][topk]u32, keep: ?usize) usize {
    var ids: [experts]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    rnd.shuffle(u32, &ids);
    var w: [experts]f64 = undefined;
    for (ids, 0..) |id, i| w[id] = 1 / std.math.pow(f64, @floatFromInt(i + 4), 1.25);
    var count: [experts]u32 = @splat(0);
    for (routes) |*r| for (r, 0..) |*slot, j| {
        slot.* = pick(rnd, &w, r[0..j]);
        count[slot.*] += 1;
    };
    if (keep) |n| {
        std.mem.sort(u32, &ids, &count, struct {
            fn more(c: *const [experts]u32, a: u32, b: u32) bool {
                return if (c[a] == c[b]) a < b else c[a] > c[b];
            }
        }.more);
        var kept: [experts]f64 = @splat(0);
        for (ids[0..@min(n, experts)]) |id| kept[id] = @floatFromInt(count[id]);
        for (routes) |*r| for (r, 0..) |*slot, j| {
            if (kept[slot.*] == 0) {
                // Not one the row holds already, before or after this slot.
                var held = r.*;
                held[j] = held[if (j == 0) 1 else 0];
                slot.* = pick(rnd, &kept, &held);
            }
        };
    }
    var seen: [experts]bool = @splat(false);
    var used: usize = 0;
    for (routes) |r| for (r) |id| {
        used += @intFromBool(!seen[id]);
        seen[id] = true;
    };
    return used;
}

fn pick(rnd: std.Random, w: *const [experts]f64, held: []const u32) u32 {
    var total: f64 = 0;
    for (w) |v| total += v;
    while (true) {
        var at = rnd.float(f64) * total;
        const id: u32 = for (w, 0..) |v, i| {
            if (at < v) break @intCast(i);
            at -= v;
        } else continue;
        if (std.mem.indexOfScalar(u32, held, id) == null) return id;
    }
}

pub const Diff = struct { worst: f64, equal: f64, control: f64 };

/// The largest relative RMS difference of any slot, the share of equal words, and what the check says of a slot
/// compared with the one after it.
pub fn compare(sc: *dsv41.Scope, a: A, b: A, slots: usize, n: usize) !Diff {
    const fa = try sc.astype(a, .float32);
    const fb = try sc.astype(b, .float32);
    try dsv41.evalAll(&.{ fa, fb });
    const x = (mlx.mlx_array_data_float32(fa) orelse return error.NoData)[0 .. slots * n];
    const y = (mlx.mlx_array_data_float32(fb) orelse return error.NoData)[0 .. slots * n];
    var out: Diff = .{ .worst = 0, .equal = 0, .control = std.math.inf(f64) };
    var same: usize = 0;
    for (0..slots) |s| {
        const next = (s + 1) % slots;
        var d: f64 = 0;
        var moved: f64 = 0;
        var sum: f64 = 0;
        for (0..n) |i| {
            const u: f64 = x[s * n + i];
            const v: f64 = y[s * n + i];
            const o: f64 = y[next * n + i];
            if (!std.math.isFinite(u) or !std.math.isFinite(v)) return error.NotFinite;
            d += (u - v) * (u - v);
            moved += (u - o) * (u - o);
            sum += u * u;
            same += @intFromBool(u == v);
        }
        if (sum == 0) return error.EmptySlot;
        out.worst = @max(out.worst, @sqrt(d / sum));
        out.control = @min(out.control, @sqrt(moved / sum));
    }
    out.equal = @as(f64, @floatFromInt(same)) / @as(f64, @floatFromInt(slots * n));
    return out;
}

const Arm = struct { part: Part, nax: bool };
const arms = [_]Arm{
    .{ .part = .up, .nax = false },    .{ .part = .up, .nax = true },
    .{ .part = .down, .nax = false },  .{ .part = .down, .nax = true },
    .{ .part = .whole, .nax = false }, .{ .part = .whole, .nax = true },
};

/// Synthetic banks of the release's shapes, no model files. Both arms start at the routes, so each pays for its plan.
pub fn microBenchmark() !void {
    const k = 5120;
    const n = 1152;
    const s = mlx.gpuStream();
    var sc = dsv41.Scope.init(std.heap.c_allocator, s);
    defer sc.deinit();
    var kern = try fp4.build(10);
    defer kern.deinit();
    kern.interleave = true;
    const nax = try build();
    defer nax.deinit();
    const bank = try bits(&sc, &.{ experts, 2 * n, k / 8 }, 1);
    const scales = try scaleBytes(&sc, &.{ experts, 2 * n, k / 32 }, 2);
    // e4m3 bytes without their top exponent bit: no NaN, magnitudes under 2.
    const shared = try sc.keep(blk: {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_bitwise_and(&o, try bits(&sc, &.{ 2 * n, k / 4 }, 3), try sc.u(0xBFBFBFBF), s));
        break :blk o;
    });
    const ss = try scaleBytes(&sc, &.{ 2 * n, k / 32 }, 4);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ max_rows, k }, 2, .bfloat16, 0, 0.5, key, s));
    const down: fp4.Down = .{
        .k = n,
        .n = k,
        .hc = 4,
        .nc = fp4.downCols(n, k, 4) orelse return error.NoDownShape,
        .w = try bits(&sc, &.{ experts, k, n / 8 }, 6),
        .s = try scaleBytes(&sc, &.{ experts, k, n / 32 }, 7),
        .sw = try sc.keep(blk: {
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_bitwise_and(&o, try bits(&sc, &.{ k, n / 4 }, 8), try sc.u(0xBFBFBFBF), s));
            break :blk o;
        }),
        .ss = try scaleBytes(&sc, &.{ k, n / 32 }, 9),
    };
    try dsv41.evalAll(&.{ bank, scales, shared, ss, x, down.w, down.s, down.sw, down.ss });
    var prng: std.Random.DefaultPrng = .init(41);
    const rnd = prng.random();
    for ([_]struct { usize, ?usize }{ .{ 32, null }, .{ 64, null }, .{ 64, 80 }, .{ 80, null }, .{ 80, 80 }, .{ 96, null }, .{ 96, 80 }, .{ 128, null }, .{ 128, 80 } }) |c| {
        const rows, const keep = c;
        const g: fp4.Up = .{ .rows = rows, .k = k, .n = n, .topk = topk, .experts = experts, .w = bank, .s = scales, .sw = shared, .ss = ss };
        var routes: [max_rows][topk]u32 = undefined;
        const used = draw(rnd, routes[0..rows], keep);
        var count: [experts]usize = @splat(0);
        for (routes[0..rows]) |r| for (r) |id| {
            count[id] += 1;
        };
        var passes4: usize = 0;
        var passes16: usize = 0;
        for (count) |v| {
            passes4 += (v + 3) / 4;
            passes16 += (v + 15) / 16;
        }
        const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ ci(rows), topk }, 2, .uint32));
        var ws: [max_rows * topk]f32 = undefined;
        for (&ws) |*v| v.* = 0.05 + 0.3 * rnd.float(f32);
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), topk }, 2, .float32));
        const h = try sc.slice(x, 0, 0, rows);
        try dsv41.evalAll(&.{ idx, wts, h });
        var in: Inputs = .{ .x = h, .act = undefined, .idx = idx, .wts = wts };
        in.act = h; // the gate/up arms do not read it
        in.act = try (try runM9(&sc, kern, g, down, in, idx, .up)).joined(&sc);
        try dsv41.evalAll(&.{in.act});
        for ([_]Part{ .up, .down, .whole }) |part| {
            const base = try (try runM9(&sc, kern, g, down, in, idx, part)).joined(&sc);
            const e = try compare(&sc, base, try (try runNax(&sc, kern, nax, g, down, in, idx, part)).joined(&sc), rows * (topk + 1), if (part == .up) n else k);
            std.debug.print("[moe-nax] check rows={d} experts={d} {s} worst_slot_rms={d:.7} equal={d:.5} control={d:.3}\n", .{ rows, used, @tagName(part), e.worst, e.equal, e.control });
            if (e.control < 0.5) return error.BlindCheck;
            if (e.worst > 0.01) return error.MoeNaxDiffers;
        }
        const now = @import("../trace.zig").now;
        const reps = 8;
        var samples: [arms.len][15]i64 = undefined;
        // The first two rounds warm the pipelines up.
        for (0..samples[0].len + 2) |i| for (0..arms.len) |j| {
            const at = (i + j) % arms.len;
            const arm = arms[at];
            var tmp = dsv41.Scope.init(std.heap.c_allocator, s);
            defer tmp.deinit();
            const start = now();
            var ids = idx;
            // Each call's routes wait for the call before, as a layer's do.
            for (0..reps) |_| {
                const out = if (arm.nax) try runNax(&tmp, kern, nax, g, down, in, ids, arm.part) else try runM9(&tmp, kern, g, down, in, ids, arm.part);
                ids = idx;
                for (out.parts[0..out.n]) |o|
                    ids = try tmp.add(ids, try tmp.mul(try tmp.astype(try tmp.slice(try tmp.reshape(o, &.{-1}), 0, 0, 1), .uint32), try tmp.u(0)));
            }
            try dsv41.evalAll(&.{ids});
            if (i >= 2) samples[at][i - 2] = now() - start;
        };
        std.debug.print("[moe-nax] time rows={d} experts={d} passes4={d} passes16={d}\n", .{ rows, used, passes4, passes16 });
        for (arms, &samples) |arm, *v| {
            std.mem.sort(i64, v, {}, std.sort.asc(i64));
            const us = [_]f64{ @floatFromInt(v[0]), @floatFromInt(v[v.len / 2]), @floatFromInt(v[v.len - 1]) };
            std.debug.print("[moe-nax]   {s} {s} us={d:.1} ({d:.1}-{d:.1})\n", .{ @tagName(arm.part), if (arm.nax) "nax" else "m9", us[1] / reps, us[0] / reps, us[2] / reps });
        }
    }
}

fn bits(sc: *dsv41.Scope, shape: []const c_int, seed: u64) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_bits(&o, shape.ptr, shape.len, 4, key, sc.s));
    return sc.keep(o);
}

/// e8m0 bytes 118 to 121, so a scale read from the wrong place shows.
pub fn scaleBytes(sc: *dsv41.Scope, shape: []const c_int, seed: u64) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_randint(&o, try sc.i(118), try sc.i(122), shape.ptr, shape.len, .int32, key, sc.s));
    return sc.astype(try sc.keep(o), .uint8);
}

test "moe nax: routes stay distinct within a row and inside the kept set" {
    var prng: std.Random.DefaultPrng = .init(7);
    var routes: [max_rows][topk]u32 = undefined;
    for ([_]?usize{ null, 80 }) |keep| {
        const used = draw(prng.random(), &routes, keep);
        if (keep) |n| try std.testing.expect(used <= n);
        for (routes) |r| for (r, 0..) |id, j| try std.testing.expect(std.mem.indexOfScalar(u32, r[0..j], id) == null);
    }
}

test "moe nax: gate/up pulls its items only where the cores are known and the items many" {
    try std.testing.expectEqual(960, pullers(8000, 80));
    try std.testing.expectEqual(0, pullers(1920, 80));
    try std.testing.expectEqual(960, pullers(1921, 80));
    try std.testing.expectEqual(0, pullers(8000, 0));
}

test "moe nax: serves 33 to 128 rows of a round, to 160 of a draft group" {
    for (0..max_rows + 65) |rows| {
        try std.testing.expectEqual(rows >= 33 and rows <= 128, serves(rows));
        try std.testing.expectEqual(rows >= 33 and rows <= 160, servesDraft(rows));
    }
}

test "moe nax: both launches match M9 to rounding, with full and partly filled tiles" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = 1024;
    const n = 1152;
    const few = 16;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var kern = try fp4.build(10);
    defer kern.deinit();
    const nax = try build();
    defer nax.deinit();
    const mask = try sc.u(0xBFBFBFBF);
    const sw = try sc.keep(try maskBits(&sc, &.{ 2 * n, k / 4 }, 3, mask));
    const dw = try sc.keep(try maskBits(&sc, &.{ k, n / 4 }, 8, mask));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    for ([_]usize{ 33, 40, 64, 128, 160 }) |rows| {
        const g: fp4.Up = .{ .rows = rows, .k = k, .n = n, .topk = topk, .experts = few, .w = try bits(&sc, &.{ few, 2 * n, k / 8 }, 1), .s = try scaleBytes(&sc, &.{ few, 2 * n, k / 32 }, 2), .sw = sw, .ss = try scaleBytes(&sc, &.{ 2 * n, k / 32 }, 4) };
        const d: fp4.Down = .{ .k = n, .n = k, .hc = 1, .nc = fp4.downCols(n, k, 1).?, .w = try bits(&sc, &.{ few, k, n / 8 }, 6), .s = try scaleBytes(&sc, &.{ few, k, n / 32 }, 7), .sw = dw, .ss = try scaleBytes(&sc, &.{ k, n / 32 }, 9) };
        var routes: [draft_rows][topk]u32 = undefined;
        for (&routes, 0..) |*r, i| for (r, 0..) |*id, j| {
            id.* = @intCast((3 * i + j) % few);
        };
        var ws: [draft_rows * topk]f32 = undefined;
        for (&ws, 0..) |*v, i| v.* = 0.05 + 0.01 * @as(f32, @floatFromInt(i % 29));
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ ci(rows), k }, 2, .bfloat16, 0, 0.5, key, sc.s));
        const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ ci(rows), topk }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), topk }, 2, .float32));
        var in: Inputs = .{ .x = try sc.keep(x), .act = undefined, .idx = idx, .wts = wts };
        in.act = in.x;
        in.act = try (try runM9(&sc, kern, g, d, in, idx, .up)).joined(&sc);
        for ([_]Part{ .up, .down, .whole }) |part| {
            const want = try (try runM9(&sc, kern, g, d, in, idx, part)).joined(&sc);
            const got = try (try runNax(&sc, kern, nax, g, d, in, idx, part)).joined(&sc);
            const e = try compare(&sc, want, got, rows * (topk + 1), if (part == .up) n else k);
            try std.testing.expect(e.control > 0.5);
            try std.testing.expect(e.worst < 0.01);
        }
    }
}

pub fn maskBits(sc: *dsv41.Scope, shape: []const c_int, seed: u64, mask: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_bitwise_and(&o, try bits(sc, shape, seed), mask, sc.s));
    return o;
}
