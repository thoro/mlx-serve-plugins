//! `half` at the release's widths against a float64 result from the same numbers. The bank holds 24 experts instead of 512.

const std = @import("std");
const kit = @import("mlx_serve");
const experts = @import("experts.zig");
const ff = @import("../experts.zig");
const l = @import("launch.zig");
const tk = @import("testkit.zig");
const trials = @import("trials.zig");

const t = std.testing;
const topk = experts.topk;
const bank = 24;
const hidden = 3072;
const k = 1536;
const n = 768;
const limit = 10;

/// Each row's 16 picks among the first `among` experts, none twice.
fn picks(host: *tk.Host, rows: usize, among: u32) ![]u32 {
    const ids = try host.alloc(u32, rows * topk);
    const order = try host.alloc(u32, among);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    for (0..rows) |r| {
        host.prng.random().shuffle(u32, order);
        @memcpy(ids[r * topk ..][0..topk], order[0..topk]);
    }
    return ids;
}

/// Every slot once, in passes of up to `span` of one expert, and both counters at zero.
fn expectPlan(plan: []const u32, ids: []const u32) !void {
    const slots = ids.len;
    var seen: [experts.decode_rows * topk]bool = @splat(false);
    try t.expect(plan[0] >= 1 and plan[0] <= slots);
    try t.expectEqual(0, plan[1]);
    for (plan[1..][0..plan[0]], plan[2..][0..plan[0]]) |a, b| {
        try t.expect(b > a and b - a <= experts.span);
        for (plan[2 + slots + a ..][0 .. b - a]) |s| {
            try t.expect(!seen[s]);
            seen[s] = true;
            try t.expectEqual(ids[plan[2 + slots + a]], ids[s]);
        }
    }
    try t.expectEqual(slots, plan[1 + plan[0]]);
    try t.expectEqual([2]u32{ 0, 0 }, plan[2 + 2 * slots ..][0..2].*);
}

test "hy41_tp experts: one row's plan is a pass a slot" {
    var ids: [topk]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(500 - 31 * i);
    try expectPlan(&experts.one_row_plan, &ids);
}

test "hy41_tp experts: the grid holds an item a threadgroup, or fewer groups pull them, never up to 16 rows" {
    try t.expectEqual([3]c_int{ 4, 2, 1 }, .{ experts.partsOf(k), experts.partsOf(n), experts.partsOf(64) });
    const Case = struct { r: c_int, outputs: c_int, parts: c_int, cores: c_int, groups: c_int, pull: bool };
    for ([_]Case{
        .{ .r = 1, .outputs = 768, .parts = 4, .cores = 80, .groups = 384, .pull = false },
        .{ .r = 1, .outputs = 1536, .parts = 2, .cores = 10, .groups = 768, .pull = false },
        .{ .r = 16, .outputs = 768, .parts = 4, .cores = 80, .groups = 6144, .pull = false },
        .{ .r = 17, .outputs = 768, .parts = 4, .cores = 80, .groups = 480, .pull = true },
        .{ .r = 17, .outputs = 1536, .parts = 2, .cores = 80, .groups = 960, .pull = true },
        .{ .r = 128, .outputs = 768, .parts = 4, .cores = 0, .groups = 768 * 24, .pull = false },
    }) |c| {
        const s = experts.spread(.{ .r = c.r, .k = k, .n = n, .experts = 512 }, c.outputs, c.parts, c.cores);
        try t.expectEqual(c.groups, s.groups);
        try t.expectEqual(c.pull, s.pull);
    }
}

test "hy41_tp experts: a call it does not serve is declined by name" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    for ([_]c_int{ 4, 5, 6, 8 }) |bits| {
        const good: experts.Weights = .{
            .latent = try tk.blank(&g, &.{k}, hidden, 8),
            .shared = try tk.blank(&g, &.{2 * n}, hidden, 8),
            .close = try tk.blank(&g, &.{hidden}, k + n, 8),
            .gate_up = try tk.blank(&g, &.{ 512, 2, n }, k, bits),
            .down = try tk.blank(&g, &.{ 512, k }, n, bits),
            .bits = bits,
            .limit = limit,
        };
        const h = try g.zeros(&.{ 3, hidden }, .bfloat16);
        const ids = try g.zeros(&.{ 3, topk }, .uint32);
        const wts = try g.zeros(&.{ 3, topk }, .float32);
        const reason = experts.refusal(g.s, &good, h, ids, wts);
        try t.expect(reason == null or reason == .no_matrix_unit);
        var w = good;
        w.bits = 3;
        try t.expectEqual(.bits, experts.refusal(g.s, &w, h, ids, wts));
        w = good;
        w.bits = if (bits == 8) 4 else 8;
        try t.expectEqual(.formats, experts.refusal(g.s, &w, h, ids, wts));
        w = good;
        w.down = good.gate_up;
        try t.expectEqual(.formats, experts.refusal(g.s, &w, h, ids, wts));
        try t.expectEqual(.formats, experts.refusal(g.s, &good, try g.astype(h, .float32), ids, wts));
        try t.expectEqual(.formats, experts.refusal(g.s, &good, h, ids, try g.zeros(&.{ 2, topk }, .float32)));
        try t.expectEqual(.rows, experts.refusal(g.s, &good, try g.zeros(&.{ experts.max_rows + 1, hidden }, .bfloat16), ids, wts));
        const prompt = experts.refusal(g.s, &good, try g.zeros(&.{ 129, hidden }, .bfloat16), try g.zeros(&.{ 129, topk }, .uint32), try g.zeros(&.{ 129, topk }, .float32));
        try t.expect(if (bits == 5 or bits == 6) prompt == .bits else prompt == reason);
    }
}

const Block = struct {
    host: tk.Host,
    bits: u4,
    latent: tk.Matrix,
    shared: tk.Matrix,
    close: tk.Matrix,
    gate_up: tk.Matrix,
    down: tk.Matrix,

    /// Gate and up of a spread that reaches the limit in some places.
    fn init(bits: u4) !Block {
        var b: Block = undefined;
        b.host = .init(bits);
        b.bits = bits;
        b.latent = try b.host.matrix(k, hidden, 8, 0.02);
        b.shared = try b.host.matrix(2 * n, hidden, 8, 0.02);
        b.close = try b.host.matrix(hidden, k + n, 8, 0.02);
        b.gate_up = try b.host.matrix(bank * 2 * n, k, bits, 0.12);
        b.down = try b.host.matrix(bank * k, n, bits, 0.02);
        return b;
    }

    fn weights(b: *const Block, g: *l.Graph) !experts.Weights {
        return .{
            .latent = try b.latent.arrays(g, &.{k}),
            .shared = try b.shared.arrays(g, &.{2 * n}),
            .close = try b.close.arrays(g, &.{hidden}),
            .gate_up = try b.gate_up.arrays(g, &.{ bank, 2, n }),
            .down = try b.down.arrays(g, &.{ bank, k }),
            .bits = b.bits,
            .limit = limit,
        };
    }

    fn silu(v: f64) f64 {
        return v / (1 + @exp(-v));
    }

    fn want(b: *const Block, h: []const f32, ids: []const u32, wts: []const f32, out: *[hidden]f64) void {
        var x: [hidden]f64 = undefined;
        for (&x, h) |*o, v| o.* = v;
        var z: [k]f64 = undefined;
        for (&z, 0..) |*o, i| o.* = b.latent.dot(i, &x);
        var joined: [k + n]f64 = @splat(0);
        for (ids, wts) |e, w| {
            var a: [n]f64 = undefined;
            for (&a, 0..) |*o, i| {
                const at = @as(usize, e) * 2 * n + i;
                o.* = silu(@min(b.gate_up.dot(at, &z), limit)) * std.math.clamp(b.gate_up.dot(at + n, &z), -limit, limit);
            }
            for (joined[0..k], 0..) |*o, i| o.* += w * b.down.dot(@as(usize, e) * k + i, &a);
        }
        for (joined[k..], 0..) |*o, i| o.* = silu(b.shared.dot(i, &x)) * b.shared.dot(n + i, &x);
        for (out, 0..) |*o, i| o.* = b.close.dot(i, &joined);
    }
};

/// The words of `half` for `n` of the rows, from row `from` on.
fn some(g: *l.Graph, w: *const experts.Weights, h: []const f32, ids: []const u32, wts: []const f32, from: usize, n_rows: usize) ![]const u16 {
    const r: c_int = @intCast(n_rows);
    const x = try tk.bf16Array(g, h[from * hidden ..][0 .. n_rows * hidden], &.{ r, hidden });
    const picked = try g.fromSlice(u32, ids[from * topk ..][0 .. n_rows * topk], &.{ r, topk });
    const by = try g.fromSlice(f32, wts[from * topk ..][0 .. n_rows * topk], &.{ r, topk });
    return tk.words(g, (try experts.half(g, w, x, picked, by)) orelse return error.Declined);
}

fn check(b: *Block, rows: usize, among: u32, look: []const usize) !void {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const w = try b.weights(&g);
    const r: c_int = @intCast(rows);
    const h = try b.host.normal(rows * hidden, 1);
    const ids = try picks(&b.host, rows, among);
    const wts = try b.host.alloc(f32, rows * topk);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    const ids_array = try g.fromSlice(u32, ids, &.{ r, topk });
    const decode = rows <= experts.decode_rows;
    if (decode) {
        const plan = try g.contiguous(try experts.plan(&g, ids_array, r, bank));
        try kit.mlx_ops.eval(plan);
        try expectPlan(kit.mlx.mlx_array_data_uint32(plan).?[0 .. 4 + 2 * ids.len], ids);
        // A row's parts have the same words in a call of its own, whose plan is the constant one.
        const x = try b.host.normal(rows * k, 1);
        const all = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, try tk.bf16Array(&g, x, &.{ r, k }), ids_array, plan, l.gpuCores()));
        for (look) |i| {
            const one = try g.fromSlice(u32, ids[i * topk ..][0..topk], &.{ 1, topk });
            const alone = try experts.passes(&g, &experts.expert_kernel, &w, try tk.bf16Array(&g, x[i * k ..][0..k], &.{ 1, k }), one, try experts.plan(&g, one, 1, bank), l.gpuCores());
            try t.expectEqualSlices(u16, try tk.words(&g, alone), all[i * topk * k ..][0 .. topk * k]);
        }
    }
    const got = try some(&g, &w, h, ids, wts, 0, rows);
    for (look) |i| {
        var want: [hidden]f64 = undefined;
        b.want(h[i * hidden ..][0..hidden], ids[i * topk ..][0..topk], wts[i * topk ..][0..topk], &want);
        const d = tk.distance(got[i * hidden ..][0..hidden], &want);
        if (d > 0.012) std.debug.print("{d} bits, row {d} of {d}: distance {d:.5}\n", .{ b.bits, i, rows, d });
        try t.expect(d <= 0.012);
        if (!decode) continue;
        // From `Packed.few` + 1 rows on the same kernels multiply by the 8-bit matrices, so a row's words are the same.
        const least = l.Packed.few + 1;
        if (rows > least) {
            const from = @min(i, rows - least);
            const fewer = try some(&g, &w, h, ids, wts, from, least);
            try t.expectEqualSlices(u16, fewer[(i - from) * hidden ..][0..hidden], got[i * hidden ..][0..hidden]);
        }
        // Alone they round otherwise. Four roundings one after the other then move a row's distance by up to 5 % either way.
        const alone = tk.distance(try some(&g, &w, h, ids, wts, i, 1), &want);
        if (alone >= 1.06 * d) std.debug.print("{d} bits, row {d} of {d}: distance {d:.5}, alone {d:.5}\n", .{ b.bits, i, rows, d, alone });
        try t.expect(alone < 1.06 * d);
    }
}

test "hy41_tp gpu experts: 4 bits at 1, 2, 17 and 128 rows, with experts more rows picked than a pass takes" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    try check(&b, 1, 24, &.{0});
    try check(&b, 2, 24, &.{1});
    try check(&b, 17, 16, &.{ 0, 16 });
    try check(&b, 128, 24, &.{ 64, 127 });
}

test "hy41_tp gpu experts: a launch that pulls its items sees no count of the launch before, nor of an earlier use of the plan" {
    try tk.needNax();
    const rows = experts.decode_rows;
    var b = try Block.init(4);
    defer b.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const w = try b.weights(&g);
    const ids = try g.fromSlice(u32, try picks(&b.host, rows, bank), &.{ rows, topk });
    const plan = try experts.plan(&g, ids, rows, bank);
    for ([_]c_int{ n, k }) |outputs| try t.expect(experts.spread(.{ .r = rows, .k = k, .n = n, .experts = bank }, outputs, experts.partsOf(k + n - outputs), l.gpuCores()).pull);
    // Other inputs each time, so that no slot left out can hold the right numbers from the time before.
    for (0..20) |_| {
        const x = try tk.bf16Array(&g, try b.host.normal(rows * k, 1), &.{ rows, k });
        const want = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, x, ids, plan, 0));
        const got = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, x, ids, plan, l.gpuCores()));
        try t.expectEqualSlices(u16, want, got);
        const counters = kit.mlx.mlx_array_data_uint32(plan).?[2 + 2 * rows * topk ..][0..2];
        try t.expectEqual([2]u32{ 0, 0 }, counters.*);
    }
}

test "hy41_tp gpu trials: experts unpacked to BF16 first give the same parts but for rounding" {
    try tk.needNax();
    const rows = 17;
    for ([_]u4{ 4, 5, 6, 8 }) |bits| {
        var b = try Block.init(bits);
        defer b.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try b.weights(&g);
        const ids = try g.fromSlice(u32, try picks(&b.host, rows, bank), &.{ rows, topk });
        const x = try tk.bf16Array(&g, try b.host.normal(rows * k, 1), &.{ rows, k });
        const plan = try experts.plan(&g, ids, rows, bank);
        const own = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, x, ids, plan, l.gpuCores()));
        const other = try tk.words(&g, try experts.passes(&g, &trials.unpacked, &w, x, ids, plan, l.gpuCores()));
        const want = try b.host.alloc(f64, own.len);
        for (want, own) |*o, v| o.* = tk.fromBf16(v);
        try t.expect(tk.distance(other, want) < 0.01);
    }
}

test "hy41_tp gpu experts: 5, 6 and 8 bits" {
    try tk.needNax();
    for ([_]u4{ 5, 6, 8 }) |bits| {
        var b = try Block.init(bits);
        defer b.host.deinit();
        try check(&b, 9, 20, &.{ 0, 8 });
    }
}

test "hy41_tp gpu experts: a prompt's rows by the kit's sorted gathers, 4 and 8 bits" {
    try tk.needNax();
    for ([_]u4{ 4, 8 }) |bits| {
        var b = try Block.init(bits);
        defer b.host.deinit();
        try check(&b, 129, 24, &.{ 0, 128 });
        try check(&b, 300, 24, &.{ 1, 299 });
    }
}

test "hy41_tp experts: a router with fewer experts than picks is declined" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    try t.expectEqual(null, try experts.route(&g, try g.zeros(&.{ 2, 8 }, .float32), try g.zeros(&.{8}, .float32), 3.998));
    try t.expectEqual(.formats, experts.routeRefusal(g.s, try g.zeros(&.{ 2, 8 }, .float32), try g.zeros(&.{8}, .float32)));
    try t.expectEqual(.formats, experts.routeRefusal(g.s, try g.zeros(&.{ 2, 512 }, .bfloat16), try g.zeros(&.{512}, .float32)));
    const why = experts.routeRefusal(g.s, try g.zeros(&.{ 2, 512 }, .float32), try g.zeros(&.{512}, .float32));
    try t.expect(why == null or why == .no_gpu);
}

/// F32 `x @ router.T` of `rows` from row `from` on.
fn affinities(g: *l.Graph, router: l.Array, x: []const f32, from: usize, rows: usize) ![]const f32 {
    const y = try ff.affinities(g, router, try g.fromSlice(f32, x[from * hidden ..][0 .. rows * hidden], &.{ @intCast(rows), hidden }));
    try t.expect(l.is(y, .float32, &.{ @intCast(rows), 512 }));
    try kit.mlx.check(kit.mlx.mlx_array_eval(y));
    return kit.mlx.mlx_array_data_float32(y).?[0 .. rows * 512];
}

test "hy41_tp gpu experts: a row's affinities are the same words alone and among up to 32" {
    var host = tk.Host.init(4);
    defer host.deinit();
    const w = try host.normal(512 * hidden, 0.02);
    const x = try host.normal(33 * hidden, 1);
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const router = try g.fromSlice(f32, w, &.{ 512, hidden });
    const many = try affinities(&g, router, x, 0, 33);
    const all = try affinities(&g, router, x, 0, 32);
    for (0..32) |r| for (0..512) |e| {
        var want: f64 = 0;
        var size: f64 = 0;
        for (w[e * hidden ..][0..hidden], x[r * hidden ..][0..hidden]) |a, b| {
            want += @as(f64, a) * b;
            size += @abs(@as(f64, a) * b);
        }
        for ([_]f32{ all[r * 512 + e], many[r * 512 + e] }) |got| try t.expectApproxEqAbs(want, got, 1e-6 * size);
    };
    for (1..32) |rows| {
        const from = 5 * rows % (33 - rows);
        errdefer std.debug.print("{d} rows from row {d}\n", .{ rows, from });
        try t.expectEqualSlices(f32, all[from * 512 ..][0 .. rows * 512], try affinities(&g, router, x, from, rows));
    }
}

test "hy41_tp gpu experts: the router's picks are the best of 512 with the bias, weighed without it" {
    try tk.needNax();
    var host = tk.Host.init(3);
    defer host.deinit();
    const bias = try host.normal(512, 0.05);
    for ([_]usize{ 1, 8, 128, 2048 }) |rows| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        const logits = try host.normal(rows * 512, 2);
        // F32 numbers that BF16 does not hold.
        for (logits) |*v| v.* += 1e-3 * host.prng.random().float(f32);
        const got = (try experts.route(&g, try g.fromSlice(f32, logits, &.{ r, 512 }), try g.fromSlice(f32, bias, &.{512}), 3.998)) orelse return error.Declined;
        try t.expect(l.is(got.ids, .uint32, &.{ r, topk }) and l.is(got.weights, .float32, &.{ r, topk }));
        try kit.mlx.check(kit.mlx.mlx_array_eval(got.ids));
        try kit.mlx.check(kit.mlx.mlx_array_eval(got.weights));
        const ids = kit.mlx.mlx_array_data_uint32(got.ids).?[0 .. rows * topk];
        const weights = kit.mlx.mlx_array_data_float32(got.weights).?[0 .. rows * topk];
        for (0..rows) |i| {
            var score: [512]f64 = undefined;
            var keys: [512]f64 = undefined;
            for (&score, &keys, logits[i * 512 ..][0..512], bias) |*p, *key, v, b| {
                p.* = 1 / (1 + @exp(-@as(f64, v)));
                key.* = p.* + b;
            }
            const mine = ids[i * topk ..][0..topk];
            var taken: [512]bool = @splat(false);
            var worst = std.math.inf(f64);
            var sum: f64 = 0;
            for (mine) |e| {
                try t.expect(e < 512 and !taken[e]);
                taken[e] = true;
                worst = @min(worst, keys[e]);
                sum += score[e];
            }
            for (keys, taken) |key, is| try t.expect(is or key <= worst + 1e-6);
            for (mine, weights[i * topk ..][0..topk]) |e, w| try t.expectApproxEqRel(3.998 * score[e] / sum, w, 2e-6);
        }
    }
}
