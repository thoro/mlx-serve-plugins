//! `router_wide` at the release's widths against a float64 result from the same numbers, and the choice of it.

const std = @import("std");
const kit = @import("mlx_serve");
const wide = @import("router_wide.zig");
const experts = @import("experts.zig");
const ff = @import("../experts.zig");
const forms = @import("../forms.zig");
const l = @import("launch.zig");
const tk = @import("testkit.zig");

const t = std.testing;
const hidden = 3072;
const bank = 512;

fn numbers(comptime T: type, x: l.Array) ![]const T {
    try kit.mlx.check(kit.mlx.mlx_array_eval(x));
    const data = if (T == u32) kit.mlx.mlx_array_data_uint32(x) else kit.mlx.mlx_array_data_float32(x);
    return data.?[0..kit.mlx.mlx_array_size(x)];
}

/// How many of `got`'s numbers of the rows `which` are further from the float64 sum than F32 sums of their terms may be.
fn off(got: []const f32, w: []const f32, x: []const f32, which: []const usize) usize {
    var n: usize = 0;
    for (which) |r| for (0..bank) |e| {
        var want: f64 = 0;
        var size: f64 = 0;
        for (w[e * hidden ..][0..hidden], x[r * hidden ..][0..hidden]) |a, b| {
            want += @as(f64, a) * b;
            size += @abs(@as(f64, a) * b);
        }
        // A number that is none counts too.
        n += @intFromBool(!(@abs(got[r * bank + e] - want) <= 1e-6 * size));
    };
    return n;
}

test "hy41_tp gpu router_wide: every width gives the float64 sums to F32's rounding, and a planted fault does not" {
    try tk.needNax();
    var host = tk.Host.init(197);
    defer host.deinit();
    const w = try host.normal(bank * hidden, 0.02);
    const x = try host.normal(wide.most * hidden, 1);
    // Whole tiles, half ones (up to 16 rows) and single rows behind them.
    for ([_]usize{ 33, 48, 49, 64, 97, 126, 128, 144, 161, 192, 257, 384 }) |rows| {
        errdefer std.debug.print("{d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const router = try tk.bf16Array(&g, w, &.{ bank, hidden });
        const row = try tk.bf16Array(&g, x[0 .. rows * hidden], &.{ @intCast(rows), hidden });
        const which = [_]usize{ 0, 15, 16, 31, 32, rows / 2, (rows - 1) / 32 * 32, rows - 1 };
        const y = (try wide.affinities(&g, router, row)) orelse return error.Declined;
        try t.expect(l.is(y, .float32, &.{ @intCast(rows), bank }));
        const got = try numbers(f32, y);
        try t.expectEqual(0, off(got, w, x, &which));
        // The rows between those: beside today's product. Both are within 1e-6 of a sum of sizes near 39.
        const today = try numbers(f32, try ff.affinities(&g, try g.astype(router, .float32), try g.astype(row, .float32)));
        for (got, today) |a, b| try t.expectApproxEqAbs(b, a, 1e-4);
        for ([_][2][]const u8{
            // Every tile multiplies the first one's rows. A row left out would not do: a reused buffer can hold its right numbers.
            .{ "x + size_t(r0) * K", "x" },
            .{ "p < SPLIT; ++p", "p < SPLIT - 1; ++p" },
        }) |fault| {
            const held = wide.kernel;
            wide.kernel = try host.faulty(&held, fault[0], fault[1]);
            defer wide.kernel = held;
            try t.expect(off(try numbers(f32, (try wide.affinities(&g, router, row)) orelse return error.Declined), w, x, &which) > 0);
        }
    }
}

test "hy41_tp gpu router_wide: without the lever a pass has today's picks and weights word for word, with it the same experts" {
    try tk.needNax();
    var host = tk.Host.init(22);
    defer host.deinit();
    const w = try host.normal(bank * hidden, 0.02);
    const x = try host.normal(385 * hidden, 1);
    const bias = try host.normal(bank, 0.05);
    var cfg: @import("../../config.zig").Config = undefined;
    cfg.num_experts_per_tok = experts.topk;
    cfg.routed_scaling_factor = 3.998;
    for ([_]usize{ 32, 33, 128, 192, 384, 385 }) |rows| {
        errdefer std.debug.print("{d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        var m: ff.Experts = undefined;
        m.narrow = try tk.bf16Array(&g, w, &.{ bank, hidden });
        m.router = try g.astype(m.narrow.?, .float32);
        m.bias = try g.fromSlice(f32, bias, &.{bank});
        const row = try tk.bf16Array(&g, x[0 .. rows * hidden], &.{ r, hidden });
        const plain = (try experts.route(&g, try ff.affinities(&g, m.router, try g.astype(row, .float32)), m.bias, 3.998)) orelse return error.Declined;
        const served = rows >= wide.least and rows <= wide.most;
        for ([_]bool{ false, true }) |on| {
            try t.expectEqual(on and served, wide.takes(rows, on));
            const to = try ff.route(&g, &cfg, &m, row, on);
            const ids = try numbers(u32, to.ids);
            if (!(on and served)) {
                try t.expectEqualSlices(u32, try numbers(u32, plain.ids), ids);
                try t.expectEqualSlices(f32, try numbers(f32, plain.weights), try numbers(f32, to.weights));
                continue;
            }
            // The order within a row's 16 may differ where two are equal to F32's rounding, and so may the last of them.
            var other: usize = 0;
            for (0..rows) |i| for (ids[i * experts.topk ..][0..experts.topk]) |e| {
                other += @intFromBool(std.mem.indexOfScalar(u32, (try numbers(u32, plain.ids))[i * experts.topk ..][0..experts.topk], e) == null);
            };
            try t.expect(other <= 1);
        }
    }
}

test "hy41_tp router_wide: only larger groups use it, from 33 to 384 rows, and declines other numbers" {
    for ([_]usize{ 1, 33, 128, 384 }) |rows| try t.expect(!wide.takes(rows, false));
    for (1..5) |users| try t.expect(!wide.takes(128, forms.large(users)));
    for ([_]struct { usize, bool }{ .{ 0, false }, .{ 1, false }, .{ 32, false }, .{ 33, true }, .{ 384, true }, .{ 385, false }, .{ 2048, false } }) |c| try t.expectEqual(c[1], wide.takes(c[0], true));
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const router = try g.zeros(&.{ bank, hidden }, .bfloat16);
    const rows = try g.zeros(&.{ 40, hidden }, .bfloat16);
    const none: ?l.Array = null;
    try t.expectEqual(none, try wide.affinities(&g, try g.astype(router, .float32), rows));
    try t.expectEqual(none, try wide.affinities(&g, router, try g.astype(rows, .float32)));
    try t.expectEqual(none, try wide.affinities(&g, router, try g.zeros(&.{ 32, hidden }, .bfloat16)));
    try t.expectEqual(none, try wide.affinities(&g, try g.zeros(&.{ bank, 320 }, .bfloat16), try g.zeros(&.{ 40, 320 }, .bfloat16)));
}

test "hy41_tp stairs: router of 17 to 21 rows joins, 22 to 32 take the matrix units" {
    const trial = @import("../trial.zig");
    trial.load(true);
    defer trial.load(false);
    for ([_]u32{ 0, 16, 32, 16, 0 }) |mask| {
        try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, mask }, 0, 7));
        for (1..386) |r| {
            const extra = mask == 16;
            try t.expectEqual(r > 8 and r <= @as(usize, if (extra) 21 else 16), experts.joinedRoute(r));
            try t.expectEqual(extra and r >= 22 and r <= 32, wide.takes(r, false));
            try t.expectEqual(r >= @as(usize, if (extra) 22 else 33) and r <= 384, wide.takes(r, true));
        }
    }
}

test "hy41_tp gpu stairs: router words through 21 and matrix unit sums from 22, checked against float64" {
    try tk.needNax();
    const trial = @import("../trial.zig");
    trial.load(true);
    defer trial.load(false);
    var host = tk.Host.init(197);
    defer host.deinit();
    const w = try host.normal(bank * hidden, 0.02);
    const x = try host.normal(32 * hidden, 1);
    const bias = try host.normal(bank, 0.05);
    var cfg: @import("../../config.zig").Config = undefined;
    cfg.num_experts_per_tok = experts.topk;
    cfg.routed_scaling_factor = 3.998;
    for (17..33) |rows| {
        errdefer std.debug.print("router {d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var m: ff.Experts = undefined;
        m.narrow = try tk.bf16Array(&g, w, &.{ bank, hidden });
        m.router = try g.astype(m.narrow.?, .float32);
        m.bias = try g.fromSlice(f32, bias, &.{bank});
        const row = try tk.bf16Array(&g, x[0 .. rows * hidden], &.{ @intCast(rows), hidden });
        try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, 0 }, 0, 7));
        const plain = try ff.route(&g, &cfg, &m, row, true);
        const old = try numbers(u32, plain.ids);
        try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, 16 }, 0, 7));
        const to = try ff.route(&g, &cfg, &m, row, true);
        const ids = try numbers(u32, to.ids);
        if (rows <= 21) {
            try t.expectEqualSlices(u32, old, ids);
            try t.expectEqualSlices(f32, try numbers(f32, plain.weights), try numbers(f32, to.weights));
            for (try numbers(u32, to.twice.?), ids) |twice, id| try t.expectEqual(2 * id, twice);
        } else {
            const logits = (try wide.affinities(&g, m.narrow.?, row)) orelse return error.Declined;
            try t.expectEqual(0, off(try numbers(f32, logits), w, x, &.{ 0, 16, rows - 1 }));
            const want = (try experts.route(&g, logits, m.bias, 3.998)) orelse return error.Declined;
            try t.expectEqualSlices(u32, try numbers(u32, want.ids), ids);
            try t.expectEqualSlices(f32, try numbers(f32, want.weights), try numbers(f32, to.weights));
            var other: usize = 0;
            for (0..rows) |i| for (ids[i * experts.topk ..][0..experts.topk]) |e| {
                other += @intFromBool(std.mem.indexOfScalar(u32, old[i * experts.topk ..][0..experts.topk], e) == null);
            };
            try t.expect(other <= 1);
        }
    }
}
