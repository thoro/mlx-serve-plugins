//! The small one-row launches against MLX's chains, word for word.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const small = @import("small.zig");
const tk = @import("testkit.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const t = std.testing;

fn floats(g: *l.Graph, x: l.Array) ![]const f32 {
    const c = try g.contiguous(x);
    try ops.eval(c);
    return (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..mlx.mlx_array_size(c)];
}

fn token(x: l.Array) !i32 {
    try ops.eval(x);
    return (mlx.mlx_array_data_int32(x) orelse return error.NoData)[0];
}

test "hy41_tp gpu pick: one launch finds a row's largest logit, the first of equal ones, and one the better rank's" {
    try tk.needNax();
    var h = tk.Host.init(74);
    defer h.deinit();
    const n = 60416;
    const random = h.prng.random();
    for (0..12) |round| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var both: [2]l.Array = undefined;
        var best: [2]f32 = undefined;
        var place: [2]usize = undefined;
        for (&both, 0..) |*o, rank| {
            const x = try h.normal(n, 3);
            // Ties of the largest, at any two places, at both ends, and all numbers alike; ranks that tie.
            if (round % 4 == 1) for (0..5) |_| {
                x[random.uintLessThan(usize, n)] = 50;
            };
            if (round % 4 == 2) {
                x[0] = 50;
                x[n - 1] = 50;
            }
            if (round == 3) @memset(x, -std.math.inf(f32));
            if (round == 7) @memset(x[0 .. n - 1], -std.math.inf(f32));
            const logits = try g.fromSlice(f32, x, &.{ 1, n });
            const at = try g.astype(try g.argmax(logits, 1, true), .int32);
            place[rank] = @intCast(try token(at));
            best[rank] = x[place[rank]];
            const from: f32 = @floatFromInt(rank * n);
            o.* = (try small.pickRow(&g, logits, from)) orelse return error.Declined;
            errdefer std.debug.print("round {d}, rank {d}\n", .{ round, rank });
            try t.expectEqualSlices(f32, &.{ best[rank], from + @as(f32, @floatFromInt(place[rank])), 0, 0 }, try floats(&g, o.*));
        }
        const second = best[0] < best[1];
        const want: i32 = @intCast(if (second) n + place[1] else place[0]);
        try t.expectEqual(want, try token(try small.pickOfTwo(&g, try g.concat(&both, 0))));
    }
}

test "hy41_tp gpu pick: the last of equal logits is seen as a fault" {
    try tk.needNax();
    var h = tk.Host.init(75);
    defer h.deinit();
    const x = try h.normal(60416, 1);
    x[7] = 50;
    x[60000] = 50;
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const logits = try g.fromSlice(f32, x, &.{ 1, 60416 });
    try t.expectEqual(7, (try floats(&g, (try small.pickRow(&g, logits, 0)) orelse return error.Declined))[1]);
    const held = small.pick_kernel;
    small.pick_kernel = try h.faulty(&held, "at = places[lane];", "at = 0xFFFFFFFFu - places[lane];");
    defer small.pick_kernel = held;
    try t.expect((try floats(&g, (try small.pickRow(&g, logits, 0)) orelse return error.Declined))[1] != 7);
}
