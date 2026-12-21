//! `DSV41TP_ENGRAM_WIDE`: a wide round's Engram projection on MLX's matrix-unit product. `qmv_twin` repeats MLX's one-row
//! words on the shader cores, about 20 us a row for the release's 25,600 by 6,144 weight. Only the rounding differs.
//! Every rank computes the whole projection, so all must take the same path (`batch.Group.word`).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41.zig");
const qmv = @import("decode/qmv_twin.zig");
const nax = @import("decode/moe_nax.zig");
const testing = std.testing;

const A = mlx.mlx_array;

/// The fewest rows that take MLX's 64-row tile.
const least = 33;

/// `l` over `x`, or null where the twin keeps the call.
pub fn project(sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
    if (l.s.ctx == null or mlx.getShape(x)[0] < least) return null;
    return try l.apply(sc, x);
}

/// Synthetic MXFP8 weights without NaN codes, `[n, k]`, evaluated: the twin takes loaded weights only.
fn weights(sc: *dsv41.Scope, n: c_int, k: c_int) !dsv41.Lin {
    const l: dsv41.Lin = .{
        .w = try sc.keep(try nax.maskBits(sc, &.{ n, @divExact(k, 4) }, 3, try sc.u(0xBFBFBFBF))),
        .s = try nax.scaleBytes(sc, &.{ n, @divExact(k, 32) }, 4),
        .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 },
    };
    try dsv41.evalAll(&.{ l.w, l.s });
    return l;
}

fn inputs(sc: *dsv41.Scope, rows: c_int, k: c_int) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ rows, k }, 2, .bfloat16, 0, 0.5, key, sc.s));
    return sc.keep(x);
}

test "engram wide: the twin keeps plain weights and up to 32 rows" {
    var sc = dsv41.Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    const x = try sc.ones(&.{ 32, 64 }, .bfloat16);
    try testing.expectEqual(null, try project(&sc, &.{ .w = x, .s = x }, x));
    const wide = try sc.ones(&.{ 80, 64 }, .bfloat16);
    try testing.expectEqual(null, try project(&sc, &.{ .w = x }, wide));
}

test "engram wide: matches the twin to rounding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    try check(testing.allocator, 1280, 1024);
}

fn check(gpa: std.mem.Allocator, n: c_int, k: c_int) !void {
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var twin = try qmv.Twin.build();
    defer twin.deinit();
    const l = try weights(&sc, n, k);
    const x = try inputs(&sc, 128, k);
    for ([_]usize{ 33, 48, 64, 80, 96, 128 }) |rows| {
        const h = try sc.slice(x, 0, 0, rows);
        const want = try sc.keep(try twin.linear(sc.s, h, l.w, l.s) orelse return error.TwinDeclined);
        const got = try project(&sc, &l, h) orelse return error.WideDeclined;
        try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
        const e = try nax.compare(&sc, want, got, rows, @intCast(n));
        std.debug.print("[engram-wide] check rows={d} worst_row_rms={d:.7} equal={d:.5} control={d:.3}\n", .{ rows, e.worst, e.equal, e.control });
        try testing.expect(e.control > 0.5);
        try testing.expect(e.worst < 0.01);
    }
}

/// Both paths on the release's shape, microseconds a call.
pub fn microBenchmark() !void {
    const n = 25600;
    const k = 6144;
    try check(std.heap.c_allocator, n, k);
    var sc = dsv41.Scope.init(std.heap.c_allocator, mlx.gpuStream());
    defer sc.deinit();
    var twin = try qmv.Twin.build();
    defer twin.deinit();
    const l = try weights(&sc, n, k);
    const x = try inputs(&sc, 128, k);
    try dsv41.evalAll(&.{x});
    const now = @import("trace.zig").now;
    const reps = 4;
    for ([_]usize{ 32, 48, 64, 65, 80, 96, 112, 128 }) |rows| {
        const h = try sc.slice(x, 0, 0, rows);
        try dsv41.evalAll(&.{h});
        var samples: [2][15]i64 = undefined;
        // The first two rounds warm the pipelines up.
        for (0..samples[0].len + 2) |i| for (0..2) |j| {
            const wide = (i + j) % 2 == 1;
            var tmp = dsv41.Scope.init(std.heap.c_allocator, sc.s);
            defer tmp.deinit();
            const start = now();
            var in = h;
            for (0..reps) |_| {
                const y = if (wide) try l.apply(&tmp, in) else try tmp.keep(try twin.linear(tmp.s, in, l.w, l.s) orelse return error.TwinDeclined);
                // Each call waits for the call before.
                in = try tmp.add(h, try tmp.mul(try tmp.slice(try tmp.slice(y, 0, 0, 1), 1, 0, 1), try tmp.astype(try tmp.u(0), .bfloat16)));
            }
            try dsv41.evalAll(&.{in});
            if (i >= 2) samples[@intFromBool(wide)][i - 2] = now() - start;
        };
        for (&samples, [_][]const u8{ "twin", "wide" }) |*v, name| {
            std.mem.sort(i64, v, {}, std.sort.asc(i64));
            const us = [_]f64{ @floatFromInt(v[0]), @floatFromInt(v[v.len / 2]), @floatFromInt(v[v.len - 1]) };
            std.debug.print("[engram-wide] rows={d} {s} us={d:.1} ({d:.1}-{d:.1})\n", .{ rows, name, us[1] / reps, us[0] / reps, us[2] / reps });
        }
    }
}
