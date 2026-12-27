//! Each launch of a lone row's step (`Scope.lone`) against the one that wider steps take, on random inputs at the release's
//! widths, one tensor rank's half of them: the same raw words, and a planted fault that must show. On a Mac's GPU only.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const Rig = @import("batch_test.zig").Rig;
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const gpa = std.heap.c_allocator;
/// Fresh weights and inputs each.
const rounds = 4;

/// The release fixture's kernels and settings under arrays of the real widths. `m` is a copy to change freely.
fn Bench(comptime P: type) type {
    return struct {
        const Self = @This();
        rig: Rig(P),
        m: dsv41.Dsv41Model,
        rnd: std.Random.DefaultPrng,

        fn open(b: *Self, comptime pack: anytype) !void {
            if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
            try b.rig.open(pack, 1, false);
            b.m = b.rig.m.mdl.*;
            b.rnd = .init(1227);
        }

        fn close(b: *Self) void {
            b.rig.close();
        }

        fn scope(b: *Self) Scope {
            return .init(gpa, b.m.s);
        }

        /// Random 32-bit words under `keep`, each plus `base`.
        fn words(b: *Self, sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, keep: u32, base: u32) !A {
            var n: usize = switch (dt) {
                .uint8 => 1,
                .bfloat16 => 2,
                else => 4,
            };
            for (shape) |d| n *= @intCast(d);
            const vals = try gpa.alloc(u32, n / 4);
            defer gpa.free(vals);
            std.debug.assert(n % 4 == 0);
            for (vals) |*v| v.* = (b.rnd.random().int(u32) & keep) + base;
            return sc.keep(mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), dt));
        }

        /// Values of both signs over eight exponents: the order of a sum shows in its rounding.
        fn bf(b: *Self, sc: *Scope, shape: []const c_int) !A {
            return b.words(sc, shape, .bfloat16, 0x83FF83FF, 0x3C003C00);
        }

        fn f32s(b: *Self, sc: *Scope, shape: []const c_int) !A {
            return b.words(sc, shape, .float32, 0x83FFFFFF, 0x3C000000);
        }
    };
}

/// The first of `a` whose bytes are not `b`'s.
fn differs(a: []const A, b: []const A) !?usize {
    try testing.expectEqual(a.len, b.len);
    try dsv41.evalAll(a);
    try dsv41.evalAll(b);
    for (a, b, 0..) |x, y, i| {
        try testing.expectEqual(mlx.mlx_array_dtype(x), mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, mlx.getShape(x), mlx.getShape(y));
        const n = mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
        if (!std.mem.eql(u8, mlx.mlx_array_data_uint8(x).?[0..n], mlx.mlx_array_data_uint8(y).?[0..n])) return i;
    }
    return null;
}

fn expectSame(want: []const A, got: []const A) !void {
    const i = try differs(want, got) orelse return;
    std.debug.print("lone row: other words in output {d}\n", .{i});
    return error.OtherWords;
}

fn expectOther(want: []const A, got: []const A) !void {
    if (try differs(want, got) == null) return error.FaultNotSeen;
}

/// The FFN's front of one row at the release's widths, `count` experts; `gate_pairs` filled in.
fn front(b: anytype, sc: *Scope, count: c_int) !struct { ly: dsv41.Layer, x: A, y: A, sa: dsv41.Split } {
    const d = 5120;
    var ly = b.m.layers[0];
    ly.hc_ffn = .{ .fn_w = try b.f32s(sc, &.{ 24, 4 * d }), .scale = try b.f32s(sc, &.{24}), .base = try b.f32s(sc, &.{24}) };
    ly.ffn_norm = try b.bf(sc, &.{d});
    ly.gate_w = try b.bf(sc, &.{ count, d });
    ly.gate_pairs = try dsv41.packGate(sc, ly.gate_w);
    ly.gate_bias = try b.f32s(sc, &.{ 1, count });
    ly.top_k = 6;
    try dsv41.evalAll(&.{ly.gate_pairs});
    const z = try b.f32s(sc, &.{ 1, 24 });
    return .{ .ly = ly, .x = try b.bf(sc, &.{ 1, 4, d }), .y = try b.bf(sc, &.{ 1, d }), .sa = try dsv41.hcSplitWide(sc, &b.m, z, try dsv41.hcEps(sc, &b.m)) };
}

test "dsv41_tp lone row: a lane meets its inputs in today's order in the router's pairs" {
    // `packGate` puts pair p of lane l, element b of stretch s at s * 256 + p * 64 + l * 2 + b; the kernel stores its row by bits.
    for (0..5120) |d| {
        const s, const l, const p, const e = .{ d / 256, d / 8 % 32, d / 2 % 4, d % 2 };
        try testing.expectEqual(s * 256 + p * 64 + l * 2 + e, (d & ~@as(usize, 255)) + (d & 6) * 32 + ((d >> 2) & 62) + (d & 1));
    }
    for (0..32) |lane| {
        var seen: usize = 0;
        var at = lane * 2;
        while (at < 5120) : (at += 64) for (0..2) |e| {
            const today = seen / 8 * 256 + lane * 8 + seen % 8;
            try testing.expectEqual((today & ~@as(usize, 255)) + (today & 6) * 32 + ((today >> 2) & 62) + (today & 1), at + e);
            seen += 1;
        };
        try testing.expectEqual(160, seen);
    }
}

/// The router on pairs: stream, mixes, normed row, picks and weights. The planted fault is a gate left in its old order.
pub fn router(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    for (0..rounds) |_| {
        var sc = b.scope();
        defer sc.deinit();
        var f = try front(&b, &sc, 384);
        var want: [7]A = undefined;
        var got: [7]A = undefined;
        try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &want));
        sc.lone = true;
        defer sc.lone = false;
        try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
        try expectSame(&want, &got);
        f.ly.gate_pairs = f.ly.gate_w;
        try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
        try expectOther(&want, &got);
    }
}
