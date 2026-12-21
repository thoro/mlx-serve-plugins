//! `DSV41TP_EXPERT_VOTE`, lossy: a grouped round reads fewer experts. The matrix-unit launches cost about 7.9 us an expert
//! and 2 us a row, and in recorded 64-row rounds over a third of the experts read served a single row.
//!
//! Every row routes as usual first. An expert stays when a row has it among its `best` strongest picks or two rows picked
//! it. The rows then route again with the other experts last, so a row's strongest picks never move, and a weak pick no
//! other row shares moves to the row's next best expert that is read anyway. The weights are normalized over the new picks.
//! A reply then depends on the requests it shares a round with.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const dsv41 = @import("deepseek_v41.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;

/// `ROUTE_SOURCE` with every expert `picks` does not keep put behind the kept ones. They stay in reach for a row with
/// fewer than K kept experts.
const SOURCE = dsv41.patched(dsv41.ROUTE_SOURCE, "  t_s[e] = s;\n",
    \\  t_s[e] = s;
    \\  int rows = 0;
    \\  bool strong = false;
    \\  for (int i = 0; i < int(picks_shape[0]); ++i) for (int r = 0; r < K; ++r) if (int(picks[i * K + r]) == e) {
    \\    ++rows;
    \\    strong = strong || r < BEST;
    \\  }
    \\  if (rows < 2 && !strong) v -= 10000.0f;
    \\
);

pub fn build() !Kernel {
    return dsv41.buildKernel("dsv41tp_route_vote", &.{ "logits", "bias", "scal", "picks" }, &.{ "idx", "wts" }, SOURCE, "");
}

/// The picks a row always keeps, 1 to 5; anything else turns the vote off (0).
pub fn setting(value: ?[]const u8) usize {
    const n = std.fmt.parseInt(usize, value orelse return 0, 10) catch return 0;
    return if (n >= 1 and n <= 5) n else 0;
}

var engaged = false;

/// Logs the first round the vote routed.
pub fn note(rows: usize, best: usize, rank: usize) void {
    if (engaged) return;
    engaged = true;
    log.info("[dsv41-expert-vote] LOSSY engaged rows={d} best={d} rank={d}\n", .{ rows, best, rank });
}

test "expert vote: only one to five protected picks turn it on" {
    for ([_]?[]const u8{ null, "", "0", "6", "-1", "true", "3x" }) |v| try testing.expectEqual(0, setting(v));
    try testing.expectEqual(1, setting("1"));
    try testing.expectEqual(5, setting("5"));
}

const t_rows = 80;
const t_experts = 384;
const t_k = 6;
const Picks = [t_rows][t_k]u32;

/// One row's picks on the CPU, the experts outside `keep` last.
fn pick(z: []const f32, bias: []const f32, keep: ?*const [t_experts]bool, out: *[t_k]u32) void {
    for (out, 0..) |*o, r| {
        var top = -std.math.inf(f64);
        for (z, bias, 0..) |x, b, e| {
            if (std.mem.indexOfScalar(u32, out[0..r], @intCast(e)) != null) continue;
            const v = @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(@as(f64, x))))) + b - @as(f64, if (keep) |k| (if (k[e]) 0 else 10000) else 0);
            if (v > top) {
                top = v;
                o.* = @intCast(e);
            }
        }
    }
}

fn kept(picks: []const [t_k]u32, best: usize) [t_experts]bool {
    var rows: [t_experts]usize = @splat(0);
    var keep: [t_experts]bool = @splat(false);
    for (picks) |row| for (row, 0..) |e, r| {
        rows[e] += 1;
        if (r < best or rows[e] > 1) keep[e] = true;
    };
    return keep;
}

/// Logits with a few popular experts, as real rounds have.
fn draw(rnd: std.Random, z: *[t_rows][t_experts]f32, bias: *[t_experts]f32) void {
    var popular: [t_experts]f32 = undefined;
    for (&popular, bias) |*p, *b| {
        p.* = rnd.floatNorm(f32) - 2;
        b.* = 0.05 * rnd.floatNorm(f32);
    }
    for (z) |*row| for (row, popular) |*x, p| {
        x.* = p + 1.2 * rnd.floatNorm(f32);
    };
}

fn used(picks: *const Picks) usize {
    var seen: std.StaticBitSet(t_experts) = .empty;
    for (picks) |row| for (row) |e| seen.set(e);
    return seen.count();
}

test "expert vote: strong and shared picks stay, lone weak picks move to an expert that is read" {
    var prng: std.Random.DefaultPrng = .init(11);
    var z: [t_rows][t_experts]f32 = undefined;
    var bias: [t_experts]f32 = undefined;
    draw(prng.random(), &z, &bias);
    var before: Picks = undefined;
    for (&z, &before) |*row, *p| pick(row, &bias, null, p);
    for (1..6) |best| {
        const keep = kept(&before, best);
        var after: Picks = undefined;
        for (&z, &after) |*row, *p| pick(row, &bias, &keep, p);
        try testing.expect(used(&after) < used(&before));
        for (before, after) |b, a| {
            try testing.expectEqualSlices(u32, b[0..best], a[0..best]);
            for (b) |e| if (keep[e]) try testing.expect(std.mem.indexOfScalar(u32, &a, e) != null);
            for (a, 0..) |e, r| try testing.expect(keep[e] and std.mem.indexOfScalar(u32, a[0..r], e) == null);
        }
    }
}

test "expert vote: the launch routes as the rule does, and a row short of kept experts still gets six" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const plain = try dsv41.buildKernel("dsv41tp_route", &.{ "logits", "bias", "scal" }, &.{ "idx", "wts" }, dsv41.ROUTE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(plain);
    var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var prng: std.Random.DefaultPrng = .init(23);
    var z: [t_rows][t_experts]f32 = undefined;
    var bias: [t_experts]f32 = undefined;
    draw(prng.random(), &z, &bias);
    for ([_]usize{ 33, 64, t_rows }) |rows| for ([_]usize{ 1, 3, 5 }) |best| {
        const logits = try sc.keep(mlx.mlx_array_new_data(&z, &[_]c_int{ @intCast(rows), t_experts }, 2, .float32));
        const gate: dsv41.Gate = .{ .bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, t_experts }, 2, .float32)), .scale = 2.5, .k = t_k, .norm = true };
        const first = try dsv41.routeOn(&sc, plain, gate, logits, null);
        const second = try dsv41.routeOn(&sc, kern, gate, logits, .{ .picks = first.idx, .best = best });
        try dsv41.evalAll(&.{ first.idx, second.idx, second.wts });
        var before: Picks = undefined;
        for (z[0..rows], before[0..rows]) |*row, *p| pick(row, &bias, null, p);
        const keep = kept(before[0..rows], best);
        const a = mlx.mlx_array_data_uint32(first.idx).?;
        const b = mlx.mlx_array_data_uint32(second.idx).?;
        const w = mlx.mlx_array_data_float32(second.wts).?;
        for (0..rows) |i| {
            var want: [t_k]u32 = undefined;
            pick(&z[i], &bias, &keep, &want);
            try testing.expectEqualSlices(u32, &before[i], a[i * t_k ..][0..t_k]);
            try testing.expectEqualSlices(u32, &want, b[i * t_k ..][0..t_k]);
            var sum: f32 = 0;
            for (w[i * t_k ..][0..t_k]) |v| sum += v;
            try testing.expectApproxEqAbs(2.5, sum, 1e-4);
        }
    };
    // Every row has the same best pick and shares no other, so one expert is kept and five picks come from the rest.
    const wide = 40;
    var alone: [wide][t_experts]f32 = @splat(@splat(-20));
    for (&alone, 0..) |*row, i| {
        row[0] = 9;
        for (0..t_k - 1) |j| row[1 + i * (t_k - 1) + j] = @floatFromInt(8 - j);
    }
    const none: [t_experts]f32 = @splat(0);
    const logits = try sc.keep(mlx.mlx_array_new_data(&alone, &[_]c_int{ wide, t_experts }, 2, .float32));
    const gate: dsv41.Gate = .{ .bias = try sc.keep(mlx.mlx_array_new_data(&none, &[_]c_int{ 1, t_experts }, 2, .float32)), .scale = 2.5, .k = t_k, .norm = true };
    const first = try dsv41.routeOn(&sc, plain, gate, logits, null);
    const second = try dsv41.routeOn(&sc, kern, gate, logits, .{ .picks = first.idx, .best = 1 });
    try dsv41.evalAll(&.{ first.idx, second.idx });
    const a = mlx.mlx_array_data_uint32(first.idx).?[0 .. wide * t_k];
    try testing.expectEqualSlices(u32, a, mlx.mlx_array_data_uint32(second.idx).?[0 .. wide * t_k]);
}
