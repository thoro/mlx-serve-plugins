//! `DSV41TP_EXPERT_VOTE`, lossy: a grouped round reads fewer experts. The matrix-unit launches cost about 7.9 us an expert
//! and 2 us a row, and in recorded 64-row rounds over a third of the experts read served a single row.
//!
//! Every row routes as usual first. An expert stays when a row has it among its `best` strongest picks or two rows picked
//! it. The rows then route again with the other experts last, so a row's strongest picks never move, and a weak pick no
//! other row shares moves to the row's next best expert that is read anyway. The weights are normalized over the new picks.
//! Past `pairs_from` rows a second setting also moves weak picks that only two rows share. In recorded rounds joined to
//! 128 rows that moves 13% of the picks and reads 128 experts, where the first rule reads 161. In rounds of 33 rows it
//! would move 33% and at 80 rows 19%, so narrower rounds keep the first rule unless the setting says otherwise.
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
    \\  if (rows <= ALONE && !strong) v -= 10000.0f;
    \\
);

pub fn build() !Kernel {
    return dsv41.buildKernel("dsv41tp_route_vote", &.{ "logits", "bias", "scal", "picks" }, &.{ "idx", "wts" }, SOURCE, "");
}

/// The narrowest round that takes the second rule, unless the setting names another.
pub const pairs_from = 97;

/// What one round routes by: a row's `best` strongest picks stay, and an expert at most `alone` rows picked moves.
pub const Rule = struct { best: usize, alone: usize = 1 };

pub const Setting = struct {
    /// The picks a row always keeps; 0: no vote.
    best: usize = 0,
    /// The picks a row keeps from `from` rows on, where picks two rows share move too; 0: one rule for all rounds.
    pairs: usize = 0,
    from: usize = pairs_from,
    /// The most rows that may share a pick that moves in those rounds.
    shared: usize = 2,

    /// "3", "3,2" with the rule for wide rounds, "3,2,65" with the rows it starts at, 33 to 128, or "3,1,65,3" where picks
    /// up to three rows share move, 2 to 5. The picks 1 to 5; anything else turns the vote off.
    pub fn parse(value: ?[]const u8) Setting {
        var parts = std.mem.splitScalar(u8, value orelse return .{}, ',');
        var s: Setting = .{ .best = count(parts.next().?) };
        if (parts.next()) |p| {
            s.pairs = count(p);
            if (s.pairs == 0) return .{};
        }
        if (parts.next()) |p| s.from = std.fmt.parseInt(usize, p, 10) catch return .{};
        if (parts.next()) |p| {
            s.shared = count(p);
            if (s.shared < 2) return .{};
        }
        return if (s.best > 0 and s.from >= 33 and s.from <= 128 and parts.next() == null) s else .{};
    }

    fn count(v: []const u8) usize {
        const n = std.fmt.parseInt(usize, v, 10) catch return 0;
        return if (n >= 1 and n <= 5) n else 0;
    }

    pub fn rule(s: Setting, rows: usize) Rule {
        return if (s.pairs > 0 and rows >= s.from) .{ .best = s.pairs, .alone = s.shared } else .{ .best = s.best };
    }
};

/// `DSV41TP_DRAFT_EXPERTS`: a wide draft group's experts on the matrix units. Drafts are only proposals the trunk checks, so
/// a stricter rule than the trunk's costs accepted drafts and never changes a reply.
pub const Draft = struct {
    on: bool = false,
    /// Null: the trunk's rule for as many rows.
    rule: ?Rule = null,

    /// "1", or "2,2" with the picks a row keeps and the rows an expert needs more than, 1 to 5 each. Anything else is off.
    pub fn parse(value: ?[]const u8) Draft {
        const v = value orelse return .{};
        if (std.mem.eql(u8, v, "1")) return .{ .on = true };
        var parts = std.mem.splitScalar(u8, v, ',');
        const r: Rule = .{ .best = Setting.count(parts.next().?), .alone = Setting.count(parts.next() orelse "") };
        return if (r.best > 0 and r.alone > 0 and parts.next() == null) .{ .on = true, .rule = r } else .{};
    }
};

var engaged: [2][5]bool = @splat(@splat(false));

/// Logs the first round each rule routed, a draft's apart from the trunk's.
pub fn note(rows: usize, r: Rule, rank: usize, draft: bool) void {
    const seen = &engaged[@intFromBool(draft)][r.alone - 1];
    if (seen.*) return;
    seen.* = true;
    log.info("[dsv41-expert-vote] {s} engaged rows={d} best={d} alone={d} rank={d}\n", .{ if (draft) "drafts" else "LOSSY", rows, r.best, r.alone, rank });
}

test "expert vote: only one to five protected picks turn it on, and only wide rounds move pairs" {
    for ([_]?[]const u8{ null, "", "0", "6", "-1", "true", "3x", ",", "3,", ",2", "3,0", "0,2", "3,6", "3,2,1", "3,2,32", "3,2,129", "3,2,", "3,2,65,1", "3,1,65,6", "3,1,65,", "3,1,65,3,1", "3, 2" }) |v| try testing.expectEqual(Setting{}, Setting.parse(v));
    try testing.expectEqual(Setting{ .best = 1 }, Setting.parse("1"));
    try testing.expectEqual(Setting{ .best = 5 }, Setting.parse("5"));
    const both: Setting = .parse("3,2");
    try testing.expectEqual(Setting{ .best = 3, .pairs = 2 }, both);
    const lower: Setting = .parse("3,2,65");
    try testing.expectEqual(Rule{ .best = 3, .alone = 1 }, lower.rule(64));
    try testing.expectEqual(Rule{ .best = 2, .alone = 2 }, lower.rule(65));
    const three: Setting = .parse("3,1,65,3");
    try testing.expectEqual(Rule{ .best = 3, .alone = 1 }, three.rule(64));
    try testing.expectEqual(Rule{ .best = 1, .alone = 3 }, three.rule(65));
    try testing.expectEqual(Setting.parse("3,1,65"), Setting.parse("3,1,65,2"));
    for ([_]usize{ 33, 80, 96 }) |n| try testing.expectEqual(Rule{ .best = 3, .alone = 1 }, both.rule(n));
    for ([_]usize{ 97, 128 }) |n| {
        try testing.expectEqual(Rule{ .best = 2, .alone = 2 }, both.rule(n));
        try testing.expectEqual(Rule{ .best = 3, .alone = 1 }, Setting.parse("3").rule(n));
    }
}

test "expert vote: a draft group takes the trunk's rule or one of its own" {
    for ([_]?[]const u8{ null, "", "0", "2", "1,", ",1", "0,2", "2,6", "2,2,2", "on" }) |v| try testing.expectEqual(Draft{}, Draft.parse(v));
    try testing.expectEqual(Draft{ .on = true }, Draft.parse("1"));
    try testing.expectEqual(Draft{ .on = true, .rule = .{ .best = 1, .alone = 3 } }, Draft.parse("1,3"));
}

const t_rows = 160;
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

fn kept(picks: []const [t_k]u32, rule: Rule) [t_experts]bool {
    var rows: [t_experts]usize = @splat(0);
    var keep: [t_experts]bool = @splat(false);
    for (picks) |row| for (row, 0..) |e, r| {
        rows[e] += 1;
        if (r < rule.best or rows[e] > rule.alone) keep[e] = true;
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

test "expert vote: strong and shared picks stay, weak picks of one to three rows move to an expert that is read" {
    var prng: std.Random.DefaultPrng = .init(11);
    var z: [t_rows][t_experts]f32 = undefined;
    var bias: [t_experts]f32 = undefined;
    draw(prng.random(), &z, &bias);
    var before: Picks = undefined;
    for (&z, &before) |*row, *p| pick(row, &bias, null, p);
    for (1..6) |best| for (1..4) |alone| {
        const keep = kept(&before, .{ .best = best, .alone = alone });
        var after: Picks = undefined;
        for (&z, &after) |*row, *p| pick(row, &bias, &keep, p);
        try testing.expect(used(&after) < used(&before));
        for (before, after) |b, a| {
            try testing.expectEqualSlices(u32, b[0..best], a[0..best]);
            for (b) |e| if (keep[e]) try testing.expect(std.mem.indexOfScalar(u32, &a, e) != null);
            for (a, 0..) |e, r| try testing.expect(keep[e] and std.mem.indexOfScalar(u32, a[0..r], e) == null);
        }
    };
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
    for ([_]usize{ 33, 80, 128, t_rows }) |rows| for ([_]Rule{ .{ .best = 1 }, .{ .best = 3 }, .{ .best = 5 }, .{ .best = 2, .alone = 2 }, .{ .best = 4, .alone = 2 }, .{ .best = 1, .alone = 3 } }) |rule| {
        const logits = try sc.keep(mlx.mlx_array_new_data(&z, &[_]c_int{ @intCast(rows), t_experts }, 2, .float32));
        const gate: dsv41.Gate = .{ .bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, t_experts }, 2, .float32)), .scale = 2.5, .k = t_k, .norm = true };
        const first = try dsv41.routeOn(&sc, plain, gate, logits, null);
        const second = try dsv41.routeOn(&sc, kern, gate, logits, .{ .picks = first.idx, .rule = rule });
        try dsv41.evalAll(&.{ first.idx, second.idx, second.wts });
        var before: Picks = undefined;
        for (z[0..rows], before[0..rows]) |*row, *p| pick(row, &bias, null, p);
        const keep = kept(before[0..rows], rule);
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
    const second = try dsv41.routeOn(&sc, kern, gate, logits, .{ .picks = first.idx, .rule = .{ .best = 1 } });
    try dsv41.evalAll(&.{ first.idx, second.idx });
    const a = mlx.mlx_array_data_uint32(first.idx).?[0 .. wide * t_k];
    try testing.expectEqualSlices(u32, a, mlx.mlx_array_data_uint32(second.idx).?[0 .. wide * t_k]);
}
