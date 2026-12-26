//! `rows` and `picks` against float64 results from the same numbers.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const indexer = @import("indexer.zig");
const l = @import("launch.zig");
const tk = @import("testkit.zig");

const t = std.testing;
const dim = indexer.dim;
const best = indexer.best;
const Token = indexer.Token;
const none: l.Array = .{ .ctx = null };

test "hy41_tp indexer: a row reads its own group and picks, or all tokens where every group fits" {
    try t.expect(!indexer.needed(&.{ .{ .user = 0, .at = 2047 }, .{ .user = 1, .at = 3 } }));
    try t.expect(indexer.needed(&.{ .{ .user = 0, .at = 3 }, .{ .user = 1, .at = 2048 } }));
    try t.expectEqual(attn.Row{ .user = 1, .first = 2048, .count = 3, .cap = 4096 }, indexer.run(.{ .user = 1, .at = 2050 }, true, 4096));
    try t.expectEqual(attn.Row{ .user = 0, .first = 0, .count = 2048, .cap = 4096 }, indexer.run(.{ .user = 0, .at = 2047 }, false, 4096));
    // The own group's tokens and 511 groups are what `attend` takes at most.
    try t.expectEqual(attn.budget, 4 + best * attn.group);
}

test "hy41_tp indexer: the rows of a user's earlier tokens are found beside other users' rows" {
    const tokens = [_]Token{ .{ .user = 0, .at = 6 }, .{ .user = 0, .at = 7 }, .{ .user = 1, .at = 8 }, .{ .user = 1, .at = 9 }, .{ .user = 1, .at = 10 }, .{ .user = 2, .at = 11 }, .{ .user = 2, .at = 13 } };
    try t.expectEqual(3, indexer.before(&.{ .{ .user = 0, .at = 0 }, .{ .user = 0, .at = 1 }, .{ .user = 0, .at = 2 }, .{ .user = 0, .at = 3 }, .{ .user = 0, .at = 4 } }, 4));
    for ([_]u32{ 0, 1, 0, 1, 2, 0, 0 }, 0..) |want, i| try t.expectEqual(want, indexer.before(&tokens, i));
}

test "hy41_tp indexer: a row is cut into as few pieces as hold every score" {
    for ([_][3]usize{ .{ 0, 1, 0 }, .{ 512, 1, 1 }, .{ 513, 2, 1 }, .{ 2049, 8, 1 }, .{ 8192, 16, 1 }, .{ 8193, 16, 2 }, .{ 262144, 16, 32 } }) |c| {
        const p = indexer.pieces(c[0]);
        try t.expectEqual(@as(c_int, @intCast(c[1])), p.each);
        try t.expectEqual(@as(c_int, @intCast(c[2])), p.count);
    }
}

test "hy41_tp indexer: a call it does not serve is declined by name" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const w: indexer.Weights = .{ .key_norm = try g.zeros(&.{dim}, .float32), .value = try g.zeros(&.{ dim, dim }, .float32), .gate = try g.zeros(&.{ dim, dim }, .float32), .place = try g.zeros(&.{ 4, dim }, .float32), .group_norm = try g.zeros(&.{dim}, .float32) };
    const x = try g.zeros(&.{ 2, dim }, .bfloat16);
    const angles = try g.zeros(&.{ 2, 64 }, .float32);
    const index = [_]l.Array{ try g.zeros(&.{ 1, 1, 4000, dim }, .bfloat16), none };
    const good = [_]Token{ .{ .user = 0, .at = 4000 }, .{ .user = 1, .at = 0 } };
    const why = indexer.rowsRefusal(g.s, &w, x, &index, &good, angles);
    try t.expect(why == null or why == .no_matrix_unit);
    // The group's first tokens are neither in the call nor in the cache.
    try t.expectEqual(.reads, indexer.rowsRefusal(g.s, &w, x, &index, &.{ good[0], .{ .user = 1, .at = 3 } }, angles));
    try t.expectEqual(.users, indexer.rowsRefusal(g.s, &w, x, index[0..1], &good, angles));
    try t.expectEqual(.formats, indexer.rowsRefusal(g.s, &w, try g.astype(x, .float32), &index, &good, angles));

    const q = try g.zeros(&.{ 2, 16 * dim }, .bfloat16);
    const share = try g.zeros(&.{ 2, 16 }, .bfloat16);
    const also = indexer.picksRefusal(g.s, q, share, &index, &good, angles);
    try t.expect(also == null or also == .no_matrix_unit);
    try t.expectEqual(.reads, indexer.picksRefusal(g.s, q, share, &index, &.{ .{ .user = 0, .at = 4004 }, good[1] }, angles));
    try t.expectEqual(.reads, indexer.picksRefusal(g.s, q, share, &index, &.{ .{ .user = 0, .at = 2047 }, good[1] }, angles));
    try t.expectEqual(.formats, indexer.picksRefusal(g.s, q, q, &index, &good, angles));
    try t.expectEqual(.rows, indexer.picksRefusal(g.s, q, share, &index, &.{}, angles));
    // More rows than a launch of a prompt's reads together, of one user and of two.
    var many: [129]Token = @splat(good[0]);
    const wide = .{ try g.zeros(&.{ 129, 16 * dim }, .bfloat16), try g.zeros(&.{ 129, 16 }, .bfloat16), try g.zeros(&.{ 129, 64 }, .float32) };
    try t.expectEqual(also, indexer.picksRefusal(g.s, wide[0], wide[1], &index, &many, wide[2]));
    many[128] = good[1];
    try t.expectEqual(also, indexer.picksRefusal(g.s, wide[0], wide[1], &index, &many, wide[2]));
}

/// Each row's 64 numbers from `d` on, turned by its angles.
fn turn(v: []f64, angles: []const f32) void {
    for (0..32) |p| {
        const a = v[2 * p];
        const b = v[2 * p + 1];
        const c: f64 = angles[p];
        const s: f64 = angles[32 + p];
        v[2 * p] = a * c - b * s;
        v[2 * p + 1] = b * c + a * s;
    }
}

fn norm(v: *[dim]f64, weight: []const f32) void {
    var sum: f64 = 0;
    for (v) |x| sum += x * x;
    for (v, weight) |*x, w| x.* *= w / @sqrt(sum / dim + 1e-5);
}

test "hy41_tp gpu indexer: a group's key is pooled from its tokens, whichever call they came in" {
    try tk.needNax();
    var host = tk.Host.init(9);
    defer host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const n = 12;
    const raw = try host.normal(n * dim, 2);
    const own = try host.angles(n);
    for (0..n) |i| std.mem.copyForwards(f32, own[i * 64 ..][0..64], own[i / 4 * 4 * 64 ..][0..64]);
    const key_norm = try host.normal(dim, 1);
    const value = try host.normal(dim * dim, 0.1);
    const gate = try host.normal(dim * dim, 0.1);
    const place = try host.normal(4 * dim, 0.3);
    const group_norm = try host.normal(dim, 1);
    const w: indexer.Weights = .{ .key_norm = try g.fromSlice(f32, key_norm, &.{dim}), .value = try g.fromSlice(f32, value, &.{ dim, dim }), .gate = try g.fromSlice(f32, gate, &.{ dim, dim }), .place = try g.fromSlice(f32, place, &.{ 4, dim }), .group_norm = try g.fromSlice(f32, group_norm, &.{dim}) };
    var tokens: [n]Token = undefined;
    for (&tokens, 0..) |*k, i| k.* = .{ .user = 0, .at = @intCast(i) };
    const x = try tk.bf16Array(&g, raw, &.{ n, dim });
    const angles = try g.fromSlice(f32, own, &.{ n, 64 });
    const once = try tk.words(&g, (try indexer.rows(&g, &w, x, &.{none}, &tokens, angles, 1e-5)) orelse return error.Declined);

    var cache = none;
    var at: c_int = 0;
    for ([_]c_int{ 1, 1, 3, 2, 1, 4 }) |m| {
        const from: usize = @intCast(at);
        const new = (try indexer.rows(&g, &w, try g.sliceAxis(x, 0, at, at + m), &.{cache}, tokens[from..][0..@intCast(m)], try g.sliceAxis(angles, 0, at, at + m), 1e-5)) orelse return error.Declined;
        cache = if (at == 0) new else try g.concat(&.{ cache, new }, 0);
        at += m;
    }
    try t.expectEqualSlices(u16, once, try tk.words(&g, cache));

    for (0..n) |i| {
        var want: [dim]f64 = @splat(0);
        var keys: [4][dim]f64 = undefined;
        for (&keys, 0..) |*k, j| {
            for (k, raw[(i / 4 * 4 + j) * dim ..][0..dim]) |*o, v| o.* = v;
            norm(k, key_norm);
        }
        if (i % 4 < 3) want = keys[i % 4] else {
            for (&want, 0..) |*o, c| {
                var sum: f64 = 0;
                for (keys, 0..) |k, j| {
                    var v: f64 = 0;
                    var e: f64 = place[j * dim + c];
                    for (k, value[c * dim ..][0..dim], gate[c * dim ..][0..dim]) |y, a, b| {
                        v += y * a;
                        e += y * b;
                    }
                    o.* += v * @exp(e);
                    sum += @exp(e);
                }
                o.* /= sum;
            }
            norm(&want, group_norm);
            turn(want[64..], own[i * 64 ..][0..64]);
        }
        try t.expect(tk.distance(once[i * dim ..][0..dim], &want) < 0.006);
    }
}

/// `per` rows a user, the last of user u at `last[u]`, a user without a full group still without a cache: the picks against the best groups by float64 scores.
fn check(last: []const u32, per: u32) !void {
    var host = tk.Host.init(last[0]);
    defer host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const n = last.len * per;
    const r: c_int = @intCast(n);
    var index: [attn.max_users]l.Array = undefined;
    const caches = try host.alloc([]f32, last.len);
    for (last, caches, index[0..last.len]) |end, *c, *a| {
        c.* = try host.normal((end + 1) * dim, 1);
        a.* = if (end < 4) none else try tk.bf16Array(&g, c.*, &.{ 1, 1, @intCast(end + 1), dim });
    }
    const tokens = try host.alloc(Token, n);
    for (tokens, 0..) |*k, i| k.* = .{ .user = @intCast(i / per), .at = last[i / per] + 1 - per + @as(u32, @intCast(i % per)) };
    const q = try host.normal(n * 16 * dim, 1);
    const share = try host.normal(n * 16, 1);
    const own = try host.angles(n);
    const got_array = (try indexer.picks(&g, try tk.bf16Array(&g, q, &.{ r, 16 * dim }), try tk.bf16Array(&g, share, &.{ r, 16 }), index[0..last.len], tokens, try g.fromSlice(f32, own, &.{ r, 64 }))) orelse return error.Declined;
    try kit.mlx_ops.eval(got_array);
    const got = kit.mlx.mlx_array_data_int32(got_array).?[0 .. n * best];
    for ([_]usize{ 0, n / 2, n - 1 }) |i| {
        const groups = tokens[i].at / 4;
        const scores = try host.alloc(f64, groups);
        @memset(scores, 0);
        for (0..16) |h| {
            var v: [dim]f64 = undefined;
            for (&v, q[(i * 16 + h) * dim ..][0..dim]) |*o, x| o.* = x;
            turn(v[64..], own[i * 64 ..][0..64]);
            for (scores, 0..) |*s, k| {
                var d: f64 = 0;
                for (v, caches[tokens[i].user][(4 * k + 3) * dim ..][0..dim]) |a, b| d += tk.bf16(@floatCast(a)) * @as(f64, b);
                s.* += @max(d, 0) * share[i * 16 + h];
            }
        }
        const mine = got[i * best ..][0..best];
        const many = @min(groups, best);
        for (mine[0..many], 0..) |id, k| try t.expect(id >= 0 and id < groups and (k == 0 or mine[k - 1] < id));
        for (mine[many..]) |id| try t.expectEqual(-1, id);
        if (groups <= best) continue;
        // Every group left out scores at most what the worst pick does, to rounding.
        const taken = try host.alloc(bool, groups);
        @memset(taken, false);
        var worst = std.math.inf(f64);
        for (mine) |id| {
            taken[@intCast(id)] = true;
            worst = @min(worst, scores[@intCast(id)]);
        }
        for (scores, taken) |s, is| try t.expect(is or s <= worst + 1e-4);
    }
}

test "hy41_tp gpu indexer: the picks are the best groups before a row's own, for one user, several of unlike length and a prompt" {
    try tk.needNax();
    try check(&.{2048}, 1);
    try check(&.{20003}, 8);
    try check(&.{ 2, 9000, 2500, 20002 }, 3);
    // A prompt's rows, four of which share a read, and a last three.
    try check(&.{9001}, 131);
    // As many of several users, whose rows do not begin at every fourth.
    try check(&.{ 2600, 9000, 2100, 2500 }, 47);
    // Three pieces a row.
    try check(&.{70001}, 2);
}
