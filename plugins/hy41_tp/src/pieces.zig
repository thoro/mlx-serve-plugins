//! A prompt pass too narrow for two halves (`trunk.halves`) stood still twice a layer, while its sums crossed the link: 32 of 227 ms at about 1,000
//! rows (recorded on two M5 Ultra). What makes a sum's parts and what first reads the sum works row by row: the attention's output product and the
//! experts' close, then the streams' mix. Here these run in pieces of the pass's rows. A piece crosses while the next one is multiplied, and is mixed
//! while the next one crosses. Attention, routes and experts stay one launch for all rows, so nothing large is read twice.

const std = @import("std");
const kit = @import("mlx_serve");

const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;

pub const most = 4;
/// A piece's rows are tiles of MLX's product, so that each row has the words it has in a whole one.
pub var tile: c_int = 64;

/// Rows a piece has at least, or null: no pass is cut so. The ranks must have the same: it sets the number and the widths of the sums. Set by a trial.
pub var least: ?c_int = null;
/// What a trial sets: each piece then has more than the 128 rows (`launch.lane_rows`) up to which another kernel makes the products, with another rounding.
pub const trial_least = 192;
/// Passes cut so.
pub var passes: usize = 0;

/// Rows a piece of a writers' round has at least, or null: no round is cut. Its 84 sums stand 78 us each at about 116 rows, with what is read ahead in
/// that time (recorded). Set by a trial, on both ranks.
pub var round_least: ?c_int = null;
/// What a trial sets: rounds of 80 rows and more go in two.
pub const trial_round_least = 40;
/// Rounds cut so.
pub var rounds: usize = 0;

/// The same for the first of two halves that read their experts together (`Halves.layer`), in two pieces at most. Its sums cross while the GPU has
/// too little of the second half's work: 137 us a layer were left at 1,810 rows (calculated from recorded launches).
pub var half_least: ?c_int = null;
/// First halves cut so.
pub var halves: usize = 0;

/// Where a pass's rows are cut.
pub const Cut = struct {
    n: usize = 1,
    /// Piece `k` has the rows from `at[k]` to `at[k + 1]`.
    at: [most + 1]c_int = @splat(0),

    pub fn of(rows: c_int) Cut {
        return by(rows, least orelse return .{}, most, tile);
    }

    pub fn ofHalf(rows: c_int) Cut {
        return by(rows, half_least orelse return .{}, 2, tile);
    }

    /// A round's sums are short: two pieces, cut at half a tile.
    pub fn ofRound(rows: c_int) Cut {
        return by(rows, round_least orelse return .{}, 2, @divExact(tile, 2));
    }

    fn by(rows: c_int, each: c_int, limit: c_int, to: c_int) Cut {
        const n = @min(limit, @divFloor(rows, each));
        if (n < 2) return .{};
        var c: Cut = .{ .n = @intCast(n) };
        for (c.at[1..c.n], 1..) |*x, k| x.* = @divFloor(@divFloor(rows * @as(c_int, @intCast(k)), n) + @divExact(to, 2), to) * to;
        c.at[c.n] = rows;
        return c;
    }

    /// Piece `k` of `x` `[rows, ..]`.
    pub fn part(c: *const Cut, g: *Graph, x: A, k: usize) !A {
        return if (c.n == 1) x else g.sliceAxis(x, 0, c.at[k], c.at[k + 1]);
    }

    /// All rows again.
    pub fn whole(c: *const Cut, g: *Graph, xs: *const [most]A) !A {
        return if (c.n == 1) xs[0] else g.concat(xs[0..c.n], 0);
    }

    pub fn parts(c: *const Cut, g: *Graph, x: A) ![most]A {
        var out: [most]A = @splat(.{});
        for (out[0..c.n], 0..) |*o, k| o.* = try c.part(g, x, k);
        return out;
    }

    /// `m.times` of each piece of `x`.
    pub fn times(c: *const Cut, g: *Graph, m: anytype, x: A) ![most]A {
        var out = try c.parts(g, x);
        for (out[0..c.n]) |*o| o.* = try m.times(g, o.*);
        return out;
    }
};

test "hy41_tp pieces: a pass is cut at whole tiles into pieces of nearly the same size, none under what was asked for less half a tile" {
    const t = std.testing;
    defer least = null;
    try t.expectEqual(1, Cut.of(959).n);
    least = trial_least;
    for (1..1200) |n| {
        const rows: c_int = @intCast(n);
        const c: Cut = .of(rows);
        try t.expectEqual(@max(1, @min(most, n / trial_least)), c.n);
        if (c.n == 1) continue;
        try t.expect(c.at[0] == 0 and c.at[c.n] == rows);
        for (c.at[0..c.n], c.at[1..][0..c.n]) |from, to| {
            try t.expect(@rem(from, tile) == 0);
            try t.expect(to - from > @import("fast/launch.zig").lane_rows);
        }
    }
    try t.expectEqualSlices(c_int, &.{ 0, 256, 500 }, Cut.of(500).at[0..3]);
    defer round_least = null;
    try t.expectEqual(1, Cut.ofRound(128).n);
    round_least = trial_round_least;
    try t.expectEqual(1, Cut.ofRound(79).n);
    try t.expectEqualSlices(c_int, &.{ 0, 32, 80 }, Cut.ofRound(80).at[0..3]);
    try t.expectEqualSlices(c_int, &.{ 0, 64, 116 }, Cut.ofRound(116).at[0..3]);
    try t.expectEqual(1, Cut.ofHalf(960).n);
    defer half_least = null;
    half_least = trial_least;
    try t.expectEqual(1, Cut.ofHalf(383).n);
    try t.expectEqualSlices(c_int, &.{ 0, 512, 960 }, Cut.ofHalf(960).at[0..3]);
    try t.expectEqual(2, Cut.ofHalf(1280).n);
}
