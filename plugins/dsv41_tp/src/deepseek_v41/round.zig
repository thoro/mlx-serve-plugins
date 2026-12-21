//! What a draft round decides, MLX-free: the drafts it verifies and the ones it keeps. Both ranks decide alike: every input
//! is gathered or the host's own, and no clock is read.

const std = @import("std");
const rounds = @import("mlx_serve").spec.rounds;

/// P9's tensor scheduler groups at most this many requests per round.
pub const max_slots = 16;

/// The most drafts a round verifies: they and the committed token fit the window ring's slack.
pub const max_drafts = rounds.MAX_DRAFTS;

/// Drafts with the drafter's confidence in each, in 0..1 (none for drafts the host copied from the context).
pub const Block = struct {
    n: u32 = 0,
    ids: [max_drafts]u32 = @splat(0),
    sure: [max_drafts]f32 = @splat(0),
};

/// Size the staged proposals so a full group can verify in one expert pass.
/// Reserve the committed row of each slot. Copied runs can still be longer.
pub fn stageWidth(block: usize, slots: usize, rows: usize) usize {
    std.debug.assert(slots != 0 and rows >= 2 * slots);
    return @min(block, rows / slots - 1);
}

test "dsv41_tp round: leave one committed row per slot in a full expert pass" {
    try testing.expectEqual(5, stageWidth(5, 1, 64));
    try testing.expectEqual(5, stageWidth(5, 10, 64));
    try testing.expectEqual(4, stageWidth(5, 11, 64));
    try testing.expectEqual(3, stageWidth(5, 16, 64));
    try testing.expectEqual(2, stageWidth(2, 16, 64));
}

pub fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

/// The leading drafts of `ids` a round may verify: at most `cap`, and none from a stop id on, which ends the turn.
pub fn allowed(ids: []const u32, cap: u32, stops: []const u32) u32 {
    const most = @min(ids.len, cap, max_drafts);
    for (ids[0..most], 0..) |id, k| if (std.mem.indexOfScalar(u32, stops, id) != null) return @intCast(k);
    return @intCast(most);
}

/// How many of a block's first `n` drafts to verify: the count that buys the most expected tokens a ms by `round_ms`
/// (`Forward.round_ms`: a round's cost by its drafts; not timed: all of them).
pub fn worth(b: *const Block, n: u32, calib: *const rounds.Calibration, round_ms: []const f32) u32 {
    if (round_ms.len < n + 1) return n;
    var p: [max_drafts]f32 = undefined;
    for (b.sure[0..n], p[0..n]) |c, *o| o.* = calib.probability(c);
    var costs: rounds.Costs = @splat(std.math.inf(f32));
    @memcpy(costs[1 .. n + 2], round_ms[0 .. n + 1]);
    return rounds.chooseRows(p[0..n], &costs).rows - 1;
}

/// The leading `drafts` the trunk picked itself: `best[k]` is its token after row k, so `best[kept]` is the next one.
pub fn kept(best: []const i32, drafts: []const u32) u32 {
    var n: u32 = 0;
    while (n < drafts.len and best[n] == @as(i32, @intCast(drafts[n]))) n += 1;
    return n;
}

const testing = std.testing;

test "dsv41_tp round: the kept drafts are the trunk's own leading picks" {
    const best = [_]i32{ 9, 2, 4 };
    try testing.expectEqual(2, kept(&best, &.{ 9, 2 }));
    try testing.expectEqual(1, kept(&best, &.{ 9, 3 }));
    try testing.expectEqual(0, kept(&best, &.{ 8, 2 }));
    try testing.expectEqual(0, kept(&best, &.{}));
}

test "dsv41_tp round: a verify holds no draft past the host's cap, the ring's slack or a stop id" {
    const ids: [20]u32 = @splat(3);
    try testing.expectEqual(max_drafts, allowed(&ids, 100, &.{}));
    try testing.expectEqual(4, allowed(&ids, 4, &.{7}));
    try testing.expectEqual(0, allowed(&ids, 0, &.{}));
    try testing.expectEqual(2, allowed(&.{ 1, 2, 7, 3 }, 9, &.{ 5, 7 }));
    try testing.expectEqual(0, allowed(&.{ 7, 3 }, 9, &.{7}));
}

test "dsv41_tp round: drafts are verified while their confidence pays for their rows, all of them untimed" {
    const calib: rounds.Calibration = .{ .head = true };
    var b: Block = .{ .n = 5 };
    @memcpy(b.sure[0..5], &[_]f32{ 0.95, 0.9, 0.1, 0.95, 0.95 });
    const ms = [_]f32{ 16, 19, 22, 25, 28, 31 };
    try testing.expectEqual(5, worth(&b, 5, &calib, &.{}));
    try testing.expectEqual(2, worth(&b, 5, &calib, &ms));
    try testing.expectEqual(1, worth(&b, 1, &calib, ms[0..2]));
    @memset(&b.sure, 0.01);
    try testing.expectEqual(0, worth(&b, 5, &calib, &ms));
    try testing.expectEqual(0, worth(&b, 0, &calib, &ms));
}
