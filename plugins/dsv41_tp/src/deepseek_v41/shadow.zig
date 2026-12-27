//! `start.shadow`: what the drafter would have kept where the server rests from it. A plain step drafts too, the drafts are
//! only compared with the tokens that follow, and each block ends in one line of rank 0's log. A round's own block is
//! followed the same way, past the drafts it verified, so both kinds are counted by one rule.

const std = @import("std");
const kit = @import("mlx_serve");
const round = @import("round.zig");

const Open = struct { pos: usize, block: round.Block, right: u32 = 0, rest: u32, last: [2]u32, used: bool };

/// One request's blocks whose tokens are not all known.
pub const Watch = struct {
    /// Blocks open at once: none outlives the tokens it drafted.
    open: [round.max_drafts + 1]Open = undefined,
    n: usize = 0,
    /// Plain steps since the last round, and the drafts that one kept and verified.
    rest: u32 = 0,
    last: [2]u32 = .{ 0, 0 },

    /// The block drafted for the tokens past `pos`.
    pub fn add(w: *Watch, pos: usize, block: round.Block, used: bool) void {
        if (block.n == 0) return;
        if (w.n == w.open.len) w.remove(0);
        w.open[w.n] = .{ .pos = pos, .block = block, .rest = w.rest, .last = w.last, .used = used };
        w.n += 1;
    }

    /// The request holds `id` at `pos`. Calls `ended(sink, block)` for each block this settles.
    pub fn see(w: *Watch, pos: usize, id: u32, sink: anytype) void {
        var i: usize = 0;
        while (i < w.n) {
            const o = &w.open[i];
            const next = o.pos + 1 + o.right;
            if (pos < next) {
                i += 1;
                continue;
            }
            const hit = pos == next and o.block.ids[o.right] == id;
            if (hit) o.right += 1;
            if (hit and o.right < o.block.n) {
                i += 1;
                continue;
            }
            // A token this never saw (a step in company) says nothing about the drafts.
            if (pos == next) sink.ended(o);
            w.remove(i);
        }
    }

    fn remove(w: *Watch, i: usize) void {
        std.mem.copyForwards(Open, w.open[i .. w.n - 1], w.open[i + 1 .. w.n]);
        w.n -= 1;
    }
};

pub const Log = struct {
    rank: u32,
    slot: u32,

    pub fn ended(l: Log, o: *const Open) void {
        if (l.rank != 0) return;
        var buf: [16 * round.max_drafts]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        for (o.block.sure[0..o.block.n], 0..) |s, k| w.print("{s}{d:.3}", .{ if (k > 0) "/" else "", s }) catch {};
        kit.log.info("[shadow] slot={d} pos={d} used={d} rest={d} last={d}/{d} right={d} of={d} sure={s}\n", .{ l.slot, o.pos, @intFromBool(o.used), o.rest, o.last[0], o.last[1], o.right, o.block.n, w.buffered() });
    }
};

test "dsv41_tp shadow: a block is judged by the tokens after it, up to its first wrong draft" {
    const t = std.testing;
    const Sink = struct {
        got: [8][3]usize = undefined,
        n: usize = 0,
        fn ended(s: *@This(), o: *const Open) void {
            s.got[s.n] = .{ o.pos, o.right, @intFromBool(o.used) };
            s.n += 1;
        }
    };
    const blockOf = struct {
        fn f(ids: []const u32) round.Block {
            var b: round.Block = .{ .n = @intCast(ids.len) };
            @memcpy(b.ids[0..ids.len], ids);
            return b;
        }
    }.f;
    var s: Sink = .{};
    var w: Watch = .{};
    // The tokens 5, 6, 7, 8 from position 10 on.
    w.add(10, blockOf(&.{ 6, 7, 9 }), true);
    w.see(10, 5, &s);
    w.add(11, blockOf(&.{ 7, 8 }), false);
    w.see(11, 6, &s);
    w.see(12, 7, &s);
    try t.expectEqual(0, s.n);
    w.see(13, 8, &s);
    try t.expectEqual(2, s.n);
    try t.expectEqualDeep([2][3]usize{ .{ 10, 2, 1 }, .{ 11, 2, 0 } }, s.got[0..2].*);
    try t.expectEqual(0, w.n);
    // A position nobody showed it ends a block without a verdict.
    w.add(20, blockOf(&.{ 1, 2 }), false);
    w.see(23, 4, &s);
    try t.expectEqual(2, s.n);
    try t.expectEqual(0, w.n);
    // Never more blocks than it has room for.
    for (0..40) |k| w.add(30 + k, blockOf(&.{1}), false);
    try t.expectEqual(w.open.len, w.n);
}
