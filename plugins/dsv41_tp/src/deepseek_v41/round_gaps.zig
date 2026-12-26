//! Where the host's time in a draft round goes: one log line a round and rank with the diag token `round-gaps` of
//! `MLX_SERVE_DIAG`. Clock reads only, on the thread that builds the round; nothing here waits for the GPU.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;

/// The ends of a round's parts, in the order they pass. A round without one gives it no time.
pub const Mark = enum {
    /// The drafts the host copied and those submitted early are placed. From here on it waits for the drafter.
    placed,
    /// The drafter's picks are read.
    picks,
    /// Every slot's drafts are cut to the rows the round takes.
    chosen,
    /// The Engram rows of every token are hashed.
    hashed,
    /// The thread that reads them has started.
    reading,
    /// Layer 0's first projections are with the GPU: it has work again.
    first,
    /// Layer 0's experts are with the GPU.
    experts,
    /// This rank's rows of the first table are read.
    packet,
    /// Both ranks' rows are here.
    table,
    /// The trunk and its head are with the GPU.
    built,
    /// The trunk's picks are read.
    trunk,
    /// Every slot is settled on its accepted drafts.
    settled,
    /// The next round's drafter is with the GPU.
    drafted,
};
const marks = std.enums.values(Mark).len;

/// What a round carried.
pub const Load = struct {
    slots: usize = 0,
    rows: usize = 0,
    /// Slots the host copied for.
    copied: usize = 0,
    /// Slots drafted early whose drafts the round took.
    early: usize = 0,
    /// Slots drafted inside the round.
    late: usize = 0,
};

var state: enum { unread, off, on } = .unread;
/// Nanoseconds; 0: not passed.
var at: [marks]i64 = @splat(0);
var entered: i64 = 0;
var left: i64 = 0;
var pool_left: usize = 0;
var pool_entered: usize = 0;
/// When the reader thread was done with the first table.
var first_read: std.atomic.Value(i64) = .init(0);
pub var load: Load = .{};

fn listed(tokens: []const u8) bool {
    var it = std.mem.splitScalar(u8, tokens, ',');
    while (it.next()) |t| if (std.mem.eql(u8, t, "round-gaps")) return true;
    return false;
}

pub fn on() bool {
    if (state == .unread) state = if (std.c.getenv("MLX_SERVE_DIAG")) |v| (if (listed(std.mem.span(v))) .on else .off) else .off;
    return state == .on;
}

pub fn now() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

/// Bytes MLX keeps for reuse: a host that cleared them between two rounds shows here.
fn pool() usize {
    var n: usize = 0;
    _ = mlx.mlx_get_cache_memory(&n);
    return n;
}

pub fn begin() void {
    if (!on()) return;
    entered = now();
    pool_entered = pool();
    at = @splat(0);
    first_read.store(0, .monotonic);
    load = .{};
}

/// The first pass of a round counts: later layers read tables too.
pub fn mark(m: Mark) void {
    if (state == .on and at[@backingInt(m)] == 0) at[@backingInt(m)] = now();
}

/// On the reader thread, behind the first table's rows.
pub fn tableRead() void {
    if (state == .on) first_read.store(now(), .monotonic);
}

/// Milliseconds of each part: from the last mark that passed to its own.
fn parts(start: i64, ends: *const [marks]i64) [marks]f64 {
    var out: [marks]f64 = @splat(0);
    var last = start;
    for (ends, &out) |t, *ms| if (t != 0) {
        ms.* = @as(f64, @floatFromInt(t - last)) / std.time.ns_per_ms;
        last = t;
    };
    return out;
}

/// `host`: from the end of the round before to this one, the server's own work (and on rank 1 the wait for its message).
/// `read`: the first table's rows, from the start of the reading; it runs beside the parts.
pub fn end(rank: u32) void {
    if (!on()) return;
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (parts(entered, &at), 0..) |ms, k| w.print(" {t}={d:.2}", .{ @as(Mark, @fromBackingInt(@intCast(k))), ms }) catch {};
    const started = at[@backingInt(Mark.reading)];
    const done = first_read.load(.monotonic);
    const read: f64 = if (done == 0 or started == 0) 0 else @as(f64, @floatFromInt(done - started)) / std.time.ns_per_ms;
    const host: f64 = if (left == 0) 0 else @as(f64, @floatFromInt(entered - left)) / std.time.ns_per_ms;
    kit.log.info("[round-gaps] rank={d} slots={d} rows={d} copied={d} early={d} late={d} pool_mb={d}>{d} host={d:.2}{s} read={d:.2}\n", .{
        rank, load.slots, load.rows, load.copied, load.early, load.late, pool_left >> 20, pool_entered >> 20, host, w.buffered(), read,
    });
    pool_left = pool();
    left = now();
}

test "round gaps: a part that did not pass takes no time, and the parts add up to the round" {
    var ends: [marks]i64 = @splat(0);
    ends[@backingInt(Mark.placed)] = 3_000_000;
    ends[@backingInt(Mark.first)] = 5_500_000;
    ends[@backingInt(Mark.drafted)] = 9_000_000;
    const got = parts(1_000_000, &ends);
    try std.testing.expectEqual(2.0, got[@backingInt(Mark.placed)]);
    try std.testing.expectEqual(0.0, got[@backingInt(Mark.picks)]);
    try std.testing.expectEqual(2.5, got[@backingInt(Mark.first)]);
    var sum: f64 = 0;
    for (got) |ms| sum += ms;
    try std.testing.expectEqual(8.0, sum);
}

test "round gaps: only its own token turns the line on" {
    try std.testing.expect(listed("step-trace,round-gaps"));
    for ([_][]const u8{ "", "round-gaps=0", "round", "step-trace" }) |s| try std.testing.expect(!listed(s));
}
