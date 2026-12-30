//! The first Engram table's codes stay in the page cache only while nothing else needs the memory (`Table.holdCodes`). Under 32 agents macOS drops a
//! part of them, and from then on every round and prompt that finds more than 3 of 64 rows gone reads all its rows from the file, one call a row. Nothing
//! brings the lost part back: a row read again brings its own page alone. With this setting the thread that read the table at load stays, looks when a
//! reader found rows gone, and reads the lost pages again where the table has room beside all memory in use. The same bytes from either place, so the
//! ranks need not have the same setting.
//! It stands still while a reader is at work, and ends where the memory in use leaves no room for the table any more.
//! `DSV41TP_TABLE_BACK`, 0 unless set, 1 to turn it on; in a trial bit 4.

const std = @import("std");
const log = @import("mlx_serve").log;
const trial = @import("trial.zig");

/// Written at load, before the table's thread starts.
var setting = false;
/// What the inference thread last said to the readers' threads (`arm`).
var armed: std.atomic.Value(bool) = .init(false);
/// Readers of table rows at work.
var readers: std.atomic.Value(u32) = .init(0);
/// Pages came back since the inference thread last asked.
var came: std.atomic.Value(bool) = .init(false);
/// Readers that found more rows gone than the mapping is worth, since the thread last looked.
var gone: std.atomic.Value(u32) = .init(0);

/// Anything but 0 and 1 is off and said so: the table is then held as before.
pub fn parse(text: ?[]const u8) !bool {
    const t = text orelse return false;
    return 1 == std.fmt.parseInt(u1, t, 10) catch return error.Dsv41TpTableBack;
}

/// Reads the variable; the load calls it before the table's thread starts.
pub fn read() void {
    const v = std.c.getenv("DSV41TP_TABLE_BACK");
    set(parse(if (v) |p| std.mem.span(p) else null) catch blk: {
        log.warn("[dsv41-engram] DSV41TP_TABLE_BACK is neither 0 nor 1: the first table is not read back\n", .{});
        break :blk false;
    });
}

pub fn set(to: bool) void {
    setting = to;
    armed.store(to, .release);
    gone.store(0, .monotonic);
    came.store(false, .monotonic);
}

/// Whether the table's thread stays after the load.
pub fn stays() bool {
    return setting or trial.listens();
}

/// On the inference thread, as a round's or a prompt's readers start: the trial's mask is that thread's own.
pub fn arm() void {
    const now = trial.enabled(.table_back, setting);
    armed.store(now, .release);
    if (now and came.swap(false, .monotonic)) trial.note(.table_back);
}

pub fn on() bool {
    return armed.load(.acquire);
}

pub fn enter() void {
    _ = readers.fetchAdd(1, .acquire);
}

pub fn leave() void {
    _ = readers.fetchSub(1, .release);
}

pub fn reading() bool {
    return readers.load(.acquire) != 0;
}

/// Pages were read again: the next round or prompt says so in `took`.
pub fn back() void {
    came.store(true, .monotonic);
}

/// A reader found rows gone. On the reader's thread, so no more than a count.
pub fn note() void {
    _ = gone.fetchAdd(1, .monotonic);
}

/// Whether a reader found rows gone since the last call.
pub fn asked() bool {
    return gone.swap(0, .monotonic) != 0;
}

/// Whether the whole table and a sixty-fourth of RAM fit beside the `used` bytes no file holds. With less the pages read again would push out others of
/// the same table.
pub fn fits(table: u64, used: u64, total: u64) bool {
    return used != 0 and total -| used >= table +| total / 64;
}

pub const least_ms: i64 = 30_000;
pub const most_ms: i64 = 480_000;

/// The pause before the next look: twice as long each time rows were gone again soon after the look before, the least one after a quiet time.
pub fn pause(last: i64, since: i64) i64 {
    return if (since > 4 * last) least_ms else @min(2 * last, most_ms);
}

test "dsv41_tp table back: off unless set to 1, a wrong value refused; room beside the memory in use; rarer looks while the rows go again" {
    try std.testing.expect(!try parse(null));
    try std.testing.expect(!try parse("0"));
    try std.testing.expect(try parse("1"));
    for ([_][]const u8{ "", "2", "yes" }) |bad| try std.testing.expectError(error.Dsv41TpTableBack, parse(bad));
    const gb = 1_000_000_000;
    try std.testing.expect(fits(49 * gb, 220 * gb, 275 * gb));
    try std.testing.expect(!fits(49 * gb, 223 * gb, 275 * gb));
    try std.testing.expect(!fits(49 * gb, 300 * gb, 275 * gb));
    // No figure for the memory in use: nothing is read.
    try std.testing.expect(!fits(49 * gb, 0, 275 * gb));
    var p = least_ms;
    for ([_]i64{ 60_000, 120_000, 240_000, 480_000, 480_000 }) |want| {
        p = pause(p, p);
        try std.testing.expectEqual(want, p);
    }
    try std.testing.expectEqual(least_ms, pause(p, 4 * p + 1));
}

test "dsv41_tp table back: in a trial only the rounds with bit 4 ask, and the round behind the pages' return says so" {
    const t = std.testing;
    defer set(false);
    defer _ = trial.begin(null);
    set(false);
    _ = trial.begin(null);
    arm();
    try t.expect(!stays() and !on());
    _ = trial.begin("1");
    arm();
    // Before the first control the setting holds.
    try t.expect(stays() and !on());
    const base = trial.bit(.index_shared);
    const agreed = struct {
        fn all(_: trial.Words) anyerror!void {}
    }.all;
    try trial.begins(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 2, base | trial.bit(.table_back), base }, 0, agreed);
    for (0..6) |i| {
        trial.round(28);
        if (i >= 3) back();
        arm();
        try t.expectEqual(i % 2 == 0, on());
        // Rounds 3 and 5 have the bit off: what came back there is told by the next round that has it.
        try t.expectEqual(if (i == 4) trial.bit(.table_back) else 0, trial.observed.took);
    }
    note();
    try t.expect(asked() and !asked());
    enter();
    enter();
    leave();
    try t.expect(reading());
    leave();
    try t.expect(!reading());
}
