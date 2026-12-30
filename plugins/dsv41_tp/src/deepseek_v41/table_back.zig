//! The first Engram table's codes stay in the page cache only while nothing else needs the memory (`Table.holdCodes`). Under 32 agents macOS drops a
//! part of them, and from then on every round and prompt that finds more than 3 of 64 rows gone reads all its rows from the file, one call a row. Nothing
//! brings the lost part back: a row read again brings its own page alone. With this setting the thread that read the table at load stays, looks when a
//! reader found rows gone, and reads the lost pages again where the table has room beside all memory in use. The same bytes from either place, so the
//! ranks need not have the same setting.
//! `DSV41TP_TABLE_BACK`, 0 unless set, 1 to turn it on.

const std = @import("std");
const log = @import("mlx_serve").log;

var setting: std.atomic.Value(bool) = .init(false);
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
    setting.store(to, .release);
    gone.store(0, .monotonic);
}

pub fn on() bool {
    return setting.load(.acquire);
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
