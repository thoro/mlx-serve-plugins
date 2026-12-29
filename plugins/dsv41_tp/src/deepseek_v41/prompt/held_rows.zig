//! The first Engram table's rows for the next prompt of a kept chat, copied from the page cache's own pages. The table lies there whole (`holdCodes`)
//! and a round's rows and a prompt's from position 0 come out of its mapping; a prompt that starts behind kept rows read each row with a `pread` on
//! 32 threads, which wait for each other at the file's lock, while layer 1 waits for the rows. The same bytes.
//! `DSV41TP_HELD_ROWS`, 1 unless set, 0 for a `pread` a row; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("../narrow.zig");

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
/// The reads that went this way, counted on the reader's thread.
pub var ran: std.atomic.Value(u32) = .init(0);

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_HELD_ROWS");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    ran.store(0, .monotonic);
}

pub fn on() bool {
    return setting;
}

pub fn note(rows: usize) void {
    if (ran.fetchAdd(1, .monotonic) == 0) log.info("[dsv41-held-rows] {d} table rows of a kept chat's next prompt copied from memory\n", .{rows});
}
