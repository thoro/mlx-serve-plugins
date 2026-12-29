//! What the launches of a command buffer may bind in a group's round. MLX ends a buffer past 50 x 2^20 numbers, and each attention launch over
//! eight chats of 13K tokens or more binds that much, as does one chat of 100K: nearly every launch was submitted by itself. Same words.
//! `DSV41TP_TABLES`, 1 unless set, 0 for MLX's own limit; both Macs must have the same.

const std = @import("std");
const narrow = @import("narrow.zig");

/// The limit in MLX's unit of 2^20 numbers. The rows of 28 chats of 31K stay below it, a layer's experts do not: their launches go to the GPU
/// at once, as with MLX's own.
pub const mb = 512;
/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
/// For tests: the groups' rounds that asked.
pub var asked: u32 = 0;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_TABLES");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    asked = 0;
}

/// Whether a round of `slots` requests raises the limit.
pub fn serves(slots: usize) bool {
    if (slots < 2) return false;
    asked +|= 1;
    return setting;
}

test "dsv41_tp tables: a group's rounds only, and only while it is on" {
    defer set(false);
    for ([_]bool{ false, true }) |on| {
        set(on);
        for (0..33) |n| try std.testing.expectEqual(on and n > 1, serves(n));
    }
}
