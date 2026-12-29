//! A prompt's experts with 16 to 95 rows each, so 1,024 to 6,143 rows a call: they run on the one-buffer schedule that the wider calls have, whose
//! matrix-unit calls read the weights, and in the down pass the rows too, from memory. The double-buffered one copies both into registers first. The
//! depth order and the roundings are the same, so the words are.
//! `DSV41TP_PROMPT_SEG`, 1 unless set, 0 for the double-buffered schedule; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("../narrow.zig");

/// The rows an expert it serves, on average: from `least` to one under `end`.
pub const least = 16;
pub const end = 96;
/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
var logged = false;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_PROMPT_SEG");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    logged = false;
}

pub fn on() bool {
    return setting;
}

pub fn note(pairs: c_int) void {
    if (!logged) log.info("[dsv41-one-buffer] a prompt's experts on the one-buffer schedule: {d} pairs of row and expert\n", .{pairs});
    logged = true;
}
