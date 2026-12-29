//! A prompt's experts at 1,280 to 6,143 rows a call, 20 to 95 an expert: they run on the one-buffer schedule that the wider calls have, whose
//! matrix-unit calls read the weights, and in the down pass the rows too, from memory. The double-buffered one copies both into registers first. The
//! depth order and the roundings are the same, so the words are. Up to 2,048 rows the packed weights of the next 128 inputs are read before the matrix
//! calls of these; from 3,072 on that brought less than the plain schedule, and between the two sizes nothing was timed.
//! `DSV41TP_PROMPT_SEG`, 1 unless set, 0 for the double-buffered schedule; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("../narrow.zig");

/// The rows of a tile, and whether the next weights are read ahead.
pub const Tile = struct { bm: c_int, look: bool };

/// By the rows of a call, up to and with `last`. Both gathers and the counting sort before them ask here.
const table = [_]struct { first: c_int, last: c_int, tile: Tile }{
    .{ .first = 1280, .last = 2048, .tile = .{ .bm = 64, .look = true } },
    .{ .first = 2049, .last = 3071, .tile = .{ .bm = 64, .look = false } },
    .{ .first = 3072, .last = 6143, .tile = .{ .bm = 128, .look = false } },
};

/// Null where the double-buffered schedule stays.
pub fn of(rows: c_int) ?Tile {
    for (table) |l| if (rows >= l.first and rows <= l.last) return l.tile;
    return null;
}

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
