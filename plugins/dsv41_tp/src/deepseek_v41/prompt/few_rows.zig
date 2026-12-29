//! The experts of a prompt's piece of few rows: its last 128, which alone run the upper half of the layers, a short prompt, a label. They take the
//! launches of a step of many users (`dsv41.moeFused`), which read each expert once for all its rows. The formula and the number formats are the same.
//! The sums run in another order and round once a row, where the prompt's launches round what each expert adds.
//! `DSV41TP_PROMPT_END_KERNELS`, 1 unless set, 0 for the prompt's launches at every length; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const dsv41 = @import("../deepseek_v41.zig");
const narrow = @import("../narrow.zig");

/// The most rows. Measured on 29 December, on one Mac, with the experts that rows of 28 chats picked: 1,761 to 1,952 against 2,443 to 2,722 us a
/// layer at 128 rows, 2,253 to 2,430 against 2,859 to 3,177 at 192. With even picks also 4,595 against 5,335 at 384, which no pair has run.
pub const most = 192;
/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
/// For tests: the calls that went this way.
pub var ran: u32 = 0;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_PROMPT_END_KERNELS");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    ran = 0;
}

/// Up to `region_rows` a prompt runs a step's launches as it is.
pub fn serves(rows: usize) bool {
    return setting and rows > dsv41.region_rows and rows <= most;
}

pub fn note(rows: usize) void {
    if (ran == 0) log.info("[dsv41-prompt-end] a prompt's {d} rows take the experts' launches of a step\n", .{rows});
    ran +|= 1;
}

test "dsv41_tp prompt end: pieces of 17 rows to the limit, only while it is on, and within what the launches take" {
    const t = std.testing;
    defer set(false);
    for ([_]bool{ false, true }) |on| {
        set(on);
        for (0..2 * most) |rows| try t.expectEqual(on and rows >= 17 and rows <= most, serves(rows));
    }
    try t.expect(most <= @import("../decode/moe_nax.zig").max_rows);
}
