//! The experts of a prompt's piece of few rows: its last 128, which alone run the upper half of the layers, a short prompt, a label. They take the
//! launches of a step of many users (`dsv41.moeFused`), which read each expert once for all its rows. The formula and the number formats are the same.
//! The sums run in another order and round once a row, where the prompt's launches round what each expert adds.
//! `DSV41TP_PROMPT_END_KERNELS`, 1 unless set, 0 for the prompt's launches at every length; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const dsv41 = @import("../deepseek_v41.zig");
const narrow = @import("../narrow.zig");
const trial = @import("../trial.zig");

/// The most rows. Measured on 29 December, on one Mac, with the experts that rows of 28 chats picked: 1,761 to 1,952 against 2,443 to 2,722 us a
/// layer at 128 rows, 2,253 to 2,430 against 2,859 to 3,177 at 192. With even picks also 4,595 against 5,335 at 384, which no pair has run.
pub const most = 192;
/// The trial can also take a prompt alone up to the round kernel's plan limit.
pub const trial_most = @import("../decode/moe_nax.zig").max_rows;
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

/// Keep the joint launch policy independent of the width of the riding round.
pub fn extended(rows: usize, riding: bool) bool {
    return setting and !riding and rows > most and rows <= trial_most and trial.enabled(.prompt_nax, false);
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

test "dsv41_tp prompt end: bit 8 extends a prompt alone, keeping the release and round limits" {
    const t = std.testing;
    const pair = struct {
        fn agree(_: trial.Words) !void {}
        fn refuse(_: trial.Words) !void {
            return error.RanksDiffer;
        }
    };
    defer set(false);
    defer _ = trial.begin(null);
    try t.expectEqual(256, trial.bit(.prompt_nax));
    try t.expectEqual(384, trial_most);
    set(true);
    _ = trial.begin("1");
    try t.expect(!extended(193, false));
    const control = [_]u32{ 1, 90817, 7321, 0, 0, 3, 257, 1, 32769 };
    try t.expectError(error.RanksDiffer, trial.begins(&control, 0, pair.refuse));
    try t.expect(!extended(193, false));
    try trial.begins(&control, 0, pair.agree);
    for ([_]bool{ true, false, false, true }) |on| {
        try trial.begins(&.{ 41, 42 }, 30000, pair.agree);
        for ([_]bool{ false, true }) |release| {
            set(release);
            for (0..trial_most + 65) |n| {
                try t.expectEqual(release and n >= 17 and n <= 192, serves(n));
                try t.expectEqual(release and on and n >= 193 and n <= trial_most, extended(n, false));
                try t.expect(!extended(n, true));
            }
        }
        try t.expectEqual(0, trial.observed.took);
    }
    _ = trial.begin(null);
    try t.expect(!extended(193, false));
}
