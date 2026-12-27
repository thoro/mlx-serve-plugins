//! `HY41TP_START`: what is handed to the GPU in one call instead of two at the start of a draft round, a sum of the parts below, 0 unless set.
//! Each time the GPU's queue runs empty the next hand-over begins about 0.2 ms late, so a small one ahead of a big one costs a start.
//!
//! The order of the link calls stays: the drafter's gathers, the tables' rows, then each layer's two sums. So the ranks need not be set alike.
//! The numbers stay too: the same arrays are computed by the same launches.

const std = @import("std");

/// The cached rows a drafter's pass reads go with its first layer.
pub const history: u8 = 1;
/// The tables' rows go with the open index rows, before layer 0 is built, and layer 0 does not wait for the ranks to exchange them.
pub const tables: u8 = 2;

var setting: ?u8 = null;
/// For tests: how often each part was used.
pub var used: struct { history: usize = 0, tables: usize = 0 } = .{};

/// The parts that `text` names; what is no sum of them is none.
pub fn parse(text: ?[]const u8) u8 {
    const v = std.fmt.parseInt(u8, text orelse return 0, 10) catch return 0;
    return if (v & ~(history | tables) != 0) 0 else v;
}

pub fn on(part: u8) bool {
    if (setting == null) setting = parse(if (std.c.getenv("HY41TP_START")) |v| std.mem.span(v) else null);
    return setting.? & part != 0;
}

/// For tests; null reads the variable again.
pub fn set(parts: ?u8) void {
    setting = parts;
}

test "hy41_tp start: a sum of the parts, off unless set" {
    try std.testing.expectEqual(0, parse(null));
    try std.testing.expectEqual(history | tables, parse("3"));
    for ([_][]const u8{ "", "4", "on", "-1" }) |x| try std.testing.expectEqual(0, parse(x));
}
