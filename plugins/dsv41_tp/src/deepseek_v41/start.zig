//! Work submitted before the host has read what a step or a draft round picked, by `DSV41TP_START` (a sum of the parts below,
//! 0 unless set; both Macs must have the same). It answers as without it.
//!
//! The order of the link calls, alike on both ranks. `E`: a table's rows (gather), `S`: a layer's two sums, `H`: the head
//! (gather).
//!   plain step, off:       E1 S0 S1 .. H | wait, wait | E1 S0 ..
//!   plain step, `plain`:   E1 S1 .. H S0' | wait | E1 S1 .. H S0'     (S0': layer 0 of the next step)
//! Early work is asked for by what both ranks hold alike (the plan, the gathered picks), and it is submitted whether or not
//! the next call takes it, so an end, a cancellation or a second request leaves no collective half met.

const std = @import("std");

/// A lone request's plain step is a round without drafts: one wait, and layer 0 of the next step behind the head.
pub const plain: u8 = 1;

/// What the ranks compare for a setting that is no such sum.
pub const unknown: u8 = 255;

const every: u8 = plain;
var setting: ?u8 = null;

/// The parts that `text` names. Anything but a sum of them is refused at load: `error.Dsv41TpStart`.
pub fn parse(text: ?[]const u8) !u8 {
    const t = text orelse return 0;
    const v = std.fmt.parseInt(u8, t, 10) catch return error.Dsv41TpStart;
    return if (v & ~every != 0) error.Dsv41TpStart else v;
}

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() !u8 {
    const v = std.c.getenv("DSV41TP_START");
    setting = try parse(if (v) |p| std.mem.span(p) else null);
    return setting.?;
}

pub fn on(part: u8) bool {
    return (setting orelse 0) & part != 0;
}

/// For tests.
pub fn set(parts: u8) void {
    setting = parts;
}

test "dsv41_tp start: a sum of the parts, off unless set, anything else refused" {
    const t = std.testing;
    try t.expectEqual(0, try parse(null));
    try t.expectEqual(every, try parse("1"));
    for ([_][]const u8{ "", "2", "-1", "on", "300" }) |x| try t.expectError(error.Dsv41TpStart, parse(x));
}
