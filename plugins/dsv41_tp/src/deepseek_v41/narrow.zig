//! The launches of 2 to 6 rows of one user's draft round. `DSV41TP_ROWS`, 1 unless set, 0 for none; both Macs must have the same. Each form serves
//! the row counts it was faster at. Several users keep the launches they had: their plain steps showed no gain, and from 7 rows on both forms lose.

const std = @import("std");

/// The rows the texts are made for.
pub const least = 2;
pub const most = 6;

/// The most rows of each form. Stream, router and picks in one launch (`dsv41.ffnPreOne`), in the words of today's launches:
const router_most = 6;
/// wo_b on vectors (decode/wo_b_rows.zig), in the words a row has alone:
const output_most = 5;
/// wq_b on twice the threadgroups, in the same words, the drafter's launches too:
const query_most = 3;

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown: u8 = 255;

var setting = false;

/// Anything but 0 and 1 is refused at load. gap.zig's setting too.
pub fn parse(text: ?[]const u8) !bool {
    const t = text orelse return true;
    return 1 == std.fmt.parseInt(u1, t, 10) catch return error.Dsv41TpRows;
}

/// Reads the variable; the load calls it before the ranks compare, and before the texts are made.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_ROWS");
    setting = parse(if (v) |p| std.mem.span(p) else null) catch {
        setting = false;
        return unknown;
    };
    return @intFromBool(setting);
}

pub fn on() bool {
    return setting;
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
}

fn serves(top: usize, rows: usize) bool {
    return setting and rows >= least and rows <= top;
}

pub fn router(rows: usize) bool {
    return serves(router_most, rows);
}

pub fn query(rows: usize) bool {
    return serves(query_most, rows);
}

pub fn output(rows: usize) bool {
    return serves(output_most, rows);
}

test "dsv41_tp rows: on unless set to 0, anything but 0 and 1 refused" {
    const t = std.testing;
    try t.expect(try parse(null));
    try t.expect(try parse("1"));
    try t.expect(!try parse("0"));
    for ([_][]const u8{ "", "2", "-1", "on", "300" }) |x| try t.expectError(error.Dsv41TpRows, parse(x));
}

test "dsv41_tp rows: each form serves its own counts, and none with the setting off" {
    const t = std.testing;
    defer set(false);
    for ([_]bool{ false, true }) |x| {
        set(x);
        for (0..most + 3) |n| {
            try t.expectEqual(x and n >= 2 and n <= 6, router(n));
            try t.expectEqual(x and n >= 2 and n <= 5, output(n));
            try t.expectEqual(x and n >= 2 and n <= 3, query(n));
        }
    }
}
