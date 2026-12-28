//! The launches of few rows: 2 to 6 of one user's draft round, and the plain step of 2 to 4 users. `DSV41TP_ROWS`, 1 unless set, 0 for none; both Macs
//! must have the same. Each form serves the row counts it was faster at. Draft rounds of several users keep the launches they had: they have more rows,
//! and from 7 on the forms lose.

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
/// Several users with a row each take the router and the output above and the fused projections of a solo round, whose rows have the words of a lone
/// step's. 2 and 4 users were faster by 8 %. At 8 the projections, two launches there, lost 0.4 ms a step and the other two showed no sure gain.
const users_most = 4;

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

/// Several users' step with a row each: a plain one.
pub fn users(rows: usize, slots: usize) bool {
    return slots > 1 and rows == slots and serves(users_most, rows);
}

pub fn router(rows: usize, slots: usize) bool {
    return if (slots == 1) serves(router_most, rows) else users(rows, slots);
}

pub fn query(rows: usize) bool {
    return serves(query_most, rows);
}

pub fn output(rows: usize, slots: usize) bool {
    return if (slots == 1) serves(output_most, rows) else users(rows, slots);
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
            try t.expectEqual(x and n >= 2 and n <= 6, router(n, 1));
            try t.expectEqual(x and n >= 2 and n <= 5, output(n, 1));
            try t.expectEqual(x and n >= 2 and n <= 3, query(n));
            for (2..most + 3) |slots| for ([_]bool{ users(n, slots), router(n, slots), output(n, slots) }) |on_here|
                try t.expectEqual(x and n == slots and n <= 4, on_here);
            try t.expect(!users(n, 1));
        }
    }
}
