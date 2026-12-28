//! Work submitted before the host has read what a step picked: `DSV41TP_START`, 1 unless set, 0 for none; both Macs must have the same.
//! A lone greedy request's plain step is then a round without drafts: one wait, and the first layers of the next step behind the head.
//! It answers as without them.
//!
//! The order of the link calls, alike on both ranks. `E`: a table's rows (gather), `S`: a layer's two sums, `H`: the head (gather).
//!   off:  E1 S0 S1 .. H | wait, wait | E1 S0 ..
//!   on:   EN SN .. H S0' E1' S1' .. | wait | SN ..   (': the next step's first N layers; E1' is a late row, late_rows.zig)
//! Early work is asked for by what both ranks hold alike (the plan, the gathered picks), and it is submitted whether or not
//! the next call takes it, so an end, a cancellation or a second request leaves no collective half met.

const std = @import("std");
const kit = @import("mlx_serve");
const inside = @import("inside.zig");

/// The most layers of the next plain step that are begun ahead (`Dsv41Model.ahead`).
pub const most_ahead = 4;
/// For tests: a link that runs a call when the graph is built. The late row must then be given before it is asked for.
pub var eager_link = false;
/// For tests: the host waits for the begun layers before it looks at the pick, as MLX may make it.
pub var host_waits = false;

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown: u8 = 255;

/// Whether the server this library is built for asks the drafter for plain steps (`plain_rounds`). Without that they come as
/// forwards, which begin nothing, whatever is set.
pub const hooked = @hasField(kit.abi.plugin.NativeDrafter, "plain_rounds");

var setting = false;

/// Anything but 0 and 1 is refused at load: `error.Dsv41TpStart`.
pub fn parse(text: ?[]const u8, with_hook: bool) !bool {
    const v = if (text) |t| std.fmt.parseInt(u1, t, 10) catch return error.Dsv41TpStart else 1;
    return v == 1 and with_hook;
}

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() !bool {
    const v = std.c.getenv("DSV41TP_START");
    setting = try parse(if (v) |p| std.mem.span(p) else null, hooked);
    return setting;
}

pub fn on() bool {
    return setting;
}

/// What one request's plain steps did with the work submitted early. One that was begun and not taken was thrown away.
pub const Tally = struct {
    pub const Count = struct { ran: u32 = 0, begun: u32 = 0, taken: u32 = 0 };
    step: Count = .{},
    /// The layers all of them began.
    layers: u32 = 0,
    /// Steps that ran twice, for want of a late row.
    again: u32 = 0,
    crossed: inside.Count = .{},

    /// The request's lines at its end, with the setting on.
    pub fn end(t: *const Tally, slot: u32) void {
        const s = t.step;
        if (!setting or s.ran == 0) return;
        kit.log.debug("[start] slot={d} steps={d} begun={d} taken={d} thrown={d} layers={d} again={d}\n", .{ slot, s.ran, s.begun, s.taken, s.begun - s.taken, t.layers, t.again });
        t.crossed.end(s.ran);
    }
};

/// For tests.
pub fn set(to: bool) void {
    setting = to;
}

test "dsv41_tp start: on unless set to 0, anything but 0 and 1 refused" {
    const t = std.testing;
    try t.expect(try parse(null, true));
    try t.expect(try parse("1", true));
    try t.expect(!try parse("0", true));
    for ([_][]const u8{ "", "2", "15", "-1", "on", "300" }) |x| for ([_]bool{ true, false }) |h| try t.expectError(error.Dsv41TpStart, parse(x, h));
}

test "dsv41_tp start: on a server without the hook no plain step begins early, whatever is set" {
    const t = std.testing;
    for ([_]?[]const u8{ null, "1", "0" }) |x| try t.expect(!try parse(x, false));
}
