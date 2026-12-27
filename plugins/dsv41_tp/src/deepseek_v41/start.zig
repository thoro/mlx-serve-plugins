//! Work submitted before the host has read what a step or a draft round picked, by `DSV41TP_START` (a sum of the parts below,
//! 0 unless set; both Macs must have the same). `plain` and `drafter` answer as without them, `layer` rounds like a wider round.
//!
//! The order of the link calls, alike on both ranks. `E`: a table's rows (gather), `S`: a layer's two sums, `H`: the head
//! (gather), `D`: the drafter's sums and gathers.
//!   plain step, off:       E1 S0 S1 .. H | wait, wait | E1 S0 ..
//!   plain step, `plain`:   E1 S1 .. H S0' | wait | E1 S1 .. H S0'     (S0': layer 0 of the next step)
//!   round, off:            S0 E1 S1 .. H | wait | D | wait | S0 E1 ..
//!   round, `drafter`:      S0 E1 S1 .. H D | wait, wait | S0 E1 ..
//!   round, `layer`:        E1 S1 .. H D S0' | wait | E1 S1 ..
//! Early work is asked for by what both ranks hold alike (the plan, the gathered picks), and it is submitted whether or not
//! the next call takes it, so an end, a cancellation or a second request leaves no collective half met.

const std = @import("std");
const kit = @import("mlx_serve");

/// A lone request's plain step is a round without drafts: one wait, and layer 0 of the next step behind the head.
pub const plain: u8 = 1;
/// The drafter starts from the accept count on the GPU.
pub const drafter: u8 = 2;
/// Layer 0 of the next round runs on the free token and every draft before the host has cut them. Its rows then share
/// kernels of the full width: rounding.
pub const layer: u8 = 4;
/// A test: plain steps draft too, nothing uses the drafts, and a log line tells how many were right.
pub const shadow: u8 = 8;

/// What the ranks compare for a setting that is no such sum.
pub const unknown: u8 = 255;

const every: u8 = plain | drafter | layer | shadow;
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

/// What one request's steps and rounds did with the work submitted early. One that was begun and not taken was thrown away.
pub const Tally = struct {
    pub const Count = struct { ran: u32 = 0, begun: u32 = 0, taken: u32 = 0 };
    /// Plain steps that waited once, and their layer 0.
    step: Count = .{},
    /// Draft rounds, and their layer 0.
    round: Count = .{},
    /// Rounds that started the next drafts behind their trunk.
    drafts: u32 = 0,

    /// The request's line at its end, with the setting on.
    pub fn end(t: *const Tally, slot: u32) void {
        if ((setting orelse 0) == 0 or t.step.ran + t.round.ran == 0) return;
        const s, const r = .{ t.step, t.round };
        kit.log.info("[start] slot={d} steps={d} begun={d} taken={d} thrown={d} rounds={d} begun={d} taken={d} thrown={d} drafts={d}\n", .{ slot, s.ran, s.begun, s.taken, s.begun - s.taken, r.ran, r.begun, r.taken, r.begun - r.taken, t.drafts });
    }
};

/// For tests.
pub fn set(parts: u8) void {
    setting = parts;
}

test "dsv41_tp start: a sum of the parts, off unless set, anything else refused" {
    const t = std.testing;
    try t.expectEqual(0, try parse(null));
    try t.expectEqual(plain | layer, try parse("5"));
    try t.expectEqual(every, try parse("15"));
    for ([_][]const u8{ "", "16", "-1", "on", "300" }) |x| try t.expectError(error.Dsv41TpStart, parse(x));
}
