//! What one user's draft round hands the GPU before the host has read the round before. `DSV41TP_GAP`, 1 unless set, 0 for none; both Macs must
//! have the same. Both ranks choose by what both hold alike, so their link calls stay in one order.
//!   off:    trunk | wait | drafter | wait | layer 0, layer 1 ..
//!   freed:  trunk, drafter | wait | layer 0, layer 1 ..        the GPU counts the drafts that stay
//!   begun:  trunk | wait | drafter, layer 0 | layer 1 ..       the round's rows are chosen while layer 0 runs

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("narrow.zig");

pub const Parts = packed struct(u8) {
    /// The next drafts go out behind the trunk, from the accept count on the GPU (`dspark.freeAfter`). Same words.
    freed: bool = false,
    /// Layer 0 of the next round goes out behind the drafter, for the token and every draft. A round of fewer rows then has layer 0 in the
    /// rounding of the full width.
    begun: bool = false,
    /// The drafter's five rows run on the joined projections and output that several requests' drafts take. The drafts may be others, the reply's
    /// words are not. A pack without those formats keeps the drafter's own launches.
    joined: bool = false,
    _: u5 = 0,
};

/// What runs with the setting on.
pub const shipped: Parts = .{ .freed = true, .begun = true, .joined = true };

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var parts: Parts = .{};
/// This load's. Rounds come from one thread.
var all: Counts = .{};
var told: Counts = .{};

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_GAP");
    parts = .{};
    all = .{};
    told = .{};
    const is_on = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    if (is_on) parts = shipped;
    return @intFromBool(is_on);
}

pub fn on() Parts {
    return parts;
}

/// For tests: these from here on, the counts from 0.
pub fn set(to: Parts) void {
    parts = to;
    all = .{};
    told = .{};
}

/// Work submitted early. All that was begun is taken or thrown.
pub const Early = struct {
    /// Rounds behind which it could go out.
    could: u32 = 0,
    begun: u32 = 0,
    taken: u32 = 0,
    /// Taken with fewer rows than it had, by a round or by a plain step.
    cut: u32 = 0,
    plain: u32 = 0,
    thrown: u32 = 0,
    /// The GPU's token or place was not the host's. Never.
    wrong: u32 = 0,

    pub fn whole(e: Early) bool {
        return e.taken + e.thrown == e.begun and e.wrong == 0;
    }
};

pub const Counts = struct {
    drafts: Early = .{},
    layer: Early = .{},
    /// A lone request's drafter layers on the joined launches.
    joined: u32 = 0,
};

pub fn counts() *Counts {
    return &all;
}

fn less(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    var out = a;
    inline for (@typeInfo(@TypeOf(a)).@"struct".field_names) |f| @field(out, f) = if (@TypeOf(@field(a, f)) == u32) @field(a, f) - @field(b, f) else less(@field(a, f), @field(b, f));
    return out;
}

/// A request ended, or with null the load. What requests beside each other did stands in the line of the first to end.
pub fn end(slot: ?u32) void {
    const c = if (slot == null) all else less(all, told);
    told = all;
    if (c.drafts.begun + c.layer.begun + c.joined == 0) return;
    const d = &c.drafts;
    const l = &c.layer;
    const line = "[gap] {s} {d}: drafts could {d} begun {d} taken {d} thrown {d} wrong {d}, layer 0 could {d} begun {d} taken {d} cut {d} plain {d} thrown {d}, joined {d}\n";
    const args = .{ if (slot == null) "load" else "slot", slot orelse 0, d.could, d.begun, d.taken, d.thrown, d.wrong, l.could, l.begun, l.taken, l.cut, l.plain, l.thrown, c.joined };
    if (slot == null) log.info(line, args) else log.debug(line, args);
}

test "dsv41_tp gaps: a count lost, taken twice or not the host's shows, and a request's line holds its own" {
    const t = std.testing;
    defer set(.{});
    const good: Early = .{ .could = 6, .begun = 5, .taken = 4, .cut = 2, .plain = 1, .thrown = 1 };
    try t.expect(good.whole());
    inline for (.{ "begun", "taken", "thrown", "wrong" }) |f| {
        var bad = good;
        @field(bad, f) += 1;
        try t.expect(!bad.whole());
    }
    set(shipped);
    all = .{ .drafts = good, .layer = good };
    end(4);
    all.layer.taken += 3;
    try t.expectEqual(Counts{ .layer = .{ .taken = 3 } }, less(all, told));
}
