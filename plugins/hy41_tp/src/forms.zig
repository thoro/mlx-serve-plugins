//! What a pass does otherwise than the plainest way, each a form of its own. All are on; `NAME=0` in the server's environment switches one off. Both
//! ranks run what both have on: some change the order of the link's calls or a call's size, and the ranks must round alike.

const std = @import("std");
const kit = @import("mlx_serve");

pub const Form = enum(u4) {
    /// A draft round's start and layer 0 go to the GPU behind its drafts, before the host reads them (`gap.zig`).
    start = 11,
    /// The next round's drafts go to the GPU behind the trunk's picks, before the host reads those (`gap.zig`).
    behind = 12,

    pub fn variable(f: Form) [:0]const u8 {
        return switch (f) {
            .start => "HY41TP_ROUND_START",
            .behind => "HY41TP_DRAFT_BEHIND",
        };
    }
};

pub const Mask = u16;

pub fn mask(comptime forms: []const Form) Mask {
    comptime var out: Mask = 0;
    inline for (forms) |f| out |= 1 << @intFromEnum(f);
    return out;
}

pub const every: Mask = mask(std.enums.values(Form));

var active: Mask = every;

pub fn on(f: Form) bool {
    return active >> @intFromEnum(f) & 1 != 0;
}

/// For tests: these alone. The next load sets them anew.
pub fn set(to: Mask) void {
    active = to;
}

/// `text` is a variable's value: unset or `1` is on, anything else off.
fn parse(text: ?[]const u8) bool {
    return if (text) |x| std.mem.eql(u8, x, "1") else true;
}

/// This rank's forms as the environment has them.
pub fn wanted() Mask {
    var out: Mask = 0;
    for (std.enums.values(Form)) |f| {
        if (parse(if (std.c.getenv(f.variable())) |v| std.mem.span(v) else null)) out |= @as(Mask, 1) << @intFromEnum(f);
    }
    return out;
}

/// A load begins with this rank's own.
pub fn load() void {
    active = wanted();
    for (std.enums.values(Form)) |f| if (!on(f)) kit.log.info("hy41_tp: {s} switches it off\n", .{f.variable()});
}

pub fn own() Mask {
    return active;
}

/// It goes on with what the other ranks have on too.
pub fn agree(others: Mask) void {
    for (std.enums.values(Form)) |f| {
        if (on(f) and others >> @intFromEnum(f) & 1 == 0) kit.log.warn("hy41_tp: {s} switches it off on the other Mac, so on both\n", .{f.variable()});
    }
    active &= others;
}

test "hy41_tp forms: each has a variable of its own and is on unless that is set to anything but 1" {
    const t = std.testing;
    for (std.enums.values(Form), 0..) |f, i| for (std.enums.values(Form)[0..i]) |other| try t.expect(!std.mem.eql(u8, f.variable(), other.variable()));
    for ([_]?[]const u8{ null, "1" }) |x| try t.expect(parse(x));
    for ([_][]const u8{ "0", "", "2", "on" }) |x| try t.expect(!parse(x));
}

test "hy41_tp forms: two ranks run what both have on" {
    defer set(every);
    agree(every & ~mask(&.{.start}));
    try std.testing.expect(!on(.start) and on(.behind));
    set(every & ~mask(&.{.behind}));
    agree(every);
    try std.testing.expect(on(.start) and !on(.behind));
}
