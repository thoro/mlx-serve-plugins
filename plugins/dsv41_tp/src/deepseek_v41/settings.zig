//! The plugin's switches (`DSV41TP_*`, README.md). `DSV41TP_SPEED=all` turns on every one below at the value it was
//! measured with; a switch set on its own keeps its own value (`0` turns it off). `DSV41TP_EXPERT_VOTE` is left out: it
//! runs fewer experts, so it stays a choice of its own.
const std = @import("std");

const all = [_][2][:0]const u8{
    .{ "DSV41TP_ATTN_SPLITS", "2" },
    .{ "DSV41TP_DRAFT_AHEAD", "1" },
    .{ "DSV41TP_DRAFT_EXPERTS", "1" },
    .{ "DSV41TP_ENGRAM_WIDE", "1" },
    .{ "DSV41TP_GROUP_SLOTS", "32" },
    .{ "DSV41TP_INT8_HEAD", "1" },
    .{ "DSV41TP_MARKOV_SHARD", "1" },
    .{ "DSV41TP_MOE_ACT_ROWS", "1" },
    .{ "DSV41TP_MOE_NAX", "1" },
    .{ "DSV41TP_MOE_PACK", "1" },
    .{ "DSV41TP_OVERLAP_ENGRAM", "2" },
    .{ "DSV41TP_ROUND_ROWS", "128" },
    .{ "DSV41TP_SAMPLED", "1" },
    .{ "DSV41TP_SPLIT_MERGE", "1" },
    .{ "DSV41TP_WIDE_HC", "1" },
    .{ "DSV41TP_WIDE_PROJ", "1" },
};

/// The value of switch `name`: its own, else what `DSV41TP_SPEED=all` gives it.
pub fn value(comptime name: [:0]const u8) ?[]const u8 {
    const own = if (std.c.getenv(name)) |v| std.mem.span(v) else null;
    const speed = if (std.c.getenv("DSV41TP_SPEED")) |v| std.mem.span(v) else null;
    return pick(name, own, speed);
}

pub fn on(comptime name: [:0]const u8) bool {
    return std.mem.eql(u8, value(name) orelse return false, "1");
}

fn pick(comptime name: []const u8, own: ?[]const u8, speed: ?[]const u8) ?[]const u8 {
    if (own != null) return own;
    const given: ?[]const u8 = comptime for (all) |s| {
        if (std.mem.eql(u8, s[0], name)) break s[1];
    } else null;
    return if (std.mem.eql(u8, speed orelse "", "all")) given else null;
}

test "settings: SPEED=all gives every switch its measured value, a switch's own value wins, and the vote stays off" {
    const t = std.testing;
    try t.expectEqualStrings("128", pick("DSV41TP_ROUND_ROWS", null, "all").?);
    try t.expectEqualStrings("80", pick("DSV41TP_ROUND_ROWS", "80", "all").?);
    try t.expectEqualStrings("0", pick("DSV41TP_INT8_HEAD", "0", "all").?);
    for ([_]?[]const u8{ null, "1", "0", "prefix", "ALL" }) |speed| try t.expectEqual(null, pick("DSV41TP_MOE_NAX", null, speed));
    try t.expectEqual(null, pick("DSV41TP_EXPERT_VOTE", null, "all"));
    try t.expectEqual(null, pick("DSV41TP_DRAFT_BLOCK", null, "all"));
}
