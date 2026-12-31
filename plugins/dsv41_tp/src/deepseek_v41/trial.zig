//! Measurement build only. A fresh request beginning [id, 90817, 7321, rounds,
//! salt or longest, n, n masks] installs a schedule on both ranks. A hosted
//! round is part of the read and cannot change its settings.
//! Rounds over 1,000 (1010: blocks of 10) count a lone writer's rounds too.
const std = @import("std");
const log = @import("mlx_serve").log;

pub const Form = enum(u4) {
    base = 0, // Required marker in every trial mask.
    /// Each span's attention sum of a pass that runs whole on both Macs goes on the link as soon as the span is built (`dsv41.sendsSpanSums`).
    span_sums = 1,
    expert_owner = 4,
    long_span = 5,
    /// A prompt's first chunk whose Engram rows the page cache lacks runs whole all the same (`dsv41.firstWhole`): prices the lead.
    no_lead = 7,
    /// A chunk no chunk ended in front of, a later request's first, takes the int8 index scorer uncounted (`idx8.takes`).
    kept_int8 = 8,
    dummy = 15,
};

pub fn bit(form: Form) u16 {
    return @as(u16, 1) << @backingInt(form);
}

const valid = blk: {
    var v: u16 = 0;
    for (std.enums.values(Form)) |f| v |= bit(f);
    break :blk v;
};

pub const magic = [2]u32{ 90817, 7321 };
const head = 6;
const most_masks = 512;
/// Added to a control's rounds a block: a lone writer's rounds count as well.
const with_lone = 1000;

const Schedule = struct {
    masks: [most_masks]u16 = undefined,
    len: usize = 0,
    rounds_per_block: u32 = 1,
    /// Whether one writer's rounds turn the blocks too.
    lone: bool = false,
    fifth: u32 = 0,
    rounds: u32 = 0,
    prompts: u32 = 0,
    controls: u32 = 0,
    now: u16 = 0,
    key: u64 = 0,

    /// Check every mask before replacing the old schedule, including future blocks.
    fn control(s: *Schedule, ids: []const u32) bool {
        if (ids.len < head or !std.mem.eql(u32, ids[1..3], &magic)) return false;
        const n = ids[5];
        const good = n > 0 and n <= most_masks and ids.len >= head + n and for (ids[head..][0..n]) |v| {
            if (v & ~@as(u32, valid) != 0 or v & bit(.base) == 0) break false;
        } else true;
        if (!good) {
            log.warn("[trial] invalid control, every mask must set bit 0 and use only 0x{x}\n", .{valid});
            return false;
        }
        s.* = .{
            .len = n,
            .rounds_per_block = if (ids[3] > with_lone) ids[3] - with_lone else ids[3],
            .lone = ids[3] > with_lone,
            .fifth = ids[4],
            .controls = s.controls +% 1,
            .key = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids[3..][0 .. n + 3])),
            .now = @intCast(ids[head]),
        };
        for (s.masks[0..n], ids[head..][0..n]) |*to, v| to.* = @intCast(v);
        return true;
    }
};

// One inference thread per rank. A new load always drops the previous schedule.
var listening = false;
var st: Schedule = .{};

pub fn read() u2 {
    return begin(if (std.c.getenv("MLXTP_TRIAL")) |v| std.mem.span(v) else null);
}

pub fn begin(value: ?[]const u8) u2 {
    st = .{};
    observed = .{};
    listening = false;
    const v = value orelse return 0;
    if (!std.mem.eql(u8, v, "1")) return 3;
    listening = true;
    return 1;
}

pub fn listens() bool {
    return listening;
}

/// Until the first control, ordinary settings still apply.
pub fn enabled(form: Form, setting: bool) bool {
    return if (st.len == 0) setting else st.now & bit(form) != 0;
}

pub fn mask() u16 {
    return st.now;
}

pub fn block() u32 {
    return if (st.rounds_per_block == 0) st.prompts -| 1 else (st.rounds -| 1) / st.rounds_per_block;
}

pub fn salt() u64 {
    return if (st.rounds_per_block == 0) 0 else st.fifth;
}

pub fn keeps(n: usize) bool {
    return st.rounds_per_block != 0 or n <= st.fifth;
}

pub const Words = [8]i32;

/// Agree before installing even the first mask. Include the step's position,
/// ids and schedule so a missed prompt cannot hide behind repeated masks.
pub fn begins(ids: []const u32, pos: u32, comptime compare: fn (Words) anyerror!void) !void {
    if (!listening or (pos != 0 and ids.len < 2)) return;
    var next = st;
    const control = pos == 0 and next.control(ids);
    if (!control and ids.len > 1 and next.rounds_per_block == 0) {
        next.now = next.masks[next.prompts % next.len];
        next.prompts +%= 1;
    }
    const h = std.hash.Wyhash.hash(next.key, std.mem.sliceAsBytes(ids));
    try compare(.{
        next.now,      @bitCast(next.controls), @bitCast(next.prompts),           @bitCast(next.rounds),
        @bitCast(pos), @intCast(ids.len),       @bitCast(@as(u32, @truncate(h))), @bitCast(@as(u32, @truncate(h >> 32))),
    });
    st = next;
    observed = .{ .rows = ids.len };
    if (control) log.info("[trial] control {d}: {d} masks from 0x{x}, {d} rounds a block, salt or longest {d}\n", .{
        st.controls, st.len, st.now, st.rounds_per_block, st.fifth,
    });
}

/// Called only for a standalone round. Reads between blocks use the last round's mask.
pub fn round(n: usize) void {
    if (!listening) return;
    observed = .{};
    if (st.len == 0 or st.rounds_per_block == 0 or n < @as(usize, if (st.lone) 1 else 2)) return;
    st.now = st.masks[st.rounds / st.rounds_per_block % st.len];
    st.rounds +%= 1;
}

/// Actual launches only. A hosted round contributes to the same prompt.
pub const Observation = struct {
    rows: usize = 0,
    took: u16 = 0,
    rode: usize = 0,
    lead: usize = 0,
    waited: [2]i64 = .{ 0, 0 },
};

pub var observed: Observation = .{};

pub fn note(comptime form: Form) void {
    if (form == .base or form == .dummy) @compileError("the marker and dummy have no launch");
    if (listening) observed.took |= st.now & bit(form);
}

pub fn finish() void {
    if (listening) observed = .{};
}

fn agreed(_: Words) anyerror!void {}

test "dsv41_tp trial: only a control over 1,000 lets a lone writer's rounds turn the blocks" {
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    const a = bit(.base) | bit(.dummy);
    const b = bit(.base);
    try begins(&.{ 1, magic[0], magic[1], 10, 7, 2, a, b }, 0, agreed);
    for (0..25) |_| round(1);
    try t.expectEqual(0, block());
    try t.expectEqual(a, mask());
    // The same rounds under 1010: ten a block, as a group's.
    for ([_]usize{ 1, 28 }) |writers| {
        try begins(&.{ 1, magic[0], magic[1], 1010, 7, 2, a, b }, 0, agreed);
        try t.expectEqual(7, salt());
        for (0..40) |i| {
            round(writers);
            try t.expectEqual(i / 10, block());
            try t.expectEqual(if (i / 10 % 2 == 0) a else b, mask());
        }
    }
    // 1,000 itself is a block's length.
    try begins(&.{ 1, magic[0], magic[1], 1000, 7, 2, a, b }, 0, agreed);
    for (0..5) |_| round(1);
    try t.expectEqual(0, st.rounds);
    try t.expectEqual(1000, st.rounds_per_block);
}

test "dsv41_tp trial span sums: off by default, only bit 1, only from two spans on" {
    const asks = @import("deepseek_v41.zig").sendsSpanSums;
    const t = std.testing;
    defer _ = begin(null);
    _ = begin(null);
    for (0..5) |spans| try t.expect(!asks(spans));
    _ = begin("1");
    for (0..5) |spans| try t.expect(!asks(spans));
    for ([_]u16{ bit(.dummy), bit(.span_sums) }) |on| {
        try begins(&.{ 1, magic[0], magic[1], 1, 0, 1, bit(.base) | on }, 0, agreed);
        for (0..5) |spans| {
            observed.took = 0;
            const want = on == bit(.span_sums) and spans >= 2;
            try t.expectEqual(want, asks(spans));
            try t.expectEqual(if (want) bit(.span_sums) else 0, observed.took);
        }
    }
}
