//! Measurement build only. A fresh request beginning [id, 90817, 7321, rounds,
//! salt or longest, n, n masks] installs a schedule on both ranks. A hosted
//! round is part of the read and cannot change its settings.
//! Rounds over 1,000 (1010: blocks of 10) count a lone writer's rounds too.
const std = @import("std");
const log = @import("mlx_serve").log;

pub const Form = enum(u4) {
    base = 0, // Required marker in every trial mask.
    table_rows = 2, // Check a held table's pages before copying each prompt row.
    piece_bf = 3, // Full and ragged unjoined output A spans.
    replay_turn = 4, // Upper replay with a separate rotary tail.
    joined_bf = 6, // The kept output B weight on a joined pair of spans.
    wide_parts = 7, // Four parts of K for selected wide trunk products.
    route_eight = 8, // Eight parts of the router's dot product.
    mid_streams = 9, // Stream mixes by simdgroup.
    win_two = 10, // Two splits of a window without picks.
    expert_twin = 11, // The twin gate/up without packing its input.
    ahead_up = 12, // Read ahead in the paired expert gather only.
    tall_mid = 13, // Taller tiles for both gathers and the sort.
    route_one = 14, // Mixed-input router on local rows.
    dummy = 15,
};

pub fn bit(form: Form) u16 {
    return @as(u16, 1) << @backingInt(form);
}

/// Last width of the unpacked expert trial, including the range where
/// the baseline is normally a matrix product.
pub const twin_last = 37;

const trunk_forms = bit(.route_eight) | bit(.mid_streams) | bit(.win_two) | bit(.expert_twin);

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
    /// This schedule measures plain and split groups too, including its baseline blocks.
    groups: bool = false,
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
        for (s.masks[0..n], ids[head..][0..n]) |*to, v| {
            to.* = @intCast(v);
            if (to.* & (bit(.wide_parts) | trunk_forms) != 0) s.groups = true;
        }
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

const read_forms = bit(.ahead_up) | bit(.tall_mid) | bit(.joined_bf) | bit(.piece_bf) | bit(.route_one);

// Confine the switches to the two calls of runLayers in a prompt. In particular
// the draft catch-up on either side can reach the same experts and projections.
threadlocal var reading: u16 = 0;

pub fn enterPrompt(rows: usize, replay: ?usize) u16 {
    const saved = reading;
    const forms = if (replay) |n|
        (if (rows >= 384 and n == 128) bit(.replay_turn) else 0)
    else
        read_forms;
    reading = if (rows > 1 and st.rounds_per_block == 0 and st.fifth >= 100_000) st.now & forms else 0;
    return saved;
}

// A hosted round runs its own attention and routing before its rows
// join the prompt's expert call, and its own epilogue afterwards.
pub fn pausePrompt() u16 {
    const saved = reading;
    reading = 0;
    return saved;
}

pub fn leavePrompt(saved: u16) void {
    reading = saved;
}

pub inline fn inPrompt(comptime form: Form) bool {
    return reading & bit(form) != 0;
}

// These kernels also serve drafts, prompt pieces and cuts of a larger
// batch. Only a whole launch in a standalone grouped trunk can take a bit.
const Trunk = struct { rows: usize = 0, forms: u16 = 0, hosted: bool = false };
threadlocal var trunk: Trunk = .{};

pub fn enterTrunk(slots: usize, rows: usize, hosted: bool) Trunk {
    const saved = trunk;
    trunk = if (hosted or saved.hosted)
        .{ .hosted = true }
    else if (slots >= 2)
        .{ .rows = rows, .forms = st.now & trunk_forms }
    else
        .{};
    return saved;
}

pub fn leaveTrunk(saved: Trunk) void {
    trunk = saved;
}

pub inline fn inTrunk(comptime form: Form, rows: usize) bool {
    if (trunk.forms & bit(form) == 0 or rows != trunk.rows) return false;
    return switch (form) {
        .route_eight => (rows >= 56 and rows <= 95) or (rows >= 129 and rows <= 384),
        .mid_streams => (rows >= 37 and rows <= 40) or (rows >= 45 and rows <= 48),
        .win_two => rows >= 27 and rows <= 32,
        .expert_twin => rows >= 32 and rows <= twin_last,
        else => @compileError("not a grouped trunk trial"),
    };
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
    return st.rounds_per_block != 0 or st.fifth >= 100_000 or n <= st.fifth;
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

/// Calls outside stepRounds have no round-gaps line. Count one group per
/// host call, even if the batch runs in pieces or retries its table read.
pub fn otherGroup(slots: usize, hosted: bool) bool {
    if (!st.groups or hosted or trunk.hosted or slots < 2) return false;
    round(slots);
    return true;
}

pub fn reportGroup(rank: u32, kind: []const u8, slots: usize) void {
    log.info("[trial] group: rank={d} kind={s} slots={d} mask=0x{x} block={d} took=0x{x}\n", .{ rank, kind, slots, mask(), block(), observed.took });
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

/// A guest can sample its own mask and counters. Resume the outer prompt with its original
/// mask and cache salt, counting ordinary guest prompts for the next turn of the schedule.
pub const Saved = struct {
    const back = @import("table_back.zig");
    schedule: Schedule,
    obs: Observation,
    reads: [2]back.Reads,

    pub fn take() Saved {
        return .{ .schedule = st, .obs = observed, .reads = .{ back.taken(0), back.taken(1) } };
    }

    pub fn restore(s: *const Saved) void {
        const prompts = if (st.controls == s.schedule.controls) st.prompts else s.schedule.prompts;
        st = s.schedule;
        st.prompts = prompts;
        observed = s.obs;
        for (s.reads, 0..) |r, i| back.count(i, r.ns, r.held, r.filed);
    }
};

pub fn finish() void {
    if (listening) observed = .{};
}

fn agreed(_: Words) anyerror!void {}

pub fn testControl(forms: u16) !void {
    if (!@import("builtin").is_test) @compileError("for tests only");
    _ = begin("1");
    try begins(&.{ 1, magic[0], magic[1], 1010, 0, 1, bit(.base) | forms }, 0, agreed);
    try std.testing.expectEqual(bit(.base) | forms, mask());
}

pub fn testPrompt(mask_: u16) !void {
    if (!@import("builtin").is_test) @compileError("for tests only");
    _ = begin("1");
    try begins(&.{ 1, magic[0], magic[1], 0, 100_000, 1, mask_ }, 0, agreed);
    try begins(&.{ 7, 8 }, 97, agreed);
    try std.testing.expectEqual(mask_, mask());
}

test "dsv41_tp trial: prompt controls isolate the main pass and the 128-row upper replay" {
    const t = std.testing;
    defer _ = begin(null);
    try t.expectEqual(28761, read_forms | bit(.replay_turn) | bit(.base));
    for ([_]u16{ 1, 5, 9, 17, 25, 65, 4097, 8193, 16385, 28761, 0x8f85, 0xffdd }) |control| {
        try testPrompt(control);
        try t.expectEqual(control & (trunk_forms | bit(.wide_parts)) != 0, st.groups);
        try t.expectEqual(0, reading);
        const outer = enterPrompt(3000, null);
        defer leavePrompt(outer);
        try t.expectEqual(control & read_forms, reading);
        for ([_]usize{ 383, 384, 385 }) |rows| for ([_]usize{ 127, 128, 129 }) |tail| {
            const saved = enterPrompt(rows, tail);
            defer leavePrompt(saved);
            try t.expectEqual(rows >= 384 and tail == 128 and control & 16 != 0, inPrompt(.replay_turn));
            try t.expectEqual(0, reading & read_forms);
        };
        try t.expectEqual(control & read_forms, reading);
        try t.expectEqual(0, observed.took);
    }
    try testControl(28761);
    const saved = enterPrompt(3000, null);
    defer leavePrompt(saved);
    try t.expectEqual(0, reading);
}

test "dsv41_tp trial: four independent limits, whole grouped trunks only" {
    const t = std.testing;
    defer _ = begin(null);
    try t.expectEqual(0xffdd, valid);
    for ([_]u16{ 0, 1, 257, 513, 1025, 2049, 3841, 0x8001, 0x8f85 }) |control| {
        if (control == 0) {
            _ = begin(null);
        } else try testControl(control);
        for ([_]usize{ 1, 2, 4, 8, 28, 32 }) |writers| {
            round(writers);
            for (1..386) |r| {
                const expected: u16 = if (writers == 1) 0 else control &
                    ((if ((r >= 56 and r <= 95) or (r >= 129 and r <= 384)) @as(u16, 256) else 0) |
                        (if ((r >= 37 and r <= 40) or (r >= 45 and r <= 48)) @as(u16, 512) else 0) |
                        (if (r >= 27 and r <= 32) @as(u16, 1024) else 0) |
                        (if (r >= 32 and r <= 37) @as(u16, 2048) else 0));
                const saved = enterTrunk(writers, r, false);
                defer leaveTrunk(saved);
                inline for (.{ Form.route_eight, Form.mid_streams, Form.win_two, Form.expert_twin }) |form| {
                    try t.expectEqual(expected & bit(form) != 0, inTrunk(form, r));
                    try t.expect(!inTrunk(form, r - 1));
                    const group = enterTrunk(writers, r, true);
                    try t.expect(!inTrunk(form, r));
                    const nested = enterTrunk(writers, r, false);
                    try t.expect(!inTrunk(form, r));
                    try t.expect(!otherGroup(writers, false));
                    leaveTrunk(nested);
                    leaveTrunk(group);
                    try t.expectEqual(expected & bit(form) != 0, inTrunk(form, r));
                }
            }
            try t.expectEqual(0, trunk.forms);
            try t.expectEqual(0, observed.took);
        }
    }
}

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

test "dsv41_tp trial: 100,000 or more keeps chats longer than any length token" {
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    for ([_]u32{ 0, 60, 99_999, 100_000, 129_279 }) |limit| {
        try begins(&.{ 1, magic[0], magic[1], 0, limit, 1, 1 }, 0, agreed);
        try t.expect(keeps(limit));
        try t.expectEqual(limit >= 100_000, keeps(limit + 1));
        try t.expectEqual(limit >= 100_000, keeps(250_000));
        try t.expectEqual(0, salt());
    }
    // With rounds per block, even a small fifth word is a salt.
    try begins(&.{ 1, magic[0], magic[1], 10, 60, 1, 1 }, 0, agreed);
    try t.expect(keeps(250_000));
    try t.expectEqual(60, salt());
}

test "dsv41_tp trial: table rows needs bit 2 and a launch" {
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    try t.expect(!enabled(.table_rows, false));
    try begins(&.{ 1, magic[0], magic[1], 0, 0, 2, 5, 1 }, 0, agreed);
    const ids = [_]u32{ 21, 22 };
    for ([_]u16{ 5, 1 }) |want| {
        try begins(&ids, 0, agreed);
        try t.expectEqual(want, mask());
        try t.expectEqual(want == 5, enabled(.table_rows, false));
        try t.expectEqual(0, observed.took);
        note(.table_rows);
        try t.expectEqual(want & 4, observed.took);
    }
}

test "dsv41_tp trial: plain and split groups count the baseline too, only under a grouped schedule" {
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    try t.expect(!otherGroup(8, false));
    try begins(&.{ 1, magic[0], magic[1], 1, 0, 2, 1, 0x8001 }, 0, agreed);
    try t.expect(!otherGroup(8, false));
    inline for (.{ Form.wide_parts, Form.route_eight, Form.mid_streams, Form.win_two, Form.expert_twin }) |form| {
        try begins(&.{ 1, magic[0], magic[1], 1010, 0, 2, 1, 1 | bit(form) }, 0, agreed);
        for (0..21) |i| {
            try t.expect(!otherGroup(1, false));
            try t.expect(!otherGroup(8, true));
            try t.expect(otherGroup(if (i % 2 == 0) 8 else 16, false));
            try t.expectEqual(i / 10, block());
            try t.expectEqual(0, observed.took);
            note(form);
            try t.expectEqual(if (i / 10 == 1) bit(form) else 0, observed.took);
        }
    }
}

test "dsv41_tp admission between passes: the outer prompt resumes its mask and table reads" {
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    try begins(&.{ 1, magic[0], magic[1], 0, 2048, 2, 1, 5 }, 0, agreed);
    try begins(&.{ 1, 2, 3 }, 0, agreed);
    _ = Saved.back.taken(0);
    Saved.back.count(0, 14, 2, 5);
    const outer = Saved.take();
    try begins(&.{ 7, 8 }, 0, agreed);
    try t.expectEqual(5, mask());
    finish();
    outer.restore();
    try t.expectEqual(3, observed.rows);
    try t.expectEqual(1, mask());
    try t.expectEqual(14, Saved.back.taken(0).ns);
    try begins(&.{ 5, 6 }, 0, agreed);
    try t.expectEqual(1, mask());
}
