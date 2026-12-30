//! Measurement build only. A fresh request beginning [id, 90817, 7321, rounds,
//! salt or longest, n, n masks] installs a schedule on both ranks. A hosted
//! round is part of the read and cannot change its settings.
//! Rounds over 1,000 (1010: blocks of 10) count a lone writer's rounds too.
const std = @import("std");
const log = @import("mlx_serve").log;

pub const Form = enum(u4) {
    index_shared = 0,
    last_rows = 1,
    short_span = 2,
    /// The drafter's experts of up to four writers through `moe_fp4.fused`, and one writer's `wo_a` from its codes in blocks (`wo_a.Few`).
    lone_round = 3,
    /// Lost parts of the first Engram table read back into the page cache (table_back.zig).
    table_back = 4,
    /// The routed scales of a call of 2 to 32 rows from their 4-bit copy.
    few_nib = 5,
    /// Each routed expert's down read once at 2 to 4 rows.
    down_once = 6,
    eight_parts = 7,
    prompt_nax = 8,
    ride_wide = 9,
    draft_layers = 10,
    ride_short = 11,
    code_pairs = 12,
    tiles_96 = 13,
    full_window = 14,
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
            if (v & ~@as(u32, valid) != 0 or v & bit(.index_shared) == 0) break false;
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

/// Whether the environment asks for a trial, for the bill, which is made before `read`.
pub fn asked() bool {
    return if (std.c.getenv("MLXTP_TRIAL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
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
    if (form == .dummy) @compileError("dummy has no launch");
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
    const a = bit(.index_shared) | bit(.dummy);
    const b = bit(.index_shared);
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

/// One lever's bit: nothing without a trial or a control, and then only where the mask has it.
fn turnsAlone(comptime form: Form, comptime asks: fn () bool) !void {
    const t = std.testing;
    defer _ = begin(null);
    _ = begin(null);
    try t.expect(!asks());
    _ = begin("1");
    try t.expect(!asks());
    const base = bit(.index_shared);
    try begins(&.{ 1, magic[0], magic[1], 1001, 0, 3, base | bit(form), base, valid & ~bit(form) }, 0, agreed);
    for (0..6) |i| {
        round(1);
        try t.expectEqual(i % 3 == 0, asks());
        try t.expectEqual(0, observed.took);
        note(form);
        try t.expectEqual(if (i % 3 == 0) bit(form) else 0, observed.took);
    }
}

test "dsv41_tp trial lone round: off by default, only bit 3, stages of up to four writers and 32 rows, wo_a from 2 to 8 rows" {
    const asks = @import("dspark.zig").fusedStage;
    const out = @import("decode/wo_a.zig").servesFew;
    try turnsAlone(.lone_round, struct {
        fn one() bool {
            return asks(1, 5);
        }
    }.one);
    try turnsAlone(.lone_round, struct {
        fn four() bool {
            return out(4);
        }
    }.four);
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    try begins(&.{ 1, magic[0], magic[1], 1001, 0, 1, bit(.index_shared) | bit(.lone_round) }, 0, agreed);
    for (1..5) |writers| try t.expect(asks(writers, 5 * writers));
    try t.expect(asks(4, 32) and !asks(5, 25) and !asks(4, 33) and !asks(1, 0) and !asks(0, 5));
    for (0..12) |rows| try t.expectEqual(rows >= 2 and rows <= 8, out(rows));
}

test "dsv41_tp trial few nib: off by default, only bit 5, only from 2 to 32 rows" {
    const asks = @import("decode/moe_fp4.zig").nibRows;
    try turnsAlone(.few_nib, struct {
        fn five() bool {
            return asks(5);
        }
    }.five);
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    try begins(&.{ 1, magic[0], magic[1], 1001, 0, 1, bit(.index_shared) | bit(.few_nib) }, 0, agreed);
    for (0..40) |rows| try t.expectEqual(rows >= 2 and rows <= 32, asks(rows));
}

test "dsv41_tp trial down once: off by default, only bit 6, only from 2 to 4 rows" {
    const asks = @import("decode/moe_fp4.zig").downOnceRows;
    try turnsAlone(.down_once, struct {
        fn three() bool {
            return asks(3);
        }
    }.three);
    const t = std.testing;
    defer _ = begin(null);
    _ = begin("1");
    try begins(&.{ 1, magic[0], magic[1], 1001, 0, 1, bit(.index_shared) | bit(.down_once) }, 0, agreed);
    for (0..40) |rows| try t.expectEqual(rows >= 2 and rows <= 4, asks(rows));
}
