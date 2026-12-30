//! Measurement build only. A fresh request beginning [id, 90817, 7321, rounds,
//! salt or longest, n, n masks] installs a schedule on both ranks. A hosted
//! round is part of the read and cannot change its settings.
const std = @import("std");
const log = @import("mlx_serve").log;

pub const Form = enum(u4) {
    index_shared = 0,
    last_rows = 1,
    short_span = 2,
    pack_latent = 3,
    pool_pages = 4,
    draft_out = 5,
    ride_half = 6,
    early_inputs = 7,
    prompt_nax = 8,
    ride_wide = 9,
    draft_layers = 10,
    ride_short = 11,
    ride_mix = 12,
    ride_ahead = 13,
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

const Schedule = struct {
    masks: [most_masks]u16 = undefined,
    len: usize = 0,
    rounds_per_block: u32 = 1,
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
            .rounds_per_block = ids[3],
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
    if (st.len == 0 or st.rounds_per_block == 0 or n < 2) return;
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
