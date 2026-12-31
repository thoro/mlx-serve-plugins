//! A generation can have several prompt passes with rounds or control requests between them.
//! Keep just the three reading bits per slot, separately on each rank. No link calls.
const std = @import("std");
const kit = @import("mlx_serve");
const trial = @import("trial.zig");
const Forward = kit.abi.plugin.Forward;

pub const Reads = std.AutoHashMapUnmanaged(u32, Prompt);

pub const Prompt = struct {
    mask: u16,
    end: u64 = 0,
    rows: u32 = 0,
    sort_short: usize = 0,
    kv_wide: usize = 0,
    hc8_short: usize = 0,

    pub fn takes(p: ?*const Prompt, comptime lever: trial.Lever, n: c_int) bool {
        const read = p orelse return false;
        if (read.mask & (@as(u16, 1) << @backingInt(lever)) == 0) return false;
        return switch (lever) {
            .sort_short => n == read.rows and n >= 129 and n <= 384,
            .kv_wide => n >= 128 and n <= 2048,
            .hc8_short => n >= 128 and n <= 384,
            else => @compileError("not a prompt lever"),
        };
    }

    pub fn tell(p: *const Prompt, rank: u32, slot: u32) void {
        kit.log.info("[hy-read] rank={d} slot={d} at={d} rows={d} mask=0x{x} sort_short={d} kv_wide={d} hc8_short={d}\n", .{ rank, slot, p.end - p.rows, p.rows, p.mask, p.sort_short, p.kv_wide, p.hc8_short });
    }
};

pub fn slotOf(f: *const Forward) u32 {
    return if (f.slots.len == 0) 0 else f.slots.slice()[0];
}

/// Only singleton prompt forwards. The first can follow a restored prefix at any position.
/// The counters are cumulative over the prompt, including both halves of each split.
pub fn begin(reads: *Reads, a: std.mem.Allocator, f: *const Forward, counts: []const u32) !?*Prompt {
    if (!trial.listening() or counts.len != 0 or f.slots.len > 1) return null;
    if (f.mode != .prefill and !(f.mode == .decode and f.rows == 1 and f.size >= @offsetOf(Forward, "prefill") + @sizeOf(bool) and f.prefill)) return null;
    const at = if (f.positions.len == 0) 0 else f.positions.slice()[0];
    const entry = try reads.getOrPut(a, slotOf(f));
    const p = entry.value_ptr;
    if (!entry.found_existing or at == 0 or at != p.end) {
        p.* = .{ .mask = 0 };
        inline for (.{ trial.Lever.sort_short, trial.Lever.kv_wide, trial.Lever.hc8_short }) |bit| {
            if (trial.has(bit)) p.mask |= @as(u16, 1) << @backingInt(bit);
        }
    }
    p.rows = f.rows;
    p.end = @as(u64, at) + f.rows;
    return p;
}

test "hy41_tp reading: a kept prompt keeps just its three bits through rounds, a second user and a new control" {
    const t = std.testing;
    var reads: Reads = .empty;
    defer reads.deinit(t.allocator);
    trial.load(true);
    defer trial.load(false);
    const ids = [_]u32{ 1, trial.magic[0], trial.magic[1], 1, 0, 2, 0x1c00, 64 };
    try t.expect(trial.pass(&ids, 0, ids.len));
    var f: Forward = .{ .mode = .prefill, .rows = 192, .tokens = .{}, .slots = .of(&.{7}), .positions = .of(&.{201}) };
    const first = (try begin(&reads, t.allocator, &f, &.{})).?;
    try t.expectEqual(0x1c00, first.mask);
    const fs = [_]Forward{ f, f };
    trial.round(&fs);
    trial.round(&fs);
    try t.expect(trial.bf16Head());
    f.slots = .of(&.{9});
    try t.expectEqual(0, (try begin(&reads, t.allocator, &f, &.{})).?.mask);
    try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, 2048 }, 0, 7));
    f.slots = .of(&.{7});
    f.positions = .of(&.{393});
    try t.expectEqual(0x1c00, (try begin(&reads, t.allocator, &f, &.{})).?.mask);
    try t.expect(!trial.bf16Head());
    try t.expectEqual(null, try begin(&reads, t.allocator, &f, &.{192}));
    f.slots = .of(&.{ 7, 9 });
    try t.expectEqual(null, try begin(&reads, t.allocator, &f, &.{}));
    f.slots = .of(&.{7});
    for ([_]kit.abi.plugin.Mode{ .batched_rows, .verify, .decode }) |mode| {
        f.mode = mode;
        try t.expectEqual(null, try begin(&reads, t.allocator, &f, &.{}));
    }
    f.mode = .prefill;
    try t.expect(reads.remove(7));
    try t.expectEqual(2048, (try begin(&reads, t.allocator, &f, &.{})).?.mask);
}

test "hy41_tp reading: whole pass for sort and local edges for KV and streams" {
    const t = std.testing;
    inline for (.{ .{ trial.Lever.sort_short, 129, 384 }, .{ trial.Lever.kv_wide, 128, 2048 }, .{ trial.Lever.hc8_short, 128, 384 } }) |edge| {
        const lever, const low, const high = edge;
        var p: Prompt = .{ .mask = @as(u16, 1) << @backingInt(lever) };
        for ([_]c_int{ low - 1, low, high, high + 1 }) |n| {
            p.rows = @intCast(n);
            try t.expectEqual(n == low or n == high, Prompt.takes(&p, lever, n));
            try t.expect(!Prompt.takes(null, lever, n));
        }
        p.rows = 1024;
        try t.expectEqual(lever != .sort_short, Prompt.takes(&p, lever, 256));
    }
}
