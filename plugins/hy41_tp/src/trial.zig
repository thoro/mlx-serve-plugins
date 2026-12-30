//! For measuring, on a branch that is never released: `MLXTP_TRIAL=1`, on both Macs, lets a client switch the team's levers in the running server.
//! A control prompt does it, a request like any other, so both ranks get it at the same place between the rounds:
//!     [any id, magic 0, magic 1, rounds a block, any id, n, n masks, any ids]
//! Mask i holds for one block of rounds of several requests, then mask i + 1, in a circle. Bit k of a mask is the lever `forms.first_lever + k`; bit 15
//! changes nothing: it shows the noise. What runs between two rounds, a prompt or a lone request's step, takes the mask of the round before; until the
//! first round it is mask 0. Until the first control prompt, and without the variable, every lever has its own setting.
//! `MLX_SERVE_DIAG=round-gaps` prints a line a round of several requests on both ranks.

const std = @import("std");
const kit = @import("mlx_serve");
const forms = @import("forms.zig");
const log = kit.log;
const clock = kit.util.io_util;
const io = std.Io.Threaded.global_single_threaded;

/// Behind the first id of a control prompt. No text begins with them.
pub const magic = [2]u32{ 90817, 7321 };
/// Ids in front of the masks.
const head = 6;
pub const most_masks = 512;
const lever_bits: forms.Mask = blk: {
    var v: forms.Mask = 0;
    for (std.enums.values(forms.Form)) |f| {
        if (@backingInt(f) >= forms.first_lever) v |= @as(forms.Mask, 1) << @backingInt(f);
    }
    break :blk v;
};
const every: u32 = (lever_bits >> forms.first_lever) | 1 << 15;

const State = struct {
    listens: bool = false,
    says: bool = false,
    /// The forms as the ranks agreed on them.
    base: forms.Mask = 0,
    masks: [most_masks]u16 = undefined,
    /// 0: no control prompt yet.
    len: usize = 0,
    a_block: u32 = 1,
    now: u16 = 0,
    /// Since the last control prompt.
    rounds: u32 = 0,
    controls: u32 = 0,
    seq: u32 = 0,
    began: i64 = 0,
    open: bool = false,
};
/// This load's. Requests come from one thread.
var st: State = .{};

fn says() bool {
    var it = std.mem.tokenizeAny(u8, if (std.c.getenv("MLX_SERVE_DIAG")) |v| std.mem.span(v) else return false, ", ");
    while (it.next()) |x| if (std.mem.eql(u8, x, "round-gaps")) return true;
    return false;
}

/// Behind `forms.agree`.
pub fn load() void {
    const both = forms.own() & forms.listens != 0;
    forms.set(forms.own() & ~forms.listens);
    st = .{ .listens = both, .base = forms.own(), .says = says() };
    if (!both) return;
    var text: [40 * 16]u8 = undefined;
    var w: std.Io.Writer = .fixed(&text);
    for (std.enums.values(forms.Form)) |f| {
        if (@backingInt(f) >= forms.first_lever) w.print(" {t}={d}", .{ f, @backingInt(f) - forms.first_lever }) catch {};
    }
    log.info("[trial] forms{s} dummy=15\n", .{w.buffered()});
}

fn apply() void {
    forms.set((st.base & ~lever_bits) | ((@as(forms.Mask, st.now) << forms.first_lever) & lever_bits));
}

/// A fresh prompt comes. Whether it was a control prompt.
pub fn prompt(ids: []const u32) bool {
    if (!st.listens or ids.len <= head or !std.mem.eql(u32, ids[1..3], &magic)) return false;
    const n = ids[5];
    const good = ids[3] > 0 and n > 0 and n <= most_masks and ids.len >= head + n and for (ids[head..][0..n]) |v| {
        if (v & ~every != 0) break false;
    } else true;
    if (!good) {
        log.warn("[trial] a control prompt that says nothing: {d} ids, {d} masks of 0x{x}\n", .{ ids.len, n, every });
        return false;
    }
    st.controls += 1;
    for (st.masks[0..n], ids[head..][0..n]) |*to, v| to.* = @intCast(v);
    st.len = n;
    st.a_block = ids[3];
    st.rounds = 0;
    st.now = st.masks[0];
    apply();
    log.info("[trial] control {d}: {d} masks from 0x{x}, {d} rounds a block\n", .{ st.controls, n, st.now, st.a_block });
    return true;
}

/// A round of these requests begins.
pub fn round(fs: []const kit.abi.plugin.Forward) void {
    if (fs.len < 2) return;
    if (st.len > 0) {
        st.now = st.masks[st.rounds / st.a_block % st.len];
        apply();
        st.rounds += 1;
    }
    if (!st.says) return;
    st.began = clock.nowUsMonotonic(io.io());
    st.open = true;
}

/// A sampled round is over, the reservation of the next one's drafts included.
pub fn ended(rank: u32, lanes: anytype, outs: []const kit.abi.plugin.ForwardOut) void {
    if (!st.open) return;
    st.open = false;
    const end = clock.nowUsMonotonic(io.io());
    var rows: usize = 0;
    var tokens: usize = 0;
    var asked: usize = 0;
    var offered: usize = 0;
    var kept: usize = 0;
    var copies: usize = 0;
    var ahead: usize = 0;
    for (lanes, outs) |*l, *out| {
        rows += out.round.rows;
        tokens += out.round.n;
        copies += @intFromBool(l.from == .host);
        ahead += @intFromBool(l.ahead);
        if (l.draw_row != null) {
            asked += 1;
            offered += l.n;
            kept += out.round.accepted;
        }
    }
    log.info("[hy-round] rank={d} seq={d} mask=0x{x} block={d} begin={d} us={d} slots={d} rows={d} tokens={d} asked={d} offered={d} kept={d} copy={d} ahead={d}\n", .{
        rank, st.seq, st.now, (st.rounds -| 1) / st.a_block, st.began, end - st.began, lanes.len, rows, tokens, asked, offered, kept, copies, ahead,
    });
    st.seq += 1;
}

test "hy41_tp trial: a mask holds for its rounds of several requests, then the next one, and touches no other form" {
    const t = std.testing;
    const was = forms.own();
    defer {
        forms.set(was);
        st = .{};
    }
    const F = kit.abi.plugin.Forward;
    const many: [2]F = @splat(std.mem.zeroes(F));
    forms.set(forms.every);
    load();
    const ids = [_]u32{ 1, magic[0], magic[1], 2, 0, 2, 1 << 15, 0, 1 };
    try t.expect(!prompt(&ids));
    forms.set(forms.every | forms.listens);
    load();
    try t.expect(prompt(&ids) and forms.own() == forms.every & ~lever_bits);
    for ([_]struct { usize, u32 }{ .{ 3, 0 }, .{ 5, 0 }, .{ 5, 9 }, .{ 7, 1 << 16 }, .{ 2, 7 } }) |c| {
        var bad = ids;
        bad[c[0]] = c[1];
        try t.expect(!prompt(&bad));
    }
    for (0..8) |k| {
        round(many[0..1]);
        round(&many);
        try t.expectEqual(k / 2 % 2 == 0, st.now == 1 << 15);
        try t.expectEqual(forms.every & ~lever_bits, forms.own() & ~lever_bits);
    }
}
