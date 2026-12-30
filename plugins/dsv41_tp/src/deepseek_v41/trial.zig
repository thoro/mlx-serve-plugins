//! For measuring, on a branch that is never released: `MLXTP_TRIAL=1`, on both Macs, lets a client switch the forms below in the running server.
//! A control prompt does it, a request like any other, so both ranks get it at the same place between the rounds:
//!     [any id, magic 0, magic 1, rounds a block, salt, n, n masks, any ids]
//! Mask i, a bit a `Form`, holds for one block of rounds of several requests, then mask i + 1, in a circle. What runs between two rounds, a prompt
//! or a lone request's step, takes the mask of the round before; until the first round it is mask 0. Bit 15 changes nothing: it shows the noise.
//! Kept prompts match only under the salt they were read with, so the same prompt can be read again whole.
//! Until the first control prompt, and without the variable, every form has its own setting.

const std = @import("std");
const kit = @import("mlx_serve");
const log = kit.log;
const mlx = kit.mlx;
const group_index = @import("group_index.zig");
const row_steps = @import("row_steps.zig");
const moe_nax = @import("decode/moe_nax.zig");

/// One line a lever of the team's list, with the number of its bit, and one in `apply`.
pub const Form = enum(u4) {
    /// `DSV41TP_INDEX_SHARED`, on in the release.
    index_shared = 0,
    /// A wide round's attention outputs are merged by one launch that writes what `wo_a` reads (batch.zig, `wholeOutput`).
    one_merge = 2,
    /// A wide round's query heads are roped inside their product (`wide_proj.Kernel.roped`).
    rope_in = 4,
    /// A round's compressor reads its matrix once for every row (`wide_proj.Kernel.compressor`): rounds otherwise.
    compress_once = 5,
    /// The latent and window product keeps four parts of K up to 128 rows (`wide_proj.keptSplit`).
    keep4 = 6,
    /// The query heads' weight in contiguous blocks of 32 x 32 (`wide_proj.blocksOf`), a second copy that only a trial's load makes.
    heads_blocks = 7,
    low_steps = 8,
    /// Prepare the next attention norm with the expand, and mix beside each sum.
    mix_wait = 3,
    /// Submit the group's draft windows before reading the trunk's picks.
    step0 = 9,
    /// `DSV41TP_NIB`: the routed experts' scales in four bits.
    nib = 1,
    /// Nothing changes, so what a client shows for it is the noise.
    dummy = 15,
};

/// The forms' own settings follow the mask.
fn apply() void {
    group_index.setShared(on(.index_shared));
    moe_nax.setNib(on(.nib));
}

const forms = std.enums.values(Form);
const every = blk: {
    var v: u16 = 0;
    for (forms) |f| v |= bit(f);
    break :blk v;
};
/// Behind the first id of a control prompt. No text begins with them.
pub const magic = [2]u32{ 90817, 7321 };
/// Ids in front of the masks.
const head = 6;
pub const most_masks = 512;
/// What the ranks compare: a trial, and a variable that is neither unset nor 1.
const wanted = 1;
pub const unreadable: u8 = 127;

/// Launches that could take a form, and those that took it.
pub const Ran = struct { of: u32 = 0, new: u32 = 0 };

const State = struct {
    listens: bool = false,
    masks: [most_masks]u16 = undefined,
    /// 0: no control prompt yet.
    len: usize = 0,
    a_block: u32 = 1,
    salt: u64 = 0,
    now: u16 = 0,
    /// Since the last control prompt.
    rounds: u32 = 0,
    controls: u32 = 0,
    ran: std.EnumArray(Form, Ran) = .initFill(.{}),
};
/// This load's. Requests come from one thread.
var st: State = .{};

pub fn bit(form: Form) u16 {
    return @as(u16, 1) << @backingInt(form);
}

/// Reads the variable for a new load. Null: not set.
pub fn read() ?u8 {
    return begin(if (std.c.getenv("MLXTP_TRIAL")) |v| std.mem.span(v) else null);
}

pub fn begin(value: ?[]const u8) ?u8 {
    st = .{};
    if (!std.mem.eql(u8, value orelse return null, "1")) return unreadable;
    st.listens = true;
    var text: [32 * forms.len]u8 = undefined;
    var w: std.Io.Writer = .fixed(&text);
    for (forms) |f| w.print(" {t}={d}", .{ f, @backingInt(f) }) catch {};
    log.info("[trial] forms{s}\n", .{w.buffered()});
    return wanted;
}

/// Whether a client may switch the forms: their own settings do not count then.
pub fn listens() bool {
    return st.listens;
}

pub fn on(form: Form) bool {
    return st.now & bit(form) != 0;
}

/// `n` launches that could take `form`, and whether they took it.
pub fn count(form: Form, n: usize, new: bool) void {
    const r = st.ran.getPtr(form);
    r.of +|= @intCast(n);
    if (new) r.new +|= @intCast(n);
}

/// Whether the launch that is made now takes `form`. Counts it.
pub fn take(form: Form) bool {
    count(form, 1, on(form));
    return on(form);
}

pub fn ran(form: Form) Ran {
    return st.ran.get(form);
}

/// Part of a kept prompt's key.
pub fn salt() u64 {
    return st.salt;
}

/// The masks that hold, and the block's number since the control prompt.
pub fn mask() u16 {
    return st.now;
}

pub fn block() u32 {
    return (st.rounds -| 1) / st.a_block;
}

/// A fresh prompt comes. Whether it was a control prompt.
pub fn prompt(ids: []const u32) bool {
    if (!st.listens or ids.len <= head or !std.mem.eql(u32, ids[1..3], &magic)) return false;
    const n = ids[5];
    const good = ids[3] > 0 and n > 0 and n <= most_masks and ids.len >= head + n and for (ids[head..][0..n]) |v| {
        if (v & ~@as(u32, every) != 0) break false;
    } else true;
    if (!good) {
        log.warn("[trial] a control prompt that says nothing: {d} ids, {d} masks of 0x{x}\n", .{ ids.len, n, every });
        return false;
    }
    tell();
    st.controls += 1;
    for (st.masks[0..n], ids[head..][0..n]) |*to, v| to.* = @intCast(v);
    st.len = n;
    st.a_block = ids[3];
    st.salt = ids[4];
    st.rounds = 0;
    st.now = st.masks[0];
    apply();
    st.ran = .initFill(.{});
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    log.info("[trial] control {d}: {d} masks from 0x{x}, {d} rounds a block, salt {d}, active_mb={d}\n", .{ st.controls, n, st.now, st.a_block, st.salt, active >> 20 });
    return true;
}

/// A round of `n` requests begins.
pub fn round(n: usize) void {
    if (st.len == 0 or n < 2) return;
    st.now = st.masks[st.rounds / st.a_block % st.len];
    apply();
    // Count once per eligible group, even though several sites ask about its width.
    if (row_steps.lowGroup(n)) _ = take(.low_steps);
    st.rounds += 1;
}

/// What ran since the last control prompt.
pub fn tell() void {
    if (st.len == 0) return;
    var text: [40 * forms.len]u8 = undefined;
    var w: std.Io.Writer = .fixed(&text);
    for (forms) |f| w.print(" {t}={d}/{d}", .{ f, st.ran.get(f).new, st.ran.get(f).of }) catch {};
    log.info("[trial] control {d} ended: {d} rounds,{s}\n", .{ st.controls, st.rounds, w.buffered() });
}

/// For tests: these forms and no others from here on, the counts from 0.
pub fn set(these: []const Form) void {
    st = .{ .listens = true, .len = 1 };
    for (these) |f| st.now |= bit(f);
    st.masks[0] = st.now;
    apply();
}

/// For tests: as without the variable.
pub fn off() void {
    st = .{};
}

test "dsv41_tp trial: only a whole control prompt switches, and only where the variable is set" {
    const t = std.testing;
    defer off();
    const good = [_]u32{ 5, magic[0], magic[1], 3, 9, 2, bit(.dummy), 0, 1, 1 };
    try t.expectEqual(null, begin(null));
    try t.expect(!prompt(&good) and !listens() and salt() == 0);
    for ([_][]const u8{ "", "0", "2", "1,1" }) |bad| try t.expectEqual(unreadable, begin(bad));
    try t.expect(!prompt(&good));
    try t.expect(begin("1").? != unreadable);
    // No rounds, no masks, more masks than ids, a mask with a bit nobody has, another word.
    for ([_]struct { usize, u32 }{ .{ 3, 0 }, .{ 5, 0 }, .{ 5, 5 }, .{ 7, 1 << 14 }, .{ 7, 1 << 16 }, .{ 2, 7 } }) |c| {
        var bad = good;
        bad[c[0]] = c[1];
        try t.expect(!prompt(&bad));
    }
    try t.expect(!prompt(good[0..head]) and !on(.dummy) and salt() == 0);
    try t.expect(prompt(&good) and on(.dummy) and salt() == 9);
}

test "dsv41_tp trial: low steps extend only the enabled rule at 13 through 16 requests" {
    const t = std.testing;
    const shared = group_index.sharedOn();
    defer {
        off();
        group_index.setShared(shared);
        row_steps.set(false);
    }
    _ = begin("1");
    try t.expect(prompt(&.{ 1, magic[0], magic[1], 1, 0, 2, 1 << 8, 0 }));
    for ([_]bool{ false, true }) |enabled| {
        row_steps.set(enabled);
        for (1..33) |n| {
            round(n);
            try t.expectEqual(enabled and n >= 13, row_steps.serves(n));
            round(n);
            try t.expectEqual(enabled and n >= 17, row_steps.serves(n));
        }
    }
    try t.expectEqual(Ran{ .of = 8, .new = 4 }, ran(.low_steps));
}

test "dsv41_tp trial: each form turns its own setting on and off again" {
    const t = std.testing;
    const was = group_index.sharedOn();
    defer {
        off();
        group_index.setShared(was);
    }
    _ = begin("1");
    try t.expect(prompt(&.{ 1, magic[0], magic[1], 1, 0, 2, bit(.index_shared), 0 }));
    for (0..4) |i| {
        round(28);
        try t.expectEqual(i % 2 == 0, group_index.sharedOn());
    }
    defer moe_nax.setNib(false);
    try t.expect(prompt(&.{ 1, magic[0], magic[1], 1, 0, 2, bit(.nib), 0 }));
    for (0..4) |i| {
        round(28);
        try t.expectEqual(i % 2 == 0, moe_nax.nibOn());
        try t.expect(!group_index.sharedOn());
    }
}

test "dsv41_tp trial: a mask holds for its rounds of several requests, then the next one, in a circle" {
    const t = std.testing;
    defer off();
    _ = begin("1");
    try t.expect(prompt(&.{ 1, magic[0], magic[1], 3, 0, 2, bit(.dummy), 0 }));
    for (0..14) |k| {
        // A lone request's round moves nothing.
        round(1);
        try t.expectEqual(k == 0 or (k - 1) / 3 % 2 == 0, on(.dummy));
        round(28);
        try t.expectEqual(k / 3, block());
        try t.expectEqual(k / 3 % 2 == 0, take(.dummy));
        try t.expectEqual(if (k / 3 % 2 == 0) bit(.dummy) else 0, mask());
    }
    try t.expectEqual(Ran{ .of = 14, .new = 8 }, ran(.dummy));
    try t.expect(prompt(&.{ 2, magic[0], magic[1], 1, 0, 1, 0 }));
    try t.expectEqual(Ran{}, ran(.dummy));
    round(28);
    try t.expect(!take(.dummy) and block() == 0);
}
