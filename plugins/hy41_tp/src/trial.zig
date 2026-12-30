//! For measuring, on a branch that is never released: `MLXTP_TRIAL=1`, on both Macs, lets a client switch levers in the running server.
//! A control prompt does it, a request like any other, so both ranks get it at the same place between the rounds:
//!     [any id, magic 0, magic 1, rounds a block, any id, n, n masks, any ids]
//! Mask i holds for one block of rounds of several requests, then mask i + 1, in a circle; the first one holds from the control prompt on. Bits: `Lever`,
//! and 15, which changes nothing: it shows the noise. What runs between two rounds, a prompt or a lone request's step, takes the mask of the round before.
//! `MLX_SERVE_DIAG=round-gaps` prints a line a round of several requests on both ranks, with the prompt rows read since the round before.

const std = @import("std");
const kit = @import("mlx_serve");
const forms = @import("forms.zig");
const single = @import("fast/expert_blocks.zig");
const experts = @import("fast/fast.zig").experts;
const engram = @import("fast/fast.zig").engram;
const ride = @import("ride.zig");
const halves = &@import("trunk.zig").halves;
const log = kit.log;
const clock = kit.util.io_util;
const io = std.Io.Threaded.global_single_threaded;

/// Behind the first id of a control prompt. No text begins with them.
pub const magic = [2]u32{ 90817, 7321 };
/// Ids in front of the masks.
const head = 6;
pub const most_masks = 512;
/// `short_halves`: prompt passes of 896 rows and more run in halves, not only those of 960. Only with `read_once`.
/// `ride_rounds`: a writers' round reads its experts in a prompt pass's launches, where the host offers one (`ride.zig`).
pub const Lever = enum(u4) { host_places = 0, read_once = 1, prompt_blocks = 2, index_share = 3, short_halves = 4, ride_rounds = 5, few_rows = 6, expert_words = 10, engram_rows = 11 };
const every: u32 = 0b1111111 | 1 << 10 | 1 << 11 | 1 << 15;
const halved_from = 896;

const State = struct {
    listens: bool = false,
    says: bool = false,
    read_once: ?*bool = null,
    index_share: ?*bool = null,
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
    /// Prompts since the last round.
    read_rows: usize = 0,
    reads: usize = 0,
    places: u64 = 0,
    /// `ride.shared`, `ride.joined` and `ride.idle` when the round began.
    shared: u32 = 0,
    joined: u32 = 0,
    idle: u32 = 0,
    /// A round came inside a pass that hosts it: the mask it would have set waits for the pass's end.
    held: bool = false,
};
/// This load's. Requests come from one thread.
var st: State = .{};

fn says() bool {
    var it = std.mem.tokenizeAny(u8, if (std.c.getenv("MLX_SERVE_DIAG")) |v| std.mem.span(v) else return false, ", ");
    while (it.next()) |x| if (std.mem.eql(u8, x, "round-gaps")) return true;
    return false;
}

/// Behind the ranks' first exchange. `once`: the pack's `read_once`, which both ranks must have allowed. `both`: every rank has
/// `MLXTP_TRIAL=1`; one that listened alone would turn its forms, and with them the order of the sums, without its peer.
pub fn load(once: *bool, share: *bool, wide: *bool, both: bool) void {
    single.few_rows = null;
    ride.on = false;
    ride.ran = .{ 0, 0 };
    engram.many_rows = false;
    experts.words.load();
    const made = &experts.words.made;
    if (made.groups > 0) log.info("hy41_tp: {d} groups of the experts have scale and bias in one word, {d} have not\n", .{ made.groups - made.apart, made.apart });
    made.* = .{};
    // The lever that read passes above 2,560 rows once is gone: a trial load reads them as the release does.
    if (both) wide.* = false;
    st = .{
        .listens = both,
        .says = says(),
        .read_once = if (once.*) once else null,
        .index_share = if (share.*) share else null,
    };
    const no = " (not allowed)";
    if (both) log.info("[trial] host_places=0 read_once=1{s} prompt_blocks=2 index_share=3{s} short_halves=4 ride_rounds=5{s} few_rows=6 expert_words=10 engram_rows=11 dummy=15\n", .{ if (once.*) "" else no, if (share.*) "" else no, if (ride.available and once.*) "" else no });
}

fn apply() void {
    const bit = forms.mask(&.{.host_places});
    forms.set(if (st.now & 1 != 0) forms.own() | bit else forms.own() & ~bit);
    if (st.read_once) |x| x.* = st.now & 2 != 0;
    if (st.index_share) |x| x.* = st.now & 8 != 0;
    ride.on = st.now & 32 != 0;
    halves.once_from = if (st.now & 16 != 0) halved_from else 960;
    experts.prompt_blocks = st.now & 4 != 0;
    single.few_rows = st.now & 64 != 0;
    engram.many_rows = st.now & 1 << 11 != 0;
    experts.words.on = st.now & 1 << 10 != 0;
}

/// A pass begins that is no round: `at` its first position, `rows` all it reads. Whether it was a control prompt.
pub fn pass(ids: []const u32, at: u32, rows: usize) bool {
    if (rows > 8) {
        st.read_rows += rows;
        st.reads += 1;
    }
    if (at != 0 or !st.listens or ids.len <= head or !std.mem.eql(u32, ids[1..3], &magic)) return false;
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

/// `MLXTP_TRIAL=1`: this load listens to control prompts.
pub fn wanted() bool {
    return if (std.c.getenv("MLXTP_TRIAL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
}

/// The last pass that hosted rounds is over: the mask of the last of those rounds holds from here.
pub fn passOver() void {
    if (!st.held) return;
    st.held = false;
    if (st.len == 0 or st.rounds == 0) return;
    st.now = st.masks[(st.rounds - 1) / st.a_block % st.len];
    apply();
}

/// A round of these requests begins.
pub fn round(fs: []const kit.abi.plugin.Forward) void {
    if (fs.len < 2) return;
    if (st.len > 0) {
        // A pass that hosts this round keeps its mask to its end (`passOver`).
        if (ride.holding == 0) {
            st.now = st.masks[st.rounds / st.a_block % st.len];
            apply();
        } else st.held = true;
        st.rounds += 1;
    }
    if (!st.says) return;
    st.began = clock.nowUsMonotonic(io.io());
    st.places = forms.count.host_places;
    st.shared = ride.shared;
    st.joined = ride.joined;
    st.idle = ride.idle;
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
    log.info("[hy-round] rank={d} seq={d} mask=0x{x} block={d} begin={d} us={d} slots={d} rows={d} tokens={d} asked={d} offered={d} kept={d} copy={d} ahead={d} reads={d} read_rows={d} places={d} rode={d} joined={d} idle={d}\n", .{
        rank,     st.seq,       st.now,                              (st.rounds -| 1) / st.a_block, st.began,                 end - st.began,       lanes.len, rows, tokens, asked, offered, kept, copies, ahead,
        st.reads, st.read_rows, forms.count.host_places - st.places, ride.shared -% st.shared,      ride.joined -% st.joined, ride.idle -% st.idle,
    });
    st.reads = 0;
    st.read_rows = 0;
    st.seq += 1;
}

test "hy41_tp trial: a mask holds for its rounds of several requests, then the next one" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const from = halves.once_from;
    defer {
        forms.set(was);
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        halves.once_from = from;
        st = .{};
    }
    const F = kit.abi.plugin.Forward;
    const many: [2]F = @splat(std.mem.zeroes(F));
    forms.set(forms.every);
    var once = true;
    st = .{ .listens = true, .read_once = &once };
    const ids = [_]u32{ 1, magic[0], magic[1], 2, 0, 2, 1 << 15, 7, 1 };
    try t.expect(pass(&ids, 0, ids.len));
    try t.expect(!once and !experts.prompt_blocks and forms.own() == forms.every & ~forms.mask(&.{.host_places}));
    for ([_]struct { usize, u32 }{ .{ 3, 0 }, .{ 5, 0 }, .{ 5, 9 }, .{ 7, 1 << 14 }, .{ 2, 7 } }) |c| {
        var bad = ids;
        bad[c[0]] = c[1];
        try t.expect(!pass(&bad, 0, bad.len));
    }
    for (0..8) |k| {
        round(many[0..1]);
        round(&many);
        const on = k / 2 % 2 == 1;
        try t.expectEqual(on, once and experts.prompt_blocks);
        try t.expectEqual(if (on) forms.every else forms.every & ~forms.mask(&.{.host_places}), forms.own());
    }
}

test "hy41_tp trial: bit 5 alone switches the riding round and leaves the prompt's other levers alone" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const from = halves.once_from;
    defer {
        forms.set(was);
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        halves.once_from = from;
        ride.on = false;
        st = .{};
    }
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 2, 14, 46, 1 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    var once = true;
    var share = true;
    ride.on = true;
    var wide = true;
    load(&once, &share, &wide, false);
    try t.expect(!ride.on and wide and !st.listens);
    load(&once, &share, &wide, true);
    try t.expect(!ride.on and !wide and st.listens);
    st.listens = true;
    try t.expect(pass(&ids, 0, ids.len));
    try t.expect(!ride.on);
    for (0..4) |i| {
        round(&many);
        try t.expect(once and share and experts.prompt_blocks);
        try t.expectEqual(i % 2 == 1, ride.on);
    }
    // A pass that hosts rounds keeps its mask; the last round's holds from its end.
    defer ride.holding = 0;
    ride.holding = 1;
    round(&many);
    try t.expect(ride.on);
    ride.holding = 0;
    passOver();
    try t.expect(!ride.on);
    passOver();
    try t.expect(!ride.on);
}

test "hy41_tp trial: bit 6 alone switches the few-row banks and leaves the prompt selector alone" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const from = halves.once_from;
    defer {
        forms.set(was);
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        halves.once_from = from;
        st = .{};
    }
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 2, 46, 110, 1 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    st = .{ .listens = true };
    try t.expect(pass(&ids, 0, ids.len));
    try t.expect(single.few_rows == false and experts.prompt_blocks);
    for (0..4) |i| {
        round(&many);
        try t.expectEqual(i % 2 == 1, single.few_rows.?);
        try t.expect(experts.prompt_blocks);
    }
}

test "hy41_tp trial: bit 11 alone switches the Engram launch of several rows" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const from = halves.once_from;
    const rows = engram.many_rows;
    defer {
        forms.set(was);
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        halves.once_from = from;
        engram.many_rows = rows;
        st = .{};
    }
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 2, 47, 47 | 1 << 11, 1 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    st = .{ .listens = true };
    try t.expect(pass(&ids, 0, ids.len));
    try t.expect(!engram.many_rows);
    for (0..4) |i| {
        round(&many);
        try t.expectEqual(i % 2 == 1, engram.many_rows);
        try t.expect(experts.prompt_blocks and single.few_rows == false);
    }
}
