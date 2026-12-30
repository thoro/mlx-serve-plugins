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
const read_once = @import("read_once.zig");
const pieces = @import("pieces.zig");
const indexer = @import("indexer.zig");
const small = @import("fast/fast.zig").small_wide;
const keys = @import("fast/fast.zig").keys;
const streams = @import("fast/fast.zig").hc;
const log = kit.log;
const clock = kit.util.io_util;
const io = std.Io.Threaded.global_single_threaded;

/// Behind the first id of a control prompt. No text begins with them.
pub const magic = [2]u32{ 90817, 7321 };
/// Ids in front of the masks.
const head = 6;
pub const most_masks = 512;
/// `key_rows`: attention's queries multiply BF16 rows of `kv_b` in place of its codes (`fast/keys.zig`).
/// `pieces`: a prompt pass too narrow for halves sends its sums in pieces of its rows, `half_pieces`: so does the first of two halves (`pieces.zig`).
/// `round_pieces`: a round of 80 rows and more sends each sum in two pieces (`pieces.round_least`).
/// `bf16_head`: rounds, drafts and copies multiply the vocabulary head by the pack's BF16 numbers (`fast/plain.zig`).
/// `expert_team`: a prompt's experts in tiles that stage their rows once, at the widths of `single.teamsAt`.
/// `few_prices`: rounds of two to eight requests draft by prices of their own (`rounds.few_ms`).
/// `behind_send`: the second half's shared product and its part of the sum go out behind the first half's sum (`read_once.behind_send`).
/// `stream_place`: a prompt's streams are written over the old ones (`streams.in_place`).
/// `index_rounds`: each rank picks the groups for half of the rows of a round of long chats (`indexer.sharesRound`).
pub const Lever = enum(u4) { key_rows = 0, pieces = 1, half_pieces = 2, bf16_head = 3, expert_team = 4, few_prices = 5, behind_send = 6, round_pieces = 7, index_rounds = 9, stream_place = 10 };
const every: u32 = blk: {
    var bits: u32 = 1 << 15; // Dummy.
    for (std.enums.values(Lever)) |lever| bits |= @as(u32, 1) << @backingInt(lever);
    break :blk bits;
};

const State = struct {
    listens: bool = false,
    says: bool = false,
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
    halved: u64 = 0,
    /// `small.ran` when the round began.
    small: usize = 0,
    /// Launches of a prompt when the last control prompt came: streams in place, experts with rows staged once, experts in one buffer, sums sent before the other half's product, queries by BF16 rows (rounds' too), passes, first halves and rounds in pieces, index layers of rounds shared by the ranks.
    prompts: [9]usize = @splat(0),
    heads: forms.Heads = .{},
};
/// This load's. Requests come from one thread.
var st: State = .{};

fn says() bool {
    var it = std.mem.tokenizeAny(u8, if (std.c.getenv("MLX_SERVE_DIAG")) |v| std.mem.span(v) else return false, ", ");
    while (it.next()) |x| if (std.mem.eql(u8, x, "round-gaps")) return true;
    return false;
}

/// Both ranks must listen or a control prompt could change collective order on only one.
pub fn load(both: bool) void {
    single.teams = false;
    read_once.behind_send = false;
    small.ran = 0;
    if (small.held > 0) log.info("hy41_tp: {d} small matrices are held in BF16 blocks too\n", .{small.held});
    small.held = 0;
    pieces.least = null;
    pieces.half_least = null;
    pieces.round_least = null;
    indexer.round_least = null;
    keys.on = false;
    keys.ran = 0;
    if (keys.held > 0) log.info("hy41_tp: the key rows of {d} layers are held in BF16 too\n", .{keys.held});
    keys.held = 0;
    streams.in_place = false;
    st = .{ .listens = both, .says = says() };
    if (both) log.info("[trial] key_rows=0 pieces=1 half_pieces=2 bf16_head=3 expert_team=4 few_prices=5 behind_send=6 round_pieces=7 index_rounds=9 stream_place=10 dummy=15\n", .{});
}

pub fn listening() bool {
    return st.listens;
}

pub fn bf16Head() bool {
    return st.now & (1 << @backingInt(Lever.bf16_head)) != 0;
}

pub fn fewPrices() bool {
    return has(.few_prices);
}

fn has(lever: Lever) bool {
    return st.now & @as(u16, 1) << @backingInt(lever) != 0;
}

fn apply() void {
    keys.on = has(.key_rows);
    pieces.least = if (has(.pieces)) pieces.trial_least else null;
    pieces.half_least = if (has(.half_pieces)) pieces.trial_least else null;
    pieces.round_least = if (has(.round_pieces)) pieces.trial_round_least else null;
    indexer.round_least = if (has(.index_rounds)) indexer.trial_round_least else null;
    single.teams = has(.expert_team);
    read_once.behind_send = has(.behind_send);
    streams.in_place = has(.stream_place);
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
    const ran = [9]usize{ streams.placed, single.team_calls, single.streamed_calls, read_once.sent_first, keys.ran, pieces.passes, pieces.halves, pieces.rounds, indexer.round_shares };
    var since: [9]usize = undefined;
    for (&since, ran, st.prompts) |*o, x, was| o.* = x -% was;
    log.info("[trial] before control {d}: placed={d} teams={d} streamed={d} sent_first={d} keyed={d} pieces={d} half_pieces={d} round_pieces={d} index_rounds={d}\n", .{ st.controls, since[0], since[1], since[2], since[3], since[4], since[5], since[6], since[7], since[8] });
    st.prompts = ran;
    for (st.masks[0..n], ids[head..][0..n]) |*to, v| to.* = @intCast(v);
    st.len = n;
    st.a_block = ids[3];
    st.rounds = 0;
    st.now = st.masks[0];
    apply();
    log.info("[trial] control {d}: {d} masks from 0x{x}, {d} rounds a block\n", .{ st.controls, n, st.now, st.a_block });
    return true;
}

pub var test_wanted: ?bool = null;

/// `MLXTP_TRIAL=1`: this load listens to control prompts.
pub fn wanted() bool {
    if (@import("builtin").is_test) if (test_wanted) |yes| return yes;
    return if (std.c.getenv("MLXTP_TRIAL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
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
    st.places = forms.count.host_places;
    st.halved = forms.count.halved;
    st.small = small.ran;
    st.heads = forms.heads;
    st.open = true;
}

/// A sampled round is over, the reservation of the next one's drafts included.
pub fn ended(rank: u32, lanes: anytype, outs: []const kit.abi.plugin.ForwardOut) void {
    if (!st.open) return;
    st.open = false;
    tally(lanes, outs).tell(rank, st.seq);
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
    log.info("[hy-round] rank={d} seq={d} mask=0x{x} block={d} begin={d} us={d} slots={d} rows={d} tokens={d} asked={d} offered={d} kept={d} copy={d} ahead={d} reads={d} read_rows={d} places={d} halved={d} small={d} head_codes={d} head_bf16={d} head_pack={d} head_mlx={d}\n", .{
        rank,     st.seq,       st.now,                              (st.rounds -| 1) / st.a_block,  st.began,             end - st.began,                     lanes.len,                                rows,                             tokens,                         asked, offered, kept, copies, ahead,
        st.reads, st.read_rows, forms.count.host_places - st.places, forms.count.halved - st.halved, small.ran - st.small, forms.heads.codes - st.heads.codes, forms.heads.expanded - st.heads.expanded, forms.heads.pack - st.heads.pack, forms.heads.mlx - st.heads.mlx,
    });
    st.reads = 0;
    st.read_rows = 0;
    st.seq += 1;
}

/// How many requests of a round read 0 to 7 of the drafter's guesses, and how many of each kept all they read. A request that reads all the drafter
/// made for it and keeps them could have kept more: the count says what deeper blocks for such requests are worth.
const Tally = struct {
    read: [8]u32 = @splat(0),
    whole: [8]u32 = @splat(0),

    fn tell(t: Tally, rank: u32, seq: u32) void {
        const r, const w = .{ t.read, t.whole };
        log.info("[hy-lanes] rank={d} seq={d} read={d},{d},{d},{d},{d},{d},{d},{d} whole={d},{d},{d},{d},{d},{d},{d},{d}\n", .{ rank, seq, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7] });
    }
};

fn tally(lanes: anytype, outs: []const kit.abi.plugin.ForwardOut) Tally {
    var t: Tally = .{};
    for (lanes, outs) |*l, *out| {
        if (l.draw_row == null) continue;
        const n = @min(l.n, 7);
        t.read[n] += 1;
        t.whole[n] += @intFromBool(out.round.accepted == l.n);
    }
    return t;
}

test "hy41_tp trial: the lanes' line counts the requests by the drafts they read, and those that kept all" {
    const t = std.testing;
    const Lane = struct { draw_row: ?usize, n: usize };
    const Out = kit.abi.plugin.ForwardOut;
    var outs: [5]Out = @splat(.{});
    // A copy has no row of the drafter's; two read four and one of them keeps all; one reads none; one reads three and keeps two.
    const lanes = [_]Lane{ .{ .draw_row = null, .n = 6 }, .{ .draw_row = 0, .n = 4 }, .{ .draw_row = 1, .n = 4 }, .{ .draw_row = 2, .n = 0 }, .{ .draw_row = 3, .n = 3 } };
    for (&outs, [_]u32{ 6, 4, 1, 0, 2 }) |*o, kept| o.round.accepted = @intCast(kept);
    const got = tally(&lanes, &outs);
    try t.expectEqualSlices(u32, &.{ 1, 0, 0, 1, 2, 0, 0, 0 }, &got.read);
    try t.expectEqualSlices(u32, &.{ 1, 0, 0, 0, 1, 0, 0, 0 }, &got.whole);
}

test "hy41_tp trial: a mask holds for its rounds of several requests, then the next one" {
    const t = std.testing;
    defer {
        st = .{};
        apply();
    }
    try t.expectEqual(@as(u32, 0x86ff), every);
    const F = kit.abi.plugin.Forward;
    const many: [2]F = @splat(std.mem.zeroes(F));
    st = .{ .listens = true };
    const ids = [_]u32{ 1, magic[0], magic[1], 2, 0, 2, 1 << 15, 1 << 10, 1 };
    try t.expect(pass(&ids, 0, ids.len));
    try t.expect(!streams.in_place);
    for ([_]u4{ 8, 11, 12, 13, 14 }) |bit| {
        var retired = ids;
        retired[7] |= @as(u32, 1) << bit;
        try t.expect(!pass(&retired, 0, retired.len));
        try t.expectEqual(@as(u16, 1 << 15), st.now);
    }
    for ([_]struct { usize, u32 }{ .{ 3, 0 }, .{ 5, 0 }, .{ 5, 9 }, .{ 7, 1 << 16 }, .{ 2, 7 } }) |c| {
        var bad = ids;
        bad[c[0]] = c[1];
        try t.expect(!pass(&bad, 0, bad.len));
    }
    for (0..8) |k| {
        round(many[0..1]);
        round(&many);
        const on = k / 2 % 2 == 1;
        try t.expectEqual(on, streams.in_place);
    }
}

test "hy41_tp trial: the small group prices, the streams in place and the dummy are independent and reset on load" {
    const t = std.testing;
    defer load(false);
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 4, 32, 1024, 1064, 32776 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    load(false);
    try t.expect(!pass(&ids, 0, ids.len));
    load(true);
    try t.expect(pass(&ids, 0, ids.len));
    for (0..9) |i| {
        round(&many);
        round(many[0..1]);
        try t.expectEqual(i % 2 == 0, fewPrices());
        try t.expectEqual(i % 4 >= 2, bf16Head());
        try t.expectEqual(i % 4 == 1 or i % 4 == 2, streams.in_place);
    }
    load(false);
    try t.expect(!bf16Head() and !fewPrices() and !streams.in_place);
}

test "hy41_tp trial: bits 0, 1, 2, 4, 6, 7, 9 and 10 each switch their own part" {
    const t = std.testing;
    defer load(false);
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 9, 0, 1 << 10, 1 << 4, 1 << 6, 1 << 0, 1 << 1, 1 << 2, 1 << 7, 1 << 9, 1 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    load(true);
    try t.expect(pass(&ids, 0, ids.len));
    for (0..18) |i| {
        round(&many);
        try t.expectEqual(i % 9 == 1, streams.in_place);
        try t.expectEqual(i % 9 == 2, single.teams);
        try t.expectEqual(i % 9 == 3, read_once.behind_send);
        try t.expectEqual(i % 9 == 4, keys.on);
        try t.expectEqual(i % 9 == 5, pieces.least != null);
        try t.expectEqual(i % 9 == 6, pieces.half_least != null);
        try t.expectEqual(i % 9 == 7, pieces.round_least != null);
        try t.expectEqual(i % 9 == 8, indexer.round_least != null);
    }
}
