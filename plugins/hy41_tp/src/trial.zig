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
const small = @import("fast/fast.zig").small_wide;
const streams = @import("fast/fast.zig").hc;
const route_sort = kit.blocks.moe.verify_kernels;
const attn = @import("fast/attn.zig");
const trunk = @import("trunk.zig");
const halves = &trunk.halves;
const drafter = @import("drafter.zig");
const products = @import("fast/launch.zig");
const log = kit.log;
const clock = kit.util.io_util;
const io = std.Io.Threaded.global_single_threaded;

/// Behind the first id of a control prompt. No text begins with them.
pub const magic = [2]u32{ 90817, 7321 };
/// Ids in front of the masks.
const head = 6;
pub const most_masks = 512;
/// `route_scan`: the way to a prompt's experts, the kit's wide scan and the two products of the rows beside the router; and
/// the stream mix in the text that wide rounds have. A round of 9 to 384 rows has those two products beside the router, too.
/// `expert_team`: a prompt's experts in tiles that stage their rows once, at the widths of `single.teamsAt`.
/// `ride_rounds`: a writers' round reads its experts in a prompt pass's launches, where the host offers one (`ride.zig`).
/// `stream_place`: a prompt's streams are written over the old ones (`streams.in_place`), with or without `route_scan`'s text.
pub const Lever = enum(u4) { host_places = 0, read_once = 1, prompt_blocks = 2, index_share = 3, expert_team = 4, ride_rounds = 5, few_rows = 6, route_scan = 7, expert_stream = 8, absorb_four = 9, stream_place = 10, engram_rows = 11, small_wide = 12, wide_products = 13, draft_halves = 14 };
const every: u32 = 0b1111111 | 1 << 7 | 1 << 8 | 1 << 9 | 1 << 10 | 1 << 11 | 1 << 12 | 1 << 13 | 1 << 14 | 1 << 15;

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
    halved: u64 = 0,
    /// `ride.shared`, `ride.joined` and `ride.idle` when the round began.
    shared: u32 = 0,
    joined: u32 = 0,
    idle: u32 = 0,
    /// `small.ran` when the round began.
    small: usize = 0,
    /// Launches of a prompt when the last control prompt came: streams in place, experts with rows staged once, experts in one buffer.
    prompts: [3]usize = @splat(0),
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
    ride.short = false;
    ride.shorts = 0;
    attn.absorb_four = false;
    single.few_rows = null;
    single.streams = false;
    single.teams = false;
    ride.on = false;
    ride.ran = .{ 0, 0 };
    engram.many_rows = false;
    route_sort.scan_wide = false;
    experts.products_first = false;
    experts.beside_router.on = false;
    experts.beside_router.layers = 0;
    small.on = false;
    small.ran = 0;
    if (small.held > 0) log.info("hy41_tp: {d} small matrices are held in BF16 blocks too\n", .{small.held});
    small.held = 0;
    streams.prompt_pairs = false;
    streams.in_place = false;
    drafter.halves_from = null;
    products.mlx_from = products.lane_rows + 1;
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
    if (both) log.info("[trial] host_places=0 read_once=1{s} prompt_blocks=2 index_share=3{s} expert_team=4 ride_rounds=5{s} few_rows=6 route_scan=7 expert_stream=8 stream_place=10 engram_rows=11 absorb_four=9 small_wide=12 wide_products=13 draft_halves=14 dummy=15\n", .{ if (once.*) "" else no, if (share.*) "" else no, if (ride.available and once.*) "" else no });
}

fn apply() void {
    const bit = forms.mask(&.{.host_places});
    forms.set(if (st.now & 1 != 0) forms.own() | bit else forms.own() & ~bit);
    if (st.read_once) |x| x.* = st.now & 2 != 0;
    if (st.index_share) |x| x.* = st.now & 8 != 0;
    ride.on = st.now & 32 != 0;
    experts.prompt_blocks = st.now & 4 != 0;
    attn.absorb_four = st.now & (1 << @backingInt(Lever.absorb_four)) != 0;
    single.few_rows = st.now & 64 != 0;
    single.streams = st.now & 1 << 8 != 0;
    single.teams = st.now & 1 << 4 != 0;
    route_sort.scan_wide = st.now & 1 << 7 != 0;
    experts.products_first = route_sort.scan_wide;
    experts.beside_router.on = route_sort.scan_wide;
    streams.prompt_pairs = route_sort.scan_wide;
    engram.many_rows = st.now & 1 << 11 != 0;
    streams.in_place = st.now & 1 << 10 != 0;
    small.on = st.now & 1 << 12 != 0;
    drafter.halves_from = if (st.now & 1 << 14 != 0) drafter.many else null;
    products.mlx_from = if (st.now & 1 << 13 != 0) products.mlx_wide else products.lane_rows + 1;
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
    const ran = [3]usize{ streams.placed, single.team_calls, single.streamed_calls };
    log.info("[trial] before control {d}: placed={d} teams={d} streamed={d}\n", .{ st.controls, ran[0] - st.prompts[0], ran[1] - st.prompts[1], ran[2] - st.prompts[2] });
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
    st.halved = forms.count.halved;
    st.shared = ride.shared;
    st.joined = ride.joined;
    st.idle = ride.idle;
    st.small = small.ran;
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
    log.info("[hy-round] rank={d} seq={d} mask=0x{x} block={d} begin={d} us={d} slots={d} rows={d} tokens={d} asked={d} offered={d} kept={d} copy={d} ahead={d} reads={d} read_rows={d} places={d} rode={d} joined={d} idle={d} halved={d} small={d}\n", .{
        rank,     st.seq,       st.now,                              (st.rounds -| 1) / st.a_block, st.began,                 end - st.began,       lanes.len,                      rows,                 tokens, asked, offered, kept, copies, ahead,
        st.reads, st.read_rows, forms.count.host_places - st.places, ride.shared -% st.shared,      ride.joined -% st.joined, ride.idle -% st.idle, forms.count.halved - st.halved, small.ran - st.small,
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
    for ([_]struct { usize, u32 }{ .{ 3, 0 }, .{ 5, 0 }, .{ 5, 9 }, .{ 7, 1 << 16 }, .{ 2, 7 } }) |c| {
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

test "hy41_tp trial: bits 4, 7, 8 and 10 each switch their own part of a prompt" {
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
        route_sort.scan_wide = false;
        experts.products_first = false;
        streams.prompt_pairs = false;
        streams.in_place = false;
        single.streams = false;
        single.teams = false;
        st = .{};
    }
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 5, 47, 47 | 1 << 7, 47 | 1 << 8, 47 | 1 << 10, 47 | 1 << 4, 1 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    st = .{ .listens = true };
    try t.expect(pass(&ids, 0, ids.len));
    for (0..10) |i| {
        round(&many);
        try t.expectEqual(i % 5 == 1, route_sort.scan_wide);
        try t.expectEqual(i % 5 == 1, experts.products_first);
        try t.expectEqual(i % 5 == 1, streams.prompt_pairs);
        try t.expectEqual(i % 5 == 2, single.streams);
        try t.expectEqual(i % 5 == 3, streams.in_place);
        try t.expectEqual(i % 5 == 4, single.teams);
        try t.expect(experts.prompt_blocks and single.few_rows == false);
    }
}

test "hy41_tp trial: bit 9 accepts the absorb schedule on both ranks and rejects an unknown bit" {
    const t = std.testing;
    const previous = attn.absorb_four;
    defer attn.absorb_four = previous;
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
    const ids = [_]u32{ 1, magic[0], magic[1], 1, 0, 2, 46, 46 | (1 << 9), 1 };
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    for (0..2) |_| {
        st = .{ .listens = true };
        try t.expect(pass(&ids, 0, ids.len));
        for (0..4) |i| {
            round(&many);
            try t.expectEqual(i % 2 == 1, attn.absorb_four);
            try t.expect(single.few_rows == false and experts.prompt_blocks);
        }
        var bad = ids;
        bad[7] = 1 << 16;
        try t.expect(!pass(&bad, 0, bad.len));
    }
}

test "hy41_tp trial: three bits alone set whose products are MLX's from 28 rows on, which rounds are drafted in halves, and which read the small matrices in blocks" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const from = halves.once_from;
    const words = experts.words.on;
    defer {
        st = .{};
        apply();
        forms.set(was);
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        halves.once_from = from;
        experts.words.on = words;
        forms.set(was);
    }
    const lanes = products.Packed.inLanes;
    for ([_]u16{ 0, 1 << 12, 1 << 13, 1 << 14, 1 << 15 }) |mask| {
        st = .{ .now = mask };
        apply();
        for ([_]usize{ 576, 1024, 1536, 3072, 4096, 18432 }) |outputs| {
            for ([_]usize{ 5, 129, 192 }) |rows| try t.expect(!lanes(rows, outputs));
            for ([_]usize{ 6, 27 }) |rows| try t.expect(lanes(rows, outputs));
            for ([_]usize{ 28, 64, 128 }) |rows| try t.expectEqual(mask != 1 << 13 or outputs < 3072, lanes(rows, outputs));
        }
        try t.expectEqual(@as(?usize, if (mask == 1 << 14) drafter.many else null), drafter.halves_from);
        try t.expectEqual(mask == 1 << 12, small.takes(100));
    }
}

test "hy41_tp trial: bit 7 also puts a round's two small products beside the router, for 9 to 384 rows" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const from = halves.once_from;
    const words = experts.words.on;
    defer {
        st = .{};
        apply();
        forms.set(was);
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        halves.once_from = from;
        experts.words.on = words;
        forms.set(was);
    }
    const lever = experts.beside_router;
    for ([_]u16{ 0, 1 << 7, 1 << 15, 1 << 7 | 1 << 13 }) |mask| {
        st = .{ .now = mask };
        apply();
        for ([_]c_int{ 1, 8, 385, 2048 }) |rows| try t.expect(!lever.takes(rows));
        for ([_]c_int{ 9, 112, 384 }) |rows| try t.expectEqual(mask & 1 << 7 != 0, lever.takes(rows));
    }
}

test "hy41_tp trial: bit 4 no longer lets a round ride" {
    const t = std.testing;
    const was = forms.own();
    const blocks = experts.prompt_blocks;
    const few = single.few_rows;
    const words = experts.words.on;
    defer {
        st = .{};
        apply();
        experts.prompt_blocks = blocks;
        single.few_rows = few;
        experts.words.on = words;
        forms.set(was);
    }
    const from = halves.once_from;
    for ([_]u16{ 0, 1 << 4, 47, 47 | 1 << 4, 1 << 15 }) |mask| {
        st = .{ .now = mask };
        apply();
        try t.expect(!ride.short);
        try t.expectEqual(mask & 1 << 5 != 0, ride.on);
        try t.expectEqual(from, halves.once_from);
    }
}
