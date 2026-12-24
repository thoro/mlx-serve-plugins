//! A draft round on one tensor rank: guesses from the draft layer or a copy of the context the host found, read by the
//! trunk as one block behind the committed token. Both ranks run the round on the same ids and join every sum, so both
//! keep the same rows; the host compares what they committed.
//! copied_from: mlx-serve src/plugins/glm5_next/mtp_live.zig and src/sdk/bases/kda_hybrid/pair_state.zig at b41c29277
//! (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const host = kit.bases.kda_hybrid.host;
const Slots = kit.bases.kda_hybrid.slots.Slots;
const max_drafts = @import("../config.zig").max_drafts;
const ranks = @import("rank.zig");
const layers = @import("glm/forward.zig");
const draft = @import("glm/draft.zig");

const Array = mlx.mlx_array;
const Rank = ranks.Rank;

/// A block the trunk has read, until its caller says how many of its rows stay.
pub const Open = struct {
    ops: *const abi.CacheOps,
    cache: [1]abi.Handle,
    at: [1]u32,
    /// The committed token and the guesses after it, `[1, S]`.
    ids: Array,
    /// The trunk's output for them, `[1, S, H]`.
    output: Array,

    fn slots(o: *const Open) Slots {
        return .{ .ops = o.ops, .caches = &o.cache, .positions = &o.at };
    }

    /// Keeps the first `keep` rows and returns the position after them. The host cuts the KV rows itself.
    pub fn close(o: *const Open, r: *const Rank, keep: u32) !u32 {
        var g = Graph.init(std.heap.c_allocator, r.s());
        defer g.deinit();
        const output = try o.kept(r, &g, keep);
        try draft.remember(r, o.slots(), try g.sliceAxis(o.ids, 1, 0, @intCast(keep)), output);
        return o.at[0] + keep;
    }

    /// Rewinds the trunk to the first `keep` rows, whose output this is.
    fn kept(o: *const Open, r: *const Rank, g: *Graph, keep: u32) !Array {
        const rows: u32 = @intCast(mlx.getShape(o.ids)[1]);
        if (keep == 0 or keep > rows) return error.DraftRows;
        try layers.rewind(r.trunk, o.slots(), rows, keep);
        return g.sliceAxis(o.output, 1, 0, @intCast(keep));
    }

    pub fn deinit(o: *const Open) void {
        _ = mlx.mlx_array_free(o.ids);
        _ = mlx.mlx_array_free(o.output);
    }
};

/// The first guess after a greedy round, made while the host settles that round. It serves the next call only, and
/// only the same slot at `at` with `token`: both ranks see the same calls, so both use it or neither does.
pub const Ahead = struct {
    cache: abi.Handle,
    at: u32,
    token: u32,
    /// `[1, 1]`, and the draft layer's output `[1, 1, H]` that gave it.
    id: Array,
    output: Array,
    /// The layer's index rows before the next pair it reads.
    tail: Array,

    pub fn deinit(a: *const Ahead) void {
        for ([_]Array{ a.id, a.output, a.tail }) |x| _ = mlx.mlx_array_free(x);
    }

    fn serves(a: *const Ahead, f: *const abi.Forward) bool {
        return a.cache == f.caches.slice()[0] and a.at == f.positions.slice()[0] and a.token == f.tokens.slice()[0];
    }
};

/// The most requests that draft as one group. More of them decode as fast with a token each.
pub const max_group = 3;

/// A block just read: `logits` `[S, V]`, and the law `[S - 1, V]` its guesses were drawn from (null: none was drawn).
const Block = struct { open: Open, logits: Array, law: ?Array };

/// One request of a round, on the way to its `Block`.
const Lane = struct {
    f: *const abi.Forward,
    cache: [1]abi.Handle,
    at: [1]u32,
    /// Behind the committed token's pair once the layer has read it.
    h: draft.History,
    /// The block, `[1, S]`.
    ids: Array = .{},
    law: ?Array = null,
    done: bool = false,

    fn init(l: *Lane, r: *const Rank, g: *Graph, f: *const abi.Forward) !void {
        if (f.tokens.len != 1 or f.caches.len != 1 or f.positions.len != 1) return error.DraftRound;
        const ops = f.cache_ops orelse return error.DraftRound;
        l.* = .{ .f = f, .cache = .{f.caches.slice()[0]}, .at = .{f.positions.slice()[0]}, .h = undefined };
        l.h = .at(g, r.trunk.c, .{ .ops = ops, .caches = &l.cache, .positions = &l.at }, l.at[0]);
    }

    fn guesses(l: *const Lane) usize {
        return if (l.f.draft_ids.len > 0) 0 else @min(l.f.accept_cap, max_drafts);
    }

    /// The committed token and the host's copy after it.
    fn told(l: *const Lane, g: *Graph) !Array {
        var tokens: [ranks.few_rows]u32 = undefined;
        tokens[0] = l.f.tokens.slice()[0];
        var n: usize = 1;
        const copy = l.f.draft_ids.slice();
        for (copy[0..@min(copy.len, l.f.accept_cap, tokens.len - 1)]) |id| {
            // The trunk itself says a stop, so none is read past.
            if (std.mem.indexOfScalar(u32, l.f.stop_ids.slice(), id) != null) break;
            tokens[n] = id;
            n += 1;
        }
        return g.adopt(try host.hostIds(tokens[0..n]));
    }
};

/// Reads the rounds of `lanes` into the trunk, a request's copy where it carries one, else the draft layer's guesses;
/// blocks of one length share a forward.
fn read(r: *const Rank, g: *Graph, lanes: []Lane, ready: ?*const Ahead, blocks: []Block) !void {
    for (lanes) |*l| if (l.guesses() == 0) {
        l.ids = try l.told(g);
    };
    try guess(r, g, lanes, ready);
    var said: ?Array = null;
    for (lanes, 0..) |*first, k| {
        if (first.done) continue;
        // Gathered before the next block's sums: neither needs the other, so MLX would choose the order.
        if (said) |x| try kit.mlx_ops.asyncMany(&.{x});
        const rows = mlx.getShape(first.ids)[1];
        var caches: [max_group]abi.Handle = undefined;
        var at: [max_group]u32 = undefined;
        var ids: [max_group]Array = undefined;
        var which: [max_group]usize = undefined;
        var n: usize = 0;
        for (lanes[k..], k..) |*l, i| if (!l.done and mlx.getShape(l.ids)[1] == rows and @as(c_int, @intCast(n + 1)) * rows <= ranks.few_rows) {
            caches[n] = l.cache[0];
            at[n] = l.at[0];
            ids[n] = l.ids;
            which[n] = i;
            l.done = true;
            n += 1;
        };
        const sl: Slots = .{ .ops = first.f.cache_ops.?, .caches = caches[0..n], .positions = at[0..n] };
        const output = try g.adopt((try layers.hidden(r, &.{ .slots = sl, .verify = true }, try g.concat(ids[0..n], 1), .all_rows)).?);
        const logits = try g.adopt(try ranks.logits(r, output, false));
        said = logits;
        for (which[0..n], 0..) |i, part| {
            const from = rows * @as(c_int, @intCast(part));
            const l = &lanes[i];
            blocks[i] = .{
                .open = .{ .ops = sl.ops, .cache = l.cache, .at = l.at, .ids = l.ids, .output = try g.sliceAxis(output, 1, from, from + rows) },
                .logits = try g.sliceAxis(logits, 0, from, from + rows),
                .law = l.law,
            };
        }
    }
    for (blocks[0..lanes.len]) |*b| {
        b.open.ids = g.escape(b.open.ids);
        b.open.output = g.escape(b.open.output);
    }
}

/// The blocks `[1, 1 + n]` of the lanes that guess: `t1`, then the draft layer's likeliest tokens, or drawn from its own
/// law at the round's temperature. Each lane guesses as deep as the deepest and keeps its own share.
fn guess(r: *const Rank, g: *Graph, all: []Lane, ready: ?*const Ahead) !void {
    var asked: [max_group]*Lane = undefined;
    var hs: [max_group]draft.History = undefined;
    var firsts: [max_group]Array = undefined;
    var lasts: [max_group]Array = undefined;
    var laws: [max_group][max_drafts]Array = undefined;
    var count: usize = 0;
    var deepest: usize = 0;
    for (all) |*l| if (l.guesses() > 0) {
        asked[count] = l;
        hs[count] = l.h;
        firsts[count] = try g.adopt(try host.hostIds(l.f.tokens.slice()));
        lasts[count] = if (ready) |a| a.output else try hs[count].last();
        count += 1;
        deepest = @max(deepest, l.guesses());
    };
    if (count == 0) return;
    const lanes = asked[0..count];
    // A column a token, a row a lane.
    var ids: [1 + max_drafts]Array = undefined;
    ids[0] = try g.concat(firsts[0..count], 1);
    var before = try g.concat(lasts[0..count], 1);
    if (ready) |a| ids[1] = a.id;
    for (@intFromBool(ready != null)..deepest) |i| {
        before = try draft.next(r, g, hs[0..count], ids[i], before);
        if (i == 0) for (lanes, hs[0..count]) |l, h| {
            l.h = h;
        };
        const logits = try draft.logits(r, g, before);
        var picks: [max_group]Array = undefined;
        for (lanes, picks[0..count], laws[0..count], 0..) |l, *pick, *law, k| {
            const own = try allowed(g, try g.sliceAxis(logits, 0, @intCast(k), @intCast(k + 1)), l.f);
            const id = if (l.f.draft_temperature > 0) blk: {
                const cool = try g.mulScalar(try g.astype(own, .float32), 1 / l.f.draft_temperature);
                law[i] = try g.softmax(cool, -1, true);
                var key = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(key);
                try mlx.check(mlx.mlx_random_key(&key, l.f.draft_seed +% i));
                break :blk try g.call(mlx.mlx_random_categorical, .{ cool, -1, key });
            } else try g.argmax(own, -1, false);
            pick.* = try g.astype(try g.reshape(id, &.{ 1, 1 }), .int32);
        }
        ids[i + 1] = try g.concat(picks[0..count], 1);
        try kit.mlx_ops.asyncMany(&.{ids[i + 1]});
    }
    for (lanes, laws[0..count], 0..) |l, *law, k| {
        const n = l.guesses();
        var own: [1 + max_drafts]Array = undefined;
        for (own[0 .. n + 1], ids[0 .. n + 1]) |*x, column| x.* = try g.sliceAxis(column, 1, @intCast(k), @intCast(k + 1));
        l.ids = try g.concat(own[0 .. n + 1], 1);
        if (l.f.draft_temperature > 0) l.law = try g.concat(law[0..n], 0);
    }
}

/// `logits` without the ids this request may not say.
fn allowed(g: *Graph, logits: Array, f: *const abi.Forward) !Array {
    if (f.suppress_mask.ctx == null) return logits;
    return g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalarLike(logits, -std.math.inf(f32)), logits);
}

/// The rows of a block to keep: `t1`, then each guess that is the trunk's own `picks` after the row before it, up to a
/// stop, which the trunk says itself.
fn accept(ids: []const u32, picks: []const u32, stops: []const u32) abi.Round {
    var out: abi.Round = .{ .n = 1, .rows = @intCast(ids.len) };
    while (out.n < ids.len and picks[out.n - 1] == ids[out.n] and std.mem.indexOfScalar(u32, stops, ids[out.n]) == null) out.n += 1;
    out.accepted = out.n - 1;
    out.next_token = picks[out.accepted];
    @memcpy(out.tokens[0..out.n], ids[0..out.n]);
    return out;
}

/// `ids` `[1, S]` in the host's type.
fn hostTokens(g: *Graph, ids: Array) !Array {
    return g.astype(try g.reshape(ids, &.{-1}), .uint32);
}

/// A greedy round, whole: reads the block, keeps the guesses the trunk agrees with and rewinds the slot to them.
/// `ahead` is the last round's guess, and then this one's.
pub fn step(r: *const Rank, ahead: *?Ahead, f: *const abi.Forward) !abi.Round {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    var lanes: [1]Lane = undefined;
    const lane = &lanes[0];
    try lane.init(r, &g, f);
    const ready = if (ahead.*) |*a| (if (a.serves(f)) a else null) else null;
    if (ready) |a| {
        lane.h.rows += 1;
        lane.h.window = try g.keep(a.tail);
    } else if (lane.guesses() == 0) {
        // The layer reads the committed token's pair on its way to a guess.
        try draft.read(r, &g, (&lane.h)[0..1], try g.adopt(try host.hostIds(f.tokens.slice())), try lane.h.last());
    }
    var blocks: [1]Block = undefined;
    try read(r, &g, &lanes, ready, &blocks);
    const block = &blocks[0];
    const o = &block.open;
    defer o.deinit();
    drop(ahead);
    const picks = try g.argmax(try allowed(&g, block.logits, f), -1, false);
    const ids = try hostTokens(&g, o.ids);
    try kit.mlx_ops.asyncMany(&.{ picks, ids });
    // The next round begins with one of the picks: the layer reads them all and guesses on before the first is known.
    const h = &lane.h;
    const n = mlx.mlx_array_size(ids);
    const output = try draft.next(r, &g, h[0..1], try g.astype(try g.reshape(picks, &.{ 1, -1 }), .int32), o.output);
    const guesses = try g.astype(try g.argmax(try allowed(&g, try draft.logits(r, &g, output), f), -1, false), .int32);
    try kit.mlx_ops.asyncMany(&.{ guesses, output, h.window.? });
    try kit.mlx_ops.evalMany(&.{ picks, ids });
    var out = accept((mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint32(picks) orelse return error.NoData)[0..n], f.stop_ids.slice());
    const row: c_int = @intCast(out.accepted);
    const turned: c_int = @intCast(n - out.n);
    try h.settle(turned + 1, try o.kept(r, &g, out.n));
    try draft.History.submit(h[0..1]);
    out.position = o.at[0] + out.n;
    ahead.* = .{
        .cache = o.cache[0],
        .at = o.at[0] + out.n,
        .token = out.next_token,
        .id = g.escape(try g.reshape(try g.sliceAxis(guesses, 0, row, row + 1), &.{ 1, 1 })),
        .output = g.escape(try g.sliceAxis(output, 1, row, row + 1)),
        .tail = g.escape(try h.before(turned)),
    };
    return out;
}

pub fn drop(ahead: *?Ahead) void {
    if (ahead.*) |*a| a.deinit();
    ahead.* = null;
}

/// The first half of the rounds `fs`, which the host accepts itself: the blocks' logits and their guesses' laws go to
/// `outs`.
pub fn verify(r: *const Rank, fs: []const abi.Forward, outs: []abi.ForwardOut, opens: []Open) !void {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    var all: [max_group]Lane = undefined;
    const lanes = all[0..fs.len];
    for (lanes, fs) |*l, *f| try l.init(r, &g, f);
    var blocks: [max_group]Block = undefined;
    try read(r, &g, lanes, null, &blocks);
    errdefer for (blocks[0..fs.len]) |*b| b.open.deinit();
    var wide: [max_group]Array = undefined;
    var ids: [max_group]Array = undefined;
    for (blocks[0..fs.len], wide[0..fs.len], ids[0..fs.len]) |*b, *w, *x| {
        w.* = try g.astype(b.logits, .float32);
        x.* = try hostTokens(&g, b.open.ids);
    }
    try kit.mlx_ops.asyncMany(wide[0..fs.len]);
    try kit.mlx_ops.evalMany(ids[0..fs.len]);
    for (outs, ids[0..fs.len]) |*out, x| {
        const n = mlx.mlx_array_size(x);
        out.round = .{ .n = @intCast(n), .rows = @intCast(n) };
        @memcpy(out.round.tokens[0..n], (mlx.mlx_array_data_uint32(x) orelse return error.NoData)[0..n]);
    }
    for (outs, wide[0..fs.len], blocks[0..fs.len], opens) |*out, w, *b, *open| {
        out.logits = .{ .ctx = g.escape(w).ctx };
        if (b.law) |law| out.draft_probs = .{ .ctx = g.escape(law).ctx };
        open.* = b.open;
    }
}

const testing = std.testing;

test "glm53_tp: a round keeps the guesses the trunk says itself, and never a stop" {
    for ([_]struct { [4]u32, []const u32, u32, u32 }{
        .{ .{ 5, 6, 7, 8 }, &.{}, 4, 8 },
        .{ .{ 5, 9, 7, 8 }, &.{}, 2, 9 },
        .{ .{ 9, 6, 7, 8 }, &.{}, 1, 9 },
        .{ .{ 5, 6, 7, 8 }, &.{6}, 2, 6 },
    }) |c| {
        const got = accept(&.{ 4, 5, 6, 7 }, &c[0], c[1]);
        try testing.expectEqual(c[2], got.n);
        try testing.expectEqual(c[2] - 1, got.accepted);
        try testing.expectEqual(c[3], got.next_token);
        try testing.expectEqual(4, got.rows);
        try testing.expectEqualSlices(u32, ([_]u32{ 4, 5, 6, 7 })[0..c[2]], got.tokens[0..c[2]]);
    }
}
