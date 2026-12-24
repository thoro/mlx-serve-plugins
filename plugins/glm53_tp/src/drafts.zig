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
        defer o.deinit();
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

    pub fn deinit(a: *const Ahead) void {
        _ = mlx.mlx_array_free(a.id);
        _ = mlx.mlx_array_free(a.output);
    }

    fn serves(a: *const Ahead, f: *const abi.Forward) bool {
        return a.cache == f.caches.slice()[0] and a.at == f.positions.slice()[0] and a.token == f.tokens.slice()[0];
    }
};

/// A block just read: `logits` `[S, V]`, and the law `[S - 1, V]` its guesses were drawn from (null: none was drawn).
const Block = struct { open: Open, logits: Array, law: ?Array };

/// Reads `f`'s round into the trunk: its copy where it carries one, else the draft layer's guesses. The layer has read
/// the committed token's pair by then.
fn read(r: *const Rank, g: *Graph, f: *const abi.Forward, ahead: ?*const Ahead) !Block {
    if (f.tokens.len != 1 or f.caches.len != 1 or f.positions.len != 1) return error.DraftRound;
    const cache = [1]abi.Handle{f.caches.slice()[0]};
    const at = [1]u32{f.positions.slice()[0]};
    const ops = f.cache_ops orelse return error.DraftRound;
    const sl: Slots = .{ .ops = ops, .caches = &cache, .positions = &at };
    const t1 = f.tokens.slice()[0];
    const copy = f.draft_ids.slice();
    var law: ?Array = null;
    const ready = if (ahead) |a| (if (a.serves(f)) a else null) else null;
    const ids = if (copy.len > 0 or f.accept_cap == 0) blk: {
        var tokens: [ranks.few_rows]u32 = undefined;
        tokens[0] = t1;
        var n: usize = 1;
        for (copy[0..@min(copy.len, f.accept_cap, tokens.len - 1)]) |id| {
            // The trunk itself says a stop, so none is read past.
            if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), id) != null) break;
            tokens[n] = id;
            n += 1;
        }
        if (ready == null) {
            var h = draft.History.at(r.trunk.c, sl, at[0]);
            try draft.read(r, g, (&h)[0..1], try g.adopt(try host.hostIds(&.{t1})), try h.last());
        }
        break :blk try g.adopt(try host.hostIds(tokens[0..n]));
    } else try guess(r, g, f, sl, ready, &law);
    const output = (try layers.hidden(r, &.{ .slots = sl, .verify = true }, ids, .all_rows)).?;
    errdefer _ = mlx.mlx_array_free(output);
    const logits = try g.adopt(try ranks.logits(r, output, false));
    return .{ .open = .{ .ops = ops, .cache = cache, .at = at, .ids = g.escape(ids), .output = output }, .logits = logits, .law = law };
}

/// `t1` and the draft layer's guesses after it, `[1, 1 + n]`: its likeliest tokens, or drawn from its own law at the
/// round's temperature.
fn guess(r: *const Rank, g: *Graph, f: *const abi.Forward, sl: Slots, ready: ?*const Ahead, law: *?Array) !Array {
    var ids: [1 + max_drafts]Array = undefined;
    var laws: [max_drafts]Array = undefined;
    ids[0] = try g.adopt(try host.hostIds(f.tokens.slice()));
    const n: usize = @min(f.accept_cap, max_drafts);
    var h = draft.History.at(r.trunk.c, sl, sl.positions[0]);
    var before = if (ready) |a| a.output else try h.last();
    if (ready) |a| {
        ids[1] = a.id;
        h.rows += 1;
    }
    for (@intFromBool(ready != null)..n) |i| {
        before = try draft.next(r, g, &h, ids[i], before);
        const logits = try allowed(g, try draft.logits(r, g, before), f);
        const id = if (f.draft_temperature > 0) blk: {
            const cool = try g.mulScalar(try g.astype(logits, .float32), 1 / f.draft_temperature);
            laws[i] = try g.softmax(cool, -1, true);
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, f.draft_seed +% i));
            break :blk try g.call(mlx.mlx_random_categorical, .{ cool, -1, key });
        } else try g.argmax(logits, -1, false);
        ids[i + 1] = try g.astype(try g.reshape(id, &.{ 1, 1 }), .int32);
        try kit.mlx_ops.asyncMany(&.{ids[i + 1]});
    }
    if (f.draft_temperature > 0) law.* = try g.concat(laws[0..n], 0);
    return g.concat(ids[0 .. n + 1], 1);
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
    const block = try read(r, &g, f, if (ahead.*) |*a| a else null);
    const o = &block.open;
    defer o.deinit();
    drop(ahead);
    const picks = try g.argmax(try allowed(&g, block.logits, f), -1, false);
    const ids = try hostTokens(&g, o.ids);
    try kit.mlx_ops.asyncMany(&.{ picks, ids });
    // The next round begins with one of the picks: the layer reads them all and guesses on before the first is known.
    var h = draft.History.at(r.trunk.c, o.slots(), o.at[0] + 1);
    const n = mlx.mlx_array_size(ids);
    const output = try draft.next(r, &g, &h, try g.astype(try g.reshape(picks, &.{ 1, -1 }), .int32), o.output);
    const guesses = try g.astype(try g.argmax(try allowed(&g, try draft.logits(r, &g, output), f), -1, false), .int32);
    try kit.mlx_ops.asyncMany(&.{ guesses, output });
    try kit.mlx_ops.evalMany(&.{ picks, ids });
    var out = accept((mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint32(picks) orelse return error.NoData)[0..n], f.stop_ids.slice());
    try h.setLast(try o.kept(r, &g, out.n), g.s);
    try draft.History.submit((&h)[0..1]);
    out.position = o.at[0] + out.n;
    const row: c_int = @intCast(out.accepted);
    ahead.* = .{
        .cache = o.cache[0],
        .at = o.at[0] + out.n,
        .token = out.next_token,
        .id = g.escape(try g.reshape(try g.sliceAxis(guesses, 0, row, row + 1), &.{ 1, 1 })),
        .output = g.escape(try g.sliceAxis(output, 1, row, row + 1)),
    };
    return out;
}

pub fn drop(ahead: *?Ahead) void {
    if (ahead.*) |*a| a.deinit();
    ahead.* = null;
}

/// The first half of a round the host accepts itself: the block's logits and its guesses' law go to `out`.
pub fn verify(r: *const Rank, f: *const abi.Forward, out: *abi.ForwardOut) !Open {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const block = try read(r, &g, f, null);
    errdefer block.open.deinit();
    const wide = try g.astype(block.logits, .float32);
    try kit.mlx_ops.asyncMany(&.{wide});
    const ids = try hostTokens(&g, block.open.ids);
    try kit.mlx_ops.eval(ids);
    const n = mlx.mlx_array_size(ids);
    out.round = .{ .n = @intCast(n), .rows = @intCast(n) };
    @memcpy(out.round.tokens[0..n], (mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n]);
    out.logits = .{ .ctx = g.escape(wide).ctx };
    if (block.law) |law| out.draft_probs = .{ .ctx = g.escape(law).ctx };
    return block.open;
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
