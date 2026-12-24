//! Draft rounds, as the server asks for them (`NativeDrafter`): each request's committed token and the tokens guessed behind it, by the
//! drafter or copied by the host from the context, are read by the target in one forward of all requests, and the guesses it agrees with
//! stay. Both ranks of a pair run every round on the same ids and see the same picks. The host cuts the rejected rows off its caches.

const std = @import("std");
const kit = @import("mlx_serve");
const drafter = @import("drafter.zig");
const fast = @import("fast/fast.zig");

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const A = mlx.mlx_array;
const Graph = ops.Graph;
const Verdict = abi.Verdict;
const shape = ops.shape;

const max_users = fast.attn.max_users;
/// Rows a round reads for all its requests: the kernels take more for a prompt's.
const max_rows = fast.attn.decode_rows;

/// The newest rows a slot's latest forward read: a round goes on behind one of them.
const Trail = struct {
    /// Tokens before the first of them.
    at: u32,
    rows: u32,
    /// `[rows, hidden]`, behind the target's final norm.
    hidden: A,
    /// Of each target layer `[rows, best]`.
    picks: []?A,

    fn deinit(t: *const Trail, a: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(t.hidden);
        for (t.picks) |p| if (p) |x| {
            _ = mlx.mlx_array_free(x);
        };
        a.free(t.picks);
    }

    /// The row of the last of `past` tokens, if it is here.
    fn row(t: *const Trail, past: u32) ?c_int {
        return if (past > t.at and past - t.at <= t.rows) @intCast(past - t.at - 1) else null;
    }
};

/// A request in a round. Its block is `first` and `n` guesses.
const Lane = struct {
    slot: u32,
    /// Tokens before the block.
    at: u32,
    first: u32,
    n: u32 = 0,
    drafted: bool = true,

    fn same(l: *const Lane, o: *const Lane) bool {
        return l.slot == o.slot and l.at == o.at and l.first == o.first;
    }
};

/// Drafts begun while the host settles the round before. The target's next forward takes them or makes them stale. The ranks see the same
/// calls, so both use them or neither does.
const Ahead = struct {
    lanes: [max_users]Lane,
    users: usize,
    /// i32 `[users, depth]`
    ids: A,
};

pub const Rounds = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    d: drafter.Drafter,
    t: drafter.Target,
    /// The model and its table's forward, which hands what it leaves to `remember`.
    model: *anyopaque,
    forward: *const fn (*anyopaque, *const abi.Forward, *abi.ForwardOut) callconv(.c) Verdict,
    left: drafter.Left,
    trails: std.AutoHashMapUnmanaged(u32, Trail) = .empty,
    ahead: ?Ahead = null,
    /// The requests of a `verify` the host has not finished.
    open: [max_users]Lane = undefined,
    n_open: usize = 0,

    pub fn deinit(r: *Rounds) void {
        r.left.clear();
        r.dropAhead();
        var it = r.trails.valueIterator();
        while (it.next()) |t| t.deinit(r.a);
        r.trails.deinit(r.a);
    }

    /// Slot `slot` holds no request any more.
    pub fn forget(r: *Rounds, slot: u32) void {
        if (r.trails.fetchRemove(slot)) |t| t.value.deinit(r.a);
    }

    fn dropAhead(r: *Rounds) void {
        if (r.ahead) |x| _ = mlx.mlx_array_free(x.ids);
        r.ahead = null;
    }

    /// After every forward `f` of the target, one that failed included: takes what it left.
    pub fn remember(r: *Rounds, f: *const abi.Forward, ok: bool) !void {
        defer r.left.clear();
        r.dropAhead();
        const slots = f.slots.slice();
        for (slots) |slot| r.forget(slot);
        // Nobody asks for the rows of a prompt's part but the last.
        if (!ok or slots.len == 0 or (f.logits == .none and !f.want_hidden)) return;
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        const rows = @min(@divExact(shape(r.left.hidden)[0], @as(c_int, @intCast(slots.len))), abi.max_round_tokens);
        try r.trails.ensureUnusedCapacity(r.a, @intCast(slots.len));
        for (slots, f.positions.slice(), 0..) |slot, before, u| {
            const hidden = try newest(&g, r.left.hidden, slots.len, u, rows);
            const picks = try r.a.alloc(?A, r.left.picks.len);
            errdefer r.a.free(picks);
            for (picks, r.left.picks) |*k, p| k.* = if (p) |x| try newest(&g, x, slots.len, u, rows) else null;
            for (picks) |*k| if (k.*) |x| {
                k.* = g.escape(x);
            };
            const n: u32 = @intCast(rows);
            r.trails.putAssumeCapacity(slot, .{ .at = before + f.rows - n, .rows = n, .hidden = g.escape(hidden), .picks = picks });
        }
    }

    /// The blocks of `lanes`, i32 `[users, rows]`; the tokens behind a shorter one count for nothing.
    fn blocks(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []Lane) !A {
        const most: u32 = @min(max_rows / fs.len, abi.max_round_tokens) - 1;
        var asked: [max_users]Lane = undefined;
        var which: [max_users]usize = undefined;
        var n: usize = 0;
        var rows: usize = 1;
        for (fs, lanes, 0..) |*f, *l, u| {
            const copy = f.draft_ids.slice();
            l.* = .{ .slot = f.slots.slice()[0], .at = f.positions.slice()[0], .first = f.tokens.slice()[0], .drafted = copy.len == 0 };
            if (!l.drafted) {
                l.n = upToStop(u32, copy[0..@min(copy.len, f.accept_cap, most)], f.stop_ids.slice());
            } else if (r.trails.getPtr(l.slot)) |t| if (t.row(l.at) != null) {
                l.n = @min(r.d.facts.block - 1, f.accept_cap, most);
            };
            if (l.drafted and l.n > 0) {
                asked[n] = l.*;
                which[n] = u;
                n += 1;
            }
            rows = @max(rows, 1 + l.n);
        }
        const width: c_int = @intCast(rows);
        const out = try g.a.alloc(A, lanes.len);
        defer g.a.free(out);
        for (fs, lanes, out) |*f, *l, *o| {
            var ids: [abi.max_round_tokens]i32 = @splat(@intCast(l.first));
            if (!l.drafted) for (f.draft_ids.slice()[0..l.n], ids[1..][0..l.n]) |id, *x| {
                x.* = @intCast(id);
            };
            o.* = try g.fromSlice(i32, ids[0..rows], &.{ 1, width });
        }
        if (n > 0) {
            const drafts = try r.guesses(g, fs, asked[0..n], which[0..n]);
            for (which[0..n], 0..) |u, k| {
                const own: c_int = @intCast(lanes[u].n);
                const row = try g.sliceAxis(drafts, 0, @intCast(k), @intCast(k + 1));
                out[u] = try g.concat(&.{ try g.sliceAxis(out[u], 1, 0, 1), try g.sliceAxis(row, 1, 0, own), try g.sliceAxis(out[u], 1, 1 + own, width) }, 1);
            }
        }
        return g.concat(out, 0);
    }

    /// Drafts behind `lanes`, whose forwards are `fs[which]`: those begun ahead, or new ones.
    fn guesses(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, which: []const usize) !A {
        if (r.ahead) |*x| {
            var rows: [max_users]i32 = undefined;
            for (lanes, rows[0..lanes.len]) |*l, *row| {
                row.* = for (x.lanes[0..x.users], 0..) |*o, k| {
                    if (l.same(o)) break @intCast(k);
                } else break;
            } else return g.take(x.ids, try g.fromSlice(i32, rows[0..lanes.len], &.{@intCast(lanes.len)}), 0);
        }
        return r.draft(g, fs, lanes, which);
    }

    /// Begins new ones on the GPU.
    fn draft(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, which: []const usize) !A {
        const layers = r.d.layers.len;
        const from = try g.a.alloc(drafter.Source, lanes.len);
        defer g.a.free(from);
        const histories = try g.a.alloc(A, lanes.len * layers);
        defer g.a.free(histories);
        const first = try g.a.alloc(i32, lanes.len);
        defer g.a.free(first);
        for (lanes, which, from, first, 0..) |*l, u, *source, *id, k| {
            const t = r.trails.getPtr(l.slot).?;
            const row = t.row(l.at).?;
            const own = histories[k * layers ..][0..layers];
            for (own, r.d.facts.targets, t.picks) |*h, layer, p| {
                var vg = g.scope();
                defer vg.deinit();
                var view: abi.KvView = .{};
                const o = fs[u].cache_ops.?;
                if (!o.view(fs[u].caches.slice()[0], layer, .{ .ctx = r.s.ctx }, &view).isOk()) return error.DraftCache;
                defer o.release(&view);
                const cached: A = .{ .ctx = view.k.ctx };
                const sh = shape(cached);
                h.* = try g.keep(try drafter.history(&vg, try vg.reshape(cached, &.{ sh[2], sh[3] }), if (p) |x| try vg.sliceAxis(x, 0, row, row + 1) else null, l.at));
            }
            source.* = .{ .past = l.at, .hidden = try g.sliceAxis(t.hidden, 0, row, row + 1), .history = own };
            id.* = @intCast(l.first);
        }
        // Before all else: MLX copies a cache whole when the next forward appends to it while a draft still holds it.
        try ops.asyncMany(histories);
        const out = try drafter.draft(&r.d, &r.t, g, from, try g.fromSlice(i32, first, &.{@intCast(lanes.len)}), r.d.facts.block - 1);
        try ops.asyncMany(&.{out.ids});
        return out.ids;
    }

    /// The target's forward over the blocks `ids`: its rows `[users, rows, hidden]` behind the final norm, or the logits
    /// `[users * rows, vocabulary]`.
    fn read(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, ids: A, logits: bool) !A {
        var slots: [max_users]u32 = undefined;
        var at: [max_users]u32 = undefined;
        var caches: [max_users]abi.Handle = undefined;
        for (fs, lanes, 0..) |*f, *l, u| {
            slots[u] = l.slot;
            at[u] = l.at;
            caches[u] = f.caches.slice()[0];
        }
        var out: abi.ForwardOut = .{};
        const v = r.forward(r.model, &.{
            .mode = if (lanes.len == 1) .verify else .batched_rows,
            .logits = if (logits) .all_rows else .none,
            .want_hidden = !logits,
            .rows = @intCast(shape(ids)[1]),
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .slots = .of(slots[0..lanes.len]),
            .positions = .of(at[0..lanes.len]),
            .caches = .of(caches[0..lanes.len]),
            .cache_ops = fs[0].cache_ops,
        }, &out);
        if (!v.isOk()) {
            kit.log.err("[hy41_tp] a draft round's forward failed: {s}\n", .{v.why.slice()});
            return error.DraftForward;
        }
        return g.adopt(.{ .ctx = if (logits) out.logits.ctx else out.hidden.ctx });
    }

    /// Whole rounds of greedy requests. The ranks exchange their best tokens, not their logits.
    fn step(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        var all: [max_users]Lane = undefined;
        const lanes = all[0..fs.len];
        const ids = try r.blocks(&g, fs, lanes);
        const hidden = try r.read(&g, fs, lanes, ids, false);
        const sh = shape(hidden);
        // In F32, as the forward has its logits: BF16 logits tie.
        var logits = try r.t.head.times(&g, try g.astype(try g.reshape(hidden, &.{ -1, sh[2] }), .float32));
        const mask: A = .{ .ctx = fs[0].suppress_mask.ctx };
        if (mask.ctx != null) {
            const n = shape(logits)[1];
            const from = n * @as(c_int, @intCast(r.t.tp.rank));
            logits = try g.where(try g.sliceAxis(mask, 0, from, from + n), try g.scalarLike(logits, -std.math.inf(f32)), logits);
        }
        const picks = try drafter.best(&g, r.t.tp, logits);
        const said = try g.contiguous(ids);
        try ops.evalMany(&.{ picks, said });
        const width: usize = @intCast(sh[1]);
        const pick = (mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0 .. width * fs.len];
        const block = (mlx.mlx_array_data_int32(said) orelse return error.NoData)[0 .. width * fs.len];
        for (fs, outs, lanes, 0..) |*f, *out, *l, u| {
            out.round = accept(block[u * width ..][0 .. 1 + l.n], pick[u * width ..][0 .. 1 + l.n], f.stop_ids.slice());
            out.round.position = l.at + out.round.n;
        }
        try r.draftAhead(&g, fs, lanes, outs);
    }

    /// Begins the drafts of the next round for every request that goes on. One the host copied for mostly copies again.
    fn draftAhead(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, outs: []const abi.ForwardOut) !void {
        var x: Ahead = .{ .lanes = undefined, .users = 0, .ids = undefined };
        var which: [max_users]usize = undefined;
        for (fs, lanes, outs, 0..) |*f, *l, *out, u| {
            if (!l.drafted or std.mem.indexOfScalar(u32, f.stop_ids.slice(), out.round.next_token) != null) continue;
            x.lanes[x.users] = .{ .slot = l.slot, .at = @intCast(out.round.position), .first = out.round.next_token };
            which[x.users] = u;
            x.users += 1;
        }
        if (x.users == 0) return;
        x.ids = g.escape(try r.draft(g, fs, x.lanes[0..x.users], which[0..x.users]));
        r.ahead = x;
    }

    /// The first half of rounds the host accepts itself: the blocks' ids and logits. A draft is the drafter's likeliest token, so the host
    /// needs no law of it.
    fn begin(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        const lanes = r.open[0..fs.len];
        const ids = try r.blocks(&g, fs, lanes);
        const logits = try r.read(&g, fs, lanes, ids, true);
        try ops.asyncMany(&.{logits});
        const said = try g.contiguous(ids);
        try ops.eval(said);
        const width: usize = @intCast(shape(ids)[1]);
        const block = (mlx.mlx_array_data_int32(said) orelse return error.NoData)[0 .. width * fs.len];
        for (fs, outs, lanes, 0..) |*f, *out, *l, u| {
            const own = block[u * width ..][0 .. 1 + l.n];
            l.n = upToStop(i32, own[1..], f.stop_ids.slice());
            out.round = .{ .n = 1 + l.n, .rows = @intCast(own.len) };
            for (out.round.tokens[0..out.round.n], own[0..out.round.n]) |*o, id| o.* = @intCast(id);
            const from: c_int = @intCast(u * width);
            out.logits = .{ .ctx = g.escape(try g.sliceAxis(logits, 0, from, from + 1 + @as(c_int, @intCast(l.n)))).ctx };
        }
        r.n_open = fs.len;
    }

    /// Whether these rounds can run, before a rank starts a collective: both see the same, so both refuse alike.
    fn served(r: *const Rounds, fs: []const abi.Forward) Verdict {
        const no = struct {
            fn no(comptime why: []const u8) Verdict {
                return .refuse(.failed, "hy41_tp: " ++ why);
            }
        }.no;
        if (fs.len == 0 or fs.len > max_users) return .refuse(.unsupported, "hy41_tp: a draft round takes 1 to 16 requests");
        for (fs, 0..) |*f, i| {
            if (!f.settles_round) return no("the host does not cut rejected drafts off its caches");
            if (f.cache_ops == null or f.rows != 1 or f.tokens.len != 1 or f.slots.len != 1 or f.positions.len != 1 or f.caches.len != 1) return no("a draft round starts from one token of one request");
            for ([_][]const u32{ f.tokens.slice(), f.draft_ids.slice() }) |ids| for (ids) |id| if (id >= r.t.cfg.vocab_size) return no("a token id past the vocabulary");
            if (f.suppress_mask.ctx != fs[0].suppress_mask.ctx) return no("the requests of a draft round share one mask");
            for (fs[0..i]) |*o| if (o.slots.slice()[0] == f.slots.slice()[0]) return no("a request twice in one draft round");
        }
        return .ok;
    }

    /// A round broke off with some caches moved on: nothing kept of its requests holds.
    fn lost(r: *Rounds, fs: []const abi.Forward, e: anyerror) Verdict {
        r.n_open = 0;
        r.dropAhead();
        for (fs) |*f| r.forget(f.slots.slice()[0]);
        kit.log.err("[hy41_tp] a draft round failed: {t}\n", .{e});
        return .named(.failed, @errorName(e));
    }
};

/// User `u`'s newest `n` rows of `x`, which holds as many of each of `users`.
fn newest(g: *Graph, x: A, users: usize, u: usize, n: c_int) !A {
    const end = @divExact(shape(x)[0], @as(c_int, @intCast(users))) * @as(c_int, @intCast(u + 1));
    return g.sliceAxis(x, 0, end - n, end);
}

/// How many of `ids` come before the first stop, which the target says itself.
fn upToStop(comptime Id: type, ids: []const Id, stops: []const u32) u32 {
    for (ids, 0..) |id, k| if (std.mem.indexOfScalar(u32, stops, @intCast(id)) != null) return @intCast(k);
    return @intCast(ids.len);
}

/// What stays of a block: its first token, then each guess that is the target's own pick behind the token before it.
fn accept(block: []const i32, picks: []const i32, stops: []const u32) abi.Round {
    const most = 1 + upToStop(i32, block[1..], stops);
    var out: abi.Round = .{ .n = 1, .rows = @intCast(block.len) };
    while (out.n < most and picks[out.n - 1] == block[out.n]) out.n += 1;
    out.accepted = out.n - 1;
    out.next_token = @intCast(picks[out.accepted]);
    for (out.tokens[0..out.n], block[0..out.n]) |*o, id| o.* = @intCast(id);
    return out;
}

/// The host's calls; `of` finds the rounds of a loaded model, null where it has no drafter.
pub fn Hooks(comptime of: fn (*anyopaque) ?*Rounds) type {
    return struct {
        pub const table: abi.NativeDrafter = .{
            .step = &step,
            .verify = &verify,
            .finish = &finish,
            .active = &active,
            .verify_group = &verifyGroup,
            .finish_group = &finishGroup,
            .group_width = &groupWidth,
            .step_group = &stepGroup,
        };

        const none: Verdict = .refuse(.unsupported, "hy41_tp: this load has no drafter");

        fn active(m: *anyopaque) callconv(.c) bool {
            return of(m) != null;
        }

        fn groupWidth(_: *anyopaque) callconv(.c) u32 {
            return max_users;
        }

        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
            return greedy(m, @ptrCast(f), @ptrCast(out));
        }

        fn stepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
            // Of one request alone the host plans the drafts for `step`, not for this call.
            if (n == 1) return .refuse(.unsupported, "hy41_tp: one request is no group");
            // The host accepts a sampled request's drafts itself.
            for (fs[0..n]) |*f| if (f.draft_temperature > 0) return .refuse(.unsupported, "hy41_tp: a sampled round is split");
            return greedy(m, fs[0..n], outs[0..n]);
        }

        fn greedy(m: *anyopaque, fs: []const abi.Forward, outs: []abi.ForwardOut) Verdict {
            const r = of(m) orelse return none;
            const ok = r.served(fs);
            if (!ok.isOk()) return ok;
            r.step(fs, outs) catch |e| return r.lost(fs, e);
            return .ok;
        }

        fn verify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
            return verifyGroup(m, @ptrCast(f), @ptrCast(out), 1);
        }

        fn verifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
            const r = of(m) orelse return none;
            const ok = r.served(fs[0..n]);
            if (!ok.isOk()) return ok;
            r.n_open = 0;
            r.begin(fs[0..n], outs[0..n]) catch |e| return r.lost(fs[0..n], e);
            return .ok;
        }

        fn finish(m: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
            const r = of(m) orelse return none;
            return finishGroup(m, &.{r.open[0].slot}, &.{accepted}, @ptrCast(out), 1);
        }

        fn finishGroup(m: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
            const r = of(m) orelse return none;
            if (n != r.n_open) return .refuse(.failed, "hy41_tp: not the draft rounds that are open");
            for (r.open[0..n], slots[0..n], accepted[0..n], outs[0..n]) |*l, slot, k, *out| {
                if (slot != l.slot or k > l.n) return .refuse(.failed, "hy41_tp: another request or more drafts than were read");
                out.round.position = l.at + 1 + k;
            }
            r.n_open = 0;
            return .ok;
        }
    };
}
