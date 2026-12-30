//! Hy4.1-flash's text forward. A rank of a pair holds half the heads, inner widths, table rows and vocabulary (`config.cutOf`). The ranks meet
//! in one exchange of Engram rows, two sums a layer, each needing the one before it, and a gather of the logits. Between those both have the
//! same streams, so they choose the same tokens and experts. The optional prompt index split also exchanges the picked groups.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const start = @import("start.zig");
const forms = @import("forms.zig");
const streams = @import("streams.zig");
const attn = @import("attention.zig");
const indexer = @import("indexer.zig");
const ff = @import("experts.zig");
const read_trial = @import("read_once.zig");
const ride = @import("ride.zig");
const pieces = @import("pieces.zig");
const engram = @import("engram.zig");
const drafter = @import("drafter.zig");
const config = @import("../config.zig");
const Config = config.Config;

const fast = @import("fast/fast.zig");

const mlx = kit.mlx;
const run = kit.bases.run;
const block = kit.bases.block;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = block.Ctx;

const Layer = struct {
    attn_site: streams.Site,
    attention: attn.Attention,
    attn_out: A,
    mlp_site: streams.Site,
    mlp: union(enum) { dense: ff.SwiGlu, experts: ff.Experts },
    mlp_out: A,
};

/// The layers of a prompt that the GPU has before it at most: enough that it does not wait for the next to be built, and their memory is bounded.
const ahead = 2;

/// Off, a forward computes nothing before its result is asked for: a test that looks at the calls alone, or a timing to compare with.
pub var submits = true;

pub const Trunk = struct {
    pub const batches_decode = true;
    pub const prompt_last_row = true;

    pub const Weights = struct {
        cfg: *const Config,
        /// Tokens the tables add nothing at.
        silent: [3]u32,
        turns: A,
        embed: A,
        layers: []const Layer,
        tables: []const engram.Table,
        head_site: streams.Site,
        head: weights.Matrix,
        /// Both ranks must agree before the prompt changes the order of its sums.
        read_once: bool = false,
        /// Both ranks can keep this order beyond the original 2,560 rows.
        read_wide: bool = true,
        index_share: bool = false,
        /// What a forward and the drafter tell each other, if there is one.
        side: ?*drafter.Side = null,
        /// Where the host offered this forward a round of the writers, and for the forwards inside it (`ride.zig`).
        riding: ?*ride.State = null,
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: A, r: run.Run) !run.Out {
        const cfg = w.cfg;
        const eps = streams.epsOf(cfg);
        var c = r.ctx(g, shared);
        const counts = if (w.side) |side| side.counts else &.{};
        const make: ?*start.Begun = if (w.side) |side| side.make else null;
        const begun: ?*const start.Begun = if (w.side) |side| side.take else null;
        const rows: facts.Rows = try .init(g, w.turns, &c, counts);
        defer rows.deinit(g);
        // A draft round is a step however many rows it reads.
        const prompt = counts.len == 0 and rows.tokens.len > fast.experts.decode_rows;
        // The ranks' sum of up to 8 rows is over before a layer's matrices are read, so the reading would hold the step up.
        const reads = rows.tokens.len > 8 and !prompt;
        const n: c_int = @intCast(rows.tokens.len);
        if (w.side == null or w.side.?.choose == null) forms.pass(rows.tokens.len);
        var row = try r.input(g, try g.take(w.embed, ids, 0), ids);
        const dt = dtype(row);
        const every = try g.astype(try g.reshape(ids, &.{ r.slots, r.rows }), .int32);
        var flat = try g.reshape(every, &.{-1});
        const taken: ?A = if (n < shape(flat)[0]) try rows.within(g, r.rows) else null;
        if (taken) |h| {
            flat = try g.take(flat, h, 0);
            row = try g.take(try g.reshape(row, &.{ -1, @intCast(cfg.hidden_size) }), h, 0);
        }
        row = try g.reshape(row, &.{ n, 1, @intCast(cfg.hidden_size) });
        const open = if (begun) |b| try g.a.dupe(A, b.open) else try indexer.openRows(cfg, &c, &rows);
        defer g.a.free(open);
        const lead = rows_first and submits and c.tp.active() and w.tables.len > 0 and make == null and begun == null and r.slots == 1 and counts.len == 0 and rows.tokens.len > 8;
        if (lead) passes_led += 1;
        const early = lead or (submits and c.tp.active() and w.tables.len > 0 and make != null);
        if (submits and !early and begun == null) try facts.handOver(g, open, .{});
        const found: A = if (begun) |b| b.found else if (w.tables.len > 0) try engram.lookup(g, cfg, &c, w.tables, every, taken, if (make) |b| b.past else null, if (early) open else null) else .{};
        // Nothing before the first table reads its vectors, and the ranks must exchange them ahead of the first sum. Handed over, they are ahead.
        if (c.tp.active() and w.tables.len > 0 and !early and begun == null) row = try facts.after(g, row, &.{found});
        const all: Input = .{ .flat = flat, .row = row, .found = found, .dt = dt };
        const last_row = r.logits == .last_row and !r.want_hidden and r.slots == 1;
        var x: streams.Streams = undefined;
        const once = read_trial.takes(w.read_once, w.read_wide, n);
        const narrow = n < cutFrom(true);
        const rides = if (w.riding) |state| narrow and once and state.wants(true) else false;
        if (cutOf(&r, &c, w.read_once, counts.len > 0, rides)) |cut| {
            const second = [_]u32{c.positions[0] + @as(u32, @intCast(cut))};
            var ctx_a = c;
            var ctx_b = c;
            ctx_a.rows = cut;
            ctx_b.rows = n - cut;
            ctx_b.positions = &second;
            const rows_a: facts.Rows = try .init(g, w.turns, &ctx_a, &.{});
            defer rows_a.deinit(g);
            const rows_b: facts.Rows = try .init(g, w.turns, &ctx_b, &.{});
            defer rows_b.deinit(g);
            // The first half ends a token group, so the second finds none open.
            const none = try g.a.alloc(A, w.layers.len);
            defer g.a.free(none);
            @memset(none, .{});
            var a: Flow = try .init(g, w, &r, &ctx_a, rows_a, open, try all.part(g, 0, cut), .hops);
            defer a.deinit();
            var b: Flow = try .init(g, w, &r, &ctx_b, rows_b, none, try all.part(g, cut, n), .hops);
            defer b.deinit();
            if (lead) a.due = .{};
            var sent: Sent = .{};
            var both: Halves = .{ .a = &a, .b = &b, .sent = &sent, .last_row = last_row };
            // The layers a round of the writers takes with it; the rest follow here.
            if (once) if (w.riding) |state| if (state.take(narrow)) |company| {
                if (narrow) ride.noteShort(n);
                // Nothing of this pass is on its way over the link when the host begins the round.
                for (open) |o| if (o.ctx != null) try kit.mlx_ops.eval(o);
                if (found.ctx != null) try kit.mlx_ops.eval(found);
                try both.host(state, company);
            };
            // One half's sum crosses the link while the GPU has a part of the other half's work.
            for (both.next..w.layers.len) |i| {
                if (once) {
                    try both.layer(i, null);
                    continue;
                }
                const last = i + 1 == w.layers.len;
                // Of the last layer the second half reads only what the first one caches.
                if (last) try a.cachesOnly(i) else try a.attention(i, false);
                if (i > 0) {
                    try b.feedForward(i - 1);
                    try sent.wait(g, i - 1, b.x.y);
                }
                if (!last) try a.feedForward(i);
                try b.attention(i, last and last_row);
            }
            try b.feedForward(w.layers.len - 1);
            x = b.x;
        } else {
            var f: Flow = try .init(g, w, &r, &c, rows, open, all, if (reads) .reads else .waits);
            defer f.deinit();
            if (make) |b| {
                try f.begin(b);
                return .{};
            }
            if (lead) f.due = .{};
            const splits = submits and c.tp.active() and begun == null and r.capture_layers.len == 0 and (if (w.riding) |state| state.hosting == null else true);
            const of_prompt = last_row and counts.len == 0;
            // A round's pieces are of the rows that go on behind layer 0.
            const chooses = if (w.side) |side| side.choose != null else false;
            const first = if (begun) |b| b.layers else 0;
            if (begun) |b| try f.goOn(b);
            var late = begun;
            var sent: Sent = .{};
            // Those that go on, once `side.choose` has said so.
            var fewer: ?facts.Rows = null;
            defer if (fewer) |*some| some.deinit(g);
            var wide = rows.tokens.len;
            for (first..w.layers.len) |i| {
                if (splits and i == @intFromBool(chooses)) {
                    try f.split(if (of_prompt) .of(n) else if (prompt) .{} else .ofRound(@intCast(wide)));
                    if (f.cut.n > 1) (if (of_prompt) &pieces.passes else &pieces.rounds).* += 1;
                }
                {
                    var lg = g.scope();
                    defer lg.deinit();
                    // Nothing after the last caches reads the other rows.
                    try f.attentionIn(&lg, i, i + 1 == w.layers.len and last_row and std.mem.indexOfScalar(u32, r.capture_layers, @intCast(i)) == null);
                    // A round inside a prompt's pass reads its experts with the pass's halves.
                    if (!((counts.len > 0 or r.slots > 1) and f.rows.tokens.len > 8 and try Halves.take(&f, &lg, i))) try f.feedForwardIn(&lg, i);
                }
                if (i == 0) if (w.side) |side| if (side.choose) |choose| {
                    try f.land();
                    if (submits) try kit.mlx_ops.asyncMany(&.{f.x.y});
                    try choose.call(choose.ctx);
                    fewer = try f.leading(side.counts);
                    if (fewer) |some| wide = some.tokens.len;
                    forms.pass(wide);
                    continue;
                };
                if (f.cut.n > 1) {
                    // Its sums are on their way.
                    if (prompt) try sent.wait(g, i, f.more[f.cut.n - 2].y);
                    continue;
                }
                if (!submits or !handsOver(wide, i - first)) continue;
                forms.ran(.handed, wide);
                // A sum handed over by itself is waited for as MLX does. So the launch that reads it goes too, which the next layer builds first. Not
                // the first one of a step that nothing was begun for: the GPU has nothing else to do.
                if (f.x.waits and i + 1 < w.layers.len and (i > first or begun != null)) {
                    f.due = .{};
                    if (late) |b| if (i >= (first + w.layers.len) / 2) {
                        f.due.?.late = b;
                        late = null;
                    };
                    continue;
                }
                try f.land();
                // The GPU begins with this layer while the next is built. Not before the layer's scope ends: what that holds MLX can neither free
                // nor write over.
                if (late) |b| if (i >= (first + w.layers.len) / 2) {
                    try f.write(b, .{ .now = &.{f.x.y} });
                    late = null;
                    continue;
                };
                try kit.mlx_ops.asyncMany(&.{f.x.y});
                if (prompt) try sent.wait(g, i, f.x.y);
            }
            try f.join();
            if (late) |b| {
                try f.land();
                try f.write(b, .last);
            }
            x = f.x;
        }
        c.g = g;
        const last = try streams.enter(g, x, &w.head_site, eps);
        if (w.side) |side| side.hidden = g.escape(last.x);
        return r.finish(g, &c, try g.reshape(last.x, &.{ if (counts.len > 0) 1 else r.slots, -1, @intCast(cfg.hidden_size) }), Head, &w.head);
    }
};

/// Whether the GPU gets what is built once `before` layers of this forward and one more are. The result takes what is left. Handing over
/// every layer of a row alone made its step 0.2 ms longer on two M5 Ultra, and of a few rows a round 0.07 ms.
fn handsOver(rows: usize, before: usize) bool {
    return (rows != 1 and !forms.takes(.fourth, rows)) or before % 4 == 0;
}

test "hy41_tp: one to eight rows hand over their first layer and every fourth behind it, more rows each layer" {
    defer forms.set(forms.every);
    for (0..42) |i| {
        for ([_]forms.Mask{ 0, forms.every }) |mask| {
            forms.set(mask);
            try std.testing.expectEqual(i % 4 == 0, handsOver(1, i));
            for ([_]usize{ 2, 8 }) |rows| try std.testing.expectEqual(mask == 0 or i % 4 == 0, handsOver(rows, i));
            for ([_]usize{ 9, 200 }) |rows| try std.testing.expect(handsOver(rows, i));
        }
    }
}

/// Whether a prompt's pass sends the tables' rows off before its first layer is built, and that layer's first launch before the rest of it.
/// The ranks' exchange then runs while the host builds, and no launch in front of the first table waits for it. Set by a trial alone.
pub var rows_first = false;
/// Passes that did.
pub var passes_led: usize = 0;

/// From how many rows on a pair reads one user's prompt pass in two halves, the index trial's minimum kept tokens, and the experts' tile
/// a cut keeps whole. The words are those of two passes. A narrower pass loses more by reading its experts twice than it waits for the link:
/// on two M5 Ultra halves cost 10 ms at 1,200 rows and saved 23 at 2,000 and 63 at 3,500; between the first two the line crosses at 1,450.
/// Halves that read the experts together (`once_from`) save 9 ms at 1,000 and at 1,200 rows and nothing at 900.
pub var halves: struct { from: c_int = 1536, once_from: c_int = 960, tile: c_int = 64, index_from: u32 = 32768 } = .{};

fn cutFrom(once: bool) c_int {
    return if (once) @min(halves.from, halves.once_from) else halves.from;
}

test "hy41_tp read once: passes are cut from 960 rows on, without it from 1,536" {
    try std.testing.expectEqual(@as(c_int, 960), cutFrom(true));
    try std.testing.expectEqual(@as(c_int, 1536), cutFrom(false));
}

/// Where a prompt pass is cut in two, or null: at the end of a token group and of a tile, counted from the group its rows begin in.
/// `rides`: a round will ride in it, a narrow one too (`ride.short`).
fn cutOf(r: *const run.Run, c: *const Ctx, once: bool, uneven: bool, rides: bool) ?c_int {
    const from = if (rides) @min(ride.short_rows, cutFrom(once)) else cutFrom(once);
    if (!c.tp.active() or r.slots != 1 or uneven or !submits or r.rows < from) return null;
    if (r.logits == .all_rows or r.want_hidden or r.capture_layers.len > 0) return null;
    const tile = halves.tile;
    const before: c_int = @intCast(c.positions[0] % config.pool);
    const cut = @divFloor(@divFloor(r.rows, 2) + tile - 1, tile) * tile - before;
    return if (cut > 0 and cut < r.rows) cut else null;
}

/// The two halves of a prompt pass that read their experts together, and the round of the writers that may read its own in the same launches.
const Halves = struct {
    a: *Flow,
    b: *Flow,
    sent: *Sent,
    last_row: bool,
    /// The layer both stand before.
    next: usize = 0,
    /// The layers a round shared, and its rows.
    rode: usize = 0,
    rows: usize = 0,

    /// Layer `i` of both halves; B needs A's cached rows before its attention. `round`: rows behind their own attention of this layer.
    fn layer(h: *Halves, i: usize, round: ?Rider) !void {
        const last = i + 1 == h.a.w.layers.len;
        // Of the last layer the second half reads only what the first one caches.
        if (last) try h.a.cachesOnly(i) else try h.a.attention(i, false);
        try h.b.attention(i, last and h.last_row);
        if (!last) {
            if (round) |c| try h.a.feedWith(h.b, c.f, c.lg, i) else try h.a.feedTogether(h.b, i);
            try h.sent.wait(h.a.g, i, h.b.x.y);
        }
        h.next = i + 1;
    }

    /// One round of the writers, in whose forward `take` runs this pass's layers.
    fn host(h: *Halves, state: *ride.State, company: *const ride.Company) !void {
        const a = h.a.g.a;
        // The drafter takes the round's picks behind the round's forward. The pass's come behind them, as behind a pass alone.
        const own = try a.alloc(?A, if (h.a.w.side) |side| side.picks.len else 0);
        defer a.free(own);
        @memset(own, null);
        errdefer for (own) |p| {
            if (p) |x| _ = mlx.mlx_array_free(x);
        };
        h.a.picks = own;
        h.b.picks = own;
        state.hosting = h;
        const v = company.round(company.ctx);
        state.hosting = null;
        h.a.picks = null;
        h.b.picks = null;
        if (!v.isOk()) return error.Hy41CompanyLost;
        if (h.a.w.side) |side| for (side.picks, own) |*to, p| if (p) |x| {
            if (to.*) |old| _ = mlx.mlx_array_free(old);
            to.* = x;
        };
        ride.note(h.rows, h.rode);
    }

    /// For a round's rows behind their attention of layer `i`: whether that layer's experts took them, beside a hosting pass's halves.
    /// Not the last layer, of which the pass reads one row.
    fn take(f: *Flow, lg: *Graph, i: usize) !bool {
        const state = f.w.riding orelse return false;
        const h: *Halves = @ptrCast(@alignCast(state.hosting orelse return false));
        if (i < h.next or i + 1 >= f.w.layers.len) return false;
        // The round's sum of this layer's attention goes to the link here on both ranks, whichever of them joins the experts: a joint
        // launch would pull it in front of the halves' sums, apart launches would leave it behind them.
        try f.land();
        if (submits) try kit.mlx_ops.asyncMany(&.{f.x.y});
        while (h.next < i) try h.layer(h.next, null);
        try h.layer(i, .{ .f = f, .lg = lg });
        h.rode += 1;
        h.rows = f.rows.tokens.len;
        ride.shared +%= 1;
        return true;
    }
};

const Rider = struct { f: *Flow, lg: *Graph };

/// The rows of a pass before its first layer, `[rows, ..]`, but `found` `[tables, rows, ..]`.
const Input = struct {
    flat: A,
    row: A,
    found: A,
    dt: kit.mlx_ops.Dtype,

    fn part(p: *const Input, g: *Graph, from: c_int, to: c_int) !Input {
        return .{
            .flat = try g.sliceAxis(p.flat, 0, from, to),
            .row = try g.sliceAxis(p.row, 0, from, to),
            .found = if (p.found.ctx != null) try g.sliceAxis(p.found, 1, from, to) else .{},
            .dt = p.dt,
        };
    }
};

/// The layers of a prompt that the GPU has, of which the host waits for the oldest.
const Sent = struct {
    ys: [ahead]A = @splat(.{}),

    fn wait(s: *Sent, g: *Graph, i: usize, y: A) !void {
        const before = &s.ys[i % ahead];
        if (before.ctx != null) {
            try kit.mlx_ops.eval(before.*);
            g.drop(before.*);
        }
        before.* = try g.keep(y);
    }
};

/// For tests: how many products an Engram layer found made.
pub var products_early: usize = 0;

/// What a layer's first launches make that a hand-over behind them names.
const most_first = 6;

/// Rows on their way through the layers.
const Flow = struct {
    g: *Graph,
    w: *const Trunk.Weights,
    r: *const run.Run,
    c: *Ctx,
    rows: facts.Rows,
    open: []A,
    beside: attn.Beside,
    found: A,
    /// `engram.rowsAtOnce` of it, once a layer has asked.
    ready: ?A = null,
    /// Products of the next table, made beside earlier launches (`withProduct`).
    made_early: [engram.most_early]A = @splat(.{}),
    silent: A,
    dt: kit.mlx_ops.Dtype,
    /// What becomes of the GPU's time while a sum is on the link: it waits, it reads what it needs next, or it has other rows' work.
    link: enum { waits, reads, hops },
    x: streams.Streams,
    /// The pieces the rows' sums cross in; `x` is the first one's, `more` the others'.
    cut: pieces.Cut = .{},
    more: [pieces.most - 1]streams.Streams = undefined,
    /// Beside a last piece's sum the GPU reads what it needs next: a round, whose `link` was `.reads`.
    warms: bool = false,
    /// Takes what each layer's cache takes.
    made: ?*start.Begun = null,
    /// The next layer hands over what is built once it has the launch that reads the last sum; `late`, whose rows are written then.
    due: ?struct { late: ?*const start.Begun = null } = null,
    /// Where the picks for the drafter go in place of its side's: a pass that hosts a round keeps its own until the round has left its.
    picks: ?[]?A = null,

    fn init(g: *Graph, w: *const Trunk.Weights, r: *const run.Run, c: *Ctx, rows: facts.Rows, open: []A, in: Input, link: @FieldType(Flow, "link")) !Flow {
        const cfg = w.cfg;
        const each = [_]c_int{ @intCast(rows.tokens.len), @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) };
        const x = try streams.settled(g, try g.broadcast(try g.astype(in.row, .float32), &each), in.dt);
        const ids = try engram.digits(g, in.flat, in.dt);
        const silent = try engram.silentRows(g, in.flat, &w.silent);
        return .{ .g = g, .w = w, .r = r, .c = c, .rows = rows, .open = open, .beside = .{ .ids = ids, .index = try g.a.alloc(A, w.layers.len) }, .found = in.found, .silent = silent, .dt = in.dt, .link = link, .x = x };
    }

    fn deinit(f: *const Flow) void {
        f.g.a.free(f.beside.index);
    }

    /// Runs the first `b.layers` layers for a later forward to `take`. The GPU gets layer 0 at once, with what the ranks exchange for all
    /// layers, and the others as `handsOver` says, the last at the end.
    fn begin(f: *Flow, b: *start.Begun) !void {
        const g = f.g;
        f.made = b;
        defer f.made = null;
        if (f.found.ctx != null) b.found = g.escape(f.found);
        b.open = try g.a.dupe(A, f.open);
        for (b.open) |*o| if (o.ctx != null) {
            o.* = g.escape(o.*);
        };
        for (0..b.layers) |i| {
            {
                var lg = g.scope();
                defer lg.deinit();
                try f.attentionIn(&lg, i, false);
                try f.feedForwardIn(&lg, i);
            }
            if (f.w.layers[i].attention.index != null) b.index[i] = g.escape(f.beside.index[i]);
            if (i > 0 and i + 1 < b.layers and !handsOver(1, i)) continue;
            try f.land();
            // The tables' vectors last: the GPU would wait there for the other rank.
            var all: [7]A = undefined;
            var n: usize = 0;
            for ([_]A{ f.x.y, f.x.h, f.x.gates, b.index[i], b.row[i][0], b.row[i][1], if (i == 0) b.found else .{} }) |x| if (x.ctx != null) {
                all[n] = x;
                n += 1;
            };
            try kit.mlx_ops.asyncMany(all[0..n]);
        }
        b.x = .{ .h = g.escape(f.x.h), .gates = g.escape(f.x.gates), .y = g.escape(f.x.y), .norm = f.x.norm };
        const side = f.w.side.?;
        // This forward's; the next one's own must not find them there.
        b.picks = try g.a.dupe(?A, side.picks);
        @memset(side.picks, null);
    }

    /// Behind layer 0, goes on with the first `counts[u]` rows of each user. The rows then, whose slices are the caller's to free; null if that is all.
    fn leading(f: *Flow, counts: []const u32) !?facts.Rows {
        const g = f.g;
        const was = f.rows;
        var n: usize = 0;
        for (counts) |x| n += x;
        if (n == was.tokens.len) return null;
        const now = try was.leading(g, counts);
        errdefer now.deinit(g);
        try f.pass(0, .{ .h = try was.leadingOf(g, f.x.h, 0, counts), .gates = try was.leadingOf(g, f.x.gates, 0, counts), .y = try was.leadingOf(g, f.x.y, 0, counts), .norm = f.x.norm });
        f.beside.ids = try was.leadingOf(g, f.beside.ids, 0, counts);
        if (f.w.layers[0].attention.index != null) f.beside.index[0] = try was.leadingOf(g, f.beside.index[0], 0, counts);
        f.silent = try was.leadingOf(g, f.silent, 0, counts);
        if (f.found.ctx != null) f.found = try was.leadingOf(g, f.found, 1, counts);
        for (f.w.side.?.picks) |*p| if (p.*) |x| {
            p.* = g.escape(try was.leadingOf(g, x, 0, counts));
            _ = mlx.mlx_array_free(x);
        };
        // Fewer rows may leave a group open that all would have finished: its first rows are then not asked for.
        for (counts, f.c.positions[0..now.users], 0..) |x, at, u| if (!indexer.finishes(at, x)) {
            for (0..f.w.layers.len) |i| f.open[i * now.users + u] = .{};
        };
        f.rows = now;
        if (n <= 8 and f.link == .reads) f.link = .waits;
        return now;
    }

    /// Goes on behind the layers of `b`.
    fn goOn(f: *Flow, b: *const start.Begun) !void {
        @memcpy(f.beside.index[0..b.layers], b.index[0..b.layers]);
        for (f.w.side.?.picks, b.picks) |*o, p| if (p) |x| {
            if (o.*) |old| _ = mlx.mlx_array_free(old);
            o.* = f.g.escape(x);
        };
        try f.pass(0, b.x);
    }

    /// Writes the rows that `b`'s layers read into their caches for good: with `now`, of the layers built so far, in one hand-over, or with
    /// this forward's last row.
    fn write(f: *Flow, b: *const start.Begun, when: union(enum) { now: []const A, last }) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        f.c.g = &lg;
        var views: [start.most_layers]kit.abi.plugin.KvView = @splat(.{});
        defer for (&views) |*v| kit.bases.kv.release(f.c, v);
        var all: [most_first + 2 * start.most_layers]A = undefined;
        const at = if (when == .now) when.now.len else 0;
        for (views[0..b.layers], b.row[0..b.layers], 0..) |*v, row, i| {
            f.c.layer = @intCast(i);
            v.* = try attn.put(f.w.cfg, &f.w.layers[i].attention, f.c, f.c.caches[0], f.c.positions[0], row[0], row[1]);
            all[at + 2 * i ..][0..2].* = .{ .{ .ctx = v.k.ctx }, .{ .ctx = v.v.ctx } };
        }
        const n = at + 2 * b.layers;
        switch (when) {
            .now => |xs| {
                @memcpy(all[0..at], xs);
                try kit.mlx_ops.asyncMany(all[0..n]);
            },
            .last => try f.pass(0, .{ .h = f.x.h, .gates = f.x.gates, .y = try facts.after(&lg, f.x.y, all[0..n]), .norm = f.x.norm }),
        }
    }

    /// Sublayer `half` (0 attention, 1 feed-forward) of layer `i` reads `x`. Where a table comes within the next sublayers, as many as it has
    /// products, one of those goes beside the launch that made `x`: few cores work there, and it reads almost nothing. Not in front of the
    /// first sum: the GPU would wait there for the ranks to exchange the tables' rows.
    fn withProduct(f: *Flow, lg: *Graph, i: usize, half: usize, x: A) !A {
        if (f.rows.tokens.len != 1) return x;
        const at = 2 * i + half;
        const layers = if (f.made) |b| b.layers else f.w.layers.len;
        for (f.w.tables, 0..) |*t, k| {
            const n = t.products();
            // A step begun ahead that ends before the table would make them for nothing.
            if (n > engram.most_early or at == 0 or at >= 2 * t.at or at + n < 2 * t.at or t.at >= layers) continue;
            const j = at + n - 2 * t.at;
            const y = try t.matrix(j).times(lg, try f.tableRow(lg, t, k));
            f.made_early[j] = try f.g.keep(y);
            return facts.beside(lg, x, y);
        }
        return x;
    }

    /// What table `k`'s products read, `[rows, ..]`. One row's of all tables are made in one launch, with the first table's.
    fn tableRow(f: *Flow, lg: *Graph, t: *const engram.Table, k: usize) !A {
        const n: c_int = @intCast(k);
        if (f.ready == null and f.rows.tokens.len == 1 and f.dt == .bfloat16) if (try engram.rowsAtOnce(lg, f.w.tables, f.found)) |all| {
            f.ready = try f.g.keep(all);
        };
        if (f.ready) |all| return lg.sliceAxis(all, 0, n, n + 1);
        return engram.rowOf(lg, t, try lg.reshape(try lg.sliceAxis(f.found, 0, n, n + 1), shape(f.found)[1..]), f.dt);
    }

    /// From here the sums cross in `cut`'s pieces: to the last layer's attention where one row goes on from there, else to `join`.
    fn split(f: *Flow, cut: pieces.Cut) !void {
        if (cut.n == 1) return;
        try f.land();
        const h, const gates, const y = .{ try cut.parts(f.g, f.x.h), try cut.parts(f.g, f.x.gates), try cut.parts(f.g, f.x.y) };
        for (f.more[0 .. cut.n - 1], 1..) |*x, k| x.* = .{ .h = h[k], .gates = gates[k], .y = y[k], .norm = f.x.norm };
        try f.pass(0, .{ .h = h[0], .gates = gates[0], .y = y[0], .norm = f.x.norm });
        f.cut = cut;
        f.warms = f.link == .reads;
        f.link = .hops;
    }

    fn join(f: *Flow) !void {
        if (f.cut.n == 1) return;
        var h: [pieces.most]A, var gates: [pieces.most]A, var y: [pieces.most]A = .{ undefined, undefined, undefined };
        for (f.states()[0..f.cut.n], 0..) |x, k| h[k], gates[k], y[k] = .{ x.h, x.gates, x.y };
        try f.pass(0, .{ .h = try f.cut.whole(f.g, &h), .gates = try f.cut.whole(f.g, &gates), .y = try f.cut.whole(f.g, &y), .norm = f.x.norm });
        f.uncut();
    }

    /// Only `x` goes on.
    fn uncut(f: *Flow) void {
        for (f.more[0 .. f.cut.n - 1]) |x| for ([_]A{ x.h, x.gates, x.y }) |old| f.g.drop(old);
        f.cut = .{};
    }

    fn states(f: *const Flow) [pieces.most]streams.Streams {
        return .{f.x} ++ f.more;
    }

    /// `streams.enter` of each piece. The first one's `x` is all rows'.
    fn enter(f: *const Flow, lg: *Graph, xs: *const [pieces.most]streams.Streams, site: *const streams.Site) ![pieces.most]fast.hc.Entered {
        const eps = streams.epsOf(f.w.cfg);
        const n = f.cut.n;
        var of: [pieces.most]fast.hc.Entered = undefined;
        var rows: [pieces.most]A = undefined;
        for (xs[0..n], of[0..n], rows[0..n]) |state, *e, *x| {
            var own = state;
            own.large = f.rows.large;
            if (n > 1) own.pass = @intCast(f.rows.tokens.len);
            e.* = try streams.enter(lg, own, site, eps);
            x.* = e.x;
            // Before a reader of the next piece's sum can make the GPU wait for it.
            if (n > 1) try kit.mlx_ops.asyncMany(&.{e.x});
        }
        of[0].x = try f.cut.whole(lg, &rows);
        return of;
    }

    /// The row layer `i`'s attention reads, with what the layer keeps of all rows in the caches.
    fn append(f: *Flow, lg: *Graph, i: usize) !struct { of: [pieces.most]fast.hc.Entered, held: attn.Held } {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const eps = streams.epsOf(cfg);
        f.c.g = lg;
        f.c.layer = @intCast(i);
        // A table's launch waits itself for one row's sum, not for more.
        if (f.rows.tokens.len != 1) for (f.w.tables) |*t| if (t.at == i) try f.land();
        var states_now = f.states();
        for (f.w.tables, 0..) |*t, k| if (t.at == i) {
            const row = try f.tableRow(lg, t, k);
            for (states_now[0..f.cut.n], 0..) |*h, p| {
                const sum_now = try engram.settledWith(lg, t, h.*, try f.cut.part(lg, row, p), &f.made_early, try f.cut.part(lg, f.silent, p), eps);
                h.* = try streams.settled(lg, sum_now, f.dt);
            }
            for (&f.made_early) |*y| if (y.ctx != null) {
                products_early += 1;
                f.g.drop(y.*);
                y.* = .{};
            };
        };
        states_now[0].large = f.rows.large;
        var early = try attn.begin(cfg, &l.attention, lg, &f.rows, states_now[0], &l.attn_site, eps);
        var of = if (early) |*e| .{e.first.a} ++ @as([pieces.most - 1]fast.hc.Entered, undefined) else try f.enter(lg, &states_now, &l.attn_site);
        const a = &of[0];
        if (f.due) |due| {
            f.due = null;
            var all: [most_first]A = undefined;
            var n: usize = 0;
            const five: [3]A = if (early) |*e| .{ e.first.coeff, e.first.q, e.first.kv } else @splat(.{});
            for ([_]A{ a.x, a.h, a.gates } ++ five) |x| if (x.ctx != null) {
                all[n] = x;
                n += 1;
            };
            if (due.late) |b| {
                try f.write(b, .{ .now = all[0..n] });
                f.c.g = lg;
                f.c.layer = @intCast(i);
            } else try kit.mlx_ops.asyncMany(all[0..n]);
        }
        // The first readers of that launch: they wait for its numbers, or for `x`.
        const read = if (early) |*e| &e.first.coeff else &a.x;
        read.* = try f.withProduct(lg, i, 0, read.*);
        const begun = if (early) |*e| e else null;
        const q = try attn.firstQuery(cfg, &l.attention, lg, &f.rows, a.x, begun);
        const long = try attn.Long.of(cfg, &l.attention, lg, &f.rows, a.x);
        var absorbed: ?A = null;
        if (l.attention.index) |*index| {
            var raw = try index.key.times(lg, a.x);
            if (long) |*s| raw = try facts.after(lg, raw, &s.raw);
            if (q) |x| absorbed = try attn.absorbed(&l.attention, lg, &f.rows, x, raw);
            var row = try indexer.indexRows(cfg, index, f.c, &f.rows, f.open[i * f.rows.users ..][0..f.rows.users], raw, absorbed);
            if (long) |*s| row = try facts.after(lg, row, &.{ s.low, s.own });
            f.beside.index[i] = try f.g.keep(row);
        }
        var held = try attn.append(cfg, &l.attention, f.c, &f.rows, &f.beside, a.x, begun, q, if (long) |*s| s else null);
        held.absorbed = absorbed;
        if (f.made) |b| for (&b.row[i], held.row) |*o, x| {
            o.* = lg.escape(x);
        };
        return .{ .of = of, .held = held };
    }

    /// Layer `i`'s attention; `f.x` is then what its feed-forward part begins with. `tail`: for the last row alone.
    fn attentionIn(f: *Flow, lg: *Graph, i: usize, tail: bool) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const in = try f.append(lg, i);
        defer in.held.deinit();
        var of = in.of;
        const x = &of[0].x;
        if (!tail) forms.ran(.layers, f.rows.tokens.len);
        if (tail) {
            f.rows = try f.rows.last(f.g);
            const end = of[f.cut.n - 1];
            of[0] = .{ .x = try facts.lastOf(lg, x.*), .h = try facts.lastOf(lg, end.h), .gates = try facts.lastOf(lg, end.gates) };
            f.uncut();
        }
        var picked: ?A = null;
        // Use the start of the entire pass for both halves. A tail reads only the last token.
        const share = f.w.index_share and f.link == .hops and f.cut.n == 1 and !tail and f.r.positions[0] >= halves.index_from;
        const own = try attn.attention(cfg, &l.attention, lg, &f.rows, &in.held, x.*, &picked, share, &f.cut);
        const next: ?[3]A = switch (l.mlp) {
            .dense => null,
            .experts => |*e| e.next(lg, x.*, &f.rows),
        };
        for (own[0..f.cut.n], of[0..f.cut.n], 0..) |part, *a, k| {
            const y = try f.sum(lg, part, a.made(), if (k + 1 == f.cut.n) next else null);
            try f.pass(k, .{ .h = a.h, .gates = a.gates, .y = y, .norm = l.attn_out, .waits = f.waits(), .own = a.own });
        }
        if (f.w.side) |side| if (picked) |p| if (std.mem.indexOfScalar(u32, side.layers, f.c.layer)) |k| {
            const to = f.picks orelse side.picks;
            if (to[k]) |old| _ = mlx.mlx_array_free(old);
            to[k] = lg.escape(p);
        };
    }

    fn feedForwardIn(f: *Flow, lg: *Graph, i: usize) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        var of = try f.enter(lg, &f.states(), &l.mlp_site);
        const x = &of[0].x;
        x.* = try f.withProduct(lg, i, 1, x.*);
        const own = switch (l.mlp) {
            .dense => |*d| try f.cut.parts(lg, try ff.dense(lg, d, x.*)),
            .experts => |*e| try ff.expertsIn(lg, cfg, e, x.*, &f.rows, &f.cut),
        };
        for (own[0..f.cut.n], of[0..f.cut.n], 0..) |part, m, k| try f.fedBy(lg, i, k, m, part);
    }

    /// The feed-forward part's `own` becomes layer `i`'s end, for piece `k` of the rows.
    fn fedBy(f: *Flow, lg: *Graph, i: usize, k: usize, m: fast.hc.Entered, own: A) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const y = try f.sum(lg, own, m.made(), if (i + 1 == f.w.layers.len or k + 1 < f.cut.n) null else f.w.layers[i + 1].attention.next(f.rows.tokens.len));
        const captured = std.mem.indexOfScalar(u32, f.r.capture_layers, @intCast(i)) != null;
        try f.pass(k, .{ .h = m.h, .gates = m.gates, .y = y, .norm = l.mlp_out, .waits = f.waits(), .own = m.own and !captured });
        if (captured) {
            try f.r.capture(f.g, @intCast(i), try lg.reshape(try streams.settle(lg, f.x, streams.epsOf(cfg)), &.{ f.r.slots, f.r.rows, @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) }));
        }
    }

    fn attention(f: *Flow, i: usize, tail: bool) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        try f.attentionIn(&lg, i, tail);
    }

    fn feedForward(f: *Flow, i: usize) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        try f.feedForwardIn(&lg, i);
    }

    /// Two attention sums followed by two feed-forward sums. Keep this order even
    /// when a local fast path declines. cutOf excluded captures and mixed requests.
    fn feedTogether(a: *Flow, b: *Flow, i: usize) !void {
        const layer = &a.w.layers[i];
        const experts = switch (layer.mlp) {
            .dense => {
                try a.feedForward(i);
                return b.feedForward(i);
            },
            .experts => |*e| e,
        };
        var g = a.g.scope();
        defer g.deinit();
        const cfg = a.w.cfg;
        const eps = streams.epsOf(cfg);
        const first = try streams.enter(&g, a.x, &layer.mlp_site, eps);
        const second = try streams.enter(&g, b.x, &layer.mlp_site, eps);
        const own = try read_trial.products(&g, cfg, experts, first.x, second.x) orelse [2]A{
            try ff.experts(&g, cfg, experts, first.x, &a.rows),
            try ff.experts(&g, cfg, experts, second.x, &b.rows),
        };
        for ([_]*Flow{ a, b }, [_]fast.hc.Entered{ first, second }, own) |flow, m, part| {
            const y = try flow.sum(&g, part, m.h, null);
            try flow.pass(0, .{ .h = m.h, .gates = m.gates, .y = y, .norm = layer.mlp_out, .own = m.own });
        }
    }

    /// `feedTogether` with the rows of a round `c`, which stand behind their own attention of layer `i` in `lg`: one expert read for all
    /// three. The halves' two sums, then the round's, also where a fast path declines.
    fn feedWith(a: *Flow, b: *Flow, c: *Flow, lg: *Graph, i: usize) !void {
        const layer = &a.w.layers[i];
        const experts = switch (layer.mlp) {
            .dense => {
                try a.feedForward(i);
                try b.feedForward(i);
                return c.feedForwardIn(lg, i);
            },
            .experts => |*e| e,
        };
        var g = a.g.scope();
        defer g.deinit();
        const cfg = a.w.cfg;
        const eps = streams.epsOf(cfg);
        const first = try streams.enter(&g, a.x, &layer.mlp_site, eps);
        const second = try streams.enter(&g, b.x, &layer.mlp_site, eps);
        c.x.large = c.rows.large;
        const third = try streams.enter(lg, c.x, &layer.mlp_site, eps);
        const own: [3]A = if (try read_trial.productsWith(&g, cfg, experts, first.x, second.x, third.x, c.rows.large)) |all| .{
            all.a,
            all.b,
            if (all.c) |part| joined: {
                ride.joined +%= 1;
                break :joined part;
            } else try ff.experts(lg, cfg, experts, third.x, &c.rows),
        } else .{
            try ff.experts(&g, cfg, experts, first.x, &a.rows),
            try ff.experts(&g, cfg, experts, second.x, &b.rows),
            try ff.experts(lg, cfg, experts, third.x, &c.rows),
        };
        for ([_]*Flow{ a, b }, [_]fast.hc.Entered{ first, second }, own[0..2]) |flow, m, part| {
            const y = try flow.sum(&g, part, m.h, null);
            try flow.pass(0, .{ .h = m.h, .gates = m.gates, .y = y, .norm = layer.mlp_out, .own = m.own });
        }
        try c.fedBy(lg, i, 0, third, own[2]);
    }

    /// Layer `i` as far as its caches. The rows go no further.
    fn cachesOnly(f: *Flow, i: usize) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        const in = try f.append(&lg, i);
        in.held.deinit();
    }

    /// `x` becomes the state of the rows' piece `k`, and nothing holds the state before.
    fn pass(f: *Flow, k: usize, x: streams.Streams) !void {
        const at = if (k == 0) &f.x else &f.more[k - 1];
        const old = at.*;
        at.* = .{ .h = try f.g.keep(x.h), .gates = try f.g.keep(x.gates), .y = try f.g.keep(x.y), .norm = x.norm, .waits = x.waits, .own = x.own };
        for ([_]A{ old.h, old.gates, old.y }) |o| f.g.drop(o);
    }

    /// Whether the launch that reads the next sum waits for it itself: then nothing may stand between the two.
    fn waits(f: *const Flow) bool {
        return f.c.tp.active() and (f.rows.tokens.len == 1 or forms.takes(.inside, f.rows.tokens.len)) and f.link == .waits and f.dt == .bfloat16 and fast.waits.on();
    }

    /// Makes `x.y` an array of the GPU's, if it is a sum that its reader was to wait for: MLX waits for it.
    fn land(f: *Flow) !void {
        if (!f.x.waits) return;
        const y = try facts.landed(f.g, f.x.y, f.x.h, f.x.h);
        f.g.drop(f.x.y);
        f.x.y = y;
        f.x.waits = false;
        fast.waits.used.handed += 1;
    }

    /// The ranks' sum of `part`, for the GPU, which makes `own`. `next` are the matrices it needs behind the sum.
    fn sum(f: *const Flow, g: *Graph, part: A, own: A, next: ?[3]A) !A {
        if (!f.c.tp.active()) return part;
        const full = try f.c.tp.allSum(g, part);
        if (f.link == .hops) {
            const y = try facts.hop(g, full);
            if (f.warms) if (next) |n| if (try fast.ahead.read(g, &n, part)) |words| try kit.mlx_ops.asyncMany(&.{words});
            return y;
        }
        if (f.waits()) {
            fast.waits.used.sums += 1;
            return full;
        }
        const read = if (f.link == .reads) if (next) |n| try fast.ahead.read(g, &n, part) else null else null;
        return facts.landed(g, full, own, read orelse own);
    }
};

const Head = struct {
    pub const Weights = weights.Matrix;
    /// In F32, as the model has it: BF16 logits tie.
    pub fn forward(w: *const Weights, c: *Ctx, x: A) !A {
        const sh = shape(x);
        const own = try w.logits(c.g, try c.g.reshape(x, &.{ -1, sh[2] }));
        return weights.gathered(c.g, c.tp, try c.g.reshape(own, &.{ sh[0], sh[1], -1 }), 2);
    }
};

/// The target's weights; the slices are `a`'s.
pub fn load(a: std.mem.Allocator, r: *const weights.Reader, silent: [3]u32) !Trunk.Weights {
    const cfg = r.cfg;
    const at = "model.layers.{d}.";
    const layers = try a.alloc(Layer, cfg.num_hidden_layers);
    for (layers, 0..) |*l, i| {
        const dense = cfg.mlp_layer_types[i] == .dense;
        l.* = .{
            .attn_site = try streams.read(r, at ++ "hc_attn_layer.hc_pre.hc_", at ++ "input_layernorm.weight", .{i}),
            .attention = try .read(r, i),
            .attn_out = try r.get(at ++ "self_attn.post_proj_norm.weight", .{i}),
            .mlp_site = try streams.read(r, at ++ "hc_mlp_layer.hc_pre.hc_", at ++ "post_attention_layernorm.weight", .{i}),
            .mlp = if (dense) .{ .dense = try .read(r, i) } else .{ .experts = try .read(r, i) },
            .mlp_out = if (dense) try r.get(at ++ "mlp.post_fc2_norm.weight", .{i}) else try r.get(at ++ "mlp.combine_output_norm.weight", .{i}),
        };
    }
    const tables = try a.alloc(engram.Table, cfg.engram_layer_ids.len);
    for (tables, cfg.engram_layer_ids) |*t, id| t.* = try .read(a, r, id);
    return .{
        .cfg = cfg,
        .silent = silent,
        .turns = try facts.turns(r.g, cfg),
        .embed = try r.get("model.embed_tokens.weight", .{}),
        .layers = layers,
        .tables = tables,
        .head_site = try streams.read(r, "model.hc_head.hc_head_", "model.norm.weight", .{}),
        .head = try r.matrix("lm_head", .{}),
    };
}
