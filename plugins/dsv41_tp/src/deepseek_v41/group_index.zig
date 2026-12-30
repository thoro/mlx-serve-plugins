//! The index work of many users' step, a kind of launch at a time: all pool steps, all key appends, all scores, then all picks. The same launches one
//! user after the other leave the GPU waiting at each user's chain of four. Same words. `DSV41TP_INDEX`, 1 unless set, 0 for none; both Macs must
//! have the same. Plain steps and rounds with drafts of `least` users and more, and the layers of their next step begun early.
//! `DSV41TP_INDEX_LONG`, the same way, for the layers in which a user has more keys than one threadgroup picks from.
//! `DSV41TP_INDEX_SHARED`, 1 unless set, 0 for none: each Mac scores and picks for its own part of the users, and one gather a layer gives both the picks. The work
//! grows with the users' texts, the gather does not. The pools and the keys stay whole on both.

const std = @import("std");
const trial = @import("trial.zig");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("deepseek_v41.zig");
const batch = @import("batch.zig");
const narrow = @import("narrow.zig");
const dkern = @import("decode/decode.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Scope = dsv41.Scope;
const Model = dsv41.Dsv41Model;
const State = dsv41.State;
const attn = dkern.attn;
const idx = dkern.idx_score;
const topk = dkern.topk;

/// The fewest users: 8, 16 and 32 were measured, fewer were not.
pub const least = 8;
const most_rows: usize = batch.max_rows;

/// Bytes of scores a layer's launches make side by side. More users than that take turns.
pub var most_scores: usize = most_scores_default;
pub const most_scores_default = 64 << 20;

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
/// For tests: the layers whose index work went this way.
pub var ran: u32 = 0;

var long_setting = false;
/// The layers with a long user that went this way.
pub var long_ran: u32 = 0;

var shared_setting = false;
/// Scores of a layer, rows times keys, that the Mac with more of them must be spared before the users are dealt out: 60 us at the 87 ps a score that a
/// probe of 8,000 keys gave, against 35 to 50 for a gather.
pub var least_spared: usize = least_spared_default;
pub const least_spared_default = 700_000;
/// The layers whose users were dealt out, and of their scores in thousands: all, and those of the Mac with more.
pub var shared_ran: u32 = 0;
pub var shared_all: u64 = 0;
pub var shared_most: u64 = 0;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_INDEX");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    ran = 0;
}

/// `DSV41TP_INDEX_LONG`, behind `read`. One long user otherwise sends the layer back to user by user for all.
pub fn readLong() u8 {
    const v = std.c.getenv("DSV41TP_INDEX_LONG");
    setLong(false);
    long_setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(long_setting);
}

/// For tests.
pub fn setLong(to: bool) void {
    long_setting = to;
    long_ran = 0;
}

/// `DSV41TP_INDEX_SHARED`, behind `read`.
pub fn readShared() u8 {
    const v = std.c.getenv("DSV41TP_INDEX_SHARED");
    setShared(false);
    shared_setting = narrow.parse(if (v) |p| std.mem.span(p) else "1") catch return unknown;
    return @intFromBool(shared_setting);
}

pub fn setShared(to: bool) void {
    shared_setting = to;
}

pub fn serves(slots: usize) bool {
    return setting and slots >= least;
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

/// The readers of any of `xs` wait for the launches that make all of them. Arrays that are not there stay so.
fn behind(sc: *Scope, xs: []const *A) !void {
    var there: [2 * most_rows]A = undefined;
    var n: usize = 0;
    for (xs) |x| if (x.ctx != null) {
        there[n] = x.*;
        n += 1;
    };
    if (n < 2) return;
    const iv = mlx.mlx_vector_array_new_data(&there, n);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_depends(&ov, iv, iv));
    n = 0;
    for (xs) |x| if (x.ctx != null) {
        var o = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, n), &o);
        n += 1;
    };
}

/// `behind` for the states' own handles.
fn cachesBehind(sc: *Scope, xs: []const *A) !void {
    var now: [2 * most_rows]A = undefined;
    var at: [2 * most_rows]*A = undefined;
    for (xs, now[0..xs.len], at[0..xs.len]) |x, *y, *p| {
        y.* = x.*;
        p.* = y;
    }
    try behind(sc, at[0..xs.len]);
    for (xs, now[0..xs.len]) |x, y| dsv41.hold(x, y);
}

/// A user's rows in a step: rows lo..lo + n, at positions p0..
const User = struct { lo: usize, n: usize, p0: usize };

/// A user's rows that one launch of each kind takes.
const Run = struct {
    lo: usize,
    n: usize,
    p0: usize,
    /// The keys its last row sees.
    keys: usize,
    /// The candidate blocks its rows score alone, none where they score every key.
    cand: A,
    x: A = none,
    begun: topk.Begun = undefined,
    out: topk.Out = undefined,
    /// The rank that scores it, where the users are dealt out.
    owner: usize = 0,

    fn scores(r: *const Run, g: topk.Geom) usize {
        return if (r.cand.ctx != null) g.kb * g.bs else r.keys;
    }

    fn work(r: *const Run, g: topk.Geom) usize {
        return r.n * r.scores(g);
    }
};

const ranks = 2;

/// Gives each run to a rank, the dearest first, to the one with less work so far; both ranks hold the same runs. False: one rank would be spared too
/// little, nothing is dealt.
fn deal(runs: []Run, g: topk.Geom) bool {
    var order: [most_rows]u16 = undefined;
    for (order[0..runs.len], 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u16, order[0..runs.len], .{ runs, g }, struct {
        fn dearer(c: struct { []Run, topk.Geom }, a: u16, b: u16) bool {
            const x, const y = .{ c[0][a].work(c[1]), c[0][b].work(c[1]) };
            return if (x == y) a < b else x > y;
        }
    }.dearer);
    var work: [ranks]usize = @splat(0);
    for (order[0..runs.len]) |i| {
        const to = @intFromBool(work[1] < work[0]);
        runs[i].owner = to;
        work[to] += runs[i].work(g);
    }
    if (@min(work[0], work[1]) < least_spared) return false;
    trial.note(.index_shared);
    shared_ran +%= 1;
    shared_all +%= (work[0] + work[1]) / 1000;
    shared_most +%= @max(work[0], work[1]) / 1000;
    return true;
}

const Layer = struct {
    sc: *Scope,
    m: *Model,
    b: *batch.Step,
    li: usize,
    all: *const dsv41.FusedRows,
    users: []const User,
    g: topk.Geom,
    ratio: usize,

    fn state(l: *const Layer, u: User) *State {
        return l.b.states[u.lo];
    }

    fn cache(l: *const Layer, u: User) *dsv41.LState {
        return &l.state(u).layers[l.li];
    }

    /// The keys this layer reads: its own, or those of the latest layer that has some.
    fn keysOf(l: *const Layer, u: User) *dsv41.Rows {
        return &l.state(u).layers[l.m.latest(l.li, Model.isOwner)].idx_k.?;
    }

    fn seen(l: *const Layer, p: usize) usize {
        return (p + 1) / l.ratio;
    }

    /// Whether this layer makes the candidate blocks the later ones read.
    fn makes(l: *const Layer) bool {
        return l.li == l.m.cfg.dsv41_candidate_source;
    }

    /// The runs of every row of this layer, or null where the index kernels do not take one of them: decided before any state moves, by
    /// what both ranks hold alike. A run past one threadgroup's keys or with candidate blocks goes with the others by a setting of its own.
    fn indexRuns(l: *const Layer, buf: []Run) !?[]Run {
        const q = l.all.iq orelse return null;
        const w = l.all.iw orelse return null;
        const qt = mlx.mlx_array_dtype(q);
        if ((qt != .float32 and qt != .bfloat16) or mlx.mlx_array_dtype(w) != .bfloat16 or mlx.getShape(q).len != 3 or dim(q, 1) != idx.heads or dim(q, 2) != idx.channels) return null;
        const k = &l.m.dec.topk;
        var long = false;
        var n: usize = 0;
        for (l.users) |u| {
            if (l.keysOf(u).dtype != .bfloat16) return null;
            var i: usize = 0;
            while (i < u.n) : (n += 1) {
                const rows = dsv41.picksRun(l.g, l.ratio, u.p0 + i, u.n - i);
                const r = &buf[n];
                r.* = .{ .lo = u.lo + i, .n = rows, .p0 = u.p0 + i, .keys = (u.p0 + i + rows) / l.ratio, .cand = try l.b.runCands(l.sc, u.lo + i, rows) orelse return null };
                i += rows;
                long = long or r.cand.ctx != null or r.keys > @min(l.g.kb * l.g.bs, topk.registers(k));
                if (r.keys > 0 and !topk.serves(l.g, k, rows, r.scores(l.g), r.cand.ctx != null, l.makes())) return null;
            }
        }
        if (long) {
            if (!long_setting) return null;
            if (long_ran == 0) kit.log.info("[dsv41-index] {d} users' index work goes by kind with a long chat among them\n", .{l.users.len});
            long_ran +|= 1;
        }
        return buf[0..n];
    }

    /// A pool step for each user. False, with nothing moved: the kernel declines.
    fn pools(l: *const Layer, out: []idx.Pooled) !bool {
        const comp = l.all.comp orelse return false;
        for (l.users, out) |u, *p| {
            const ls = l.cache(u);
            p.* = try idx.pool(l.sc, l.m, &l.m.dec.idx_score, l.li, try l.sc.slice(comp, 0, u.lo, u.lo + u.n), ls.pend_kv, ls.pend_gate, u.p0) orelse return false;
        }
        return true;
    }

    /// The states take what `pools` made. A verify first notes what a rewind needs.
    fn takePooled(l: *const Layer, made: []idx.Pooled) !void {
        for (l.users, made) |u, *p| {
            const ls = l.cache(u);
            if (l.state(u).verify) |*v| {
                v.mark(l.li, 0, ls);
                if (l.ratio == 2 and u.n > 1) try v.markPooled(l.sc, l.li, try l.sc.slice(l.all.comp.?, 0, u.lo, u.lo + u.n));
            }
            if (l.ratio == 1) continue;
            dsv41.hold(&ls.pend_kv, p.pend_kv);
            dsv41.hold(&ls.pend_gate, p.pend_gate);
        }
        var at: [2 * most_rows]*A = undefined;
        for (made, 0..) |*p, i| at[2 * i ..][0..2].* = .{ &p.comp, &p.idx_k };
        try behind(l.sc, at[0 .. 2 * made.len]);
        var n: usize = 0;
        for (l.users, made) |u, p| {
            const ls = l.cache(u);
            if (p.idx_k.ctx != null) try appendPooled(l.sc, &ls.idx_k.?, p.idx_k, l.b.slots, &ls.idx_storage);
            if (p.comp.ctx != null) try appendPooled(l.sc, &ls.comp.?, p.comp, l.b.slots, &ls.comp_storage);
            for ([_]*const dsv41.Rows{ &ls.comp.?, &ls.idx_k.? }) |r| if (r.place()) |x| {
                at[n] = x;
                n += 1;
            };
        }
        try cachesBehind(l.sc, at[0..n]);
    }

    /// The picks of run `r` are `x`, the blocks its rows leave the later layers `cand`.
    fn keep(l: *const Layer, r: *const Run, x: A, cand: A) !void {
        const b = l.b;
        for (r.lo..r.lo + r.n, 0..) |k, i| {
            dsv41.hold(&b.topks[k], try l.rowOf(r, x, i));
            dsv41.hold(&b.lists[k], none);
            if (l.makes()) dsv41.hold(&b.cands[k], try l.rowOf(r, cand, i));
        }
        dsv41.hold(&b.lists[r.lo], x);
        if (l.makes()) dsv41.hold(&b.run_cands[r.lo], cand);
    }

    fn rowOf(l: *const Layer, r: *const Run, x: A, i: usize) !A {
        return if (r.n == 1 or x.ctx == null) x else l.sc.slice(x, 0, i, i + 1);
    }

    fn picks(l: *const Layer, runs: []Run) !void {
        // The runs whose scores are looked at.
        var n: usize = 0;
        for (runs) |*r| {
            if (r.keys == 0) {
                try l.keep(r, none, none);
                continue;
            }
            if (r.cand.ctx == null) if (try topk.reachPicks(l.sc, l.g, &l.m.dec.topk, r.n, r.keys, r.p0, l.ratio)) |x| {
                try l.keep(r, x, none);
                continue;
            };
            runs[n] = r.*;
            n += 1;
        }
        const kept = runs[0..n];
        if (trial.enabled(.index_shared, shared_setting) and l.m.tp.size == ranks and deal(kept, l.g)) {
            // This rank's own to the front, in their order.
            const own = try l.sc.a.alloc(Run, n);
            defer l.sc.a.free(own);
            var k: usize = 0;
            for (kept) |r| if (r.owner == l.m.tp.rank) {
                own[k] = r;
                k += 1;
            };
            try l.pickAll(own[0..k]);
            try l.join(kept, own[0..k]);
        } else try l.pickAll(kept);
        for (kept) |*r| try l.keep(r, r.out.picks, r.out.cand);
    }

    fn pickAll(l: *const Layer, runs: []Run) !void {
        var lo: usize = 0;
        while (lo < runs.len) {
            var hi = lo;
            var bytes: usize = 0;
            while (hi < runs.len) : (hi += 1) {
                bytes += runs[hi].work(l.g) * @sizeOf(f32);
                if (hi > lo and bytes > most_scores) break;
            }
            try l.pickTogether(runs[lo..hi]);
            lo = hi;
        }
    }

    /// Whether run `r` leaves candidate blocks for the later layers, read off its length as `topk` does.
    fn leaves(l: *const Layer, r: *const Run) bool {
        return l.makes() and r.cand.ctx == null and (r.keys + l.g.bs - 1) / l.g.bs > l.g.kb;
    }

    /// Every run's picks and blocks from the rank that made them: one gather, the picks of a rank's rows in their order, then their blocks, filled up to
    /// the longer part. Behind this layer's queries, so that it stands behind the sums before them on both ranks, one without a run too.
    fn join(l: *const Layer, runs: []Run, own: []const Run) !void {
        const sc = l.sc;
        // Numbers in front of a run's picks, and of its blocks, in its rank's part.
        var picks_at: [ranks]usize = @splat(0);
        var blocks_at: [ranks]usize = @splat(0);
        for (runs) |*r| {
            picks_at[r.owner] += r.n * l.g.k;
            if (l.leaves(r)) blocks_at[r.owner] += r.n * l.g.kb;
        }
        const len = @max(picks_at[0] + blocks_at[0], picks_at[1] + blocks_at[1]);
        var parts: [2 * most_rows + 1]A = undefined;
        var n: usize = 0;
        for ([_]bool{ false, true }) |blocks| for (own) |*r| {
            const x = if (blocks) r.out.cand else r.out.picks;
            if (blocks and !l.leaves(r)) continue;
            if (x.ctx == null) return error.Dsv41TpGroupIndex;
            parts[n] = try sc.reshape(x, &.{-1});
            n += 1;
        };
        const mine = picks_at[l.m.tp.rank] + blocks_at[l.m.tp.rank];
        if (mine < len) {
            parts[n] = try sc.zeros(&.{@intCast(len - mine)}, .int32);
            n += 1;
        }
        const stream = l.all.iq.?;
        const all = try dsv41.tpGather(sc, (try sc.beside(stream, try sc.concat(parts[0..n], 0)))[1]);
        // One node of the GPU's reads it: a launch waits once for every input that comes from the link.
        const both = (try sc.beside(stream, all))[1];
        blocks_at = .{ picks_at[0], len + picks_at[1] };
        picks_at = .{ 0, len };
        for (runs) |*r| {
            r.out = .{ .picks = try l.part(both, &picks_at[r.owner], r.n, l.g.k) };
            if (l.leaves(r)) r.out.cand = try l.part(both, &blocks_at[r.owner], r.n, l.g.kb);
        }
    }

    fn part(l: *const Layer, x: A, at: *usize, rows: usize, width: usize) !A {
        const lo = at.*;
        at.* += rows * width;
        return l.sc.reshape(try l.sc.slice(x, 0, lo, at.*), &.{ @intCast(rows), @intCast(width) });
    }

    /// All scores, then all picks, then the merges of the longest rows.
    fn pickTogether(l: *const Layer, runs: []Run) !void {
        const sc = l.sc;
        const k = &l.m.dec.topk;
        var at: [2 * most_rows]*A = undefined;
        for (runs, at[0..runs.len]) |*r, *x| {
            const st = l.b.states[r.lo];
            const keys = try sc.keep(try st.layers[l.m.latest(l.li, Model.isOwner)].idx_k.?.view(r.keys, sc.s));
            r.x = try idx.scores(sc, &l.m.dec.idx_score, try sc.slice(l.all.iq.?, 0, r.lo, r.lo + r.n), try sc.slice(l.all.iw.?, 0, r.lo, r.lo + r.n), keys, r.p0, l.ratio, if (r.cand.ctx != null) r.cand else null) orelse return error.Dsv41TpGroupIndex;
            x.* = &r.x;
        }
        try behind(sc, at[0..runs.len]);
        var merges = false;
        for (runs, 0..) |*r, i| {
            r.begun = try topk.begin(sc, l.m, k, .{ .scores = r.x, .cand = r.cand, .p0 = r.p0, .ratio = l.ratio, .made = l.makes() }) orelse return error.Dsv41TpGroupIndex;
            merges = merges or r.begun.merge != null;
            at[2 * i ..][0..2].* = r.begun.first();
        }
        try behind(sc, at[0 .. 2 * runs.len]);
        for (runs, 0..) |*r, i| {
            r.out = try r.begun.finish(sc, k);
            at[2 * i ..][0..2].* = .{ &r.out.picks, &r.out.cand };
        }
        if (merges) try behind(sc, at[0 .. 2 * runs.len]);
    }
};

/// For tests: the picks of layer `li`, whose keys are there. False: the step's own loop does it.
pub fn picksOf(sc: *Scope, m: *Model, b: *batch.Step, li: usize, all: *const dsv41.FusedRows) !bool {
    var buf: [most_rows]User = undefined;
    const l: Layer = .{ .sc = sc, .m = m, .b = b, .li = li, .all = all, .users = usersOf(b, &buf), .g = .of(m), .ratio = @max(m.layers[li].ratio, 1) };
    const held = try sc.a.alloc(Run, b.states.len);
    defer sc.a.free(held);
    try l.picks(try l.indexRuns(held) orelse return false);
    ran +%= 1;
    return true;
}

/// What the step's rows read in layer `li`: its pool steps, index picks and window writes, `all` their projections. False, with nothing moved: the
/// step's own loop does it.
pub fn reads(sc: *Scope, m: *Model, b: *batch.Step, li: usize, all: *const dsv41.FusedRows, out: []dsv41.FusedReads) !bool {
    if (!serves(b.slots) or !mlx.streamIsGpu(sc.s) or !kit.mlx_device.naxAvailable()) return false;
    var buf: [most_rows]User = undefined;
    const users = usersOf(b, &buf);
    const ly = &m.layers[li];
    const l: Layer = .{ .sc = sc, .m = m, .b = b, .li = li, .all = all, .users = users, .g = .of(m), .ratio = @max(ly.ratio, 1) };
    // A layer that pools without an index is one the pool kernel declines.
    if (ly.comp != null and ly.idx == null) return false;
    const held = try sc.a.alloc(Run, if (ly.idx != null) b.states.len else 0);
    defer sc.a.free(held);
    const runs = if (ly.idx != null) try l.indexRuns(held) orelse return false else held[0..0];
    var made: [most_rows]idx.Pooled = undefined;
    if (ly.comp != null and !try l.pools(made[0..users.len])) return false;

    // From here on states move.
    if (ly.comp != null) try l.takePooled(made[0..users.len]);
    if (ly.idx != null) {
        try l.picks(runs);
        ran +%= 1;
    }
    const latents = if (ly.ratio > 0) m.latest(li, Model.isKvSource) else 0;
    for (users) |u| {
        for (0..u.n) |r| {
            const rd = &out[u.lo + r];
            rd.* = .{ .fresh = null };
            if (ly.ratio == 0) continue;
            rd.topk = b.topks[u.lo + r];
            const n = l.seen(u.p0 + r);
            if (n > 0 and rd.topk.ctx != null) rd.comp = try sc.keep(try l.state(u).layers[latents].comp.?.view(n, sc.s));
        }
        const list = b.lists[u.lo];
        if (ly.ratio > 0 and list.ctx != null and dim(list, 0) == u.n) out[u.lo].list = list;
        try l.cache(u).win.write(try sc.slice(all.kv, 0, u.lo, u.lo + u.n), u.p0, sc.s);
    }
    return true;
}

/// A recycled buffer can be a page larger than the rounded request. MLX allows
/// one page beyond logical bytes for donation. Only pad a buffer seen moving
/// at fixed capacity, without waiting or keeping a reference across the append.
fn appendPooled(sc: *Scope, r: *dsv41.Rows, x: A, slots: usize, last: *dsv41.LState.Storage) !void {
    if (slots < 20 or !@import("round_forms.zig").on(.pool_pages) or r.dtype != .bfloat16 or
        (r.width != 128 and r.width != 512) or dim(x, 0) == 0) return r.append(x, sc.s);
    const buf = r.array();
    if (buf.ctx == null) return r.append(x, sc.s);
    const cap = dim(buf, 0);
    const per_page = @divExact(16384, r.width * 2);
    const pad = std.mem.alignForward(usize, cap, per_page) - cap;
    if (pad == 0 or !mlx.arrayIsAvailable(buf)) return r.append(x, sc.s);
    const address = @intFromPtr(mlx.mlx_array_data_uint8(buf) orelse return r.append(x, sc.s));
    const moved = last.cap == cap and last.address != address;
    last.* = .{ .address = address, .cap = cap };
    try r.append(x, sc.s);
    if (!moved) return;
    const at = r.place() orelse return;
    if (dim(at.*, 0) != cap) return;
    // Keep every old word for all holders and their views. Only unused capacity grows.
    const spare = try sc.zeros(&.{ @intCast(pad), @intCast(r.width) }, .bfloat16);
    dsv41.hold(at, try sc.concat(&.{ at.*, spare }, 0));
    trial.note(.pool_pages);
}

fn usersOf(b: *const batch.Step, buf: []User) []const User {
    var n: usize = 0;
    var k: usize = 0;
    while (k < b.states.len) : (n += 1) {
        const rows = if (b.states[k].verify) |v| v.rows else 1;
        buf[n] = .{ .lo = k, .n = rows, .p0 = b.at[k] };
        k += rows;
    }
    return buf[0..n];
}

test "dsv41_tp group index: 8 users and more, and none with the setting off" {
    defer set(false);
    for ([_]bool{ false, true }) |x| {
        set(x);
        for (1..batch.max_states + 1) |n| try std.testing.expectEqual(x and n >= 8, serves(n));
    }
}

test "dsv41_tp copies: group pool pages keep a snapshot, rewind and a second writer exact" {
    const forms = @import("round_forms.zig");
    const saved = forms.current();
    defer forms.use(saved);
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    for ([_]usize{ 128, 512 }) |width| {
        const seed = try sc.ones(&.{ 67, @intCast(width) }, .bfloat16);
        const zero = try sc.zeros(&.{ 1, @intCast(width) }, .bfloat16);
        var r: dsv41.Rows = .{ .width = width, .dtype = .bfloat16 };
        defer r.deinit();
        forms.use(0);
        var storage: dsv41.LState.Storage = .{};
        try appendPooled(&sc, &r, seed, 28, &storage);
        try t.expectEqual(67, dim(r.array(), 0));
        var kept = try r.hold(.kept);
        defer kept.deinit();
        forms.set(&.{.pool_pages});
        try appendPooled(&sc, &r, zero, 1, &storage);
        try t.expectEqual(83, dim(r.array(), 0));
        // A non-page capacity alone must not trigger a copy of the chat. A live
        // old view here prevents donation, so the next round has evidence of a move.
        const old = try sc.keep(try r.view(r.used, sc.s));
        try dsv41.evalAll(&.{old});
        try appendPooled(&sc, &r, zero, 28, &storage);
        try t.expectEqual(83, dim(r.array(), 0));
        try dsv41.evalAll(&.{r.array()});
        try t.expect(mlx.mlx_array_data_uint8(old).? != mlx.mlx_array_data_uint8(r.array()).?);
        try appendPooled(&sc, &r, zero, 28, &storage);
        const cap = dim(r.array(), 0);
        try t.expectEqual(0, cap * width * 2 % 16384);
        try t.expect(cap >= 83 and (cap - 83) * width * 2 < 16384);
        try t.expectEqual(70, r.used);
        r.used = 68;
        try appendPooled(&sc, &r, try sc.slice(seed, 0, 0, 1), 28, &storage);
        try t.expectEqual(cap, dim(r.array(), 0));
        var fork = try kept.hold(.live);
        defer fork.deinit();
        var branch: dsv41.LState.Storage = .{};
        try appendPooled(&sc, &fork, zero, 28, &branch);
        for ([_]*const dsv41.Rows{ &kept, &fork, &r }, [_]usize{ 67, 68, 69 }) |rows, n| {
            try t.expectEqual(n, rows.used);
            const v = try sc.keep(try rows.view(n, sc.s));
            const bits = try sc.view(v, .uint16);
            try dsv41.evalAll(&.{bits});
            const p = mlx.mlx_array_data_uint16(bits) orelse return error.NoData;
            for (p[0 .. n * width], 0..) |w, j| try t.expectEqual(@as(u16, if (j / width == 67) 0 else 0x3f80), w);
        }
    }
}
