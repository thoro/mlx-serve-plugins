//! One trunk pass for a plain decode batch or a group of draft blocks. Each rank follows the host's slot order,
//! with each slot's rows together in token order. Each layer sums attention and experts once across the batch,
//! and the output head gathers once. The kernels can split a large batch into smaller launches.
//!
//! Each slot owns its window, pool, index and history. Only those operations run in token order within a slot.
//! Shared weight products can round differently across batch shapes. Both ranks and repeats of the same batch
//! must agree exactly.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const dsv41 = @import("deepseek_v41.zig");
const engram = @import("engram.zig");
const round = @import("round.zig");
const dspark = @import("dspark.zig");
const trace = @import("trace.zig");
const dkern = @import("decode/decode.zig");
const gtwin = @import("decode/gemv_twin.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Model = dsv41.Dsv41Model;
const Scope = dsv41.Scope;
const State = dsv41.State;
const Split = dsv41.Split;

/// The most requests one plain step takes. A group can have more rows, up to a ring's slack per slot.
pub const max_states = 32;
pub const verify_rows = dsv41.RING_SLACK;
const max_rows = @max(max_states, round.max_slots * verify_rows);
/// The most rows the experts' launches and the product twins take; a wider step runs them in near-equal parts.
const launch_rows = @min(dsv41.tp_moe_cap, gtwin.max_rows, dkern.qmv_twin.max_rows);

/// What a step over several requests launches that one request's step does not.
pub const Kernels = struct {
    /// `dkern.wo_a` with a position a row.
    wo_a: ?mlx.mlx_fast_metal_kernel = null,
    /// MLX's one-row mxfp8 product over several rows; null where this GPU's words are not MLX's (`twinAgrees`).
    twin: ?dkern.qmv_twin.Twin = null,
    /// `DSV41TP_PROFILE` on rank 0, for steps over several requests; null: no clock, no wait.
    trace: ?trace.Trace = null,

    pub fn init(gpa: std.mem.Allocator, m: *const Model) !Kernels {
        var k: Kernels = .{ .wo_a = try dkern.wo_a.buildRows() };
        errdefer k.deinit();
        k.twin = try dkern.qmv_twin.Twin.build();
        const on = try twinAgrees(gpa, m, &k.twin.?);
        if (!on) {
            k.twin.?.deinit();
            k.twin = null;
        }
        log.info("[dsv41_tp] batched decode: up to {d} requests a step, wo_b {s}\n", .{ max_states, if (on) "in one launch" else "a row at a time" });
        if (m.tp.rank == 0 and trace.wanted(if (std.c.getenv("DSV41TP_PROFILE")) |v| std.mem.span(v) else null)) {
            k.trace = .{};
            log.info("[dsv41_tp] DSV41TP_PROFILE: every second batched step waits at each stage, so it is slower\n", .{});
        }
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.wo_a) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.twin) |*t| t.deinit();
        k.* = .{};
    }
};

/// Whether `twin` gives every row of a call the bytes MLX gives that row alone, asked of the first layer's `wo_b` at each
/// row count it has a kernel for. MLX picks its one-row kernel by GPU and version, so the load asks rather than assumes.
fn twinAgrees(gpa: std.mem.Allocator, m: *const Model, twin: *const dkern.qmv_twin.Twin) !bool {
    const l = &m.layers[0].wo_b;
    if (!isMxfp8(l) or m.act != .bfloat16) return false;
    const k: usize = 4 * dim(l.w, 1);
    const vals = try gpa.alloc(f32, launch_rows * k);
    defer gpa.free(vals);
    var rnd: std.Random.DefaultPrng = .init(1);
    // Over 16 binary orders, so that a row's sum rounds: sums of like values come out exact in any order of adding.
    for (vals) |*v| v.* = (2 * rnd.random().float(f32) - 1) * @exp2(-16 * rnd.random().float(f32));
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const x = try sc.astype(try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ launch_rows, ci(k) }, 2, .float32)), .bfloat16);
    const each = try eachRow(&sc, l, x);
    for (dkern.qmv_twin.served_variants) |v| {
        const y = try sc.keep(try twin.linear(sc.s, try sc.slice(x, 0, 0, v.nr), l.w, l.s) orelse return false);
        if (!try sameBytes(y, try sc.slice(each, 0, 0, v.nr), &sc)) return false;
    }
    return true;
}

fn sameBytes(a: A, b: A, sc: *Scope) !bool {
    const eq = try sc.keep(blk: {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_equal(&o, try sc.view(a, .uint16), try sc.view(b, .uint16), false, sc.s));
        break :blk o;
    });
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

fn isMxfp8(l: *const dsv41.Lin) bool {
    return l.s.ctx != null and l.b.ctx == null and l.qp.mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32;
}

/// `l` over `x`, a row a request, each row the words `l.apply` gives it alone.
fn rowWords(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A) !A {
    var ys: [max_rows]A = undefined;
    var i: usize = 0;
    while (cut(dim(x, 0), launch_rows, i)) |r| : (i += 1) ys[i] = try launchWords(sc, m, l, try sc.slice(x, 0, r[0], r[1]));
    return sc.concat(ys[0..i], 0);
}

fn launchWords(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A) !A {
    if (l.s.ctx == null) {
        if (try gtwin.linear(sc.s, x, l.w)) |y| return sc.keep(y);
    } else if (isMxfp8(l)) if (m.batch.twin) |*t| if (try t.linear(sc.s, x, l.w, l.s)) |y| return sc.keep(y);
    return eachRow(sc, l, x);
}

fn eachRow(sc: *Scope, l: *const dsv41.Lin, x: A) !A {
    var ys: [max_rows]A = undefined;
    const n = dim(x, 0);
    for (ys[0..n], 0..) |*y, k| y.* = try l.apply(sc, try row(sc, x, k));
    return sc.concat(ys[0..n], 0);
}

fn row(sc: *Scope, x: A, k: usize) !A {
    return sc.slice(x, 0, k, k + 1);
}

fn splitRows(sc: *Scope, sp: *const Split, lo: usize, hi: usize) !Split {
    return .{ .pre = try sc.slice(sp.pre, 0, lo, hi), .post = try sc.slice(sp.post, 0, lo, hi), .comb = try sc.slice(sp.comb, 0, lo, hi) };
}

fn joinSplits(sc: *Scope, parts: []const Split) !Split {
    var out: Split = undefined;
    inline for (.{ "pre", "post", "comb" }) |f| {
        var xs: [max_rows]A = undefined;
        for (parts, xs[0..parts.len]) |p, *x| x.* = @field(p, f);
        @field(out, f) = try sc.concat(xs[0..parts.len], 0);
    }
    return out;
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Part `i` of `n` rows cut into near-equal runs of at most `most`; null past the last.
fn cut(n: usize, most: usize, i: usize) ?[2]usize {
    const parts = (n + most - 1) / most;
    return if (i < parts) .{ i * n / parts, (i + 1) * n / parts } else null;
}

/// What crosses layers in a step: every row of the stream and its mix in one array each (`sp`, one span for the
/// batch), and the picks each row's layers hand down.
const Step = struct {
    /// Row k is `states[k]`'s token at position `at[k]`.
    states: []const *State,
    at: []const usize,
    sp: *const dsv41.Spans,
    /// A verify's main rows at each of the drafter's target layers.
    targets: usize = 0,
    main: [8]A = @splat(none),
    /// Set in a step that waits at its stages.
    trace: ?*trace.Trace = null,
    topks: [max_rows]A = @splat(none),
    cands: [max_rows]A = @splat(none),

    fn deinit(b: *Step) void {
        for (b.topks[0..b.states.len], b.cands[0..b.states.len]) |*t, *c| {
            dsv41.hold(t, none);
            dsv41.hold(c, none);
        }
        for (&b.main) |*x| dsv41.hold(x, none);
    }

    /// Row k is about to enter layer `li`'s state: a verify notes what a rewind to that row needs.
    fn enter(b: *const Step, li: usize, k: usize) void {
        const st = b.states[k];
        if (st.verify) |*v| v.mark(li, b.at[k] - v.n0, &st.layers[li]);
    }

    /// Slice each slot's target rows before finish can commit any prefix to its stage windows.
    fn saveMain(b: *const Step, sc: *Scope) !void {
        const all = try sc.concat(b.main[0..b.targets], -1);
        var lo: usize = 0;
        while (lo < b.states.len) {
            const st = b.states[lo];
            const v = &st.verify.?;
            const hi = lo + v.rows;
            if (st.ds.len > 0) dsv41.hold(&v.main, if (v.rows == b.states.len) all else try sc.slice(all, 0, lo, hi));
            lo = hi;
        }
    }

    /// `stage` ends: its arrays `xs` are waited for and the time since the last stage is its own. Nothing in an untraced step.
    fn lap(b: *const Step, stage: trace.Stage, xs: anytype) !void {
        const t = b.trace orelse return;
        const gpa = b.states[0].gpa;
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        try dsv41.collectArrays(gpa, &ev, xs);
        if (ev.items.len > 0) try dsv41.evalAll(ev.items);
        t.lap(stage, trace.now());
    }

    /// The laps of layer `li`'s state work, every request's together: building its graphs (no wait), then each part.
    fn lapStates(b: *const Step, li: usize) !void {
        if (b.trace == null) return;
        try b.lap(.state_graph, .{});
        const N = b.states.len;
        var win: [max_rows]dsv41.Ring = undefined;
        var pooled: [max_rows]struct { ?dsv41.Rows, ?dsv41.Rows, A, A } = undefined;
        for (b.states, win[0..N], pooled[0..N]) |st, *w, *p| {
            const ls = &st.layers[li];
            w.* = ls.win;
            p.* = .{ ls.comp, ls.idx_k, ls.pend_kv, ls.pend_gate };
        }
        try b.lap(.win, win[0..N]);
        try b.lap(.compress, pooled[0..N]);
        try b.lap(.index, .{ b.topks[0..N], b.cands[0..N] });
    }

    fn shared(b: *const Step, k: usize) dsv41.Shared {
        return .{ .topk = b.topks[k], .cand = b.cands[k] };
    }

    fn keep(b: *Step, k: usize, sh: *const dsv41.Shared) void {
        dsv41.hold(&b.topks[k], sh.topk);
        dsv41.hold(&b.cands[k], sh.cand);
    }
};

/// `ids[k]` forwarded at `states[k]`'s end, for each k: the rows' logits `[N, vocab]` f32 in that order (caller frees). N is
/// 1..`max_states`, no state twice; the requests draft no more. After an error the states are not usable: some layers hold the token and some do not.
pub fn step(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32) !A {
    const N = states.len;
    if (N < 1 or N > max_states or ids.len != N) return error.Dsv41BatchWidth;
    for (states, 0..) |st, k| {
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        if (std.mem.indexOfScalar(*State, states[0..k], st) != null) return error.Dsv41BatchState;
    }
    // Only the plain fallback goes through this entry. A one-row member of a group goes through
    // verify, so even a tick with no drafts keeps its stage windows current.
    for (states) |st| st.stopDrafting();
    return run(m, gpa, states, ids);
}

pub const Block = struct { st: *State, ids: []const u32 };

/// Open one verify per slot. The trunk sees one contiguous batch. Each caller-owned logits handle
/// covers just its block, and each state keeps just its own rewind marks until settle.
pub fn verify(m: *Model, gpa: std.mem.Allocator, blocks: []const Block, logits: []A) !void {
    if (blocks.len == 0 or blocks.len > round.max_slots or blocks.len != logits.len) return error.Dsv41BatchWidth;
    var states: [max_rows]*State = undefined;
    var ids: [max_rows]u32 = undefined;
    var n: usize = 0;
    for (blocks) |block| {
        const st = block.st;
        const rows = block.ids.len;
        if (rows == 0 or rows > verify_rows) return error.Dsv41BatchWidth;
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        if (st.verify != null) return error.Dsv41BatchState;
        const pend = try st.gpa.alloc(A, m.n_layers * rows * 2);
        @memset(pend, none);
        st.verify = .{ .n0 = st.n, .rows = rows, .pend = pend };
        @memset(states[n..][0..rows], st);
        @memcpy(ids[n..][0..rows], block.ids);
        n += rows;
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const all = try sc.keep(try run(m, gpa, states[0..n], ids[0..n]));
    var lo: usize = 0;
    for (blocks, logits) |block, *out| {
        const hi = lo + block.ids.len;
        out.* = if (blocks.len == 1) all else try sc.slice(all, 0, lo, hi);
        lo = hi;
    }
    for (logits) |*out| out.* = sc.out(out.*);
}

fn run(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32) !A {
    const N = states.len;
    const tr: ?*trace.Trace = if (m.batch.trace) |*t| if (states[0].verify == null) t else null else null;
    logTrace(tr, N);
    const waits = if (tr) |t| t.begin(N, trace.now()) else false;
    var at: [max_rows]usize = undefined;
    var targets: usize = 0;
    for (at[0..N], states, 0..) |*p, st, k| {
        p.* = if (k > 0 and st == states[k - 1]) at[k - 1] + 1 else st.n;
        if (st.ds.len > 0) targets = m.dspark.?.targets.len;
    }

    // Every request's n-grams off its own history, read and exchanged as one grid.
    const cols: usize = if (m.hash) |*h| h.cols() else 0;
    const eng_ids = try gpa.alloc(u32, N * m.engrams.len * cols);
    defer gpa.free(eng_ids);
    for (states, 0..) |st, k| {
        const mine = try dsv41.engramIds(m, gpa, st, ids[k..][0..1]);
        defer gpa.free(mine);
        @memcpy(eng_ids[k * mine.len ..][0..mine.len], mine);
    }
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    for (m.engrams, tables[0..m.engrams.len]) |*e, *t| t.* = &e.table;
    const prefetch: ?*engram.Prefetch = if (m.engrams.len > 0) try .start(gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = N, .ids = eng_ids }}, cols, N) else null;
    defer if (prefetch) |pf| pf.finish();
    var flight: dsv41.EngramFlight = .{ .layers = m.engrams };
    defer flight.deinit();

    var held: [4]A = @splat(none);
    defer for (&held) |*x| dsv41.hold(x, none);
    var sp = dsv41.spansOf(&held, 1, N, N, 0);
    sp.eng_ids = eng_ids;
    sp.ncols = cols;
    sp.prefetch = prefetch;
    sp.flight = &flight;
    var b: Step = .{ .states = states, .at = at[0..N], .sp = &sp, .targets = targets, .trace = if (waits) tr else null };
    defer b.deinit();
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const emb = try m.embed.rows(&sc, try sc.ints(@ptrCast(ids), &.{ci(N)}), m.act);
        dsv41.hold(&sp.xs[0], try sc.broadcast(try sc.expand(emb, 1), &.{ ci(N), ci(m.cfg.dsv4_hc_mult), ci(m.cfg.hidden_size) }));
        dsv41.hold(&sp.pres[0], try dsv41.onehotPre(&sc, m, N));
    }
    try b.lap(.setup, .{ sp.xs[0], sp.pres[0] });

    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    for (0..m.n_layers) |li| {
        try sp.sendEngram(li);
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try layer(&sc, m, &b, li);
        // As one request's step: each layer goes to the GPU as it is built.
        ev.clearRetainingCapacity();
        try ev.appendSlice(gpa, &.{ sp.xs[0], sp.pres[0] });
        for (states, b.topks[0..N], b.cands[0..N], 0..) |st, t, c, k| {
            for ([_]A{ t, c }) |x| if (x.ctx != null) try ev.append(gpa, x);
            if (k + 1 == N or states[k + 1] != st) try dsv41.appendLayerState(gpa, &ev, &st.layers[li]);
        }
        try dsv41.asyncEvalAll(ev.items);
    }

    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var parts: [max_rows]A = undefined;
    for (parts[0..N], 0..) |*p, k| p.* = try dsv41.headOf(&sc, m, try dsv41.hcCollapse(&sc, try row(&sc, sp.xs[0], k), try row(&sc, sp.pres[0], k)));
    const logits = try dsv41.headJoin(&sc, m, try sc.concat(parts[0..N], 0));
    try dsv41.asyncEvalAll(&.{logits});
    try b.lap(.head, logits);
    if (tr) |t| t.end(trace.now());
    logTrace(tr, N);
    for (states) |st| st.n += 1;
    if (targets > 0) try b.saveMain(&sc);
    return sc.out(logits);
}

fn logTrace(tr: ?*trace.Trace, next: usize) void {
    var buf: [512]u8 = undefined;
    if (tr) |t| if (t.due(next)) log.info("{s}\n", .{t.line(&buf)});
}

/// Layer `li` over every request's row: `dsv41.block` with its two sums joined.
fn layer(sc: *Scope, m: *Model, b: *Step, li: usize) !void {
    const ly = &m.layers[li];
    const sp = b.sp;
    const x = try engramIn(sc, m, sp, li);
    try b.lap(.span_in, x);
    if (b.targets > 0) if (m.dspark.?.target(li)) |t| {
        var xs: [max_rows]A = undefined;
        for (xs[0..sp.L], 0..) |*o, k| o.* = try dspark.mainRow(sc, m, try row(sc, x, k));
        dsv41.hold(&b.main[t], try sc.concat(xs[0..sp.L], 0));
    };
    var sa: Split = undefined;
    const ao = try fusedAttention(sc, m, b, li, x, &sa) orelse try rowAttention(sc, m, b, li, x, &sa);
    try b.lap(.attn_out, ao);
    const attended = try dsv41.tpDecodeSum(sc, m, ao);
    try b.lap(.attn_sum, attended);
    const p = try ffnIn(sc, m, li, x, attended, &sa);
    try b.lap(.ffn_pre, p);
    const experts = try expertRows(sc, m, ly, p[4..7], launch_rows) orelse (try expertRows(sc, m, ly, p[4..7], 1)).?;
    try b.lap(.experts, experts);
    const mixed = try dsv41.tpDecodeSum(sc, m, experts);
    try b.lap(.moe_sum, mixed);
    dsv41.hold(&sp.xs[0], try dsv41.hcExpand(sc, p[0], mixed, &.{ .pre = p[1], .post = p[2], .comb = p[3] }));
    dsv41.hold(&sp.pres[0], p[1]);
    try b.lap(.hc_expand, sp.xs[0]);
}

/// This rank's experts over every row's normed input, routes and weights `h`, at most `most` rows a launch; null where the
/// fused kernels decline several rows.
fn expertRows(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: *const [3]A, most: usize) !?A {
    var ys: [max_rows]A = undefined;
    var i: usize = 0;
    while (cut(dim(h[0], 0), most, i)) |r| : (i += 1) {
        var part: [3]A = undefined;
        for (h, &part) |x, *o| o.* = try sc.slice(x, 0, r[0], r[1]);
        ys[i] = try dsv41.moeFused(sc, m, ly, part[0], part[1], part[2]) orelse
            if (most > 1) return null else try dsv41.moePartial(sc, m, ly, part[0], part[1], part[2]);
    }
    return try sc.concat(ys[0..i], 0);
}

/// The stream entering layer `li`, its Engram write in it (`dsv41.spanIn`).
fn engramIn(sc: *Scope, m: *const Model, sp: *const dsv41.Spans, li: usize) !A {
    for (m.engrams, 0..) |*e, ek| if (e.layer == li) {
        const rows = try sc.reshape(try dsv41.prefetchedEngram(sc, sp, e, ek, 0), &.{ ci(sp.L), -1 });
        return dsv41.engramGate(sc, m, e.qk, sp.xs[0], try rowWords(sc, m, &e.wkv, try sc.astype(rows, m.act)));
    };
    return sp.xs[0];
}

/// This rank's attention output of every row on the fused decode kernels (`dsv41.blockFused`), `sa` the mixes' split; null
/// (no state moved) where they decline the layer.
fn fusedAttention(sc: *Scope, m: *Model, b: *Step, li: usize, x: A, sa: *Split) !?A {
    const kp = &(m.dec.in_proj orelse return null);
    const kq = m.dec.wq_b orelse return null;
    const ly = &m.layers[li];
    const N = b.states.len;
    var rows: [max_rows]dsv41.FusedRows = undefined;
    var sas: [max_rows]Split = undefined;
    var ins: [max_rows]dkern.in_proj.Out = undefined;
    var i: usize = 0;
    while (cut(N, dkern.max_rows, i)) |r| : (i += 1) {
        const lo, const hi = r;
        var pos: [dkern.max_rows]i32 = undefined;
        for (b.at[lo..hi], pos[0 .. hi - lo]) |n, *p| p.* = @intCast(n);
        const a = try dkern.in_proj.run(sc, kp, m, ly, try sc.slice(x, 0, lo, hi), try sc.slice(b.sp.pres[0], 0, lo, hi)) orelse return null;
        const w = try dkern.wq_b.run(sc, m, kq, ly, li, a.qa, a.kv, a.z, try sc.ints(pos[0 .. hi - lo], &.{ci(hi - lo)})) orelse return null;
        ins[i] = a;
        sas[i] = w.sa;
        for (rows[lo..hi], 0..) |*o, k| o.* = .{
            .q = try row(sc, w.q, k),
            .kv = try row(sc, w.kv_row, k),
            .comp = if (a.comp) |c| try row(sc, c, k) else null,
            .iw = if (a.iw) |c| try row(sc, c, k) else null,
            .iq = if (w.q_idx) |c| try row(sc, c, k) else null,
        };
    }
    try b.lap(.in_proj, ins[0..i]); // every launch of a kind together, as untraced
    try b.lap(.wq_b, .{ rows[0..N], sas[0..i] });
    sa.* = try joinSplits(sc, sas[0..i]);
    var reads: [max_rows]dsv41.FusedReads = undefined;
    for (b.states, rows[0..N], reads[0..N], 0..) |st, *rw, *rd, k| {
        var sh = b.shared(k);
        b.enter(li, k);
        rd.* = try dsv41.fusedReads(sc, m, st, li, rw, b.at[k], &sh);
        b.keep(k, &sh);
    }
    try b.lapStates(li);
    if (try joinedOut(sc, m, b, li, rows[0..N], reads[0..N])) |ao| return ao;
    var ys: [max_rows]A = undefined;
    for (ys[0..N], b.states, 0..) |*y, st, k| y.* = try dsv41.fusedAttnOut(sc, m, st, li, &rows[k], b.at[k], reads[k]);
    return try sc.concat(ys[0..N], 0);
}

/// `dsv41.fusedAttnOut` of every row with `wo_a`'s and `wo_b`'s weights read once for several: each request's scores on their
/// own, then runs of neighbours whose keys were cut into the same number of splits. Null where a launch declines.
fn joinedOut(sc: *Scope, m: *const Model, b: *const Step, li: usize, rows: []const dsv41.FusedRows, reads: []const dsv41.FusedReads) !?A {
    const ka = m.dec.attn orelse return null;
    const kw = m.batch.wo_a orelse return null;
    const ly = &m.layers[li];
    const states = b.states;
    var parts: [max_rows]dkern.attn.Partials = undefined;
    for (states, b.at, rows, reads, parts[0..states.len]) |st, n, rw, rd, *p|
        p.* = try dsv41.tailPartials(sc, m, ka, rw.q, st.layers[li].win, rd.fresh, rd.comp, rd.topk, n, dsv41.attnScale(m)) orelse return null;
    try b.lap(.attn, parts[0..states.len]);
    var oas: [max_rows]A = undefined;
    var n: usize = 0;
    var lo: usize = 0;
    while (lo < states.len) : (n += 1) {
        var hi = lo + 1;
        while (hi < states.len and hi - lo < dkern.wo_a.lone_rows and parts[hi].splits == parts[lo].splits) hi += 1;
        var pos: [dkern.wo_a.lone_rows]i32 = undefined;
        for (b.at[lo..hi], pos[0 .. hi - lo]) |at, *p| p.* = @intCast(at);
        var joined: [3]A = undefined;
        inline for (.{ "acc", "m", "l" }, &joined) |f, *j| {
            var xs: [dkern.wo_a.lone_rows]A = undefined;
            for (parts[lo..hi], xs[0 .. hi - lo]) |p, *o| o.* = @field(p, f);
            j.* = try sc.concat(xs[0 .. hi - lo], 0);
        }
        oas[n] = try dkern.wo_a.apply(sc, m, ly, kw, dsv41.ropeFor(m, li).inv, try sc.ints(pos[0 .. hi - lo], &.{ci(hi - lo)}), joined[0], joined[1], joined[2]) orelse return null;
        lo = hi;
    }
    return try rowWords(sc, m, &ly.wo_b, try sc.concat(oas[0..n], 0));
}

/// `fusedAttention` where the fused kernels decline: each request's row through the one-row step's compiled stretches.
fn rowAttention(sc: *Scope, m: *Model, b: *Step, li: usize, x: A, sa: *Split) !A {
    var ys: [max_rows]A = undefined;
    var sas: [max_rows]Split = undefined;
    const N = b.states.len;
    for (b.states, ys[0..N], sas[0..N], 0..) |st, *y, *s, k| {
        var a: [4]A = undefined; // the attention's pre, post, comb; its input
        try dsv41.runRegion(sc, m, li, .attn_in, &.{ try row(sc, x, k), try row(sc, b.sp.pres[0], k) }, &a);
        s.* = .{ .pre = a[0], .post = a[1], .comb = a[2] };
        var sh = b.shared(k);
        b.enter(li, k);
        y.* = try dsv41.attentionPart(sc, m, st, li, a[3], b.at[k], &sh, null);
        b.keep(k, &sh);
    }
    sa.* = try joinSplits(sc, sas[0..N]);
    return sc.concat(ys[0..N], 0);
}

/// `dsv41.ffnPre` of every row: several a launch on `ffnPreOne`, else a row at a time.
fn ffnIn(sc: *Scope, m: *const Model, li: usize, x: A, ao: A, sa: *const Split) ![7]A {
    const N = dim(x, 0);
    var parts: [max_rows][7]A = undefined;
    for ([_]usize{ dsv41.ffn_pre_counter_words, 1 }) |most| {
        var i: usize = 0;
        while (cut(N, most, i)) |r| : (i += 1) {
            const lo, const hi = r;
            const xr = try sc.slice(x, 0, lo, hi);
            const ar = try sc.slice(ao, 0, lo, hi);
            const sr = try splitRows(sc, sa, lo, hi);
            if (most == 1) try dsv41.ffnPre(sc, m, li, xr, ar, &sr, &parts[i]) else if (!try dsv41.ffnPreOne(sc, m, &m.layers[li], xr, ar, &sr, &parts[i])) break;
        } else {
            var out: [7]A = undefined;
            for (&out, 0..) |*o, j| {
                var xs: [max_rows]A = undefined;
                for (parts[0..i], xs[0..i]) |p, *v| v.* = p[j];
                o.* = try sc.concat(xs[0..i], 0);
            }
            return out;
        }
    }
    unreachable;
}

test "dsv41_tp batch: a step's rows are cut into near-equal runs, every row in one" {
    const t = std.testing;
    for (1..max_rows + 1) |n| for ([_]usize{ 1, 3, 6, 8 }) |most| {
        var at: usize = 0;
        var i: usize = 0;
        while (cut(n, most, i)) |r| : (i += 1) {
            try t.expectEqual(at, r[0]);
            try t.expect(r[1] > r[0] and r[1] - r[0] <= most);
            at = r[1];
        }
        try t.expectEqual(n, at);
    };
}

extern "c" fn _mlx_array_is_available(res: *bool, x: A) c_int;

test "dsv41_tp trace: a stage's arrays are evaluated in a traced step only" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var st: State = .{ .gpa = std.testing.allocator, .layers = &.{} };
    var t: trace.Trace = .{};
    for ([_]?*trace.Trace{ null, &t }) |tr| {
        const b: Step = .{ .states = &.{&st}, .at = &.{0}, .sp = undefined, .trace = tr };
        const x = try sc.add(try sc.f(1), try sc.f(2));
        try b.lap(.experts, .{ @as([]const A, &.{x}), @as(?A, null) });
        var ready = false;
        try mlx.check(_mlx_array_is_available(&ready, x));
        try std.testing.expectEqual(tr != null, ready);
    }
}

test "dsv41_tp group: pooling marks and target rows start over at each slot" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.s = s;
    m.act = .float32;
    m.n_layers = 1;
    m.cfg = .{ .head_dim = 4, .sliding_window = 4 };
    var stages: [1]dsv41.Layer = undefined;
    m.dspark = .{ .stages = &stages, .targets = &.{0}, .block = 3, .heads = undefined };
    var a = try dsv41.initState(&m, t.allocator);
    defer a.deinit();
    var b = try dsv41.initState(&m, t.allocator);
    defer b.deinit();
    const states = [_]*State{ &a, &a, &a, &b, &b };
    var batch_step: Step = .{ .states = &states, .at = &.{ 12, 13, 14, 5, 6 }, .targets = 1, .sp = undefined };
    defer batch_step.deinit();
    const main = try sc.ints(&.{ 11, 12, 13, 41, 42 }, &.{ 5, 1 });
    dsv41.hold(&batch_step.main[0], main);
    for ([_]*State{ &a, &b }, [_]usize{ 12, 5 }, [_]usize{ 3, 2 }) |st, pos, rows| {
        const pend = try t.allocator.alloc(A, 2 * rows);
        @memset(pend, none);
        st.verify = .{ .n0 = pos, .rows = rows, .pend = pend };
        st.n = pos + rows;
    }
    for (states, 0..) |st, k| {
        dsv41.hold(&st.layers[0].pend_kv, try sc.i(ci(k + 1)));
        batch_step.enter(0, k);
    }
    try batch_step.saveMain(&sc);
    for ([_]*State{ &a, &b }, [_][]const i32{ &.{ 11, 12, 13 }, &.{ 41, 42 } }, [_]usize{ 2, 1 }) |st, want, keep| {
        const x = st.verify.?.main;
        try mlx.check(mlx.mlx_array_eval(x));
        try t.expectEqualSlices(i32, want, mlx.mlx_array_data_int32(x).?[0..want.len]);
        // The real stage projection is Metal-only. Check the restored pooling state on CPU.
        dsv41.hold(&st.verify.?.main, none);
        try st.settle(&m, keep);
        var value: i32 = undefined;
        try mlx.check(mlx.mlx_array_item_int32(&value, st.layers[0].pend_kv));
        try t.expectEqual(if (st == &a) @as(i32, 3) else 5, value);
    }
}
