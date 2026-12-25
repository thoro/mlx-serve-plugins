//! Hy4.1-flash's text forward. A rank of a pair holds half the heads, inner widths, table rows and vocabulary (`config.cutOf`). The ranks meet
//! in one exchange of Engram rows, two sums a layer, each needing the one before it, and a gather of the logits. Between those both have the
//! same streams, so they choose the same tokens and experts.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const streams = @import("streams.zig");
const attn = @import("attention.zig");
const indexer = @import("indexer.zig");
const ff = @import("experts.zig");
const engram = @import("engram.zig");
const drafter = @import("drafter.zig");
const Config = @import("../config.zig").Config;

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
        /// What a forward and the drafter tell each other, if there is one.
        side: ?*drafter.Side = null,
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: A, r: run.Run) !run.Out {
        const cfg = w.cfg;
        const eps = streams.epsOf(cfg);
        var c = r.ctx(g, shared);
        const counts = if (w.side) |side| side.counts else &.{};
        var rows: facts.Rows = try .init(g, w.turns, &c, counts);
        const all = rows;
        defer all.deinit(g);
        const prompt = rows.tokens.len > fast.experts.decode_rows;
        // The ranks' sum of up to 8 rows is over before a layer's matrices are read, so the reading would hold the step up.
        const reads = rows.tokens.len > 8 and !prompt;
        var sent: [ahead]A = @splat(.{});
        const n: c_int = @intCast(rows.tokens.len);
        var row = try r.input(g, try g.take(w.embed, ids, 0), ids);
        const dt = dtype(row);
        const every = try g.astype(try g.reshape(ids, &.{ r.slots, r.rows }), .int32);
        var flat = try g.reshape(every, &.{-1});
        const taken: ?A = if (n < shape(flat)[0]) try rows.within(g, r.rows) else null;
        if (taken) |h| {
            flat = try g.take(flat, h, 0);
            row = try g.take(try g.reshape(row, &.{ -1, @intCast(cfg.hidden_size) }), h, 0);
        }
        const open = try indexer.openRows(cfg, &c, &rows);
        defer g.a.free(open);
        if (submits) try handOver(g, open);
        const beside: attn.Beside = .{ .ids = try engram.digits(g, flat, dt), .index = try g.a.alloc(A, w.layers.len) };
        defer g.a.free(beside.index);
        const found: A = if (w.tables.len > 0) try engram.lookup(g, cfg, &c, w.tables, every, taken) else .{};
        // Nothing before the first table reads its vectors, and the ranks must exchange them ahead of the first sum.
        if (c.tp.active() and w.tables.len > 0) row = try facts.after(g, row, &.{found});
        const silent = try engram.silentRows(g, flat, &w.silent);
        const each = [_]c_int{ n, @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) };
        var x = try streams.settled(g, try g.broadcast(try g.reshape(try g.astype(row, .float32), &.{ n, 1, each[2] }), &each), dt);
        for (w.layers, 0..) |*l, i| {
            {
                var lg = g.scope();
                defer lg.deinit();
                c.g = &lg;
                c.layer = @intCast(i);
                var h = x;
                for (w.tables, 0..) |*t, k| if (t.at == i) {
                    const e = try lg.reshape(try lg.sliceAxis(found, 0, @intCast(k), @intCast(k + 1)), shape(found)[1..]);
                    h = try streams.settled(&lg, try engram.addedTo(&lg, t, try streams.settle(&lg, h, eps), e, silent, dt), dt);
                };
                var a = try streams.enter(&lg, h, &l.attn_site, eps);
                if (l.attention.index) |*index| beside.index[i] = try g.keep(try indexer.indexRows(cfg, index, &c, &rows, open[i * rows.users ..][0..rows.users], a.x));
                const held = try attn.append(cfg, &l.attention, &c, &rows, &beside, a.x);
                defer held.deinit();
                const captures = std.mem.indexOfScalar(u32, r.capture_layers, c.layer) != null;
                if (i + 1 == w.layers.len and r.logits == .last_row and !r.want_hidden and r.slots == 1 and !captures) {
                    // Nothing after the last caches reads the other rows.
                    rows = try all.last(g);
                    a = .{ .x = try facts.lastOf(&lg, a.x), .h = try facts.lastOf(&lg, a.h), .gates = try facts.lastOf(&lg, a.gates) };
                }
                var picked: ?A = null;
                const read = try sum(&lg, c.tp, try attn.attention(cfg, &l.attention, &lg, &rows, &held, a.x, &picked), a.h, if (!reads) null else switch (l.mlp) {
                    .dense => null,
                    .experts => |*e| e.next(),
                });
                if (w.side) |side| if (picked) |p| if (std.mem.indexOfScalar(u32, side.layers, c.layer)) |k| {
                    side.picks[k] = lg.escape(p);
                };
                const m = try streams.enter(&lg, .{ .h = a.h, .gates = a.gates, .y = read, .norm = l.attn_out }, &l.mlp_site, eps);
                const own = switch (l.mlp) {
                    .dense => |*d| try ff.dense(&lg, d, m.x),
                    .experts => |*e| try ff.experts(&lg, cfg, e, m.x, rows.users == rows.tokens.len),
                };
                const y = try sum(&lg, c.tp, own, m.h, if (!reads or i + 1 == w.layers.len) null else w.layers[i + 1].attention.next());
                const old = x;
                x = .{ .h = try g.keep(m.h), .gates = try g.keep(m.gates), .y = try g.keep(y), .norm = l.mlp_out };
                for ([_]A{ old.h, old.gates, old.y }) |o| g.drop(o);
                if (captures) try r.capture(g, c.layer, try lg.reshape(try streams.settle(&lg, x, eps), &.{ r.slots, r.rows, each[1], each[2] }));
            }
            if (!submits) continue;
            // The GPU begins with this layer while the next is built. Not before the layer's scope ends: what that holds MLX can neither free
            // nor write over.
            try kit.mlx_ops.asyncMany(&.{x.y});
            if (prompt) {
                const before = &sent[i % ahead];
                if (before.ctx != null) {
                    try kit.mlx_ops.eval(before.*);
                    g.drop(before.*);
                }
                before.* = try g.keep(x.y);
            }
        }
        c.g = g;
        const last = try streams.enter(g, x, &w.head_site, eps);
        if (w.side) |side| side.hidden = g.escape(last.x);
        return r.finish(g, &c, try g.reshape(last.x, &.{ if (counts.len > 0) 1 else r.slots, -1, each[2] }), Head, &w.head);
    }
};

/// Gives the GPU those of `xs` that are there.
fn handOver(g: *Graph, xs: []const A) !void {
    const there = try g.a.alloc(A, xs.len);
    defer g.a.free(there);
    var n: usize = 0;
    for (xs) |x| if (x.ctx != null) {
        there[n] = x;
        n += 1;
    };
    if (n > 0) try kit.mlx_ops.asyncMany(there[0..n]);
}

/// The ranks' sum of `part`. The GPU, which makes `own`, reads the matrices `next` while it waits.
fn sum(g: *Graph, tp: weights.Tp, part: A, own: A, next: ?[3]A) !A {
    if (!tp.active()) return part;
    const full = try tp.allSum(g, part);
    const read = if (next) |n| try fast.ahead.read(g, &n, part) else null;
    return facts.landed(g, full, own, read orelse own);
}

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
