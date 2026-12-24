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
const Config = @import("../config.zig").Config;

const run = kit.bases.run;
const block = kit.bases.block;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;
const A = kit.mlx.mlx_array;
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

pub const Trunk = struct {
    pub const batches_decode = false;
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
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: A, r: run.Run) !run.Out {
        const cfg = w.cfg;
        const eps = streams.epsOf(cfg);
        var c = r.ctx(g, shared);
        const rows: facts.Rows = try .init(g, w.turns, &c);
        defer rows.deinit(g);
        const n: c_int = @intCast(rows.tokens.len);
        var row = try r.input(g, try g.take(w.embed, ids, 0), ids);
        const dt = dtype(row);
        const flat = try g.astype(try g.reshape(ids, &.{n}), .int32);
        const beside: attn.Beside = .{ .ids = try engram.digits(g, flat, dt), .index = try g.a.alloc(A, w.layers.len) };
        defer g.a.free(beside.index);
        const found: A = if (w.tables.len > 0) try engram.lookup(g, cfg, &c, &rows, w.tables, flat) else .{};
        // Nothing before the first table reads its vectors, and the ranks must exchange them ahead of the first sum.
        if (c.tp.active() and w.tables.len > 0) row = try facts.after(g, row, &.{found});
        const silent = try engram.silentRows(g, flat, &w.silent);
        const each = [_]c_int{ n, @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) };
        var x = try streams.settled(g, try g.broadcast(try g.reshape(try g.astype(row, .float32), &.{ n, 1, each[2] }), &each), dt);
        for (w.layers, 0..) |*l, i| {
            var lg = g.scope();
            defer lg.deinit();
            c.g = &lg;
            c.layer = @intCast(i);
            var h = x;
            for (w.tables, 0..) |*t, k| if (t.at == i) {
                const e = try lg.reshape(try lg.sliceAxis(found, 0, @intCast(k), @intCast(k + 1)), shape(found)[1..]);
                h = try streams.settled(&lg, try engram.addedTo(&lg, t, try streams.settle(&lg, h, eps), e, silent, dt), dt);
            };
            const a = try streams.enter(&lg, h, &l.attn_site, eps);
            if (l.attention.index) |*index| beside.index[i] = try g.keep(try indexer.indexRows(cfg, index, &c, &rows, a.x));
            const read = try c.tp.allSum(&lg, try attn.attention(cfg, &l.attention, &c, &rows, &beside, a.x));
            const m = try streams.enter(&lg, .{ .h = a.h, .gates = a.gates, .y = read, .norm = l.attn_out }, &l.mlp_site, eps);
            const own = switch (l.mlp) {
                .dense => |*d| try ff.dense(&lg, d, m.x),
                .experts => |*e| try ff.experts(&lg, cfg, e, m.x),
            };
            const y = try c.tp.allSum(&lg, own);
            const before = x;
            x = .{ .h = try g.keep(m.h), .gates = try g.keep(m.gates), .y = try g.keep(y), .norm = l.mlp_out };
            for ([_]A{ before.h, before.gates, before.y }) |old| g.drop(old);
            if (std.mem.indexOfScalar(u32, r.capture_layers, c.layer) != null) try r.capture(g, c.layer, try lg.reshape(try streams.settle(&lg, x, eps), &.{ r.slots, r.rows, each[1], each[2] }));
            try r.cadence(i, w.layers.len, x.y);
        }
        c.g = g;
        const last = try streams.enter(g, x, &w.head_site, eps);
        return r.finish(g, &c, try g.reshape(last.x, &.{ r.slots, r.rows, each[2] }), Head, &w.head);
    }
};

const Head = struct {
    pub const Weights = weights.Matrix;
    /// In F32, as the model has it: BF16 logits tie.
    pub fn forward(w: *const Weights, c: *Ctx, x: A) !A {
        const sh = shape(x);
        const own = try w.times(c.g, try c.g.astype(try c.g.reshape(x, &.{ -1, sh[2] }), .float32));
        return weights.gathered(c.g, c.tp, try c.g.reshape(own, &.{ sh[0], sh[1], -1 }), 2);
    }
};

/// Rank `tp`'s weights, moved out of the pack's map `src` into `g`, which holds them for as long as it lives; the slices are `a`'s.
pub fn load(a: std.mem.Allocator, g: *Graph, src: *weights.Pack, cfg: *const Config, silent: [3]u32, tp: weights.Tp) !Trunk.Weights {
    const r: weights.Reader = .{ .g = g, .src = src, .cfg = cfg, .tp = tp };
    const at = "model.layers.{d}.";
    const layers = try a.alloc(Layer, cfg.num_hidden_layers);
    for (layers, 0..) |*l, i| {
        const dense = cfg.mlp_layer_types[i] == .dense;
        l.* = .{
            .attn_site = try streams.read(&r, at ++ "hc_attn_layer.hc_pre.hc_", at ++ "input_layernorm.weight", .{i}),
            .attention = try .read(&r, i),
            .attn_out = try r.get(at ++ "self_attn.post_proj_norm.weight", .{i}),
            .mlp_site = try streams.read(&r, at ++ "hc_mlp_layer.hc_pre.hc_", at ++ "post_attention_layernorm.weight", .{i}),
            .mlp = if (dense) .{ .dense = try .read(&r, i) } else .{ .experts = try .read(&r, i) },
            .mlp_out = if (dense) try r.get(at ++ "mlp.post_fc2_norm.weight", .{i}) else try r.get(at ++ "mlp.combine_output_norm.weight", .{i}),
        };
    }
    const tables = try a.alloc(engram.Table, cfg.engram_layer_ids.len);
    for (tables, cfg.engram_layer_ids) |*t, id| t.* = try .read(a, &r, id);
    return .{
        .cfg = cfg,
        .silent = silent,
        .turns = try facts.turns(g, cfg),
        .embed = try r.get("model.embed_tokens.weight", .{}),
        .layers = layers,
        .tables = tables,
        .head_site = try streams.read(&r, "model.hc_head.hc_head_", "model.norm.weight", .{}),
        .head = try r.matrix("lm_head", .{}),
    };
}
