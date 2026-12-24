//! Hy4.1-flash's text forward in plain MLX operations. A rank of a pair holds half the heads, inner widths, table rows and vocabulary
//! (`config.cutOf`). The ranks meet in one exchange of Engram rows, two sums a layer, each needing the one before it, and a gather of the
//! logits. Between those both have the same streams, so they choose the same tokens and experts.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const streams = @import("streams.zig");
const attn = @import("attention.zig");
const ff = @import("experts.zig");
const engram = @import("engram.zig");
const Config = @import("../config.zig").Config;

const run = kit.bases.run;
const block = kit.bases.block;
const shape = kit.mlx_ops.shape;
const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = block.Ctx;

const Layer = struct {
    attn_mix: streams.Mixer,
    attn_in: A,
    attention: attn.Attention,
    attn_out: A,
    mlp_mix: streams.Mixer,
    mlp_in: A,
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
        embed: A,
        layers: []const Layer,
        tables: []const engram.Table,
        head_mix: streams.Mixer,
        norm: A,
        head: weights.Linear,
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: A, r: run.Run) !run.Out {
        const cfg = w.cfg;
        const eps = cfg.rms_norm_eps;
        var c = r.ctx(g, shared);
        const masks: attn.Masks = try .build(g, cfg, &c);
        var row = try r.input(g, try g.take(w.embed, ids, 0), ids);
        const kept = try engram.digits(g, ids, row);
        const found: A = if (w.tables.len > 0) try engram.lookup(g, cfg, &c, w.tables, ids) else .{};
        // Nothing before the first table reads its vectors, and the ranks must exchange them ahead of the first sum.
        if (c.tp.active() and w.tables.len > 0) row = try after(g, row, found);
        const silent = try engram.silentRows(g, ids, &w.silent);
        const sh = shape(row);
        var x = try g.broadcast(try g.expandDims(row, 2), &.{ 1, sh[1], @intCast(cfg.hc_mult), sh[2] });
        for (w.layers, 0..) |*l, i| {
            var lg = g.scope();
            defer lg.deinit();
            c.g = &lg;
            c.layer = @intCast(i);
            var h = x;
            for (w.tables, 0..) |*t, n| if (t.at == i) {
                const k: c_int = @intCast(n);
                h = try engram.addedTo(&lg, t, h, try lg.sliceAxis(found, 0, k, k + 1), silent);
            };
            const a = try streams.mixed(&lg, cfg, &l.attn_mix, h);
            const read = try attn.attention(cfg, &l.attention, &c, try lg.rmsNorm(a.row, l.attn_in, eps), masks, kept);
            h = try streams.added(&lg, h, a.post, try lg.rmsNorm(try joined(&c, read, h), l.attn_out, eps));
            const m = try streams.mixed(&lg, cfg, &l.mlp_mix, h);
            const normed = try lg.rmsNorm(m.row, l.mlp_in, eps);
            const out = switch (l.mlp) {
                .dense => |*d| try ff.dense(&lg, d, normed),
                .experts => |*e| try ff.experts(&lg, cfg, e, normed),
            };
            h = try streams.added(&lg, h, m.post, try lg.rmsNorm(try joined(&c, out, h), l.mlp_out, eps));
            g.drop(x);
            x = try g.keep(h);
            try r.capture(g, @intCast(i), x);
            try r.cadence(i, w.layers.len, x);
        }
        c.g = g;
        return r.finish(g, &c, try g.rmsNorm(try streams.collapsed(g, cfg, &w.head_mix, x), w.norm, eps), Head, &w.head);
    }
};

const Head = struct {
    pub const Weights = weights.Linear;
    pub fn forward(w: *const weights.Linear, c: *Ctx, x: A) !A {
        return weights.gathered(c.g, c.tp, try w.forward(c.g, x), 2);
    }
};

/// `x`, computed once `first` is.
fn after(g: *Graph, x: A, first: A) !A {
    const mlx = kit.mlx;
    const xs = mlx.mlx_vector_array_new_value(x);
    defer _ = mlx.mlx_vector_array_free(xs);
    const deps = mlx.mlx_vector_array_new_value(first);
    defer _ = mlx.mlx_vector_array_free(deps);
    var out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_depends(&out, xs, deps));
    return g.call(mlx.mlx_vector_array_get, .{ out, 0 });
}

/// The ranks' F32 parts added up, rounded once to the type of the streams `x`.
fn joined(c: *const Ctx, own: A, x: A) !A {
    return c.g.astype(try c.tp.allSum(c.g, own), kit.mlx_ops.dtype(x));
}

/// Rank `tp`'s weights, moved out of the pack's map `src` into `g`, which holds them for as long as it lives; the slices are `a`'s.
pub fn load(a: std.mem.Allocator, g: *Graph, src: *weights.Pack, cfg: *const Config, silent: [3]u32, tp: weights.Tp) !Trunk.Weights {
    const r: weights.Reader = .{ .g = g, .src = src, .cfg = cfg, .tp = tp };
    const at = "model.layers.{d}.";
    const layers = try a.alloc(Layer, cfg.num_hidden_layers);
    for (layers, 0..) |*l, i| {
        const dense = cfg.mlp_layer_types[i] == .dense;
        l.* = .{
            .attn_mix = try .read(&r, at ++ "hc_attn_layer.hc_pre.hc_", .{i}),
            .attn_in = try r.get(at ++ "input_layernorm.weight", .{i}),
            .attention = try .read(&r, i),
            .attn_out = try r.get(at ++ "self_attn.post_proj_norm.weight", .{i}),
            .mlp_mix = try .read(&r, at ++ "hc_mlp_layer.hc_pre.hc_", .{i}),
            .mlp_in = try r.get(at ++ "post_attention_layernorm.weight", .{i}),
            .mlp = if (dense) .{ .dense = try .read(&r, at ++ "mlp.", .{i}) } else .{ .experts = try .read(&r, i) },
            .mlp_out = if (dense) try r.get(at ++ "mlp.post_fc2_norm.weight", .{i}) else try r.get(at ++ "mlp.combine_output_norm.weight", .{i}),
        };
    }
    const tables = try a.alloc(engram.Table, cfg.engram_layer_ids.len);
    for (tables, cfg.engram_layer_ids) |*t, id| t.* = try .read(a, &r, id);
    return .{
        .cfg = cfg,
        .silent = silent,
        .embed = try r.get("model.embed_tokens.weight", .{}),
        .layers = layers,
        .tables = tables,
        .head_mix = try .read(&r, "model.hc_head.hc_head_", .{}),
        .norm = try r.get("model.norm.weight", .{}),
        .head = try r.linear("lm_head", .{}),
    };
}
