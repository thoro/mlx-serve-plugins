//! Attention over a cache of latent rows. `kv_b` would turn a latent into every head's key and value; here it is applied to the queries and
//! to the weighted sums of latents instead, which is the same product and needs nothing per head and cached token but a score.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const indexer = @import("indexer.zig");
const Config = @import("../config.zig").Config;

const mlx = kit.mlx;
const kv = kit.bases.kv;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const Linear = weights.Linear;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;

/// `keys` and `values`: this rank's heads' rows of `kv_b`, latent to key and latent to value.
pub const Attention = struct {
    q_a: Linear,
    q_norm: A,
    q_b: Linear,
    kv_a: Linear,
    kv_norm: A,
    keys: weights.Bank,
    values: weights.Bank,
    gate: Linear,
    /// `[heads, 1, 1]`: the score of a key that every row has and whose value is zero.
    sink: A,
    out: Linear,
    index: ?indexer.Indexer,

    pub fn read(r: *const Reader, i: usize) !Attention {
        const cfg = r.cfg;
        const at = "model.layers.{d}.self_attn.";
        const n: c_int = @intCast(cfg.heads(i) / r.tp.world_size);
        const both = try r.bank(at ++ "kv_b_proj", at ++ "kv_b_proj.weight", .{i}, n);
        const nope: c_int = @intCast(cfg.qk_nope_head_dim);
        return .{
            .q_a = try r.linear(at ++ "q_a_proj", .{i}),
            .q_norm = try r.get(at ++ "q_a_layernorm.weight", .{i}),
            .q_b = try r.linear(at ++ "q_b_proj", .{i}),
            .kv_a = try r.linear(at ++ "kv_a_proj_with_mqa", .{i}),
            .kv_norm = try r.get(at ++ "kv_a_layernorm.weight", .{i}),
            .keys = try both.rows(r, 0, nope),
            .values = try both.rows(r, nope, nope + @as(c_int, @intCast(cfg.v_head_dim))),
            .gate = try r.linear(at ++ "linear_gate", .{i}),
            .sink = try r.g.reshape(try r.get(at ++ "learnable_sink_param", .{i}), &.{ n, 1, 1 }),
            .out = try r.linear(at ++ "o_proj", .{i}),
            .index = if (cfg.indexed(i)) try .read(r, i) else null,
        };
    }
};

/// `[1, 1, rows, tokens]`, true where a row may read a cached token: all up to its own, or the newest of them.
pub const Masks = struct {
    past: A,
    window: A,

    pub fn build(g: *Graph, cfg: *const Config, c: *const Ctx) !Masks {
        const end: c_int = @as(c_int, @intCast(c.offset())) + c.rows;
        const window: c_int = @intCast(cfg.sliding_window);
        return .{ .past = try band(g, c.rows, end, end), .window = try band(g, c.rows, @min(end, c.rows + window - 1), window) };
    }

    /// The newest row's token is the last; each row reads `window` tokens up to its own.
    fn band(g: *Graph, rows: c_int, tokens: c_int, window: c_int) !A {
        const token = try g.arange(0, @floatFromInt(tokens), 1, .int32);
        const own = try g.reshape(try g.arange(@floatFromInt(tokens - rows), @floatFromInt(tokens), 1, .int32), &.{ rows, 1 });
        const width = try g.fromSlice(i32, &.{window}, &.{1});
        const reads = try g.call(mlx.mlx_logical_and, .{ try g.call(mlx.mlx_less_equal, .{ token, own }), try g.greater(token, try g.sub(own, width)) });
        return g.reshape(reads, &.{ 1, 1, rows, tokens });
    }
};

/// This rank's part, in F32, of the attention over `x` `[1, rows, hidden]`. `ids` is what a window layer caches for the n-grams.
pub fn attention(cfg: *const Config, m: *const Attention, c: *const Ctx, x: A, masks: Masks, ids: A) !A {
    const g = c.g;
    const nope: c_int = @intCast(cfg.qk_nope_head_dim);
    const rope: c_int = @intCast(cfg.qk_rope_head_dim);
    const rank: c_int = @intCast(cfg.kv_lora_rank);
    const theta = cfg.theta(c.layer);
    const first: c_int = @intCast(c.offset());

    const low = try g.expandDims(try m.kv_a.forward(g, x), 1);
    const latent = try g.rmsNorm(try g.sliceAxis(low, 3, 0, rank), m.kv_norm, cfg.rms_norm_eps);
    const row = try g.concat(&.{ latent, try weights.rotated(g, try g.sliceAxis(low, 3, rank, rank + rope), theta, first, 1) }, 3);
    var view = if (m.index) |*i|
        try kv.append(c, row, try indexer.indexRows(cfg, i, c, x), 0)
    else
        try kv.appendSliding(c, c.cache(), row, ids, @intCast(shape(masks.window)[3]), cfg.sliding_window, kit.config.sliding_ring.rows(cfg.sliding_window));
    defer kv.release(c, &view);
    const cached: A = .{ .ctx = view.k.ctx };

    const q_low = try g.rmsNorm(try m.q_a.forward(g, x), m.q_norm, cfg.rms_norm_eps);
    const heads = try g.astype(try g.splitHeads(try m.q_b.forward(g, q_low), shape(m.sink)[0], nope + rope), .float32);
    const q = try g.mulScalar(heads, 1 / @sqrt(@as(f32, @floatFromInt(nope + rope))));
    const q_row = try g.concat(&.{ try m.keys.back(g, try g.sliceAxis(q, 3, 0, nope)), try weights.rotated(g, try g.sliceAxis(q, 3, nope, nope + rope), theta, first, 1) }, 3);
    const mask = if (m.index) |*i| try indexer.chosen(cfg, i, c, x, q_low, .{ .ctx = view.v.ctx }, masks.past) else masks.window;
    const summed = try read(g, q_row, cached, mask, m.sink, rank);
    const gated = try g.mul(try g.mergeHeads(try m.values.each(g, summed)), try g.sigmoid(try m.gate.forward(g, x)));
    return weights.part(g, &m.out, gated);
}

/// Each head's and row's sum of the latents it reads, `[1, heads, rows, rank]` in F32. The sink is one more key in the softmax, with a value
/// of zero: the sum over the others shrinks by the share it takes.
fn read(g: *Graph, q: A, cached: A, mask: A, sink: A, rank: c_int) !A {
    const wide = try g.astype(cached, .float32);
    const all = try g.matmul(q, try g.transpose(wide, &.{ 0, 1, 3, 2 }));
    const scores = try g.where(mask, all, try g.scalar(-std.math.inf(f32), .float32));
    const kept = try g.sigmoid(try g.sub(try g.call(mlx.mlx_logsumexp_axis, .{ scores, 3, true }), sink));
    return g.mul(try g.matmul(try g.softmax(scores, 3, true), try g.sliceAxis(wide, 3, 0, rank)), kept);
}
