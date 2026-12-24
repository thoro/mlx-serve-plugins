//! Which tokens a row of an indexed layer reads: its own group of four up to itself, and the groups before it with the best scores, 2,048
//! tokens in all. A finished group is scored by one key pooled from its tokens' keys.
//!
//! The index rows in the cache, one a token: the token's own key, but at a group's last token the group's key. So the open group's token
//! keys are always there, also after rows are cut back, and the groups' keys lie four rows apart.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const Config = @import("../config.zig").Config;

const mlx = kit.mlx;
const kv = kit.bases.kv;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const Linear = weights.Linear;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;

pub const Indexer = struct {
    query: Linear,
    key: Linear,
    key_norm: A,
    /// The pooling's own matrices, `[in, out]`, and its bias for each place in a group.
    value: A,
    gate: A,
    place: A,
    group_norm: A,
    heads: Linear,

    pub fn read(r: *const Reader, i: usize) !Indexer {
        const at = "model.layers.{d}.self_attn.compressed_indexer.";
        return .{
            .query = try r.linear(at ++ "query_projection", .{i}),
            .key = try r.linear(at ++ "token_key_projection", .{i}),
            .key_norm = try r.get(at ++ "token_key_norm.weight", .{i}),
            .value = try r.turned(at ++ "key_value_projection.weight", .{i}),
            .gate = try r.turned(at ++ "key_gate_projection.weight", .{i}),
            .place = try r.get(at ++ "intra_group_ape", .{i}),
            .group_norm = try r.get(at ++ "key_norm.weight", .{i}),
            .heads = try r.linear(at ++ "head_weight_projection", .{i}),
        };
    }
};

/// The index rows `[1, 1, rows, width]` of the layer input `x`, before they are appended.
pub fn indexRows(cfg: *const Config, m: *const Indexer, c: *const Ctx, x: A) !A {
    const g = c.g;
    const n: c_int = @intCast(cfg.compressed_indexer_compress_ratio);
    const first: c_int = @intCast(c.offset());
    const open = @mod(first, n);
    var own = try g.expandDims(try g.astype(try g.rmsNorm(try m.key.forward(g, x), m.key_norm, cfg.rms_norm_eps), kit.mlx_ops.dtype(x)), 1);
    if (open > 0) {
        var view = try kv.view(c, c.cache(), c.layer);
        defer kv.release(c, &view);
        const held: A = .{ .ctx = view.v.ctx };
        const end = shape(held)[2];
        own = try g.concat(&.{ try g.sliceAxis(held, 2, end - open, end), own }, 2);
    }
    const all = shape(own)[2];
    const groups = @divFloor(all, n);
    if (groups == 0) return g.sliceAxis(own, 2, open, all);
    const width = shape(own)[3];
    const tokens = try g.reshape(try g.sliceAxis(own, 2, 0, groups * n), &.{ 1, groups, n, width });
    const wide = try g.astype(tokens, .float32);
    const gates = try g.softmax(try g.add(try g.matmul(wide, m.gate), m.place), 2, true);
    const pooled = try g.sum(try g.mul(try g.matmul(wide, m.value), gates), 2, true);
    const normed = try g.astype(try g.rmsNorm(pooled, m.group_norm, cfg.rms_norm_eps), kit.mlx_ops.dtype(own));
    // A group stands at its first token's position.
    const key = try weights.rotatedTail(g, try g.reshape(normed, &.{ 1, 1, groups, width }), @intCast(cfg.qk_rope_head_dim), cfg.theta(c.layer), @divFloor(first, n), @floatFromInt(n));
    const done = try g.concat(&.{ try g.sliceAxis(tokens, 2, 0, n - 1), try g.reshape(key, &.{ 1, groups, 1, width }) }, 2);
    const joined = try g.concat(&.{ try g.reshape(done, &.{ 1, 1, groups * n, width }), try g.sliceAxis(own, 2, groups * n, all) }, 2);
    return g.sliceAxis(joined, 2, open, all);
}

/// `[1, 1, rows, tokens]`, true where a row reads a token. `q_low` is the attention's normed query latent, `index` the index rows of all
/// cached tokens, `past` true up to each row's own token.
pub fn chosen(cfg: *const Config, m: *const Indexer, c: *const Ctx, x: A, q_low: A, index: A, past: A) !A {
    const g = c.g;
    const n: c_int = @intCast(cfg.compressed_indexer_compress_ratio);
    const best: c_int = @as(c_int, @intCast(cfg.index_topk / cfg.compressed_indexer_compress_ratio)) - 1;
    const end = shape(index)[2];
    const groups = @divFloor(end - 1, n);
    if (groups <= best) return past;
    const heads: c_int = @intCast(cfg.index_n_heads);
    const width = shape(index)[3];
    const keys = try g.call(mlx.mlx_slice, .{ index, &[_]c_int{ 0, 0, n - 1, 0 }, 4, &[_]c_int{ 1, 1, groups * n, width }, 4, &[_]c_int{ 1, 1, n, 1 }, 4 });
    const q = try weights.rotatedTail(g, try g.splitHeads(try m.query.forward(g, q_low), heads, width), @intCast(cfg.qk_rope_head_dim), cfg.theta(c.layer), @intCast(c.offset()), 1);
    const dots = try g.matmul(try g.astype(q, .float32), try g.transpose(try g.astype(keys, .float32), &.{ 0, 1, 3, 2 }));
    const share = try g.expandDims(try g.transpose(try weights.part(g, &m.heads, x), &.{ 0, 2, 1 }), 3);
    const near = try g.mul(try g.maximum(dots, try g.scalar(0, .float32)), share);
    // The heads' common factor does not change the order, so it is left out.
    const scores = try g.sum(near, 1, true);

    const group = try g.arange(0, @floatFromInt(groups), 1, .int32);
    const first: c_int = @intCast(c.offset());
    const token = try g.arange(@floatFromInt(first), @floatFromInt(first + c.rows), 1, .int32);
    const own = try g.reshape(try g.call(mlx.mlx_floor_divide, .{ token, try g.fromSlice(i32, &.{n}, &.{1}) }), &.{ 1, 1, c.rows, 1 });
    const earlier = try g.less(group, own);
    const cost = try g.where(earlier, try g.neg(scores), try g.scalar(std.math.inf(f32), .float32));
    const top = try g.sliceAxis(try g.argpartition(cost, best - 1, 3), 3, 0, best);
    const none = try g.zeros(&.{ 1, 1, c.rows, groups }, .bool_);
    const picked = try g.call(mlx.mlx_logical_and, .{ try g.call(mlx.mlx_put_along_axis, .{ none, top, try g.ones(&.{1}, .bool_), 3 }), earlier });
    const read = try g.call(mlx.mlx_logical_or, .{ picked, try g.equal(group, own) });
    // The newest group, which only its own rows read.
    const newest = try g.equal(own, try g.fromSlice(i32, &.{groups}, &.{1}));
    const tokens = try g.repeat(try g.concat(&.{ read, newest }, 3), n, 3);
    return g.call(mlx.mlx_logical_and, .{ try g.sliceAxis(tokens, 3, 0, end), past });
}
