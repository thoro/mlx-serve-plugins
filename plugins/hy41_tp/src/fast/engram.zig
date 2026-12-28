//! What the products of an Engram layer read of one token, made for all tables in one launch, and what a table makes of its products, in another.
//! Same words as `engram.rowOf` and `engram.addedTo` by MLX's kernels. Null where a call does not fit: those serve it then. Of a row's part in the
//! streams, `gateRefusal` names why.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const hc = @import("hc.zig");

const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;

/// Tables a launch of `rows` takes.
pub const most_tables = 4;

/// For tests: off, one row takes the launches that serve every other call. Same words.
pub var at_once = true;

/// `streams`: `hc.zig` does not serve what waits in them.
pub const Refusal = enum { no_gpu, streams, rows, width, formats };

pub var found_kernel: l.Kernel = .{
    .name = "hy41tp_found_row",
    .inputs = &.{ "e", "norm0", "norm1", "norm2", "norm3", "eps" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/found_row.metal"),
};

/// What the products of every table read, BF16 `[tables, heads * width]`, from what the tables found for one token, F32 `[tables, 1, heads, width]`.
/// `norms`: each table's, BF16 `[heads, width]`.
pub fn rows(g: *Graph, found: Array, norms: []const Array, eps: f32) !?Array {
    const sh = shape(found);
    if (norms.len < 1 or norms.len > most_tables or sh.len != 4 or sh[0] != norms.len or sh[1] != 1) return null;
    const heads, const width = sh[2..4].*;
    // MLX norms so short a row in one simdgroup.
    if (width > 128 or @rem(width, 4) != 0 or !l.is(found, .float32, sh) or !kit.mlx.metalKernelsAvailable() or !kit.mlx.streamIsGpu(g.s)) return null;
    var args: [2 + most_tables]Array = undefined;
    args[0] = found;
    for (args[1..][0..most_tables], 0..) |*a, t| {
        a.* = norms[if (t < norms.len) t else 0];
        if (!l.is(a.*, .bfloat16, &.{ heads, width })) return null;
    }
    args[1 + most_tables] = try g.fromSlice(f32, &.{eps}, &.{1});
    const out = try l.launch(g, &found_kernel, &args, .{ .grid = .{ sh[0] * heads * 32, 1, 1 }, .group = 32 }, &.{ .{ "HEADS", heads }, .{ "W", width } }, 1, .{.{ &.{ sh[0], heads * width }, .bfloat16 }});
    return out[0];
}

/// A table's vectors beside its products, BF16.
pub const Vectors = struct {
    /// The value's bias, then each key's: `[5, D]`.
    bias: Array,
    /// Of each stream, `[4, D]`: the norms of its key and of its query, and what is added to its gate.
    key_norm: Array,
    query_norm: Array,
    scale: Array,
    /// `[D]`.
    gamma: Array,
};

pub var gate_kernel: l.Kernel = .{
    .name = "hy41tp_engram_gate",
    .inputs = &.{ "y", "y_norm", "gates_in", "stream_in", "eps", "value", "key0", "key1", "key2", "key3", "bias", "key_norm", "query_norm", "gamma", "scale", "silent" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/engram_gate.metal"),
};

/// Why `added` does not serve these arrays.
pub fn gateRefusal(s: kit.mlx_ops.Stream, x: hc.Streams, v: *const Vectors, products: *const [1 + hc.mult]Array, silent: Array) ?Refusal {
    const why = hc.streamsRefusal(s, x);
    if (why != null and why != .no_gpu) return .streams;
    const d = shape(x.h)[2];
    if (shape(x.h)[0] != 1) return .rows;
    // MLX norms a row of up to 4096 numbers in one threadgroup, four numbers a thread.
    if (d > 4096) return .width;
    for ([_]Array{ v.key_norm, v.query_norm, v.scale }) |y| if (!l.is(y, .bfloat16, &.{ hc.mult, d })) return .formats;
    for (products) |p| if (!l.is(p, .bfloat16, &.{ 1, d })) return .formats;
    if (!l.is(v.bias, .bfloat16, &.{ 1 + hc.mult, d }) or !l.is(v.gamma, .bfloat16, &.{d}) or !l.is(silent, .bool_, &.{1})) return .formats;
    return if (why != null) .no_gpu else null;
}

/// One row's streams with the last sublayer's output and the table's part in them, F32 `[1, 4, D]`. `products`: the value's and each key's before
/// their biases, BF16 `[1, D]`; `silent` `[1]`: whether the table adds nothing. `norm` is the epsilon of `x`'s own norm, `eps` that of the others.
/// Null where `gateRefusal` names a reason.
pub fn added(g: *Graph, x: hc.Streams, v: *const Vectors, products: *const [1 + hc.mult]Array, silent: Array, norm: f32, eps: f32) !?Array {
    if (gateRefusal(g.s, x, v, products, silent) != null) return null;
    const d = shape(x.h)[2];
    const by = try g.fromSlice(f32, &.{ norm, eps, 1 / @sqrt(@as(f32, @floatFromInt(d))) }, &.{3});
    const threads = @divExact(d, 4);
    const args = [_]Array{ x.y, x.norm, x.gates, x.h, by } ++ products.* ++ [_]Array{ v.bias, v.key_norm, v.query_norm, v.gamma, v.scale, silent };
    const out = try l.launch(g, &gate_kernel, &args, .{ .grid = .{ hc.mult * threads, 1, 1 }, .group = threads }, &.{.{ "D", d }}, 1, .{.{ &.{ 1, hc.mult, d }, .float32 }});
    return out[0];
}
