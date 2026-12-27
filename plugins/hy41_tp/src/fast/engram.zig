//! What the products of an Engram layer read of one token, made for all tables in one launch. Same words as `engram.rowOf` by MLX's kernels. Null
//! where a call does not fit: that serves it then.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;

/// Tables a launch of `rows` takes.
pub const most_tables = 4;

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
