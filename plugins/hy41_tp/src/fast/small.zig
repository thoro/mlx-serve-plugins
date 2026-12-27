//! Small jobs of a one-row step in one launch each, which MLX does in a chain of them. Same words. Null where a call does not fit.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;

fn gpu(g: *const Graph) bool {
    return kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(g.s);
}

pub var pick_kernel: l.Kernel = .{ .name = "hy41tp_pick_row", .inputs = &.{ "logits", "from" }, .outputs = &.{"out"}, .body = @embedFile("kernels/pick_row.metal") };

/// One row's largest logit and its place behind `from`, F32 `[1, 4]`, for `pickOfTwo`. `logits` F32 `[1, N]`.
pub fn pickRow(g: *Graph, logits: Array, from: f32) !?Array {
    const sh = shape(logits);
    if (sh.len != 2 or sh[0] != 1 or !l.is(logits, .float32, sh) or !gpu(g)) return null;
    const out = try l.launch(g, &pick_kernel, &.{ logits, try g.fromSlice(f32, &.{from}, &.{1}) }, .{ .grid = .{ 1024, 1, 1 }, .group = 1024 }, &.{.{ "N", sh[1] }}, 1, .{.{ &.{ 1, 4 }, .float32 }});
    return out[0];
}

var two_kernel: l.Kernel = .{ .name = "hy41tp_pick_two", .inputs = &.{"both"}, .outputs = &.{"out"}, .body = @embedFile("kernels/pick_two.metal") };

/// The token of the better of two ranks' `pickRow`, `both` F32 `[2, 4]`: i32 `[1]`.
pub fn pickOfTwo(g: *Graph, both: Array) !Array {
    const out = try l.launch(g, &two_kernel, &.{both}, .{ .grid = .{ 32, 1, 1 }, .group = 32 }, &.{}, 1, .{.{ &.{1}, .int32 }});
    return out[0];
}
