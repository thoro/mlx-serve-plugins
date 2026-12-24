//! One launch of a Metal kernel of this folder: the kernel compiled on its first use, the grid in threads, the outputs owned by the graph.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

pub const Array = ops.Array;
pub const Graph = ops.Graph;

pub const Kernel = struct {
    name: [*:0]const u8,
    inputs: []const [*:0]const u8,
    outputs: []const [*:0]const u8,
    body: [:0]const u8,
    /// The matrix unit's headers, or nothing.
    header: [:0]const u8 = "",
    handle: ?mlx.mlx_fast_metal_kernel = null,

    fn compiled(k: *Kernel) !mlx.mlx_fast_metal_kernel {
        if (k.handle) |h| return h;
        const ins = mlx.mlx_vector_string_new_data(k.inputs.ptr, k.inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(k.outputs.ptr, k.outputs.len);
        defer _ = mlx.mlx_vector_string_free(outs);
        const h = mlx.mlx_fast_metal_kernel_new(k.name, ins, outs, k.body, k.header, true, false);
        if (h.ctx == null) return error.MetalKernelCompileFailed;
        k.handle = h;
        return h;
    }
};

pub const Out = struct { []const c_int, ops.Dtype };
pub const Int = struct { [*:0]const u8, c_int };

/// Threads in all and in a group; MLX rounds nothing, so `grid` is a multiple of `group`.
pub const Grid = struct { grid: [3]c_int, group: c_int };

pub fn launch(g: *Graph, k: *Kernel, args: []const Array, at: Grid, ints: []const Int, comptime n: usize, outs: [n]Out) ![n]Array {
    std.debug.assert(args.len == k.inputs.len and n == k.outputs.len and @rem(at.grid[0], at.group) == 0);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o[0].ptr, o[0].len, o[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, at.grid[0], at.grid[1], at.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, at.group, 1, 1));
    for (ints) |i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, i[0], i[1]));
    const iv = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try k.compiled(), iv, cfg, g.s));
    var got: [n]Array = undefined;
    for (&got, 0..) |*a, i| {
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&x, ov, i));
        a.* = try g.adopt(x);
    }
    return got;
}

/// Whether the stream runs on a GPU with matrix units.
pub fn ready(s: ops.Stream) bool {
    return mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable();
}

pub fn is(x: Array, dt: ops.Dtype, shape: []const c_int) bool {
    return x.ctx != null and ops.dtype(x) == dt and std.mem.eql(c_int, ops.shape(x), shape);
}

/// A matrix packed in affine groups of 64 inputs: `w` u32 `[.., n, k * bits / 32]`, `scales` and `biases` BF16 `[.., n, k / 64]`.
pub const Packed = struct {
    w: Array,
    scales: Array,
    biases: Array,

    /// Whether it is `[n, k]` at `bits`.
    pub fn isMatrix(p: Packed, n: c_int, k: c_int, bits: c_int) bool {
        const groups = [_]c_int{ n, @divTrunc(k, 64) };
        return is(p.w, .uint32, &.{ n, @divTrunc(k * bits, 32) }) and is(p.scales, .bfloat16, &groups) and is(p.biases, .bfloat16, &groups);
    }
};
