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

pub fn gpuCores() c_int {
    return @intCast(kit.mlx_device.device().gpu_cores);
}

/// The timing program turns `filled` off to compare.
pub var fills = true;

/// Rows for the grid of a launch in which a row takes `each` large threadgroups. The GPU runs a few dozen of those faster when empty ones
/// fill it up to its cores: the kernel returns at once in a row past the call's.
pub fn filled(rows: c_int, each: c_int, cores: c_int) c_int {
    return if (fills and rows * each >= 16) @max(rows, @divTrunc(cores + each - 1, each)) else rows;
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
    pub const group = 64;
    /// Rows that MLX multiplies by 8-bit codes in F32, with a vector kernel. From one more on it would round every weight to BF16 first.
    pub const few = 5;

    w: Array,
    scales: Array,
    biases: Array,

    /// Whether it is `[lead.., k]` at `bits`.
    pub fn has(p: Packed, lead: []const c_int, k: c_int, bits: c_int) bool {
        var sh: [4]c_int = undefined;
        @memcpy(sh[0..lead.len], lead);
        const shape = sh[0 .. lead.len + 1];
        shape[lead.len] = @divTrunc(k * bits, 32);
        if (@rem(k, group) != 0 or !is(p.w, .uint32, shape)) return false;
        shape[lead.len] = @divTrunc(k, group);
        return is(p.scales, .bfloat16, shape) and is(p.biases, .bfloat16, shape);
    }

    /// `x` BF16 `[R, k]` times the matrix, up to 128 rows by the kit's kernel, more by MLX. That is also the quickest for a `few` rows, whose
    /// words may then round otherwise than among more. Past 128 rows most words are others in their last places than among fewer, since MLX
    /// rounds every weight to BF16 there. Two calls of the kit's kernel would keep them; by its time for 128 rows they take twice MLX's.
    pub fn times(p: Packed, g: *Graph, x: Array, bits: c_int) !Array {
        if (bits != 8 or ops.shape(x)[0] > few) if (try kit.blocks.qmm.lane_qmm.qmm(x, p.w, p.scales, p.biases, @intCast(bits), group, g.s)) |y| return g.adopt(y);
        return g.qmm(x, p.w, p.scales, p.biases, group, bits);
    }
};
