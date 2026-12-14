//! Single-output BF16 kernels on the model's inference thread.
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

// Looking up the default device's compute capability also polls its free memory.
var sm121: ?bool = null;

pub fn gb10(s: mlx.mlx_stream) bool {
    if (!mlx.cudaAvailable() or !mlx.streamOnGpuDevice(s)) return false;
    if (sm121 == null) sm121 = mlx.cudaComputeCapability(.major) == 12 and mlx.cudaComputeCapability(.minor) == 1;
    return sm121.?;
}

pub const Kernel = struct {
    name: [*:0]const u8,
    inputs: []const [*:0]const u8,
    body: [*:0]const u8,
    header: [*:0]const u8 = "",
    contiguous: bool,
    shared_bytes: c_int = 0,
    cached: ?mlx.mlx_fast_cuda_kernel = null,

    pub const threads = 256;

    fn get(self: *Kernel) ?mlx.mlx_fast_cuda_kernel {
        if (self.cached) |k| return k;
        const ins = mlx.mlx_vector_string_new_data(self.inputs.ptr, self.inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_cuda_kernel_new(self.name, ins, outs, self.body, self.header, self.contiguous, self.shared_bytes);
        if (k.ctx == null) return null;
        self.cached = k;
        kit.log.info("[ministral3] CUDA kernel enabled: {s}\n", .{std.mem.span(self.name)});
        return k;
    }

    pub fn run(self: *Kernel, g: *ops.Graph, inputs: []const ops.Array, shape: []const c_int, blocks: [3]c_int) !?ops.Array {
        const k = self.get() orelse return null;
        const cfg = mlx.mlx_fast_cuda_kernel_config_new();
        defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, .bfloat16));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, blocks[0] * threads, blocks[1], blocks[2]));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, threads, 1, 1));
        const args = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_array_free(args);
        var outputs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outputs);
        try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, k, args, cfg, g.s));
        var y = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0)) catch |err| {
            _ = mlx.mlx_array_free(y);
            return err;
        };
        return try g.adopt(y);
    }
};

pub fn expectBits(g: *ops.Graph, want: ops.Array, got: ops.Array) !void {
    const expected = try g.call(mlx.mlx_view, .{ want, mlx.mlx_dtype.uint16 });
    const actual = try g.call(mlx.mlx_view, .{ got, mlx.mlx_dtype.uint16 });
    const eq = try g.call(mlx.mlx_array_equal, .{ expected, actual, false });
    try ops.eval(eq);
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try std.testing.expect(same);
}
