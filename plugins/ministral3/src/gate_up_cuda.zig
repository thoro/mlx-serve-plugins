//! Dense BF16 prefill for the Ministral 3 8B MLP. Decode keeps MLX's matvec reduction.
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Linear = kit.bases.blocks.linear.Linear;
const Graph = ops.Graph;
const Array = ops.Array;

const hidden = 4096;
const width = 14336;

fn gb10(s: mlx.mlx_stream) bool {
    return mlx.cudaAvailable() and mlx.streamOnGpuDevice(s) and
        mlx.cudaComputeCapability(.major) == 12 and mlx.cudaComputeCapability(.minor) == 1;
}

fn dense(l: *const Linear) bool {
    return l.s.ctx == null and l.bias.ctx == null and l.ext == null and l.rht == null and l.lora_count == 0 and
        ops.dtype(l.w) == .bfloat16 and std.mem.eql(c_int, ops.shape(l.w), &.{ hidden, width });
}

const body =
    \\extern __shared__ __align__(128) unsigned char storage[];
    \\if (((size_t)x | (size_t)gate | (size_t)up) & 15)
    \\  ministral::project<false>(x, gate, up, sig, y, x_shape[1], storage);
    \\else
    \\  ministral::project<true>(x, gate, up, sig, y, x_shape[1], storage);
;

const tile_m = 128;
const tile_n = 256;
const threads = 256;
const shared_bytes = 4 * (tile_m + tile_n) * 32 * 2;
var cached: ?mlx.mlx_fast_cuda_kernel = null;

fn kernel() ?mlx.mlx_fast_cuda_kernel {
    if (cached) |k| return k;
    const ins = mlx.mlx_vector_string_new_data(&.{ "x", "gate", "up", "sig" }, 4);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_cuda_kernel_new("ministral3_gate_up", ins, outs, body, @embedFile("gate_up.cu"), true, shared_bytes);
    if (k.ctx == null) return null;
    cached = k;
    kit.log.info("[ministral3] CUDA BF16 gate/up and SwiGLU enabled for prefill\n", .{});
    return k;
}

pub fn prefill(g: *Graph, x: Array, gate: *const Linear, up: *const Linear) !?Array {
    const sh = ops.shape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[2] != hidden or ops.dtype(x) != .bfloat16) return null;
    const rows = sh[1];
    if (rows > 4096) return null;
    const blocks = @divFloor(rows + tile_m - 1, tile_m);
    // Few tiles or more than one eighth extra work on the tail favor MLX.
    if (blocks < 4 or (blocks * tile_m - rows) * 8 > rows) return null;
    if (!gb10(g.s) or !dense(gate) or !dense(up)) return null;
    const k = kernel() orelse return null;

    // Undo Linear's transpose view. The kernel reads each original [width, hidden] weight directly.
    var t = g.scope();
    defer t.deinit();
    const inputs = [_]Array{
        x,
        try t.transpose(gate.w, &.{ 1, 0 }),
        try t.transpose(up.w, &.{ 1, 0 }),
        try kit.blocks.mlp.fused_activations.sigmoidTableFor(g.s, .bfloat16),
    };
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &.{ 1, rows, width }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, blocks * (2 * width / tile_n) * threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, threads, 1, 1));
    const args = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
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

fn random(g: *Graph, shape: []const c_int, seed: u64, scale: f32) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const x = try g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, mlx.mlx_dtype.float32, @as(f32, 0), scale, key });
    return g.astype(x, .bfloat16);
}

test "gate_up_cuda: both projections, sigmoid and both multiplies equal MLX bit for bit on GB10" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!gb10(s)) return error.SkipZigTest;
    var weights = Graph.init(std.testing.allocator, s);
    defer weights.deinit();
    const gate = Linear{ .w = try weights.transpose(try random(&weights, &.{ width, hidden }, 21, 0.02), &.{ 1, 0 }) };
    const up = Linear{ .w = try weights.transpose(try random(&weights, &.{ width, hidden }, 59, 0.02), &.{ 1, 0 }) };
    try ops.evalMany(&.{ gate.w, up.w });
    const decode = try weights.zeros(&.{ 1, 1, hidden }, .bfloat16);
    try std.testing.expect(try prefill(&weights, decode, &gate, &up) == null);
    for ([_]c_int{ 456, 510, 511, 512, 767, 1024, 1871, 2047, 2048, 4095, 4096 }) |m| {
        var g = weights.scope();
        defer g.deinit();
        const x = try random(&g, &.{ 1, m, hidden }, 22, 1);
        const a = try gate.forward(&g, x);
        const b = try up.forward(&g, x);
        const want = try g.mul(try g.mul(a, try g.sigmoid(a)), b);
        const input = if (m == 511) blk: {
            const flat = try g.reshape(x, &.{-1});
            const padded = try g.padAxis(flat, 0, 1, 0);
            break :blk try g.reshape(try g.sliceAxis(padded, 0, 1, 1 + m * hidden), ops.shape(x));
        } else x;
        const got = try prefill(&g, input, &gate, &up) orelse return error.PrefillDeclined;
        const expected = try g.call(mlx.mlx_view, .{ want, mlx.mlx_dtype.uint16 });
        const actual = try g.call(mlx.mlx_view, .{ got, mlx.mlx_dtype.uint16 });
        const eq = try g.call(mlx.mlx_array_equal, .{ expected, actual, false });
        try ops.eval(eq);
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
    }
}
