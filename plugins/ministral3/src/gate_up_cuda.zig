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

const cuda = @import("cuda.zig");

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
var kernel = cuda.Kernel{
    .name = "ministral3_gate_up",
    .inputs = &.{ "x", "gate", "up", "sig" },
    .body = body,
    .header = @embedFile("gate_up.cu"),
    .contiguous = true,
    .shared_bytes = 4 * (tile_m + tile_n) * 32 * 2,
};

pub fn prefill(g: *Graph, x: Array, gate: *const Linear, up: *const Linear) !?Array {
    const sh = ops.shape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[2] != hidden or ops.dtype(x) != .bfloat16) return null;
    const rows = sh[1];
    if (rows > 4096) return null;
    const blocks = @divFloor(rows + tile_m - 1, tile_m);
    // Few tiles or more than one eighth extra work on the tail favor MLX.
    if (blocks < 4 or (blocks * tile_m - rows) * 8 > rows) return null;
    if (!cuda.gb10(g.s) or !dense(gate) or !dense(up)) return null;

    // Undo Linear's transpose view. The kernel reads each original [width, hidden] weight directly.
    var t = g.scope();
    defer t.deinit();
    const inputs = [_]Array{
        x,
        try t.transpose(gate.w, &.{ 1, 0 }),
        try t.transpose(up.w, &.{ 1, 0 }),
        try kit.blocks.mlp.fused_activations.sigmoidTableFor(g.s, .bfloat16),
    };
    return kernel.run(g, &inputs, &.{ 1, rows, width }, .{ blocks * (2 * width / tile_n), 1, 1 });
}

fn random(g: *Graph, shape: []const c_int, seed: u64, scale: f32) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const x = try g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, mlx.mlx_dtype.float32, @as(f32, 0), scale, key });
    return g.astype(x, .bfloat16);
}

test "gate_up_cuda: both projections, sigmoid and both multiplies equal MLX bit for bit on GB10" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!cuda.gb10(s)) return error.SkipZigTest;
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
        try cuda.expectBits(&g, want, got);
    }
}
