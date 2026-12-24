//! A batched forward's attention reads over its slots' KV views: each slot's rows against its own view, or every view
//! padded to the longest and stacked under one array mask. Shared by the decoder and gated attention blocks.
//! copied_from: sdk/blocks/attention/batched.zig (`perSlotBatchedAttn`, `stackedBatchedAttn`).
//! copied_from: mlx-serve src/sdk/bases/blocks/slot_reads.zig at f355411b (imports rewired to the plugin kit).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const ops = @import("mlx_serve").mlx_ops;
const da = @import("decoder_attention.zig");
const batched = @import("mlx_serve").blocks.attention.batched;
const DenseKVView = @import("mlx_serve").blocks.attention.kv_view.DenseKVView;

const Array = ops.Array;
const Graph = ops.Graph;
const sdpaRaw = da.sdpaRaw;

/// Slots a batched forward takes.
pub const MAX_SLOTS = @import("mlx_serve").bases.run.MAX_BATCH_ROWS;

/// Each slot's query rows attend its own view: descriptor multi-slot dispatch where eligible, per-slot fallback elsewhere.
pub fn perSlot(parent: *Graph, q: Array, views: []const DenseKVView, packed_reads: []const bool, seq: c_int, scale: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    return parent.keep(try g.adopt(try batched.perSlotAttn(g.s, .{ .ctx = q.ctx }, views, packed_reads, seq, scale)));
}

/// Every slot's view padded to the longest and stacked, one array-masked read (`stackedBatchedAttn`).
pub fn stacked(parent: *Graph, q: Array, views: []const DenseKVView, seq: c_int, scale: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var lens: [MAX_SLOTS]i32 = undefined;
    var kv_max: c_int = 0;
    for (views, 0..) |dv, i| {
        lens[i] = ops.shape(dv.k)[2];
        kv_max = @max(kv_max, lens[i]);
    }
    const k = try stackCuda(g, views, true, kv_max) orelse try padStack(g, views, true, kv_max);
    const v = try stackCuda(g, views, false, kv_max) orelse try padStack(g, views, false, kv_max);
    const mask = try decodeMask(g, lens[0..views.len], kv_max, seq, ops.dtype(q));
    return parent.keep(try sdpaRaw(g, q, k, v, scale, "array", mask, false));
}

fn padStack(parent: *Graph, views: []const DenseKVView, keys: bool, kv_max: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const zero = try g.scalar(0, .bfloat16);
    var padded: [MAX_SLOTS]Array = undefined;
    for (views, 0..) |dv, i| {
        const x = if (keys) dv.k else dv.v;
        const hi = [_]c_int{kv_max - ops.shape(x)[2]};
        padded[i] = try g.call(mlx.mlx_pad, .{ x, &[_]c_int{2}, @as(usize, 1), &[_]c_int{0}, @as(usize, 1), &hi, @as(usize, 1), zero, "constant" });
    }
    return parent.keep(try g.concat(padded[0..views.len], 0));
}

/// Additive `[N, 1, S, kv_max]` mask: row j of slot n sees positions below `len_n - S + 1 + j`.
fn decodeMask(parent: *Graph, lens: []const i32, kv_max: c_int, seq: c_int, dt: mlx.mlx_dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const n: c_int = @intCast(lens.len);
    const pos = try g.reshape(try g.arange(0, @floatFromInt(kv_max), 1, .int32), &.{ 1, 1, 1, kv_max });
    var lim: [MAX_SLOTS * 16]i32 = undefined;
    const rows: usize = @intCast(seq);
    if (lens.len * rows > lim.len) return error.BatchedMaskTooWide;
    for (lens, 0..) |l, i| for (0..rows) |j| {
        lim[i * rows + j] = l - seq + 1 + @as(i32, @intCast(j));
    };
    const limits = try g.fromSlice(i32, lim[0 .. lens.len * rows], &.{ n, 1, seq, 1 });
    const valid = try g.less(pos, limits);
    return parent.keep(try g.where(valid, try g.scalar(0, dt), try g.scalar(-std.math.inf(f32), dt)));
}

const cuda = @import("cuda.zig");

var stack_kernel = cuda.Kernel{
    .name = "ministral3_stack",
    .inputs = &.{ "a", "b", "c", "e" },
    .body = @embedFile("stack.cu"),
    .contiguous = false,
};

fn stackCuda(g: *Graph, views: []const DenseKVView, keys: bool, kv_max: c_int) !?Array {
    if (views.len < 2 or views.len > 4 or !cuda.gb10(g.s)) return null;
    const n: c_int = @intCast(views.len);
    var inputs: [4]Array = undefined;
    // Unused arguments alias the last slot so every batch size uses the same kernel.
    for (&inputs, 0..) |*x, i| {
        const dv = views[@min(i, views.len - 1)];
        x.* = if (keys) dv.k else dv.v;
        const sh = ops.shape(x.*);
        if (ops.dtype(x.*) != .bfloat16 or sh.len != 4 or sh[0] != 1 or sh[1] != 8 or sh[3] != 128) return null;
    }
    return stack_kernel.run(g, &inputs, &.{ n, 8, kv_max, 128 }, .{ kv_max, n, 1 });
}

test "stack_cuda: strided keys and values match MLX pad and concatenate bit for bit" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!cuda.gb10(s)) return error.SkipZigTest;
    for ([_][4]c_int{ .{ 512, 512, 512, 512 }, .{ 1, 23, 17, 7 }, .{ 513, 518, 991, 1023 } }) |lens| {
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        var views: [4]DenseKVView = undefined;
        var longest: c_int = 0;
        for (lens, 0..) |len, i| {
            const cap = len + 5;
            const size = 8 * cap * 128;
            const flat = try g.astype(try g.sin(try g.arange(0, @floatFromInt(size + 1), 1, .float32)), .bfloat16);
            const k = try g.reshape(try g.sliceAxis(flat, 0, 0, size), &.{ 1, 8, cap, 128 });
            const v = try g.reshape(try g.sliceAxis(try g.neg(flat), 0, 1, size + 1), &.{ 1, cap, 8, 128 });
            views[i] = .{
                .k = try g.sliceAxis(k, 2, 0, len),
                .v = try g.sliceAxis(try g.transpose(v, &.{ 0, 2, 1, 3 }), 2, 0, len),
                .owned = false,
            };
            longest = @max(longest, len);
            if (i == 0) continue;
            const slots = views[0 .. i + 1];
            for ([_]bool{ true, false }) |keys| {
                const want = try padStack(&g, slots, keys, longest);
                const got = try stackCuda(&g, slots, keys, longest) orelse return error.StackDeclined;
                try cuda.expectBits(&g, want, got);
            }
        }
    }
}
