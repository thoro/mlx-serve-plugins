//! A decoded KDA token, or each row of a verified block, past its input projections in one launch: the second stages of
//! its two gates, the convolution, the recurrence and the gated norm, with the words of the five launches it replaces.
//! copied_from: mlx-serve src/plugins/glm5_next/kda_tail.zig at b41c29277 (trimmed).
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const Slots = kit.bases.kda_hybrid.slots.Slots;
const ranks = @import("../rank.zig");
const block = @import("rows.zig");
const Rank = ranks.Rank;
const Array = mlx.mlx_array;

pub const source = @embedFile("kernels/kda_tail.metal");
pub const inputs = [_][*:0]const u8{ "qkv", "conv_state", "conv_w", "a1", "z1", "b_in", "a2", "z2", "A_log", "dt_bias", "state_in", "norm_w", "lower_bound", "eps" };
pub const outputs = [_][*:0]const u8{ "out", "conv_out", "state_out" };

pub const Inputs = struct {
    qkv: Array,
    conv_state: Array,
    conv_w: Array,
    a1: Array,
    z1: Array,
    b_in: Array,
    a2: Array,
    z2: Array,
    A_log: Array,
    dt_bias: Array,
    state_in: Array,
    norm_w: Array,
    lower_bound: Array,
    eps: Array,

    pub fn arrays(x: Inputs) [inputs.len]Array {
        var args: [inputs.len]Array = undefined;
        inline for (inputs, &args) |name, *a| a.* = @field(x, std.mem.span(name));
        return args;
    }
};

var kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // Keep MLX's Safe math mode. Fast math changes BF16 output words.
    const k = mlx.mlx_fast_metal_kernel_new("glm53tp_kda_tail", iv, ov, source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

/// The rows `[1, S, W]`, the convolution window and the state after them. Several rows keep every state on the way:
/// a window of S + 3 rows and S states.
pub fn launch(g: *Graph, heads: c_int, x: Inputs) ![3]Array {
    const rows = mlx.getShape(x.qkv)[1];
    const window = rows > 1;
    const w = heads * 128;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, heads * 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 1, rows, w }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 1, if (window) rows + 3 else 3, 3 * w }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, heads, 128, 128 }, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HEADS", heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WINDOW", @intFromBool(window)));
    const iv = mlx.mlx_vector_array_new_data(&x.arrays(), inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getKernel(), iv, cfg, g.s));
    var out: [3]Array = undefined;
    for (&out, 0..) |*a, i| a.* = try g.call(mlx.mlx_vector_array_get, .{ ov, i });
    return out;
}

/// Whether a model of `c` on `s` launches the kernel. Metal caps a kernel's threads by its register use, and MLX
/// reports that only at evaluation: one launch over zeros asks.
pub fn serves(c: *const kit.bases.kda_hybrid.config.Config, s: mlx.mlx_stream) !bool {
    if (!mlx.streamIsGpu(s) or c.linear_num_key_heads != c.linear_num_value_heads or c.linear_key_head_dim != 128 or
        c.linear_value_head_dim != 128 or c.linear_conv_kernel_dim != 4) return false;
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const h: c_int = @intCast(c.linear_num_value_heads);
    const w = h * 128;
    for ([_]c_int{ 1, 2 }) |rows| {
        const low = try g.zeros(&.{ 1, rows, 128 }, .bfloat16);
        const second = try g.zeros(&.{ w, 128 }, .bfloat16);
        const out = try launch(&g, h, .{
            .qkv = try g.zeros(&.{ 1, rows, 3 * w }, .bfloat16),
            .conv_state = try g.zeros(&.{ 1, 3, 3 * w }, .bfloat16),
            .conv_w = try g.zeros(&.{ 3 * w, 4, 1 }, .bfloat16),
            .a1 = low,
            .z1 = low,
            .b_in = try g.zeros(&.{ 1, rows, h }, .bfloat16),
            .a2 = second,
            .z2 = second,
            .A_log = try g.zeros(&.{h}, .float32),
            .dt_bias = try g.zeros(&.{w}, .float32),
            .state_in = try g.zeros(&.{ 1, h, 128, 128 }, .float32),
            .norm_w = try g.zeros(&.{128}, .bfloat16),
            .lower_bound = try g.scalar(c.kda_gate_lower_bound, .float32),
            .eps = try g.scalar(c.rms_norm_eps, .float32),
        });
        kit.mlx_ops.evalMany(&out) catch |e| {
            if (e == error.MlxError and mlx.takeErrorIf("Thread group size")) return false;
            return e;
        };
    }
    return true;
}

/// The layer's part of a token or a verified block `x` `[1, S, H]` on slot 0's state, a block's rows each with the
/// state after it filed for a rewind; null before the slot's first row.
pub fn step(r: *const Rank, sl: Slots, li: u32, la: *const trunk.Kda, x: Array) !?Array {
    const m = r.trunk;
    const conv = sl.state(0, li, .conv);
    const state = sl.state(0, li, .ssm);
    if (conv.ctx == null or state.ctx == null) return null;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const joined = if (rows > 1) try block.gates(&g, x, la) else null;
    const z, const a, const b = joined orelse .{ try g.adopt(try m.mm(&la.z, x)), try g.adopt(try m.mm(&la.a, x)), try g.adopt(try m.mm(&la.b, x)) };
    const out = try launch(&g, @intCast(m.c.linear_num_value_heads), .{
        .qkv = try g.adopt(try ranks.project(r, &la.qkv, x)),
        .conv_state = conv,
        .conv_w = la.conv_w,
        .a1 = a,
        .z1 = z,
        .b_in = b,
        // Undo the loader's transpose views so the kernel reads contiguous rows.
        .a2 = try g.transpose(la.a2.w, &.{ 1, 0 }),
        .z2 = try g.transpose(la.z2.w, &.{ 1, 0 }),
        .A_log = la.a_log_h,
        .dt_bias = la.dt_f32,
        .state_in = state,
        .norm_w = la.norm_w,
        .lower_bound = try g.scalar(m.c.kda_gate_lower_bound, .float32),
        .eps = try g.scalar(m.c.rms_norm_eps, .float32),
    });
    const y = try g.adopt(try ranks.project(r, &la.out, out[0]));
    if (rows > 1) {
        try sl.setState(0, li, .conv_input, out[1]);
        try sl.setState(0, li, .state_seq, out[2]);
    }
    try sl.setState(0, li, .conv, if (rows == 1) out[1] else try g.sliceAxis(out[1], 1, rows, rows + 3));
    try sl.setState(0, li, .ssm, if (rows == 1) out[2] else try g.sliceAxis(out[2], 0, rows - 1, rows));
    return g.escape(y);
}
