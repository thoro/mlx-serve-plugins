//! The MoE's gate/up half for decode rows (R = 1..6) in one launch: routed and shared gate and up, clamped SwiGLU times the
//! routing weight, each distinct expert's weights read once.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/moe_up.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const tg_threads = 64;
const none: A = .{ .ctx = null };
const testing = std.testing;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_up.metal");
pub const HEADER = kernelSource("plugins/deepseek_v41/kernels/dec_moe_up_header.metal");
pub const INS = [_][*:0]const u8{ "x", "w", "scales", "biases", "sw", "sscales", "inds", "wts", "lim" };

/// The pipeline and the swiglu clamp it reads (`dsv4_swiglu_limit`).
pub const Kernel = struct {
    k: mlx.mlx_fast_metal_kernel,
    lim: A,

    pub fn deinit(self: Kernel) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.k);
        _ = mlx.mlx_array_free(self.lim);
    }
};

pub fn build(limit: f32) !Kernel {
    const k = try dsv41.buildKernel("dsv41tp_dec_moe_up", &INS, &.{"out"}, SOURCE, HEADER);
    return .{ .k = k, .lim = mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32) };
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// The gate/up half of `h2`'s MoE (`h2` `[R, K]`, `idx` `[R, k]` u32, `wts` `[R, k]` f32; R <= `decode.max_rows`) as
/// `[R, k + 1, N]`: slot j < k the clamped SwiGLU of row r's j-th expert times its weight, slot k the shared expert's.
/// Null where the layer's formats are not the served ones (routed affine 2 or 3 bits, group 64 or 128; shared mxfp8) or the shape is not.
pub fn moeUp(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernel, ly: *const dsv41.Layer, h2: A, idx: A, wts: A) !?A {
    const gu = ly.experts.gu orelse return null;
    const sgu = ly.shared_gu orelse return null;
    if (gu.s.ctx == null or gu.b.ctx == null or sgu.s.ctx == null) return null;
    const hs = mlx.getShape(h2);
    const is = mlx.getShape(idx);
    const gw = mlx.getShape(gu.w);
    if (hs.len != 2 or is.len != 2 or gw.len != 3 or is[0] != hs[0] or !std.mem.eql(c_int, is, mlx.getShape(wts))) return null;
    const rows: usize = @intCast(hs[0]);
    const topk: usize = @intCast(is[1]);
    const k: usize = @intCast(hs[1]);
    const bits = gu.qp.bits;
    if (rows < 1 or rows > decode.max_rows or topk < 1 or rows * topk > 64 or k % 1024 != 0) return null;
    const gs = gu.qp.group_size;
    if (gu.qp.mode != .affine or (gs != 64 and gs != 128) or (bits != 2 and bits != 3) or gw[2] != ci(k * bits / 32) or @rem(gw[1], 2) != 0) return null;
    if (sgu.qp.mode != .mxfp8 or sgu.qp.bits != 8 or sgu.qp.group_size != 32) return null;
    const n: usize = @intCast(@divExact(gw[1], 2));
    const dt = mlx.mlx_array_dtype(h2);
    if (dt != m.act or mlx.mlx_array_dtype(gu.s) != dt or mlx.mlx_array_dtype(gu.b) != dt) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_dtype(wts) != .float32) return null;
    const sw = mlx.getShape(sgu.w);
    const ss = mlx.getShape(sgu.s);
    if (sw.len != 2 or ss.len != 2 or sw[0] != ci(2 * n) or sw[1] != ci(k / 4) or ss[0] != ci(2 * n) or ss[1] != ci(k / 32)) return null;
    if (mlx.mlx_array_dtype(sgu.w) != .uint32 or mlx.mlx_array_dtype(sgu.s) != .uint8) return null;
    const vgu = if (ly.experts.views) |v| v[0] else gu;
    return try run(sc, kern, bits, gs, h2, vgu.w, vgu.s, vgu.b, sgu.w, sgu.s, idx, wts);
}

/// The launch over arrays already checked: `w`, `scales` and `biases` the routed gate+up bank (or a view of its first
/// expert: experts are addressed from the buffer pointer), `sw` and `sscales` the shared mxfp8 gate+up.
pub fn run(sc: *dsv41.Scope, kern: Kernel, bits: usize, gs: usize, x: A, w: A, scales: A, biases: A, sw: A, sscales: A, idx: A, wts: A) !A {
    const rows: usize = @intCast(mlx.getShape(x)[0]);
    const k: usize = @intCast(mlx.getShape(x)[1]);
    const topk: usize = @intCast(mlx.getShape(idx)[1]);
    const n: usize = @intCast(@divExact(mlx.getShape(sw)[0], 2));
    const dt = mlx.mlx_array_dtype(x);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(topk + 1), ci(n) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * n * (topk * rows + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "TOPK", topk }, .{ "BITS", bits }, .{ "GS", gs } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const ins = [_]A{ x, w, scales, biases, sw, sscales, idx, wts, kern.lim };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.k, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
