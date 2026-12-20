//! DeepSeek-V4.1 decode, the FFN's entry in two launches. Launch 1: wo_b over the attention output, then each output
//! column's hc expand and collapse. Launch 2: the FFN's 24 hc mixes with their Sinkhorn split, the rms-normed collapse
//! and the router with its top K. Rows 1..6, every weight read once whatever the rows.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/ffn_in.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const mxfp8_qmv = @import("mlx_serve").blocks.qmm.mxfp8_qmv;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const act: mlx.mlx_dtype = .bfloat16;
const hc: usize = 4;
const mixes = (2 + hc) * hc;

const A_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_in.metal");
const B_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_ffn_in_post.metal");
const HEADER = mxfp8_qmv.HEADER;

const A_INS = [_][*:0]const u8{ "oa", "w_q", "scales", "x", "spre", "spost", "scomb" };
/// `ctr`, `parts` and `scores` are launch 2's scratch: launch 1 zeroes the counters and writes neither of the others.
const A_OUTS = [_][*:0]const u8{ "x1", "hv", "ctr", "parts", "logits" };
const B_INS = [_][*:0]const u8{ "x1", "hv", "fn", "scale", "base", "w", "gate_w", "bias", "scal", "eps", "ctr", "parts", "logits" };
const B_OUTS = [_][*:0]const u8{ "h2", "pre", "post", "comb", "idx", "wts" };

pub const Kernels = struct {
    a: mlx.mlx_fast_metal_kernel,
    b: mlx.mlx_fast_metal_kernel,
};

/// Both launches' kernels, built once.
pub fn build() !Kernels {
    const a = try dsv41.buildKernel("dsv41tp_dec_ffn_in", &A_INS, &A_OUTS, A_SOURCE, HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(a);
    return .{ .a = a, .b = try dsv41.buildKernel("dsv41tp_dec_ffn_in_post", &B_INS, &B_OUTS, B_SOURCE, "") };
}

pub fn free(k: Kernels) void {
    _ = mlx.mlx_fast_metal_kernel_free(k.a);
    _ = mlx.mlx_fast_metal_kernel_free(k.b);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── launch geometry ──

/// Launch 1: simdgroups a threadgroup, K steps loaded ahead, and the output columns a simdgroup: two once the rows' x
/// reads outweigh the weights.
const a_nsg: usize = 8;
const a_unroll: usize = 2;
fn aCols(rows: usize) usize {
    return if (rows > 4) 2 else 1;
}
/// Launch 2: columns a mix slice, experts a router threadgroup (two simdgroups an expert), threads a threadgroup.
const slice_cols: usize = 128;
const experts_tg: usize = 4;
const b_threads: usize = 256;

/// What a call is for: `rows` stream rows through a `d`-wide layer with wo_b `[d, k]` and `e` routed experts.
pub const Dims = struct {
    rows: usize,
    d: usize = 5120,
    k: usize = 8192,
    e: usize = 384,
    top_k: usize = 6,
    iters: usize = 20,
    norm: bool = true,
};

pub const TArg = struct { name: [*:0]const u8, v: usize };

fn servesA(p: Dims) bool {
    return p.rows >= 1 and p.rows <= decode.max_rows and p.d % (a_nsg * aCols(p.rows)) == 0 and p.d >= slice_cols and p.k % (512 * a_unroll) == 0;
}

/// Floats of threadgroup memory launch 2 uses: a router threadgroup's h2 rows, the slices' partials with the reduced
/// mixes, or the scores with their biased values.
fn bWords(p: Dims) usize {
    return @max(@max(rowsTg(p) * (p.d / 2 + 16), p.rows * (slices(p) + 1) * (mixes + 1)), 2 * p.rows * p.e);
}

fn servesB(p: Dims) bool {
    if (p.rows < 1 or p.rows > decode.max_rows or p.d % 512 != 0 or p.d > 6144) return false;
    if (p.top_k < 1 or p.top_k > 32 or p.e < p.top_k) return false;
    return 4 * bWords(p) + 16 <= 32 * 1024;
}

/// Whether the launches take `p` (rows 1..6, D a multiple of 512 up to 6144, K a multiple of 1024); otherwise the caller
/// keeps the chain.
pub fn serves(p: Dims) bool {
    return servesA(p) and servesB(p);
}

fn slices(p: Dims) usize {
    return p.d / slice_cols;
}

fn routerGroups(p: Dims) usize {
    return (p.e + experts_tg - 1) / experts_tg;
}

/// Rows a router threadgroup takes: it reads its experts' gate rows once for all of them.
fn rowsTg(p: Dims) usize {
    return @min(p.rows, 3);
}

fn routerTgs(p: Dims) usize {
    return routerGroups(p) * ((p.rows + rowsTg(p) - 1) / rowsTg(p));
}

/// Floats of mix partials launch 2's threadgroups hand to its last one: a slice's 24 dots and its sum of squares.
fn partsLen(p: Dims) usize {
    return p.rows * slices(p) * (mixes + 1);
}

fn gridA(p: Dims) usize {
    return p.d / aCols(p.rows) * 32;
}

fn gridB(p: Dims) usize {
    return (slices(p) + routerTgs(p)) * b_threads;
}

fn aTargs(p: Dims) [7]TArg {
    return .{
        .{ .name = "R", .v = p.rows }, .{ .name = "NSG", .v = a_nsg }, .{ .name = "NR", .v = aCols(p.rows) }, .{ .name = "U", .v = a_unroll },
        .{ .name = "K", .v = p.k },    .{ .name = "D", .v = p.d },     .{ .name = "HC", .v = hc },
    };
}

fn bTargs(p: Dims) [10]TArg {
    return .{
        .{ .name = "R", .v = p.rows },                  .{ .name = "D", .v = p.d },         .{ .name = "E", .v = p.e },       .{ .name = "TOPK", .v = p.top_k },
        .{ .name = "HC", .v = hc },                     .{ .name = "ITERS", .v = p.iters }, .{ .name = "P", .v = slices(p) }, .{ .name = "G", .v = routerGroups(p) },
        .{ .name = "NORM", .v = @intFromBool(p.norm) }, .{ .name = "RG", .v = rowsTg(p) },
    };
}

pub const Weights = struct {
    /// wo_b: e4m3 words `[D, K/4]` u32 and e8m0 scales `[D, K/32]` u8.
    wo_w: A,
    wo_s: A,
    /// The FFN's hc mixes: f32 `[24, 4 D]`, `[24]`, `[24]`.
    fn_w: A,
    fn_scale: A,
    fn_base: A,
    norm_w: A,
    /// bf16 `[E, D]` and f32 `[1, E]`.
    gate_w: A,
    gate_bias: A,
};

pub const Out = struct { x1: A, h2: A, sf: dsv41.Split, idx: A, wts: A };
pub const AOut = struct { x1: A, hv: A, ctr: A, parts: A, logits: A };
pub const BOut = struct { h2: A, sf: dsv41.Split, idx: A, wts: A };

const OutSpec = struct { shape: []const c_int, dt: mlx.mlx_dtype };

fn run(comptime n: usize, sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, outs: [n]OutSpec, grid: usize, tg: usize, targs: []const TArg) ![n]A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(grid), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", act));
    for (targs) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, ci(t.v)));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var res: [n]A = undefined;
    for (&res, 0..) |*r, i| {
        r.* = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(r, ov, i)) catch |e| {
            _ = mlx.mlx_array_free(r.*);
            return e;
        };
        sc.items.append(sc.a, r.*) catch |e| {
            _ = mlx.mlx_array_free(r.*);
            return e;
        };
    }
    return res;
}

/// Launch 1 for `p.rows` rows: wo_b over `oa` `[R, K]`, then each output column's hc expand with `x` `[R, 4, D]` and `sa`
/// (the attention's split), and the collapse; it also zeroes launch 2's counters and sizes its scratch.
pub fn launchA(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, oa: A, x: A, sa: *const dsv41.Split) !AOut {
    const a = try run(5, sc, ks.a, &.{ oa, w.wo_w, w.wo_s, x, sa.pre, sa.post, sa.comb }, .{
        .{ .shape = &.{ ci(p.rows), hc, ci(p.d) }, .dt = act },
        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
        .{ .shape = &.{16}, .dt = .uint32 },
        .{ .shape = &.{ci(partsLen(p))}, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.e) }, .dt = .float32 },
    }, gridA(p), a_nsg * 32, &aTargs(p));
    return .{ .x1 = a[0], .hv = a[1], .ctr = a[2], .parts = a[3], .logits = a[4] };
}

/// Launch 2: the FFN's 24 hc mixes and their split, the rms-normed collapse `h2`, the router's scores and each row's top K.
/// `eps` is `[rms eps, hc eps]`, `scal` the routed scale.
pub fn launchB(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, a: AOut, eps: A, scal: A) !BOut {
    const b = try run(6, sc, ks.b, &.{ a.x1, a.hv, w.fn_w, w.fn_scale, w.fn_base, w.norm_w, w.gate_w, w.gate_bias, scal, eps, a.ctr, a.parts, a.logits }, .{
        .{ .shape = &.{ ci(p.rows), ci(p.d) }, .dt = act },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), hc, hc }, .dt = .float32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(p.rows), ci(p.top_k) }, .dt = .float32 },
    }, gridB(p), b_threads, &bTargs(p));
    return .{ .h2 = b[0], .sf = .{ .pre = b[1], .post = b[2], .comb = b[3] }, .idx = b[4], .wts = b[5] };
}

/// wo_b, the hc expand, the FFN norm and mixes, the router and its top K; null where `serves` says no.
pub fn launch(sc: *dsv41.Scope, ks: Kernels, p: Dims, w: Weights, oa: A, x: A, sa: *const dsv41.Split, eps: A, scal: A) !?Out {
    if (!serves(p)) return null;
    const a = try launchA(sc, ks, p, w, oa, x, sa);
    const b = try launchB(sc, ks, p, w, a, eps, scal);
    return .{ .x1 = a.x1, .h2 = b.h2, .sf = b.sf, .idx = b.idx, .wts = b.wts };
}
