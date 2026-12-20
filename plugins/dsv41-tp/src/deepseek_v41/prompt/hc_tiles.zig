//! The HC mix kernels' tile on a wide prompt (`hc_mix.metal`'s WG, R and `hc_mix_norm.metal`'s NG): at the release
//! width a 256-thread group runs the stock 1024-thread reduction in four passes over eight rows, and each row's norm
//! takes a group of its own, so more row groups run at once. The words are the stock tile's.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/hc_tiles.zig at 60ae12c3 (trimmed).

const mlx = @import("mlx_serve").mlx;

pub const Plan = enum {
    off,
    r8,

    pub fn rows(p: Plan) usize {
        return if (p == .r8) 8 else 4;
    }

    pub fn threads(p: Plan, stock: usize) usize {
        return if (p == .off) stock else 256;
    }

    pub fn normGroups(p: Plan) usize {
        return if (p == .off) 1 else p.rows();
    }

    pub fn serves(p: Plan, tg: usize, n: usize, hc: usize, d: usize, dtype: mlx.mlx_dtype) bool {
        return p != .off and tg == 1024 and n >= 256 and hc == 4 and d == 5120 and dtype == .bfloat16;
    }
};

// ── tests ──

const std = @import("std");
const testing = std.testing;

test "dsv41-tp HC tiles: only the release stream at 1024 threads and 256 or more rows takes the tile" {
    try testing.expect(Plan.r8.serves(1024, 257, 4, 5120, .bfloat16));
    try testing.expect(!Plan.r8.serves(512, 2048, 4, 5120, .bfloat16));
    try testing.expect(!Plan.r8.serves(1024, 255, 4, 5120, .bfloat16));
    try testing.expect(!Plan.r8.serves(1024, 2048, 4, 6144, .bfloat16));
    try testing.expect(!Plan.r8.serves(1024, 2048, 4, 5120, .float32));
    try testing.expect(!Plan.off.serves(1024, 4096, 4, 5120, .bfloat16));
}

/// One launch of `hc_mix_norm.metal` (`norm`) or `hc_mix.metal` at `p`'s tile over `ins`: its outputs, evaluated.
fn launchTile(k: mlx.mlx_fast_metal_kernel, p: Plan, norm: bool, ins: []const mlx.mlx_array, L: usize, mix: usize, D: usize, s: mlx.mlx_stream, outs: []mlx.mlx_array) !void {
    const ci = struct {
        fn f(v: usize) c_int {
            return @intCast(v);
        }
    }.f;
    const cols: usize = 6;
    const threads = p.threads(1024);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
    if (norm) for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, .bfloat16));
    const groups = mix / cols + if (norm) p.normGroups() else 0;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(groups * threads), ci((L + p.rows() - 1) / p.rows()), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
    for ([_][*:0]const u8{ "TG", "WG", "NG", "R", "M", "HC", "H2" }, [_]usize{ 1024, threads, p.normGroups(), p.rows(), cols, 4, 1 }, 0..) |name, v, i| {
        if (!norm and i >= 2 and i != 3 and i != 4) continue;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, name, ci(v)));
    }
    if (norm) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    for (outs, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
}

test "dsv41-tp HC tiles: the tile's mixes, norm and second norm are the stock launch's words" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const dz = @import("../deepseek_v41.zig");
    const hcf = @import("hc_fuse.zig");
    const s = mlx.gpuStream();
    const L: usize = 300;
    const D: usize = 5120;
    const N = 4 * D;
    const mix: usize = 24;
    var prng = std.Random.DefaultPrng.init(0x4c7);
    const r = prng.random();
    const host = try testing.allocator.alloc(f32, L * N + mix * N + 2 * mix + L * 4 + 2 * D);
    defer testing.allocator.free(host);
    for (host) |*v| v.* = r.floatNorm(f32);
    host[L * N + mix * N + 2 * mix] = 1e-6; // eps
    var at: usize = 0;
    var arrs: [8]mlx.mlx_array = undefined;
    for ([_][]const c_int{ &.{ @intCast(L), 4, @intCast(D) }, &.{ @intCast(mix), @intCast(N) }, &.{@intCast(mix)}, &.{@intCast(mix)}, &.{1}, &.{ @intCast(L), 4 }, &.{@intCast(D)}, &.{@intCast(D)} }, [_]bool{ true, false, false, false, false, false, true, true }, 0..) |shape, bf16, i| {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        const f = mlx.mlx_array_new_data(host[at..].ptr, shape.ptr, @intCast(shape.len), .float32);
        defer _ = mlx.mlx_array_free(f);
        at += n;
        arrs[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&arrs[i], f, if (bf16) .bfloat16 else .float32, s));
    }
    defer for (arrs) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const mix_k = try dz.buildKernel("dsv41tp_hc_mix", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, dz.HC_MIX_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(mix_k);
    const norm_k = try dz.buildKernel("dsv41tp_hc_mix_norm", &.{ "x", "fn", "scale", "base", "eps", "cpre", "w", "w2" }, &.{ "z", "h_out", "h2" }, hcf.mix_norm_source, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(norm_k);
    for ([_]bool{ false, true }) |norm| {
        var want: [3]mlx.mlx_array = undefined;
        var got: [3]mlx.mlx_array = undefined;
        const n_out: usize = if (norm) 3 else 1;
        const k = if (norm) norm_k else mix_k;
        const ins = if (norm) arrs[0..8] else arrs[0..5];
        try launchTile(k, .off, norm, ins, L, mix, D, s, want[0..n_out]);
        try launchTile(k, .r8, norm, ins, L, mix, D, s, got[0..n_out]);
        for (want[0..n_out], got[0..n_out]) |w, g| {
            defer _ = mlx.mlx_array_free(w);
            defer _ = mlx.mlx_array_free(g);
            const bytes = mlx.mlx_array_size(w) * mlx.mlx_array_itemsize(w);
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(w).?[0..bytes], mlx.mlx_array_data_uint8(g).?[0..bytes]);
        }
    }
}
