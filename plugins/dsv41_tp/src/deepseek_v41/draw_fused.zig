//! Flash pair only. Use the already checked Markov geometry and BF16 weights.
//! One gather per depth, same packet and Store as drawn.Chain. Reducing the
//! categorical in another tree can change seeded words. Never reconstruct q.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const model = @import("deepseek_v41.zig");
const drawn = @import("drawn.zig");
const round = @import("round.zig");
const A = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const Scope = model.Scope;
const Gather = *const fn (A) anyerror!A;

const vocab = 64640;
const chunks = vocab / 128;
const blocks = (vocab + 255) / 256;
const math = "#pragma METAL fp contract(off)\n";
const header = math ++ @embedFile("kernels/markov_header.metal");
const select = math ++ @embedFile("kernels/draw_select.metal");

fn ci(x: usize) c_int {
    return @intCast(x);
}

const Output = struct { []const c_int, mlx.mlx_dtype };

fn launch(sc: *Scope, kernel: Kernel, inputs: []const A, comptime n: usize, outputs: [n]Output, groups: usize, threads: usize, tile: usize) ![n]A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outputs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o[0].ptr, o[0].len, o[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(groups * threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", vocab));
    if (tile != 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE", ci(tile)));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    var result: [n]A = undefined;
    for (&result, 0..) |*out, i| {
        var a = mlx.mlx_array_new();
        out.* = try sc.res(mlx.mlx_vector_array_get(&a, ov, i), &a);
    }
    return result;
}

pub const Kernels = struct {
    scores: Kernel,
    mass: Kernel,
    pick: Kernel,
    join: Kernel,
    residual: Kernel,
    settle: Kernel,

    pub fn init() !Kernels {
        const scores = try model.buildKernel("dsv41tp_draw_scores", &.{ "lg", "emb", "mh", "prev", "lanes", "stops", "cfg" }, &.{ "scores", "peaks" }, @embedFile("kernels/draw_scores.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(scores);
        const mass = try model.buildKernel("dsv41tp_draw_mass", &.{ "scores", "peaks", "hout", "prev", "emb", "cw", "temps", "cfg" }, &.{ "triple", "mass", "sums" }, @embedFile("kernels/draw_mass.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(mass);
        const pick = try model.buildKernel("dsv41tp_draw_pick", &.{ "triple", "mass", "sums", "coins", "cfg" }, &.{"packet"}, @embedFile("kernels/draw_pick.metal"), select);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pick);
        const join = try model.buildKernel("dsv41tp_draw_join", &.{ "both", "temps", "coins", "history", "cfg" }, &.{ "ids", "info" }, @embedFile("kernels/draw_join.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(join);
        const residual = try model.buildKernel("dsv41tp_draw_residual", &.{ "target", "q0", "q1", "q2", "q3", "q4", "choices", "joined", "scales", "norms", "cfg" }, &.{ "sent", "decision" }, @embedFile("kernels/draw_residual.metal"), select);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(residual);
        const settle = try model.buildKernel("dsv41tp_draw_settle", &.{ "both", "decision", "drafts", "ordinary", "cfg" }, &.{"words"}, @embedFile("kernels/draw_settle.metal"), math);
        return .{ .scores = scores, .mass = mass, .pick = pick, .join = join, .residual = residual, .settle = settle };
    }

    pub fn deinit(k: *Kernels) void {
        for ([_]Kernel{ k.scores, k.mass, k.pick, k.join, k.residual, k.settle }) |v| _ = mlx.mlx_fast_metal_kernel_free(v);
    }

    pub fn chain(k: *const Kernels, sc: *Scope, mdl: *const model.Dsv41Model, c: *const drawn.Chain, logits: A, h: A, first: A, n: usize, width: usize, gather: Gather) !A {
        const s = c.s;
        const m = s.n;
        std.debug.assert(m > 0 and m <= n and n <= round.max_slots and width > 0 and width <= 5);
        const hd = &mdl.dspark.?.heads;
        const mask = if (c.mask.ctx != null) c.mask else try sc.keep(mlx.mlx_array_new_data(&[_]bool{false}, &.{1}, 1, .bool_));
        const coins = if (c.next.ctx != null) c.next else blk: {
            var data: [round.max_slots * 5 * 2]f32 = undefined;
            for (s.keys[0..m], 0..) |key, r| for (0..width) |j| {
                data[2 * (r * width + j)] = key.unit(j, .proposal);
                data[2 * (r * width + j) + 1] = key.unit(j, .shard);
            };
            break :blk try sc.keep(mlx.mlx_array_new_data(&data, &.{ ci(m), ci(2 * width) }, 2, .float32));
        };
        var prev = first;
        var history = coins; // no prefix at depth zero
        const tile: usize = if (n + m <= 2) 2 else 4;
        for (0..width) |j| {
            const cfg = try sc.ints(&.{ ci(n), ci(m), ci(width), ci(j), ci(c.part.lo), @intFromBool(c.mask.ctx != null) }, &.{6});
            const rows = try launch(sc, k.scores, &.{ logits, hd.embed, hd.head, prev, c.lanes, mask, cfg }, 2, .{
                .{ &.{ ci(m), vocab }, .float32 }, .{ &.{ ci(n + m), chunks, 2 }, .float32 },
            }, chunks * ((n + m + tile - 1) / tile), 256, tile);
            const half = try launch(sc, k.mass, &.{ rows[0], rows[1], h, prev, hd.embed, hd.conf, c.temp, cfg }, 3, .{
                .{ &.{ ci(n), 3 }, .float32 }, .{ &.{ ci(m), vocab }, .float32 }, .{ &.{ ci(m), blocks + 1 }, .float32 },
            }, n + m * blocks, 256, 0);
            model.hold(&s.mass[j], half[1]);
            const packet = (try launch(sc, k.pick, &.{ half[0], half[1], half[2], coins, cfg }, 1, .{
                .{ &.{ 1, ci(3 * n + 4 * m) }, .float32 },
            }, m, 256, 0))[0];
            const both = try sc.keep(try gather(packet));
            const joined = try launch(sc, k.join, &.{ both, c.temp, coins, history, cfg }, 2, .{
                .{ &.{ci(n + m)}, .int32 }, .{ &.{ci((2 * n + 3 * m) * width)}, .float32 },
            }, 1, 64, 0);
            prev = joined[0];
            history = joined[1];
        }
        s.offset = 2 * n * width;
        s.width = width;
        model.hold(&s.picked, history);
        return history;
    }

    // One row per proposal: owning packet index, keep coin, q(id),
    // rank-local q scale, residual coin, residual shard coin.
    pub const Choice = [6]f32;

    pub fn settleGpu(k: *const Kernels, sc: *Scope, lo: usize, target: A, masses: []const A, choices: []const Choice, joined: A, scales: A, norms: A, ordinary: A, ids: []const u32, gather: Gather) !A {
        const width = masses.len;
        std.debug.assert(width > 0 and width <= 5 and choices.len == width and ids.len == width + 1);
        var q: [5]A = @splat(masses[0]);
        @memcpy(q[0..width], masses);
        const cfg = try sc.ints(&.{ ci(width), ci(lo), ci(ids.len) }, &.{3});
        const data = try sc.keep(mlx.mlx_array_new_data(choices.ptr, &.{ ci(width), 6 }, 2, .float32));
        const drafts = try sc.ints(@ptrCast(ids), &.{ci(ids.len)});
        const packet = try k.remainder(sc, target, q, data, joined, scales, norms, cfg, 1);
        const both = try sc.keep(try gather(packet[0]));
        return (try launch(sc, k.settle, &.{ both, packet[1], drafts, ordinary, cfg }, 1, .{
            .{ &.{ci(ids.len)}, .int32 },
        }, 1, 32, 0))[0];
    }

    pub fn hostPacket(k: *const Kernels, sc: *Scope, lo: usize, target: A, q: A, choices: []const Choice) !A {
        const cfg = try sc.ints(&.{ 0, ci(lo), 0 }, &.{3});
        const data = try sc.keep(mlx.mlx_array_new_data(choices.ptr, &.{ ci(choices.len), 6 }, 2, .float32));
        // Width zero takes the row and both factors directly from choices.
        return (try k.remainder(sc, target, @splat(q), data, data, data, data, cfg, choices.len))[0];
    }

    fn remainder(k: *const Kernels, sc: *Scope, target: A, q: [5]A, data: A, joined: A, scales: A, norms: A, cfg: A, n: usize) ![2]A {
        return launch(sc, k.residual, &.{ target, q[0], q[1], q[2], q[3], q[4], data, joined, scales, norms, cfg }, 2, .{
            .{ &.{ ci(n), 2 }, .float32 }, .{ &.{ ci(n), 2 }, .float32 },
        }, n, 256, 0);
    }
};

// Duplicate a local packet in place of a link. A flat law has exact
// integer block sums even for the short block at the end of the shard.
fn duplicate(x: A) !A {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    return sc.out(try sc.concat(&.{ x, x }, 0));
}

test "dsv41_tp drawn fused: real Flash half, compact lanes, q, GPU and host residual packets" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var mdl: model.Dsv41Model = undefined;
    mdl.batch = .{ .draw_fused = try .init() };
    defer mdl.batch.draw_fused.?.deinit();
    const kernels = mdl.batch.fusedDraw(1).?;
    mdl.dspark = .{ .stages = &.{}, .targets = &.{}, .block = 5, .heads = .{
        .main_proj = undefined,
        .main_norm = undefined,
        .norm = undefined,
        .head = try sc.zeros(&.{ vocab, 256 }, .bfloat16),
        .embed = try sc.zeros(&.{ 2 * vocab, 256 }, .bfloat16),
        .conf = try sc.zeros(&.{ 1, 5376 }, .float32),
    } };
    mdl.head_part = .{ .lo = 0, .hi = vocab, .rows = vocab, .size = 2, .lin = undefined };
    var store: drawn.Store = .{};
    defer store.clear();
    var plan: drawn.Plan = .{ .store = &store };
    plan.add(1, .{ .key = .{ .seed = 32, .start = 11 }, .temperature = 1, .stops = &.{17} });
    const c = try drawn.Chain.init(&sc, &plan, &mdl.head_part);
    const got = try kernels.chain(&sc, &mdl, &c, try sc.zeros(&.{ 10, vocab }, .float32), try sc.zeros(&.{ 10, 5120 }, .bfloat16), try sc.ints(&.{ 1, 2 }, &.{2}), 2, 5, duplicate);
    try model.evalAll(&.{got});
    const result = mlx.mlx_array_data_float32(got) orelse return error.NoData;
    try std.testing.expectEqual(@as(usize, 20), store.offset);
    const factor = @as(f32, 1) / (2 * (vocab - 1));
    for (0..5) |j| {
        const mass = mlx.mlx_array_data_float32(store.mass[j]) orelse return error.NoData;
        const id: usize = @intFromFloat(result[20 + j * 3]);
        try std.testing.expect(id < vocab and id != 17 and mass[17] == 0 and mass[id] == 1 and mass[vocab - 1] == 1);
        try std.testing.expectApproxEqRel(factor, result[21 + j * 3], 1e-6);
        try std.testing.expectApproxEqRel(factor, result[22 + j * 3], 1e-6);
    }
    // Give p the exact support of q up to each possible refusal, then
    // leave only word 17. Check the actual host and GPU paths, bonus too.
    const sampled = @import("sampled.zig");
    const col = try sc.op2(mlx.mlx_equal, try sc.arange(0, vocab), try sc.i(17));
    const at = try sc.expand(try sc.arange(0, 6), 1);
    const logits = try sc.zeros(&.{ 6, vocab }, .float32);
    for (0..6) |kept| {
        var v: drawn.Verify = .{ .fused = kernels };
        defer v.clear();
        var law: sampled.Law = .{ .temperature = 1 };
        var ids: [5]u32 = undefined;
        try std.testing.expectEqual(5, try v.offer(.{ .store = &store, .i = 0 }, 0, &ids, &law));
        var d: sampled.Draws = .{};
        d.add(law, 6);
        const mask = try sc.op2(mlx.mlx_equal, col, try sc.op2(mlx.mlx_less, at, try sc.i(ci(kept))));
        const part = &mdl.head_part;
        const half = try sampled.Half.init(&sc, part, logits, mask, &d);
        const all = try v.exchange(&sc, part, half, 6, duplicate);
        const draw = try sampled.Drawn.init(&sc, part, all, &d);
        const ordinary = try draw.words(&sc, &d, .{ .ctx = null });
        const host = try v.finish(&sc, part, &draw, ordinary, 6, duplicate);
        v.gpu = true;
        const gpu = try v.finish(&sc, part, &draw, ordinary, 6, duplicate);
        try model.evalAll(&.{ host, gpu });
        var words = mlx.mlx_array_data_int32(host).?[0..6].*;
        try std.testing.expectEqual(@intFromBool(kept < 5), try v.settle(&sc, part, &words, duplicate));
        try std.testing.expectEqual(kept, round.kept(&words, &ids));
        if (kept < 5) try std.testing.expectEqual(17, words[kept]);
        try std.testing.expectEqualSlices(i32, &words, mlx.mlx_array_data_int32(gpu).?[0..6]);
    }
}
