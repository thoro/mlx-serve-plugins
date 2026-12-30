//! For two halves of one prompt, sort slots and run the routed products once.
//! Route and project each half at its original width. Only the middle sees all rows.
const std = @import("std");
const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const A = kit.mlx.mlx_array;
const Graph = ops.Graph;
const bank = @import("fast/experts.zig");
const ff = @import("experts.zig");
const Config = @import("../config.zig").Config;

/// `HY41TP_READ_ONCE` and `HY41TP_INDEX_SHARE`: on, but for `0`.
pub fn wanted(value: ?[]const u8) bool {
    return !std.mem.eql(u8, value orelse return true, "0");
}

// A peer with only the first version of read-once stops here.
const original_rows = 2560;

/// Only for a pass already cut in two. The ranks must agree on the order of sums
/// even if just one has the blocked weights or accepts a kernel.
pub fn takes(enabled: bool, wide: bool, rows: c_int) bool {
    const limit: c_int = if (wide) bank.max_rows else original_rows;
    return enabled and rows <= limit;
}

test "hy41_tp read once: keep the schedule through changes of sorted tile and a merged tail" {
    for ([_]c_int{ 2048, 2560, 2561, 3071, 3072, 3713, 3839, 3840, 4096, 6144, 7680, 8192, 8703, 8704 }) |rows| {
        try std.testing.expect(takes(wanted(null), true, rows));
        try std.testing.expect(!takes(wanted("0"), true, rows));
    }
    try std.testing.expect(takes(true, false, 2560));
    try std.testing.expect(!takes(true, false, 2561));
    try std.testing.expect(!takes(true, true, bank.max_rows + 1));
}

const Front = struct {
    low: A,
    shared: A,
    route: bank.Route,

    fn project(g: *Graph, w: *const bank.Weights, x: A, route: bank.Route) !Front {
        return .{ .low = try w.latent.times(g, x, 8), .shared = try w.shared.times(g, x, 8), .route = route };
    }

    fn from(g: *Graph, cfg: *const Config, m: *const ff.Experts, w: *const bank.Weights, x: A) !?Front {
        const to = try ff.route(g, cfg, m, x, false);
        if (bank.refusal(g.s, w, x, to.ids, to.weights) != null) return null;
        return try project(g, w, x, to);
    }
};

/// The rows returned to the two close products stay in their original order. Sorting
/// and the inverse use the same numbering because all four arrays are A then B.
fn together(g: *Graph, w: *const bank.Weights, a: Front, b: Front) !?[2]A {
    const low = try g.concat(&.{ a.low, b.low }, 0);
    const shared = try g.concat(&.{ a.shared, b.shared }, 0);
    const to: bank.Route = .{
        .ids = try g.concat(&.{ a.route.ids, b.route.ids }, 0),
        .weights = try g.concat(&.{ a.route.weights, b.route.weights }, 0),
    };
    const middle = (try bank.joined(g, w, low, shared, to, false)) orelse return null;
    const cut = ops.shape(a.low)[0];
    return .{
        try w.close.times(g, try g.sliceAxis(middle, 0, 0, cut), 8),
        try w.close.times(g, try g.sliceAxis(middle, 0, cut, ops.shape(low)[0]), 8),
    };
}

/// Null asks the caller to keep the separate expert paths. No collective here:
/// a rank that declines a kernel still meets the peer at exactly the same sums.
pub fn products(g: *Graph, cfg: *const Config, m: *const ff.Experts, x: A, y: A) !?[2]A {
    if (ops.shape(x)[0] <= bank.planned or ops.shape(y)[0] <= bank.planned or
        cfg.num_experts_per_tok != bank.topk or m.gate_up.bits != 4 or
        !@import("fast/launch.zig").ready(g.s)) return null;
    const w = m.codes(cfg.swiglu_limit);
    const a = (try Front.from(g, cfg, m, &w, x)) orelse return null;
    // Hand A over before a reader of B's sum can make the GPU wait for it.
    try ops.asyncMany(&.{ a.low, a.shared, a.route.ids, a.route.weights });
    const b = (try Front.from(g, cfg, m, &w, y)) orelse return null;
    const pair = (try together(g, &w, a, b)) orelse return null;
    if (ff.watch) |watch| {
        try watch(a.route.ids);
        try watch(b.route.ids);
    }
    return pair;
}

test "hy41_tp read once: on but for a zero" {
    try std.testing.expect(wanted(null) and wanted("1") and !wanted("0"));
}

test "hy41_tp gpu read once: combined sorted products keep every BF16 word of both closes" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, kit.mlx.gpuStream());
    defer root.deinit();
    const w = try timing.expertsOf(&root, 4);
    const previous = bank.prompt_blocks;
    defer bank.prompt_blocks = previous;
    bank.prompt_blocks = true;
    // The wider joins must read the blocks. A silent fallback would multiply by zeros.
    var blocked = w;
    blocked.blocks = .{ .gate_up = try bank.inBlocks(&root, w.gate_up), .down = try bank.inBlocks(&root, w.down) };
    blocked.gate_up = try tk.blank(&root, &.{ 512, 2, 768 }, 1536, 4);
    blocked.down = try tk.blank(&root, &.{ 512, 1536 }, 768, 4);
    var prng = std.Random.DefaultPrng.init(42);
    // Include both changes of tile (3,072 gate/up, 3,840 down), odd cuts and a merged tail.
    for ([_][2]c_int{
        .{ 768, 768 },   .{ 1024, 1024 }, .{ 1021, 1027 }, .{ 1151, 1150 }, .{ 1280, 1280 },
        .{ 1533, 1539 }, .{ 1853, 1860 }, .{ 1920, 1920 }, .{ 2048, 2048 }, .{ 3069, 3075 },
        .{ 4096, 4096 }, .{ 4349, 4354 }, .{ 4352, 4352 },
    }) |sizes| {
        var g = root.scope();
        defer g.deinit();
        var front: [2]Front = undefined;
        var want: [2]A = undefined;
        for (sizes, &front, &want) |n, *f, *ref| {
            const ids = try g.a.alloc([bank.topk]u32, @intCast(n));
            defer g.a.free(ids);
            _ = timing.picks(prng.random(), ids, @intCast(n));
            const to: bank.Route = .{
                .ids = try g.fromSlice(u32, @as([*]const u32, @ptrCast(ids.ptr))[0 .. ids.len * bank.topk], &.{ n, bank.topk }),
                .weights = try timing.normal(&g, &.{ n, bank.topk }, .float32, 0.2),
            };
            const x = try timing.normal(&g, &.{ n, 3072 }, .bfloat16, 0.03);
            ref.* = (try bank.half(&g, &w, x, to, false)) orelse return error.Declined;
            try ops.eval(ref.*);
            f.* = try Front.project(&g, &w, x, to);
        }
        const source = if (sizes[0] + sizes[1] > original_rows) &blocked else &w;
        const got = (try together(&g, source, front[0], front[1])) orelse return error.Declined;
        for (want, got) |old, new| try std.testing.expectEqualSlices(u16, try tk.words(&g, old), try tk.words(&g, new));
    }
}
