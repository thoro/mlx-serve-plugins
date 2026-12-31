//! For two halves of one prompt, sort slots and run the routed products once.
//! Route and project each half at its original width. Only the middle sees all rows.
const std = @import("std");
const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const A = kit.mlx.mlx_array;
const Graph = ops.Graph;
const bank = @import("fast/experts.zig");
const ff = @import("experts.zig");
const pieces = @import("pieces.zig");
const Config = @import("../config.zig").Config;

/// The most rows of a pass whose halves read the experts in one launch. Above, that launch lost 15.5 ms a prompt with one copy of the experts
/// (30 December, both Macs), where each half's own had been slower in a bench on one.
const most_rows = 2560;

/// The ranks follow the same order of sums even where a kernel declines.
pub fn takes(rows: c_int) bool {
    return rows <= most_rows;
}

/// The most rows of such a pass over the experts of `m`, 0 where their pack has no joint launch: each half then reads them itself.
pub fn most(cfg: *const Config, m: *const ff.Experts) c_int {
    return if (cfg.num_experts_per_tok == bank.topk and m.gate_up.bits == 4) most_rows else 0;
}

test "hy41_tp read once: a pass of up to 2,560 rows, whatever the sorted tile" {
    for ([_]c_int{ 960, 2048, 2560, 2561, 3071, 3072, 3840, 4096, 8704 }) |rows| try std.testing.expectEqual(rows <= 2560, takes(rows));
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

/// Whether each half has a sum launch of its own behind the joint products. The first half's sum then waits for nothing of the second's, whose
/// shared product and sum run while the first one's crosses the link: the GPU had only the second close to do in that time. Set by a trial alone.
pub var behind_send = false;
/// Calls that did.
pub var sent_first: usize = 0;

fn together(g: *Graph, w: *const bank.Weights, parts: [2]Front) !?[2]A {
    var out = (try beforeClose(g, w, parts)) orelse return null;
    for (&out) |*o| o.* = try w.close.times(g, o.*, 8);
    return out;
}

/// The rows returned to the close products stay in their original order. Sorting
/// and the inverse use the same numbering because all arrays are the parts in turn.
fn beforeClose(g: *Graph, w: *const bank.Weights, parts: [2]Front) !?[2]A {
    var low: [2]A = undefined;
    var shared: [2]A = undefined;
    var ids: [2]A = undefined;
    var weights: [2]A = undefined;
    for (parts, 0..) |p, i| {
        low[i] = p.low;
        shared[i] = p.shared;
        ids[i] = p.route.ids;
        weights[i] = p.route.weights;
    }
    const to: bank.Route = .{ .ids = try g.concat(&ids, 0), .weights = try g.concat(&weights, 0) };
    if (behind_send) if (try bank.joinedEach(2, g, w, try g.concat(&low, 0), shared, to)) |out| {
        sent_first +%= 1;
        return out;
    };
    const middle = (try bank.joined(g, w, try g.concat(&low, 0), try g.concat(&shared, 0), to, false)) orelse return null;
    var out: [2]A = undefined;
    var at: c_int = 0;
    for (parts, &out) |p, *o| {
        const rows = ops.shape(p.low)[0];
        o.* = try g.sliceAxis(middle, 0, at, at + rows);
        at += rows;
    }
    return out;
}

/// Both halves' parts, the first one's in its pieces.
pub const Both = struct { first: [pieces.most]A, second: A };

/// Null asks the caller to keep the separate expert paths. No collective here:
/// a rank that declines a kernel still meets the peer at exactly the same sums.
pub fn products(g: *Graph, cfg: *const Config, m: *const ff.Experts, x: A, y: A, cut: *const pieces.Cut) !?Both {
    if (!takesHalves(g, cfg, m, x, y)) return null;
    const w = m.codes(cfg.swiglu_limit);
    const a = (try Front.from(g, cfg, m, &w, x)) orelse return null;
    // Hand A over before a reader of B's sum can make the GPU wait for it.
    try ops.asyncMany(&.{ a.low, a.shared, a.route.ids, a.route.weights });
    const b = (try Front.from(g, cfg, m, &w, y)) orelse return null;
    const sums = (try beforeClose(g, &w, .{ a, b })) orelse return null;
    if (ff.watch) |watch| {
        try watch(a.route.ids);
        try watch(b.route.ids);
    }
    return .{ .first = try cut.times(g, &m.close, sums[0]), .second = try m.close.times(g, sums[1]) };
}

fn takesHalves(g: *const Graph, cfg: *const Config, m: *const ff.Experts, x: A, y: A) bool {
    return ops.shape(x)[0] > bank.planned and ops.shape(y)[0] > bank.planned and
        most(cfg, m) > 0 and
        @import("fast/launch.zig").ready(g.s);
}

test "hy41_tp gpu read once: combined sorted products keep every BF16 word of both closes" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, kit.mlx.gpuStream());
    defer root.deinit();
    const w = try timing.expertsOf(&root, 4);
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
        const source = if (sizes[0] + sizes[1] > most_rows) &blocked else &w;
        defer behind_send = false;
        for ([_]bool{ false, true }) |each| {
            behind_send = each;
            const before = sent_first;
            const got = (try together(&g, source, front)) orelse return error.Declined;
            try std.testing.expectEqual(before + @intFromBool(each), sent_first);
            // B's first: A must not lean on having been made before it.
            for ([_]usize{ 1, 0 }) |i| try std.testing.expectEqualSlices(u16, try tk.words(&g, want[i]), try tk.words(&g, got[i]));
        }
    }
}
