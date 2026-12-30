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

    /// `large`: as the rows' own call would route them (`Rows.large`).
    fn from(g: *Graph, cfg: *const Config, m: *const ff.Experts, w: *const bank.Weights, x: A, large: bool) !?Front {
        const to = try ff.route(g, cfg, m, x, large);
        if (bank.refusal(g.s, w, x, to.ids, to.weights) != null) return null;
        return try project(g, w, x, to);
    }
};

/// Whether each half has a sum launch of its own behind the joint products. The first half's sum then waits for nothing of the second's, whose
/// shared product and sum run while the first one's crosses the link: the GPU had only the second close to do in that time. Set by a trial alone.
pub var behind_send = false;
/// Calls that did.
pub var sent_first: usize = 0;

fn together(comptime n: usize, g: *Graph, w: *const bank.Weights, parts: [n]Front) !?[n]A {
    var out = (try beforeClose(n, g, w, parts)) orelse return null;
    for (&out) |*o| o.* = try w.close.times(g, o.*, 8);
    return out;
}

/// The rows returned to the close products stay in their original order. Sorting
/// and the inverse use the same numbering because all arrays are the parts in turn.
fn beforeClose(comptime n: usize, g: *Graph, w: *const bank.Weights, parts: [n]Front) !?[n]A {
    var low: [n]A = undefined;
    var shared: [n]A = undefined;
    var ids: [n]A = undefined;
    var weights: [n]A = undefined;
    for (parts, 0..) |p, i| {
        low[i] = p.low;
        shared[i] = p.shared;
        // A few rows' router gives its picks in another type than a pass's.
        ids[i] = if (ops.dtype(p.route.ids) == ops.dtype(parts[0].route.ids)) p.route.ids else try g.astype(p.route.ids, ops.dtype(parts[0].route.ids));
        weights[i] = if (ops.dtype(p.route.weights) == ops.dtype(parts[0].route.weights)) p.route.weights else try g.astype(p.route.weights, ops.dtype(parts[0].route.weights));
    }
    const to: bank.Route = .{ .ids = try g.concat(&ids, 0), .weights = try g.concat(&weights, 0) };
    if (behind_send) if (try bank.joinedEach(n, g, w, try g.concat(&low, 0), shared, to)) |out| {
        sent_first +%= 1;
        return out;
    };
    const middle = (try bank.joined(g, w, try g.concat(&low, 0), try g.concat(&shared, 0), to, false)) orelse return null;
    var out: [n]A = undefined;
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
    const a = (try Front.from(g, cfg, m, &w, x, false)) orelse return null;
    // Hand A over before a reader of B's sum can make the GPU wait for it.
    try ops.asyncMany(&.{ a.low, a.shared, a.route.ids, a.route.weights });
    const b = (try Front.from(g, cfg, m, &w, y, false)) orelse return null;
    const sums = (try beforeClose(2, g, &w, .{ a, b })) orelse return null;
    if (ff.watch) |watch| {
        try watch(a.route.ids);
        try watch(b.route.ids);
    }
    return .{ .first = try cut.times(g, &m.close, sums[0]), .second = try m.close.times(g, sums[1]) };
}

/// Halves of a pass that was cut for its round alone have few rows each (`ride.short`): there the three parts' rows count, not a half's.
fn takesHalves(g: *const Graph, cfg: *const Config, m: *const ff.Experts, x: A, y: A) bool {
    return (@import("ride.zig").short or (ops.shape(x)[0] > bank.planned and ops.shape(y)[0] > bank.planned)) and
        cfg.num_experts_per_tok == bank.topk and m.gate_up.bits == 4 and
        @import("fast/launch.zig").ready(g.s);
}

/// The halves' parts, and the round's where it was read with them.
pub const With = struct { a: A, b: A, c: ?A };

/// Whether a round's `c` rows go into the launch of halves of `a` and `b` rows: up to the rows one launch read before it took wider
/// passes, above which it lost with one copy of the experts. Row counts alone, so both ranks say the same.
pub fn rides(a: c_int, b: c_int, c: c_int) bool {
    return a + b + c <= original_rows;
}

test "hy41_tp read once: a round's rows join the halves' launch up to 2,560 rows in all" {
    try std.testing.expect(rides(1024, 1024, 128));
    try std.testing.expect(rides(1216, 1216, 128));
    try std.testing.expect(!rides(1216, 1217, 128));
    try std.testing.expect(!rides(1280, 1279, 9));
    try std.testing.expect(rides(1280, 1271, 9));
}

/// `products` with the rows `z` of a round that rides in the pass (`ride.zig`), routed as `large` says. Where the round's rows are
/// declined or too many (`rides`) the halves still read together and `c` is null: its own call then. Null keeps all three apart. The
/// same sums each time.
pub fn productsWith(g: *Graph, cfg: *const Config, m: *const ff.Experts, x: A, y: A, z: A, large: bool) !?With {
    if (!takesHalves(g, cfg, m, x, y)) return null;
    const w = m.codes(cfg.swiglu_limit);
    const a = (try Front.from(g, cfg, m, &w, x, false)) orelse return null;
    try ops.asyncMany(&.{ a.low, a.shared, a.route.ids, a.route.weights });
    const b = (try Front.from(g, cfg, m, &w, y, false)) orelse return null;
    if (rides(ops.shape(x)[0], ops.shape(y)[0], ops.shape(z)[0])) if (try Front.from(g, cfg, m, &w, z, large)) |c| if (try together(3, g, &w, .{ a, b, c })) |all| {
        if (ff.watch) |watch| for ([_]Front{ a, b, c }) |f| try watch(f.route.ids);
        return .{ .a = all[0], .b = all[1], .c = all[2] };
    };
    const pair = (try together(2, g, &w, .{ a, b })) orelse return null;
    if (ff.watch) |watch| for ([_]Front{ a, b }) |f| try watch(f.route.ids);
    return .{ .a = pair[0], .b = pair[1], .c = null };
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
        defer behind_send = false;
        for ([_]bool{ false, true }) |each| {
            behind_send = each;
            const before = sent_first;
            const got = (try together(2, &g, source, front)) orelse return error.Declined;
            try std.testing.expectEqual(before + @intFromBool(each), sent_first);
            // B's first: A must not lean on having been made before it.
            for ([_]usize{ 1, 0 }) |i| try std.testing.expectEqualSlices(u16, try tk.words(&g, want[i]), try tk.words(&g, got[i]));
        }
    }
}

test "hy41_tp gpu read once: a round's rows that ride have the sorted kernel's words whoever shares the launch, near the plan's, and both halves keep theirs" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, kit.mlx.gpuStream());
    defer root.deinit();
    const w = try timing.expertsOf(&root, 4);
    const previous = bank.prompt_blocks;
    defer bank.prompt_blocks = previous;
    bank.prompt_blocks = true;
    var blocked = w;
    blocked.blocks = .{ .gate_up = try bank.inBlocks(&root, w.gate_up), .down = try bank.inBlocks(&root, w.down) };
    blocked.gate_up = try tk.blank(&root, &.{ 512, 2, 768 }, 1536, 4);
    blocked.down = try tk.blank(&root, &.{ 512, 1536 }, 768, 4);
    var prng = std.Random.DefaultPrng.init(43);
    // The least halves a pass is cut into, odd cuts, and the most beside writers; riders of 9 rows, of one tile, of odd widths and of a
    // round's most. The last join is wider than the first read-once took, so it must read the blocks.
    for ([_][3]c_int{ .{ 480, 480, 9 }, .{ 1024, 1024, 16 }, .{ 1021, 1027, 97 }, .{ 768, 768, 128 }, .{ 1151, 1150, 192 }, .{ 1280, 1279, 128 } }) |sizes| {
        var g = root.scope();
        defer g.deinit();
        var front: [3]Front = undefined;
        var alone: [3]A = undefined;
        for (sizes, &front, &alone) |n, *f, *ref| {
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
        const source = if (sizes[0] + sizes[1] + sizes[2] > original_rows) &blocked else &w;
        const got = (try together(3, &g, source, front)) orelse return error.Declined;
        behind_send = true;
        defer behind_send = false;
        for (got, (try together(3, &g, source, front)) orelse return error.Declined) |old, new| try std.testing.expectEqualSlices(u16, try tk.words(&g, old), try tk.words(&g, new));
        behind_send = false;
        for (alone[0..2], got[0..2]) |old, new| try std.testing.expectEqualSlices(u16, try tk.words(&g, old), try tk.words(&g, new));
        // Whichever rows share its launch, and from either copy of the weights.
        const other = (try together(2, &g, &w, .{ front[2], front[0] })) orelse return error.Declined;
        try std.testing.expectEqualSlices(u16, try tk.words(&g, other[0]), try tk.words(&g, got[2]));
        // A round alone reads its rows through a plan, which adds in another order: last bits of a word, never another row's numbers.
        const flat = [_]c_int{-1};
        const plan = try g.astype(alone[2], .float32);
        const far = try g.max(try g.reshape(try g.abs(try g.sub(try g.astype(got[2], .float32), plan)), &flat), 0, false);
        const most = try g.max(try g.reshape(try g.abs(plan), &flat), 0, false);
        try ops.eval(far);
        try ops.eval(most);
        var d: [2]f32 = undefined;
        try kit.mlx.check(kit.mlx.mlx_array_item_float32(&d[0], far));
        try kit.mlx.check(kit.mlx.mlx_array_item_float32(&d[1], most));
        try std.testing.expect(d[1] > 0 and d[0] < 0.05 * d[1]);
    }
}
