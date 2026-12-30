//! Which of the model's products the kit's row kernel takes, and how a launch is filled up.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const tk = @import("testkit.zig");
const pieces = @import("../pieces.zig");

const t = std.testing;
const lane = kit.blocks.qmm.lane_qmm;

/// A rank's 8-bit matrices, outputs by inputs. Where the layers differ, those of 64 heads come before those of 32.
const products = .{
    .q_a = .{ 1024, 3072 },
    .kv_a = .{ 576, 3072 },
    .q_b = .{ 8192, 1024 },
    .q_b_indexed = .{ 4096, 1024 },
    .linear_gate = .{ 8192, 3072 },
    .linear_gate_indexed = .{ 4096, 3072 },
    .o_proj = .{ 3072, 8192 },
    .o_proj_indexed = .{ 3072, 4096 },
    .index_query = .{ 2048, 1024 },
    .index_key = .{ 128, 3072 },
    .index_heads = .{ 16, 3072 },
    .experts_in = .{ 1536, 3072 },
    .shared_gate_up = .{ 1536, 3072 },
    .experts_out_and_shared_down = .{ 3072, 2304 },
    .dense_gate_or_up = .{ 6912, 3072 },
    .dense_down = .{ 3072, 6912 },
    .ngram_key_or_value = .{ 3072, 1536 },
    .head = .{ 60416, 3072 },
    // The drafter's, which each rank holds whole but for the last.
    .fusion = .{ 3072, 6144 },
    .draft_gate_up = .{ 18432, 3072 },
    .draft_down = .{ 3072, 9216 },
    .correction_gate_up = .{ 6144, 3072 },
    .correction_down = .{ 128, 3072 },
    .correction_out = .{ 60416, 128 },
};

test "hy41_tp products: the kit's row kernel fits every 8-bit matrix of a rank" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    inline for (@typeInfo(@TypeOf(products)).@"struct".field_names) |name| {
        const p = @field(products, name);
        const m = try tk.blank(&g, &.{p[0]}, p[1], 8);
        errdefer std.debug.print("{s}\n", .{name});
        try t.expect(m.has(&.{p[0]}, p[1], 8) and lane.fits(m.w, m.scales, m.biases, 8, l.Packed.group));
    }
}

test "hy41_tp gpu products: the kit's row kernel takes each at 1 to 128 rows of BF16, and no F32" {
    try tk.needNax();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    inline for (@typeInfo(@TypeOf(products)).@"struct".field_names) |name| {
        const p = @field(products, name);
        const m = try tk.blank(&g, &.{p[0]}, p[1], 8);
        errdefer std.debug.print("{s}\n", .{name});
        for ([_]c_int{ 1, 2, 16, 17, 128, 129 }) |rows| {
            const y = try lane.qmm(try g.zeros(&.{ rows, p[1] }, .bfloat16), m.w, m.scales, m.biases, 8, l.Packed.group, g.s);
            try t.expectEqual(rows <= 128, y != null);
            if (y) |a| try t.expect(l.is(try g.adopt(a), .bfloat16, &.{ rows, p[0] }));
        }
        try t.expectEqual(null, try lane.qmm(try g.zeros(&.{ 1, p[1] }, .float32), m.w, m.scales, m.biases, 8, l.Packed.group, g.s));
    }
}

test "hy41_tp gpu products: a few rows are as near to the true ones as by the kit's kernel, and the others are the kit's" {
    try tk.needNax();
    var h = tk.Host.init(9);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var others: usize = 0;
    var all: usize = 0;
    for ([_][2]usize{ .{ 1024, 3072 }, .{ 640, 1024 }, .{ 64, 9216 } }) |s| {
        const n, const k = s;
        const m = try h.matrix(n, k, 8, 0.05);
        const p = try m.arrays(&g, &.{@intCast(n)});
        const x = try h.normal(6 * k, 1);
        const want = try h.alloc(f64, 6 * n);
        for (0..6) |r| {
            const row = try h.alloc(f64, k);
            for (row, x[r * k ..][0..k]) |*o, v| o.* = v;
            for (want[r * n ..][0..n], 0..) |*o, i| o.* = m.dot(i, row);
        }
        for (1..7) |rows| {
            const in = try tk.bf16Array(&g, x[0 .. rows * k], &.{ @intCast(rows), @intCast(k) });
            const got = try tk.words(&g, try p.fallback(&g, in, 8));
            const kits = try tk.words(&g, try g.adopt((try lane.qmm(in, p.w, p.scales, p.biases, 8, l.Packed.group, g.s)).?));
            var differ: usize = 0;
            for (got, kits) |a, b| differ += @intFromBool(a != b);
            const far = [_]f64{ tk.distance(got, want[0 .. rows * n]), tk.distance(kits, want[0 .. rows * n]) };
            errdefer std.debug.print("{d} x {d}, {d} rows: {e} and the kit's {e} from the true ones, {d} of {d} words differ\n", .{ n, k, rows, far[0], far[1], differ, got.len });
            try t.expect(far[0] < 1.02 * far[1]);
            if (rows > l.Packed.few) try t.expectEqual(0, differ);
            others += differ;
            all += got.len;
        }
    }
    errdefer std.debug.print("{d} of {d} words differ from the kit's\n", .{ others, all });
    try t.expect(others * 500 < all);
}

test "hy41_tp gpu products: those of a prompt's pieces have the words of the whole pass's" {
    try tk.needNax();
    defer pieces.least = null;
    pieces.least = pieces.trial_least;
    var h = tk.Host.init(17);
    defer h.deinit();
    const most = 959;
    for ([_][2]c_int{ products.o_proj, products.o_proj_indexed, products.experts_out_and_shared_down }) |s| {
        const n: usize, const k: usize = .{ @intCast(s[0]), @intCast(s[1]) };
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const p = try (try h.matrix(n, k, 8, 0.05)).arrays(&g, &.{s[0]});
        const x = try tk.bf16Array(&g, try h.normal(most * k, 1), &.{ most, s[1] });
        for ([_]c_int{ 384, 385, 500, 640, most }) |rows| {
            const in = try g.sliceAxis(x, 0, 0, rows);
            const cut: pieces.Cut = .of(rows);
            const whole = try tk.words(&g, try p.times(&g, in, 8));
            var differ: usize = 0;
            for (0..cut.n) |i| {
                const words = try tk.words(&g, try p.times(&g, try cut.part(&g, in, i), 8));
                for (words, whole[@as(usize, @intCast(cut.at[i])) * n ..][0..words.len]) |a, b| differ += @intFromBool(a != b);
            }
            errdefer std.debug.print("{d} x {d}, {d} rows in {d} pieces: {d} of {d} words differ\n", .{ n, k, rows, cut.n, differ, whole.len });
            try t.expect(cut.n > 1);
            try t.expectEqual(0, differ);
        }
    }
}

test "hy41_tp products: MLX takes wide outputs from 28 rows and all products beyond the lane limit" {
    for ([_]usize{ 576, 1024, 1536, 3071, 3072, 4096, 18432 }) |outputs| {
        for ([_]usize{ 5, 129, 192 }) |rows| try t.expect(!l.Packed.inLanes(rows, outputs));
        for ([_]usize{ 6, 27 }) |rows| try t.expect(l.Packed.inLanes(rows, outputs));
        for ([_]usize{ 28, 64, 128 }) |rows| try t.expectEqual(outputs < 3072, l.Packed.inLanes(rows, outputs));
    }
}

test "hy41_tp gpu products: from 28 rows on those of 3,072 outputs and more are MLX's, as near to the true ones as the kit's" {
    try tk.needNax();
    var h = tk.Host.init(13);
    defer h.deinit();
    const most = 128;
    for ([_][2]usize{ .{ 1024, 3072 }, .{ 3072, 2304 }, .{ 192, 8192 } }) |s| {
        const n, const k = s;
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const m = try h.matrix(n, k, 8, 0.05);
        const p = try m.arrays(&g, &.{@intCast(n)});
        const x = try h.normal(most * k, 1);
        const want = try h.alloc(f64, most * n);
        const row = try h.alloc(f64, k);
        for (0..most) |r| {
            for (row, x[r * k ..][0..k]) |*o, v| o.* = v;
            for (want[r * n ..][0..n], 0..) |*o, i| o.* = m.dot(i, row);
        }
        for ([_]usize{ 27, 28, 40, 64, 65, 128 }) |rows| {
            const in = try tk.bf16Array(&g, x[0 .. rows * k], &.{ @intCast(rows), @intCast(k) });
            const kits = try tk.words(&g, try g.adopt((try lane.qmm(in, p.w, p.scales, p.biases, 8, l.Packed.group, g.s)).?));
            const plain = try tk.words(&g, try g.qmm(in, p.w, p.scales, p.biases, l.Packed.group, 8));
            var differ: usize = 0;
            for (kits, plain) |a, b| differ += @intFromBool(a != b);
            try t.expect(differ > 0);
            try t.expectEqualSlices(u16, if (rows >= l.mlx_wide and n >= l.mlx_outputs) plain else kits, try tk.words(&g, try p.times(&g, in, 8)));
            const far = [_]f64{ tk.distance(plain, want[0 .. rows * n]), tk.distance(kits, want[0 .. rows * n]) };
            errdefer std.debug.print("{d} x {d}, {d} rows: MLX's {e}, the kit's {e} from the true ones\n", .{ n, k, rows, far[0], far[1] });
            try t.expect(far[0] < 3 * far[1]);
        }
    }
}

test "hy41_tp launches: a few dozen large threadgroups are filled up to the cores, others stay as they are" {
    const Case = struct { rows: c_int, each: c_int, cores: c_int = 80, grid: c_int };
    for ([_]Case{
        .{ .rows = 1, .each = 16, .grid = 5 },
        .{ .rows = 1, .each = 24, .grid = 4 },
        .{ .rows = 2, .each = 32, .grid = 3 },
        .{ .rows = 3, .each = 32, .grid = 3 },
        .{ .rows = 1, .each = 4, .grid = 1 },
        .{ .rows = 129, .each = 2, .grid = 129 },
        .{ .rows = 1, .each = 16, .cores = 0, .grid = 1 },
    }) |c| try t.expectEqual(c.grid, l.filled(c.rows, c.each, c.cores));
}
