//! An Engram layer's one-row launches at the release's widths against the plain path's words.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const tk = @import("testkit.zig");
const ours = @import("engram.zig");
const engram = @import("../engram.zig");
const hc = @import("hc.zig");

const t = std.testing;
const width = 3072;
const heads = 16;
const each = 96;
/// Numbers of spread `by` around `mid`, BF16 `[n]`.
fn vector(h: *tk.Host, g: *l.Graph, n: usize, mid: f32, by: f32) !l.Array {
    const x = try h.normal(n, by);
    for (x) |*v| v.* = tk.bf16(mid + v.*);
    return tk.bf16Array(g, x, &.{@intCast(n)});
}

/// What four tables found for a token, as it comes off the link: BF16 numbers in F32.
fn finds(h: *tk.Host, g: *l.Graph, tables: usize) !l.Array {
    return g.fromSlice(f32, try h.normal(tables * heads * each, 0.02), &.{ @intCast(tables), 1, heads, each });
}

test "hy41_tp gpu engram: the rows of all Engram tables in one launch have the words of each by itself" {
    try tk.needNax();
    var h = tk.Host.init(71);
    defer h.deinit();
    for (0..8) |_| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const found = try finds(&h, &g, 4);
        var tables: [4]engram.Table = undefined;
        for (&tables) |*x| x.head_norms = try g.reshape(try vector(&h, &g, heads * each, 1, 0.2), &.{ heads, each });
        const all = (try engram.rowsAtOnce(&g, &tables, found)) orelse return error.Declined;
        for (&tables, 0..) |*x, i| {
            const n: c_int = @intCast(i);
            const alone = try engram.rowOf(&g, x, try g.reshape(try g.sliceAxis(found, 0, n, n + 1), &.{ 1, heads, each }), .bfloat16);
            try t.expectEqualSlices(u16, try tk.words(&g, alone), try tk.words(&g, try g.sliceAxis(all, 0, n, n + 1)));
        }
        // The fault: the next table's norm.
        const held = ours.found_kernel;
        ours.found_kernel = try h.faulty(&held, "t == 1 ? norm1", "t == 1 ? norm2");
        defer ours.found_kernel = held;
        const other = (try engram.rowsAtOnce(&g, &tables, found)) orelse return error.Declined;
        try t.expect(!std.mem.eql(u16, try tk.words(&g, all), try tk.words(&g, other)));
    }
}

/// One row before a table: streams, what waits in them, the table's vectors and its products. Every number is held as the release holds it.
const Gate = struct {
    x: hc.Streams,
    table: engram.Table,
    each: [hc.mult]engram.Table.Stream,
    products: [engram.most_early]l.Array,

    /// `size`: the streams' spread; `lean`: how far the keys lean towards their stream, so that the gates open or close.
    fn init(c: *Gate, h: *tk.Host, g: *l.Graph, size: f32, lean: f32) !void {
        const rows = try h.normal(hc.mult * width, size);
        c.x = .{
            .h = try g.fromSlice(f32, rows, &.{ 1, hc.mult, width }),
            .gates = try g.fromSlice(f32, try h.normal(2 * hc.mult, 0.5), &.{ 1, 2 * hc.mult }),
            .y = try tk.bf16Array(g, try h.normal(width, 3), &.{ 1, width }),
            .norm = try g.fromSlice(f32, try h.normal(width, 1), &.{width}),
        };
        var kinds: [3][hc.mult]l.Array = undefined;
        var biases: [1 + hc.mult]l.Array = undefined;
        for (&biases, &c.products, 0..) |*b, *p, i| {
            b.* = try vector(h, g, width, 0, 0.1);
            const x = try h.normal(width, 1);
            if (i > 0) for (x, rows[(i - 1) * width ..][0..width], 0..) |*v, r, d| {
                v.* = tk.bf16(v.* + (if (i % 2 == 0) lean else -lean) * r / size * @as(f32, if (d % 7 == 0) 0.5 else 1));
            };
            p.* = try tk.bf16Array(g, x, &.{ 1, width });
        }
        for (&kinds, [_]f32{ 1, 1, 0 }) |*kind, mid| for (kind) |*x| {
            x.* = try vector(h, g, width, mid, 0.2);
        };
        for (&c.each, 0..) |*s, i| s.* = .{ .key = .{ .m = undefined, .bias = biases[1 + i] }, .key_norm = kinds[0][i], .query_norm = kinds[1][i], .scale = kinds[2][i] };
        const gamma = try vector(h, g, width, 0, 0.3);
        c.table.value = .{ .m = undefined, .bias = biases[0] };
        c.table.gamma = gamma;
        c.table.streams = &c.each;
        c.table.vectors = .{ .bias = try stack(g, &biases), .key_norm = try stack(g, &kinds[0]), .query_norm = try stack(g, &kinds[1]), .scale = try stack(g, &kinds[2]), .gamma = gamma };
    }

    fn stack(g: *l.Graph, xs: []const l.Array) !l.Array {
        return g.reshape(try g.concat(xs, 0), &.{ @intCast(xs.len), width });
    }

    /// The words of the streams that one launch makes, or the ones it takes the place of.
    fn streams(c: *const Gate, g: *l.Graph, one: bool, quiet: bool) ![]const u32 {
        ours.at_once = one;
        defer ours.at_once = true;
        const silent = try g.equal(try g.fromSlice(i32, &.{@intFromBool(quiet)}, &.{1}), try g.fromSlice(i32, &.{1}, &.{1}));
        const out = try g.contiguous(try engram.settledWith(g, &c.table, c.x, c.products[0], &c.products, silent, .{ .norm = 1e-5, .hc = 1e-6, .magnitude = 1.7 }));
        try kit.mlx_ops.eval(out);
        return @ptrCast((kit.mlx.mlx_array_data_float32(out) orelse return error.NoData)[0 .. hc.mult * width]);
    }
};

test "hy41_tp gpu engram gate: a table's part in the streams by one launch has the words of the launches it takes the place of" {
    try tk.needNax();
    ours.gate_kernel.handle = null;
    var h = tk.Host.init(73);
    defer h.deinit();
    for (0..16) |round| {
        errdefer std.debug.print("round {d}\n", .{round});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var c: Gate = undefined;
        try c.init(&h, &g, ([_]f32{ 2, 0.01, 200 })[round % 3], ([_]f32{ 0, 0.05, 1, 10 })[round % 4]);
        const today = try c.streams(&g, false, false);
        if (round == 0) try t.expectEqual(null, ours.gate_kernel.handle);
        try t.expectEqualSlices(u32, today, try c.streams(&g, true, false));
        // A text runs once its kernel is there.
        try t.expect(ours.gate_kernel.handle != null);
        // At a silent token the table adds nothing, and the sublayer's output is there all the same.
        const quiet = try c.streams(&g, false, true);
        try t.expectEqualSlices(u32, quiet, try c.streams(&g, true, true));
        try t.expect(!std.mem.eql(u32, today, quiet));
        // The faults: the next key's bias, the value's norm for the key's, `y` by the wrong gate, no root, a silent token that is not.
        for ([_][2][]const u8{
            .{ "bias[(1 + s) * D + first + i]", "bias[(1 + (s + 1) % HC) * D + first + i]" },
            .{ "bfloat(k[i] * k_inv)", "bfloat(k[i] * v_inv)" },
            .{ "h[i] = fma(gates_in[HC + s],", "h[i] = fma(gates_in[s]," },
            .{ "metal::precise::sqrt(size > 1e-6f ? size : 1e-6f)", "(size > 1e-6f ? size : 1e-6f)" },
            .{ "silent[0] ? 0.0f : add", "silent[0] ? add : add" },
        }, 0..) |f, i| {
            errdefer std.debug.print("the fault {s}\n", .{f[1]});
            const held = ours.gate_kernel;
            ours.gate_kernel = try h.faulty(&held, f[0], f[1]);
            defer ours.gate_kernel = held;
            const silent = i == 4;
            try t.expect(!std.mem.eql(u32, if (silent) quiet else today, try c.streams(&g, true, silent)));
        }
    }
}
