//! An Engram layer's one-row launches at the release's widths against the plain path's words.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const tk = @import("testkit.zig");
const ours = @import("engram.zig");
const engram = @import("../engram.zig");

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
