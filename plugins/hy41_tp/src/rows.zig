//! What all layers of a forward know of its rows: whose they are, where they stand, and how their rotary keys turn. The rows of all users go
//! through the layers as one matrix, each user's `each` rows behind those of the one before it.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const config = @import("../config.zig");
const Config = config.Config;

const mlx = kit.mlx;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const shape = kit.mlx_ops.shape;

pub const Token = fast.indexer.Token;

pub const Rows = struct {
    tokens: []const Token,
    users: usize,
    each: usize,
    /// F32 `[rows, rotary]`, the cosines, then the sines: at each row's token on an indexed layer, at its group's first token there, and at
    /// its token on a window layer.
    indexed: A,
    group: A,
    window: A,

    /// `by` is what `turns` gives. The arrays are `g`'s, the tokens its allocator's.
    pub fn init(g: *Graph, by: A, c: *const Ctx) !Rows {
        const each: usize = @intCast(c.rows);
        const users: usize = @intCast(c.slots);
        const n = users * each;
        const tokens = try g.a.alloc(Token, n);
        errdefer g.a.free(tokens);
        const places = try g.a.alloc(f32, 3 * n);
        defer g.a.free(places);
        for (tokens, 0..) |*t, i| {
            t.* = .{ .user = @intCast(i / each), .at = c.positions[i / each] + @as(u32, @intCast(i % each)) };
            places[i] = @floatFromInt(t.at);
            places[n + i] = @floatFromInt(t.at / config.pool * config.pool);
            places[2 * n + i] = places[i];
        }
        const angles = try g.mul(try g.fromSlice(f32, places, &.{ 3, @intCast(n), 1 }), by);
        const both = try g.concat(&.{ try g.cos(angles), try g.sin(angles) }, 2);
        var sets: [3]A = undefined;
        for (&sets, 0..) |*s, i| s.* = try g.reshape(try g.sliceAxis(both, 0, @intCast(i), @intCast(i + 1)), &.{ @intCast(n), -1 });
        return .{ .tokens = tokens, .users = users, .each = each, .indexed = sets[0], .group = sets[1], .window = sets[2] };
    }

    pub fn deinit(r: *const Rows, g: *Graph) void {
        g.a.free(r.tokens);
    }

    /// The last row alone, of one user's. It lives no longer than `r`.
    pub fn last(r: *const Rows, g: *Graph) !Rows {
        return .{
            .tokens = r.tokens[r.each - 1 ..],
            .users = 1,
            .each = 1,
            .indexed = try lastOf(g, r.indexed),
            .group = try lastOf(g, r.group),
            .window = try lastOf(g, r.window),
        };
    }

    /// The rows of user `u` in `x` `[rows, ..]`.
    pub fn of(r: *const Rows, g: *Graph, x: A, u: usize) !A {
        return g.sliceAxis(x, 0, @intCast(u * r.each), @intCast((u + 1) * r.each));
    }
};

/// `x`'s last row.
pub fn lastOf(g: *Graph, x: A) !A {
    return g.sliceAxis(x, 0, shape(x)[0] - 1, shape(x)[0]);
}

/// What a token's place is multiplied by for its angles, `[3, 1, rotary / 2]`: on an indexed layer twice, on a window layer.
pub fn turns(g: *Graph, c: *const Config) !A {
    const n = c.qk_rope_head_dim / 2;
    const out = try g.a.alloc(f32, 3 * n);
    defer g.a.free(out);
    const p = &c.rope_parameters;
    for ([_]f32{ p.deepseek_sparse_attention.rope_theta, p.deepseek_sparse_attention.rope_theta, p.sliding_attention.rope_theta }, 0..) |theta, k| for (out[k * n ..][0..n], 0..) |*x, i| {
        // Rounded where the reference rounds: far into a context a last bit here is a visible angle.
        const power: f32 = @floatCast(std.math.pow(f64, theta, @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n))));
        x.* = 1 / power;
    };
    return g.fromSlice(f32, out, &.{ 3, 1, @intCast(n) });
}

/// `x` `[.., rows, width]` with its last columns, as many as `angles` `[rows, rotary]` has, turned in pairs of neighbours.
pub fn turned(g: *Graph, x: A, angles: A) !A {
    const last = shape(x).len - 1;
    const width = shape(x)[last];
    const n = shape(angles)[1];
    const half = @divExact(n, 2);
    const cos = try g.sliceAxis(angles, 1, 0, half);
    const sin = try g.sliceAxis(angles, 1, half, n);
    const wide = try g.astype(try g.sliceAxis(x, last, width - n, width), .float32);
    var pairs: [6]c_int = undefined;
    @memcpy(pairs[0..last], shape(x)[0..last]);
    pairs[last] = half;
    pairs[last + 1] = 2;
    const both = try g.reshape(wide, pairs[0 .. last + 2]);
    const a = try g.reshape(try g.sliceAxis(both, last + 1, 0, 1), pairs[0 .. last + 1]);
    const b = try g.reshape(try g.sliceAxis(both, last + 1, 1, 2), pairs[0 .. last + 1]);
    const p = try g.sub(try g.mul(a, cos), try g.mul(b, sin));
    const q = try g.add(try g.mul(a, sin), try g.mul(b, cos));
    const axis: c_int = @intCast(last + 1);
    const done = try g.concat(&.{ try g.expandDims(p, axis), try g.expandDims(q, axis) }, axis);
    const tail = try g.astype(try g.reshape(done, shape(wide)), kit.mlx_ops.dtype(x));
    return if (width == n) tail else g.concat(&.{ try g.sliceAxis(x, last, 0, width - n), tail }, @intCast(last));
}

/// `x`, computed once `first` are.
pub fn after(g: *Graph, x: A, first: []const A) !A {
    return tied(g, &.{x}, first);
}

/// `x`, which came over the link, as an array of the stream that makes `own`, computed once `first` is. The GPU waits for the CPU by a fast
/// fence where both are submitted together, by a shared event where the GPU's part comes in a later call: this is the GPU's part.
pub fn landed(g: *Graph, x: A, own: A, first: A) !A {
    return tied(g, &.{ own, x }, &.{first});
}

/// The last of `xs`, computed once `first` are. MLX runs this on the stream of the first of `xs`.
fn tied(g: *Graph, xs: []const A, first: []const A) !A {
    const all = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(all);
    const deps = mlx.mlx_vector_array_new_data(first.ptr, first.len);
    defer _ = mlx.mlx_vector_array_free(deps);
    var out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_depends(&out, all, deps));
    return g.call(mlx.mlx_vector_array_get, .{ out, xs.len - 1 });
}
