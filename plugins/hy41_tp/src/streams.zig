//! The four residual streams. A layer part reads one row, the streams added up with weights that depend on them, and its result goes back
//! to each stream with a weight of its own. The weights and the sums are F32 at any stream type.

const kit = @import("mlx_serve");
const Reader = @import("weights.zig").Reader;
const Config = @import("../config.zig").Config;

const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const shape = kit.mlx_ops.shape;

/// `mix` is `[streams * hidden, weights]`.
pub const Mixer = struct {
    mix: A,
    base: A,
    scale: A,

    pub fn read(r: *const Reader, comptime at: []const u8, args: anytype) !Mixer {
        return .{ .mix = try r.turned(at ++ "fn", args), .base = try r.get(at ++ "base", args), .scale = try r.get(at ++ "scale", args) };
    }
};

/// The row a layer part reads `[1, rows, hidden]`, and what its result goes back with `[1, rows, streams]`.
pub const Mixed = struct { row: A, post: A };

pub fn mixed(g: *Graph, cfg: *const Config, m: *const Mixer, x: A) !Mixed {
    const n: c_int = @intCast(cfg.hc_mult);
    const all = try weights(g, cfg, m, x);
    const post = try g.mulScalar(try gate(g, m, all, 1, n), cfg.hc_magnitude);
    return .{ .row = try sum(g, cfg, try gate(g, m, all, 0, n), x), .post = try g.addScalar(post, cfg.hc_eps) };
}

/// The streams `x` as one row for the head.
pub fn collapsed(g: *Graph, cfg: *const Config, m: *const Mixer, x: A) !A {
    return sum(g, cfg, try gate(g, m, try weights(g, cfg, m, x), 0, @intCast(cfg.hc_mult)), x);
}

/// `x` with a layer part's result `out` `[1, rows, hidden]` added to every stream.
pub fn added(g: *Graph, x: A, post: A, out: A) !A {
    return g.astype(try g.add(try g.mul(try g.expandDims(post, 3), try g.expandDims(out, 2)), x), kit.mlx_ops.dtype(x));
}

fn weights(g: *Graph, cfg: *const Config, m: *const Mixer, x: A) !A {
    const flat = try g.astype(try g.reshape(x, &.{ 1, shape(x)[1], -1 }), .float32);
    const size = try g.rsqrt(try g.addScalar(try g.mean(try g.square(flat), 2, true), cfg.rms_norm_eps));
    return g.mul(try g.matmul(flat, m.mix), size);
}

/// The `i`th `n` of the weights `all`, scaled, shifted and through a sigmoid.
fn gate(g: *Graph, m: *const Mixer, all: A, i: c_int, n: c_int) !A {
    const own = try g.sliceAxis(all, 2, i * n, (i + 1) * n);
    return g.sigmoid(try g.add(try g.mul(own, try g.sliceAxis(m.scale, 0, i, i + 1)), try g.sliceAxis(m.base, 0, i * n, (i + 1) * n)));
}

fn sum(g: *Graph, cfg: *const Config, pre: A, x: A) !A {
    const share = try g.expandDims(try g.addScalar(pre, cfg.hc_eps), 3);
    return g.astype(try g.sum(try g.mul(share, x), 2, false), kit.mlx_ops.dtype(x));
}
