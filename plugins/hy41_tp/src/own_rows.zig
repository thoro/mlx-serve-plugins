//! A long prompt's two halves still have the same rows on both Macs for the
//! projections, caches, picks and experts. Between projections each rank owns
//! the streams of just its rows. For each half the pair exchanges two arrays
//! of half the height instead of one full-height sum.
const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const facts = @import("rows.zig");

const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const shape = kit.mlx_ops.shape;

pub var on = false;
/// Inputs actually exchanged, including the two cache entries of the last layer.
pub var ran: usize = 0;
/// The small pack's tests scale down the width of a pass.
pub var least: c_int = 3000;

pub const Part = struct {
    tp: weights.Tp,
    rows: c_int,
    width: c_int,
    from: c_int,
    to: c_int,

    pub fn of(tp: weights.Tp, rows: c_int) Part {
        std.debug.assert(tp.world_size == 2 and rows >= 2);
        const width = @divTrunc(rows + 1, 2);
        return .{ .tp = tp, .rows = rows, .width = width, .from = if (tp.rank == 0) 0 else width, .to = if (tp.rank == 0) width else rows };
    }

    pub fn local(p: Part, g: *Graph, x: A, axis: usize) !A {
        std.debug.assert(shape(x)[axis] == p.rows);
        return g.sliceAxis(x, axis, p.from, p.to);
    }

    /// The shorter part, if any, always comes second. Both sends have the
    /// same height. A padding row never enters a product or a cache.
    fn exchange(p: Part, g: *Graph, x: A) !A {
        const pad = p.width - shape(x)[0];
        const part = if (pad == 0) x else try g.padAxis(x, 0, 0, pad);
        return facts.hop(g, try weights.exchanged(g, p.tp, part));
    }

    /// Send only the other owner's partials. The add stays on the GPU behind
    /// the exchange, in rank order, with the original output type.
    pub fn sum(p: Part, g: *Graph, x: A) !A {
        const first = p.tp.rank == 0;
        const send = if (first) try g.sliceAxis(x, 0, p.width, p.rows) else try g.sliceAxis(x, 0, 0, p.width);
        const all = try p.exchange(g, send);
        const at: c_int = if (first) p.width else 0;
        const other = try g.sliceAxis(all, 0, at, at + (p.to - p.from));
        const mine = try p.local(g, x, 0);
        return if (first) g.add(mine, other) else g.add(other, mine);
    }

    /// All the normed rows for the next projection. No streams cross here.
    pub fn input(p: Part, g: *Graph, x: A) !A {
        const all = try p.exchange(g, x);
        ran += 1;
        return if (p.rows == 2 * p.width) all else g.sliceAxis(all, 0, 0, p.rows);
    }

    /// Only the second rank has the last row's streams and gates. Both ranks
    /// need that row to run the ordinary one-row tail.
    pub fn last(p: Part, g: *Graph, x: A) !A {
        return facts.lastOf(g, try weights.exchanged(g, p.tp, try facts.lastOf(g, x)));
    }
};
