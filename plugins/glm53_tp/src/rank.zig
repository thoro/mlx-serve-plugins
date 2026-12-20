//! One tensor rank's half of a sublayer, and the sums and gather that join the halves. A rank holds half of every
//! head, dense layer, expert and vocabulary; hyper-connections, norms, the router and the indexer are whole on each,
//! so both ranks expand the same stream and make the same choices from the same joined values.
//! copied_from: mlx-serve src/plugins/glm5_next/pair.zig and src/plugins/glm5_next/moe_fused.zig at c5ab97a54 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const fp8 = @import("fp8/fp8_dynamic.zig");

const Array = mlx.mlx_array;

/// The trunk at this rank's widths (`trunk.c`) and the group it sums with.
pub const Rank = struct {
    trunk: *trunk.Model,
    dist: abi.DistOps,

    pub fn s(r: *const Rank) mlx.mlx_stream {
        return r.trunk.s;
    }
};

fn collective(r: *const Rank, g: *Graph, x: Array, comptime which: enum { sum, gather }) !Array {
    var out: abi.Array = .{};
    const f = if (which == .sum) r.dist.all_sum else r.dist.all_gather;
    const v = f(r.dist.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) {
        std.log.err("glm53_tp: the tensor {t} failed: {s}", .{ which, v.why.slice() });
        return error.Glm53TpCollective;
    }
    return g.adopt(.{ .ctx = out.ctx });
}

/// The ranks' parts added in F32 and rounded to BF16 once, so the split adds no rounding of its own.
fn sum(r: *const Rank, g: *Graph, part: Array) !Array {
    return g.astype(try collective(r, g, try g.astype(part, .float32), .sum), .bfloat16);
}

fn weight(l: anytype) fp8.Weight {
    return .{ .codes = l.w, .grid = l.s };
}

/// `x` `[1, S, K]` through a projection every rank holds whole, or whose rows this rank holds.
pub fn project(r: *const Rank, l: *const trunk.Linear, x: Array) !Array {
    return if (l.s.ctx == null) r.trunk.mm(l, x) else fp8.linear(x, l.w, l.s, r.s());
}

/// The sparse attention's output projection over this rank's heads: its F32 part of the sum, not yet rounded.
pub fn attentionOut(r: *const Rank, l: *const trunk.Linear, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const q = try g.adopt(try fp8.quantize(try g.reshape(x, &.{ rows, -1 }), false, g.s));
    const part = try g.adopt(try fp8.project(q, weight(l), null, null, 0, .float32, g.s));
    return g.escape(try g.reshape(part, &.{ 1, rows, -1 }));
}

/// A mixer's output from each rank's part of it.
pub fn join(r: *const Rank, part: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    return g.escape(try sum(r, &g, part));
}

/// This rank's part of a clamped SwiGLU over `row` `[S, K]`, dense or (`ids` `[S, top]`) routed: F32 and unweighted,
/// one row a routed slot.
fn swiglu(r: *const Rank, g: *Graph, row: Array, ids: ?Array, w: anytype) !Array {
    const bank = weight(w.gate);
    const routes = if (ids) |v| try fp8.Routes.initForBank(v, mlx.getShape(bank.codes)[0], g.s) else null;
    defer if (routes) |v| v.deinit();
    const q = try g.adopt(try fp8.quantize(row, ids != null, g.s));
    const mid = try g.adopt(try fp8.project(q, bank, weight(w.up), routes, @intFromFloat(r.trunk.c.swiglu_limit), .bfloat16, g.s));
    const qm = try g.adopt(try fp8.quantize(mid, ids != null, g.s));
    return g.adopt(try fp8.project(qm, weight(w.down), null, routes, 0, .float32, g.s));
}

/// The dense layer or the routed experts with the shared one, over `x` `[1, S, H]`.
pub fn feedForward(r: *const Rank, lw: *const trunk.Layer, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const y = switch (lw.mlp) {
        .dense => |*w| try sum(r, &g, try swiglu(r, &g, row, null, w)),
        .moe => |*w| blk: {
            const route = w.route.sigmoid_bias;
            const k: c_int = @intCast(w.top_k);
            const scores = try g.sigmoid(try g.matmul(try g.astype(row, .float32), w.router.w));
            // A stable sort keeps the lower id first at a tie. The bias picks experts and never weighs them.
            const order = try g.argsort(try g.neg(try g.add(scores, route.expert_bias)), -1);
            const ids = try g.sliceAxis(order, 1, 0, k);
            const picked = try g.takeAlong(scores, ids, -1);
            const total = try g.addScalar(try g.sum(picked, -1, true), 1e-20);
            const weights = try g.reshape(try g.mulScalar(try g.div(picked, total), route.scale), &.{ rows, k, 1 });
            const routed = try swiglu(r, &g, row, ids, w);
            const shared = try swiglu(r, &g, row, null, &(w.shared orelse return error.MissingWeight));
            if (rows > 1) {
                // A prompt sends one vector a token: its slots are weighed here, before the sum.
                const slots = try g.mul(try g.reshape(routed, &.{ rows, k, -1 }), weights);
                break :blk try sum(r, &g, try g.add(try g.sum(slots, 1, false), shared));
            }
            // One token sends every slot and rounds each before it weighs them, as the whole model does.
            const full = try sum(r, &g, try g.concat(&.{ routed, shared }, 0));
            const slots = try g.astype(try g.sliceAxis(full, 0, 0, k), .float32);
            const mixed = try g.sum(try g.mul(slots, try g.reshape(weights, &.{ k, 1 })), 0, true);
            break :blk try g.add(try g.astype(mixed, .bfloat16), try g.sliceAxis(full, 0, k, k + 1));
        },
    };
    return g.escape(try g.reshape(y, mlx.getShape(x)));
}

/// The logits `[S, V]` of `h` `[1, S, H]`: each rank's part of the vocabulary, gathered in rank order.
pub fn logits(r: *const Rank, h: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const parts = try collective(r, &g, try g.adopt(try r.trunk.lmHead(h)), .gather);
    return g.escape(try g.reshape(try g.transpose(parts, &.{ 1, 0, 2 }), &.{ mlx.getShape(h)[1], -1 }));
}
