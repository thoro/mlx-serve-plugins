//! One tensor rank's half of a sublayer, and the sums and gather that join the halves. A rank holds half of every
//! head, dense layer, expert and vocabulary; hyper-connections, norms, the router and the indexer are whole on each,
//! so both ranks expand the same stream and make the same choices from the same joined values.
//! copied_from: mlx-serve src/plugins/glm5_next/pair.zig and src/plugins/glm5_next/moe_fused.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const fp8 = @import("fp8/fp8_dynamic.zig");
const router = @import("glm/router.zig");
const combine = @import("glm/combine.zig");
const glm5 = @import("glm/glm5_next.zig");
const kda = @import("glm/kda.zig");
const one_row = @import("glm/one_row.zig");
const prefetch = @import("glm/prefetch.zig");

const Array = mlx.mlx_array;

/// The trunk at this rank's widths (`trunk.c`) and the group it sums with.
pub const Rank = struct {
    trunk: *trunk.Model,
    dist: abi.DistOps,
    /// Each routed layer's router as stored, `[experts, H]`; a dense layer's slot is null.
    routers: []const Array,
    /// Null where the kit's own prompt recurrence serves.
    kda_plan: ?kda.Plan = null,
    /// Whether a decoded KDA token takes `kda_tail`.
    kda_tail: bool = false,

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

/// What a call of `rows` sends: one row's parts travel in F32 and are rounded once, so the split adds no rounding of its
/// own; a prompt's travel in BF16, half the bytes.
fn wire(rows: c_int) mlx.mlx_dtype {
    return if (rows == 1) .float32 else .bfloat16;
}

/// The ranks' parts added, in BF16.
fn sum(r: *const Rank, g: *Graph, part: Array, rows: c_int) !Array {
    const full = try collective(r, g, try g.astype(part, wire(rows)), .sum);
    // The sum alone: a batch that also holds its GPU reader would keep the next span waiting for the wire.
    if (rows > 16) try kit.mlx_ops.asyncMany(&.{full});
    return g.astype(full, .bfloat16);
}

fn weight(l: anytype) fp8.Weight {
    return .{ .codes = l.w, .grid = l.s };
}

/// `x` `[1, S, K]` through a projection every rank holds whole, or whose rows this rank holds.
pub fn project(r: *const Rank, l: *const trunk.Linear, x: Array) !Array {
    return if (l.s.ctx == null) r.trunk.mm(l, x) else fp8.linear(x, l.w, l.s, r.s());
}

/// The sparse attention's output projection over this rank's heads: its part of the sum, as it travels.
pub fn attentionOut(r: *const Rank, l: *const trunk.Linear, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const q = try g.adopt(try fp8.quantize(try g.reshape(x, &.{ rows, -1 }), false, g.s));
    const part = try g.adopt(try fp8.project(q, weight(l), null, null, 0, wire(rows), g.s));
    return g.escape(try g.reshape(part, &.{ 1, rows, -1 }));
}

/// A mixer's output from each rank's part of it.
pub fn join(r: *const Rank, part: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    return g.escape(try sum(r, &g, part, mlx.getShape(part)[1]));
}

/// This rank's part of a clamped SwiGLU over the packed rows `q`, dense or routed: unweighted, one row a routed slot, in
/// `dt`.
fn swiglu(r: *const Rank, g: *Graph, q: Array, routes: ?fp8.Routes, w: anytype, dt: mlx.mlx_dtype) !Array {
    const mid = try g.adopt(try fp8.project(q, weight(w.gate), weight(w.up), routes, @intFromFloat(r.trunk.c.swiglu_limit), .bfloat16, g.s));
    const qm = try g.adopt(try fp8.quantize(mid, routes != null, g.s));
    return g.adopt(try fp8.project(qm, weight(w.down), null, routes, 0, dt, g.s));
}

/// The dense layer or the routed experts with the shared one, over `x` `[1, S, H]`.
pub fn feedForward(r: *const Rank, lw: *const trunk.Layer, li: u32, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const packed_rows = try g.adopt(try fp8.quantize(row, false, g.s));
    const y = switch (lw.mlp) {
        .dense => |*w| try sum(r, &g, try swiglu(r, &g, packed_rows, null, w, wire(rows)), rows),
        .moe => |*w| blk: {
            const route = w.route.sigmoid_bias;
            const k: c_int = @intCast(w.top_k);
            if (rows == 1) break :blk try expertRow(r, &g, w, li, row, packed_rows);
            const raw = r.routers[li];
            const picked = if (router.eligible(row, raw, k) and router.available(g.s))
                try router.fused(&g, row, raw, route.expert_bias, route.scale, fp8.promptPath(), false)
            else
                try router.stock(&g, row, w.router.w, route.expert_bias, k, route.scale);
            const routes = picked.routes orelse try fp8.Routes.initForBank(picked.ids, @intCast(w.experts), g.s);
            defer if (picked.routes == null) routes.deinit();
            // Past one GEMV launch's rows the routed and the dense layout are the same words.
            const q = if (rows > 16) packed_rows else try g.adopt(try fp8.quantize(row, true, g.s));
            const routed = try swiglu(r, &g, q, routes, w, .float32);
            const shared = try swiglu(r, &g, packed_rows, null, &(w.shared orelse return error.MissingWeight), .float32);
            // A prompt sends one vector a token: its slots are weighed here, before the sum.
            if (rows > 16) break :blk try sum(r, &g, try g.adopt(try combine.launch(g.s, routed, picked.weights, shared, wire(rows))), rows);
            break :blk try sum(r, &g, try combine.ops(&g, routed, picked.weights, shared), rows);
        },
    };
    return g.escape(try g.reshape(y, mlx.getShape(x)));
}

/// One token's experts, `[1, H]`. Every slot goes over the wire in F32 and is rounded before it is weighed, as the whole
/// model does; the next layer's input projection is read meanwhile.
fn expertRow(r: *const Rank, g: *Graph, w: anytype, li: u32, row: Array, packed_row: Array) !Array {
    const route = w.route.sigmoid_bias;
    const picked = try one_row.choose(g, try one_row.logits(g, row, w.router.w), route.expert_bias, @intCast(w.top_k), route.scale);
    const routes = try fp8.Routes.initForBank(picked.ids, @intCast(w.experts), g.s);
    defer routes.deinit();
    const routed = try swiglu(r, g, try g.adopt(try fp8.quantize(row, true, g.s)), routes, w, .float32);
    const shared = try swiglu(r, g, packed_row, null, &(w.shared orelse return error.MissingWeight), .float32);
    const part = try g.concat(&.{ routed, shared }, 0);
    return one_row.combine(g, try readAhead(r, g, li, part, try collective(r, g, part, .sum)), picked.weights);
}

/// `full`, the sum of the ranks' `part`s, held until the start of layer `li + 1`'s input projection was read.
fn readAhead(r: *const Rank, g: *Graph, li: u32, part: Array, full: Array) !Array {
    if (li + 1 >= r.trunk.layers.len or r.trunk.layers[li + 1].mixer != .kda or !mlx.streamIsGpu(g.s)) return full;
    const w = r.trunk.layers[li + 1].mixer.kda.qkv.w;
    const n = prefetch.groups(mlx.mlx_array_size(w) * 2);
    if (n == 0) return full;
    return g.adopt(try glm5.withDependency(full, try g.adopt(try prefetch.read(g.s, w, part, n))));
}

/// The rows a head reads for the last one's logits: enough that they are the words it has among every row's.
pub const tail_rows = kit.bases.kda_hybrid.host.head_tail_rows;

/// The logits `[S, V]` of `h` `[1, S, H]`, or of its last row alone: each rank's part of the vocabulary, gathered in
/// rank order.
pub fn logits(r: *const Rank, h: Array, last: bool) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(h)[1];
    const from = if (last) rows - 1 else 0;
    const read = if (last and rows > tail_rows) try g.sliceAxis(h, 1, rows - tail_rows, rows) else h;
    const part = try g.adopt(try r.trunk.lmHead(read));
    const held = mlx.getShape(read)[1];
    const parts = try collective(r, &g, if (last) try g.sliceAxis(part, 1, held - 1, held) else part, .gather);
    return g.escape(try g.reshape(try g.transpose(parts, &.{ 1, 0, 2 }), &.{ rows - from, -1 }));
}
