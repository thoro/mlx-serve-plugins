//! A layer's feed-forward part: the dense SwiGLU, or 16 of 512 experts that work in a narrower latent space beside one shared expert that
//! does not. Each returns this rank's part; the ranks' sum goes through the layer's output norm.

const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const forms = @import("forms.zig");
const order = @import("rows.zig");
const Rows = order.Rows;
const weights = @import("weights.zig");
const Config = @import("../config.zig").Config;

const mlx = kit.mlx;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Matrix = weights.Matrix;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;

/// `gate_up`: the gate's rows, then the up's.
pub const SwiGlu = struct {
    gate_up: Matrix,
    down: Matrix,

    pub fn read(r: *const Reader, i: usize) !SwiGlu {
        const at = "model.layers.{d}.mlp.";
        return .{ .gate_up = try r.joined(at ++ "gate_proj", at ++ "up_proj", .{i}, 0), .down = try r.matrix(at ++ "down_proj", .{i}) };
    }
};

pub fn dense(g: *Graph, m: *const SwiGlu, x: A) !A {
    return m.down.times(g, try gated(g, try m.gate_up.times(g, x)));
}

pub fn gated(g: *Graph, both: A) !A {
    const n = @divExact(shape(both)[1], 2);
    return g.mul(try g.silu(try g.sliceAxis(both, 1, 0, n)), try g.sliceAxis(both, 1, n, 2 * n));
}

/// `gate_up`: each expert's gate rows, then its up rows.
pub const Experts = struct {
    router: A,
    /// One row and wide_router read half the bytes when the pack has BF16 weights.
    narrow: ?A,
    bias: A,
    latent: Matrix,
    gate_up: Matrix,
    down: Matrix,
    /// The shared expert's gate rows, then its up rows.
    shared: Matrix,
    /// From the experts' latent sum and the shared expert's inner numbers beside it to the stream.
    close: Matrix,
    /// `gate_up` and `down` once more, where the load has room for them.
    blocks: ?fast.experts.Blocks,
    blocks_only: bool = false,
    /// Those blocks' scales and biases, both in one word.
    pairs: ?fast.experts.words.Pair = null,
    /// Both banks of a pack without loss. `gate_up` and `down` are empty then.
    lossless: ?fast.packed12.Banks = null,

    pub fn read(r: *const Reader, i: usize) !Experts {
        const at = "model.layers.{d}.mlp.";
        const n: c_int = @intCast(r.cfg.n_routed_experts);
        const k: c_int = @intCast(r.cfg.routed_expert_hidden_size);
        const inner: c_int = @intCast(r.cfg.moe_intermediate_size / r.tp.world_size);
        const lossless: ?fast.packed12.Banks = if (r.lossless) .{
            .gate_up = try r.lossless12(at ++ "experts.gate_up_proj", i, .{ n, 2 * inner, k }),
            .down = try r.lossless12(at ++ "experts.down_proj", i, .{ n, k, inner }),
        } else null;
        const gate_up: Matrix = if (r.lossless) .{ .w = .{} } else try r.expertBank(at ++ "experts.gate_up_proj", i, &.{ n, 2, inner });
        const down: Matrix = if (r.lossless) .{ .w = .{} } else try r.expertBank(at ++ "experts.down_proj", i, &.{ n, k });
        if (r.blocks_only or r.lossless) try mlx.check(mlx.mlx_clear_cache());
        const router, const narrow = try r.both(at ++ "gate.weight", .{i});
        const blocks: ?fast.experts.Blocks = if (r.blocks) .{ .gate_up = try r.blocked(gate_up), .down = try r.blocked(down) } else null;
        return .{
            .router = router,
            .narrow = narrow,
            .bias = try r.get(at ++ "gate.e_score_correction_bias", .{i}),
            .latent = try r.numbered(try r.matrix(at ++ "routed_expert_down_proj", .{i})),
            .gate_up = gate_up,
            .down = down,
            .shared = try r.numbered(try r.joined(at ++ "shared_experts.gate_proj", at ++ "shared_experts.up_proj", .{i}, 0)),
            .close = try r.joined(at ++ "routed_expert_up_proj", at ++ "shared_experts.down_proj", .{i}, 1),
            .blocks_only = r.blocks_only,
            .blocks = blocks,
            .lossless = lossless,
            .pairs = if (blocks) |b| try pairsOf(r, b) else if (r.blocks_only) try pairsOf(r, .{ .gate_up = gate_up.codes(), .down = down.codes() }) else null,
        };
    }

    fn pairsOf(r: *const Reader, b: fast.experts.Blocks) !?fast.experts.words.Pair {
        if (!fast.experts.words.wanted()) return null;
        const gate_up = try fast.experts.words.of(r.g, b.gate_up.scales, b.gate_up.biases) orelse return null;
        return .{ .gate_up = gate_up, .down = try fast.experts.words.of(r.g, b.down.scales, b.down.biases) orelse return null };
    }

    /// The router's numbers that `rows` rows read.
    fn routerOf(m: *const Experts, rows: usize) A {
        return if (rows == 1) m.narrow orelse m.router else m.router;
    }

    pub fn codes(m: *const Experts, limit: f32) fast.experts.Weights {
        return .{ .latent = m.latent.codes(), .shared = m.shared.codes(), .close = m.close.codes(), .gate_up = m.gate_up.codes(), .down = m.down.codes(), .bits = m.gate_up.bits, .limit = limit, .blocks = m.blocks, .blocks_only = m.blocks_only, .pairs = m.pairs };
    }

    /// What it multiplies `rows` rows by before the experts are known.
    pub fn next(m: *const Experts, g: *const Graph, x: A, batch: *const Rows) [3]A {
        const rows = batch.tokens.len;
        if (fast.router_wide.takes(rows, batch.large)) if (m.narrow) |w| if (fast.router_wide.serves(g, w, x))
            return .{ w, m.latent.read(rows), m.shared.read(rows) };
        return .{ m.routerOf(rows), m.latent.read(rows), m.shared.read(rows) };
    }
};

/// For tests: is shown each call's picks.
pub var watch: ?*const fn (A) anyerror!void = null;

pub fn experts(g: *Graph, cfg: *const Config, m: *const Experts, x: A, batch: *const Rows) !A {
    const apart = batch.users == batch.tokens.len;
    var made: ?fast.experts.Made = if (fast.experts.beside_router.takes(shape(x)[0])) .{ try m.latent.times(g, x), try m.shared.times(g, x) } else null;
    const to = try routeWith(g, cfg, m, x, batch.large, if (made) |*two| two else &.{});
    if (watch) |f| try f(to.ids);
    if (m.lossless) |*banks| {
        // The latent rows and the shared expert's product, by the plain path until those matrices have kernels for BF16.
        const beside = if (made) |two| two[1] else try m.shared.times(g, x);
        const low = if (made) |two| two[0] else try m.latent.times(g, x);
        if (try fast.expert12.joined(g, banks, try fast.experts.behindShared(g, low, beside), beside, to, apart, cfg.swiglu_limit)) |sum| {
            // One row's product rings for the link itself where the kit has such a product for this matrix: for BF16 it declines until it has one.
            if (try m.close.codes().ringing(g, sum)) |y| return y;
            return m.close.times(g, sum);
        }
        declined.note(.experts, fast.expert12.refusal(g.s, banks, low, to.ids, to.weights));
        return m.close.times(g, try unpackedSum(g, banks, low, beside, to, cfg.swiglu_limit));
    }
    const w = m.codes(cfg.swiglu_limit);
    if (try fast.experts.halfWith(g, &w, x, to, apart, made)) |y| return y;
    declined.note(.experts, fast.experts.refusal(g.s, &w, x, to.ids, to.weights));
    if (!m.blocks_only) return picked(g, cfg, m, x, to, made);

    // MLX gathers accept only ordinary rows. Finish this layer here, before another inverse can be queued.
    var tmp = g.scope();
    defer tmp.deinit();
    var native = m.*;
    native.gate_up = try rowsOf(&tmp, m.gate_up);
    native.down = try rowsOf(&tmp, m.down);
    const y = try picked(&tmp, cfg, &native, x, to, made);
    try kit.mlx_ops.eval(y);
    return g.keep(y);
}

/// The same middle as `expert12.joined` in MLX operations. Decode just the picked experts while they are fewer than all.
/// Where all are made (3.6 GB for one layer), finish the sum before the next layer can begin.
pub fn unpackedSum(g: *Graph, banks: *const fast.packed12.Banks, low: A, beside: A, to: fast.experts.Route, limit: f32) !A {
    var tmp = g.scope();
    defer tmp.deinit();
    const slots = shape(to.ids);
    const few = slots[0] * slots[1] < banks.gate_up.experts();
    const picks = if (few) try tmp.astype(try tmp.reshape(to.ids, &.{-1}), .uint32) else null;
    const gate_up = try banks.gate_up.numbers(&tmp, picks);
    const sh = shape(gate_up);
    const up: Matrix = .{ .w = try tmp.reshape(gate_up, &.{ sh[0], 2, @divExact(sh[1], 2), sh[2] }) };
    const down: Matrix = .{ .w = try banks.down.numbers(&tmp, picks) };
    var own = to;
    if (few) own.ids = try tmp.reshape(try tmp.arange(0, @floatFromInt(slots[0] * slots[1]), 1, .uint32), slots);
    const y = try pickedSum(&tmp, up, down, low, beside, own, limit, dtype(low));
    if (!few) try kit.mlx_ops.eval(y);
    return g.keep(y);
}

fn rowsOf(g: *Graph, b: Matrix) !Matrix {
    const p = try fast.experts.inRows(g, b.codes());
    return .{ .w = p.w, .s = p.scales, .b = p.biases, .bits = 4 };
}

fn picked(g: *Graph, cfg: *const Config, m: *const Experts, x: A, to: fast.experts.Route, made: ?fast.experts.Made) !A {
    const beside = if (made) |two| two[1] else try m.shared.times(g, x);
    const low = if (made) |two| two[0] else try m.latent.times(g, x);
    return m.close.times(g, try pickedSum(g, m.gate_up, m.down, low, beside, to, cfg.swiglu_limit, dtype(x)));
}

fn pickedSum(g: *Graph, gate_up: Matrix, down: Matrix, latent: A, beside: A, to: fast.experts.Route, limit: f32, dt: kit.mlx_ops.Dtype) !A {
    const rows = shape(latent)[0];
    const low = try fast.experts.behindShared(g, latent, beside);
    const sh = shape(gate_up.w);
    const inner = sh[2];
    const both = try (try gate_up.as(g, &.{ sh[0], 2 * inner })).picked(g, try g.reshape(low, &.{ rows, 1, 1, -1 }), to.ids);
    const most = try g.scalarLike(both, limit);
    const gate = try g.silu(try g.minimum(try g.sliceAxis(both, 3, 0, inner), most));
    const up = try g.call(mlx.mlx_clip, .{ try g.sliceAxis(both, 3, inner, 2 * inner), try g.neg(most), most });
    const each = try down.picked(g, try g.mul(gate, up), to.ids);
    const routed = try g.sum(try g.mul(try g.reshape(each, &.{ rows, shape(to.ids)[1], -1 }), try g.expandDims(to.weights, 2)), 1, false);
    return g.concat(&.{ try g.astype(routed, dt), try gated(g, beside) }, 1);
}

/// F32 `x @ router.T`. A few rows go as a batch of vectors: one launch in which each keeps the kernel, and so the words, that it has alone.
/// MLX's product of two matrices takes longer for them than for one row and reads no less.
pub fn affinities(g: *Graph, router: A, x: A) !A {
    const r, const d = shape(x)[0..2].*;
    if (r > 32) return g.matmul(x, try g.transpose(router, &.{ 1, 0 }));
    return g.reshape(try g.matmul(router, try g.reshape(x, &.{ r, d, 1 })), &.{ r, shape(router)[0] });
}

fn many(g: *Graph, m: *const Experts, x: A, rows: usize, large: bool) !?A {
    if (!fast.router_wide.takes(rows, large)) return null;
    return fast.router_wide.affinities(g, m.narrow orelse return null, x);
}

/// Each row's experts and their weights in F32, `[rows, picks]`. The bias takes part in the choice only.
pub fn route(g: *Graph, cfg: *const Config, m: *const Experts, x: A, large: bool) !fast.experts.Route {
    return routeWith(g, cfg, m, x, large, &.{});
}

/// `route`, and `beside`, other products of `x`, are launched beside the router's product where that is a launch of its own.
fn routeWith(g: *Graph, cfg: *const Config, m: *const Experts, x: A, large: bool, beside: []A) !fast.experts.Route {
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const rows: usize = @intCast(shape(x)[0]);
    if (k == fast.experts.topk and forms.takes(.route, rows)) if (m.narrow) |narrow| if (try fast.experts.routeRows(g, narrow, x, m.bias, cfg.routed_scaling_factor)) |to| {
        forms.ran(.routed, rows);
        return to;
    };
    if (k == fast.experts.topk) if (try fast.experts.routeRow(g, m.routerOf(rows), x, m.bias, cfg.routed_scaling_factor)) |to| return to;
    var logits = try many(g, m, x, rows, large) orelse try affinities(g, m.router, try g.astype(x, .float32));
    if (beside.len == 2) {
        // MLX walks a graph from its end: the last of them is launched first.
        var stage = [_]A{ beside[0], beside[1], logits };
        try order.together(g, &stage, &.{});
        beside[0..2].* = stage[0..2].*;
        logits = stage[2];
        fast.experts.beside_router.note();
    }
    if (k == fast.experts.topk) {
        if (try fast.experts.route(g, logits, m.bias, cfg.routed_scaling_factor)) |to| return to;
        declined.note(.route, fast.experts.routeRefusal(g.s, logits, m.bias));
    }
    const scores = try g.sigmoid(logits);
    const ids = try g.sliceAxis(try g.argpartition(try g.neg(try g.add(scores, m.bias)), k - 1, 1), 1, 0, k);
    const own = try g.takeAlong(scores, ids, 1);
    const share = try g.div(own, try g.addScalar(try g.sum(own, 1, true), 1e-20));
    return .{ .ids = ids, .weights = try g.mulScalar(share, cfg.routed_scaling_factor) };
}
