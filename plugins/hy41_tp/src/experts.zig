//! A layer's feed-forward part: the dense SwiGLU, or 16 of 512 experts that work in a narrower latent space beside one shared expert that
//! does not. Each returns this rank's part; the ranks' sum goes through the layer's output norm.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const forms = @import("forms.zig");
const pieces = @import("pieces.zig");
const Rows = @import("rows.zig").Rows;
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
        };
    }

    /// The router's numbers that `rows` rows read.
    fn routerOf(m: *const Experts, rows: usize) A {
        return if (rows == 1) m.narrow orelse m.router else m.router;
    }

    pub fn codes(m: *const Experts, limit: f32) fast.experts.Weights {
        return .{ .latent = m.latent.codes(), .shared = m.shared.codes(), .close = m.close.codes(), .gate_up = m.gate_up.codes(), .down = m.down.codes(), .bits = m.gate_up.bits, .limit = limit, .blocks = m.blocks, .blocks_only = m.blocks_only };
    }

    /// What it multiplies `rows` rows by before the experts are known.
    pub fn next(m: *const Experts, g: *const Graph, x: A, batch: *const Rows) [3]A {
        const rows = batch.tokens.len;
        if (fast.router_wide.takes(rows, batch.large)) if (m.narrow) |w| if (fast.router_wide.serves(g, w, x))
            return .{ w, m.latent.read(rows), m.shared.read(rows) };
        return .{ m.routerOf(rows), m.latent.read(rows), m.shared.read(rows) };
    }
};

/// The launches that `m`'s experts take by the rows of a call, for the load's log: `1 to 5 few, 6 to 384 plan`, up to `most` rows. The names are
/// `fast.experts.Way`'s; `mlx` where MLX multiplies in place of our kernels. `apart`: each row is another request's.
pub fn ways(m: *const Experts, limit: f32, ready: bool, apart: bool, most: c_int, buf: []u8) ![]const u8 {
    const w = m.codes(limit);
    var text: std.ArrayList(u8) = .initBuffer(buf);
    var from: c_int = 1;
    var way = m.wayAt(&w, ready, from, apart);
    while (from <= most) {
        var next_from = from + 1;
        var after = way;
        while (next_from <= most) : (next_from += 1) {
            after = m.wayAt(&w, ready, next_from, apart);
            if (after != way) break;
        }
        try text.printBounded("{s}{d} to {d} {s}", .{ if (from == 1) "" else ", ", from, next_from - 1, if (way) |x| @tagName(x) else "mlx" });
        from = next_from;
        way = after;
    }
    return text.items;
}

fn wayAt(m: *const Experts, w: *const fast.experts.Weights, ready: bool, rows: c_int, apart: bool) ?fast.experts.Way {
    if (!ready) return null;
    return if (m.lossless) |*b| fast.expert12.wayAt(b, rows, apart, w.limit) else fast.experts.wayAt(w, rows, apart);
}

/// For tests: is shown each call's picks.
pub var watch: ?*const fn (A) anyerror!void = null;

pub fn experts(g: *Graph, cfg: *const Config, m: *const Experts, x: A, batch: *const Rows) !A {
    return (try expertsIn(g, cfg, m, x, batch, &.{}))[0];
}

/// `experts` in `cut`'s pieces, its last product too where the fast path makes it. A rank that declines that path cuts the finished rows: the
/// ranks' sums must stay the same ones.
pub fn expertsIn(g: *Graph, cfg: *const Config, m: *const Experts, x: A, batch: *const Rows, cut: *const pieces.Cut) ![pieces.most]A {
    const apart = batch.users == batch.tokens.len;
    const to = try route(g, cfg, m, x, batch.large);
    if (watch) |f| try f(to.ids);
    if (m.lossless) |*banks| {
        const in = try fast.experts.front(g, try m.latent.times(g, x), try m.shared.times(g, x), to);
        if (try fast.expert12.joined(g, banks, in.low, in.beside, in.to, apart, cfg.swiglu_limit)) |sum| {
            if (cut.n == 1) if (try m.close.codes().ringing(g, sum)) |y| return cut.parts(g, y);
            return cut.times(g, &m.close, sum);
        }
        declined.note(.experts, fast.expert12.refusal(g.s, banks, in.low, in.to.ids, in.to.weights));
        return cut.parts(g, try unpacked(g, cfg, m, banks, x, &in));
    }
    const w = m.codes(cfg.swiglu_limit);
    if (cut.n > 1) {
        if (try fast.experts.beforeClose(g, &w, x, to, apart)) |sum| return cut.times(g, &m.close, sum);
    } else if (try fast.experts.half(g, &w, x, to, apart)) |y| return cut.parts(g, y);
    declined.note(.experts, fast.experts.refusal(g.s, &w, x, to.ids, to.weights));
    if (!m.blocks_only) return cut.parts(g, try picked(g, cfg, m, x, to, null));

    // MLX gathers accept only ordinary rows. Finish this layer here, before another inverse can be queued.
    var tmp = g.scope();
    defer tmp.deinit();
    var native = m.*;
    native.gate_up = try rowsOf(&tmp, m.gate_up);
    native.down = try rowsOf(&tmp, m.down);
    const y = try picked(&tmp, cfg, &native, x, to, null);
    try kit.mlx_ops.eval(y);
    return cut.parts(g, try g.keep(y));
}

/// `picked` with the BF16 numbers of a pack without loss: those of the picked experts while they are fewer than all. Where all are made, 3.6 GB in the
/// release's layer, this layer ends before the next begins.
fn unpacked(g: *Graph, cfg: *const Config, m: *const Experts, banks: *const fast.packed12.Banks, x: A, in: *const fast.experts.Front) !A {
    var tmp = g.scope();
    defer tmp.deinit();
    const slots = shape(in.to.ids);
    const few = slots[0] * slots[1] < banks.gate_up.experts();
    const picks = if (few) try tmp.astype(try tmp.reshape(in.to.ids, &.{-1}), .uint32) else null;
    const gate_up = try banks.gate_up.numbers(&tmp, picks);
    const sh = shape(gate_up);
    var plain = m.*;
    plain.gate_up = .{ .w = try tmp.reshape(gate_up, &.{ sh[0], 2, @divExact(sh[1], 2), sh[2] }) };
    plain.down = .{ .w = try banks.down.numbers(&tmp, picks) };
    var own = in.to;
    if (few) own.ids = try tmp.reshape(try tmp.arange(0, @floatFromInt(slots[0] * slots[1]), 1, .uint32), slots);
    const y = try picked(&tmp, cfg, &plain, x, own, in);
    if (!few) try kit.mlx_ops.eval(y);
    return g.keep(y);
}

fn rowsOf(g: *Graph, b: Matrix) !Matrix {
    const p = try fast.experts.inRows(g, b.codes());
    return .{ .w = p.w, .s = p.scales, .b = p.biases, .bits = 4 };
}

/// By MLX's gathers. `made`: the products of `x` that are there already.
fn picked(g: *Graph, cfg: *const Config, m: *const Experts, x: A, to: fast.experts.Route, made: ?*const fast.experts.Front) !A {
    const rows = shape(x)[0];
    const beside = if (made) |in| in.beside else try m.shared.times(g, x);
    const low = if (made) |in| in.low else try fast.experts.behindShared(g, try m.latent.times(g, x), beside);
    const sh = shape(m.gate_up.w);
    const inner = sh[2];
    const both = try (try m.gate_up.as(g, &.{ sh[0], 2 * inner })).picked(g, try g.reshape(low, &.{ rows, 1, 1, -1 }), to.ids);
    const most = try g.scalarLike(both, cfg.swiglu_limit);
    const gate = try g.silu(try g.minimum(try g.sliceAxis(both, 3, 0, inner), most));
    const up = try g.call(mlx.mlx_clip, .{ try g.sliceAxis(both, 3, inner, 2 * inner), try g.neg(most), most });
    const each = try m.down.picked(g, try g.mul(gate, up), to.ids);
    const routed = try g.sum(try g.mul(try g.reshape(each, &.{ rows, shape(to.ids)[1], -1 }), try g.expandDims(to.weights, 2)), 1, false);
    return m.close.times(g, try g.concat(&.{ try g.astype(routed, dtype(x)), try gated(g, beside) }, 1));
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
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const rows: usize = @intCast(shape(x)[0]);
    if (k == fast.experts.topk and forms.few(rows)) if (m.narrow) |narrow| if (try fast.experts.routeRows(g, narrow, x, m.bias, cfg.routed_scaling_factor)) |to| {
        forms.ran(.routed, rows);
        return to;
    };
    if (k == fast.experts.topk) if (try fast.experts.routeRow(g, m.routerOf(rows), x, m.bias, cfg.routed_scaling_factor)) |to| return to;
    const logits = try many(g, m, x, rows, large) orelse try affinities(g, m.router, try g.astype(x, .float32));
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

test "hy41_tp lossless: the load's log names the launch that every number of rows takes, for both packs" {
    const t = std.testing;
    const tk = @import("fast/testkit.zig");
    const read_once = @import("read_once.zig");
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    // The release on a pair. Nothing is computed.
    const n, const k, const inner, const hidden = [_]c_int{ 512, 1536, 768, 3072 };
    const of = struct {
        fn of(p: @import("fast/launch.zig").Packed, bits: c_int) Matrix {
            return .{ .w = p.w, .s = p.scales, .b = p.biases, .bits = bits };
        }
    }.of;
    const coded: Experts = .{
        .router = .{},
        .narrow = null,
        .bias = .{},
        .latent = of(try tk.blank(&g, &.{k}, hidden, 8), 8),
        .gate_up = of(try tk.blank(&g, &.{ n, 2, inner }, k, 4), 4),
        .down = of(try tk.blank(&g, &.{ n, k }, inner, 4), 4),
        .shared = of(try tk.blank(&g, &.{2 * inner}, hidden, 8), 8),
        .close = of(try tk.blank(&g, &.{hidden}, k + inner, 8), 8),
        .blocks = null,
        .blocks_only = true,
    };
    var rows = coded;
    rows.blocks_only = false;
    var five = rows;
    five.gate_up = of(try tk.blank(&g, &.{ n, 2, inner }, k, 5), 5);
    five.down = of(try tk.blank(&g, &.{ n, k }, inner, 5), 5);
    var lossless = coded;
    lossless.gate_up = .{ .w = .{} };
    lossless.down = .{ .w = .{} };
    lossless.blocks_only = false;
    lossless.lossless = .{ .gate_up = try fast.expert12.blank(&g, n, 2 * inner, k), .down = try fast.expert12.blank(&g, n, k, inner) };
    const most = fast.experts.max_rows;
    try t.expectEqual(8704, most);
    var buf: [256]u8 = undefined;
    for ([_]struct { *const Experts, []const u8, []const u8 }{
        .{ &coded, "1 to 5 few, 6 to 384 plan, 385 to 895 sorted, 896 to 4127 stream, 4128 to 8704 sorted", "1 to 8 few, 9 to 192 plan" },
        .{ &rows, "1 to 5 few, 6 to 384 plan, 385 to 8704 sorted", "1 to 8 few, 9 to 192 plan" },
        .{ &five, "1 to 5 few, 6 to 192 plan, 193 to 8704 mlx", "1 to 8 few, 9 to 192 plan" },
        .{ &lossless, "1 to 4 few, 5 to 384 plan, 385 to 4127 stream, 4128 to 8704 sorted", "1 to 8 few, 9 to 192 plan" },
    }) |x| {
        try t.expectEqualStrings(x[1], try x[0].ways(10, true, false, most, &buf));
        try t.expectEqualStrings(x[2], try x[0].ways(10, true, true, fast.experts.decode_rows, &buf));
        try t.expectEqualStrings("1 to 8704 mlx", try x[0].ways(10, false, false, most, &buf));
        // Vectors need a limit that is a whole number.
        try t.expect(std.mem.startsWith(u8, try x[0].ways(9.5, true, false, 192, &buf), "1 to 192 plan"));
    }
    // Texts that Metal refused.
    fast.expert12.usable = false;
    defer fast.expert12.usable = true;
    try t.expectEqualStrings("1 to 8704 mlx", try lossless.ways(10, true, false, most, &buf));
    var cfg: Config = undefined;
    cfg.num_experts_per_tok = fast.experts.topk;
    try t.expectEqual(2560, read_once.most(&cfg, &coded));
    try t.expectEqual(0, read_once.most(&cfg, &lossless));
}
