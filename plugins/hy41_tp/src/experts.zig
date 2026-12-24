//! A layer's feed-forward part: the dense SwiGLU, or 16 of 512 experts that work in a narrower latent space beside one shared expert that
//! does not. Each returns this rank's part in F32; the ranks' sum goes through the layer's output norm.

const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const Config = @import("../config.zig").Config;

const mlx = kit.mlx;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Linear = weights.Linear;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;

pub const SwiGlu = struct {
    gate: Linear,
    up: Linear,
    down: Linear,

    pub fn read(r: *const Reader, comptime at: []const u8, args: anytype) !SwiGlu {
        return .{ .gate = try r.linear(at ++ "gate_proj", args), .up = try r.linear(at ++ "up_proj", args), .down = try r.linear(at ++ "down_proj", args) };
    }
};

/// `gate_up`: each expert's gate rows, then its up rows.
pub const Experts = struct {
    router: A,
    bias: A,
    into: Linear,
    gate_up: weights.Bank,
    down: weights.Bank,
    out: Linear,
    shared: SwiGlu,

    pub fn read(r: *const Reader, i: usize) !Experts {
        const at = "model.layers.{d}.mlp.";
        const n: c_int = @intCast(r.cfg.n_routed_experts);
        return .{
            .router = try r.turned(at ++ "gate.weight", .{i}),
            .bias = try r.get(at ++ "gate.e_score_correction_bias", .{i}),
            .into = try r.linear(at ++ "routed_expert_down_proj", .{i}),
            .gate_up = try r.bank(at ++ "experts.gate_up_proj", at ++ "experts.gate_up_proj", .{i}, n),
            .down = try r.bank(at ++ "experts.down_proj", at ++ "experts.down_proj", .{i}, n),
            .out = try r.linear(at ++ "routed_expert_up_proj", .{i}),
            .shared = try .read(r, at ++ "shared_experts.", .{i}),
        };
    }
};

pub fn dense(g: *Graph, m: *const SwiGlu, x: A) !A {
    return weights.part(g, &m.down, try g.mul(try g.silu(try m.gate.forward(g, x)), try m.up.forward(g, x)));
}

pub fn experts(g: *Graph, cfg: *const Config, m: *const Experts, x: A) !A {
    const to = try route(g, cfg, m, x);
    const low = try m.into.forward(g, x);
    const rows = shape(x)[1];
    const both = try m.gate_up.picked(g, try g.reshape(low, &.{ 1, rows, 1, 1, -1 }), to.expert);
    const inner = @divExact(shape(both)[4], 2);
    const most = try g.scalarLike(both, cfg.swiglu_limit);
    const gate = try g.silu(try g.minimum(try g.sliceAxis(both, 4, 0, inner), most));
    const up = try g.call(mlx.mlx_clip, .{ try g.sliceAxis(both, 4, inner, 2 * inner), try g.neg(most), most });
    const each = try m.down.picked(g, try g.astype(try g.mul(gate, up), .float32), to.expert);
    const routed = try g.sum(try g.mul(try g.reshape(each, &.{ 1, rows, shape(to.expert)[2], -1 }), try g.expandDims(to.weight, 3)), 2, false);
    return g.add(try m.out.forward(g, routed), try dense(g, &m.shared, x));
}

/// Each row's experts and their weights in F32, `[1, rows, picks]`. The bias takes part in the choice only.
fn route(g: *Graph, cfg: *const Config, m: *const Experts, x: A) !struct { expert: A, weight: A } {
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const scores = try g.sigmoid(try g.matmul(try g.astype(x, .float32), m.router));
    const expert = try g.sliceAxis(try g.argpartition(try g.neg(try g.add(scores, m.bias)), k - 1, 2), 2, 0, k);
    const own = try g.takeAlong(scores, expert, 2);
    const share = try g.div(own, try g.addScalar(try g.sum(own, 2, true), 1e-20));
    return .{ .expert = expert, .weight = try g.mulScalar(share, cfg.routed_scaling_factor) };
}
