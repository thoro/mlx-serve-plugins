//! GLM-5.3-Flash's draft layer on one tensor rank. Row p reads the trunk's output at p beside token p + 1 and guesses
//! token p + 2, through one plain block of sparse attention and routed experts; a deeper guess reads the layer's own
//! output in the trunk's place.
//! copied_from: mlx-serve src/plugins/glm5_next/head.zig and src/plugins/glm5_next/mtp_live.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const Slots = kit.bases.kda_hybrid.slots.Slots;
const verify_qmm = kit.blocks.linear.verify_qmm;
const Config = @import("../../config.zig").Config;
const ranks = @import("../rank.zig");
const forward = @import("forward.zig");

const Array = mlx.mlx_array;
const Rank = ranks.Rank;

pub const Draft = struct {
    enorm: Array,
    hnorm: Array,
    norm: Array,
    eh_proj: trunk.Linear,
    /// Without hyper-connections.
    layer: trunk.Layer,
    /// This rank's vocabulary rows, their scales and their biases at `bits`: a guess need not be the trunk's word.
    head: [3]Array,

    pub const bits = 4;
    pub const group = 64;
};

/// What a slot keeps for the layer: the attention rows of the first `rows` pairs and the trunk's last output. They live
/// in the recurrent entries of the trunk's first two sparse attention layers, which those leave empty, so the host
/// keeps and restores them with the trunk's own states. A slot at position p has read p - 1 pairs, which is what says
/// how many rows are true: rows past them are guesses.
pub const History = struct {
    slots: Slots,
    layers: [2]u32,
    rows: u32,

    pub fn at(c: *const Config, sl: Slots, position: u32) History {
        const every = c.full_attention_interval;
        return .{ .slots = sl, .layers = .{ every - 1, 2 * every - 1 }, .rows = position -| 1 };
    }

    /// The trunk's output at the last position, `[1, 1, H]`, borrowed.
    pub fn last(h: History) !Array {
        const x = h.slots.state(0, h.layers[1], .conv);
        return if (x.ctx == null) error.NoDraftHistory else x;
    }

    /// The last row of `output` `[1, S, H]` becomes `last`: a copy, a slice would keep every row of the call alive.
    pub fn setLast(h: History, output: Array, s: mlx.mlx_stream) !void {
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const n = mlx.getShape(output)[1];
        const end = try g.adopt(try kit.mlx_array.materializedOwnedCopy(s, try g.sliceAxis(output, 1, n - 1, n)));
        try h.slots.setState(0, h.layers[1], .conv, end);
        try kit.mlx_ops.asyncMany(&.{end});
    }

    pub const View = struct {
        k: Array,
        v: Array,

        pub fn deinit(v: *View) void {
            _ = mlx.mlx_array_free(v.k);
            _ = mlx.mlx_array_free(v.v);
        }
    };

    pub fn view(h: *const History, s: mlx.mlx_stream) !View {
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        var both: [2]Array = undefined;
        for (&both, [_]abi.StateSlot{ .conv, .ssm }) |*out, which| {
            const held = h.slots.state(0, h.layers[0], which);
            if (held.ctx == null) return error.NoDraftHistory;
            out.* = try g.sliceAxis(held, 2, 0, @intCast(h.rows));
        }
        return .{ .k = g.escape(both[0]), .v = g.escape(both[1]) };
    }

    /// Writes `k` and `v` `[1, 1, n, W]` after the first `rows`; the view holds all.
    pub fn append(h: *History, k: Array, v: Array, s: mlx.mlx_stream) !View {
        const n = mlx.getShape(k)[2];
        for ([_]Array{ k, v }, [_]abi.StateSlot{ .conv, .ssm }) |x, which| try h.write(which, x, s);
        h.rows += @intCast(n);
        return h.view(s);
    }

    fn write(h: *const History, which: abi.StateSlot, x: Array, s: mlx.mlx_stream) !void {
        // Freed before the write is evaluated: a buffer nobody else holds is then written in place.
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const sh = mlx.getShape(x);
        const from: c_int = @intCast(h.rows);
        const end = from + sh[2];
        const held = h.slots.state(0, h.layers[0], which);
        var into = held;
        if (held.ctx == null or mlx.getShape(held)[2] < end) {
            into = try g.zeros(&.{ 1, 1, capacity(end), sh[3] }, mlx.mlx_array_dtype(x));
            if (from > 0) into = try g.sliceUpdate(into, try g.sliceAxis(held, 2, 0, from), &.{ 0, 0, 0, 0 }, &.{ 1, 1, from, sh[3] });
        }
        try h.slots.setState(0, h.layers[0], which, try g.sliceUpdate(into, x, &.{ 0, 0, from, 0 }, &.{ 1, 1, end, sh[3] }));
    }

    /// A growing buffer is copied, so it grows by a share of itself.
    fn capacity(rows: c_int) c_int {
        return @divTrunc(rows + @divTrunc(rows, 4) + 511, 256) * 256;
    }

    /// Hands the kept rows to the GPU.
    fn submit(h: *const History) !void {
        try kit.mlx_ops.asyncMany(&.{ h.slots.state(0, h.layers[0], .conv), h.slots.state(0, h.layers[0], .ssm) });
    }
};

/// The layer's input for `ids` `[1, S]`, each beside the output `[1, S, H]` one position before it.
fn paired(r: *const Rank, g: *Graph, ids: Array, before: Array) !Array {
    const m = r.trunk;
    const d = &r.draft.?;
    m.serial_rows = mlx.getShape(ids)[1] <= ranks.few_rows;
    const token = try g.adopt(try m.rmsNorm(try g.adopt(try m.embedding(ids)), d.enorm));
    const output = try g.adopt(try m.rmsNorm(before, d.hnorm));
    return g.adopt(try ranks.project(r, &d.eh_proj, try g.concat(&.{ token, output }, 2)));
}

/// Adds the pairs of `ids` `[1, S]`, each beside the output `[1, S, H]` one position before it, to `h`.
pub fn read(r: *const Rank, g: *Graph, h: *History, ids: Array, before: Array) !void {
    const l = &r.draft.?.layer;
    const x = try g.adopt(try r.trunk.rmsNorm(try paired(r, g, ids, before), l.input_norm));
    const latent = try g.adopt(try ranks.project(r, &l.mixer.dsa.kv_a, x));
    var kept = try forward.dsaRows(r, h, h.rows, x, latent, &l.mixer.dsa);
    kept.deinit();
}

/// Adds the pairs a call of the trunk completed: `ids` `[1, S]` from position `at` on and the trunk's output `[1, S, H]`
/// for them.
pub fn remember(r: *const Rank, sl: Slots, at: u32, ids: Array, output: Array) !void {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const n = mlx.getShape(ids)[1];
    var h = History.at(r.trunk.c, sl, at);
    const earlier = try g.sliceAxis(output, 1, 0, n - 1);
    if (at > 0)
        try read(r, &g, &h, ids, if (n == 1) try h.last() else try g.concat(&.{ try h.last(), earlier }, 1))
    else if (n > 1)
        try read(r, &g, &h, try g.sliceAxis(ids, 1, 1, n), earlier);
    try h.setLast(output, r.s());
    if (h.rows > 0) try h.submit();
}

/// The layer's outputs `[1, S, H]` for the pairs of `ids` `[1, S]` and `before` `[1, S, H]`, whose attention rows join
/// `h`.
pub fn next(r: *const Rank, g: *Graph, h: *History, ids: Array, before: Array) !Array {
    const m = r.trunk;
    const d = &r.draft.?;
    const x = try paired(r, g, ids, before);
    const part = try g.adopt(try forward.dsaAttn(r, h, h.rows, try g.adopt(try m.rmsNorm(x, d.layer.input_norm)), &d.layer.mixer.dsa));
    const attended = try g.add(x, try g.adopt(try ranks.join(r, part)));
    const fed = try ranks.feedForward(r, &d.layer, @intCast(m.layers.len), try g.adopt(try m.rmsNorm(attended, d.layer.post_norm)));
    return g.adopt(try m.rmsNorm(try g.add(attended, try g.adopt(fed)), d.norm));
}

/// The layer's logits `[S, V]` for its outputs `[1, S, H]`.
pub fn logits(r: *const Rank, g: *Graph, output: Array) !Array {
    const w = r.draft.?.head;
    const part = if (try verify_qmm.verifyQmm(g.s, output, w[0], w[1], w[2], Draft.bits, Draft.group)) |y|
        try g.adopt(y)
    else
        try g.qmm(output, w[0], w[1], w[2], Draft.group, Draft.bits);
    return ranks.vocabulary(r, g, part);
}
