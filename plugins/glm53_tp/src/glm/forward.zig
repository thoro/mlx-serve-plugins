//! GLM-5.3-Flash's layer loop for one tensor rank: the [1, S, hc, D] hyper-connection stream through KDA and sparse
//! attention sublayers and the feed-forward ones. Each sublayer runs this rank's half and joins the halves (`rank.zig`)
//! before it expands the stream; the slot's KV and recurrent state go through `CacheOps`.
//! copied_from: mlx-serve src/plugins/glm5_next/table_forward.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const glm5 = @import("glm5_next.zig");
const kda = @import("kda.zig");
const kda_tail = @import("kda_tail.zig");
const ranks = @import("../rank.zig");
const slots_mod = kit.bases.kda_hybrid.slots;
const trunk = kit.bases.kda_hybrid.trunk;

const Array = mlx.mlx_array;
const Slots = slots_mod.Slots;
const Rank = ranks.Rank;
const Layer = trunk.Layer;

/// Per-head projection over the dense `w` `[H, out, in]`: `x @ w^T` when `transpose`, else `x @ w`.
fn headMm(s: mlx.mlx_stream, x: Array, w: Array, transpose: bool) !Array {
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    if (transpose) try mlx.check(mlx.mlx_swapaxes(&wt, w, -1, -2, s)) else try mlx.check(mlx.mlx_array_set(&wt, w));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
    return out;
}

/// One call's slot, and how often a wide call bounds its memory (every this many layers; 0: at its end).
pub const Step = struct { slots: Slots, eval_every: u32 = 0 };

/// A run of a call's rows. A prompt's two spans go through each sublayer one after the other, so one's kernels run
/// while the other's sum is on the wire.
const Span = struct {
    /// `[1, S, hc, H]`.
    stream: Array,
    /// The position of its first row.
    at: u32,
    /// The next sublayer's mixes, where the expand made them too.
    mixes: Array = .{},

    fn deinit(p: *Span) void {
        for ([_]Array{ p.stream, p.mixes }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

/// The narrowest prompt cut in two spans: each still takes the prompt kernels.
const split_rows = 2 * (glm5.HC_PRE_MAX_ROWS + 1);

/// The final-normed hidden rows of `token_ids` `[1, S]`, S at most one prompt launch's rows; for the last row's logits
/// those the head reads (`ranks.tail_rows`), and the head is the caller's. Null when `want` names none: the rows and the
/// state they leave are evaluated then.
pub fn hidden(r: *const Rank, st: *const Step, token_ids: Array, want: abi.Logits) !?Array {
    const m = r.trunk;
    const n = m.layers.len;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const emb = try g.adopt(try m.embedding(token_ids));
    const rows = mlx.getShape(emb)[1];
    const wide = rows > glm5.HC_PRE_MAX_ROWS;
    const all = try g.broadcast(try g.expandDims(emb, 2), &.{ 1, rows, glm5.HC, mlx.getShape(emb)[2] });
    const first = if (rows < split_rows) rows else @divTrunc(rows, 2);
    const at = st.slots.positions[0];
    var pair: [2]Span = .{ .{ .stream = g.escape(try g.sliceAxis(all, 1, 0, first)), .at = at }, .{ .stream = .{}, .at = at + @as(u32, @intCast(first)) } };
    defer for (&pair) |*p| p.deinit();
    if (first < rows) pair[1].stream = g.escape(try g.sliceAxis(all, 1, first, rows));
    const spans = pair[0..if (first < rows) 2 else 1];

    var deferred: ?glm5.Deferred = null;
    defer if (deferred) |*df| df.deinit();
    var bounds: Bounds = .{};
    defer bounds.deinit();
    var from: usize = 0;
    for (m.layers, 0..) |*lw, li| {
        for ([_]bool{ true, false }) |attn| {
            for (spans) |*p| try sublayer(r, st.slots, p, &deferred, lw, attn, @intCast(li));
        }
        const last = li + 1 == n;
        if (wide and (last or (st.eval_every > 0 and (li + 1) % st.eval_every == 0))) {
            try bounds.push(try left(m, st.slots, from, li + 1, spans), if (last) spans else null);
            from = li + 1;
        }
        if (!wide) try early(m, st.slots, &pair[0], deferred, @intCast(li));
    }
    try bounds.finish();
    const end = &spans[spans.len - 1];
    if (deferred) |*df| {
        _ = mlx.mlx_array_free(end.stream);
        end.stream = .{};
        end.stream = try df.materialize(m.s);
    }
    if (want == .none) {
        if (!wide) try st.slots.evalWith(end.stream, @intCast(n));
        return null;
    }
    const s = mlx.getShape(end.stream)[1];
    const read = if (want == .last_row)
        try g.sliceAxis(end.stream, 1, @max(0, s - ranks.tail_rows), s)
    else if (spans.len == 2) try g.concat(&.{ spans[0].stream, spans[1].stream }, 1) else end.stream;
    return try m.rmsNorm(try g.mean(read, 2, false), m.final_norm);
}

/// Hands layer `li` of a narrow call to the GPU while the next is being built: its stream and the state it leaves.
fn early(m: *const trunk.Model, sl: Slots, p: *const Span, deferred: ?glm5.Deferred, li: u32) !void {
    var roots: [6]Array = undefined;
    var n: usize = 1;
    roots[0] = p.stream;
    if (deferred) |d| {
        // The stream is stale while its expand is deferred.
        roots[0..4].* = .{ d.y, d.post, d.comb, d.h };
        n = 4;
    }
    var view: ?slots_mod.View = null;
    defer if (view) |*v| v.deinit();
    if (m.layers[li].mixer == .kda) {
        roots[n..][0..2].* = .{ sl.state(0, li, .conv), sl.state(0, li, .ssm) };
    } else {
        view = try sl.view(0, li, m.s);
        roots[n..][0..2].* = .{ view.?.k, view.?.v };
    }
    try kit.mlx_ops.asyncMany(roots[0 .. n + 2]);
}

/// What the layers from `from` to `end` left: the spans' streams and those layers' recurrent states.
fn left(m: *const trunk.Model, sl: Slots, from: usize, end: usize, spans: []const Span) !mlx.mlx_vector_array {
    const v = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(v);
    for (spans) |p| try mlx.check(mlx.mlx_vector_array_append_value(v, p.stream));
    for (from..end) |li| {
        if (m.layers[li].mixer != .kda) continue;
        for ([_]abi.StateSlot{ .conv, .ssm }) |which| {
            const state = sl.state(0, @intCast(li), which);
            if (state.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(v, state));
        }
    }
    return v;
}

/// Bounds a prompt's memory without draining its pipeline: a batch is waited for only when the next one is built.
const Bounds = struct {
    pending: ?mlx.mlx_vector_array = null,

    /// Takes `next`. The call's end submits it, the first span alone before the rest: one batch would let MLX encode
    /// the second span first, behind a sum that is still to come.
    fn push(b: *Bounds, next: mlx.mlx_vector_array, ends: ?[]const Span) !void {
        const before = b.pending;
        b.pending = next;
        defer if (before) |v| {
            _ = mlx.mlx_vector_array_free(v);
        };
        if (ends) |spans| {
            if (spans.len == 2) try kit.mlx_ops.asyncMany(&.{spans[0].stream});
            try mlx.check(mlx.mlx_async_eval(next));
        }
        if (before) |v| try mlx.check(mlx.mlx_eval(v));
    }

    fn finish(b: *Bounds) !void {
        if (b.pending) |v| try mlx.check(mlx.mlx_eval(v));
        if (mlx.errorPending()) try mlx.checkError();
    }

    fn deinit(b: *Bounds) void {
        if (b.pending) |v| _ = mlx.mlx_vector_array_free(v);
    }
};

/// The narrowest span whose expand also makes the next sublayer's mixes: a launch per 8 rows reads the whole of `fn`.
const fused_rows = 4096;

/// One sublayer (attention when `attn`, else the feed-forward) of a span inside its hyper-connection. For a narrow call
/// the expand stays in `deferred` (then the stream is stale until the forward materializes it).
fn sublayer(r: *const Rank, sl: Slots, p: *Span, deferred: *?glm5.Deferred, lw: *const Layer, attn: bool, li: u32) !void {
    const m = r.trunk;
    const cfg = m.c;
    const w = if (attn) lw.attn_hc.? else lw.ffn_hc.?;
    const norm_w = if (attn) lw.input_norm else lw.post_norm;
    const iters = cfg.dsv4_hc_sinkhorn_iters;
    const eps = cfg.rms_norm_eps;
    if (glm5.hcRowsServes(m.s, mlx.getShape(p.stream), mlx.mlx_array_dtype(p.stream), w.fn_rows, norm_w)) {
        var pre = try glm5.hcPre(m.s, if (deferred.* == null) p.stream else null, if (deferred.*) |*df| df else null, w.fn_rows, w.scale, w.base, norm_w, iters, cfg.dsv4_hc_eps, eps, eps);
        defer pre.deinit();
        const out = try branch(r, sl, p.at, pre.normed, lw, attn, li);
        defer _ = mlx.mlx_array_free(out);
        if (deferred.*) |*df| {
            _ = mlx.mlx_array_set(&p.stream, pre.h);
            df.deinit();
        }
        deferred.* = pre.defer_(out, p.stream);
        return;
    }
    if (deferred.*) |*df| {
        const now = try df.materialize(m.s);
        _ = mlx.mlx_array_free(p.stream);
        p.stream = now;
        df.deinit();
        deferred.* = null;
    }
    var c = if (p.mixes.ctx != null)
        try glm5.collapseMixed(m.s, p.stream, p.mixes, w.scale, w.base, iters, cfg.dsv4_hc_eps)
    else
        try glm5.collapse(m.s, p.stream, w.fn_rows, w.scale, w.base, iters, cfg.dsv4_hc_eps, eps);
    defer c.deinit();
    const normed = try m.rmsNorm(c.x, norm_w);
    defer _ = mlx.mlx_array_free(normed);
    const out = try branch(r, sl, p.at, normed, lw, attn, li);
    defer _ = mlx.mlx_array_free(out);
    const next = if (attn) lw.ffn_hc else if (li + 1 < m.layers.len) m.layers[li + 1].attn_hc else null;
    var now: Span = .{ .stream = .{}, .at = p.at };
    if (next != null and mlx.getShape(out)[1] >= fused_rows and mlx.streamIsGpu(m.s)) {
        const both = try glm5.expandMixes(m.s, out, p.stream, &c, next.?.fn_rows, eps);
        now.stream = both.stream;
        now.mixes = both.mixes;
    } else now.stream = try glm5.expand(m.s, out, p.stream, &c);
    p.deinit();
    p.* = now;
}

/// The sublayer's output, joined from the ranks' halves.
fn branch(r: *const Rank, slots: Slots, at: u32, normed: Array, lw: *const Layer, attn: bool, li: u32) !Array {
    if (!attn) return ranks.feedForward(r, lw, li, normed);
    const rows = mlx.getShape(normed)[1];
    var sl = slots;
    sl.positions = &.{at};
    const part = switch (lw.mixer) {
        .kda => |*la| blk: {
            if (rows > glm5.HC_PRE_MAX_ROWS) if (r.kda_plan) |plan| if (try kda.span(r.trunk, sl, li, la, normed, plan)) |y| break :blk y;
            if (rows == 1 and r.kda_tail) if (try kda_tail.step(r.trunk, sl, li, la, normed)) |y| break :blk y;
            break :blk try slots_mod.kda(r.trunk, sl, 0, normed, la, li, 1, rows, rows > 1, false);
        },
        .dsa => |*d| try dsaAttn(r, sl, normed, d, li),
        .mla => return error.GlmLayerIsMla,
    };
    defer _ = mlx.mlx_array_free(part);
    return ranks.join(r, part);
}

/// This rank's part of a DeepSeek sparse attention: its heads' output projection. The cache holds, per token, the
/// latent (`k`) and the indexer's key and pool gate (`v`). Queries attend in the latent (absorbed MLA) over the tokens the indexer picks; when every query
/// picks every earlier token the attention is plain causal and prefill runs it on lifted keys.
fn dsaAttn(rank: *const Rank, sl: Slots, x: Array, d: *const trunk.Dsa, layer: u32) !Array {
    const m = rank.trunk;
    const cfg = m.c;
    const s = m.s;
    const batch: c_int = 1;
    const seq_len = mlx.getShape(x)[1];
    const offset: usize = sl.positions[0];
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.dsa_head_dim);
    const r: c_int = @intCast(cfg.dsa_kv_lora_rank);
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);
    const ih: c_int = @intCast(cfg.dsa_index_heads);

    const q_a = try ranks.project(rank, &d.q_a, x);
    defer _ = mlx.mlx_array_free(q_a);
    const kv_a = try ranks.project(rank, &d.kv_a, x);
    defer _ = mlx.mlx_array_free(kv_a);
    const q_resid = try m.rmsNorm(q_a, d.q_a_norm);
    defer _ = mlx.mlx_array_free(q_resid);
    const q_flat = try ranks.project(rank, &d.q_b, q_resid);
    defer _ = mlx.mlx_array_free(q_flat);
    var q4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q4);
    try mlx.check(mlx.mlx_reshape(&q4, q_flat, &[_]c_int{ batch, seq_len, heads, hd }, 4, s));
    var qh = mlx.mlx_array_new(); // [B, H, S, hd]
    defer _ = mlx.mlx_array_free(qh);
    try mlx.check(mlx.mlx_transpose_axes(&qh, q4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));

    const lat = try m.rmsNorm(kv_a, d.kv_a_norm);
    defer _ = mlx.mlx_array_free(lat);
    var lat4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lat4);
    try mlx.check(mlx.mlx_reshape(&lat4, lat, &[_]c_int{ batch, 1, seq_len, r }, 4, s));

    // Indexer key (LayerNorm) and pool gate (f32 projection, stored in the key's dtype).
    const ik = try m.mm(&d.idx_wk, x);
    defer _ = mlx.mlx_array_free(ik);
    var ikn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ikn);
    try mlx.check(mlx.mlx_fast_layer_norm(&ikn, ik, d.idx_k_norm_w, d.idx_k_norm_b, 1e-6, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_matmul(&gate, xf, d.idx_gate_t, s));
    var gate_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_c);
    try mlx.check(mlx.mlx_astype(&gate_c, gate, mlx.mlx_array_dtype(ikn), s));
    var idx_new = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_new);
    {
        const parts = [_]Array{ ikn, gate_c };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, -1, s));
        try mlx.check(mlx.mlx_reshape(&idx_new, cat, &[_]c_int{ batch, 1, seq_len, 2 * ihd }, 4, s));
    }

    // A row that completes a pool stores the pool's key (`glm5.withPooledKeys`).
    const idx_rows = blk: {
        var rows3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows3);
        try mlx.check(mlx.mlx_reshape(&rows3, idx_new, &[_]c_int{ batch, seq_len, 2 * ihd }, 3, s));
        const kpool: c_int = @intCast(cfg.dsa_index_kpool);
        const n_prev: c_int = @min(@as(c_int, @intCast(offset)), kpool - 1);
        var prev = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev);
        if (n_prev > 0) {
            var cached = try sl.view(0, layer, s);
            defer cached.deinit();
            const vsh = mlx.getShape(cached.v);
            var tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail);
            try mlx.check(mlx.mlx_slice(&tail, cached.v, &[_]c_int{ 0, 0, vsh[2] - n_prev, 0 }, 4, &[_]c_int{ vsh[0], vsh[1], vsh[2], vsh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            try mlx.check(mlx.mlx_reshape(&prev, tail, &[_]c_int{ batch, n_prev, 2 * ihd }, 3, s));
        } else _ = mlx.mlx_array_set(&prev, rows3);
        const pooled = try glm5.withPooledKeys(s, prev, rows3, d.idx_ape, @intCast(offset), .{ .topk = @intCast(cfg.dsa_index_topk), .kpool = kpool, .heads = ih, .head_dim = ihd });
        defer _ = mlx.mlx_array_free(pooled);
        var r4 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&r4, pooled, &[_]c_int{ batch, 1, seq_len, 2 * ihd }, 4, s));
        break :blk r4;
    };
    defer _ = mlx.mlx_array_free(idx_rows);
    var view = try sl.append(0, layer, lat4, idx_rows, s);
    defer view.deinit();
    const t: c_int = @intCast(offset + @as(usize, @intCast(seq_len)));
    const ix = glm5.Indexer{ .topk = @intCast(cfg.dsa_index_topk), .kpool = @intCast(cfg.dsa_index_kpool), .heads = ih, .head_dim = ihd };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const none = Array{ .ctx = null };

    // A row at a position below `dense_end` reads every earlier token (all its pools fit the budget): plain causal
    // attention. A wide call runs those rows on lifted keys and the rest through the indexer; a narrow one stays in
    // the latent.
    const dense_end: c_int = (@divTrunc(ix.topk, ix.kpool) + 1) * ix.kpool - 1;
    const dense_rows: c_int = std.math.clamp(dense_end - @as(c_int, @intCast(offset)), 0, seq_len);
    var parts: [2]Array = .{ .{ .ctx = null }, .{ .ctx = null } };
    defer for (parts) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    if (seq_len > glm5.HC_PRE_MAX_ROWS and dense_rows > 0) {
        var kv_rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kv_rows);
        try mlx.check(mlx.mlx_slice(&kv_rows, view.k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, 1, @as(c_int, @intCast(offset)) + dense_rows, r }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        const keys = try headMm(s, kv_rows, d.embed_q.w, false);
        defer _ = mlx.mlx_array_free(keys);
        const values = try headMm(s, kv_rows, d.unembed.w, true);
        defer _ = mlx.mlx_array_free(values);
        var q_rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_rows);
        try mlx.check(mlx.mlx_slice(&q_rows, qh, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, heads, dense_rows, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        parts[0] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&parts[0], q_rows, keys, values, scale, "causal", none, none, false, s));
    }
    const sparse_from: c_int = if (seq_len > glm5.HC_PRE_MAX_ROWS) dense_rows else 0;
    if (sparse_from < seq_len) {
        const rows = seq_len - sparse_from;
        const qh_s = try rowsFrom(qh, 2, sparse_from, s);
        defer _ = mlx.mlx_array_free(qh_s);
        const q_abs = try headMm(s, qh_s, d.embed_q.w, true);
        defer _ = mlx.mlx_array_free(q_abs);
        var o_lat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(o_lat);
        if (glm5.selectsAll(t, ix) and rows <= glm5.HC_PRE_MAX_ROWS) {
            var keys = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(keys);
            try mlx.check(mlx.mlx_reshape(&keys, view.k, &[_]c_int{ 1, t, r }, 3, s));
            _ = mlx.mlx_array_free(o_lat);
            if (rows == 1) {
                o_lat = try glm5.latentAttendFolded(s, q_abs, keys, null, scale);
            } else {
                // A few rows fold into the head axis under a per-row causal mask: MLX's sdpa
                // declines the 64:1 GQA factor and reads the keys per head.
                var qf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qf);
                try mlx.check(mlx.mlx_reshape(&qf, q_abs, &[_]c_int{ 1, heads * rows, 1, r }, 4, s));
                const valid = try glm5.latentCausalMask(s, heads, rows, t);
                defer _ = mlx.mlx_array_free(valid);
                const of = try glm5.latentAttendFolded(s, qf, keys, valid, scale);
                defer _ = mlx.mlx_array_free(of);
                o_lat = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&o_lat, of, &[_]c_int{ 1, heads, rows, r }, 4, s));
            }
        } else if (glm5.selectsAll(t, ix)) {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_lat, q_abs, view.k, view.k, scale, if (rows > 1) "causal" else "", none, none, false, s));
        } else {
            const qr_s = try rowsFrom(q_resid, 1, sparse_from, s);
            defer _ = mlx.mlx_array_free(qr_s);
            const q_idx_flat = try m.mm(&d.idx_wq_b, qr_s);
            defer _ = mlx.mlx_array_free(q_idx_flat);
            var q_idx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_idx);
            try mlx.check(mlx.mlx_reshape(&q_idx, q_idx_flat, &[_]c_int{ batch, rows, ih, ihd }, 4, s));
            const x_s = try rowsFrom(x, 1, sparse_from, s);
            defer _ = mlx.mlx_array_free(x_s);
            const wp = try m.mm(&d.idx_wproj, x_s);
            defer _ = mlx.mlx_array_free(wp);
            var wpf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wpf);
            try mlx.check(mlx.mlx_astype(&wpf, wp, .float32, s));
            const hscale = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(ih))));
            defer _ = mlx.mlx_array_free(hscale);
            var wts = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wts);
            try mlx.check(mlx.mlx_multiply(&wts, wpf, hscale, s));
            var idx_cache = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(idx_cache);
            try mlx.check(mlx.mlx_reshape(&idx_cache, view.v, &[_]c_int{ batch, t, 2 * ihd }, 3, s));
            const sel = try glm5.selectTokens(s, q_idx, wts, idx_cache, ix);
            defer _ = mlx.mlx_array_free(sel);
            const nax = if (rows > 8) try glm5.sparseLatentNax(s, q_abs, view.k, sel, scale) else null;
            const lat_out = nax orelse try glm5.sparseLatentAttention(s, q_abs, view.k, sel, scale, 64);
            _ = mlx.mlx_array_free(o_lat);
            o_lat = lat_out;
        }
        parts[1] = try headMm(s, o_lat, d.unembed.w, true);
    }
    var o = mlx.mlx_array_new(); // [B, H, S, hd]
    defer _ = mlx.mlx_array_free(o);
    if (parts[0].ctx != null and parts[1].ctx != null) {
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&o, if (parts[0].ctx != null) parts[0] else parts[1]));
    }
    var ot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ot);
    try mlx.check(mlx.mlx_transpose_axes(&ot, o, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, ot, &[_]c_int{ batch, seq_len, heads * hd }, 3, s));
    const of = try glm5.withDependency(flat, view.v);
    defer _ = mlx.mlx_array_free(of);
    return ranks.attentionOut(rank, &d.o, of);
}

/// `a` from index `from` on along `axis`, a new reference.
fn rowsFrom(a: Array, axis: usize, from: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(a);
    var lo: [4]c_int = @splat(0);
    var hi: [4]c_int = undefined;
    for (sh, 0..) |v, i| hi[i] = v;
    lo[axis] = from;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, a, &lo, sh.len, &hi, sh.len, &[_]c_int{ 1, 1, 1, 1 }, sh.len, s));
    return out;
}
