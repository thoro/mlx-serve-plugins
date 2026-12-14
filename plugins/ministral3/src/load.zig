//! The load's tensor reads over the engine's loaded tensors (`LoadCtx.weights`): a projection is dense (bf16/f16/f32,
//! held transposed) or an MLX quantized triple whose params resolve per weight from its geometry; quantized q|k|v and
//! gate|up rows join into one buffer. GGUF and FP8 block grids are refused by name (the FP8 release already at parse).
//! copied_from: mlx-serve src/plugins/llama/load.zig (its `Reader` without the quant-format tables the kit does not
//! ship: MLX's own layouts only).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const params = kit.quant.params;
const fused_rows = kit.blocks.linear.fused_rows;
const linear = kit.bases.blocks.linear;

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
const Linear = linear.Linear;
const Joined = linear.Joined;

fn quantParams(q: abi.Quant) !params.QuantParams {
    // Dense packs have no ABI mode. The SDK represents them by bits alone.
    var p = params.QuantParams{ .bits = q.bits, .group_size = if (q.group_size == 0) 64 else q.group_size };
    if (q.bits != 0) p.mode = std.meta.stringToEnum(params.QuantMode, @tagName(q.mode)) orelse return error.UnsupportedQuantMode;
    return p;
}

/// Every array handle a loaded model holds, freed together.
pub const Owned = struct {
    list: std.ArrayList(Array) = .empty,

    pub fn own(o: *Owned, a: Array) !void {
        if (a.ctx != null) try o.list.append(gpa, a);
    }

    pub fn linear(o: *Owned, l: Linear) !void {
        for ([_]Array{ l.w, l.s, l.b, l.bias }) |a| try o.own(a);
    }

    pub fn release(o: *Owned) void {
        for (o.list.items) |a| _ = mlx.mlx_array_free(a);
        o.list.deinit(gpa);
    }
};

/// Where the tensors come from during one load.
pub const Reader = struct {
    src: *const quant_abi.Source,
    /// The pack's declared scheme; each weight's own resolves from its geometry.
    model: params.QuantParams,
    prefix: []const u8,
    s: mlx.mlx_stream,
    /// The source tensor each projection leaf shares, for `join` to free at the join.
    links: fused_rows.Links = .{},

    /// Opens over `ctx.weights` and probes the weight prefix among `prefixes` by `<prefix>.<probe>`.
    pub fn open(ctx: *const abi.LoadCtx, q: abi.Quant, prefixes: []const []const u8, probe: []const u8) !Reader {
        const src = ctx.weights orelse return error.NoWeightSource;
        return .{
            .src = src,
            .model = try quantParams(q),
            .prefix = probePrefix(src, prefixes, probe) orelse return error.MissingWeight,
            .s = .{ .ctx = ctx.stream.ctx },
        };
    }

    pub fn close(r: *Reader) void {
        r.links.deinit();
    }

    /// `<prefix>.<fmt>` in `buf`.
    pub fn name(r: *const Reader, buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}." ++ fmt, .{r.prefix} ++ args);
    }

    fn tensor(r: *const Reader, base: []const u8, leaf: []const u8) !Array {
        var nb: [256]u8 = undefined;
        return .{ .ctx = r.src.tensor(try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf })).ctx };
    }

    /// A new handle on `a`, empty when `a` is.
    fn share(a: Array) !Array {
        if (a.ctx == null) return a;
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_array_set(&h, a));
        return h;
    }

    /// A new handle on the source's tensor `full`, empty when the pack has none.
    pub fn shareNamed(r: *const Reader, full: []const u8) !Array {
        return share(.{ .ctx = r.src.tensor(full).ctx });
    }

    pub fn need(r: *const Reader, full: []const u8) !Array {
        const a = try r.shareNamed(full);
        if (a.ctx == null) return error.MissingWeight;
        return a;
    }

    /// The projection `base` (`in_dim` pins its quant params), unowned.
    pub fn proj(r: *Reader, base: []const u8, in_dim: u32) !Linear {
        const w = try r.tensor(base, "weight");
        if (w.ctx == null) return error.MissingWeight;
        if (mlx.getShape(w).len != 2) return error.NotAProjection;
        const sc = try r.tensor(base, "scales");
        if (sc.ctx == null) {
            if ((try r.tensor(base, "weight_scale_inv")).ctx != null) return error.Fp8BlockScaledUnsupported;
            switch (mlx.mlx_array_dtype(w)) {
                .bfloat16, .float16, .float32 => {},
                else => return error.UnsupportedWeightDtype,
            }
            const l: Linear = .{ .w = try kit.mlx_array.transposeBf16Weight(w, r.s) };
            r.links.note(r.src, base, .{ l.w, l.s, l.b });
            return l;
        }
        const qp = params.computeQuantParams(r.model, w, sc, if (in_dim > 0) in_dim else null);
        if (qp.mode == .gguf) return error.GgufUnsupported;
        const l: Linear = .{
            .w = try share(w),
            .s = try share(sc),
            .b = try share(try r.tensor(base, "biases")),
            .bits = qp.bits,
            .group_size = qp.group_size,
            .mode = qp.mode,
        };
        r.links.note(r.src, base, .{ l.w, l.s, l.b });
        return l;
    }

    /// A table kept in its checkpoint layout `[out, in]` (the embedding, the head): dense by its dtype, else quantized.
    pub fn tableAt(r: *Reader, base: []const u8, in_dim: u32) !Linear {
        const w = try r.tensor(base, "weight");
        if (w.ctx == null) return error.MissingWeight;
        switch (mlx.mlx_array_dtype(w)) {
            .bfloat16, .float16, .float32 => return .{ .w = try share(w) },
            else => {},
        }
        if ((try r.tensor(base, "scales")).ctx == null) return error.MissingWeight;
        return r.proj(base, in_dim);
    }
};

/// Joins quantized projections reading one input into one buffer (rows) when they share a packed geometry, rewriting
/// each to a row view of it and freeing its own copy and the source's; empty when they do not.
pub fn join(r: *Reader, o: *Owned, parts: []const *Linear) !Joined {
    var triples: [4][3]*Array = undefined;
    var originals: [4][3]Array = undefined;
    for (parts, 0..) |p, i| {
        triples[i] = .{ &p.w, &p.s, &p.b };
        originals[i] = .{ p.w, p.s, p.b };
    }
    const fused = (try fused_rows.joinAndRelease(r.src, &r.links, triples[0..parts.len], r.s)) orelse return .{};
    for (originals[0..parts.len]) |orig| for (orig) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_]Array{ fused.w, fused.s, fused.b }) |a| try o.own(a);
    const q = parts[0];
    return .{ .lin = .{ .w = fused.w, .s = fused.s, .b = fused.b, .bits = q.bits, .group_size = q.group_size, .mode = q.mode }, .widths = fused.widths };
}

/// The first of `prefixes` under which the source holds `<prefix>.<probe>`.
pub fn probePrefix(src: *const quant_abi.Source, prefixes: []const []const u8, probe: []const u8) ?[]const u8 {
    for (prefixes) |p| {
        var nb: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&nb, "{s}.{s}", .{ p, probe }) catch continue;
        if (src.tensor(key).ctx != null) return p;
    }
    return null;
}

/// The head: under the decoder's own prefix (`language_model` for the wrapper's trunk), then at the root, then the
/// tied embedding.
pub fn headOf(r: *Reader, o: *Owned, embed: Linear, hidden: u32, tied: bool) !Linear {
    var nb: [160]u8 = undefined;
    const nested = if (std.mem.eql(u8, r.prefix, "language_model.model")) "language_model" else r.prefix;
    for ([_][]const u8{ try std.fmt.bufPrint(&nb, "{s}.lm_head", .{nested}), "lm_head" }) |base| {
        if ((try r.tensor(base, "weight")).ctx == null) continue;
        const head = try r.tableAt(base, hidden);
        try o.linear(head);
        return head;
    }
    if (!tied) return error.MissingWeight;
    return embed;
}

test "load: dense packs have zero bits and only quantized packs need a mode" {
    try std.testing.expectEqual(0, (try quantParams(.{})).bits);
    const fp = try quantParams(.{ .bits = 4, .group_size = 32, .mode = .mxfp4 });
    try std.testing.expectEqual(params.QuantMode.mxfp4, fp.mode);
    try std.testing.expectEqual(32, fp.group_size);
    try std.testing.expectError(error.UnsupportedQuantMode, quantParams(.{ .bits = 4 }));
}
