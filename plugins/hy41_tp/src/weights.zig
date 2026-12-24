//! How the plugin reads its pack: each tensor by the release's name, cut to this rank's part, in a buffer of its own.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const config = @import("../config.zig");

const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const shape = kit.mlx_ops.shape;
const some = mlx.mlx_optional_int.some;
pub const Tp = @FieldType(kit.bases.block.Ctx, "tp");
pub const Pack = kit.weights.resident.Weights;
pub const Linear = kit.bases.blocks.linear.Linear;

/// Matrices of one shape `[matrices, out, in]`: affine codes with their scales and biases, or floats with neither.
pub const Bank = struct {
    w: A,
    s: A = .{},
    b: A = .{},
    bits: c_int = 0,

    /// `x @ W^T`, for `x` `[..., matrices, rows, in]`.
    pub fn each(m: Bank, g: *Graph, x: A) !A {
        if (m.bits == 0) return g.matmul(x, try g.transpose(m.w, &.{ 0, 2, 1 }));
        return g.call(mlx.mlx_quantized_matmul, .{ x, m.w, m.s, m.b, true, some(config.group), some(m.bits), "affine" });
    }

    /// `x @ W`, for `x` `[..., matrices, rows, out]`.
    pub fn back(m: Bank, g: *Graph, x: A) !A {
        if (m.bits == 0) return g.matmul(x, m.w);
        return g.call(mlx.mlx_quantized_matmul, .{ x, m.w, m.s, m.b, false, some(config.group), some(m.bits), "affine" });
    }

    /// `x @ W[i]^T` for each of the matrices `i` `[1, rows, picks]`; `x` is `[1, rows, picks or 1, 1, in]`.
    pub fn picked(m: Bank, g: *Graph, x: A, i: A) !A {
        if (m.bits == 0) return g.call(mlx.mlx_gather_mm, .{ x, try g.transpose(m.w, &.{ 0, 2, 1 }), A{}, i, false });
        return g.call(mlx.mlx_gather_qmm, .{ x, m.w, m.s, m.b, A{}, i, true, some(config.group), some(m.bits), "affine", A{}, false });
    }

    /// Rows `from` to `to` of each matrix, as arrays of `r`.
    pub fn rows(m: Bank, r: *const Reader, from: c_int, to: c_int) !Bank {
        var g = r.g.scope();
        defer g.deinit();
        var out: Bank = .{ .w = undefined, .bits = m.bits };
        out.w = try r.own(try g.sliceAxis(m.w, 1, from, to));
        if (m.bits == 0) return out;
        out.s = try r.own(try g.sliceAxis(m.s, 1, from, to));
        out.b = try r.own(try g.sliceAxis(m.b, 1, from, to));
        return out;
    }
};

pub const Reader = struct {
    /// Holds what is read for as long as it lives.
    g: *Graph,
    src: *Pack,
    cfg: *const config.Config,
    tp: Tp,

    /// This rank's part of the pack's tensor `name`, held by `g` and still unread. The map lets go of it.
    fn take(r: *const Reader, g: *Graph, name: []const u8) !A {
        const x = try g.keep(r.src.get(name) orelse {
            kit.log.err("hy41_tp: the pack has no {s}\n", .{name});
            return error.MissingWeight;
        });
        const stored = r.src.tensor_parts.get(name);
        r.src.remove(name);
        if (stored) |p| {
            if (config.cutOf(name) != null and p.rank == r.tp.rank and p.size == r.tp.world_size) return x;
            kit.log.err("hy41_tp: the pack holds part {d}/{d} of {s}, which rank {d}/{d} cannot use\n", .{ p.rank, p.size, name, r.tp.rank, r.tp.world_size });
            return error.WeightLayout;
        }
        if (r.tp.world_size == 1) return x;
        var whole: [8]u64 = undefined;
        const n = shape(x).len;
        for (whole[0..n], shape(x)) |*w, s| w.* = @intCast(s);
        const p = try config.partOf(r.cfg, name, whole[0..n], r.tp.rank) orelse return x;
        const seen = try g.reshape(x, &.{ @intCast(p.outer), @intCast(p.len), @intCast(p.inner) });
        var own_shape: [3]c_int = undefined;
        for (own_shape[0..n], p.shape[0..n]) |*o, s| o.* = @intCast(s);
        return g.reshape(try g.sliceAxis(seen, 1, @intCast(p.from), @intCast(p.to)), own_shape[0..n]);
    }

    /// `x` read now, into a buffer of its own: a half does not hold the whole, and no forward waits for a file.
    fn own(r: *const Reader, x: A) !A {
        const y = try r.g.adopt(try kit.mlx_array.materializedOwnedCopy(r.g.s, x));
        try kit.mlx_ops.eval(y);
        return y;
    }

    pub fn get(r: *const Reader, comptime fmt: []const u8, args: anytype) !A {
        var buf: [160]u8 = undefined;
        var g = r.g.scope();
        defer g.deinit();
        return r.own(try r.take(&g, try std.fmt.bufPrint(&buf, fmt, args)));
    }

    /// `get` with the last two axes exchanged, as a dense matrix is applied.
    pub fn turned(r: *const Reader, comptime fmt: []const u8, args: anytype) !A {
        var buf: [160]u8 = undefined;
        var g = r.g.scope();
        defer g.deinit();
        return r.own(try g.transpose(try r.take(&g, try std.fmt.bufPrint(&buf, fmt, args)), &.{ 1, 0 }));
    }

    /// The matrix or matrices `stem`: affine codes with their scales and biases, or floats, which the release calls `plain`.
    fn matrices(r: *const Reader, comptime stem: []const u8, comptime plain: []const u8, args: anytype) !Bank {
        var buf: [160]u8 = undefined;
        if (r.src.get(try std.fmt.bufPrint(&buf, stem ++ ".scales", args)) == null) return .{ .w = try r.get(plain, args) };
        const w = try r.get(stem ++ ".weight", args);
        const s = try r.get(stem ++ ".scales", args);
        const b = try r.get(stem ++ ".biases", args);
        const last = shape(w).len - 1;
        const words = shape(w)[last] * 32;
        const numbers = shape(s)[last] * config.group;
        for ([_]c_int{ 4, 5, 6, 8 }) |bits| if (words == bits * numbers and kit.mlx_ops.dtype(w) == .uint32) return .{ .w = w, .s = s, .b = b, .bits = bits };
        kit.log.err("hy41_tp: " ++ stem ++ " is not packed with 4, 5, 6 or 8 bits in groups of 64\n", args);
        return error.WeightLayout;
    }

    pub fn linear(r: *const Reader, comptime stem: []const u8, args: anytype) !Linear {
        const m = try r.matrices(stem, stem ++ ".weight", args);
        if (m.bits != 0) return .{ .w = m.w, .s = m.s, .b = m.b, .bits = @intCast(m.bits), .group_size = config.group };
        var g = r.g.scope();
        defer g.deinit();
        const w = try r.own(try g.transpose(m.w, &.{ 1, 0 }));
        r.g.drop(m.w);
        return .{ .w = w };
    }

    /// `matrices` as `count` of them, however the pack arranges their rows.
    pub fn bank(r: *const Reader, comptime stem: []const u8, comptime plain: []const u8, args: anytype, count: c_int) !Bank {
        var m = try r.matrices(stem, plain, args);
        m.w = try r.g.reshape(m.w, &.{ count, -1, shape(m.w)[shape(m.w).len - 1] });
        if (m.bits == 0) return m;
        m.s = try r.g.reshape(m.s, &.{ count, -1, shape(m.s)[shape(m.s).len - 1] });
        m.b = try r.g.reshape(m.b, &.{ count, -1, shape(m.b)[shape(m.b).len - 1] });
        return m;
    }
};

/// Every rank's `x`, one behind the other on `axis`.
pub fn gathered(g: *Graph, tp: Tp, x: A, axis: usize) !A {
    if (!tp.active()) return x;
    const d = tp.ops.?;
    var out: kit.abi.plugin.Array = .{};
    if (!d.all_gather(d.ctx, .{ .ctx = x.ctx }, &out).isOk()) return error.DistCollectiveFailed;
    const all = try g.adopt(.{ .ctx = out.ctx });
    const n = shape(x)[0];
    return g.concat(&.{ try g.sliceAxis(all, 0, 0, n), try g.sliceAxis(all, 0, n, 2 * n) }, @intCast(axis));
}

/// `x @ W^T` in F32: where a rank holds half of the matrix's columns, its part of the product.
pub fn part(g: *Graph, w: *const Linear, x: A) !A {
    return w.forward(g, try g.astype(x, .float32));
}

/// Rotates neighbouring pairs of the last axis; row `i` stands at position `(first + i) * step`.
pub fn rotated(g: *Graph, x: A, theta: f32, first: c_int, step: f32) !A {
    return g.call(mlx.mlx_fast_rope, .{ x, shape(x)[shape(x).len - 1], true, mlx.mlx_optional_float.some(theta), step, first, A{} });
}

/// `x` with the last `n` columns rotated.
pub fn rotatedTail(g: *Graph, x: A, n: c_int, theta: f32, first: c_int, step: f32) !A {
    const last = shape(x).len - 1;
    const width = shape(x)[last];
    return g.concat(&.{ try g.sliceAxis(x, last, 0, width - n), try rotated(g, try g.sliceAxis(x, last, width - n, width), theta, first, step) }, @intCast(last));
}
