//! The hyper-connections: all that lies between two sublayers in one launch, for any number of rows. A sublayer's output is not added to the
//! streams at once: `Streams` holds it beside them, and the next `enter` norms it, adds it, and makes the next sublayer's input.
//! Everything is F32 but the sublayers' inputs and outputs. `refusal` names what is not served.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

const Array = l.Array;
const Graph = l.Graph;

pub const mult = 4;
/// Rows of which each gets threadgroups of its own; more share the mixes' weights by eight, in another order of the sums.
pub const row_limit = 16;
const most_rows = 128;

/// The threadgroups a row is cut into, and the threads of one.
pub const Cut = struct { slices: c_int = 24, threads: c_int = 512 };

/// The rows' streams and what the last sublayer adds to them: `h[i] + gates[4 + i] * rms_norm(y, norm)`.
pub const Streams = struct {
    /// F32 `[R, 4, D]`.
    h: Array,
    /// F32 `[R, 8]`, as `enter` gives them.
    gates: Array,
    /// The sublayer's output before its own norm, BF16 `[R, D]`, and that norm's weight F32 `[D]`.
    y: Array,
    norm: Array,
};

/// One hyper-connection's weights, F32.
pub const Site = struct {
    /// `[8, 4 D]`; the head's `[4, 4 D]`.
    mixes: Array,
    /// `[2]` and `[8]`; the head's `[1]` and `[4]`.
    scale: Array,
    base: Array,
    /// The norm of the sublayer's input, `[D]`; the head's is the model's last.
    norm: Array,
};

pub const Eps = struct { norm: f32, hc: f32, magnitude: f32 };

pub const Entered = struct {
    /// The sublayer's normed input, BF16 `[R, D]`.
    x: Array,
    /// The streams, for `Streams` with the sublayer's output.
    h: Array,
    gates: Array,
};

pub const Refusal = enum { no_gpu, width, formats };

fn streamsRefusal(s: kit.mlx_ops.Stream, x: Streams) ?Refusal {
    const sh = kit.mlx_ops.shape(x.h);
    if (sh.len != 3 or sh[0] < 1 or sh[1] != mult) return .formats;
    const r = sh[0];
    const d = sh[2];
    if (d < 1024 or @rem(d, 1024) != 0 or @rem(mult * d, (Cut{}).slices) != 0) return .width;
    if (!l.is(x.h, .float32, sh) or !l.is(x.gates, .float32, &.{ r, 2 * mult }) or !l.is(x.y, .bfloat16, &.{ r, d }) or !l.is(x.norm, .float32, &.{d})) return .formats;
    return if (kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(s)) null else .no_gpu;
}

pub fn refusal(s: kit.mlx_ops.Stream, x: Streams, site: *const Site) ?Refusal {
    const why = streamsRefusal(s, x);
    if (why != null and why != .no_gpu) return why;
    const d = kit.mlx_ops.shape(x.h)[2];
    const m = kit.mlx_ops.shape(site.mixes);
    if (m.len != 2 or (m[0] != mult and m[0] != 2 * mult)) return .formats;
    const fits = l.is(site.mixes, .float32, &.{ m[0], mult * d }) and l.is(site.scale, .float32, &.{@divExact(m[0], mult)}) and
        l.is(site.base, .float32, &.{m[0]}) and l.is(site.norm, .float32, &.{d});
    return if (fits) why else .formats;
}

const inputs = [_][*:0]const u8{ "y", "y_norm", "gates_in", "stream_in", "eps" };
const site_inputs = [_][*:0]const u8{ "fn", "scale", "base", "x_norm" };
const outputs = [_][*:0]const u8{ "x", "gates", "stream" };

var row_kernel: l.Kernel = .{ .name = "hy41tp_hc_row", .inputs = &(inputs ++ site_inputs ++ .{"counter"}), .outputs = &(outputs ++ .{"parts"}), .body = @embedFile("kernels/hc_row.metal") };
var tile_kernel: l.Kernel = .{ .name = "hy41tp_hc_tile", .inputs = &(inputs ++ site_inputs), .outputs = &outputs, .body = @embedFile("kernels/hc_tile.metal"), .header = "#include <metal_simdgroup_matrix>\n" };
var stream_kernel: l.Kernel = .{ .name = "hy41tp_hc_stream", .inputs = &inputs, .outputs = &.{"stream"}, .body = @embedFile("kernels/hc_stream.metal") };

pub fn epsArray(g: *Graph, e: Eps) !Array {
    return g.fromSlice(f32, &.{ e.norm, e.hc, e.magnitude }, &.{3});
}

/// The next sublayer's input, or the head's last hidden rows. Null where `refusal` names a reason.
pub fn enter(g: *Graph, x: Streams, site: *const Site, eps: Eps) !?Entered {
    if (refusal(g.s, x, site) != null) return null;
    return try enterBy(g, x, site, eps, if (kit.mlx_ops.shape(x.h)[0] > row_limit) null else .{});
}

/// `enter` for a call that `refusal` serves: up to 128 rows with threadgroups of their own, cut `by`, or any number, eight a threadgroup.
pub fn enterBy(g: *Graph, x: Streams, site: *const Site, eps: Eps, by: ?Cut) !Entered {
    const sh = kit.mlx_ops.shape(x.h);
    const r = sh[0];
    const d = sh[2];
    const mix = kit.mlx_ops.shape(site.mixes)[0];
    const args = [_]Array{ x.y, x.norm, x.gates, x.h, try epsArray(g, eps), site.mixes, site.scale, site.base, site.norm };
    const made = [_]l.Out{ .{ &.{ r, d }, .bfloat16 }, .{ &.{ r, 2 * mult }, .float32 }, .{ sh, .float32 } };
    const cut = by orelse {
        const out = try l.launch(g, &tile_kernel, &args, .{ .grid = .{ @divTrunc(r + 7, 8) * 256, 1, 1 }, .group = 256 }, &.{ .{ "D", d }, .{ "MIX", mix } }, 3, made);
        return .{ .x = out[0], .gates = out[1], .h = out[2] };
    };
    // The threadgroups of a row count themselves in here, so each launch needs its own.
    const counter = try g.fromSlice(u32, &@as([most_rows]u32, @splat(0)), &.{most_rows});
    const at: l.Grid = .{ .grid = .{ cut.slices * cut.threads, l.filled(r, cut.slices, l.gpuCores()), 1 }, .group = cut.threads };
    const out = try l.launch(g, &row_kernel, &(args ++ .{counter}), at, &.{
        .{ "D", d }, .{ "MIX", mix }, .{ "NT", cut.slices }, .{ "TPG", cut.threads },
    }, 4, made ++ .{.{ &.{ r * cut.slices, mix + 1 }, .float32 }});
    return .{ .x = out[0], .gates = out[1], .h = out[2] };
}

/// The streams with the last sublayer's output in them, F32 `[R, 4, D]`: for a layer that adds to them itself. Null as `enter`.
pub fn settle(g: *Graph, x: Streams, eps: Eps) !?Array {
    if (streamsRefusal(g.s, x) != null) return null;
    const sh = kit.mlx_ops.shape(x.h);
    const out = try l.launch(g, &stream_kernel, &.{ x.y, x.norm, x.gates, x.h, try epsArray(g, eps) }, .{ .grid = .{ sh[0] * 256, 1, 1 }, .group = 256 }, &.{ .{ "D", sh[2] }, .{ "TPG", 256 } }, 1, .{.{ sh, .float32 }});
    return out[0];
}

/// Streams to which nothing is left to add.
pub fn settled(g: *Graph, h: Array) !Streams {
    const sh = kit.mlx_ops.shape(h);
    return .{ .h = h, .gates = try g.zeros(&.{ sh[0], 2 * mult }, .float32), .y = try g.zeros(&.{ sh[0], sh[2] }, .bfloat16), .norm = try g.zeros(&.{sh[2]}, .float32) };
}
