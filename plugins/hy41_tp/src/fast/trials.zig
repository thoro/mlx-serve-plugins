//! Kernels that the plugin does not launch: other forms of its own, which the timing program runs beside them and the tests hold to the same results.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const experts = @import("experts.zig");
const hc = @import("hc.zig");
const l = @import("launch.zig");

const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

/// `experts.expert_kernel` with the weights unpacked to BF16 before the matrix unit reads them.
pub var unpacked: l.Kernel = .{
    .name = "hy41tp_expert_unpacked",
    .inputs = &experts.expert_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert_unpacked.metal"),
    .header = nax_header,
};

var window_kernel: l.Kernel = .{
    .name = "hy41tp_attn_window",
    .inputs = &.{ "q", "kv", "meta" },
    .outputs = &.{ "pacc", "pm", "pl" },
    .body = @embedFile("kernels/attn_window.metal"),
    .header = nax_header,
};

/// The reads of a prompt's rows over a window, `together` (1, 2 or 4) rows to a load of the keys. The rows are one user's, each a token after
/// the one before, and have no picks.
pub fn window(comptime together: c_int) *const attn.Read {
    return &struct {
        fn read(g: *l.Graph, c: *const attn.Call, q: l.Array, r: c_int, h: c_int) anyerror![3]l.Array {
            std.debug.assert(c.kv.len == 1 and c.picks == null);
            const parts = [_]c_int{ r, h, 1, attn.latent };
            const at: l.Grid = .{ .grid = .{ @divExact(h, 16) * 128 * together, @divTrunc(r + together - 1, together), 1 }, .group = 128 * together };
            return l.launch(g, &window_kernel, &.{ q, c.kv[0], try attn.facts(g, c.rows) }, at, &.{.{ "ROWS", together }}, 3, .{
                .{ &parts, .bfloat16 }, .{ parts[0..3], .float32 }, .{ parts[0..3], .float32 },
            });
        }
    }.read;
}

var mix_kernel: l.Kernel = .{
    .name = "hy41tp_hc_mix",
    .inputs = &.{ "y", "y_norm", "gates_in", "stream_in", "eps", "fn" },
    .outputs = &.{ "stream", "parts" },
    .body = @embedFile("kernels/hc_mix.metal"),
    .header = "#include <metal_simdgroup_matrix>\n",
};

var close_kernel: l.Kernel = .{
    .name = "hy41tp_hc_close",
    .inputs = &.{ "parts", "stream", "eps", "scale", "base", "x_norm" },
    .outputs = &.{ "x", "gates" },
    .body = @embedFile("kernels/hc_close.metal"),
};

/// `hc.enter`'s form for many rows in two launches: the mixes of each eight rows in `slices` threadgroups, then each row's sums in one of
/// its own. For a call that `hc.refusal` serves; 4 D is a multiple of 64 `slices`.
pub fn enterApart(g: *l.Graph, x: hc.Streams, site: *const hc.Site, eps: hc.Eps, slices: c_int) !hc.Entered {
    const sh = kit.mlx_ops.shape(x.h);
    const r = sh[0];
    const d = sh[2];
    const mix = kit.mlx_ops.shape(site.mixes)[0];
    const e = try hc.epsArray(g, eps);
    const eights = @divTrunc(r + 7, 8);
    const by = [_]l.Int{ .{ "D", d }, .{ "MIX", mix }, .{ "NT", slices } };
    const mixed = try l.launch(g, &mix_kernel, &.{ x.y, x.norm, x.gates, x.h, e, site.mixes }, .{ .grid = .{ slices * 256, l.filled(eights, slices, l.gpuCores()), 1 }, .group = 256 }, &by, 2, .{
        .{ sh, .float32 }, .{ &.{ eights * slices, 72 }, .float32 },
    });
    const out = try l.launch(g, &close_kernel, &.{ mixed[1], mixed[0], e, site.scale, site.base, site.norm }, .{ .grid = .{ l.filled(r, 1, l.gpuCores()) * 256, 1, 1 }, .group = 256 }, &by, 2, .{
        .{ &.{ r, d }, .bfloat16 }, .{ &.{ r, 2 * hc.mult }, .float32 },
    });
    return .{ .x = out[0], .gates = out[1], .h = mixed[0] };
}
