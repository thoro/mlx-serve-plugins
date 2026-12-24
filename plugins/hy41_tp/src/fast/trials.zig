//! Kernels that the plugin does not launch: other forms of its own, which the timing program runs beside them and the tests hold to the same results.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const experts = @import("experts.zig");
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
