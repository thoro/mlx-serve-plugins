//! For a prompt's pass that runs uncut the ranks add the routed experts' latent rows in place of the finished ones: half the bytes on the link. Each
//! rank then needs the shared expert whole. The half it lacks today, and that expert's own last product, run while the sum is on the link; behind
//! the sum stands the routed experts' last product alone. In rounds that product takes longer than the bytes it saves (one M5 Ultra, us a layer: +44
//! at 116 rows, -26 at 400, -56 at 512, -121 at 905). A pass in two halves has the other half's work there already.
//! Another rounding. For the trial's lever `latent_sum`, whose load holds the matrices for it: 0.6 GB a Mac.

const std = @import("std");
const kit = @import("mlx_serve");
const trial = @import("trial.zig");
const weights = @import("weights.zig");

const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Matrix = weights.Matrix;
const shape = kit.mlx_ops.shape;

pub var on = false;
/// The sums made so.
pub var ran: usize = 0;
/// The fewest rows: more than any round has. Only a test moves it.
pub var least: usize = @import("fast/fast.zig").experts.round_plan_rows + 1;

/// What a rank multiplies by in an expert layer besides its own part of it.
pub const Whole = struct {
    /// Whether this rank's half of the shared expert is the first.
    first: bool,
    /// The other rank's gate rows of the shared expert, then its up rows.
    other: Matrix,
    /// From both halves' inner numbers to the stream.
    down: Matrix,
    /// From the routed experts' latent sum to the stream.
    up: Matrix,

    /// From each rank's `shared`, its gate and up rows, and `close`: the columns of `up`, `k` of them, and its own of `down`. Both ranks ask for it
    /// at the same place. `g` holds it.
    pub fn of(g: *Graph, tp: weights.Tp, shared: Matrix, close: Matrix, k: c_int) !Whole {
        var tmp = g.scope();
        defer tmp.deinit();
        var out: Whole = .{ .first = tp.rank == 0, .other = .{ .w = .{}, .bits = shared.bits }, .down = .{ .w = .{}, .bits = close.bits }, .up = .{ .w = .{}, .bits = close.bits } };
        const rows = shape(shared.w)[0];
        const at: c_int = if (out.first) rows else 0;
        inline for (.{ "w", "s", "b" }) |field| if (@field(shared, field).ctx != null) {
            const both = try weights.exchanged(&tmp, tp, @field(shared, field));
            @field(out.other, field) = try weights.owned(g, try tmp.sliceAxis(both, 0, at, at + rows));
            const joint = @field(close, field);
            const end = shape(joint)[1];
            const cut = @divExact(end * k, k + @divExact(rows, 2));
            @field(out.up, field) = try weights.owned(g, try tmp.sliceAxis(joint, 1, 0, cut));
            const columns = try tmp.contiguous(try tmp.sliceAxis(joint, 1, cut, end));
            @field(out.down, field) = try weights.owned(g, try weights.joined(&tmp, try weights.exchanged(&tmp, tp, columns), 1));
        };
        return out;
    }

    /// What `down` multiplies: this rank's inner numbers and the other's, in the same order on both.
    pub fn inner(w: *const Whole, g: *Graph, own: A, other: A) !A {
        return g.concat(&if (w.first) .{ own, other } else .{ other, own }, 1);
    }
};

/// The bytes that a trial's load keeps beside the `part` bytes it has of the pack's tensor `name`.
pub fn billed(name: []const u8, part: u64) u64 {
    if (!trial.wanted()) return 0;
    if (std.mem.indexOf(u8, name, ".mlp.routed_expert_up_proj.") != null) return part;
    if (std.mem.indexOf(u8, name, ".mlp.shared_experts.") == null) return 0;
    return if (std.mem.indexOf(u8, name, ".down_proj.") != null) 2 * part else part;
}
