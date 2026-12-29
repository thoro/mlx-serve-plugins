//! Whether a prompt's tail stays in the pass that holds it. The server's 8,192-row chunks ran a tail of 512 to 1,706 rows past a multiple of 8,192 of the
//! whole chat as a chunk of its own, with MLX's split-K product in the router. The 32,768-row passes cut it off there too (`wide_tail.alone`), to round
//! as those chunks did, and read all experts once more for it. Nothing runs 8,192-row chunks any more. With the setting on only a pass that would be
//! longer than a chunk still gives its tail away: a new prompt's first one, which takes a tail of up to 16,384 rows.
//! `DSV41TP_WHOLE_TAIL`, 1 unless set, 0 for a tail by itself; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("../narrow.zig");

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
var logged = false;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_WHOLE_TAIL");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    logged = false;
}

/// Where a pass at `pos` ends that would end at `whole`, and at `cut` with its tail by itself; `chunk`: the rows of a full pass.
pub fn end(pos: usize, whole: usize, cut: usize, chunk: usize) usize {
    if (!setting or cut == whole or whole - pos > chunk) return cut;
    if (!logged) log.info("[dsv41-whole-tail] a pass of {d} rows keeps its last {d}\n", .{ whole - pos, whole - cut });
    logged = true;
    return whole;
}
