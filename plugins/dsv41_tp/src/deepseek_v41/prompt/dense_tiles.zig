//! Threadgroup schedules for the prompt's regular NAX GEMMs.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/dense_tiles.zig at 60ae12c3 (trimmed).
const std = @import("std");

pub const Op = enum { wo_a, wq_b };
pub const Plan = std.EnumArray(Op, ?Variant);
pub const off = Plan.initFill(null);
/// A tensor pair's plans: `wo_a` in column bands and `wq_b` on its own threadgroup schedule.
pub const pair = Plan.init(.{ .wo_a = .woa4, .wq_b = .wqb2 });
pub const Tile = struct { bm: u16, bn: u16, bk: u16, wm: u8, wn: u8, swz: u8 };

fn schedule(bm: u16, bn: u16, bk: u16, swz: u8) Tile {
    return .{ .bm = bm, .bn = bn, .bk = bk, .wm = @intCast(bm / 32), .wn = @intCast(bn / 32), .swz = swz };
}

pub const Variant = enum {
    woa4,
    wqb2,

    pub fn tile(v: Variant) ?Tile {
        return switch (v) {
            .woa4 => null, // MLX batches independent output bands.
            .wqb2 => schedule(64, 128, 256, 0),
        };
    }

    // BF16 projections at the pair's widths. Leave short, thin and split-K dispatches to MLX.
    pub fn serves(v: Variant, m: usize, n: usize, k: usize) bool {
        if (m < 1024 or !mlxRegular(@intCast(m), @intCast(n), @intCast(k))) return false;
        return switch (v) {
            .wqb2 => n == 16384 and k == 1280,
            else => false,
        };
    }
};

/// MLX's regular NAX kernel vs its large-K split, for a single matrix.
pub fn mlxRegular(m: u32, n: u32, k: u32) bool {
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}
