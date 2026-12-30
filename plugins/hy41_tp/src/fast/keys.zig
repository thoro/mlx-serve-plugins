//! `absorb` from BF16 numbers. The pack's 8-bit codes need the query in two BF16 pieces, scaled for each 64 columns, and so two products of the
//! matrix unit where these take one. Kept are the rows of `kv_b` that make a head's keys, 192 of its 448: 226 MB a Mac for the target's 42
//! layers, 15 to 31 for the drafter's. Cold on one M5 Ultra, 32 heads, against the codes: 38.0 -> 21.1 us at 116 rows, 114 -> 58 at 500, 192 -> 90 at 905,
//! 413 -> 183 at 2,048. Another rounding: the unit's products of rounded weights, as far from float64 (1.73e-3 for 1.66e-3).
//! For the trial's lever `key_rows`.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const small_wide = @import("small_wide.zig");
const Array = l.Array;
const shape = kit.mlx_ops.shape;

/// A head's rows of `kv_b`, those that make keys in front, and what they are multiplied into.
const key = 192;
const per_head = 448;
const latent = 512;

/// Whether `absorb` asks for it. Set by a trial alone.
pub var on = false;
/// The launches made, and the layers whose rows are held.
pub var ran: usize = 0;
pub var held: usize = 0;

/// For tests: a load keeps them without the environment's word.
pub var asked = false;

/// Whether a load keeps them.
pub fn wanted() bool {
    return asked or @import("../trial.zig").wanted();
}

/// The bytes that a load keeps beside the `codes` bytes of the pack's 8-bit tensor `name`.
pub fn billed(name: []const u8, codes: u64) u64 {
    if (!wanted() or !std.mem.endsWith(u8, name, ".self_attn.kv_b_proj.weight")) return 0;
    return 2 * codes / per_head * key;
}

/// The key rows of the 8-bit `kv_b` `[H * 448, 512]` in BF16, `[H * 192, 512]`. Null for another matrix.
pub fn rowsOf(g: *l.Graph, kv_b: l.Packed) !?Array {
    const n = shape(kv_b.w)[0];
    if (@rem(n, per_head) != 0 or !kv_b.has(&.{n}, latent, 8)) return null;
    const heads = @divExact(n, per_head);
    const all = try g.reshape(try small_wide.numbers(g, kv_b), &.{ heads, per_head, latent });
    return try g.contiguous(try g.reshape(try g.sliceAxis(all, 1, 0, key), &.{ heads * key, latent }));
}

pub var kernel: l.Kernel = .{
    .name = "hy41tp_absorb_keys",
    .inputs = &.{ "q", "w", "rot" },
    .outputs = &.{"out"},
    .body = blk: {
        @setEvalBranchQuota(1_000_000);
        const codes = @embedFile("kernels/absorb.metal");
        const start = std.mem.indexOf(u8, codes, "threadgroup bfloat piece").?;
        const end = std.mem.indexOf(u8, codes, "constexpr auto desc").?;
        const staged = codes[0..start] ++ @embedFile("kernels/absorb_keys.metal") ++ "\n" ++ codes[end..];
        const one = l.edited(l.edited(staged, "PER_HEAD = 448", "PER_HEAD = 192"),
            \\  auto lk = lo_t.slice(k, 0);
            \\  op.run(lk, bk, P);
            \\  for (int e = 0; e < 16; ++e) C[e] += P[e];
            \\
        , "");
        break :blk l.edited(l.edited(l.edited(one,
            \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> lo_t(piece + 16 * KEY, dextents<int32_t, 2>(KEY, 16));
            \\
        , ""), "tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> codes((device uint8_t*)w", "tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> codes((device bfloat*)w"), "bfloat(C[e] + shift[m])", "bfloat(C[e])");
    },
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

/// `attn.absorb`'s launch `at` for the queries `q` `[R, H * 256]` with the rows `w`. Null where it does not serve the call.
pub fn absorb(g: *l.Graph, w: Array, q: Array, angles: Array, h: c_int, at: l.Grid) !?Array {
    if (!on or !l.is(w, .bfloat16, &.{ h * key, latent })) return null;
    const out = try l.launch(g, &kernel, &.{ q, w, angles }, at, &.{}, 1, .{.{ &.{ shape(q)[0], h, latent + 64 }, .bfloat16 }});
    ran += 1;
    return out[0];
}
