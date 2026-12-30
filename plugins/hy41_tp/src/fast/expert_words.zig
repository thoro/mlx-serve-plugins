//! An expert's scale and bias of 64 codes in one word of 16 bits, not two. MLX's `quantize` takes for the bias the group's weight farthest from zero
//! and for the scale that weight over a whole number, -1 to -15 at 4 bits, both rounded to BF16. So the bias and the number give the scale back
//! to the bit, and a group of 36 bytes is one of 34. A group that no word holds has the word 0, and its bank's kernel then looks at the two numbers.
//! Bits of a word: the bias's sign, 4 of its exponent over the bank's `low`, its 7 of mantissa, 4 of the number.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const mlx = kit.mlx;
const Array = l.Array;
const Graph = l.Graph;

/// A bank's words, in the order of its scales.
pub const Words = struct {
    words: Array,
    /// i32 `[1]`: what the exponents in the words lie over.
    low: Array,
    /// Groups whose word is 0.
    apart: u32,
};

/// Both of a layer's banks.
pub const Pair = struct { gate_up: Words, down: Words };

/// Whether a load makes them. They cost 2 bytes a group beside the scales and biases, which the other readers still need: 2.2 GB a Mac.
pub fn wanted() bool {
    return is(std.c.getenv("HY41TP_EXPERT_WORDS")) or is(std.c.getenv("MLXTP_TRIAL"));
}

fn is(value: ?[*:0]const u8) bool {
    return if (value) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
}

/// Whether the products read them. Same numbers, so a rank decides alone.
pub var on = false;

/// What this load made.
pub var made: struct { groups: u64 = 0, apart: u64 = 0 } = .{};

pub fn load() void {
    on = is(std.c.getenv("HY41TP_EXPERT_WORDS"));
}

pub const header =
    \\constant float hy41tp_shares[16] = {
    \\  0.0f, -1.0f, -1.0f / 2.0f, -1.0f / 3.0f, -1.0f / 4.0f, -1.0f / 5.0f, -1.0f / 6.0f, -1.0f / 7.0f, -1.0f / 8.0f,
    \\  -1.0f / 9.0f, -1.0f / 10.0f, -1.0f / 11.0f, -1.0f / 12.0f, -1.0f / 13.0f, -1.0f / 14.0f, -1.0f / 15.0f};
    \\inline void hy41tp_pair(ushort v, ushort low, thread bfloat& s, thread bfloat& b) {
    \\  b = as_type<bfloat>(ushort((v & 0x8000) | (((v >> 4) & 0x7ff) + low)));
    \\  s = bfloat(float(b) * hy41tp_shares[v & 15]);
    \\}
    \\
;

var kernel: l.Kernel = .{
    .name = "hy41tp_expert_words",
    .inputs = &.{ "scales", "biases", "low" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert_words.metal"),
    .header = header,
};

/// The lowest exponent of BF16 that a word of a bank does not hold: 15 more are, up to that of `most`, the bank's largest bias.
fn lowOf(most: f32) i32 {
    const e: i32 = @intCast(@as(u32, @bitCast(@abs(most))) >> 23);
    return @max(e - 15, 0);
}

/// The words of `scales` and `biases`, BF16 of one shape. `g` keeps them; null without a GPU.
pub fn of(g: *Graph, scales: Array, biases: Array) !?Words {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(g.s)) return null;
    var tmp = g.scope();
    defer tmp.deinit();
    const n: c_int = @intCast(mlx.mlx_array_size(scales));
    const high = try tmp.call(mlx.mlx_max, .{ try tmp.astype(try tmp.call(mlx.mlx_abs, .{biases}), .float32), false });
    try kit.mlx_ops.eval(high);
    var most: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&most, high));
    const low = try tmp.fromSlice(i32, &.{lowOf(most)}, &.{1});
    const args = [_]Array{ try tmp.contiguous(scales), try tmp.contiguous(biases), low };
    const words = (try l.launch(&tmp, &kernel, &args, .{ .grid = .{ n, 1, 1 }, .group = 1 }, &.{}, 1, .{.{ kit.mlx_ops.shape(scales), .uint16 }}))[0];
    const zeros = try tmp.call(mlx.mlx_sum, .{ try tmp.astype(try tmp.call(mlx.mlx_logical_not, .{words}), .int32), false });
    try kit.mlx_ops.eval(zeros);
    var apart: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&apart, zeros));
    made.groups += @intCast(n);
    made.apart += @intCast(apart);
    return .{ .words = try g.keep(words), .low = try g.keep(low), .apart = @intCast(apart) };
}

/// A product's text that reads the words, for banks in blocks. `APART`: some groups have the word 0.
pub fn reading(comptime text: []const u8) [:0]const u8 {
    const loop = l.edited(text,
        \\      for (int e = 0; e < 8; ++e) {
        \\        const size_t at = BLOCKED ? w0[t] * KG + k * 32 + fn + e + 3 * (e & 4) : (w0[t] + fn + e + 3 * (e & 4)) * KG + k;
        \\        C[t][e] = fma(float(s[at]), prod[e], fma(float(b[at]), xs, C[t][e]));
        \\      }
    ,
        \\    for (int h = 0; h < 2; ++h) {
        \\      const size_t at = w0[t] * KG + k * 32 + fn + 16 * h;
        \\      const ushort4 v = *(const device ushort4*)(words + at);
        \\      #pragma clang loop unroll(full)
        \\      for (int e = 0; e < 4; ++e) {
        \\        bfloat s1, b1;
        \\        if (APART && v[e] == 0) {
        \\          s1 = s[at + e];
        \\          b1 = b[at + e];
        \\        } else hy41tp_pair(v[e], low7, s1, b1);
        \\        C[t][4 * h + e] = fma(float(s1), prod[4 * h + e], fma(float(b1), xs, C[t][4 * h + e]));
        \\      }
        \\    }
    );
    return l.edited(loop, "const uint item = threadgroup_position_in_grid.x;", "static_assert(BLOCKED && BITS == 4, \"4 bits in blocks\");\nconst ushort low7 = ushort(low[0] << 7);\nconst uint item = threadgroup_position_in_grid.x;");
}

const t = std.testing;
const spec = kit.testing.kernel_contract.spec;

/// The kernel's text in Zig.
fn wordOf(s: u16, b: u16, low: i32) u16 {
    const e = @as(i32, b >> 7 & 255) - low;
    const parts = @round(-spec.fromBf16(b) / spec.fromBf16(s));
    if (e < 1 or e > 15 or !(parts >= 1 and parts <= 15)) return 0;
    const v = b & 0x8000 | @as(u16, @intCast(e)) << 11 | (b & 127) << 4 | @as(u16, @intFromFloat(parts));
    return if (std.meta.eql(numbersOf(v, low), .{ s, b })) v else 0;
}

fn numbersOf(v: u16, low: i32) [2]u16 {
    const b = v & 0x8000 | (v >> 4 & 0x7ff) + (@as(u16, @intCast(low)) << 7);
    const share = @as(f32, -1) / @as(f32, @floatFromInt(v & 15));
    return .{ spec.toBf16(spec.fromBf16(b) * share), b };
}

test "hy41_tp expert words: the bias and a whole number give back each scale that MLX's quantize makes, what else there is has no word" {
    const low = lowOf(0.37);
    try t.expectEqual(125 - 15, low);
    for (1..16) |e| for (0..128) |mantissa| for (1..16) |parts| for ([_]u16{ 0, 0x8000 }) |sign| {
        const b = sign | @as(u16, @intCast(low + @as(i32, @intCast(e)))) << 7 | @as(u16, @intCast(mantissa));
        const s = spec.toBf16(spec.fromBf16(b) / -@as(f32, @floatFromInt(parts)));
        const v = wordOf(s, b, low);
        try t.expect(v != 0);
        try t.expectEqual([2]u16{ s, b }, numbersOf(v, low));
        // A scale one step off is no such scale: with 7 to 15 parts no other number of them gives it either.
        if (parts >= 7) try t.expectEqual(0, wordOf(s + 1, b, low));
    };
    const one = spec.toBf16(0.25);
    try t.expectEqual(0, wordOf(spec.toBf16(0.25 / -16.0), one, low));
    try t.expectEqual(0, wordOf(spec.toBf16(-1e-7), 0, low));
    try t.expectEqual(0, wordOf(spec.toBf16(-0.03125), one, low + 15));
}
