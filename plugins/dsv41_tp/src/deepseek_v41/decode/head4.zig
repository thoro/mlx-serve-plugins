//! A rank's best token of a lone row without the head's whole product, as Hy4.1's `fast/head4.zig`. A second copy holds the upper halves of the
//! head's 8-bit codes: from it every column gets a coarse score, which is off by `far` times the row's length at most. The coarse leader is scored in
//! full, and then every column that the bound does not rule out, in the words of MLX's product. The best of these is the best of all, the first of
//! equal ones, as `ends.best` finds it.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("../deepseek_v41.zig");
const ends = @import("ends.zig");
const kernelSource = @import("../../kernel_text.zig").source;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const Handle = mlx.mlx_fast_metal_kernel;
/// The columns' inputs that share a scale and a bias.
const group = 64;

/// What stands beside a head of `n` columns of `k` 8-bit codes.
pub const Upper = struct {
    /// The codes' upper halves, 8 a word, u32 `[n, k / 8]`.
    w: A,
    /// F32 `[n]`: a column's score before its rounding to 16 bits and its coarse one lie no further apart than this times the row's length.
    far: A,

    /// Its bytes; 0 where the kernels do not serve such a head.
    pub fn bytes(n: u64, k: u64) u64 {
        return if (n < 1024 or n % group != 0 or k == 0 or k > 5120 or k % 512 != 0) 0 else n * (k / 2 + 4);
    }

    /// Reads the codes of `lin`, the rank's head, on the CPU. `m` owns the arrays. Null: not served.
    pub fn of(m: *dsv41.Dsv41Model, lin: *const dsv41.Lin) !?Upper {
        if (lin.s.ctx == null or lin.b.ctx == null or lin.qp.bits != 8 or lin.qp.group_size != group or lin.qp.mode != .affine) return null;
        const shape = mlx.getShape(lin.w);
        if (shape.len != 2) return null;
        const n: usize, const k: usize = .{ @intCast(shape[0]), @intCast(shape[1] * 4) };
        if (bytes(n, k) == 0 or !ends.is(lin.s, .bfloat16, &.{ n, k / group }) or !ends.is(lin.b, .bfloat16, &.{ n, k / group })) return null;
        try dsv41.evalAll(&.{ lin.w, lin.s, lin.b });
        const codes = std.mem.sliceAsBytes((mlx.mlx_array_data_uint32(lin.w) orelse return error.NoData)[0 .. n * k / 4]);
        const scales = (mlx.mlx_array_data_bfloat16(lin.s) orelse return error.NoData)[0 .. n * k / group];
        const biases = (mlx.mlx_array_data_bfloat16(lin.b) orelse return error.NoData)[0 .. n * k / group];
        const words = try m.gpa.alloc(u32, n * k / 8);
        defer m.gpa.free(words);
        const far = try m.gpa.alloc(f32, n);
        defer m.gpa.free(far);
        for (far, 0..) |*o, i| {
            var left: f64 = 0;
            var all: f64 = 0;
            for (0..k / group) |j| {
                const at = i * k / group + j;
                const c: Codes = codes[at * group ..][0..group].*;
                const two: @Vector(group / 2, u16) = @bitCast(c >> @splat(4));
                const halves: @Vector(group / 2, u8) = @truncate(two | two >> @splat(4));
                words[at * group / 8 ..][0 .. group / 8].* = @bitCast(halves);
                const x = wrong(c, wide(scales[at]), wide(biases[at]));
                left += x[0];
                all += x[1];
            }
            // Both sums' roundings: at most 7 + 8 + 2 + k / 256 + 31 a side, under 140 of 2^-24 = 8.4e-6 of the summands' length for k <= 5120.
            o.* = std.math.nextAfter(f32, @floatCast((@sqrt(left) + 1e-5 * @sqrt(all)) * (1 + 1e-6)), std.math.inf(f32));
            // The kernels' numbers stay finite for a row of up to 1e15.
            if (!(o.* < 1e6)) return null;
        }
        return .{
            .w = try m.own(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ @intCast(n), @intCast(k / 8) }, 2, .uint32)),
            .far = try m.own(mlx.mlx_array_new_data(far.ptr, &[_]c_int{@intCast(n)}, 1, .float32)),
        };
    }
};

const Codes = @Vector(group, u8);

/// Of a group's 64 numbers: the squares' sum of what the upper halves leave out, and of the most that a summand can be. Whole numbers but for the scale.
fn wrong(c: Codes, s: f64, b: f64) [2]f64 {
    const Wide = @Vector(group, u32);
    const low: Wide = c & @as(Codes, @splat(15));
    const high: Wide = @as(Wide, c) + @as(Wide, @splat(8));
    const sum = struct {
        fn sum(x: Wide) f64 {
            return @floatFromInt(@reduce(.Add, x));
        }
    }.sum;
    const left = sum(low * low) - 15 * sum(low) + group * 7.5 * 7.5;
    return .{ s * s * left, s * s * sum(high * high) + 2 * @abs(s * b) * sum(high) + group * b * b };
}

fn wide(u: u16) f64 {
    return @as(f32, @bitCast(@as(u32, u) << 16));
}

pub const SCORE = kernelSource("plugins/deepseek_v41/kernels/dec_head4_score.metal");
/// A launch's name, inputs, outputs and texts.
pub const Text = struct { name: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8 = "" };
pub const COARSE: Text = .{ .name = "dsv41tp_dec_head4_coarse", .ins = &.{ "x", "w4", "s", "b" }, .outs = &.{"near"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_coarse.metal") };
pub const LEAD: Text = .{ .name = "dsv41tp_dec_head4_lead", .ins = &.{ "near", "blocked", "x", "w", "s", "b" }, .outs = &.{"bar"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_lead.metal"), .header = SCORE };
pub const REST: Text = .{ .name = "dsv41tp_dec_head4_rest", .ins = &.{ "near", "bar", "far", "blocked", "x", "w", "s", "b" }, .outs = &.{"best"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_rest.metal"), .header = SCORE };
pub const LAST: Text = .{ .name = "dsv41tp_dec_head4_last", .ins = &.{"best"}, .outs = &.{"out"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_last.metal") };

pub fn build(t: Text) !Handle {
    return dsv41.buildKernel(t.name, t.ins, t.outs, t.source, t.header);
}

pub const Kernels = struct {
    coarse: Handle,
    lead: Handle,
    rest: Handle,
    last: Handle,

    pub fn init() !Kernels {
        return .{ .coarse = try build(COARSE), .lead = try build(LEAD), .rest = try build(REST), .last = try build(LAST) };
    }

    pub fn deinit(k: Kernels) void {
        for ([_]Handle{ k.coarse, k.lead, k.rest, k.last }) |h| _ = mlx.mlx_fast_metal_kernel_free(h);
    }
};

/// The first two launches: every column's coarse score F32 `[n]`; and F32 `[2]`, what a column has to reach and the row's length, -1 where the bound
/// does not hold.
pub fn look(sc: *Scope, k: *const Kernels, part: *const dsv41.HeadPart, u: Upper, x: A, mask: A) ![2]A {
    const n, const d = .{ part.hi - part.lo, @as(usize, @intCast(mlx.getShape(u.w)[1] * 8)) };
    const masked = mask.ctx != null;
    const near = try ends.launch(sc, k.coarse, &.{ x, u.w, part.lin.s, part.lin.b }, .{ .shape = .{ n, 0 }, .dims = 1, .dt = .float32 }, n * 8, 64, .{.{ "K", d }});
    // Without a mask the kernels do not read `blocked`.
    const bar = try ends.launch(sc, k.lead, &.{ near, if (masked) mask else x, x, part.lin.w, part.lin.s, part.lin.b }, .{ .shape = .{ 2, 0 }, .dims = 1, .dt = .float32 }, 1024, 1024, .{ .{ "K", d }, .{ "N", n }, .{ "LO", part.lo }, .{ "MASKED", @as(usize, @intFromBool(masked)) } });
    return .{ near, bar };
}

/// `ends.best` of the head's product with the normed row `x`. A NaN never wins; where nothing does, the best is minus infinity at column 0, as there.
/// Null: not served.
pub fn pick(sc: *Scope, k: *const Kernels, part: *const dsv41.HeadPart, u: Upper, x: A, mask: A) !?A {
    const n, const d = .{ part.hi - part.lo, @as(usize, @intCast(mlx.getShape(u.w)[1] * 8)) };
    const masked = mask.ctx != null;
    if (!ends.is(u.far, .float32, &.{n}) or !ends.is(x, .bfloat16, &.{ 1, d })) return null;
    if (masked and !ends.covers(mask, part)) return null;
    const near, const bar = try look(sc, k, part, u, x, mask);
    // Only `bar[0]` says which columns stay open: a higher bar that no winner lies below, such as the other rank's, belongs here.
    const some = try ends.launch(sc, k.rest, &.{ near, bar, u.far, if (masked) mask else x, x, part.lin.w, part.lin.s, part.lin.b }, .{ .shape = .{ n / 32 * 2, 0 }, .dims = 1, .dt = .float32 }, n, 64, .{ .{ "K", d }, .{ "LO", part.lo }, .{ "MASKED", @as(usize, @intFromBool(masked)) } });
    return try ends.launch(sc, k.last, &.{some}, .{ .shape = .{ 1, 2 }, .dt = .float32 }, 1024, 1024, .{.{ "N", n }});
}

test "dsv41_tp lone row, head: the copy's bytes, and no copy for a head the kernels do not serve" {
    try std.testing.expectEqual(64640 * 2564, Upper.bytes(64640, 5120));
    for ([_][2]u64{ .{ 64640, 5000 }, .{ 64650, 5120 }, .{ 64640, 5632 }, .{ 512, 5120 }, .{ 0, 5120 }, .{ 64640, 0 } }) |x| try std.testing.expectEqual(0, Upper.bytes(x[0], x[1]));
}
