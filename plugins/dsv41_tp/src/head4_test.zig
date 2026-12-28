//! A lone row's token without the head's whole product (deepseek_v41/decode/head4.zig), on a made head of the release's width: against the pick of the
//! whole product, with planted faults, and the bound that says which columns may be left out. On a Mac's GPU only.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const lone_test = @import("lone_test.zig");
const Bench = lone_test.Bench;
const differs = lone_test.differs;
const expectSame = lone_test.expectSame;
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const gpa = std.heap.c_allocator;
const head4 = dkern.head4;
const inf = std.math.inf(f32);

/// A rank's half of a made head, held in the codes a load makes, and its upper halves. Of its columns 41, 73 and 700 are the same.
fn Half(comptime P: type) type {
    return struct {
        const Self = @This();
        const k = 5120;
        /// `open`: the bound does not hold for such a row.
        const Case = struct { name: []const u8, x: A, mask: A = .{ .ctx = null }, open: bool = false };

        b: Bench(P) = undefined,
        /// Owns the upper halves alone.
        m: dsv41.Dsv41Model = undefined,
        sc: Scope = undefined,
        part: dsv41.HeadPart = undefined,
        kern: head4.Kernels = undefined,
        codes: []u8 = undefined,
        scales: []u16 = undefined,
        biases: []u16 = undefined,

        fn open(h: *Self, comptime pack: anytype, n: usize, rank: usize) !void {
            try h.b.open(pack);
            errdefer h.b.close();
            const r = h.b.rnd.random();
            const words = try gpa.alloc(u32, n * k / 4);
            errdefer gpa.free(words);
            h.codes = std.mem.sliceAsBytes(words);
            r.bytes(h.codes);
            h.scales = try gpa.alloc(u16, n * k / 64);
            errdefer gpa.free(h.scales);
            h.biases = try gpa.alloc(u16, n * k / 64);
            errdefer gpa.free(h.biases);
            // Scales of 2^-11 to 2^-10, and biases that put a column's middle near zero.
            for (h.scales, h.biases) |*s, *o| {
                s.* = 0x3A00 + @as(u16, r.int(u7));
                o.* = 0xBD80 + @as(u16, r.int(u7));
            }
            for ([_]usize{ 73, 700 }) |c| {
                @memcpy(h.codes[c * k ..][0..k], h.codes[41 * k ..][0..k]);
                for ([_][]u16{ h.scales, h.biases }) |x| @memcpy(x[c * k / 64 ..][0 .. k / 64], x[41 * k / 64 ..][0 .. k / 64]);
            }
            h.sc = h.b.scope();
            errdefer h.sc.deinit();
            const rows: c_int = @intCast(n);
            const lin: dsv41.Lin = .{
                .w = try h.sc.keep(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ rows, k / 4 }, 2, .uint32)),
                .s = try h.sc.keep(mlx.mlx_array_new_data(h.scales.ptr, &[_]c_int{ rows, k / 64 }, 2, .bfloat16)),
                .b = try h.sc.keep(mlx.mlx_array_new_data(h.biases.ptr, &[_]c_int{ rows, k / 64 }, 2, .bfloat16)),
                .qp = .{ .bits = 8, .group_size = 64 },
            };
            h.m = h.b.m;
            h.m.owned = .empty;
            errdefer h.free();
            h.part = .{ .lin = lin, .lo = rank * n, .hi = (rank + 1) * n, .rows = n, .size = 2, .upper = try head4.Upper.of(&h.m, &lin) orelse return error.Declined };
            h.kern = try .init();
        }

        fn free(h: *Self) void {
            for (h.m.owned.items) |x| _ = mlx.mlx_array_free(x);
            h.m.owned.deinit(h.m.gpa);
        }

        fn close(h: *Self) void {
            h.kern.deinit();
            h.free();
            h.sc.deinit();
            gpa.free(h.biases);
            gpa.free(h.scales);
            gpa.free(@as([]align(4) u8, @alignCast(h.codes)));
            h.b.close();
        }

        fn number(u: u16) f32 {
            return @bitCast(@as(u32, u) << 16);
        }

        /// Weight `j` of column `c`, and what its coarse form is too high by.
        fn at(h: *const Self, c: usize, j: usize) [2]f64 {
            const g = (c * k + j) / 64;
            const code = h.codes[c * k + j];
            const s: f64 = number(h.scales[g]);
            return .{ s * @as(f64, @floatFromInt(code)) + number(h.biases[g]), s * (7.5 - @as(f64, @floatFromInt(code & 15))) };
        }

        fn row(sc: *Scope, x: *const [k]f32) !A {
            return sc.astype(try sc.keep(mlx.mlx_array_new_data(x, &[_]c_int{ 1, k }, 2, .float32)), .bfloat16);
        }

        /// Column `c` times `s`, and noise of `spread`.
        fn along(h: *Self, sc: *Scope, c: usize, s: f32, spread: f32) !A {
            var x: [k]f32 = undefined;
            for (&x, 0..) |*v, j| v.* = spread * h.b.rnd.random().floatNorm(f32) + s * @as(f32, @floatCast(h.at(c, j)[0]));
            return row(sc, &x);
        }

        /// A row of length 40 along what column `c`'s upper halves leave out: no other of its length has a coarse score further off.
        fn worst(h: *const Self, sc: *Scope, c: usize) !A {
            var x: [k]f32 = undefined;
            for (&x, 0..) |*v, j| v.* = @floatCast(h.at(c, j)[1]);
            var sq: f64 = 0;
            for (x) |v| sq += @as(f64, v) * v;
            for (&x) |*v| v.* = @floatCast(v.* * 40 / @sqrt(sq));
            return row(sc, &x);
        }

        /// The same with the other sign, turned towards the column until it is just the best: its coarse score is as much too low as can be.
        fn hidden(h: *const Self, sc: *Scope, c: usize) !A {
            var own: [k]f64 = undefined;
            var left: [k]f64 = undefined;
            for (&own, &left, 0..) |*u, *e, j| u.*, e.* = h.at(c, j);
            for ([_]*[k]f64{ &own, &left }) |v| {
                var sq: f64 = 0;
                for (v) |a| sq += a * a;
                for (v) |*a| a.* /= @sqrt(sq);
            }
            const n = h.part.rows;
            const Dots = struct {
                fn of(half: *const Self, i: usize, x: [2]*const [k]f64) [2]f64 {
                    var d: [2]f64 = @splat(0);
                    for (0..k) |j| {
                        const w = half.at(i, j)[0];
                        for (&d, x) |*o, v| o.* += w * v[j];
                    }
                    return d;
                }
            };
            const mine = Dots.of(h, c, .{ &own, &left });
            var most: f64 = 0;
            for (0..n) |i| {
                if (i == c) continue;
                const its = Dots.of(h, i, .{ &own, &left });
                // g own - 40 left: column c wins from this g on.
                if (mine[0] > its[0]) most = @max(most, 40 * (mine[1] - its[1]) / (mine[0] - its[0]));
            }
            var x: [k]f32 = undefined;
            // A score is rounded to 16 bits: a little more, for a lead that shows.
            for (&x, own, left) |*v, u, e| v.* = @floatCast(most * 1.05 * u - 40 * e);
            return row(sc, &x);
        }

        fn blocks(h: *const Self, sc: *Scope, shut: []const usize, every: usize) !A {
            const v = try gpa.alloc(bool, 2 * h.part.rows);
            defer gpa.free(v);
            for (v, 0..) |*o, i| o.* = every > 0 and i % every == 0;
            for (shut) |c| v[h.part.lo + c] = true;
            return sc.keep(mlx.mlx_array_new_data(v.ptr, &[_]c_int{@intCast(v.len)}, 1, .bool_));
        }

        fn cases(h: *Self, sc: *Scope) ![29]Case {
            const nan = std.math.nan(f32);
            var c: [29]Case = undefined;
            for (c[0..3], [_]f32{ 0.01, 1, 30 }) |*o, spread| o.* = .{ .name = "drawn", .x = try h.along(sc, 0, 0, spread) };
            c[3] = .{ .name = "three equal columns", .x = try h.along(sc, 41, 8, 0.02) };
            c[4] = .{ .name = "three equal columns", .x = try h.along(sc, 41, -8, 0.02) };
            c[5] = .{ .name = "the first of the equal ones blocked", .x = c[3].x, .mask = try h.blocks(sc, &.{41}, 0) };
            c[6] = .{ .name = "the best column blocked", .x = try h.along(sc, 5, 8, 0.02), .mask = try h.blocks(sc, &.{5}, 0) };
            c[7] = .{ .name = "a third of the columns blocked", .x = c[1].x, .mask = try h.blocks(sc, &.{}, 3) };
            c[8] = .{ .name = "every column blocked", .x = c[1].x, .mask = try h.blocks(sc, &.{}, 1) };
            for (c[9..13], [_]usize{ 5, 300, 900, 1023 }) |*o, i| o.* = .{ .name = "hidden", .x = try h.hidden(sc, i), .mask = try h.blocks(sc, &.{0}, 0) };
            c[13] = .{ .name = "zeros", .x = try sc.zeros(&.{ 1, k }, .bfloat16), .open = true };
            // Past what the bound serves: every column stays open. Then some of the scores pass the largest number, then all.
            for (c[14..19], [_]f32{ 1e-25, 1e25, 1e35, 3e35, 1e36 }) |*o, spread| o.* = .{ .name = "squares that vanish or overflow", .x = try h.along(sc, 0, 0, spread), .open = true };
            for (c[19..22], [_]f32{ nan, inf, -inf }) |*o, odd| {
                var x: [k]f32 = undefined;
                for (&x) |*v| v.* = h.b.rnd.random().floatNorm(f32);
                x[77] = odd;
                o.* = .{ .name = "a NaN or infinite number", .x = try row(sc, &x), .open = true };
            }
            for (c[22..24]) |*o| o.* = .{ .name = "drawn, one blocked", .x = try h.along(sc, 0, 0, 1), .mask = try h.blocks(sc, &.{7}, 0) };
            // On either side of the shortest and the longest row that the bound serves, 1e-10 and 1e15, and a row of numbers below the normal ones.
            for (c[24..26], [_]f32{ 1.55e-12, 1.3e13 }) |*o, spread| o.* = .{ .name = "just within the limits", .x = try h.along(sc, 0, 0, spread) };
            for (c[26..29], [_]f32{ 1.25e-12, 1.5e13, 1e-39 }) |*o, spread| o.* = .{ .name = "squares that vanish or overflow", .x = try h.along(sc, 0, 0, spread), .open = true };
            return c;
        }

        /// `ends.best` of the whole product, where a NaN never wins.
        fn whole(h: *const Self, sc: *Scope, c: Case) !A {
            return try dkern.ends.best(sc, h.b.m.dec.ends.best, &h.part, try dsv41.vocabPart(sc, &h.part, c.x), c.mask) orelse error.Declined;
        }

        /// Wider steps' `localBest` gives the same best, but where some score is a NaN: MLX's argmax can hand that on.
        fn agreed(h: *const Self, sc: *Scope, c: Case) !void {
            const want = try h.whole(sc, c);
            const wider = try dspark.localBest(sc, &h.part, try dsv41.vocabPart(sc, &h.part, c.x), c.mask);
            if (try differs(&.{want}, &.{wider}) == null) return;
            const a, const b_ = .{ mlx.mlx_array_data_float32(want).?[0..2], mlx.mlx_array_data_float32(wider).?[0..2] };
            std.debug.print("head4: {s}: a lone step's best is {d} at {d}, a wider one's {d} at {d}\n", .{ c.name, a[0], a[1], b_[0], b_[1] });
            try testing.expect(std.math.isNan(b_[0]) and !std.math.isNan(a[0]));
        }

        /// Whether the case's best is the whole product's, both words of it.
        fn same(h: *const Self, sc: *Scope, c: Case) !bool {
            const got = try head4.pick(sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask) orelse return error.Declined;
            return try differs(&.{try h.whole(sc, c)}, &.{got}) == null;
        }

        /// Whether the bound rules a case's columns out: not for a row that it does not serve, whose columns all stay open.
        fn ruled(h: *const Self, sc: *Scope, c: Case) !void {
            const bar = (try head4.look(sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask))[1];
            try dsv41.evalAll(&.{bar});
            const all = c.open or std.mem.eql(u8, c.name, "every column blocked");
            errdefer std.debug.print("head4: {s}: the row's length is {d}\n", .{ c.name, mlx.mlx_array_data_float32(bar).?[1] });
            try testing.expectEqual(all, mlx.mlx_array_data_float32(bar).?[1] < 0);
        }
    };
}

/// The best of the head's whole product and its column by the four launches: drawn rows, equal, blocked and hidden columns, and numbers past the bound's
/// reach, on either rank's part of a mask.
pub fn short(comptime P: type, comptime pack: anytype) !void {
    for (0..2) |rank| {
        var h: Half(P) = .{};
        try h.open(pack, 1024, rank);
        defer h.close();
        var sc = h.b.scope();
        defer sc.deinit();
        for (try h.cases(&sc), 0..) |c, i| {
            errdefer std.debug.print("head4: case {d}, {s}, rank {d}\n", .{ i, c.name, rank });
            try h.agreed(&sc, c);
            try h.ruled(&sc, c);
            try testing.expect(try h.same(&sc, c));
        }
        // The hidden columns do win, though their coarse scores say otherwise.
        for ((try h.cases(&sc))[9..13], [_]f32{ 5, 300, 900, 1023 }) |c, column| {
            const got = (try head4.pick(&sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask)).?;
            try dsv41.evalAll(&.{got});
            try testing.expectEqual(column, mlx.mlx_array_data_float32(got).?[1]);
        }
        // Rows and masks of another kind go to the whole head.
        const x = try h.along(&sc, 0, 0, 1);
        for ([_][2]A{ .{ try sc.astype(x, .float32), .{ .ctx = null } }, .{ try sc.concat(&.{ x, x }, 0), .{ .ctx = null } }, .{ x, try sc.zeros(&.{100}, .bool_) } }) |bad| {
            try testing.expect(try head4.pick(&sc, &h.kern, &h.part, h.part.upper.?, bad[0], bad[1]) == null);
        }
    }
}

fn planted(comptime t: head4.Text, comptime from: []const u8, comptime to: []const u8) head4.Text {
    const own = comptime std.mem.indexOf(u8, t.source, from) != null;
    return comptime .{
        .name = t.name ++ "_fault",
        .ins = t.ins,
        .outs = t.outs,
        .source = if (own) dsv41.patched(t.source, from, to) else t.source,
        .header = if (own) t.header else dsv41.patched(t.header, from, to),
    };
}
const neighbour = planted(head4.COARSE, "(c >> (4 * j)) & 15u", "(c >> (4 * (j ^ 1))) & 15u");

/// Each planted fault gives another score or column in some case.
pub fn shortFaults(comptime P: type, comptime pack: anytype) !void {
    var h: Half(P) = .{};
    try h.open(pack, 1024, 1);
    defer h.close();
    var sc = h.b.scope();
    defer sc.deinit();
    const all = try h.cases(&sc);
    inline for (.{
        .{ "coarse", neighbour },
        .{ "lead", planted(head4.LEAD, "v > top && !(MASKED && blocked[LO + n] != 0)", "v > top") },
        .{ "lead", planted(head4.LEAD, "blocked[LO + n]", "blocked[n]") },
        .{ "rest", planted(head4.REST, "metal::fma(far[n0], bar[1], near[n0])", "near[n0]") },
        .{ "rest", planted(head4.REST, "metal::fma(far[n0], bar[1], near[n0])", "metal::fma(0.5f * far[n0], bar[1], near[n0])") },
        .{ "rest", planted(head4.REST, "wins && !(MASKED && blocked[uint(LO) + n0] != 0)", "wins") },
        .{ "rest", planted(head4.REST, "bar[1] < 0.0f || ", "") },
        .{ "rest", planted(head4.REST, "open &= open - 1u;", "open &= open - 1u; open &= open - 1u;") },
        .{ "rest", planted(head4.REST, "float(bfloat(simd_sum(res)))", "simd_sum(res)") },
        .{ "last", planted(head4.LAST, "simd_min(top == most ? place : 0xFFFFFFFFu)", "simd_max(top == most ? place : 0u)") },
    }, 0..) |f, i| {
        const slot = &@field(h.kern, f[0]);
        const held = slot.*;
        defer slot.* = held;
        slot.* = try head4.build(f[1]);
        defer _ = mlx.mlx_fast_metal_kernel_free(slot.*);
        var seen: usize = 0;
        for (all) |c| seen += @intFromBool(!try h.same(&sc, c));
        errdefer std.debug.print("head4: fault {d}, in {s}, not seen\n", .{ i, f[0] });
        try testing.expect(seen > 0);
    }
}

/// The bound itself, which the proof stands on: for every column of a rank's half, the score before its rounding to 16 bits lies within it of the coarse
/// one, for drawn rows and for the worst there are. That the words are the same shows this only where a column just misses it.
pub fn shortBound(comptime P: type, comptime pack: anytype) !void {
    const n = 64640;
    const drawn = 32;
    const columns = [_]usize{ 0, 20_011, 41_999, n - 1 };
    var h: Half(P) = .{};
    try h.open(pack, n, 0);
    defer h.close();
    const right = h.kern.coarse;
    const wrong = try head4.build(neighbour);
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong);
    defer h.kern.coarse = right;
    var most: [2][2]f64 = @splat(@splat(0));
    var broken: usize = 0;
    for (0..drawn + columns.len) |i| {
        var sc = h.b.scope();
        defer sc.deinit();
        const x = if (i < drawn) try h.along(&sc, 1009 * i, if (i % 2 == 1) 8 else 0, 1) else try h.worst(&sc, columns[i - drawn]);
        // The product of the same numbers in F32: the sums before their rounding, as the rounding shows.
        var floats = h.part.lin;
        floats.s = try sc.astype(floats.s, .float32);
        floats.b = try sc.astype(floats.b, .float32);
        const full = try floats.apply(&sc, try sc.astype(x, .float32));
        try expectSame(&.{try h.part.lin.apply(&sc, x)}, &.{try sc.astype(full, .bfloat16)});
        for ([_]mlx.mlx_fast_metal_kernel{ right, wrong }, &most, 0..) |kern, *top, fault| {
            h.kern.coarse = kern;
            const near, const bar = try head4.look(&sc, &h.kern, &h.part, h.part.upper.?, x, .{ .ctx = null });
            try dsv41.evalAll(&.{ full, near, bar });
            const length: f64 = mlx.mlx_array_data_float32(bar).?[1];
            try testing.expect(length > 0);
            var share: f64 = 0;
            for (mlx.mlx_array_data_float32(full).?[0..n], mlx.mlx_array_data_float32(near).?[0..n], mlx.mlx_array_data_float32(h.part.upper.?.far).?[0..n]) |a, c, bound| {
                const s = @abs(@as(f64, a) - c) / (length * bound);
                share = if (std.math.isFinite(s)) @max(share, s) else inf;
            }
            const kind = &top[@intFromBool(i >= drawn)];
            kind.* = @max(kind.*, share);
            if (fault == 1 and i < drawn and share > 1) broken += 1;
        }
    }
    std.debug.print("head4: of the bound, drawn rows use {d:.4} at most, the worst rows {d:.4}; with a neighbour's half byte {d:.2} and {d:.2}\n", .{ most[0][0], most[0][1], most[1][0], most[1][1] });
    for (most[0]) |s| try testing.expect(s <= 1);
    // Half the bound does not hold: the worst rows need nearly all of it.
    try testing.expect(most[0][1] / 0.5 > 1.9);
    // Nor does the bound for halves taken from the neighbour, for any drawn row.
    try testing.expectEqual(drawn, broken);
}
