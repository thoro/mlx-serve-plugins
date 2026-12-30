//! Full passes against serial submission, including the cached words and exact launch counts.

const trunk = @import("trunk.zig");
const std = @import("std");
const kit = @import("mlx_serve");
const fixture = @import("fixture.zig");
const reference = @import("reference_test.zig");
const forms = @import("forms.zig");
const plugin = @import("../plugin.zig");
const fast = @import("fast/fast.zig");
const launch = @import("fast/launch.zig");
const Matrix = @import("weights.zig").Matrix;

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const driver = kit.bases.trunk;
const testing = std.testing;
const Bench = reference.Bench;
const A = mlx.mlx_array;

const users = 8;
/// The small pack's tables stand before layers 1 and 4, the release's widths' before layer 1. A step's own first layer is dense.
const Pack = struct {
    layers: usize,
    /// The sums MLX waits for, but for the last: those before a table, and the first layer's, which goes over by itself.
    landed: u64,
    /// The first layer and every fourth behind it.
    fourth: u64,
    /// Whether it has the 512 experts that `routeRows` serves.
    routed: bool = false,
};
const small: Pack = .{ .layers = fixture.layers, .landed = 2, .fourth = 2 };
const wide_pack: Pack = .{ .layers = 3, .landed = 1, .fourth = 1 };

const Call = struct { who: []const usize, rows: u32 = 1, counts: []const u32 = &.{}, prompt: bool = false };
const all = [_]usize{ 5, 0, 7, 2, 1, 6, 3, 4 };
const calls = [_]Call{
    // Prompts, two of them of few rows, whose last layer goes on with one.
    .{ .who = &.{0}, .rows = 90, .prompt = true },
    .{ .who = &.{1}, .rows = 5, .prompt = true },
    .{ .who = &.{2}, .rows = 31, .prompt = true },
    .{ .who = &.{3}, .rows = 2, .prompt = true },
    .{ .who = &.{4}, .rows = 9, .prompt = true },
    .{ .who = &.{5}, .rows = 47, .prompt = true },
    .{ .who = &.{6}, .rows = 12, .prompt = true },
    .{ .who = &.{7}, .rows = 70, .prompt = true },
    // One request's round.
    .{ .who = &.{0}, .rows = 2 },
    .{ .who = &.{1}, .rows = 3 },
    .{ .who = &.{0}, .rows = 4 },
    .{ .who = &.{2}, .rows = 5 },
    .{ .who = &.{0}, .rows = 6 },
    .{ .who = &.{7}, .rows = 7 },
    .{ .who = &.{0}, .rows = 8 },
    .{ .who = &.{1}, .rows = 8 },
    // Rounds of several.
    .{ .who = &.{ 2, 0, 1 }, .rows = 5, .counts = &.{ 2, 5, 1 } },
    .{ .who = &.{ 1, 3 }, .rows = 4 },
    .{ .who = &.{ 7, 5 }, .rows = 3, .counts = &.{ 3, 1 } },
    // Plain steps of 2 to 8.
    .{ .who = all[0..2] },
    .{ .who = all[0..3] },
    .{ .who = all[0..4] },
    .{ .who = all[1..6] },
    .{ .who = all[0..6] },
    .{ .who = all[1..8] },
    .{ .who = all[0..8] },
    // These ask for nothing.
    .{ .who = &.{0} },
    .{ .who = &.{0}, .rows = 9 },
    .{ .who = all[0..8], .rows = 2 },
};
/// For the release's widths without a GPU, where a call takes seconds.
const quick_calls = [_]Call{
    .{ .who = &.{1}, .rows = 5, .prompt = true },
    .{ .who = &.{3}, .rows = 2, .prompt = true },
    .{ .who = &.{1}, .rows = 6 },
    .{ .who = &.{ 1, 3 } },
    .{ .who = &.{1} },
};

fn rowsOf(c: Call) u64 {
    if (c.counts.len == 0) return c.who.len * c.rows;
    var n: u64 = 0;
    for (c.counts) |x| n += x;
    return n;
}

/// What a call should launch.
fn expected(c: Call, submitted: bool, gpu: bool, pair: bool, p: Pack) forms.Count {
    const n = rowsOf(c);
    if (!forms.few(n)) return .{};
    // The last layer of a prompt goes on with one row.
    const cut: u64 = @intFromBool(c.prompt);
    const layers = p.layers;
    return .{
        .passes = 1,
        .rows = n,
        .layers = layers - cut,
        .routed = if (gpu and p.routed) layers - 1 - cut else 0,
        .nears = if (gpu and n == 5 and c.who.len != 5) layers - 1 - cut else 0,
        .handed = if (submitted) p.fourth else 0,
        .waited = if (gpu and pair and submitted) left(c, p) else 0,
        // Two a layer and the head's, but for what has one row.
        .twice = if (gpu) 2 * layers + 1 - 2 * cut else 0,
    };
}

/// The sums of all of a pair's rows that their reader waits for: not those before a table, nor the last layer's where it was handed over.
fn left(c: Call, p: Pack) u64 {
    if (!forms.few(rowsOf(c))) return 0;
    if (c.prompt) return 2 * p.layers - p.landed - 2;
    return 2 * p.layers - p.landed;
}

fn sameWords(g: *ops.Graph, x: A, y: A) !bool {
    const same = try g.call(mlx.mlx_array_equal, .{ x, y, false });
    try ops.eval(same);
    var yes: bool = undefined;
    try mlx.check(mlx.mlx_array_item_bool(&yes, same));
    return yes;
}

fn packOf(b: *Bench) Pack {
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    if (m.base.weights.layers.len != wide_pack.layers) return small;
    var p = wide_pack;
    p.routed = m.base.weights.cfg.n_routed_experts == 512;
    return p;
}

/// Compare with the graph submitted all at once and sums landed by MLX.
fn expectForms(b: *Bench, gpu: bool, behind: u32) !void {
    const forced = fast.waits.forced;
    defer fast.waits.forced = forced;
    defer trunk.submits = true;
    const pair = @as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).base.tp.active();
    const layers = @as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).base.weights.layers.len;
    const pack = packOf(b);
    // The host's caches are known from the first forward of the kit's own driver.
    var first = try reference.newCache();
    defer first.deinit();
    try ops.eval(try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{ .hidden = false })));
    var caches: [2][users]driver.Cache = undefined;
    {
        for (&caches) |*cs| for (cs) |*c| {
            c.* = try reference.newCache();
        };
        defer for (&caches) |*cs| for (cs) |*c| c.deinit();
        for (@as([]const Call, if (!gpu and layers == wide_pack.layers) &quick_calls else &calls), 0..) |call, i| {
            var g = b.g.scope();
            defer g.deinit();
            errdefer std.debug.print("\nerror: FORMS: call {d}, {d} rows, {d} tokens more\n", .{ i, rowsOf(call), behind });
            var said: [2]A = undefined;
            var stayed: [2]u64 = undefined;
            for (&said, &stayed, &caches, [_]bool{ false, true }) |*x, *own, *cs, submitted| {
                trunk.submits = submitted;
                fast.waits.forced = if (submitted) forced else false;
                const was = forms.count;
                const sums = fast.waits.used;
                if (call.prompt) {
                    const more = if (call.rows > 9) behind else 0;
                    x.* = try b.prompt(&g, &cs[call.who[0]], @intCast(call.rows + more));
                } else x.* = try b.together(&g, cs, call.who, call.rows, call.counts);
                try ops.eval(x.*);
                own.* = (fast.waits.used.sums - sums.sums) - (fast.waits.used.handed - sums.handed);
                var got = forms.count.since(was);
                // How many products a layer has depends on the pack; that there are some, and only where asked, does not.
                const many = gpu and forms.few(rowsOf(call));
                try testing.expectEqual(many, got.many > 0);
                got.many = 0;
                const want = expected(call, submitted, gpu, pair, pack);
                errdefer std.debug.print("\nerror: FORMS: launched {any}\nerror: FORMS: expected {any}\n", .{ got, want });
                try testing.expectEqual(want, got);
            }
            if (pair and forms.few(rowsOf(call))) {
                try testing.expectEqual(0, stayed[0]);
                // A prompt's last layer also leaves its two single-row sums to their readers.
                try testing.expectEqual(left(call, pack) + 2 * @as(u64, @intFromBool(call.prompt)), stayed[1]);
            }
            for (call.who) |u| for (caches[0][u].kv.entries[0..layers], caches[1][u].kv.entries[0..layers], 0..) |x, y, layer| {
                errdefer std.debug.print("\nerror: FORMS: caches of user {d}, layer {d}\n", .{ u, layer });
                for ([_][2]A{ .{ x.keys, y.keys }, .{ x.values, y.values } }) |p| {
                    const n = @min(ops.shape(p[0])[2], @as(c_int, @intCast(caches[0][u].pos)));
                    if (!try sameWords(&g, try g.sliceAxis(p[0], 2, 0, n), try g.sliceAxis(p[1], 2, 0, n))) return error.OtherCaches;
                }
            };
            if (!try sameWords(&g, said[0], said[1])) return error.OtherLogits;
        }
    }
}

test "hy41_tp forms: whole passes agree with serial submission and count their launches" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    try expectForms(&b, false, 0);
}

fn linked(rank: u32) kit.abi.plugin.DistOps {
    const Later = @import("pair_test.zig").Later;
    return .{ .rank = rank, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange };
}

test "hy41_tp forms: on a pair a few rows' sums are left to their readers where asked, before a table they land, and the words are the same" {
    defer fast.waits.forced = null;
    fast.waits.forced = true;
    for (0..2) |rank| {
        var b: Bench = undefined;
        const link = linked(@intCast(rank));
        try b.open(.{ .bits = 4, .released = true }, &link, null);
        defer b.close();
        try expectForms(&b, false, 0);
    }
}

test "hy41_tp forms: a few rows hand over the first layer and every fourth where asked" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try reference.newCache();
    defer cache.deinit();
    for ([_]struct { c_int, bool }{ .{ 5, false }, .{ 9, true } }) |x| {
        const logits = try b.g.adopt(try b.t.forward(&cache, try b.g.zeros(&.{ 1, x[0] }, .int32), .{ .hidden = false }));
        try mlx.check(mlx.mlx_synchronize(b.g.s));
        for (cache.kv.entries, 0..) |e, i| try testing.expectEqual(x[1] or i < small.layers - 1, mlx.arrayIsAvailable(e.keys));
        try ops.eval(logits);
    }
}

/// The products of a round of `rows` rows that kept blocks serve: four a layer, two in the first one, which is dense.
fn keptProducts(s: mlx.mlx_stream, rows: usize, layers: usize) usize {
    return if (launch.ready(s) and fast.small_wide.takes(rows)) 4 * layers - 2 else 0;
}

/// Compare against serial attention.
fn expectCrowd(b: *Bench, behind: c_int) !void {
    const layers = @as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).base.weights.layers.len;
    defer fast.attn.refuse_batch = false;
    var caches: [2][20]driver.Cache = undefined;
    for (&caches) |*cs| for (cs) |*c| {
        c.* = try reference.newCache();
    };
    defer for (&caches) |*cs| for (cs) |*c| c.deinit();
    var who: [20]usize = undefined;
    var counts: [20]u32 = undefined;
    for (&who, &counts, 0..) |*u, *n, i| {
        u.* = i;
        n.* = @intCast(1 + i % 7);
    }
    for (&caches) |*cs| for (cs, 0..) |*c, i| {
        var g = b.g.scope();
        defer g.deinit();
        try ops.eval(try b.prompt(&g, c, behind + @as(c_int, @intCast(i % 5))));
    };
    for ([_]struct { u32, []const u32 }{ .{ 1, &.{} }, .{ 7, &counts }, .{ 5, &.{} } }) |round| {
        var g = b.g.scope();
        defer g.deinit();
        var said: [2]A = undefined;
        for (&said, &caches, [_]bool{ false, true }) |*x, *cs, second| {
            fast.attn.refuse_batch = !second;
            const made = fast.small_wide.ran;
            x.* = try b.together(&g, cs, &who, round[0], round[1]);
            // The rows are 20, 77 and 100.
            const rows: usize = @intCast(ops.shape(x.*)[0]);
            try testing.expectEqual(keptProducts(b.g.s, rows, layers), fast.small_wide.ran - made);
            try ops.eval(x.*);
        }
        errdefer std.debug.print("\nerror: FORMS: rounds of {d} rows\n", .{round[0]});
        if (!try sameWords(&g, said[0], said[1])) return error.OtherLogits;
    }
}

test "hy41_tp forms: a round of 20 users, whose attention is two calls, has the words of the calls one behind the other" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true }, null, null);
    defer b.close();
    try expectCrowd(&b, 9);
}

/// Rounds of 20 users, 20, 77 and 100 rows, by two arms of one load, each time from the same caches, and beside the same numbers in F32. Two roundings
/// lie as far apart as either lies from F32: some hundredths of the logits, for now and then another of the 512 experts is picked. So the arms are not
/// held to each other: what counts is which one is further from F32.
const Beside = struct {
    const crowd = 20;
    const counts = blk: {
        var c: [crowd]u32 = undefined;
        for (&c, 0..) |*n, i| n.* = 1 + i % 7;
        break :blk c;
    };
    /// What the second arm has and the first has not: the kept blocks of the small matrices, the kept key rows, or nothing.
    const What = enum { small, keys, nothing };

    /// The release's types, and F32.
    b: [2]Bench,
    caches: [3][crowd]driver.Cache,

    fn open(x: *Beside, s: mlx.mlx_stream, format: fixture.Format, keys: bool) !void {
        var f = format;
        f.rounded = true;
        try x.b[1].openOn(s, f, null, null);
        errdefer x.b[1].close();
        f.released = true;
        fast.keys.asked = keys;
        defer fast.keys.asked = false;
        try x.b[0].openOn(s, f, null, null);
    }

    fn close(x: *Beside) void {
        for (&x.b) |*b| b.close();
    }

    fn model(x: *Beside) *plugin.Model {
        return @ptrCast(@alignCast(x.b[0].t.model));
    }

    /// The planted fault: the first two indexed layers have each other's numbers.
    fn exchange(x: *Beside, what: What) void {
        const layers = @constCast(x.model().base.weights.layers);
        const a = &layers[0].attention;
        const c = for (layers[1..]) |*l| {
            if (l.attention.index != null) break &l.attention;
        } else unreachable;
        switch (what) {
            .small => std.mem.swap(?A, &a.q_a.wide, &c.q_a.wide),
            .keys => std.mem.swap(?A, &a.keys, &c.keys),
            .nothing => std.mem.swap(Matrix, &a.q_a, &c.q_a),
        }
    }

    /// The distance of `x` from `y` over `y`'s size.
    fn far(x: []const f32, y: []const f32) f64 {
        var d: f64 = 0;
        var s: f64 = 0;
        for (x, y) |a, b| {
            d += (@as(f64, a) - b) * (@as(f64, a) - b);
            s += @as(f64, b) * b;
        }
        return @sqrt(d / s);
    }

    /// How much further from F32 the second arm's logits are than the first's: the mean logarithm over the 197 rows. `fault`: with `exchange`.
    fn further(x: *Beside, what: What, fault: bool) !f64 {
        const s = x.b[0].g.s;
        const layers = x.model().base.weights.layers.len;
        defer fast.small_wide.refuse = false;
        defer fast.keys.on = false;
        for (&x.caches) |*cs| for (cs) |*c| {
            c.* = try reference.newCache();
        };
        defer for (&x.caches) |*cs| for (cs) |*c| c.deinit();
        for (&x.caches, 0..) |*cs, arm| for (cs, 0..) |*c, i| {
            var g = x.b[arm / 2].g.scope();
            defer g.deinit();
            try ops.eval(try x.b[arm / 2].prompt(&g, c, @intCast(9 + i % 5)));
        };
        var who: [crowd]usize = undefined;
        for (&who, 0..) |*u, i| u.* = i;
        var sum: f64 = 0;
        var count: f64 = 0;
        for ([_]struct { u32, []const u32 }{ .{ 1, &.{} }, .{ 7, &counts }, .{ 5, &.{} } }) |round| {
            var g = x.b[0].g.scope();
            defer g.deinit();
            for (x.caches[1..], [_]?ops.Dtype{ null, .float32 }) |*cs, dt| for (cs, &x.caches[0]) |*to, *from| try reference.copyRows(&g, to, from, layers, dt);
            var said: [3][]const f32 = undefined;
            var words: usize = undefined;
            for (&said, &x.caches, 0..) |*o, *cs, arm| {
                if (fault and arm == 1) x.exchange(what);
                defer if (fault and arm == 1) x.exchange(what);
                fast.small_wide.refuse = what == .small and arm == 0;
                fast.keys.on = what == .keys and arm == 1;
                const made = fast.small_wide.ran;
                const keyed = fast.keys.ran;
                const y = try g.contiguous(try g.astype(try x.b[arm / 2].together(&g, cs, &who, round[0], round[1]), .float32));
                try ops.eval(y);
                words = @intCast(ops.shape(y)[1]);
                o.* = mlx.mlx_array_data_float32(y).?[0..mlx.mlx_array_size(y)];
                // Every kernel declines F32.
                try testing.expectEqual(if (arm == 2 or fast.small_wide.refuse) 0 else keptProducts(s, o.len / words, layers), fast.small_wide.ran - made);
                // Twenty users are two calls of the attention.
                try testing.expectEqual(if (fast.keys.on) 2 * layers else 0, fast.keys.ran - keyed);
            }
            const rows = said[2].len / words;
            var here: f64 = 0;
            for (0..rows) |r| {
                const row = said[2][r * words ..][0..words];
                here += @log(far(said[1][r * words ..][0..words], row) / far(said[0][r * words ..][0..words], row));
            }
            std.debug.print("[beside] {t}{s}, {d} rows: from F32 {e:.3} without, {e:.3} with, apart {e:.3}; a row's ratio {d:.3}\n", .{
                what, if (fault) " exchanged" else "", rows, far(said[0], said[2]), far(said[1], said[2]), far(said[1], said[0]), @exp(here / @as(f64, @floatFromInt(rows))),
            });
            sum += here;
            count += @floatFromInt(rows);
        }
        return sum / count;
    }

    fn check(what: What) !void {
        try @import("fast/testkit.zig").needNax();
        var x: Beside = undefined;
        try x.open(@import("fast/testkit.zig").stream(), .{ .bits = 4, .wide = true, .many = true, .own = true }, what == .keys);
        defer x.close();
        const got = try x.further(what, false);
        const wrong = try x.further(what, true);
        errdefer std.debug.print("\nerror: BESIDE: {t}: {d:.3} times as far from F32, with two layers' numbers exchanged {d:.3}\n", .{ what, @exp(got), @exp(wrong) });
        try testing.expect(got <= @log(1.15));
        try testing.expect(wrong > @log(2.0));
    }
};

test "hy41_tp forms: two equal arms of a round are equally far from F32, and one that reads another layer's matrix is further" {
    var x: Beside = undefined;
    try x.open(mlx.mlx_default_cpu_stream_new(), .{ .bits = 4 }, false);
    defer x.close();
    try testing.expectEqual(0, try x.further(.nothing, false));
    try testing.expect(try x.further(.nothing, true) > @log(2.0));
}

test "hy41_tp gpu small_wide: rounds of 77 and 100 rows read each layer's own kept blocks, one of 20 rows none, and are no further from F32" {
    try Beside.check(.small);
}

test "hy41_tp gpu key rows: rounds of 20, 77 and 100 rows read each layer's own kept rows, and are no further from F32" {
    try Beside.check(.keys);
}

test "hy41_tp gpu forms: a round of 20 users on the GPU too, with the release's widths, below and past 2,048 tokens" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    for ([_]c_int{ 9, 2100 }) |behind| try expectCrowd(&b, behind);
}

test "hy41_tp gpu forms: on the GPU too, with the release's widths: a router of another number of experts is left to the launches apart" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    try expectForms(&b, true, 0);
}

test "hy41_tp gpu forms: with the release's 512 experts router, pick and weights of all rows are one launch in every sparse layer" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true, .many = true }, null, null);
    defer b.close();
    try expectForms(&b, true, 0);
}

test "hy41_tp forms: the pack of 512 experts, without a GPU" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true, .many = true }, null, null);
    defer b.close();
    try testing.expect(packOf(&b).routed);
    try expectForms(&b, false, 0);
}

test "hy41_tp gpu forms: on the GPU too, with the release's widths: all together, below and past 2,048 tokens" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    for ([_]u32{ 0, 2100 }) |behind| try expectForms(&b, true, behind);
}

test "hy41_tp gpu forms: over a link the streams' launches of a few rows wait for each sum themselves and the words are the same, on either rank" {
    if (!@import("fast/launch.zig").rings) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    try @import("fast/ring_test.zig").needFastFences();
    if (fast.waits.counts() == null) return error.MlxWithoutThePatch;
    for (0..2) |rank| {
        var b: Bench = undefined;
        const link = linked(@intCast(rank));
        try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, &link, null);
        defer b.close();
        try expectForms(&b, true, 0);
    }
}

test "hy41_tp forms: at the release's widths, without a GPU: the counts of every fourth layer" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    try expectForms(&b, false, 0);
}

test "hy41_tp forms: at the release's widths, without a GPU: the sums a pair's rank leaves to their readers" {
    defer fast.waits.forced = null;
    fast.waits.forced = true;
    var b: Bench = undefined;
    const link = linked(1);
    try b.open(.{ .bits = 4, .released = true, .wide = true }, &link, null);
    defer b.close();
    try expectForms(&b, false, 0);
}
