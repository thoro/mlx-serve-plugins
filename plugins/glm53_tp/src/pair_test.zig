//! The pair in one process: both ranks' models over the tiny pack, each on its own stack, meeting at every collective
//! without a wire. One rank of one runs the same load and the same forward over the whole pack: the reference.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const driver = kit.bases.trunk;
const root = @import("../plugin.zig");
const fixture = @import("fixture.zig");
const plan = @import("fp8/plan.zig");
const logitsOf = @import("rank.zig").logits;
const testing = std.testing;
const fiber = std.Io.fiber;

const A = mlx.mlx_array;

fn skipsHere() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu();
}

/// One rank's model and cache, driven as the host drives a slot.
const Rank = struct {
    trunk: driver.Trunk,
    cache: driver.Cache,

    fn open(dir: []const u8, pd: *const abi.PackDir, d: abi.DistOps, s: mlx.mlx_stream) !Rank {
        var t: driver.Trunk = .{ .table = &root.table, .s = s, .kv_step = false };
        try testing.expect(root.table.parse(pd, .of(fixture.config_json), .{}, null, false, &t.parsed).isOk());
        errdefer t.close(false);
        t.model = try root.loadModel(&.{ .model_dir = .of(dir), .dir = pd, .parsed = &t.parsed }, s, d);
        errdefer t.table.unload(t.model);
        return .{ .trunk = t, .cache = try .init(testing.allocator, 4) };
    }

    fn close(r: *Rank) void {
        r.cache.deinit();
        r.trunk.close(true);
    }

    /// An empty cache, for the next prompt.
    fn clear(r: *Rank) !void {
        r.cache.deinit();
        r.cache = try .init(testing.allocator, 4);
    }

    /// The logits `[1, rows, V]` of `ids` after what the cache holds, evaluated.
    fn step(r: *Rank, ids: A) !A {
        const y = try r.trunk.forward(&r.cache, ids, .{ .hidden = false });
        try mlx.check(mlx.mlx_array_eval(y));
        return y;
    }
};

/// The group of one: every collective is its own part.
const alone: abi.DistOps = .{ .all_sum = &itself, .all_gather = &itself };

fn itself(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
    var y = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&y, .{ .ctx = x.ctx });
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

/// Two ranks on one thread. Rank 0 hands in its part and yields; rank 1 runs up to the same collective, joins the two
/// and yields back, so each forward runs once and in the order the wire would force.
const Pair = struct {
    ranks: [2]Rank = undefined,
    stack: []align(16) u8,
    contexts: [2]fiber.Context = undefined,
    at: usize = 0,
    part: ?A = null,
    gathers: bool = false,
    joined: A = .{},
    ids: A = .{},
    second: anyerror!A = error.NotRun,
    done: bool = false,

    var current: *Pair = undefined;

    fn ops(p: *Pair, rank: u32) abi.DistOps {
        return .{ .ctx = p, .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        return meet(ctx, x, out, false);
    }

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        return meet(ctx, x, out, true);
    }

    fn meet(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array, gathers: bool) abi.Verdict {
        const p: *Pair = @ptrCast(@alignCast(ctx.?));
        const y = p.arrive(.{ .ctx = x.ctx }, gathers) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn arrive(p: *Pair, x: A, gathers: bool) !A {
        try mlx.check(mlx.mlx_array_eval(x));
        if (p.at == 0) {
            p.part = x;
            p.gathers = gathers;
            p.yield();
            if (p.done or p.part != null) return error.RanksOutOfStep;
            return p.joined;
        }
        const other = p.part orelse return error.RanksOutOfStep;
        if (gathers != p.gathers or !std.mem.eql(c_int, mlx.getShape(other), mlx.getShape(x)) or mlx.mlx_array_dtype(other) != mlx.mlx_array_dtype(x)) return error.RanksOutOfStep;
        const s = p.ranks[1].trunk.s;
        var y = mlx.mlx_array_new();
        if (gathers) {
            const both = mlx.mlx_vector_array_new_data(&[_]A{ other, x }, 2);
            defer _ = mlx.mlx_vector_array_free(both);
            try mlx.check(mlx.mlx_concatenate_axis(&y, both, 0, s));
        } else try mlx.check(mlx.mlx_add(&y, other, x, s));
        try mlx.check(mlx.mlx_array_eval(y));
        p.joined = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&p.joined, y);
        p.part = null;
        p.yield();
        return y;
    }

    fn yield(p: *Pair) void {
        const from = p.at;
        p.at ^= 1;
        _ = fiber.contextSwitch(&.{ .old = &p.contexts[from], .new = &p.contexts[p.at] });
    }

    fn secondRank() callconv(.c) noreturn {
        const p = current;
        p.second = p.ranks[1].step(p.ids);
        p.done = true;
        p.yield();
        unreachable;
    }

    /// Both ranks' logits of one call; they must be the same words.
    fn step(p: *Pair, ids: A) !A {
        current = p;
        p.ids = ids;
        p.done = false;
        p.part = null;
        const top = @intFromPtr(p.stack.ptr) + p.stack.len;
        p.contexts[1] = switch (@import("builtin").cpu.arch) {
            .aarch64 => .{ .sp = top, .fp = 0, .pc = @intFromPtr(&secondRank) },
            .x86_64 => .{ .rsp = top - 8, .rbp = 0, .rip = @intFromPtr(&secondRank) },
            else => return error.SkipZigTest,
        };
        const first = p.ranks[0].step(ids);
        if (!p.done) p.yield();
        const b = p.second catch |e| {
            if (first) |a| _ = mlx.mlx_array_free(a) else |_| {}
            return e;
        };
        defer _ = mlx.mlx_array_free(b);
        const a = try first;
        errdefer _ = mlx.mlx_array_free(a);
        try testing.expect(p.done);
        try testing.expectEqualSlices(u16, try words(a), try words(b));
        return a;
    }
};

fn words(a: A) ![]const u16 {
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(a));
    return (mlx.mlx_array_data_bfloat16(a) orelse return error.NoData)[0..mlx.mlx_array_size(a)];
}

/// `rows` ids from `from` on.
fn idsOf(buf: []i32, from: usize) A {
    for (buf, from..) |*v, i| v.* = @intCast((i * 37 + i / 7 + 11) % fixture.vocab);
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, @intCast(buf.len) }, 2, .int32);
}

/// |got - want| / |want| over the logits of the calls added to it, and of their worst row.
const Distance = struct {
    off: f64 = 0,
    size: f64 = 0,
    row: f64 = 0,

    fn add(d: *Distance, got: []const u16, want: []const u16) void {
        var at: usize = 0;
        while (at < want.len) : (at += fixture.vocab) {
            var off: f64 = 0;
            var size: f64 = 0;
            for (got[at..][0..fixture.vocab], want[at..][0..fixture.vocab]) |x, y| {
                const v: f64 = plan.bf16ToF32(y);
                const e = plan.bf16ToF32(x) - v;
                off += e * e;
                size += v * v;
            }
            d.row = @max(d.row, off / size);
            d.off += off;
            d.size += size;
        }
    }

    /// Both within their bounds; false on a NaN.
    fn near(d: Distance) bool {
        return @sqrt(d.off / d.size) <= call_bound and @sqrt(d.row) <= row_bound;
    }
};

/// How far a split forward may lie from the whole one. The kernel contract bounds one projection's sum
/// (`src/fp8/split_test.zig` holds a split one to it) and says nothing past the next norm or the next E4M3 rounding of
/// the activations, so these are the fixture's own. One tensor's halves read for the wrong ranks move a call further
/// than the first; a row lost or out of place is wrong by about its own size.
const call_bound = 1.0 / 16.0;
const row_bound = 1.0 / 4.0;

/// The whole model on one rank and the pair, over the tiny pack.
const Setup = struct {
    arena: std.heap.ArenaAllocator,
    s: mlx.mlx_stream,
    whole: Rank,
    pair: Pair,

    fn open(t: *Setup) !void {
        t.arena = .init(testing.allocator);
        errdefer t.arena.deinit();
        const a = t.arena.allocator();
        const files = try fixture.files(a);
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path[0..try td.dir.realPath(testing.io, &path)];
        const mem: kit.sdk.fixture.MemDir = .{ .files = files };
        const pd = mem.packDir();
        t.s = mlx.gpuStream();
        errdefer _ = mlx.mlx_stream_free(t.s);
        t.whole = try Rank.open(dir, &pd, alone, t.s);
        errdefer t.whole.close();
        t.pair = .{ .stack = try a.alignedAlloc(u8, .@"16", 16 << 20) };
        t.pair.ranks[0] = try Rank.open(dir, &pd, t.pair.ops(0), t.s);
        errdefer t.pair.ranks[0].close();
        t.pair.ranks[1] = try Rank.open(dir, &pd, t.pair.ops(1), t.s);
    }

    fn close(t: *Setup) void {
        for (&t.pair.ranks) |*r| r.close();
        t.whole.close();
        _ = mlx.mlx_stream_free(t.s);
        t.arena.deinit();
    }
};

test "glm53_tp: both ranks of a pair end prompts of 1 to 9000 rows on the same logits, near the whole model's" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const buf = try t.arena.allocator().alloc(i32, 9000);
    var single: Distance = .{};
    // Narrow, one span, two spans of unlike widths, and more than one launch takes.
    for ([_]usize{ 1, 16, 17, 35, 2048, 2049, 9000 }) |rows| {
        for ([_]*Rank{ &t.whole, &pair.ranks[0], &pair.ranks[1] }) |r| try r.clear();
        // The prompt, then two tokens on the state it left.
        for ([_]usize{ rows, 1, 1 }, [_]usize{ 0, rows, rows + 1 }) |n, from| {
            const ids = idsOf(buf[0..n], from);
            defer _ = mlx.mlx_array_free(ids);
            const want = try t.whole.step(ids);
            defer _ = mlx.mlx_array_free(want);
            const got = try pair.step(ids);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(n), fixture.vocab }, mlx.getShape(got));
            // One row says little alone: the one-row calls are judged together.
            var prompt: Distance = .{};
            const d = if (n == 1) &single else &prompt;
            d.add(try words(got), try words(want));
            if (n > 1) try testing.expect(prompt.near());
        }
    }
    try testing.expect(single.near());
}

test "glm53_tp: a call asked for its last row's logits alone gives the words that row has among all" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const m: *const root.Model = @ptrCast(@alignCast(t.whole.trunk.model));
    var buf: [500]i32 = undefined;
    for ([_]usize{ 1, 31, 32, 33, 500 }) |rows| {
        try t.whole.clear();
        const ids = idsOf(buf[0..rows], 0);
        defer _ = mlx.mlx_array_free(ids);
        const h = try t.whole.trunk.forward(&t.whole.cache, ids, .{});
        defer _ = mlx.mlx_array_free(h);
        var got: [2]A = undefined;
        for (&got, [_]bool{ false, true }) |*x, last| {
            x.* = try logitsOf(&m.rank, h, last);
            try mlx.check(mlx.mlx_array_eval(x.*));
        }
        defer for (got) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const all = try words(got[0]);
        try testing.expectEqualSlices(u16, all[all.len - fixture.vocab ..], try words(got[1]));
    }
}

test "glm53_tp: a turn that resumes a kept prompt on both ranks answers with the words of one read in full" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const buf = try t.arena.allocator().alloc(i32, 2100);
    const read = struct {
        fn of(p: *Pair, space: []i32, n: usize, from: usize) !A {
            const ids = idsOf(space[0..n], from);
            defer _ = mlx.mlx_array_free(ids);
            return p.step(ids);
        }
    }.of;
    // Each stops inside a pool of the sparse attention's index, before and after the layer turns sparse.
    for ([_]usize{ 21, 2069 }) |kept| for ([_]usize{ 1, 7, 40 }) |rest| {
        // The first turn, held as the host holds it: the recurrent states where the kept rows end, the KV rows once the
        // turn is over and longer.
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try read(pair, buf, kept, 0));
        var held: [2]driver.Cache.Snapshot = undefined;
        for (&held, &pair.ranks) |*h, *r| h.* = try r.cache.snapshot();
        defer for (&held) |*h| h.deinit();
        for ([_]usize{ 31, 1, 1 }, [_]usize{ kept, kept + 31, kept + 32 }) |n, from| _ = mlx.mlx_array_free(try read(pair, buf, n, from));
        for (&held, &pair.ranks) |*h, *r| {
            h.kv.deinit();
            h.kv = try r.cache.kv.snapshot();
        }
        // The next turn goes on from there with other tokens.
        const other = 5000;
        for (&held, &pair.ranks) |*h, *r| {
            try r.clear();
            try r.cache.restore(h);
            try r.cache.kv.truncate(kept, t.s);
        }
        const got = try read(pair, buf, rest, other);
        defer _ = mlx.mlx_array_free(got);
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try read(pair, buf, kept, 0));
        const want = try read(pair, buf, rest, other);
        defer _ = mlx.mlx_array_free(want);
        try testing.expectEqualSlices(u16, try words(want), try words(got));
    };
}
