//! The pair in one process: both ranks' models over the tiny fixture pack, their collectives met without a wire.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const digest = @import("draft_test.zig").digest;
const testing = std.testing;

const A = mlx.mlx_array;

/// Two ranks on one thread: a collective meets the other rank's part from its latest run of the same program, and each
/// pass reruns both ranks' whole program until no part changes (a part depends only on those before it, so a pass fixes
/// at least one more). A part not there yet stands as zeros. Sums add in rank order on both ranks.
const Group = struct {
    var rank: usize = 0;
    var parts: [2]std.ArrayList(A) = @splat(.empty);
    var prev: [2]std.ArrayList(A) = @splat(.empty);

    fn ops(r: u32) abi.DistOps {
        return .{ .rank = r, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn begin(r: usize) void {
        rank = r;
        clear(&prev[r]);
        std.mem.swap(std.ArrayList(A), &prev[r], &parts[r]);
    }

    fn leave() void {
        for (&parts, &prev) |*a, *b| for ([_]*std.ArrayList(A){ a, b }) |l| {
            clear(l);
            l.deinit(testing.allocator);
            l.* = .empty;
        };
    }

    fn clear(l: *std.ArrayList(A)) void {
        for (l.items) |a| _ = mlx.mlx_array_free(a);
        l.clearRetainingCapacity();
    }

    /// Both ranks' parts of this collective, this rank's kept for the other's next run.
    fn meet(x: A) ![2]A {
        try mlx.check(mlx.mlx_array_eval(x));
        var kept = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&kept, x));
        try parts[rank].append(testing.allocator, kept);
        const k = parts[rank].items.len - 1;
        const there = parts[1 - rank].items;
        var both = [2]A{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        try mlx.check(mlx.mlx_array_set(&both[rank], x));
        const other = &both[1 - rank];
        if (k < there.len and mlx.mlx_array_dtype(there[k]) == mlx.mlx_array_dtype(x) and std.mem.eql(c_int, mlx.getShape(there[k]), mlx.getShape(x)))
            try mlx.check(mlx.mlx_array_set(other, there[k]))
        else {
            const sh = mlx.getShape(x);
            try mlx.check(mlx.mlx_zeros(other, sh.ptr, sh.len, mlx.mlx_array_dtype(x), mlx.gpuStream()));
        }
        return both;
    }

    fn combine(x: A, comptime gathers: bool) !A {
        const both = try meet(x);
        defer for (both) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        if (gathers) {
            const vec = mlx.mlx_vector_array_new_data(&both, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, mlx.gpuStream()));
        } else try mlx.check(mlx.mlx_add(&o, both[0], both[1], mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        out.* = .{ .ctx = (combine(.{ .ctx = x.ctx }, false) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }

    fn gather(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        out.* = .{ .ctx = (combine(.{ .ctx = x.ctx }, true) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }

    fn settled() !bool {
        for (parts, prev) |now, was| {
            if (now.items.len != was.items.len) return false;
            for (now.items, was.items) |a, b| if (!try same(a, b)) return false;
        }
        return true;
    }
};

fn same(a: A, b: A) !bool {
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b) or !std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    for ([_]A{ a, b }) |x| try mlx.check(mlx.mlx_array_eval(x));
    const n = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    return std.mem.eql(u8, (mlx.mlx_array_data_uint8(a) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint8(b) orelse return error.NoData)[0..n]);
}

/// Both ranks' models over one pack.
fn Pair(comptime P: type) type {
    return struct {
        const Self = @This();
        arena: std.heap.ArenaAllocator,
        td: testing.TmpDir,
        parsed: abi.Parsed = .{},
        ranks: [2]*P.Model = undefined,

        fn open(self: *Self, comptime pack: anytype, with_drafter: bool) !void {
            self.* = .{ .arena = .init(testing.allocator), .td = testing.tmpDir(.{}) };
            errdefer self.arena.deinit();
            errdefer self.td.cleanup();
            const files: []const kit.sdk.fixture.File = try pack(self.arena.allocator(), 7);
            for (files) |f| if (std.fs.path.dirname(f.name)) |sub| try self.td.dir.createDirPath(testing.io, sub);
            for (files) |f| try self.td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
            var path: [std.fs.max_path_bytes]u8 = undefined;
            const dir = path[0..try self.td.dir.realPath(testing.io, &path)];
            const mem: kit.sdk.fixture.MemDir = .{ .files = files };
            const pd = mem.packDir();
            try testing.expect(P.config.parse(&pd, .of(files[0].bytes), .{}, null, false, &self.parsed).isOk());
            errdefer P.config.freeParsed(&self.parsed);
            self.parsed.spec.native_stages = if (with_drafter) P.config.of(&self.parsed).dsparkStages() else 0;
            var made: usize = 0;
            errdefer for (self.ranks[0..made]) |m| P.unload(m);
            for (&self.ranks, 0..) |*m, r| {
                P.dist.* = Group.ops(@intCast(r));
                const ctx: abi.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &self.parsed };
                m.* = try P.load(&ctx, mlx.gpuStream(), @intCast(r));
                m.*.mdl.span = 32;
                made += 1;
            }
        }

        fn close(self: *Self) void {
            for (self.ranks) |m| P.unload(m);
            Group.leave();
            P.config.freeParsed(&self.parsed);
            self.td.cleanup();
            self.arena.deinit();
        }

        /// Runs `program` (`run(rank, model)`) on both ranks until no collective's part changes.
        fn settle(self: *Self, program: anytype) !void {
            var passes: usize = 2;
            var pass: usize = 0;
            while (pass < passes) : (pass += 1) {
                for (self.ranks, 0..) |m, r| {
                    Group.begin(r);
                    try program.run(r, m);
                }
                if (pass > 0 and try Group.settled()) break;
                passes = @max(passes, Group.parts[0].items.len + 2);
            }
            try testing.expect(try Group.settled());
            try testing.expectEqual(Group.parts[0].items.len, Group.parts[1].items.len);
        }
    };
}

/// Both ranks must agree byte for byte. Across batch shapes a different pick must
/// trail the solo winner by less than 0.05 nats on the same prefix.
pub fn run(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, false);
    defer pair.close();
    try checkWidths(P, &pair);
    var prompt: [97]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
    // A prompt of three narrow spans (so its wide layers split their rows) and two steps after it; a second request alone;
    // then that request again in a third slot, its steps batched with the first's, in either order.
    var logits: [2][9]A = @splat(@splat(.{ .ctx = null }));
    defer for (logits) |row| for (row) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    const Program = struct {
        prompt: []const u32,
        logits: *[2][9]A,

        fn run(p: @This(), r: usize, m: *P.Model) !void {
            for (&p.logits[r], 0..) |*o, step| {
                if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
                const n: u32 = @intCast(p.prompt.len);
                o.* = try switch (step) {
                    0 => P.forward(m, 1, p.prompt, 0, .last_row, null),
                    1, 2 => P.forward(m, 1, &.{@intCast(step)}, n + step - 1, .last_row, null),
                    3, 6 => P.forward(m, @intCast(step), p.prompt[2..7], 0, .last_row, null),
                    4, 5 => P.forward(m, 3, &.{@intCast(step)}, 5 + step - 4, .last_row, null),
                    7 => P.together(m, &.{ 6, 1 }, &.{ 4, 3 }, .last_row),
                    else => P.together(m, &.{ 1, 6 }, &.{ 4, 5 }, .last_row),
                };
                try mlx.check(mlx.mlx_array_eval(o.*));
            }
        }
    };
    try pair.settle(Program{ .prompt = &prompt, .logits = &logits });
    for (logits[0], logits[1]) |a, b| try testing.expect(try same(a, b));
    for ([_]usize{ 4, 5 }, [_]usize{ 7, 8 }, [_]usize{ 0, 1 }) |alone, batched, at| {
        const width: usize = @intCast(mlx.getShape(logits[0][alone])[1]);
        const mine = mlx.mlx_array_data_float32(logits[0][alone]).?[0..width];
        const rows = mlx.mlx_array_data_float32(logits[0][batched]).?;
        try @import("batch_test.zig").expectRounding(mine, rows[at * width ..][0..width]);
    }
}

/// Settle each width separately so replay only has to converge over one step's collectives.
fn checkWidths(comptime P: type, pair: *Pair(P)) !void {
    const Program = struct {
        n: usize,
        logits: [2]A = @splat(.{ .ctx = null }),

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            var slots: [16]u32 = undefined;
            var ids: [16]u32 = undefined;
            for (0..p.n) |i| {
                slots[i] = @intCast(100 + i);
                ids[i] = @intCast(i * 13 + 3);
                _ = try P.start(m, slots[i]);
            }
            defer for (slots[0..p.n]) |slot| P.table.release_slot.?(m, slot);
            const y = try P.together(m, slots[0..p.n], ids[0..p.n], .last_row);
            if (p.logits[r].ctx != null) _ = mlx.mlx_array_free(p.logits[r]);
            p.logits[r] = y;
        }
    };
    for (2..17) |n| {
        var p: Program = .{ .n = n };
        defer for (p.logits) |y| {
            if (y.ctx != null) _ = mlx.mlx_array_free(y);
        };
        try pair.settle(&p);
        try testing.expectEqual(@as(c_int, @intCast(n)), mlx.getShape(p.logits[0])[0]);
        try testing.expect(try same(p.logits[0], p.logits[1]));
    }
}

/// One request by plain steps and then by draft rounds, on both ranks: the drafter's own blocks and a copy of the host's that
/// goes wrong. Every rank ends every round on the same tokens, and they are the plain steps'.
pub fn drafts(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const Program = struct {
        const steps = 9;
        prompt: [97]u32,
        plain: [2][steps]u32 = undefined,
        /// The plain request's state with its first t tokens committed, and the drafting one's after each round.
        states: [2][steps]u64 = undefined,
        left: [2][3]u64 = undefined,
        rounds: [2][3]abi.Round = undefined,

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            const n: u32 = p.prompt.len;
            const mine = &p.plain[r];
            mine[0] = try pick(try P.forward(m, 1, &p.prompt, 0, .last_row, null));
            p.states[r][0] = try digest(m.mdl, m.slots.get(1).?);
            for (1..steps) |t| {
                mine[t] = try pick(try P.forward(m, 1, mine[t - 1 ..][0..1], n + t - 1, .last_row, null));
                p.states[r][t] = try digest(m.mdl, m.slots.get(1).?);
            }
            var t1 = try pick(try P.forward(m, 2, &p.prompt, 0, .last_row, null));
            var pos = n;
            for (&p.rounds[r], 0..) |*o, k| {
                // Tokens of the plain steps where there are any, then one that is not.
                const t = pos - n;
                const copy: []const u32 = if (k == 1 and t + 2 < steps) &.{ mine[t + 1], (mine[t + 2] + 1) % 256 } else &.{};
                const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{t1}), .slots = .of(&.{2}), .positions = .of(&.{pos}), .accept_cap = 3, .draft_ids = .of(copy) };
                var out: abi.ForwardOut = .{};
                const v = P.drafter.step(m, &f, &out);
                if (!v.isOk()) {
                    std.debug.print("rank {d}: {s}\n", .{ r, v.why.slice() });
                    return error.Round;
                }
                o.* = out.round;
                p.left[r][k] = try digest(m.mdl, m.slots.get(2).?);
                t1 = o.next_token;
                pos = @intCast(o.position);
            }
        }

        fn pick(logits: A) !u32 {
            defer _ = mlx.mlx_array_free(logits);
            var id = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(id);
            try mlx.check(mlx.mlx_argmax_axis(&id, logits, -1, false, mlx.gpuStream()));
            try mlx.check(mlx.mlx_array_eval(id));
            return (mlx.mlx_array_data_uint32(id) orelse return error.NoData)[0];
        }
    };
    var p: Program = .{ .prompt = undefined };
    for (&p.prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
    try pair.settle(&p);
    try testing.expectEqualSlices(u32, &p.plain[0], &p.plain[1]);
    var t: usize = 0;
    for (p.rounds[0], p.rounds[1], 0..) |a, b, k| {
        try testing.expectEqual(a, b);
        for (a.tokens[0..a.n]) |id| {
            if (t < p.plain[0].len) try testing.expectEqual(p.plain[0][t], id);
            t += 1;
        }
        if (t < p.plain[0].len) for (p.states, p.left) |plain, left| try testing.expectEqual(plain[t], left[k]);
        std.debug.print("PAIR DRAFTS {d} of {d} kept\n", .{ a.accepted, a.rows - 1 });
    }
}
