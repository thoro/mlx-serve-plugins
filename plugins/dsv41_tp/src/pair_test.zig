//! The pair in one process: both ranks' models over the tiny fixture pack, their collectives met without a wire.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const digest = @import("draft_test.zig").digest;
const testing = std.testing;

const A = mlx.mlx_array;

/// Two ranks on one thread: a collective meets the other rank's part from its latest run of the same program, and each
/// pass reruns both ranks' whole program until no part changes (a part depends only on those before it, so a pass fixes
/// at least one more). A part not there yet stands as zeros, or as this rank's own with `echo`, which the ranks' check of
/// a prompt takes. Sums add in rank order on both ranks.
const Group = struct {
    var rank: usize = 0;
    var echo: bool = false;
    var cpu: ?mlx.mlx_stream = null;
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
        else if (echo or mlx.mlx_array_dtype(x) == .int32)
            // The words two ranks compare (`checkRanksAgree`) before the other one ran: zeros would be another prompt.
            try mlx.check(mlx.mlx_array_set(other, x))
        else {
            const sh = mlx.getShape(x);
            try mlx.check(mlx.mlx_zeros(other, sh.ptr, sh.len, mlx.mlx_array_dtype(x), cpu orelse mlx.gpuStream()));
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
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, cpu orelse mlx.gpuStream()));
        } else try mlx.check(mlx.mlx_add(&o, both[0], both[1], cpu orelse mlx.gpuStream()));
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
        left: [2][5]u64 = undefined,
        rounds: [2][5]abi.Round = undefined,
        /// Each close submits the next drafts. The third round's are the fourth's; a copied round has none after it.
        ahead: bool = false,

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            const n: u32 = p.prompt.len;
            m.ahead.clear();
            m.mdl.batch.draft_ahead = p.ahead;
            defer m.mdl.batch.draft_ahead = false;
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
                try testing.expectEqual(@as(usize, if (p.ahead and k != 1) 1 else 0), m.ahead.n);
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
    var early: Program = .{ .prompt = p.prompt, .ahead = true };
    try pair.settle(&early);
    try testing.expectEqualDeep(p.rounds, early.rounds);
    try testing.expectEqual(p.left, early.left);
}

/// A CPU pair with identity embeddings and trunk heads. The Markov head strongly prefers
/// (previous id + 1) % 8. This crosses the shard boundary in both directions. No Metal layers
/// run, but the draft head, collectives, batched verify, history and settle are the plugin's own.
pub fn cpuGroups(comptime P: type) !void {
    const nd = P.drafter;
    try testing.expect(nd.verify_group != null and nd.finish_group != null and nd.step_group != null);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    Group.cpu = s;
    defer Group.cpu = null;
    defer Group.leave();
    dsv41.clusterHooks().tp_gather = struct {
        fn gather(x: A) !A {
            return Group.combine(x, true);
        }
    }.gather;
    defer dsv41.clusterHooks().* = .{};

    var identity: [8][8]f32 = @splat(@splat(0));
    var markov = identity;
    var map: [8]u32 = undefined;
    for (0..8) |i| {
        identity[i][i] = 1;
        markov[(i + 1) % 8][i] = 8;
        map[i] = @intCast(i);
    }
    const embed = try sc.keep(mlx.mlx_array_new_data(&identity, &[_]c_int{ 8, 8 }, 2, .float32));
    const bias = try sc.keep(mlx.mlx_array_new_data(&markov, &[_]c_int{ 8, 8 }, 2, .float32));
    var models: [2]P.Model = undefined;
    var trunks: [2]dsv41.Dsv41Model = undefined;
    var pair: Pair(P) = undefined;
    for (&models, &trunks, &pair.ranks, 0..) |*m, *mdl, *rank, r| {
        const lo = 4 * r;
        mdl.s = s;
        mdl.cfg = .{ .vocab_size = 8, .hidden_size = 8, .dsv4_hc_mult = 4 };
        mdl.act = .float32;
        mdl.vocab = 8;
        mdl.tp = .{ .rank = @intCast(r), .size = 2 };
        mdl.n_layers = 0;
        mdl.span = dsv41.SPAN;
        mdl.ced_split = null;
        mdl.batch = .{};
        // Only rank zero waits. The same collectives must converge on both ranks.
        if (r == 0) mdl.batch.trace = .{};
        mdl.engrams = &.{};
        mdl.hash = .{ .n_layers = 0, .max_ngram = 2, .heads = 1, .pad = 0 };
        mdl.token_map = &map;
        mdl.embed = .{ .w = embed };
        mdl.norm = try sc.ones(&.{8}, .float32);
        mdl.head_part = .{ .lin = .{ .w = try sc.slice(embed, 0, lo, lo + 4) }, .lo = lo, .hi = lo + 4, .rows = 4, .size = 2 };
        mdl.dspark = .{
            .stages = &.{},
            .targets = &.{},
            .block = 3,
            .trained = 3,
            .heads = .{
                .main_proj = undefined,
                .main_norm = undefined,
                .norm = mdl.norm,
                .embed = embed,
                .head = try sc.slice(bias, 0, lo, lo + 4),
                // Different local confidences. Both ranks must learn from rank zero's.
                .conf = if (r == 0) try sc.zeros(&.{ 1, 16 }, .float32) else try sc.ones(&.{ 1, 16 }, .float32),
            },
        };
        m.* = .{ .cfg = mdl.cfg, .weights = undefined, .mdl = mdl, .s = s };
        rank.* = m;
    }
    defer for (&models) |*m| {
        while (m.slots.count() > 0) {
            var it = m.slots.keyIterator();
            P.table.release_slot.?(m, it.next().?.*);
        }
        m.slots.deinit(std.heap.c_allocator);
    };
    try testing.expectEqual(16, nd.group_width.?(&models[0]));

    const Program = struct {
        const slots = [_]u32{ 91, 4, 17 };
        const starts = [_]u32{ 5, 2, 9 };
        const tokens = [_]u32{ 2, 6, 5 };
        const accepted = [_]u32{ 1, 0, 2 };
        n: u32,
        verified: [2][3]abi.Round = undefined,
        picks: [2][3][4]u32 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            var fs: [3]abi.Forward = undefined;
            var outs: [3]abi.ForwardOut = @splat(.{});
            const n = p.n;
            for (fs[0..n], 0..) |*f, i| {
                const st = try P.start(m, slots[i]);
                st.n = starts[i];
                try st.hist.appendNTimes(st.gpa, 0, st.n);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = .of(tokens[i..][0..1]),
                    .slots = .of(slots[i..][0..1]),
                    .positions = .of(starts[i..][0..1]),
                    .accept_cap = if (i == 1) 2 else 3,
                    .settles_round = true,
                };
            }
            if (n == 3) {
                // Compact the two live drafter slots around a copy that ends at a stop id.
                fs[1].draft_ids = .of(&.{ 7, 3, 5 });
                fs[1].stop_ids = .of(&.{3});
            }
            const completed = if (m.mdl.batch.trace) |t| t.groups else 0;
            try testing.expect(nd.verify_group.?(m, &fs, &outs, n).isOk());
            defer freeLogits(outs[0..n]);
            for (outs[0..n], 0..) |o, i| {
                p.verified[rank][i] = o.round;
                const logits: A = .{ .ctx = o.logits.ctx };
                try testing.expectEqualSlices(c_int, &.{ @intCast(o.round.n), 8 }, mlx.getShape(logits));
                var picks = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(picks);
                try mlx.check(mlx.mlx_argmax_axis(&picks, logits, -1, false, m.s));
                try mlx.check(mlx.mlx_array_eval(picks));
                @memcpy(p.picks[rank][i][0..o.round.n], mlx.mlx_array_data_uint32(picks).?[0..o.round.n]);
            }
            // Three shared Markov gathers and exactly one trunk gather.
            try testing.expectEqual(4, Group.parts[rank].items.len);
            try testing.expectEqualSlices(c_int, &.{ 2, 3 }, mlx.getShape(Group.parts[rank].items[0]));
            try testing.expectEqualSlices(c_int, &.{ if (n == 2) 7 else 10, 4 }, mlx.getShape(Group.parts[rank].items[3]));
            try testing.expect(!nd.finish_group.?(m, &.{ 4, 91, 17 }, &accepted, &outs, n).isOk());
            try testing.expect(!nd.finish_group.?(m, &slots, &.{ 1, 4, 2 }, &outs, n).isOk());
            try testing.expect(m.slots.get(slots[0]).?.verify != null);
            if (m.mdl.batch.trace) |*t| try testing.expectEqual(completed, t.groups);
            try testing.expect(nd.finish_group.?(m, &slots, &accepted, &outs, n).isOk());
            if (rank == 0) {
                const t = &m.mdl.batch.trace.?;
                try testing.expectEqual(completed + 1, t.groups);
                try testing.expectEqual(n, t.round.states);
                try testing.expectEqual(if (n == 2) @as(usize, 7) else 10, t.round.rows);
                try testing.expectEqual(2, t.round.staged);
                try testing.expectEqual(3, t.round.block);
                try testing.expectEqual(if (n == 2) @as(usize, 1) else 3, t.round.accepted);
                try testing.expectEqual(completed % 2 == 0, t.round.waits);
            }
            for (outs[0..n], 0..) |o, i| {
                const st = m.slots.get(slots[i]).?;
                try testing.expect(st.verify == null);
                try testing.expectEqual(starts[i] + 1 + accepted[i], o.round.position);
                try testing.expectEqual(o.round.position, st.n);
                try testing.expectEqual(st.n, st.hist.items.len);
                try testing.expectEqualSlices(u32, o.round.tokens[0 .. 1 + accepted[i]], st.hist.items[starts[i]..]);
            }
            try testing.expect(!nd.finish_group.?(m, &slots, &accepted, &outs, n).isOk());
        }
    };
    for ([_]u32{ 2, 3 }) |n| {
        var p: Program = .{ .n = n };
        try pair.settle(&p);
        const want = [_][]const u32{ &.{ 2, 3, 4, 5 }, if (n == 2) &.{ 6, 7, 0 } else &.{ 6, 7 }, &.{ 5, 6, 7, 0 } };
        for (0..n) |i| {
            const a = p.verified[0][i];
            try testing.expectEqualDeep(a, p.verified[1][i]);
            try testing.expectEqualSlices(u32, want[i], a.tokens[0..a.n]);
            try testing.expectEqual(a.n, a.rows);
            for (p.picks) |rank| try testing.expectEqualSlices(u32, want[i], rank[i][0..a.n]);
            const slot = Program.slots[i];
            try testing.expectEqualDeep(models[0].slots.get(slot).?.calib, models[1].slots.get(slot).?.calib);
        }
    }
    const blocked = [_]bool{ true, true, true, false, true, true, true, true };
    const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_));
    try greedyGroups(P, &pair, mask);
    try groupEdges(P, &models[0], mask);
    try aheadRounds(P, &pair, mask);
    try sampledGroups(P, &pair, mask);
    try checkPrefixes(P, &pair);
    try checkPictures(P, &pair);
}

/// The trunk repeats the current token unless the mask forces 3. Check both shards, staggered
/// blocks and the exact positions each rank commits, with just two words per verified row.
fn greedyGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        n: u32,
        mask: abi.Array,
        rounds: [2][64]abi.Round = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            var slots: [64]u32 = undefined;
            var fs: [64]abi.Forward = undefined;
            var outs: [64]abi.ForwardOut = @splat(.{});
            // What DSV41TP_ROUND_ROWS=128 and DSV41TP_GROUP_SLOTS set.
            m.mdl.batch.group_slots = @max(16, p.n);
            m.mdl.batch.round_rows = if (p.n > 16) 128 else 64;
            defer m.mdl.batch.group_slots = 16;
            defer m.mdl.batch.round_rows = 64;
            for (fs[0..p.n], 0..) |*f, i| {
                slots[i] = @intCast(100 + i);
                const st = try P.start(m, slots[i]);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = if (i == 0) .of(&.{2}) else .of(&.{6}),
                    .slots = .of(slots[i..][0..1]),
                    .positions = .of(&.{1}),
                    .accept_cap = if (i == 2) 0 else 5,
                    .draft_ids = switch (i) {
                        0, 2 => .{},
                        1 => .of(&.{ 6, 6, 4, 6 }),
                        3 => .of(&.{ 3, 6, 3 }),
                        else => .of(&.{ 6, 6, 6, 6, 6, 6 }),
                    },
                    .stop_ids = if (i == 1) .of(&.{4}) else .{},
                    .suppress_mask = p.mask,
                    .settles_round = true,
                };
            }
            const completed = if (m.mdl.batch.trace) |t| t.groups else 0;
            try testing.expectEqual(@max(16, p.n), P.drafter.group_width.?(m));
            try testing.expect(P.drafter.step_group.?(m, &fs, &outs, p.n).isOk());
            try testing.expectEqual(0, m.n_open);
            if (m.mdl.batch.trace) |t| try testing.expectEqual(completed + 1, t.groups);
            for (outs[0..p.n], 0..) |o, i| {
                try testing.expect(o.logits.ctx == null and o.draft_probs.ctx == null);
                p.rounds[rank][i] = o.round;
                const st = m.slots.get(slots[i]).?;
                try testing.expect(st.verify == null);
                try testing.expectEqual(o.round.position, st.n);
                try testing.expectEqualSlices(u32, o.round.tokens[0..o.round.n], st.hist.items[1..]);
            }
        }
    };
    for ([_]u32{ 2, 10, 16, 32, 64 }) |n| for ([_]bool{ false, true }) |masked| {
        var p: Program = .{ .n = n, .mask = .{ .ctx = if (masked) mask.ctx else null } };
        try pair.settle(&p);
        var rows: c_int = 0;
        for (p.rounds[0][0..n], p.rounds[1][0..n], 0..) |a, b, i| {
            try testing.expectEqualDeep(a, b);
            // The 10-slot case fits without a cut. With 16 slots the
            // staged 0.5-confidence prefix loses to all copies. Slots 1
            // and 3 take five drafts, then 43 go to the last 12 slots.
            // Past 16 slots 128 rows are shared: `rows` below checks their sum, this each block's own end.
            const most: u32 = switch (i) {
                0, 3 => 4,
                1 => 3,
                2 => 1,
                else => 6,
            };
            const width: u32 = if (n > 16) shared: {
                try testing.expect(a.rows >= 1 and a.rows <= most);
                break :shared a.rows;
            } else switch (i) {
                0 => if (n == 16) 1 else 4,
                1 => 3,
                2 => 1,
                3 => 4,
                else => if (n < 16) 6 else if (i < 11) 5 else 4,
            };
            const want: u32 = switch (i) {
                0, 3 => @intFromBool(masked and width > 1),
                2 => 0,
                else => if (masked) 0 else width - 1,
            };
            try testing.expectEqual(width, a.rows);
            rows += @intCast(width);
            try testing.expectEqual(want, a.accepted);
            try testing.expectEqual(1 + want, a.n);
            try testing.expectEqual(1 + a.n, a.position);
            try testing.expectEqual(if (i == 0) @as(u32, 2) else 6, a.tokens[0]);
            try testing.expectEqual(if (masked) @as(u32, 3) else a.tokens[0], a.next_token);
            for (a.tokens[1..a.n]) |id| try testing.expectEqual(a.next_token, id);
        }
        if (n == 16) try testing.expectEqual(64, rows);
        if (n > 16) try testing.expectEqual(128, rows);
        for (Group.parts) |parts| {
            try testing.expectEqual(4, parts.items.len);
            try testing.expectEqualSlices(c_int, &.{ rows, 2 }, mlx.getShape(parts.items[3]));
        }
    };
}

/// Whole rounds of sampled requests beside a greedy one: both ranks commit the same tokens, the kept drafts and the next
/// token follow the request's law, and the greedy one keeps its argmax. The trunk favours the word it reads.
fn sampledGroups(comptime P: type, pair: *Pair(P), mask: A) !void {
    const sampled = @import("deepseek_v41/sampled.zig");
    const n = 16;
    const Program = struct {
        law: sampled.Law,
        mask: abi.Array,
        repeat: u64,
        rounds: [2][n]abi.Round = undefined,
        alone: [2]abi.Round = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            m.mdl.batch.sampled = true;
            defer m.mdl.batch.sampled = false;
            var slots: [n]u32 = undefined;
            var fs: [n]abi.Forward = undefined;
            var outs: [n]abi.ForwardOut = @splat(.{});
            for (&fs, &slots, 0..) |*f, *slot, i| {
                slot.* = @intCast(300 + i);
                const st = try P.start(m, slot.*);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
                f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{6}), .slots = .of(slots[i..][0..1]), .positions = .of(&.{1}), .accept_cap = 2, .draft_ids = .of(&.{ 6, 6 }), .suppress_mask = p.mask, .settles_round = true };
                if (i == 0) continue;
                f.draft_temperature = p.law.temperature;
                f.top_p = p.law.top_p;
                f.top_k = p.law.top_k;
                f.min_p = p.law.min_p;
                f.draft_seed = p.repeat * n + i;
            }
            try testing.expect(P.drafter.step_group.?(m, &fs, &outs, n).isOk());
            for (outs, 0..) |o, i| {
                p.rounds[rank][i] = o.round;
                try testing.expectEqual(o.round.position, m.slots.get(slots[i]).?.n);
            }
            try testing.expect(m.mdl.batch.draws.rows.ctx == null);
            // Alone, the last request draws what it drew in the group.
            const st = try P.start(m, slots[n - 1]);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
            var alone: abi.ForwardOut = .{};
            try testing.expect(P.drafter.step_group.?(m, fs[n - 1 ..].ptr, @ptrCast(&alone), 1).isOk());
            p.alone[rank] = alone.round;
        }
    };
    // The trunk's normed rows: sqrt(8) at the word it reads, 0 elsewhere.
    var scores: [8]f32 = @splat(0);
    scores[6] = @sqrt(8.0);
    const blocked = mlx.mlx_array_data_bool(mask).?[0..8];
    for ([_]sampled.Law{ .{ .temperature = 1.5 }, .{ .temperature = 1.5, .top_p = 0.7 }, .{ .temperature = 1.5, .top_k = 3 }, .{ .temperature = 3, .min_p = 0.5 }, .{ .temperature = 1.5, .top_p = 0.2 } }) |law| for ([_]bool{ false, true }) |masked| {
        var first: [8]u32 = @splat(0);
        var kept: [3]u32 = @splat(0);
        for (0..15) |k| {
            var p: Program = .{ .law = law, .mask = .{ .ctx = if (masked) mask.ctx else null }, .repeat = k };
            try pair.settle(&p);
            for (p.alone) |a| try testing.expectEqualDeep(p.rounds[0][n - 1], a);
            for (p.rounds[0], p.rounds[1], 0..) |a, b, i| {
                try testing.expectEqualDeep(a, b);
                if (i == 0) {
                    try testing.expectEqual(if (masked) @as(u32, 0) else 2, a.accepted);
                    try testing.expectEqual(if (masked) @as(u32, 3) else 6, a.next_token);
                    continue;
                }
                first[if (a.accepted > 0) 6 else a.next_token] += 1;
                kept[a.accepted] += 1;
            }
        }
        var p: [8]f64 = undefined;
        sampled.lawOver(&scores, if (masked) blocked else &@as([8]bool, @splat(false)), law, &p);
        try testing.expect(try sampled.excess(&first, &p) < 4);
        const q = p[6];
        try testing.expect(try sampled.excess(&kept, &.{ 1 - q, q * (1 - q), q * q }) < 4);
    };
}

/// Five rounds of a group that changes: one leaves, one joins, one is copied for, one ends. With the next drafts submitted at
/// each close the rounds stay the same, and only a slot nothing was submitted for is drafted inside its round.
fn aheadRounds(comptime P: type, pair: *Pair(P), mask: A) !void {
    const Program = struct {
        const Round = struct { slots: []const u32, copied: ?u32 = null };
        const plan = [_]Round{
            .{ .slots = &.{ 200, 201, 202, 203 } },
            .{ .slots = &.{ 200, 201, 202, 203 } },
            .{ .slots = &.{ 203, 200, 204, 202 } },
            .{ .slots = &.{ 200, 202, 203, 204 }, .copied = 202 },
            .{ .slots = &.{202} },
        };
        mask: abi.Array,
        ahead: bool,
        rounds: [2][plan.len][4]abi.Round = @splat(@splat(@splat(.{}))),
        /// How many slots each draft launch of a rank took, in order; 0: a trunk exchange.
        launches: [2]std.ArrayList(u32) = @splat(.empty),

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            m.ahead.clear();
            m.mdl.batch.draft_ahead = p.ahead;
            defer {
                m.mdl.batch.draft_ahead = false;
                m.ahead.clear();
            }
            var next: [5]u32 = .{ 0, 1, 2, 4, 5 };
            var at: [5]u32 = @splat(1);
            for (0..5) |i| {
                const st = try P.start(m, @intCast(200 + i));
                st.n = 1;
                try st.hist.append(st.gpa, 7);
            }
            for (plan, 0..) |r, k| {
                var fs: [4]abi.Forward = undefined;
                var outs: [4]abi.ForwardOut = @splat(.{});
                for (r.slots, fs[0..r.slots.len]) |*slot, *f| f.* = .{
                    .mode = if (r.slots.len == 1) .decode else .verify,
                    .rows = 1,
                    .tokens = .of(next[slot.* - 200 ..][0..1]),
                    .slots = .of(slot[0..1]),
                    .positions = .of(at[slot.* - 200 ..][0..1]),
                    .accept_cap = 5,
                    .draft_ids = if (r.copied == slot.*) .of(&.{ 6, 6 }) else .{},
                    // The mask makes 3 every slot's next token: with it as a stop id the slot ends here.
                    .stop_ids = if (k == 3 and slot.* != 202) .of(&.{3}) else .{},
                    .suppress_mask = p.mask,
                    .settles_round = true,
                };
                const v = if (r.slots.len == 1) P.drafter.step(m, &fs[0], &outs[0]) else P.drafter.step_group.?(m, &fs, &outs, @intCast(r.slots.len));
                try testing.expect(v.isOk());
                for (r.slots, outs[0..r.slots.len], 0..) |slot, o, i| {
                    p.rounds[rank][k][i] = o.round;
                    next[slot - 200] = o.round.next_token;
                    at[slot - 200] = @intCast(o.round.position);
                }
            }
            p.launches[rank].clearRetainingCapacity();
            for (Group.parts[rank].items) |x| {
                const sh = mlx.getShape(x);
                try p.launches[rank].append(testing.allocator, if (sh[1] == 3) @intCast(sh[0]) else 0);
            }
        }
    };
    var runs = [_]Program{ .{ .mask = .{ .ctx = mask.ctx }, .ahead = false }, .{ .mask = .{ .ctx = mask.ctx }, .ahead = true } };
    defer for (&runs) |*p| for (&p.launches) |*l| l.deinit(testing.allocator);
    for (&runs) |*p| {
        try pair.settle(p);
        try testing.expectEqualDeep(p.rounds[0], p.rounds[1]);
        try testing.expectEqualSlices(u32, p.launches[0].items, p.launches[1].items);
    }
    try testing.expectEqualDeep(runs[0].rounds, runs[1].rounds);
    // Three gathers a launch, one a trunk pass.
    try testing.expectEqualSlices(u32, &.{ 4, 4, 4, 0, 4, 4, 4, 0, 4, 4, 4, 0, 3, 3, 3, 0, 1, 1, 1, 0 }, runs[0].launches[0].items);
    try testing.expectEqualSlices(u32, &.{ 4, 4, 4, 0, 4, 4, 4, 0, 4, 4, 4, 1, 1, 1, 0, 4, 4, 4, 0, 1, 1, 1, 0, 1, 1, 1 }, runs[1].launches[0].items);
}

fn freeLogits(outs: []const abi.ForwardOut) void {
    for (outs) |o| _ = mlx.mlx_array_free(.{ .ctx = o.logits.ctx });
}

/// Exercise the largest tensor group, the one-row policy case, and cancellation between halves.
fn groupEdges(comptime P: type, m: *P.Model, mask: A) !void {
    const nd = P.drafter;
    const ids: [15]u32 = @splat(6);
    var slots: [16]u32 = undefined;
    var fs: [16]abi.Forward = undefined;
    var outs: [16]abi.ForwardOut = @splat(.{});
    for (&fs, &slots, 0..) |*f, *slot, i| {
        slot.* = @intCast(100 + i);
        const st = try P.start(m, slot.*);
        st.n = 1;
        try st.hist.append(st.gpa, 4);
        f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{3}), .slots = .of(slots[i..][0..1]), .positions = .of(&.{1}), .accept_cap = 15, .draft_ids = .of(&ids) };
    }
    try testing.expect(!nd.verify_group.?(m, &fs, &outs, 0).isOk());
    try testing.expect(!nd.verify_group.?(m, &fs, &outs, 17).isOk());
    try testing.expect(!nd.verify_group.?(m, &.{ fs[0], fs[0] }, &outs, 2).isOk());
    Group.begin(0);
    const t = &m.mdl.batch.trace.?;
    const completed = t.groups;
    // A sampled or malformed last lane must decline before any state, output or collective moves.
    const step = nd.step_group.?;
    for ([_]u32{ 0, 1, 17 }) |n| try testing.expectEqual(.unsupported, step(m, &fs, &outs, n).code);
    const last = fs[15];
    inline for (.{ "draft_temperature", "draft_seed", "top_k", "top_p", "min_p" }, .{ 0.7, 42, 3, 0.9, 0.1 }) |field, value| {
        @field(fs[15], field) = value;
        try testing.expectEqual(.unsupported, step(m, &fs, &outs, 16).code);
        fs[15] = last;
    }
    fs[15].suppress_mask = .{ .ctx = mask.ctx };
    try testing.expectEqual(.unsupported, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    for (&fs) |*f| f.suppress_mask = .{ .ctx = m.mdl.norm.ctx };
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    for (&fs) |*f| f.suppress_mask = .{};
    fs[15].draft_ids = .of(&.{ 1, 8 });
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    fs[15].positions = .of(&.{2});
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    fs[15] = fs[0];
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    fs[15] = last;
    try testing.expectEqual(0, Group.parts[0].items.len);
    try testing.expectEqual(0, m.n_open);
    for (slots, outs) |slot, out| {
        const st = m.slots.get(slot).?;
        try testing.expect(st.verify == null);
        try testing.expectEqual(1, st.n);
        try testing.expectEqual(0, out.round.n);
    }
    fs[15].draft_temperature = 0.7;
    try testing.expect(nd.verify_group.?(m, &fs, &outs, 16).isOk());
    fs[15] = last;
    try testing.expectEqual(.failed, step(m, &fs, &outs, 16).code);
    try testing.expectEqual(16, m.n_open);
    try testing.expectEqual(256, t.round.rows);
    try testing.expectEqual(0, t.round.staged);
    freeLogits(&outs);
    try testing.expectEqual(1, Group.parts[0].items.len);
    try testing.expectEqualSlices(c_int, &.{ 256, 4 }, mlx.getShape(Group.parts[0].items[0]));
    fs[0].accept_cap = 0;
    try testing.expect(nd.verify_group.?(m, &fs, &outs, 2).isOk());
    freeLogits(outs[0..2]);
    try testing.expectEqual(1, outs[0].round.n);
    try testing.expectEqual(17, t.round.rows);
    P.table.release_slot.?(m, slots[1]);
    try testing.expectEqual(completed, t.groups);
    for (slots, 0..) |slot, i| if (i != 1) {
        const st = m.slots.get(slot).?;
        try testing.expect(st.verify == null);
        try testing.expectEqual(1, st.n);
        try testing.expectEqualSlices(u32, &.{4}, st.hist.items);
    };

    // The two solo APIs share one sampling sequence, independent of the group.
    fs[0].accept_cap = 2;
    try testing.expect(nd.verify.?(m, &fs[0], &outs[0]).isOk());
    freeLogits(outs[0..1]);
    try testing.expect(nd.finish.?(m, 1, &outs[0]).isOk());
    try testing.expect(t.round.waits);
    try testing.expectEqual(1, t.round.states);
    try testing.expectEqual(3, t.round.rows);
    try testing.expectEqual(1, t.round.accepted);
    fs[2].mode = .decode;
    try testing.expect(nd.step(m, &fs[2], &outs[2]).isOk());
    try testing.expect(!t.round.waits);
    try testing.expectEqual(2, t.solos);
    try testing.expectEqual(completed, t.groups);
}

/// Two rounds with real stages and Engram. The slot order changes after a partial accept, a
/// complete rejection and a full accept. The second round reads the histories and windows left
/// by the first. Compare every verified row on both ranks and each rank's state on a replay.
pub fn groups(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const Trace = struct {
        rounds: [2][3]abi.Round = undefined,
        logits: [2][3]A = @splat(@splat(.{ .ctx = null })),
        states: [2][3]u64 = undefined,

        fn clear(self: *@This()) void {
            for (&self.logits) |*xs| for (xs) |*x| dsv41.hold(x, .{ .ctx = null });
        }

        fn compare(a: *const @This(), b: *const @This()) !void {
            try testing.expectEqualDeep(a.rounds, b.rounds);
            for (a.logits, b.logits) |xs, ys| for (xs, ys) |x, y| try testing.expect(try same(x, y));
        }
    };
    const Program = struct {
        traces: [2]Trace = @splat(.{}),

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            const trace = &p.traces[rank];
            trace.clear();
            const prompt = [_]u32{ 3, 5, 7, 23, 11, 41, 5, 9, 8, 2, 3 };
            const slots = [_]u32{ 91, 4, 17 };
            var pos = [_]u32{ 5, 11, 8 };
            for (slots, pos) |slot, n| _ = mlx.mlx_array_free(try P.forward(m, slot, prompt[0..n], 0, .last_row, null));
            for (0..2) |t| {
                const order = if (t == 0) [3]usize{ 0, 1, 2 } else [3]usize{ 2, 0, 1 };
                const keep = [_]u32{ 1, 0, 2 };
                var ordered: [3]u32 = undefined;
                var fs: [3]abi.Forward = undefined;
                var outs: [3]abi.ForwardOut = @splat(.{});
                for (order, 0..) |i, k| {
                    ordered[k] = slots[i];
                    fs[k] = .{
                        .mode = .verify,
                        .rows = 1,
                        .slots = .of(slots[i..][0..1]),
                        .tokens = .of(prompt[t * 3 + i ..][0..1]),
                        .positions = .of(pos[i..][0..1]),
                        .accept_cap = 2,
                        .settles_round = true,
                    };
                }
                try testing.expect(P.drafter.verify_group.?(m, &fs, &outs, 3).isOk());
                for (outs, 0..) |o, k| {
                    trace.logits[t][k] = .{ .ctx = o.logits.ctx };
                    trace.rounds[t][k] = o.round;
                }
                try dsv41.evalAll(&trace.logits[t]);
                try testing.expect(P.drafter.finish_group.?(m, &ordered, &keep, &outs, 3).isOk());
                for (order, 0..) |i, k| {
                    pos[i] += 1 + keep[k];
                    try testing.expectEqual(pos[i], outs[k].round.position);
                    trace.states[t][k] = try digest(m.mdl, m.slots.get(slots[i]).?);
                }
            }
        }
    };
    var runs: [3]Program = @splat(.{});
    defer for (&runs) |*p| for (&p.traces) |*tr| tr.clear();
    // Replay the same requests with the first gather moved after local
    // attention, then after layer zero's experts. Compare both ranks, rewinds and every logit.
    for (&runs, std.enums.values(@TypeOf(pair.ranks[0].mdl.batch.overlap_engram))) |*p, overlap| {
        for (pair.ranks) |m| {
            m.mdl.batch.overlap_engram = overlap;
            m.mdl.batch.overlap_seen = .none;
        }
        try pair.settle(p);
        for (pair.ranks) |m| try testing.expectEqual(overlap, m.mdl.batch.overlap_seen);
        try p.traces[0].compare(&p.traces[1]);
    }
    for (runs[1..]) |*moved| for (&runs[0].traces, &moved.traces) |*a, *b| {
        try a.compare(b);
        try testing.expectEqualDeep(a.states, b.states);
    };
}

/// Match the two ranks' complete logits and each rank's own state digest after
/// the final row, both for the first prompt and after extending its saved boundary.
fn checkPrefixes(comptime P: type, pair: *Pair(P)) !void {
    const Program = struct {
        logits: [2][4]A = @splat(@splat(.{ .ctx = null })),
        states: [2][4]u64 = undefined,

        fn run(p: *@This(), rank: usize, m: *P.Model) !void {
            const h = P.table.cache.aux.?;
            const saved_speed = m.mdl.speed;
            defer m.mdl.speed = saved_speed;
            m.mdl.speed = .prefix;
            var tokens: [29]u32 = undefined;
            for (&tokens, 0..) |*id, i| id.* = @intCast((3 * i + 1) % 8);
            var first: abi.Handle = null;
            defer h.free(m, first);
            var second: abi.Handle = null;
            defer h.free(m, second);
            // The first open group ends at 23. The extended prompt closes it and ends at 28.
            for ([_]usize{ 24, 24, 29, 29 }, [_]usize{ 0, 23, 23, 28 }, 0..) |len, pos, k| {
                const slot: u32 = @intCast(100 + k);
                defer P.table.release_slot.?(m, slot);
                if (pos != 0) try testing.expect(h.restore_at(m, slot, if (k == 3) second else first, pos).isOk());
                try testing.expect(h.begin_prompt(m, slot, .of(tokens[0..len]), .{}, pos, k % 2 == 0).isOk());
                const out = &p.logits[rank][k];
                if (out.ctx != null) _ = mlx.mlx_array_free(out.*);
                out.* = try P.forward(m, slot, tokens[pos..len], pos, .last_row, null);
                try mlx.check(mlx.mlx_array_eval(out.*));
                p.states[rank][k] = try digest(m.mdl, m.slots.get(slot).?);
                if (k % 2 == 0) {
                    const snap = if (k == 0) &first else &second;
                    try testing.expect(h.snapshot(m, slot, snap).isOk() and snap.* != null);
                    var info: abi.AuxSnapshotInfo = .{};
                    try testing.expect(h.describe(m, snap.*, &info).isOk());
                    try testing.expectEqualSlices(u32, tokens[0 .. len - 1], info.ids.slice());
                }
            }
        }
    };
    var p: Program = .{};
    defer for (p.logits) |row| for (row) |o| if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    try pair.settle(&p);
    for (p.logits[0], p.logits[1]) |a, b| try testing.expect(try same(a, b));
    for (p.logits, p.states) |logits, states| for ([_]usize{ 0, 2 }) |i| {
        try testing.expect(try same(logits[i], logits[i + 1]));
        try testing.expectEqual(states[i], states[i + 1]);
    };
}

pub fn prefixes(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    try checkPrefixes(P, &pair);
}

/// Every path a request's rows take ablates alike on both ranks: a prompt in one span and in several, a step alone and beside
/// a plain request, draft rounds and a restored prefix. A profile that writes nothing leaves the plain words.
pub fn ablations(comptime P: type, comptime pack: anytype) !void {
    if (comptime !@hasField(abi.Ablation, "rows")) return error.SkipZigTest else {
        if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
        var pair: Pair(P) = undefined;
        try pair.open(pack, true);
        defer pair.close();
        const cfg = P.config.of(&pair.parsed);
        const rows: usize = cfg.num_hidden_layers + 1;
        const size = rows * cfg.hidden_size;
        const write = try testing.allocator.alloc(f32, size);
        defer testing.allocator.free(write);
        const none = try testing.allocator.alloc(f32, size);
        defer testing.allocator.free(none);
        @memset(none, 0);
        var rng = std.Random.DefaultPrng.init(41);
        for (0..rows) |l| {
            const row = write[l * cfg.hidden_size ..][0..cfg.hidden_size];
            var norm: f32 = 0;
            for (row) |*x| {
                x.* = rng.random().floatNorm(f32);
                norm += x.* * x.*;
            }
            for (row) |*x| x.* /= @sqrt(norm);
        }
        const Program = struct {
            const Run = enum { plain, nothing, whole, spans, alone, plain_step, beside, restored };
            const kept = std.enums.values(Run).len;
            write: []const f32,
            none: []const f32,
            rows: u32,
            prompt: [97]u32 = undefined,
            logits: [2][kept]A = @splat(@splat(.{ .ctx = null })),
            steps: [2][6]u32 = undefined,
            drafted: [2][6]u32 = undefined,

            /// One host forward over `slots`, `tables[k]` its slot k's write rows (read rows too), null for a plain one.
            fn forward(p: *const @This(), m: *P.Model, slots: []const u32, ids: []const u32, pos: []const u32, tables: []const ?[]const f32) !A {
                var ask: Ask = undefined;
                const abl = try ask.of(p, tables);
                defer ask.deinit();
                const f: abi.Forward = .{ .mode = if (slots.len > 1) .batched_rows else if (pos[0] == 0) .prefill else .decode, .logits = .last_row, .rows = @intCast(ids.len / slots.len), .tokens = .of(ids), .slots = .of(slots), .positions = .of(pos), .ablation = abl };
                var out: abi.ForwardOut = .{};
                const v = P.table.forward(m, &f, &out);
                if (!v.isOk()) return error.Forward;
                return .{ .ctx = out.logits.ctx };
            }

            const Ask = struct {
                w: A,
                q: A,
                strengths: [2]f32 = @splat(0),
                keys: [2]u64 = @splat(0),
                counts: [2]u32 = @splat(0),
                sites: [2]u8 = @splat(0),
                abl: abi.Ablation = .{},

                fn of(a: *Ask, p: *const Prog, tables: []const ?[]const f32) !*const abi.Ablation {
                    a.* = .{ .w = undefined, .q = undefined };
                    const words = try testing.allocator.alloc(f32, tables.len * p.write.len);
                    defer testing.allocator.free(words);
                    @memset(words, 0);
                    for (tables, 0..) |t, k| if (t) |x| @memcpy(words[k * x.len ..][0..x.len], x);
                    const sh = [_]c_int{ @intCast(tables.len), @intCast(p.rows), @intCast(p.write.len / p.rows) };
                    a.w = mlx.mlx_array_new_data(words.ptr, &sh, 3, .float32);
                    for (0..tables.len) |k| @memcpy(words[k * p.write.len ..][0..p.write.len], p.write);
                    a.q = mlx.mlx_array_new_data(words.ptr, &sh, 3, .float32);
                    for (tables, 0..) |t, k| if (t) |x| {
                        a.strengths[k] = 8;
                        a.keys[k] = if (x.ptr == p.none.ptr) 3 else 5;
                        a.counts[k] = p.rows;
                        a.sites[k] = abi.ablation_site_attn;
                    };
                    const n = tables.len;
                    a.abl = .{ .directions = .{ .ctx = a.w.ctx }, .reads = .{ .ctx = a.q.ctx }, .strengths = .of(a.strengths[0..n]), .keys = .of(a.keys[0..n]), .rows = .of(a.counts[0..n]), .sites = .of(a.sites[0..n]) };
                    return &a.abl;
                }

                fn deinit(a: *Ask) void {
                    _ = mlx.mlx_array_free(a.w);
                    _ = mlx.mlx_array_free(a.q);
                }
            };
            const Prog = @This();

            fn keep(p: *@This(), r: usize, which: Run, x: A) !void {
                const o = &p.logits[r][@backingInt(which)];
                if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
                o.* = x;
                try mlx.check(mlx.mlx_array_eval(x));
            }

            fn best(x: A) !u32 {
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_array_eval(x));
                const v = (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
                return @intCast(std.mem.indexOfMax(f32, v));
            }

            fn run(p: *@This(), r: usize, m: *P.Model) !void {
                const n: u32 = p.prompt.len;
                const spans = m.mdl.span;
                defer m.mdl.span = spans;
                m.ahead.clear();
                const release = P.table.release_slot.?;
                for (1..7) |slot| release(m, @intCast(slot));
                try p.keep(r, .plain, try p.forward(m, &.{1}, &p.prompt, &.{0}, &.{null}));
                try p.keep(r, .nothing, try p.forward(m, &.{2}, &p.prompt, &.{0}, &.{p.none}));
                try p.keep(r, .spans, try p.forward(m, &.{3}, &p.prompt, &.{0}, &.{p.write}));
                m.mdl.span = 4 * spans;
                try p.keep(r, .whole, try p.forward(m, &.{4}, &p.prompt, &.{0}, &.{p.write}));
                m.mdl.span = spans;
                try p.keep(r, .alone, try p.forward(m, &.{3}, &.{9}, &.{n}, &.{p.write}));
                try p.keep(r, .plain_step, try p.forward(m, &.{1}, &.{9}, &.{n}, &.{null}));
                try p.keep(r, .beside, try p.forward(m, &.{ 4, 2 }, &.{ 9, 9 }, &.{ n, n }, &.{ p.write, p.none }));

                // The request's greedy tokens by steps, then by draft rounds from the same prompt.
                const ids = &p.steps[r];
                ids[0] = try best(try p.forward(m, &.{5}, &p.prompt, &.{0}, &.{p.write}));
                for (1..ids.len) |t| ids[t] = try best(try p.forward(m, &.{5}, ids[t - 1 ..][0..1], &.{n + @as(u32, @intCast(t)) - 1}, &.{p.write}));
                const got = &p.drafted[r];
                got[0] = try best(try p.forward(m, &.{6}, &p.prompt, &.{0}, &.{p.write}));
                var at: usize = 1;
                var next = got[0];
                var pos = n;
                // As many rounds whatever they keep: `Pair.settle` matches the ranks' collectives by their order.
                for (1..got.len) |_| {
                    var ask: Ask = undefined;
                    const abl = try ask.of(p, &.{p.write});
                    defer ask.deinit();
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{next}), .slots = .of(&.{6}), .positions = .of(&.{pos}), .accept_cap = 3, .ablation = abl };
                    var out: abi.ForwardOut = .{};
                    if (!P.drafter.step(m, &f, &out).isOk()) return error.Round;
                    next = out.round.next_token;
                    pos = @intCast(out.round.position);
                    // A round's tokens start with the one it was given; the next token follows them.
                    for (out.round.tokens[1..out.round.n]) |id| if (at < got.len) {
                        got[at] = id;
                        at += 1;
                    };
                    if (at < got.len) {
                        got[at] = next;
                        at += 1;
                    }
                }

                // A restored prefix goes on under its own ablation, and under no other.
                const h = P.table.cache.aux.?;
                const speed = m.mdl.speed;
                defer m.mdl.speed = speed;
                m.mdl.speed = .prefix;
                for ([_]u32{ 4, 6 }) |slot| release(m, slot);
                try testing.expect(h.begin_prompt(m, 4, .of(&p.prompt), .{}, 0, true).isOk());
                _ = try best(try p.forward(m, &.{4}, &p.prompt, &.{0}, &.{p.write}));
                var snap: abi.Handle = null;
                try testing.expect(h.snapshot(m, 4, &snap).isOk() and snap != null);
                defer h.free(m, snap);
                try testing.expect(h.restore_at(m, 6, snap, n - 1).isOk());
                try testing.expectError(error.Forward, p.forward(m, &.{6}, p.prompt[n - 1 ..], &.{n - 1}, &.{null}));
                try testing.expect(h.begin_prompt(m, 6, .of(&p.prompt), .{}, n - 1, false).isOk());
                try p.keep(r, .restored, try p.forward(m, &.{6}, p.prompt[n - 1 ..], &.{n - 1}, &.{p.write}));
            }
        };
        var p: Program = .{ .write = write, .none = none, .rows = @intCast(rows) };
        for (&p.prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
        defer for (p.logits) |row| for (row) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        try pair.settle(&p);
        for (p.logits[0], p.logits[1]) |a, b| try testing.expect(try same(a, b));
        try testing.expectEqual(p.steps[0], p.steps[1]);
        try testing.expectEqual(p.steps, p.drafted);
        const got = struct {
            p: *const Program,
            fn row(g: @This(), which: Program.Run, k: usize) []const f32 {
                const x = g.p.logits[0][@backingInt(which)];
                const width: usize = @intCast(mlx.getShape(x)[1]);
                return mlx.mlx_array_data_float32(x).?[k * width ..][0..width];
            }
            fn gap(a: []const f32, b: []const f32) f32 {
                var most: f32 = 0;
                for (a, b) |x, y| most = @max(most, @abs(x - y));
                return most;
            }
        }{ .p = &p };
        try testing.expectEqualSlices(f32, got.row(.plain, 0), got.row(.nothing, 0));
        try testing.expectEqualSlices(f32, got.row(.spans, 0), got.row(.restored, 0));
        const moved = @TypeOf(got).gap(got.row(.plain, 0), got.row(.spans, 0));
        const stepped = @TypeOf(got).gap(got.row(.plain_step, 0), got.row(.alone, 0));
        const cuts = [_]f32{
            @TypeOf(got).gap(got.row(.spans, 0), got.row(.whole, 0)) / moved,
            @TypeOf(got).gap(got.row(.alone, 0), got.row(.beside, 0)) / stepped,
            @TypeOf(got).gap(got.row(.plain_step, 0), got.row(.beside, 1)) / stepped,
        };
        std.debug.print("PAIR ABLATION moved {d:.3} and {d:.3}; paths apart by {d:.4}, {d:.4} and {d:.4} of it\n", .{ moved, stepped, cuts[0], cuts[1], cuts[2] });
        for (cuts) |share| try testing.expect(share < 0.125);
    }
}
/// A picture position's row in the tests: one hot at `(3 * i + 1) % 8`.
fn pictureRows(a: std.mem.Allocator, n: usize, hidden: usize, scale: f32) ![]f32 {
    const out = try a.alloc(f32, n * hidden);
    @memset(out, 0);
    for (0..n) |i| out[i * hidden + (3 * i + 1) % 8] = scale;
    return out;
}

fn mediaOf(rows: []const f32, hidden: usize) A {
    return mlx.mlx_array_new_data(rows.ptr, &[_]c_int{ 1, @intCast(rows.len / hidden), @intCast(hidden) }, 3, .float32);
}

/// Pictures through the host's table on the pair without layers, whose logits name the row a position holds: prompts cut
/// into chunks inside a picture, a boundary saved and resumed, and the key it is saved under.
fn checkPictures(comptime P: type, pair: *Pair(P)) !void {
    const a = testing.allocator;
    const token = 7;
    const DEAD = @import("deepseek_v41/engram.zig").Hash.DEAD;
    for (pair.ranks) |m| {
        m.mdl.cfg.dsv41_vision = true;
        m.mdl.cfg.image_token_id = token;
    }
    defer for (pair.ranks) |m| {
        m.mdl.cfg.dsv41_vision = false;
    };
    Group.echo = true;
    defer Group.echo = false;
    const Program = struct {
        /// The first prompt, then the longer one that starts with it. Its pictures cross the first chunk's end and the
        /// first prompt's end.
        ids: []const u32,
        first: usize,
        rows: []const f32,
        /// The last id's pick of the first prompt, of its resume, and of the longer prompt; what the all-rows step picks.
        picks: [2][3]u32 = undefined,
        every: [2][20]u32 = undefined,
        keys: [2][2]u64 = undefined,

        fn step(m: *P.Model, slot: u32, ids: []const u32, pos: usize, rows: []const f32, want: abi.Logits, out: []u32) !void {
            const media = mediaOf(rows, 8);
            defer _ = mlx.mlx_array_free(media);
            const f: abi.Forward = .{ .mode = .prefill, .logits = want, .rows = @intCast(ids.len), .tokens = .of(ids), .slots = .of(&.{slot}), .positions = .of(&.{@intCast(pos)}), .prefill = true, .media = .{ .ctx = if (rows.len == 0) null else media.ctx } };
            var o: abi.ForwardOut = .{};
            try testing.expect(P.table.forward(m, &f, &o).isOk());
            const logits: A = .{ .ctx = o.logits.ctx };
            defer _ = mlx.mlx_array_free(logits);
            var best = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(best);
            try mlx.check(mlx.mlx_argmax_axis(&best, logits, -1, false, m.s));
            try mlx.check(mlx.mlx_array_eval(best));
            try testing.expectEqual(out.len, mlx.mlx_array_size(best));
            @memcpy(out, mlx.mlx_array_data_uint32(best).?[0..out.len]);
        }

        fn capture(m: *P.Model, slot: u32, key: *u64) !abi.Handle {
            const h = P.table.cache.aux.?;
            var snap: abi.Handle = null;
            try testing.expect(h.snapshot(m, slot, &snap).isOk() and snap != null);
            var info: abi.AuxSnapshotInfo = .{};
            try testing.expect(h.describe(m, snap, &info).isOk());
            key.* = info.prefix_key;
            return snap;
        }

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            const h = P.table.cache.aux.?;
            P.dist.* = Group.ops(@intCast(r));
            const saved_speed = m.mdl.speed;
            defer m.mdl.speed = saved_speed;
            m.mdl.speed = .prefix;
            defer for ([_]u32{ 1, 2, 3, 4 }) |slot| P.table.release_slot.?(m, slot);
            // Rank zero alone is shown the request's pictures.
            const request = mediaOf(p.rows, 8);
            defer _ = mlx.mlx_array_free(request);
            const shown: abi.Array = .{ .ctx = if (r == 0) request.ctx else null };
            const one = p.ids[0..p.first];
            const n_one = m.mdl.imageRows(one);
            try testing.expect(h.begin_prompt(m, 1, .of(one), shown, 0, true).isOk());
            try step(m, 1, one, 0, p.rows[0 .. n_one * 8], .last_row, p.picks[r][0..1]);
            for (m.slots.get(1).?.hist.items, one) |got, id| try testing.expectEqual(if (id == token) DEAD else id, got);
            const snap = try capture(m, 1, &p.keys[r][0]);
            defer h.free(m, snap);

            // An exact hit runs its last id alone, with that position's row.
            const at = one.len - 1;
            const last = p.rows[(n_one - 1) * 8 ..];
            try testing.expect(h.restore_at(m, 2, snap, at).isOk());
            try testing.expect(h.begin_prompt(m, 2, .of(one), shown, at, false).isOk());
            try step(m, 2, one[at..], at, last[0..8], .last_row, p.picks[r][1..2]);
            // The longer prompt goes on inside the picture, and its boundary holds both prompts' rows.
            try testing.expect(h.restore_at(m, 3, snap, at).isOk());
            try testing.expect(h.begin_prompt(m, 3, .of(p.ids), shown, at, true).isOk());
            try step(m, 3, p.ids[at..], at, last, .last_row, p.picks[r][2..3]);
            const longer = try capture(m, 3, &p.keys[r][1]);
            defer h.free(m, longer);

            try step(m, 4, p.ids[p.first - 15 ..][0..20], 0, last[0 .. 8 * 4], .all_rows, &p.every[r]);
        }
    };
    const first = 60000;
    var ids: [first + 40]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 3 % 7);
    // Five of its rows are the first chunk's, which no other five repeat.
    @memset(ids[32763..32783], token);
    @memset(ids[first - 1 .. first + 3], token);
    const rows = try pictureRows(a, 24, 8, 2);
    defer a.free(rows);
    var p: Program = .{ .ids = &ids, .first = first, .rows = rows };
    try pair.settle(&p);
    const hot = struct {
        fn hot(i: usize) u32 {
            return @intCast((3 * i + 1) % 8);
        }
    }.hot;
    var every: [20]u32 = undefined;
    for (&every, ids[first - 15 ..][0..20], 0..) |*w, id, i| w.* = if (id == token) hot(20 + i - 14) else id;
    // The all-rows step brings the same rows from its own start.
    for (p.picks, p.every, p.keys) |picks, got, keys| {
        try testing.expectEqual([3]u32{ hot(20), hot(20), ids[ids.len - 1] }, picks);
        try testing.expectEqual(every, got);
        try testing.expectEqual(p.keys[0], keys);
    }

    // The host finds a boundary by the key of the request it is about to serve, on rank zero.
    const m = pair.ranks[0];
    const h = P.table.cache.aux.?;
    const Key = struct {
        fn of(model: *P.Model, prefix: []const u32, shown: ?[]const f32) !u64 {
            const media = mediaOf(shown orelse &@as([8]f32, @splat(0)), 8);
            defer _ = mlx.mlx_array_free(media);
            var out: u64 = 0;
            try testing.expect(P.table.cache.aux.?.prefix_key(model, .of(prefix), .{ .ctx = if (shown == null) null else media.ctx }, &out).isOk());
            return out;
        }
    };
    const boundary = ids[0 .. first - 1];
    try testing.expectEqual(p.keys[0][0], try Key.of(m, boundary, rows));
    try testing.expectEqual(p.keys[0][1], try Key.of(m, ids[0 .. ids.len - 1], rows));
    // The same ids with another picture, one value of it, or none.
    const other = try a.dupe(f32, rows);
    defer a.free(other);
    other[19 * 8] += 0.5;
    try testing.expect(p.keys[0][0] != try Key.of(m, boundary, other));
    try testing.expect(p.keys[0][0] != try Key.of(m, boundary, null));
    // A picture past the boundary does not count, and one too short for it has no key.
    @memcpy(other, rows);
    other[20 * 8] += 0.5;
    try testing.expectEqual(p.keys[0][0], try Key.of(m, boundary, other));
    const short = mediaOf(rows[0 .. 8 * 8], 8);
    defer _ = mlx.mlx_array_free(short);
    var out: u64 = 0;
    try testing.expect(!h.prefix_key(m, .of(boundary), .{ .ctx = short.ctx }, &out).isOk());

    // One rank with another picture fails the prompt before its layers run.
    Group.begin(1);
    Group.begin(0);
    P.dist.* = Group.ops(0);
    try P.agree(&.{token}, &.{5}, .last_row);
    for ([_]u64{ 5, 6 }) |key| {
        Group.begin(1);
        if (key == 5) try P.agree(&.{token}, &.{key}, .last_row) else try testing.expectError(error.Dsv41TpRanksDisagree, P.agree(&.{token}, &.{key}, .last_row));
    }

    // Only a prompt step brings pictures, and exactly its own positions' rows.
    const st = try P.start(m, 9);
    defer P.table.release_slot.?(m, 9);
    const ok: abi.Forward = .{ .mode = .prefill, .rows = 8, .tokens = .of(&@as([8]u32, @splat(token))), .slots = .of(&.{9}), .positions = .of(&.{0}), .prefill = true, .media = .{ .ctx = short.ctx } };
    var cases: [4]struct { f: abi.Forward, why: []const u8 } = @splat(.{ .f = ok, .why = "its own picture positions" });
    cases[0].f.tokens = .of(&.{ token, token, token, 1, token, token, token, token });
    cases[1].f.media_offset = 1;
    cases[2].f.prefill = false;
    cases[2].why = "prompt step only";
    cases[3].f.tokens = .of(&@as([8]u32, @splat(1)));
    cases[3].why = "no picture position";
    for (cases) |c| {
        var o: abi.ForwardOut = .{};
        const v = P.table.forward(m, &c.f, &o);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), c.why) != null);
        try testing.expect(m.at(9, 0) == st);
    }
}

/// Pictures over the fixture pack, whose layers route and write Engram rows. Every prompt's two ranks must agree byte for
/// byte. Where the pack has no Engram table and the image bias is the text one, a picture whose rows are the embeddings
/// of words must give those words' logits byte for byte, however wide the prompt.
pub fn pictures(comptime P: type, comptime pack: anytype, comptime tables: bool) !void {
    if (!P.config.host_images) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const token = @import("deepseek_v4/fixture.zig").v41_image_token;
    var pair: Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const a = testing.allocator;
    // One span, a split of three, a ragged split, a prompt whose first half is read ahead of the rest, and half layers.
    const lengths = [_]usize{ 24, 97, 120, 6001, 8192 };
    const Program = struct {
        ids: []const u32,
        /// Each picture position's row is `scale` times the embedding of a word of its own.
        scale: f32,
        as_text: bool = false,
        resume_at: bool = false,
        logits: [2]A = @splat(.{ .ctx = null }),

        fn run(p: *@This(), r: usize, m: *P.Model) !void {
            defer P.table.release_slot.?(m, 1);
            defer P.table.release_slot.?(m, 2);
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            const words = try testing.allocator.dupe(u32, p.ids);
            defer testing.allocator.free(words);
            var shown: [14]i32 = undefined;
            var n: usize = 0;
            for (words) |*id| if (id.* == token) {
                shown[n] = @intCast(40 + n * 11 % 50);
                if (p.as_text) id.* = @intCast(shown[n]);
                n += 1;
            };
            const rows = try sc.astype(try m.mdl.embed.rows(&sc, try sc.ints(&shown, &.{shown.len}), m.mdl.act), .float32);
            const media = try sc.mul(rows, try sc.f(p.scale));
            const h = P.table.cache.aux.?;
            const saved = m.mdl.speed;
            defer m.mdl.speed = saved;
            m.mdl.speed = .prefix;
            var at: usize = 0;
            var snap: abi.Handle = null;
            defer h.free(m, snap);
            if (p.resume_at) {
                try testing.expect(h.begin_prompt(m, 1, .of(words), .{}, 0, true).isOk());
                const y = try pictureStep(P, m, 1, words, 0, if (p.as_text) null else media);
                _ = mlx.mlx_array_free(y);
                try testing.expect(h.snapshot(m, 1, &snap).isOk() and snap != null);
                at = words.len - 1;
                // It is saved under the rows its layers took, in their order.
                var info: abi.AuxSnapshotInfo = .{};
                var key: u64 = 0;
                try testing.expect(h.describe(m, snap, &info).isOk());
                try testing.expect(h.prefix_key(m, .of(words[0..at]), .{ .ctx = media.ctx }, &key).isOk());
                try testing.expectEqual(key, info.prefix_key);
                try testing.expect(h.restore_at(m, 2, snap, at).isOk());
                try testing.expect(h.begin_prompt(m, 2, .of(words), .{}, at, false).isOk());
            }
            const y = try pictureStep(P, m, 2, words[at..], at, if (p.as_text or at != 0) null else media);
            if (p.logits[r].ctx != null) _ = mlx.mlx_array_free(p.logits[r]);
            p.logits[r] = y;
            try mlx.check(mlx.mlx_array_eval(y));
        }
    };
    for (lengths) |n| {
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast((i * 37 + 11) % 96);
        // Two pictures: inside a span, and over a span's end into the replayed tail.
        @memset(ids[3..9], token);
        @memset(ids[n - 14 .. n - 6], token);
        var runs: [4]Program = @splat(.{ .ids = ids, .scale = 1 });
        runs[1].resume_at = true;
        runs[2].scale = -1;
        runs[3].as_text = true;
        defer for (runs) |p| for (p.logits) |y| if (y.ctx != null) {
            _ = mlx.mlx_array_free(y);
        };
        for (&runs) |*p| {
            try pair.settle(p);
            try testing.expect(try same(p.logits[0], p.logits[1]));
        }
        try testing.expect(try same(runs[0].logits[0], runs[1].logits[0]));
        try testing.expect(!try same(runs[0].logits[0], runs[2].logits[0]));
        try testing.expect(!try same(runs[0].logits[0], runs[3].logits[0]));
        // At decode width a text prompt takes kernels a picture does not.
        if (tables or n <= 32) continue;
        var kept: [2][8]A = undefined;
        for (pair.ranks, &kept) |m, *k| for (m.mdl.layers, k) |*ly, *b| {
            b.* = ly.gate_bias_vl;
            ly.gate_bias_vl = ly.gate_bias;
        };
        defer for (pair.ranks, kept) |m, k| for (m.mdl.layers, k) |*ly, b| {
            ly.gate_bias_vl = b;
        };
        var plain: Program = .{ .ids = ids, .scale = 1 };
        defer for (plain.logits) |y| if (y.ctx != null) {
            _ = mlx.mlx_array_free(y);
        };
        try pair.settle(&plain);
        try testing.expect(try same(plain.logits[0], runs[3].logits[0]));
    }
}

fn pictureStep(comptime P: type, m: *P.Model, slot: u32, ids: []const u32, pos: usize, media: ?A) !A {
    return P.seen(m, slot, ids, pos, media orelse return P.forward(m, slot, ids, pos, .last_row, null));
}
