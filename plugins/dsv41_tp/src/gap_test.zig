//! What a lone request's draft round begins before the host has read the round before (gap.zig): the tokens and the state of rounds that begin
//! nothing, whatever comes in between. A round of fewer rows than its layer 0 was begun with has that layer in another rounding: `cuts` holds
//! what the round does with the rows it takes against today's words, `rounding` the rows themselves against the same layer in f32.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const round = @import("deepseek_v41/round.zig");
const batch = @import("deepseek_v41/batch.zig");
const gap = @import("deepseek_v41/gap.zig");
const narrow = @import("deepseek_v41/narrow.zig");
const shard = @import("shard.zig");
const sampled = @import("deepseek_v41/sampled.zig");
const pair_test = @import("pair_test.zig");
const batch_test = @import("batch_test.zig");
const digest = @import("draft_test.zig").digest;
const testing = std.testing;

const A = mlx.mlx_array;
const Parts = gap.Parts;
const freed: Parts = .{ .freed = true };
const begun: Parts = .{ .begun = true };
const both: Parts = .{ .freed = true, .begun = true };

const Kind = union(enum) {
    /// A round that may verify every draft.
    draft,
    /// One the server lets verify this many.
    cap: u32,
    /// The draft at this place is a stop word.
    stop: u32,
    /// The server rests its drafts.
    plain,
    /// The host copied drafts.
    copy,
    /// Another request's round.
    other,
    /// Another request's prompt.
    prompt,
    /// The request is cancelled, and comes again.
    cancel,
};
/// Layer 0 is taken whole or not at all.
const whole = [_]Kind{ .draft, .draft, .draft, .copy, .draft, .draft, .prompt, .draft, .draft, .other, .draft, .draft, .cancel, .draft, .draft, .draft };
/// It is cut to every count of rows, by the server and by a stop word at every place, and serves plain steps.
const cut = [_]Kind{ .draft, .{ .cap = 2 }, .{ .cap = 1 }, .plain, .plain, .draft, .{ .stop = 0 }, .draft, .{ .stop = 1 }, .draft, .{ .stop = 2 }, .plain, .draft, .draft };
const most = 16;

/// What is planted where a round has begun work behind it.
const Fault = enum { none, stream, token, place };

fn Story(comptime P: type) type {
    return struct {
        const Self = @This();
        plan: []const Kind,
        parts: Parts = .{},
        /// Its prompt's length; 0: a CPU pair without layers, whose states are made up.
        n: usize = 0,
        law: sampled.Law = .{},
        fault: Fault = .none,
        rounds: [2][most]abi.Round = @splat(@splat(.{})),
        left: [2][most]u64 = @splat(@splat(0)),
        counts: [2]gap.Counts = @splat(.{}),

        fn begin(o: *const Self, m: *P.Model, slot: u32) !u32 {
            if (o.n == 0) {
                const st = try P.start(m, slot);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
                return 1;
            }
            var ids: [513]u32 = undefined;
            for (ids[0..o.n], 0..) |*t, i| t.* = @intCast((i * 37 + 11 + slot) % 96);
            _ = mlx.mlx_array_free(try P.forward(m, slot, ids[0..o.n], 0, .last_row, null));
            return @intCast(o.n);
        }

        pub fn run(o: *Self, r: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(false);
            gap.set(o.parts);
            defer gap.set(.{});
            m.ahead.clear();
            const block = m.mdl.dspark.?.block;
            var at: [2]u32 = undefined;
            var next: [2]u32 = .{ 2, 5 };
            for (&at, 0..) |*p, i| p.* = try o.begin(m, @intCast(300 + i));
            for (o.plan, o.rounds[r][0..o.plan.len], o.left[r][0..o.plan.len], 0..) |kind, *got, *left, k| {
                switch (kind) {
                    .prompt => if (o.n > 0) {
                        _ = try o.begin(m, 302);
                        try testing.expect(!m.first.there);
                        P.table.release_slot.?(m, 302);
                    },
                    .cancel => {
                        P.table.release_slot.?(m, 300);
                        try testing.expect(!m.first.there and !m.ahead.sent);
                        at[0] = try o.begin(m, 300);
                        next[0] = 2;
                    },
                    else => {},
                }
                const i: usize = @intFromBool(kind == .other);
                const slot: u32 = @intCast(300 + i);
                var stop: [1]u32 = undefined;
                if (kind == .stop) {
                    var b: round.Block = .{};
                    if (m.ahead.n == 1) try dspark.read(m.ahead.picked, &.{&b}, block);
                    stop[0] = b.ids[kind.stop];
                }
                const f: abi.Forward = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = .of(next[i..][0..1]),
                    .slots = .of((&slot)[0..1]),
                    .positions = .of(at[i..][0..1]),
                    .accept_cap = switch (kind) {
                        .plain => 0,
                        .cap => |c| c,
                        else => @intCast(block),
                    },
                    .draft_ids = if (kind == .copy) .of(&.{ 3, 3 }) else .{},
                    .stop_ids = if (kind == .stop) .of(&stop) else .{},
                    .draft_temperature = o.law.temperature,
                    .top_p = o.law.top_p,
                    .top_k = o.law.top_k,
                    .min_p = o.law.min_p,
                    .draft_seed = o.law.seed +% k,
                };
                var out: abi.ForwardOut = .{};
                const v = if (o.law.temperature > 0) P.drafter.step_group.?(m, @ptrCast(&f), @ptrCast(&out), 1) else P.drafter.step(m, &f, &out);
                if (!v.isOk()) {
                    std.debug.print("gap: round {d}: {s}\n", .{ k, v.why.slice() });
                    return error.Round;
                }
                got.* = out.round;
                if (kind == .stop and m.ahead.n == 0) try testing.expectEqual(stop[0], got.next_token);
                next[i] = got.next_token;
                at[i] = @intCast(got.position);
                const st = m.slots.get(slot).?;
                try testing.expectEqual(got.position, st.n);
                try o.plant(m, k);
                left.* = if (o.n > 0) try digest(m.mdl, st) else 0;
            }
            for ([_]u32{ 300, 301 }) |slot| P.table.release_slot.?(m, slot);
            m.ahead.clear();
            m.first.clear();
            o.counts[r] = gap.counts().*;
        }

        fn plant(o: *const Self, m: *P.Model, k: usize) !void {
            if (o.fault == .none or k != 1) return;
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            switch (o.fault) {
                .none => {},
                // Each row the stream of the row before it.
                .stream => {
                    try testing.expect(m.first.there and m.first.rows > 1);
                    const x = &m.first.begun.x;
                    const n: usize = @intCast(mlx.getShape(x.*)[0]);
                    dsv41.hold(x, try sc.concat(&.{ try sc.slice(x.*, 0, n - 1, n), try sc.slice(x.*, 0, 0, n - 1) }, 0));
                },
                .token => dsv41.hold(&m.ahead.free.id, try sc.ints(&.{6000}, &.{1})),
                .place => dsv41.hold(&m.ahead.free.pos, try sc.i(6000)),
            }
        }

        /// The ranks ran the same rounds, and everything begun is taken or thrown.
        fn agrees(o: *const Self) !void {
            try testing.expectEqualDeep(o.rounds[0], o.rounds[1]);
            try testing.expectEqualDeep(o.counts[0], o.counts[1]);
            try o.ran(0);
        }

        /// A part that is on began wherever it could, one that is off nowhere, and nothing begun was lost.
        fn ran(o: *const Self, r: usize) !void {
            const c = &o.counts[r];
            inline for (.{ .{ c.drafts, o.parts.freed }, .{ c.layer, o.parts.begun } }) |x| {
                try testing.expect(x[0].whole());
                try testing.expectEqual(if (x[1]) x[0].could else 0, x[0].begun);
            }
            if (!o.parts.joined) try testing.expectEqual(0, c.joined);
        }

        /// The tokens a request got in a row, up to a cancel.
        fn words(o: *const Self, out: *[most * 8]u32) []const u32 {
            var n: usize = 0;
            for (o.plan, o.rounds[0][0..o.plan.len]) |kind, got| {
                if (kind == .cancel) break;
                if (kind == .other) continue;
                @memcpy(out[n..][0..got.n], got.tokens[0..got.n]);
                n += got.n;
            }
            return out[0..n];
        }
    };
}

/// Both ranks on the CPU without a layer: the token, the count and the drafts behind them, greedy and drawn. A row whose draw the GPU leaves to the
/// host throws the drafts, on both ranks alike.
pub fn cpuRounds(comptime P: type, pair: *pair_test.Pair(P)) !void {
    const laws = [_]sampled.Law{ .{}, .{ .temperature = 1.5 }, .{ .temperature = 1.5, .top_p = 0.7 }, .{ .temperature = 1.5, .top_k = 3 }, .{ .temperature = 3, .min_p = 0.5 }, .{ .temperature = 1.5, .top_p = 0.2 } };
    var left_open: u32 = 0;
    var kept: u32 = 0;
    for (laws, 0..) |law, l| for ([_][]const Kind{ &whole, &cut, &@as([most]Kind, @splat(.draft)) }, 0..) |plan, w| for (0..if (l == 0) 1 else 3) |seed| {
        errdefer std.debug.print("gap: law {d}, plan {d}, seed {d}\n", .{ l, w, seed });
        var one = law;
        one.seed = 100 * seed + 1;
        var want: Story(P) = .{ .plan = plan, .law = one };
        try pair.settle(&want);
        var got: Story(P) = .{ .plan = plan, .law = one, .parts = both };
        try pair.settle(&got);
        try want.agrees();
        try got.agrees();
        try testing.expectEqualDeep(want.rounds, got.rounds);
        try testing.expectEqualStrings(pair_test.Group.calls[0].items, pair_test.Group.calls[1].items);
        const c = &got.counts[0];
        try testing.expect(c.drafts.begun == c.drafts.could and c.drafts.taken > 0 and c.drafts.thrown > 0);
        try testing.expect(want.counts[0].drafts.could == c.drafts.could and want.counts[0].drafts.begun == 0);
        // The last round's are always thrown.
        if (w == 2) left_open += c.drafts.thrown - 1;
        for (&got.rounds[0]) |*x| kept += x.accepted;
    };
    std.debug.print("GAP {d} drafts kept, {d} times the host drew a row and the drafts went\n", .{ kept, left_open });
    try testing.expect(kept > 0 and left_open > 0);
    // The GPU's word or place is not the host's.
    for ([_]Fault{ .token, .place }) |fault| {
        var bad: Story(P) = .{ .plan = &@as([4]Kind, @splat(.draft)), .parts = freed, .fault = fault };
        try pair.settle(&bad);
        for (bad.counts) |c| {
            try testing.expectEqual(1, c.drafts.wrong);
            try testing.expect(!c.drafts.whole());
        }
    }
}

fn runs() bool {
    return mlx.metalKernelsAvailable() and !mlx.virtualGpu() and device.naxAvailable();
}

/// One reply, as far as both runs got: a round's end lies elsewhere once a draft was refused in one of them alone.
fn sameWords(want: anytype, got: @TypeOf(want)) !void {
    var a: [most * 8]u32 = undefined;
    var b: [most * 8]u32 = undefined;
    const x = want.words(&a);
    const y = got.words(&b);
    const same = @min(x.len, y.len);
    try testing.expect(same > 0);
    try testing.expectEqualSlices(u32, x[0..same], y[0..same]);
}

/// One rank over a whole model, behind prompts around the window and longer: nothing that began early changes a token or the state.
/// `fused`: the pack has the formats of the joined kernels. Any other keeps its drafts too.
pub fn contexts(comptime P: type, comptime pack: anytype, fused: bool) !void {
    if (!runs()) return error.SkipZigTest;
    var rig: batch_test.Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    const window = rig.m.mdl.cfg.sliding_window;
    for ([_]usize{ 2, window - 2, window - 1, window, window + 1, 16, 127, 128, 129, 513 }) |n| for ([_][]const Kind{ &whole, &cut }) |plan| for ([_]sampled.Law{ .{}, .{ .temperature = 1, .top_p = 0.9, .seed = 3 } }) |law| {
        errdefer std.debug.print("gap: behind {d} tokens, plan of {d}, temperature {d}\n", .{ n, plan.len, law.temperature });
        const Run = Story(P);
        var want: Run = .{ .plan = plan, .n = n, .law = law };
        try want.run(0, rig.m);
        // Layer 0 of a cut round has the full width's rounding, and this small random model's words hang on last places: `cuts` and `rounding`
        // look at those rows. The drafts' early start moves no word there either.
        var first: Run = undefined;
        for ([_]Parts{ freed, begun, both }) |parts| {
            errdefer std.debug.print("gap: {any}\n", .{parts});
            var got: Run = .{ .plan = plan, .n = n, .law = law, .parts = parts };
            try got.run(0, rig.m);
            try got.ran(0);
            if (parts.begun and !parts.freed) first = got;
            const like = if (parts.begun and plan.ptr == &cut) &first else &want;
            try testing.expectEqualDeep(like.rounds[0], got.rounds[0]);
            try testing.expectEqualSlices(u64, &like.left[0], &got.left[0]);
            const l = &got.counts[0].layer;
            const d = &got.counts[0].drafts;
            errdefer std.debug.print("gap: layer 0 {any}, drafts {any}\n", .{ l, d });
            // A drawn request without the host's sampler rests in rounds of one row, a greedy one in plain steps.
            const rests = plan.ptr == &cut and law.temperature == 0;
            if (parts.begun) try testing.expect(l.taken > 0 and l.thrown > 0 and (l.cut > 0) == (plan.ptr == &cut) and (l.plain > 0) == rests);
            if (parts.freed) try testing.expect(d.taken > 0 and d.thrown > 0);
        }
        // The drafter on the joined kernels, from the host's place and from the GPU's: the same drafts. The reply is today's.
        errdefer std.debug.print("gap: the drafter on the joined kernels\n", .{});
        var host: Run = .{ .plan = plan, .n = n, .law = law, .parts = .{ .joined = true } };
        try host.run(0, rig.m);
        var gpu: Run = .{ .plan = plan, .n = n, .law = law, .parts = .{ .joined = true, .freed = true } };
        try gpu.run(0, rig.m);
        for ([_]*const Run{ &host, &gpu }) |x| {
            try x.ran(0);
            try testing.expectEqual(fused, x.counts[0].joined > 0);
        }
        try testing.expectEqualDeep(host.rounds[0], gpu.rounds[0]);
        try testing.expectEqualSlices(u64, &host.left[0], &gpu.left[0]);
        if (!fused) {
            try testing.expectEqualDeep(want.rounds[0], host.rounds[0]);
            try testing.expectEqualSlices(u64, &want.left[0], &host.left[0]);
        }
        // A round's draws hang on its number, so only the greedy reply can be laid beside today's; a stop word's place hangs on the drafts.
        if (law.temperature == 0 and plan.ptr == &whole) try sameWords(&want, &host);
    };
    // A stream of other rows must show.
    var want: Story(P) = .{ .plan = &whole, .n = 16 };
    try want.run(0, rig.m);
    var bad: Story(P) = .{ .plan = &whole, .n = 16, .parts = begun, .fault = .stream };
    try bad.run(0, rig.m);
    try testing.expect(!std.mem.eql(u64, &want.left[0], &bad.left[0]));
}

/// Two ranks over a whole model: the same rounds, and one order of link calls. `fused` as in `contexts`.
pub fn ranks(comptime P: type, comptime pack: anytype, fused: bool) !void {
    if (!runs()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const cutting = [_]Kind{ .draft, .draft, .{ .cap = 1 }, .plain, .draft };
    for ([_][]const Kind{ &@as([3]Kind, @splat(.draft)), &cutting }) |plan| {
        var want: Story(P) = .{ .plan = plan, .n = 16 };
        try pair.settle(&want);
        try want.agrees();
        var first: Story(P) = undefined;
        for ([_]Parts{ freed, begun, both, gap.shipped }) |parts| {
            errdefer std.debug.print("gap: {any}, plan of {d}\n", .{ parts, plan.len });
            var got: Story(P) = .{ .plan = plan, .n = 16, .parts = parts };
            try pair.settle(&got);
            try got.agrees();
            try testing.expectEqualStrings(pair_test.Group.calls[0].items, pair_test.Group.calls[1].items);
            if (parts.joined) {
                try testing.expectEqual(fused, got.counts[0].joined > 0);
                if (fused) continue;
            }
            if (parts.begun and !parts.freed) first = got;
            // As in `contexts`: a cut round's words are held against the same cut.
            const like = if (parts.begun and plan.len == cutting.len) &first else &want;
            try testing.expectEqualDeep(like.rounds, got.rounds);
            try testing.expectEqual(like.left, got.left);
        }
    }
}

/// The rows a round of the release verifies at most.
const full = 6;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn tokens(k: usize) [full]u32 {
    var ids: [full]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((k * 53 + i * 41 + 3) % 256);
    return ids;
}

/// `x`'s numbers, in `a`.
fn floats(a: std.mem.Allocator, x: A, s: mlx.mlx_stream) ![]const f32 {
    var sc = dsv41.Scope.init(testing.allocator, s);
    defer sc.deinit();
    const f = try sc.astype(x, .float32);
    var own = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(own);
    try mlx.check(mlx.mlx_contiguous(&own, f, false, s));
    try mlx.check(mlx.mlx_array_eval(own));
    return a.dupe(f32, (mlx.mlx_array_data_float32(own) orelse return error.NoData)[0..mlx.mlx_array_size(own)]);
}

/// Layer 0 of `ids` behind `st`, submitted by `batch.begin`.
fn layerOf(m: *dsv41.Dsv41Model, st: *dsv41.State, ids: []const u32, out: *dsv41.Begun) !void {
    var sc = dsv41.Scope.init(testing.allocator, m.s);
    defer sc.deinit();
    try batch.begin(m, testing.allocator, st, try sc.ints(@ptrCast(ids), &.{ci(ids.len)}), out);
}

/// A request at the end of a prompt of `n` tokens.
fn behind(comptime P: type, m: *P.Model, n: usize) !*dsv41.State {
    var ids: [513]u32 = undefined;
    for (ids[0..n], 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
    _ = mlx.mlx_array_free(try P.forward(m, 1, ids[0..n], 0, .last_row, null));
    return m.slots.get(1).?;
}

/// What a round does with a layer 0 of more rows, apart from their rounding: the leading rows are those of the round's own width, those behind them
/// are other tokens'. Every row's logits, the state behind it and the step after it have today's words, at every cut; so has a plain step on the
/// first row, greedy and drawn by the server's sampler. A stream or window rows of the row beside must show.
pub fn cuts(comptime P: type, comptime pack: anytype) !void {
    if (!runs()) return error.SkipZigTest;
    var rig: batch_test.Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    P.early.set(true);
    defer P.early.set(false);
    defer gap.set(.{});
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const Plant = enum { none, stream, window };
    const Way = enum { round, greedy, drawn };
    const Got = struct {
        words: []const f32,
        after: []const f32,
        left: u64,

        fn of(m: *P.Model, a: std.mem.Allocator, n: usize, rows: usize, way: Way, wide: bool, plant: Plant) !@This() {
            const mdl = m.mdl;
            const st = try behind(P, m, n);
            defer P.table.release_slot.?(m, 1);
            defer m.first.clear();
            const ids = tokens(n);
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            var own: dsv41.Begun = .{};
            defer own.clear();
            if (wide) {
                var more: dsv41.Begun = .{};
                defer more.clear();
                // The rows behind the cut are other tokens'.
                try layerOf(mdl, st, &tokens(n + 7), &more);
                if (way == .round) try layerOf(mdl, st, ids[0..rows], &own) else try dsv41.beginStep(mdl, testing.allocator, st, try sc.ints(&.{ci(ids[0])}, &.{1}), 1, &own);
                for ([_]*A{ &own.x, &own.pre }, [_]A{ more.x, more.pre }) |x, y| dsv41.hold(x, try sc.concat(&.{ x.*, try sc.slice(y, 0, rows, full) }, 0));
                switch (plant) {
                    .none => {},
                    .stream => dsv41.hold(&own.x, try sc.concat(&.{ try sc.slice(own.x, 0, 1, full), try sc.slice(own.x, 0, 0, 1) }, 0)),
                    .window => {
                        const win = &st.layers[0].win;
                        const last = try win.read(&sc, n + rows - 1, n + rows);
                        try win.write(try sc.mul(last, try sc.f(-1)), n + rows - 1, m.s);
                    },
                }
            }
            var got: @This() = undefined;
            if (way == .round) {
                var res: [1]A = undefined;
                try batch.verify(mdl, testing.allocator, &.{.{ .st = st, .ids = ids[0..rows] }}, &res, null, if (wide) &own else null);
                defer _ = mlx.mlx_array_free(res[0]);
                got.words = try floats(a, res[0], m.s);
                try st.settle(mdl, rows);
            } else {
                gap.set(begun);
                if (wide) {
                    m.first = .{ .slot = 1, .pos = n, .id = ids[0], .there = true, .rows = full, .begun = own };
                    own = .{};
                }
                const pos: u32 = @intCast(n);
                var f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(ids[0..1]), .slots = .of(&.{1}), .positions = .of((&pos)[0..1]), .accept_cap = 0 };
                var dice: pair_test.Dice = .{ .s = m.s, .rank = 0 };
                const sampler: P.early.Sampler = if (comptime P.early.samples) .{ .ctx = &dice, .pick = &pair_test.Dice.pick };
                if (comptime P.early.samples) if (way == .drawn) {
                    f.sampler = &sampler;
                };
                var out: abi.ForwardOut = .{};
                try testing.expect(P.drafter.step(m, &f, &out).isOk());
                if (way == .drawn) try testing.expectEqual(1, dice.draws);
                const l = &gap.counts().layer;
                try testing.expect(l.plain == @intFromBool(wide) and l.taken == l.plain and l.thrown == 0);
                got.words = try a.dupe(f32, &.{@floatFromInt(out.round.next_token)});
            }
            got.left = try digest(mdl, st);
            const row = try dsv41.extendLast(mdl, testing.allocator, st, &.{17}, .{});
            defer _ = mlx.mlx_array_free(row);
            got.after = try floats(a, row, m.s);
            return got;
        }

        fn same(x: *const @This(), y: *const @This()) bool {
            return std.mem.eql(u8, std.mem.sliceAsBytes(x.words), std.mem.sliceAsBytes(y.words)) and std.mem.eql(u8, std.mem.sliceAsBytes(x.after), std.mem.sliceAsBytes(y.after)) and x.left == y.left;
        }
    };
    const window = rig.m.mdl.cfg.sliding_window;
    var seen: usize = 0;
    for ([_]usize{ 2, window - 1, window, window + 3, 129 }) |n| for ([_]Way{ .round, .greedy, .drawn }) |way| {
        if (way == .drawn and !P.early.samples) continue;
        for (1..if (way == .round) full else 2) |rows| {
            errdefer std.debug.print("gap: a {t} of {d} rows behind {d} tokens\n", .{ way, rows, n });
            const a = arena.allocator();
            const want: Got = try .of(rig.m, a, n, rows, way, false, .none);
            const got: Got = try .of(rig.m, a, n, rows, way, true, .none);
            try testing.expect(got.same(&want));
            for ([_]Plant{ .stream, .window }) |plant| {
                const bad: Got = try .of(rig.m, a, n, rows, way, true, plant);
                errdefer std.debug.print("gap: planted {t}\n", .{plant});
                try testing.expect(!bad.same(&want));
            }
            seen += 1;
            _ = arena.reset(.retain_capacity);
        }
    };
    std.debug.print("GAP cuts: {d} rounds and steps on the leading rows of {d}, all with today's words{s}\n", .{ seen, full, if (P.early.samples) "" else "; none drawn, this server has no sampler" });
}

/// A distance over all rows seen, relative to the reference's own size, and each row's.
const Apart = struct {
    e: f64 = 0,
    all: f64 = 0,
    rows: std.ArrayList(f64) = .empty,

    fn add(o: *Apart, a: std.mem.Allocator, want: []const f32, got: []const f32, rows: usize) !void {
        try testing.expectEqual(want.len, got.len);
        const w = want.len / rows;
        for (0..rows) |r| {
            var e: f64 = 0;
            var all: f64 = 0;
            for (want[r * w ..][0..w], got[r * w ..][0..w]) |x, y| {
                e += (@as(f64, x) - y) * (@as(f64, x) - y);
                all += @as(f64, x) * x;
            }
            o.e += e;
            o.all += all;
            try o.rows.append(a, @sqrt(e / all));
        }
    }

    fn all_(o: *const Apart) f64 {
        return @sqrt(o.e / o.all);
    }

    fn middle(o: *Apart) f64 {
        std.mem.sort(f64, o.rows.items, {}, std.sort.asc(f64));
        return o.rows.items[o.rows.items.len / 2];
    }
};

/// What layer 0 leaves: its stream, the mix beside it and the window rows it writes. Each a row a token.
const Left = struct {
    parts: [3][]const f32,

    const names = [3][]const u8{ "stream", "mix", "window" };

    fn of(a: std.mem.Allocator, m: *dsv41.Dsv41Model, st: *const dsv41.State, b: *const dsv41.Begun, rows: usize) !Left {
        var sc = dsv41.Scope.init(testing.allocator, m.s);
        defer sc.deinit();
        return .{ .parts = .{ try floats(a, b.x, m.s), try floats(a, b.pre, m.s), try floats(a, try st.layers[0].win.read(&sc, st.n, st.n + rows), m.s) } };
    }

    /// Rows `lo` to `hi` of `of` rows.
    fn cut(o: *const Left, i: usize, lo: usize, hi: usize, rows: usize) []const f32 {
        const w = o.parts[i].len / rows;
        return o.parts[i][lo * w .. hi * w];
    }
};

/// Layer 0 of `full` rows cut to 1 to 5, and the same rows computed at their own width as today, each against the same layer over the same weights and
/// window in f32: the cut rows are no further from it. MLX has no float64 on a GPU. How far f32 itself is off shows in its two ways to a lone row.
/// One row of the cut that is the row before it must show.
pub fn rounding(comptime P: type, comptime pack: anytype) !void {
    if (!runs()) return error.SkipZigTest;
    var rig: batch_test.Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    const m = rig.m.mdl;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // The reference: the pack once more, without its drafter.
    var weights = try dsv41.loadPack(testing.io, testing.allocator, rig.m.dir, false);
    defer weights.deinit();
    try shard.shardExperts(&weights, m.tp);
    const fine = try dsv41.init(testing.allocator, &rig.m.cfg, &weights, m.s, .{ .act = .float32, .tp = m.tp, .pack_dir = rig.m.dir });
    defer fine.deinit();

    // As shipped.
    narrow.set(true);
    defer narrow.set(false);
    try dsv41.warmRows(m);

    // The last place holds the plain step.
    const plain = full;
    var ours: [full + 1][3]Apart = @splat(@splat(.{}));
    var today = ours;
    var wrong = ours;
    var itself: [3]Apart = @splat(.{});
    const window = m.cfg.sliding_window;
    for ([_]usize{ 2, window - 1, window, window + 3, 40, 129 }) |n| {
        const st = try behind(P, rig.m, n);
        defer P.table.release_slot.?(rig.m, 1);
        var ref = try dsv41.initState(fine, testing.allocator);
        defer ref.deinit();
        ref.n = n;
        {
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            dsv41.hold(&ref.layers[0].win.buf, try sc.astype(st.layers[0].win.buf, .float32));
        }
        for (0..12) |k| {
            const ids = tokens(100 * n + k);
            var b: dsv41.Begun = .{};
            defer b.clear();
            try layerOf(fine, &ref, &ids, &b);
            const want: Left = try .of(a, fine, &ref, &b, full);
            try layerOf(m, st, &ids, &b);
            const wide: Left = try .of(a, m, st, &b, full);
            for (1..full + 1) |at| {
                const rows = if (at == plain) 1 else at;
                if (at == plain) {
                    var sc = dsv41.Scope.init(testing.allocator, m.s);
                    defer sc.deinit();
                    const id = try sc.ints(&.{ci(ids[0])}, &.{1});
                    try dsv41.beginStep(fine, testing.allocator, &ref, id, 1, &b);
                    const again: Left = try .of(a, fine, &ref, &b, 1);
                    for (&itself, 0..) |*x, i| try x.add(a, want.cut(i, 0, 1, full), again.parts[i], 1);
                    try dsv41.beginStep(m, testing.allocator, st, id, 1, &b);
                } else try layerOf(m, st, ids[0..rows], &b);
                const own: Left = try .of(a, m, st, &b, rows);
                for (0..3) |i| {
                    const w = want.cut(i, 0, rows, full);
                    try ours[at][i].add(a, w, wide.cut(i, 0, rows, full), rows);
                    try today[at][i].add(a, w, own.parts[i], rows);
                    // The last row is the one beside it.
                    const bad = try a.dupe(f32, wide.cut(i, 0, rows, full));
                    const w1 = bad.len / rows;
                    @memcpy(bad[(rows - 1) * w1 ..], wide.cut(i, if (rows > 1) rows - 2 else 1, if (rows > 1) rows - 1 else 2, full));
                    try wrong[at][i].add(a, w, bad, rows);
                }
            }
        }
    }
    for (Left.names, &itself) |name, *x| std.debug.print("GAP layer 0, {s}: f32 against itself {e:.2}\n", .{ name, x.all_() });
    var most_: f64 = 0;
    for (1..full + 1) |at| for (Left.names, 0..) |name, i| {
        const o = &ours[at][i];
        const t = &today[at][i];
        const ratio = o.all_() / t.all_();
        most_ = @max(most_, ratio);
        std.debug.print("GAP layer 0 cut to {s}{d}, {s}: error {e:.3}, at its own width {e:.3}, ratio {d:.3}; the middle row's {e:.3} and {e:.3}; a wrong row {e:.2}\n", .{ if (at == plain) "a plain step's " else "", if (at == plain) 1 else at, name, o.all_(), t.all_(), ratio, o.middle(), t.middle(), wrong[at][i].all_() });
    };
    std.debug.print("GAP layer 0: the highest ratio {d:.3}\n", .{most_});
    for (1..full + 1) |at| for (0..3) |i| {
        errdefer std.debug.print("gap: layer 0 cut to place {d}, {s}\n", .{ at, Left.names[i] });
        const t = today[at][i].all_();
        try testing.expect(itself[i].all_() <= 0.1 * t);
        try testing.expect(ours[at][i].all_() <= 1.1 * t);
        try testing.expect(wrong[at][i].all_() > 1.1 * t);
    };
}
