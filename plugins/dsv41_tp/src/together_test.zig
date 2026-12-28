//! Several users' plain steps as one round of the host's (`start.together`): the tokens and states of batched forwards and the
//! host's own picks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const late_rows = @import("deepseek_v41/late_rows.zig");
const pair_test = @import("pair_test.zig");
const ahead_test = @import("ahead_test.zig");
const draft_test = @import("draft_test.zig");
const Group = pair_test.Group;
const testing = std.testing;

const A = mlx.mlx_array;
const most_users = 32;

/// Each row's best word.
fn best(sc: *dsv41.Scope, x: A) !A {
    var id = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_argmax_axis(&id, x, -1, false, sc.s));
    return sc.keep(id);
}

/// A sampler like the server's for a group: a temperature and a key of its own for each user's every draw. On rank 1 it only gives the
/// least likely words, which must not count.
const Dice = struct {
    users: []const usize,
    step: usize,
    mask: A,
    s: mlx.mlx_stream,
    rank: usize,
    calls: usize = 0,

    fn throw(d: *const Dice, logits: A) !A {
        var sc = dsv41.Scope.init(testing.allocator, d.s);
        defer sc.deinit();
        if (d.rank != 0) return sc.out(try best(&sc, try sc.mul(logits, try sc.f(-1))));
        const kept = if (d.mask.ctx == null) logits else try sc.where(d.mask, try sc.f(-std.math.inf(f32)), logits);
        var rows: [most_users]A = undefined;
        for (rows[0..d.users.len], d.users, 0..) |*row, user, k| {
            var key = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&key, 7 + 1000 * user + d.step));
            const own = try sc.slice(kept, 0, @intCast(k), @intCast(k + 1));
            const heat: f32 = if (user % 3 == 0) 4 else 1.5;
            var id = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_categorical(&id, try sc.mul(own, try sc.f(1 / heat)), -1, try sc.keep(key), d.s));
            row.* = try sc.keep(id);
        }
        return sc.out(try sc.concat(rows[0..d.users.len], 0));
    }

    fn pick(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
        const d: *Dice = @ptrCast(@alignCast(ctx));
        const x: A = .{ .ctx = logits.ctx };
        if (mlx.arrayIsAvailable(x)) return .refuse(.failed, "the step waited for its logits");
        d.calls += 1;
        id.* = .{ .ctx = (d.throw(x) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }
};

/// `n` users' steps. Behind step 2 one ends and another joins, at 5 the order changes, at 7 a token is not the pick, at 8 a stop token shows
/// whose user goes on, and in front of 9 and 10 somebody else drafts.
fn Steps(comptime P: type) type {
    return struct {
        const count = 12;
        const leaves = 2;
        n: usize,
        /// Batched forwards and the host's own picks behind them: how it runs today.
        today: bool = false,
        drawn: bool = false,
        mask: A = .{ .ctx = null },
        /// The words the pack knows.
        vocab: u32,
        /// Prompts come as forwards; else each state just stands at its place.
        reads: bool = true,
        /// What two users' begun layers moved is exchanged.
        exchanged: bool = false,
        ids: [2][count][most_users]u32 = @splat(@splat(@splat(0))),
        left: [2][count]u64 = @splat(@splat(0)),
        beside: [2][2]abi.Round = @splat(@splat(.{})),
        tally: [2]P.early.Tally = undefined,

        fn length(user: usize) u32 {
            return @intCast(33 + 3 * (user % 4));
        }

        pub fn run(o: *@This(), r: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(false);
            P.early.setTogether(!o.today);
            defer P.early.setTogether(false);
            const was = m.mdl.batch;
            defer {
                m.mdl.batch.group_slots = was.group_slots;
                m.mdl.batch.round_rows = was.round_rows;
            }
            m.mdl.batch.group_slots = @max(was.group_slots, o.n);
            m.ahead.clear();
            defer m.ahead.clear();
            m.together = .{};
            // One more joins, and another drafts.
            const drafter = o.n + 1;
            var next: [most_users + 2]u32 = undefined;
            for (0..o.n + 2) |user| {
                next[user] = @intCast((5 + 3 * user) % @min(o.vocab, 96));
                const slot = slotOf(user);
                if (o.reads) {
                    var prompt: [64]u32 = undefined;
                    for (prompt[0..length(user)], 0..) |*t, i| t.* = @intCast((i * 37 + 11 + 5 * user) % 96);
                    _ = mlx.mlx_array_free(try P.forward(m, slot, prompt[0..length(user)], 0, .last_row, null));
                } else {
                    const st = try P.start(m, slot);
                    st.n = length(user);
                    try st.hist.appendNTimes(st.gpa, 7, st.n);
                }
            }
            defer for (0..o.n + 2) |user| if (m.slots.contains(slotOf(user))) P.table.release_slot.?(m, slotOf(user));
            var users: [most_users]usize = undefined;
            for (users[0..o.n], 0..) |*u, i| u.* = i;
            for (0..count) |t| {
                if (t == leaves + 1) {
                    P.table.release_slot.?(m, slotOf(1));
                    std.mem.copyForwards(usize, users[1 .. o.n - 1], users[2..o.n]);
                    users[o.n - 1] = o.n;
                }
                if (t == 5) std.mem.swap(usize, &users[0], &users[1]);
                if (t == 7) next[users[0]] = (next[users[0]] + 1) % @min(o.vocab, 96);
                if (t == 9 or t == 10) {
                    const st = m.slots.get(slotOf(drafter)).?;
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(next[drafter..][0..1]), .slots = .of(&.{slotOf(drafter)}), .positions = .of(&.{@as(u32, @intCast(st.n))}), .accept_cap = 3, .suppress_mask = .{ .ctx = o.mask.ctx } };
                    var out: abi.ForwardOut = .{};
                    try testing.expect(P.drafter.step(m, &f, &out).isOk());
                    o.beside[r][t - 9] = out.round;
                    next[drafter] = out.round.next_token;
                }
                try o.step(r, m, t, users[0..o.n], &next);
            }
            o.tally[r] = m.slots.get(slotOf(0)).?.tally;
        }

        fn slotOf(user: usize) u32 {
            return @intCast(500 + user);
        }

        fn step(o: *@This(), r: usize, m: *P.Model, t: usize, users: []const usize, next: []u32) !void {
            const n = users.len;
            var slots: [most_users]u32 = undefined;
            var ids: [most_users]u32 = undefined;
            var pos: [most_users]u32 = undefined;
            for (users, 0..) |user, k| {
                slots[k] = slotOf(user);
                ids[k] = next[user];
                pos[k] = @intCast(m.slots.get(slots[k]).?.n);
            }
            var dice: Dice = .{ .users = users, .step = t, .mask = o.mask, .s = m.s, .rank = if (o.today) 0 else r };
            if (o.today) {
                const logits = try P.together(m, slots[0..n], ids[0..n], .last_row);
                defer _ = mlx.mlx_array_free(logits);
                var sc = dsv41.Scope.init(testing.allocator, m.s);
                defer sc.deinit();
                const rows = try sc.reshape(logits, &.{ @intCast(n), -1 });
                const got = try sc.astype(if (o.drawn) try sc.keep(try dice.throw(rows)) else try best(&sc, if (o.mask.ctx == null) rows else try sc.where(o.mask, try sc.f(-std.math.inf(f32)), rows)), .int32);
                try mlx.check(mlx.mlx_array_eval(got));
                for (users, (mlx.mlx_array_data_int32(got) orelse return error.NoData)[0..n]) |user, id| next[user] = @intCast(id);
            } else {
                const sampler: P.early.Sampler = .{ .ctx = &dice, .pick = &Dice.pick };
                var stops: [4096]u32 = undefined;
                for (stops[0..o.vocab], 0..) |*s, i| s.* = @intCast(i);
                var fs: [most_users]abi.Forward = undefined;
                var outs: [most_users]abi.ForwardOut = @splat(.{});
                for (fs[0..n], 0..) |*f, k| {
                    f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(ids[k..][0..1]), .slots = .of(slots[k..][0..1]), .positions = .of(pos[k..][0..1]), .accept_cap = 0, .suppress_mask = .{ .ctx = o.mask.ctx }, .settles_round = true };
                    if (t == 8 and k == 0) f.stop_ids = .of(stops[0..o.vocab]);
                    if (comptime P.early.groups) {
                        if (o.drawn) f.sampler = &sampler;
                        f.last = t == leaves and k == 1;
                    }
                }
                try testing.expect(P.drafter.step_group.?(m, &fs, &outs, @intCast(n)).isOk());
                if (o.drawn) try testing.expect(dice.calls > 0);
                for (users, outs[0..n], pos[0..n], ids[0..n]) |user, out, p, id| {
                    try testing.expect(out.round.position == p + 1 and out.round.n == 1 and out.round.rows == 1 and out.round.tokens[0] == id);
                    next[user] = out.round.next_token;
                }
                if (t == 8) try testing.expect(!m.together.there);
                if (o.exchanged and m.together.there) std.mem.swap(@TypeOf(m.together.begun.moved[0]), &m.together.begun.moved[0], &m.together.begun.moved[1]);
            }
            var sum = std.hash.Wyhash.init(t);
            for (users, slots[0..n], o.ids[r][t][0..n]) |user, slot, *id| {
                id.* = next[user];
                sum.update(std.mem.asBytes(&try draft_test.digest(m.mdl, m.slots.get(slot).?)));
            }
            o.left[r][t] = sum.final();
        }

        /// `rank`'s tokens, states and the drafter's rounds beside them are those of `want`.
        fn same(o: *const @This(), want: *const @This(), rank: usize) !void {
            try testing.expectEqualDeep(want.ids[rank], o.ids[rank]);
            try testing.expectEqualDeep(want.left[rank], o.left[rank]);
            try testing.expectEqualDeep(want.beside[rank], o.beside[rank]);
        }

        /// `same`, and the counts: every step begins, and those behind the start, the join, the new order, the other token, the stop and the
        /// second round of drafts take nothing. `begins`: the pack has layers to begin.
        fn expect(o: *const @This(), want: *const @This(), rank: usize, begins: bool) !void {
            try o.same(want, rank);
            const got = o.tally[rank];
            try testing.expectEqualDeep(P.early.Tally.Count{ .ran = count, .begun = if (begins) count - @as(u32, @intFromBool(o.n == 2)) else 0, .taken = if (begins) 6 else 0 }, got.group);
            try testing.expectEqual(0, got.again);
        }

        /// Each step on begun layers ran again, and leaves nothing begun to the next one.
        fn again(o: *const @This(), rank: usize) !void {
            try testing.expectEqualDeep(.{ 5, 5 }, .{ o.tally[rank].again, o.tally[rank].group.taken });
        }

        /// The words are not all one.
        fn lively(o: *const @This()) !void {
            var other: usize = 0;
            for (o.ids[0][1..], o.ids[0][0 .. count - 1]) |a, b| other += @intFromBool(!std.mem.eql(u32, a[0..o.n], b[0..o.n]));
            try testing.expect(other > count / 2);
        }
    };
}

/// The ranks of `cpuGroups`, without layers: the picks, who comes and goes, and rounds of drafts beside them.
pub fn cpu(comptime P: type, pair: *pair_test.Pair(P), mask: A) !void {
    if (comptime !P.early.groups) return;
    const blocked = [_]bool{ false, false, false, false, false, true, false, false };
    const own = mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_);
    defer _ = mlx.mlx_array_free(own);
    for ([_]usize{ 2, 4, 8, 16, 32 }) |n| for ([_]bool{ false, true }) |drawn| {
        errdefer std.debug.print("together: {d} users, drawn {}\n", .{ n, drawn });
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = drawn, .mask = if (drawn) own else .{ .ctx = null }, .vocab = 8, .reads = false };
        try pair.settle(&want);
        if (drawn) try want.lively();
        var got = want;
        got.today = false;
        try pair.settle(&got);
        for (0..2) |r| try got.expect(&want, r, false);
        try testing.expectEqualDeep(got.ids[0], got.ids[1]);
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    };
    try refused(P, pair, mask);
}

/// Drafters with a temperature, no draft left and no sampler of the host's draw by their own law, in a round. With the setting off everybody runs one.
fn refused(comptime P: type, pair: *pair_test.Pair(P), mask: A) !void {
    const m = pair.ranks[0];
    P.early.set(true);
    defer P.early.set(false);
    defer P.early.setTogether(false);
    const slots = [_]u32{ 500, 501 };
    for ([_]bool{ true, true, false }, [_]f32{ 0, 0.7, 0 }) |on, heat| {
        P.early.setTogether(on);
        var fs: [2]abi.Forward = undefined;
        var outs: [2]abi.ForwardOut = @splat(.{});
        for (&fs, &slots) |*f, *slot| {
            const st = try P.start(m, slot.*);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
            f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{2}), .slots = .of(slot[0..1]), .positions = .of(&.{1}), .accept_cap = 0, .suppress_mask = .{ .ctx = mask.ctx }, .draft_temperature = heat };
        }
        Group.begin(0);
        try testing.expect(P.drafter.step_group.?(m, &fs, &outs, 2).isOk());
        try testing.expectEqual(@as(u32, @intFromBool(on and heat == 0)), m.slots.get(500).?.tally.group.ran);
        for (slots) |slot| P.table.release_slot.?(m, slot);
    }
}

/// Two ranks, whose link needs a pass for each new call behind the first, so only small groups.
pub fn settled(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer late_rows.planted = .none;
    try testing.expectEqual(most, dsv41.aheadLayers(pair.ranks[0].mdl));
    for ([_]usize{ 2, 3 }, [_]bool{ false, true }) |n, drawn| {
        errdefer std.debug.print("together, a pair: {d} users, drawn {}\n", .{ n, drawn });
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = drawn, .vocab = pair.ranks[0].cfg.vocab_size };
        try pair.settle(&want);
        for ([_]bool{ false, true }) |stuck| {
            late_rows.planted = if (stuck) .stuck else .none;
            var got = want;
            got.today = false;
            try pair.settle(&got);
            for (0..2) |r| if (stuck) {
                try got.same(&want, r);
                try got.again(r);
            } else try got.expect(&want, r, true);
            try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
        }
    }
}

/// One rank and a link that runs with the GPU (`ahead_test.Echo`), so the begun layers wait behind the step's own. Then the faults.
pub fn lazy(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer P.early.host_waits = false;
    defer late_rows.planted = .none;
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = ahead_test.Echo.call(false), .all_gather = ahead_test.Echo.call(true) };
    const m = pair.ranks[0];
    try testing.expectEqual(most, dsv41.aheadLayers(m.mdl));
    const tables = m.mdl.engrams.len > 1;
    for ([_]usize{ 2, 4, 8, 16, 32 }) |n| for ([_]bool{ false, true }) |drawn| {
        errdefer std.debug.print("together, a link with the GPU: {d} users, drawn {}\n", .{ n, drawn });
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = drawn, .vocab = m.cfg.vocab_size };
        try want.run(0, m);
        for ([_]bool{ false, true }) |held| {
            P.early.host_waits = held;
            defer P.early.host_waits = false;
            var got = want;
            got.today = false;
            try got.run(0, m);
            try got.expect(&want, 0, true);
        }
        if (n > 4) continue;
        var bad = want;
        bad.today = false;
        bad.exchanged = true;
        try bad.run(0, m);
        if (std.meta.eql(bad.left[0], want.left[0])) return error.FaultNotSeen;
        if (!tables) continue;
        for ([_]@TypeOf(late_rows.planted){ .slow, .stuck, .exchanged, .old }) |plant| {
            late_rows.planted = plant;
            defer late_rows.planted = .none;
            errdefer std.debug.print("together, late rows: plant '{t}'\n", .{plant});
            var got = want;
            got.today = false;
            try got.run(0, m);
            switch (plant) {
                .slow => try got.expect(&want, 0, true),
                .stuck => {
                    try got.same(&want, 0);
                    try got.again(0);
                },
                else => if (std.meta.eql(got.left[0], want.left[0])) return error.FaultNotSeen,
            }
        }
    };
}
