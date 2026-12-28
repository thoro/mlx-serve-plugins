//! Draft rounds of the tiny model with the tiny drafter, called as the server calls them, against the same model decoding a token at a time.

const std = @import("std");
const kit = @import("mlx_serve");
const plugin = @import("../plugin.zig");
const reference = @import("reference_test.zig");
const fixture = @import("fixture.zig");
const drafter = @import("drafter.zig");
const start = @import("start.zig");
const fast = @import("fast/fast.zig");
const launch = @import("fast/launch.zig");
const five_test = @import("fast/five_test.zig");
const trunk = @import("trunk.zig");
const Pair = @import("pair_test.zig").Pair;

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const testing = std.testing;
const Bench = reference.Bench;
const Host = reference.Host;
const A = mlx.mlx_array;

const gpa = std.heap.c_allocator;
const hooks = plugin.table.spec.?.native_drafter.?;
const words = 256;
const depth = 7;

/// The only tokens with a logit other than zero, so that a drafter of random weights is right now and then. The host lets the model not say
/// the last; the one before it has the same place in the other rank's half of the vocabulary.
const spoken = [_]u8{ 40, banned + words / 2, banned };
const banned = 77;

/// Users with prompts as long; the second begins to pick groups within its answer, the third reads picks from the start. All but the first
/// three have calls only together, and all but the first four shorter answers.
const prompts = [_]usize{ 5, 27, 41, 1, 2, 3, 4, 6, 7, 8, 9, 13, 17, 23, 30, 38 } ++ [_]usize{ 25, 10, 11, 12, 31, 14, 15, 16, 18, 19, 20, 35, 22, 24, 1, 28 };
const answers = @as([4]usize, @splat(160)) ++ @as([28]usize, @splat(60));
const longest = 41 + 160;

/// What a user's text is when it is decoded a token at a time, and what the drafter guesses behind each of its tokens.
const Text = struct {
    ids: [longest]u32 = undefined,
    n: usize = 0,
    guesses: [longest][depth]u32 = undefined,
};

const Run = struct {
    b: *Bench,
    m: *plugin.Model,
    mask: A,
    /// How many of the users there are.
    users: usize,
    texts: [prompts.len]Text = @splat(.{}),
    caches: [prompts.len]kit.bases.trunk.Cache = undefined,
    next_slot: u32 = 0,
    slots: [prompts.len]u32 = @splat(0),
    /// The tokens each user's cache should hold.
    at: [prompts.len]usize = undefined,
    kept: usize = 0,
    refused: usize = 0,
    unlike: usize = 0,
    /// The rows of all blocks of the last call.
    rows: usize = 0,

    /// Gives user `u` a slot and an empty cache.
    fn enter(r: *Run, u: usize) !void {
        r.caches[u] = try reference.newCache();
        const c = &r.caches[u];
        c.slot = .{ .kv = &c.kv, .ssm = c.entries };
        r.next_slot += 1;
        r.slots[u] = r.next_slot;
        r.at[u] = prompts[u];
    }

    fn leave(r: *Run, u: usize) void {
        plugin.table.release_slot.?(r.m, r.slots[u]);
        r.caches[u].deinit();
    }

    fn end(r: *Run) void {
        for (0..r.users) |u| r.leave(u);
    }

    /// The rounds a group of all users still rests.
    fn rest(r: *Run) u32 {
        var most: u32 = 0;
        for (r.slots[0..r.users]) |slot| if (r.m.rounds.?.records.get(slot)) |x| {
            most = @max(most, x.rest);
        };
        return most;
    }

    /// Reads user `u`'s prompt, whose next token is known.
    fn prompt(r: *Run, u: usize) !void {
        const t = &r.texts[u];
        try testing.expectEqual(t.ids[prompts[u]], try r.say(u, t.ids[0..prompts[u]]));
    }

    /// The token user `u` says behind `ids`.
    fn say(r: *Run, u: usize, ids: []const u32) !u32 {
        var g = r.b.g.scope();
        defer g.deinit();
        return @intCast((try r.best(&g, try r.row(&g, u, ids)))[0]);
    }

    /// The last logits of a forward of `ids` as the server's serial path runs it, good as long as `g`.
    fn row(r: *Run, g: *ops.Graph, u: usize, ids: []const u32) !A {
        const c = &r.caches[u];
        var out: abi.ForwardOut = .{};
        if (!Host.served.forward(r.m, &.{
            .mode = if (ids.len == 1) .decode else .prefill,
            .rows = @intCast(ids.len),
            .tokens = .of(ids),
            .slots = .of(r.slots[u..][0..1]),
            .positions = .of(&.{@intCast(c.kv.step)}),
            .caches = .of(&.{c.slot.handle()}),
            .cache_ops = Host.real,
        }, &out).isOk()) return error.ForwardFailed;
        return g.adopt(.{ .ctx = out.logits.ctx });
    }

    /// The likeliest token the host allows of each row, good as long as `g`.
    fn best(r: *Run, g: *ops.Graph, logits: A) ![]const i32 {
        const ids = try g.astype(try g.argmax(try g.where(r.mask, try g.scalar(-std.math.inf(f32), .float32), logits), 1, false), .int32);
        try ops.eval(ids);
        return (mlx.mlx_array_data_int32(ids) orelse return error.NoData)[0..mlx.mlx_array_size(ids)];
    }

    /// Decodes all the texts a token at a time, `most` of each at most. The drafter is asked behind each, from what a forward of one row leaves.
    fn plain(r: *Run, most: usize) !void {
        for (r.texts[0..r.users], prompts[0..r.users], answers[0..r.users], 0..) |*t, from, answer, u| {
            try r.enter(u);
            defer r.leave(u);
            t.n = from + @min(answer, most);
            // Some text of the pack's words.
            for (t.ids[0..from], 0..) |*id, k| id.* = @intCast((k * 37 + from * 11) % 240);
            t.ids[from] = try r.say(u, t.ids[0..from]);
            for (from..t.n) |at| {
                try r.guess(u, at);
                if (at + 1 < t.n) t.ids[at + 1] = try r.say(u, t.ids[at..][0..1]);
            }
        }
    }

    /// How many drafts are begun ahead for user `u`.
    fn ahead(r: *Run, u: usize) c_int {
        const t = r.m.rounds.?.trails.get(r.slots[u]) orelse return 0;
        return if (t.begun) |x| ops.shape(x.made.ids)[1] else 0;
    }

    /// How many of the users `who` have drafts begun ahead.
    fn begun(r: *Run, who: []const usize) usize {
        var n: usize = 0;
        for (who) |u| n += @intFromBool(r.ahead(u) > 0);
        return n;
    }

    /// Puts what the users `who` will say in place of their drafts begun ahead, or what none can say, as many as there were, user `u` as
    /// sure of all as `sure[u % sure.len]`.
    fn tell(r: *Run, who: []const usize, sure: []const f32, wrong: bool) !void {
        for (who) |u| {
            const trail = r.m.rounds.?.trails.getPtr(r.slots[u]) orelse return error.NothingBegun;
            const x = if (trail.begun) |*x| x else return error.NothingBegun;
            const n = r.ahead(u);
            var ids: [depth]i32 = @splat(banned);
            if (!wrong) for (&ids, r.texts[u].ids[r.at[u] + 1 ..][0..depth]) |*o, id| {
                o.* = @intCast(id);
            };
            const says: [depth]f32 = @splat(sure[u % sure.len]);
            var g = r.b.g.scope();
            defer g.deinit();
            for ([_]A{ x.made.ids, x.made.sure }) |y| _ = mlx.mlx_array_free(y);
            x.row = 0;
            x.made = .{ .ids = g.escape(try g.fromSlice(i32, ids[0..@intCast(n)], &.{ 1, n })), .sure = g.escape(try g.fromSlice(f32, says[0..@intCast(n)], &.{ 1, n })) };
        }
    }

    /// User `u` decodes a token without drafts.
    fn stepPlain(r: *Run, u: usize) !void {
        const t = &r.texts[u];
        try testing.expectEqual(t.ids[r.at[u] + 1], try r.say(u, t.ids[r.at[u]..][0..1]));
        r.at[u] += 1;
    }

    /// Every request has so much good in its past that no group rests.
    fn trust(r: *Run) !void {
        const own = &r.m.rounds.?;
        for (r.slots[0..r.users]) |slot| try own.records.put(own.a, slot, .{ .gain = .{ .read = 4e6, .kept = 3e6, .rounds = 1e6 } });
    }

    /// One call of the host, checked and committed; false where the plugin refused it.
    fn play(r: *Run, c: Call) !bool {
        const n = c.who.len;
        var tokens: [prompts.len][1]u32 = undefined;
        var positions: [prompts.len][1]u32 = undefined;
        var handles: [prompts.len][1]abi.Handle = undefined;
        var fs: [prompts.len]abi.Forward = undefined;
        var outs: [prompts.len]abi.ForwardOut = @splat(.{});
        var slots: [prompts.len]u32 = undefined;
        var copies: [prompts.len][16]u32 = undefined;
        const stops: []const u32 = if (c.stop) |*s| s[0..1] else &.{};
        for (c.who, fs[0..n], 0..) |u, *f, i| {
            tokens[i] = .{r.texts[u].ids[r.at[u]]};
            positions[i] = .{@intCast(r.at[u])};
            handles[i] = .{r.caches[u].slot.handle()};
            slots[i] = r.slots[u];
            f.* = .{
                .mode = .verify,
                .rows = 1,
                .tokens = .of(&tokens[i]),
                .slots = .of(slots[i..][0..1]),
                .positions = .of(&positions[i]),
                .caches = .of(&handles[i]),
                .cache_ops = Host.real,
                .accept_cap = c.cap,
                .suppress_mask = .{ .ctx = r.mask.ctx },
                .stop_ids = .of(stops),
                .round_ms = .of(c.ms),
                .draft_temperature = if (c.split) 1 else 0,
                .settles_round = true,
            };
        }
        if (c.copied > 0) for (c.who[0..c.copying], fs[0..c.copying], copies[0..c.copying]) |u, *f, *copy| {
            f.accept_cap = 31;
            @memcpy(copy[0..c.copied], r.texts[u].ids[r.at[u] + 1 ..][0..c.copied]);
            if (c.copied > 4) copy[4] ^= 1;
            f.draft_ids = .of(copy[0..c.copied]);
        };
        if (c.mute) fs[0].accept_cap = 0;
        if (c.told.len > 0) for (c.who) |u| if (u != c.joins) try r.tell(&.{u}, &.{c.told[u % c.told.len]}, c.wrong);
        const v = if (c.split) hooks.verify_group.?(r.m, &fs, &outs, @intCast(n)) else if (n == 1) hooks.step(r.m, &fs[0], &outs[0]) else hooks.step_group.?(r.m, &fs, &outs, @intCast(n));
        if (!v.isOk()) {
            try testing.expect(v.code == .failed);
            return false;
        }

        var agreed: [prompts.len]u32 = undefined;
        r.rows = 0;
        for (c.who, fs[0..n], outs[0..n], agreed[0..n]) |u, *f, *out, *k| {
            const text = r.texts[u].ids[r.at[u]..r.texts[u].n];
            const own = (c.told.len == 0 and !c.wrong) or u == c.joins;
            const guessed: []const u32 = if (f.draft_ids.len > 0) f.draft_ids.slice() else if (own) r.texts[u].guesses[r.at[u]][0..@min(depth, f.accept_cap)] else if (c.wrong) &@as([depth]u32, @splat(banned)) else text[1..][0..@min(depth, f.accept_cap)];
            const most = for (guessed, 0..) |id, i| {
                if (std.mem.indexOfScalar(u32, stops, id) != null) break i;
            } else guessed.len;
            const usable = out.round.rows - 1;
            r.rows += out.round.rows;
            try testing.expect(usable <= most);
            // Of one request all are read, unless the host has timed what they cost.
            if (n == 1 and c.ms.len == 0) try testing.expectEqual(most, usable);
            if (c.reads) |want| try testing.expectEqual(want, usable);
            r.unlike += @intFromBool(out.round.rows != outs[0].round.rows);
            k.* = 0;
            while (k.* < usable and guessed[k.*] == text[1 + k.*]) k.* += 1;
            if (f.draft_ids.len == 0) {
                r.kept += k.*;
                r.refused += usable - k.*;
            }
            if (c.split) {
                var g = r.b.g.scope();
                defer g.deinit();
                try testing.expectEqual(1 + usable, out.round.n);
                try testing.expectEqualSlices(u32, guessed[0..usable], out.round.tokens[1..out.round.n]);
                const said = try r.best(&g, try g.adopt(.{ .ctx = out.logits.ctx }));
                try testing.expectEqual(out.round.n, said.len);
                for (said[0 .. k.* + 1], text[1..][0 .. k.* + 1]) |id, want| try testing.expectEqual(want, @as(u32, @intCast(id)));
            } else {
                try testing.expectEqual(k.*, out.round.accepted);
                try testing.expectEqual(k.* + 1, out.round.n);
                try testing.expectEqual(text[k.* + 1], out.round.next_token);
            }
            try testing.expectEqualSlices(u32, text[0 .. k.* + 1], out.round.tokens[0 .. k.* + 1]);
        }
        if (c.split) try testing.expect(hooks.finish_group.?(r.m, &slots, &agreed, &outs, @intCast(n)).isOk());
        for (c.who, outs[0..n], agreed[0..n]) |u, *out, k| {
            r.at[u] += 1 + k;
            try testing.expectEqual(r.at[u], out.round.position);
            for (r.caches[u].kv.entries) |*e| try testing.expect(e.offset >= r.at[u]);
            try r.caches[u].kv.truncate(r.at[u], r.b.g.s);
        }
        return true;
    }

    /// The drafts behind the first `at` tokens, which the cache holds.
    fn guess(r: *Run, u: usize, at: usize) !void {
        var g = r.b.g.scope();
        defer g.deinit();
        const own = &r.m.rounds.?;
        const trail = own.trails.get(r.slots[u]).?;
        var history: [2]A = undefined;
        for (&history, own.d.facts.targets, trail.picks) |*h, layer, p| {
            const kv = r.caches[u].kv.entries[layer].key_view;
            const sh = ops.shape(kv);
            const picks = if (p) |x| try g.sliceAxis(x, 0, ops.shape(x)[0] - 1, ops.shape(x)[0]) else null;
            h.* = try drafter.history(&g, try g.reshape(kv, &.{ sh[2], sh[3] }), picks, @intCast(at));
        }
        const rows = ops.shape(trail.hidden)[0];
        const got = try drafter.draft(&own.d, &own.t, &g, &.{.{
            .past = @intCast(at),
            .hidden = try g.sliceAxis(trail.hidden, 0, rows - 1, rows),
            .history = &history,
        }}, try g.fromSlice(i32, &.{@intCast(r.texts[u].ids[at])}, &.{1}), depth);
        try ops.eval(got.ids);
        for (&r.texts[u].guesses[at], (mlx.mlx_array_data_int32(got.ids) orelse return error.NoData)[0..depth]) |*o, id| o.* = @intCast(id);
    }
};

/// One call of the host: rounds for the users `who`.
const Call = struct {
    who: []const usize,
    cap: u32 = depth,
    /// The host copies this many tokens for each of the first `copying` users, all but the fifth right.
    copied: usize = 0,
    copying: usize = 1,
    /// The host lets the first user have no drafts.
    mute: bool = false,
    /// This user has no drafts begun ahead, so nothing is told for it: it reads the drafter's own.
    joins: ?usize = null,
    stop: ?u32 = null,
    /// The host accepts the drafts itself.
    split: bool = false,
    /// The drafts begun behind the round before are changed for what the model will say, and the drafter is as sure of them: this round
    /// reads those.
    told: []const f32 = &.{},
    /// They are changed for a token that nobody says.
    wrong: bool = false,
    /// What the host has timed.
    ms: []const f32 = &.{},
    /// The drafts the round must read of each user, where the test can say.
    reads: ?u32 = null,
};

const everyone = blk: {
    var out: [prompts.len]usize = undefined;
    for (&out, 0..) |*u, i| u.* = i;
    break :blk out;
};
const all = everyone[0..16];

const calls = [_]Call{
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{0} },
    .{ .who = &.{ 2, 1 }, .cap = 3 },
    .{ .who = &.{1} },
    .{ .who = &.{1} },
    .{ .who = &.{ 1, 0, 2 }, .copied = 9 },
    .{ .who = &.{ 1, 0, 2 }, .split = true },
    .{ .who = &.{ 0, 2 }, .stop = spoken[0] },
    .{ .who = &.{ 0, 2 }, .stop = spoken[1], .split = true },
    .{ .who = &.{2}, .copied = 12 },
    .{ .who = &.{2}, .cap = 0 },
    .{ .who = &.{2} },
    .{ .who = &.{ 0, 1, 2 }, .split = true, .copied = 3 },
    .{ .who = &.{0}, .split = true },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 2, 0 }, .told = &.{1} },
    .{ .who = &.{ 0, 2 }, .told = &.{1}, .split = true },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 2, 1, 0 }, .told = &.{1}, .stop = spoken[0] },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 0, 1, 2 }, .told = &.{1}, .stop = spoken[1], .split = true },
    // One request goes by what the host has timed, if it has.
    .{ .who = &.{0} },
    .{ .who = &.{0}, .told = &.{1}, .ms = &.{ 10, 11, 12, 13, 14, 15, 16, 17 }, .reads = depth },
    .{ .who = &.{0}, .told = &.{1}, .ms = &.{ 10, 30, 50, 70, 90, 110, 130, 150 }, .reads = 0 },
    .{ .who = &.{0}, .told = &.{1}, .ms = &.{ 10, 11, 12, 100, 110, 120, 130, 140 }, .reads = 2 },
    // The most rows a round reads, then unlike ones.
    .{ .who = all },
    .{ .who = all, .told = &.{1}, .reads = depth },
    .{ .who = all, .split = true },
    .{ .who = all },
    .{ .who = all, .told = &.{ 0.99, 0.03, 0.6 } },
    .{ .who = all, .copied = 14 },
    .{ .who = &.{ 1, 0, 2 } },
    .{ .who = &.{ 1, 0, 2 }, .told = &.{ 0.99, 0.03, 0.6 }, .split = true },
};

/// The tiny model with the rigged head and drafter, the texts of the first `users` decoded, `most` tokens of each at most, and their prompts
/// read. `r` stays where it is: its caches' handles point into it.
fn open(r: *Run, b: *Bench, users: usize, most: usize) !void {
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    const w = &m.base.weights;
    const tp = m.base.tp;
    const rows = @divExact(words, @as(usize, tp.world_size));
    const head = try gpa.alloc(f32, words * 64);
    defer gpa.free(head);
    @memset(head, 0);
    var heard: [words]f32 = @splat(0);
    for (spoken) |id| {
        fixture.fill(&.{id}, head[@as(usize, id) * 64 ..][0..64]);
        heard[id] = 1;
    }
    // Seldom the likeliest: a guess of it is always wrong.
    for (head[banned * 64 ..][0..64]) |*x| x.* /= 4;
    heard[banned] = 0;
    w.head.w = try b.g.fromSlice(f32, head[tp.rank * rows * 64 ..][0 .. rows * 64], &.{ @intCast(rows), 64 });
    // The driver shows its cache calls in a forward of its own.
    var first = try reference.newCache();
    defer first.deinit();
    _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
    m.rounds.?.t.head = w.head;
    const d = &m.rounds.?.d;
    d.correction.out.w = try b.g.mul(d.correction.out.w, try b.g.fromSlice(f32, heard[tp.rank * rows ..][0..rows], &.{ @intCast(rows), 1 }));
    // Rank 1 is less sure of the same drafts: how many rows a round reads must be rank 0's to say.
    if (tp.rank == 1) d.sure[0] = try b.g.mulScalar(d.sure[0], 0.2);

    var mask: [words]bool = @splat(false);
    mask[banned] = true;
    r.* = .{ .b = b, .m = m, .mask = try b.g.fromSlice(bool, &mask, &.{words}), .users = users };
    try r.plain(most);
    for (0..users) |u| try r.enter(u);
    for (0..users) |u| try r.prompt(u);
}

fn rounds(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, all.len, 120);
    defer r.end();
    // Every call reads drafts.
    try r.trust();
    for (calls) |c| try testing.expect(try r.play(c));
    try testing.expect(r.kept > 0 and r.refused > 0 and r.unlike > 0);
    // Behind a plain step the first round begins no drafts, the next one does.
    try r.stepPlain(1);
    for (0..2) |begun| {
        try testing.expect(try r.play(.{ .who = &.{1} }));
        try testing.expectEqual(begun, r.begun(&.{1}));
    }
}

/// More requests than a kernel reads the caches of in one call, while they come and go.
fn crowd(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, everyone.len, 50);
    defer r.end();
    try r.trust();
    // The more there are, the fewer drafts each has; sure ones fill the round.
    for ([_]usize{ 17, 24, 32 }) |n| {
        const who = everyone[0..n];
        for ([_]bool{ true, false }) |split| try testing.expect(try r.play(.{ .who = who, .split = split }));
        for (who) |u| try testing.expectEqual(@min(depth, 128 / n), r.ahead(u));
        try testing.expect(try r.play(.{ .who = who, .told = &.{1} }));
        try testing.expectEqual(n + n * @min(depth, 128 / n), r.rows);
    }
    // Copies are longer than the drafter's blocks: with them a round reads as many rows as it may.
    try testing.expect(try r.play(.{ .who = &everyone, .told = &.{1}, .copied = 15, .copying = 12 }));
    try testing.expect(r.rows >= 192);
    // Twelve leave: the short blocks begun for all are read by the others. Then they are back, with drafts from two rounds.
    try r.tell(everyone[12..], &.{1}, true);
    try testing.expect(try r.play(.{ .who = everyone[12..], .wrong = true, .reads = 4 }));
    try testing.expectEqual(everyone.len, r.begun(&everyone));
    try testing.expect(try r.play(.{ .who = &everyone }));
    // One without drafts among 31 others, and beside them.
    try testing.expect(try r.play(.{ .who = &everyone, .mute = true }));
    try testing.expect(try r.play(.{ .who = &everyone, .mute = true, .split = true }));
    try testing.expect(try r.play(.{ .who = everyone[1..] }));
    try r.stepPlain(0);
    try testing.expectEqual(31, r.begun(everyone[1..]));
    try testing.expect(try r.play(.{ .who = everyone[1..], .told = &.{1}, .wrong = true }));
    try testing.expectEqual(31 + 31 * 4, r.rows);
    try testing.expect(try r.play(.{ .who = &everyone, .copied = 9 }));
    try testing.expect(r.kept > 0 and r.refused > 0 and r.unlike > 0);
}

/// Two groups that take turns beside one request that decodes plain: each reads the drafts begun for it.
fn keeps(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 5, 120);
    defer r.end();
    try r.trust();
    const groups = [_][]const usize{ &.{ 0, 1 }, &.{ 3, 2 } };
    for (groups) |who| try testing.expect(try r.play(.{ .who = who }));
    // Wrong drafts are read as they are, so none were made anew; then the drafter's own must be what it guesses for one alone.
    for ([_]bool{ true, false, true, false }) |wrong| {
        if (wrong) for (groups) |who| try r.tell(who, &.{1}, true);
        try r.stepPlain(4);
        for (groups) |who| {
            try testing.expectEqual(2, r.begun(who));
            try testing.expect(try r.play(.{ .who = who, .wrong = wrong, .reads = if (wrong) depth else null, .split = !wrong }));
            if (!wrong) try testing.expect(try r.play(.{ .who = who }));
        }
    }
    // One of each group: their drafts lie in unlike arrays.
    try r.tell(&.{ 1, 2 }, &.{1}, true);
    try testing.expect(try r.play(.{ .who = &.{ 1, 2 }, .wrong = true, .reads = depth }));
    // A copy that stays whole goes on, so no drafts are begun for it; the next round drafts for that request alone. Behind a refused token some are.
    try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .copied = 3 }));
    try testing.expectEqual(0, r.begun(&.{0}));
    try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .told = &.{1}, .wrong = true, .joins = 0 }));
    try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .copied = 9 }));
    try testing.expectEqual(2, r.begun(&.{ 0, 1 }));
    // One that decoded plain joins, and the others keep their drafts.
    try testing.expect(try r.play(.{ .who = &.{ 0, 4, 1 }, .told = &.{1}, .wrong = true, .joins = 4, .split = true }));
    try testing.expectEqual(0, r.begun(&.{ 0, 4, 1 }));
    // One leaves behind drafts begun for it, and the next request in its slot finds none.
    try testing.expectEqual(1, r.begun(&.{3}));
    const slot = r.slots[3];
    r.leave(3);
    try testing.expectEqual(0, r.begun(&.{3}));
    try r.enter(3);
    r.slots[3] = slot;
    try r.prompt(3);
    try testing.expectEqual(0, r.begun(&.{3}));
    try testing.expect(try r.play(.{ .who = &.{ 2, 3 }, .split = true }));
}

/// Drafts that are always wrong, then always right, behind a group's first round, which reads the drafter's own.
fn rests(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 4, 160);
    defer r.end();
    const own = &r.m.rounds.?;
    try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 } }));
    // Who comes or goes at the switch changes nothing for the others: the trial is for one more.
    for ([_][]const usize{ &.{ 0, 1, 2 }, &.{ 2, 0, 3, 1 } }, [_][]const usize{ &.{ 0, 2, 1 }, &.{ 3, 0, 1, 2 } }) |drafting, resting| {
        var tries: usize = 0;
        while (r.rest() == 0) : (tries += 1) {
            const begun = r.begun(drafting);
            try testing.expect(begun > 0 and tries < 8);
            try testing.expect(try r.play(.{ .who = drafting, .told = if (begun == drafting.len) &.{0.9} else &.{}, .wrong = begun == drafting.len }));
        }
        while (r.rest() > 0) {
            try testing.expectEqual(0, r.begun(resting));
            // Sampled rounds rest and count too. Only a greedy one begins drafts for the round behind it.
            try testing.expect(try r.play(.{ .who = resting, .reads = 0, .split = r.rest() % 2 == 0 }));
            if (own.records.get(r.slots[0]).?.rest != 16) continue;
            // One alone reads drafts all the same, and a group the host's copies.
            try testing.expect(try r.play(.{ .who = &.{1}, .reads = depth }));
            const at = r.at[0];
            try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .copied = 3 }));
            try testing.expectEqual(at + 4, r.at[0]);
            try testing.expectEqual(15, own.records.get(r.slots[0]).?.rest);
        }
    }
    for (0..4) |_| try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 }, .told = &.{1}, .reads = depth }));
    try testing.expectEqual(0, own.records.get(r.slots[0]).?.rest);
}

/// Which layers of one cache were appended to, in order.
const Appends = struct {
    var inner: *const abi.CacheOps = undefined;
    /// Not a local: the other rank may still hold it when this one goes on.
    var table: abi.CacheOps = undefined;
    var watched: abi.Handle = undefined;
    var layers: [32]u32 = undefined;
    var n: usize = 0;

    fn note(cache: abi.Handle, layer: u32) void {
        if (cache != watched or n == layers.len) return;
        layers[n] = layer;
        n += 1;
    }

    fn append(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        note(cache, layer);
        return inner.append(cache, layer, k, v, keep, s, out);
    }

    fn appendRing(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, window: u32, ring: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        note(cache, layer);
        return inner.append_ring(cache, layer, k, v, keep, window, ring, s, out);
    }
};

/// What `steps` leaves of each rank: the users' caches, and the first user's count of its plain steps at the end of each part.
const Left = struct {
    var caches: [2]u64 = undefined;
    var tallies: [2][7]start.Tally = undefined;
    /// What the drafter would have read behind the plain steps before its first drafts: the target's row and its layers' picks.
    var trails: [2]u64 = undefined;

    fn trail(r: *Run, h: *std.hash.Wyhash) !void {
        const t = r.m.rounds.?.trails.get(r.slots[0]) orelse return error.NoTrail;
        var g = r.b.g.scope();
        defer g.deinit();
        for ([_]?A{ t.hidden, t.picks[0], t.picks[1] }) |x| {
            h.update(&.{@intFromBool(x != null)});
            const rows = try g.contiguous(x orelse continue);
            try ops.eval(rows);
            h.update((mlx.mlx_array_data_uint8(rows) orelse return error.NoData)[0 .. mlx.mlx_array_size(rows) * mlx.mlx_array_itemsize(rows)]);
        }
    }

    /// How many layers the steps began early.
    var layers: [2]u32 = undefined;

    fn hash(r: *Run) !u64 {
        var h: std.hash.Wyhash = .init(0);
        var g = r.b.g.scope();
        defer g.deinit();
        for (r.caches[0..r.users]) |*c| for (c.kv.entries) |*e| for ([_]A{ e.keys, e.values }) |x| {
            // The drafter's layers have none before its first pass.
            h.update(&.{@intFromBool(x.ctx != null)});
            if (x.ctx == null) continue;
            const sh = ops.shape(x);
            const rows = try g.contiguous(try g.slice(x, &.{ 0, 0, 0, 0 }, &.{ sh[0], sh[1], @intCast(e.offset - e.base), sh[3] }));
            try ops.eval(rows);
            h.update(std.mem.asBytes(&e.offset));
            h.update((mlx.mlx_array_data_uint8(rows) orelse return error.NoData)[0 .. mlx.mlx_array_size(rows) * mlx.mlx_array_itemsize(rows)]);
        };
        return h.final();
    }
};

/// The counts of user `u`'s plain steps alone.
fn counts(r: *Run, u: usize) start.Tally {
    const t = (r.m.rounds.?.records.get(r.slots[u]) orelse return .{}).tally;
    return .{ .steps = t.steps, .begun = t.begun, .taken = t.taken };
}

fn layersOf(r: *Run, u: usize) u32 {
    return if (r.m.rounds.?.records.get(r.slots[u])) |x| x.tally.layers else 0;
}

/// The token behind `id` at user `u`'s end, by a step of the plugin's or by a plain forward. The cache is cut back.
fn behind(r: *Run, u: usize, id: u32, steps_it: bool) !u32 {
    const said = if (steps_it) try stepped(r, u, id) else try r.say(u, &.{id});
    try r.caches[u].kv.truncate(r.at[u], r.b.g.s);
    return said;
}

/// `behind` a step of the plugin's, and user `u` goes on from there.
fn next(r: *Run, u: usize, id: u32) !u32 {
    return nextOf(r, u, id, null);
}

fn nextOf(r: *Run, u: usize, id: u32, dice: ?*Dice) !u32 {
    const said = try steppedOf(r, u, id, dice);
    r.at[u] += 1;
    try r.caches[u].kv.truncate(r.at[u], r.b.g.s);
    return said;
}

fn stepped(r: *Run, u: usize, id: u32) !u32 {
    return steppedOf(r, u, id, null);
}

fn steppedOf(r: *Run, u: usize, id: u32, dice: ?*Dice) !u32 {
    var out: abi.ForwardOut = .{};
    var f: abi.Forward = .{
        .mode = .decode,
        .rows = 1,
        .tokens = .of(&.{id}),
        .slots = .of(r.slots[u..][0..1]),
        .positions = .of(&.{@intCast(r.at[u])}),
        .caches = .of(&.{r.caches[u].slot.handle()}),
        .cache_ops = Host.real,
        .suppress_mask = .{ .ctx = r.mask.ctx },
        .settles_round = true,
    };
    if (comptime start.samples) if (dice) |d| {
        f.sampler = &.{ .ctx = d, .pick = &Dice.pick };
        try testing.expect(hooks.step(r.m, &f, &out).isOk());
        return out.round.next_token;
    };
    try testing.expect(hooks.step(r.m, &f, &out).isOk());
    return out.round.next_token;
}

/// A sampler like the server's: its mask, a temperature, a key of its own for each draw. As the server's on rank 1 it only names the least
/// likely token.
const Dice = struct {
    mask: A,
    s: mlx.mlx_stream,
    rank: u32,
    draws: u64 = 0,

    /// The draw from `logits`, by whoever asks.
    fn throw(d: *Dice, g: *ops.Graph, logits: A) !A {
        const row = try g.where(d.mask, try g.scalar(-std.math.inf(f32), .float32), try g.reshape(logits, &.{ 1, -1 }));
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, 7 + d.draws));
        d.draws += 1;
        var id = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_categorical(&id, try g.mulScalar(row, 1.0 / 0.7), -1, try g.adopt(key), d.s));
        return g.adopt(id);
    }

    /// The serial path's token: `throw`, waited for.
    fn read(d: *Dice, g: *ops.Graph, logits: A) !u32 {
        const x = try g.astype(try d.throw(g, logits), .int32);
        try ops.eval(x);
        return @intCast((mlx.mlx_array_data_int32(x) orelse return error.NoData)[0]);
    }

    fn pick(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
        const d: *Dice = @ptrCast(@alignCast(ctx));
        const x: A = .{ .ctx = logits.ctx };
        if (mlx.arrayIsAvailable(x)) return .refuse(.failed, "the step waited for its logits");
        var g: ops.Graph = .init(gpa, d.s);
        defer g.deinit();
        const got = (if (d.rank == 0) d.throw(&g, x) else g.argmax(g.mulScalar(x, -1) catch return .refuse(.failed, "rank 1"), -1, false)) catch |e| return .named(.failed, @errorName(e));
        id.* = .{ .ctx = g.escape(got).ctx };
        return .ok;
    }
};

/// What a job of `Drawn` runs, and what each rank saw.
const Drawn = struct {
    const n = 40;
    var sampled: bool = true;
    /// Rank 1 is not set to begin plain steps.
    var parted: bool = false;
    var tallies: [2]start.Tally = undefined;

    /// One request token by token as the server's serial path runs it, then again by the plugin's steps: the same words and caches.
    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 2, 40);
        defer r.end();
        const rank = r.m.base.tp.rank;
        var want: [n]u32 = undefined;
        var caches: u64 = undefined;
        for (0..2) |k| {
            if (k == 1) {
                r.leave(0);
                try r.enter(0);
                try r.prompt(0);
            }
            // The serial path draws on rank 0 alone too, but here nobody sends rank 1 the token.
            var dice: Dice = .{ .mask = r.mask, .s = b.g.s, .rank = if (k == 0) 0 else rank };
            var id = r.texts[0].ids[prompts[0]];
            for (&want) |*w| {
                if (parted) start.set(rank == 0);
                if (k == 1) {
                    id = try nextOf(&r, 0, id, if (sampled) &dice else null);
                    try testing.expectEqual(w.*, id);
                    continue;
                }
                var g = r.b.g.scope();
                defer g.deinit();
                const row = try r.row(&g, 0, &.{id});
                id = if (sampled) try dice.read(&g, row) else @intCast((try r.best(&g, row))[0]);
                r.at[0] += 1;
                w.* = id;
            }
            if (k == 0) caches = try Left.hash(&r) else try testing.expectEqual(caches, try Left.hash(&r));
        }
        tallies[rank] = counts(&r, 0);
        var unlikes: usize = 0;
        for (want[1..], want[0 .. n - 1]) |x, y| unlikes += @intFromBool(x != y);
        if (sampled) try testing.expect(unlikes > n / 2);
    }
};

/// Plain steps that the plugin runs itself, and all that can come in place of the one it has begun. Each token is checked by `play`.
fn steps(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 3, 160);
    defer r.end();
    const own = &r.m.rounds.?;
    const rank = r.m.base.tp.rank;
    const left = &Left.tallies[rank];
    const tally = struct {
        fn of(x: *Run) start.Tally {
            return counts(x, 0);
        }
    }.of;
    const alone: Call = .{ .who = &.{0}, .cap = 0 };
    // Past the window's rows, and past where the indexed layers begin to pick groups.
    var read: std.hash.Wyhash = .init(0);
    for (0..48) |_| {
        try testing.expect(try r.play(alone));
        try Left.trail(&r, &read);
    }
    // The last of them picked groups in both layers.
    for (own.trails.get(r.slots[0]).?.picks) |x| try testing.expect(x != null);
    left[0] = tally(&r);
    Left.layers[rank] = layersOf(&r, 0);
    // What the step in the middle of them appends to, in order.
    if (rank == 0) {
        const real = Host.real.?;
        Appends.table = real.*;
        Appends.table.append = &Appends.append;
        Appends.table.append_ring = &Appends.appendRing;
        Appends.inner = real;
        Appends.watched = r.caches[0].slot.handle();
        Appends.n = 0;
        Host.real = &Appends.table;
        defer Host.real = real;
        try testing.expect(try r.play(alone));
    } else try testing.expect(try r.play(alone));
    // A second user's step, then a step of both together.
    try testing.expect(try r.play(.{ .who = &.{1}, .cap = 0 }));
    for (0..2) |_| try testing.expect(try r.play(alone));
    try testing.expect(try r.play(.{ .who = &.{ 1, 0 }, .cap = 0 }));
    for (0..2) |_| try testing.expect(try r.play(alone));
    left[1] = tally(&r);
    // A plain forward, as a server without the hook runs it.
    try r.stepPlain(0);
    for (0..2) |_| try testing.expect(try r.play(alone));
    try Left.trail(&r, &read);
    Left.trails[rank] = read.final();
    left[2] = tally(&r);
    // The request drafts from here on, its first drafts from what a plain step left; then it rests again.
    for (0..3) |_| try testing.expect(try r.play(.{ .who = &.{0} }));
    for (0..2) |_| try testing.expect(try r.play(alone));
    left[3] = tally(&r);
    // A stop: nothing is held for a step that does not come. A host that goes on all the same gets its token.
    try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0, .stop = r.texts[0].ids[r.at[0] + 1] }));
    try testing.expect(own.begun == null);
    for (0..2) |_| try testing.expect(try r.play(alone));
    left[4] = tally(&r);
    // Other tokens than the one that was picked.
    for ([_]u32{ 3, 90, 200 }) |id| {
        if (id == r.texts[0].ids[r.at[0]]) continue;
        try testing.expect(try r.play(alone));
        const got = try behind(&r, 0, id, true);
        try testing.expectEqual(try behind(&r, 0, id, false), got);
    }
    left[5] = tally(&r);
    // Cancelled with a step begun, and the slot's next request.
    try testing.expect(try r.play(alone));
    r.leave(0);
    try testing.expect(own.begun == null);
    try r.enter(0);
    try r.prompt(0);
    for (0..5) |_| try testing.expect(try r.play(alone));
    left[6] = tally(&r);
    Left.caches[rank] = try Left.hash(&r);
}

/// The host's rank is set to begin plain steps, the other is not. The host then asks for plain steps, whose drafts nobody would read.
fn unlike(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 2, 40);
    defer r.end();
    const rank = r.m.base.tp.rank;
    for (0..6) |_| {
        start.set(rank == 0);
        if (rank == 0) try testing.expect(hooks.plain_rounds.?(r.m));
        try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
        try testing.expectEqual(0, r.ahead(0));
    }
    try testing.expectEqual(false, r.m.rounds.?.alike.?);
    try testing.expectEqual(0, r.m.rounds.?.records.get(r.slots[0]).?.tally.steps);
}

/// A long text whose plain steps let the windows' ring caches drop rows.
const Wraps = struct {
    const n_steps = 24;
    var said: [2][n_steps]u32 = undefined;
    var caches: [2]u64 = undefined;
    var ran: [2]start.Tally = undefined;
    var layers: [2]u32 = undefined;

    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 1, 2);
        defer r.end();
        r.leave(0);
        try r.enter(0);
        const c = &r.caches[0];
        const entry = &c.kv.entries[2];
        const rank = r.m.base.tp.rank;
        var ids: [1024]u32 = undefined;
        for (&ids, 0..) |*id, k| id.* = @intCast((k * 37 + 11) % 240);
        var id: u32 = undefined;
        for ([_]usize{ 1024, 1024, 100 }) |n| id = try r.say(0, ids[0..n]);
        // Up to ten rows before the buffer is full.
        const free = @as(usize, @intCast(ops.shape(entry.keys)[2])) - (entry.offset - entry.base);
        if (free > 10) id = try r.say(0, ids[0..@min(free - 10, ids.len)]);
        r.at[0] = c.kv.step;
        const before = entry.base;
        for (&said[rank]) |*o| {
            id = try next(&r, 0, id);
            o.* = id;
        }
        try testing.expect(entry.base > before);
        Wraps.caches[rank] = try Left.hash(&r);
        ran[rank] = counts(&r, 0);
        Wraps.layers[rank] = layersOf(&r, 0);
    }
};

/// The plugin's forward, which fails once it has written its caches.
fn breaksOff(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const v = Host.served.forward(m, f, out);
    if (!v.isOk()) return v;
    for ([_]*abi.Array{ &out.hidden, &out.logits }) |x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
        x.* = .{};
    }
    return .refuse(.failed, "broken off by the test");
}

fn broken(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 3, 120);
    defer r.end();
    const own = &r.m.rounds.?;
    for ([_]bool{ false, true }) |split| {
        try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 } }));
        const held = own.forward;
        own.forward = &breaksOff;
        try testing.expect(!try r.play(.{ .who = &.{ 0, 1 }, .split = split }));
        own.forward = held;
        // Rows no text has are in their caches: no round follows for them, in whatever company, and none that a rank could wait in.
        try testing.expect(r.caches[0].kv.entries[0].offset > r.at[0]);
        try testing.expect(!try r.play(.{ .who = &.{0} }));
        try testing.expect(!try r.play(.{ .who = &.{ 2, 1 } }));
        try testing.expect(!try r.play(.{ .who = &.{ 0, 1 }, .split = true }));
        // Who was not in it goes on.
        try testing.expect(try r.play(.{ .who = &.{2} }));
        // So does who begins again.
        for (0..2) |u| {
            r.leave(u);
            try r.enter(u);
            try r.prompt(u);
        }
        try r.trust();
        try testing.expect(try r.play(.{ .who = &.{ 2, 0, 1 } }));
        try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 }, .told = &.{1} }));
    }
}

test "hy41_tp: draft rounds of one request and of several commit what the model says a token at a time" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try rounds(&b);
}

test "hy41_tp: two ranks run the same draft rounds" {
    var p: Pair = .{ .job = &rounds };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: plain steps begun behind the one before say the same, whatever comes in place of the next" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    defer trunk.submits = true;
    var caches: [2]u64 = undefined;
    // First with nothing handed over before the host asks, then with every fourth layer.
    for ([_]bool{ false, false, true }, 0..) |early, i| {
        start.set(early);
        trunk.submits = i > 0;
        var p: Pair = .{ .job = &steps };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        if (!early) {
            if (i == 0) caches = Left.caches else try testing.expectEqualDeep(caches, Left.caches);
            for (Left.tallies) |x| for (x) |t| try testing.expectEqualDeep(start.Tally{}, t);
            continue;
        }
        try testing.expectEqualDeep(caches, Left.caches);
        for (Left.layers) |n| try testing.expectEqual(start.most_layers, n);
        for (Left.tallies) |x| for (x, [_]start.Tally{
            .{ .steps = 48, .begun = 48, .taken = 47 },
            // One goes to the watched step, one to each second step behind another call.
            .{ .steps = 53, .begun = 53, .taken = 50 },
            .{ .steps = 55, .begun = 55, .taken = 51 },
            .{ .steps = 57, .begun = 57, .taken = 52 },
            .{ .steps = 60, .begun = 60, .taken = 54 },
            .{ .steps = 66, .begun = 66, .taken = 55 },
            .{ .steps = 5, .begun = 5, .taken = 4 },
        }) |got, want| try testing.expectEqualDeep(want, got);
        try expectAppends(start.most_layers);
    }
}

/// How many layers a test's plain steps begin; null: none early.
fn setLayers(n: ?u32) void {
    start.set(n != null);
    start.layers = n orelse start.most_layers;
}

fn unsetLayers() void {
    start.set(null);
    start.layers = start.most_layers;
}

/// What the watched step of `steps` appends to: its own layers, the rows of the `n` begun ones for good, then the `n` of the next step. No
/// hand-over comes between the middle of six layers and the last one: the late rows go with the last row.
fn expectAppends(n: usize) !void {
    var want: [4 * fixture.layers]u32 = undefined;
    var len: usize = 0;
    for ([_][2]usize{ .{ n, fixture.layers }, .{ 0, n }, .{ 0, n } }) |of| for (of[0]..of[1]) |i| {
        want[len] = @intCast(i);
        len += 1;
    };
    try testing.expectEqualSlices(u32, want[0..len], Appends.layers[0..Appends.n]);
}

/// `layers` begun ahead against a run that begins nothing early. `rows`: from the five rows in MLX's operations. They are the step's own, or
/// a begun step would say something else.
fn aheadSame(layers: u32, rows: bool) !void {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    defer fast.five.steps = fast.five.kernels;
    if (rows) fast.five.steps = five_test.operations;
    var caches: @TypeOf(Left.caches) = undefined;
    var trails: @TypeOf(Left.trails) = undefined;
    for ([_]?u32{ null, layers }) |n| {
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        five_test.entered = 0;
        var p: Pair = .{ .job = &steps };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        try testing.expectEqual(rows, five_test.entered > 0);
        if (n == null) {
            caches = Left.caches;
            trails = Left.trails;
            continue;
        }
        try testing.expectEqualDeep(caches, Left.caches);
        try testing.expectEqualDeep(trails, Left.trails);
        for (Left.tallies, Left.layers) |x, got| {
            try testing.expectEqual(layers, got);
            for (x, [_][2]u32{ .{ 48, 47 }, .{ 53, 50 }, .{ 55, 51 }, .{ 57, 52 }, .{ 60, 54 }, .{ 66, 55 }, .{ 5, 4 } }) |t, want| {
                try testing.expectEqualDeep(start.Tally{ .steps = want[0], .begun = want[0], .taken = want[1] }, t);
            }
        }
        try expectAppends(layers);
    }
}

test "hy41_tp ahead: with 1 to 4 layers begun two ranks say the same and leave the same caches, whatever comes in place of the next step: 1 layer" {
    try aheadSame(1, false);
}

test "hy41_tp ahead: with 1 to 4 layers begun two ranks say the same and leave the same caches, whatever comes in place of the next step: 2 layers" {
    try aheadSame(2, false);
}

test "hy41_tp ahead: with 1 to 4 layers begun two ranks say the same and leave the same caches, whatever comes in place of the next step: 4 layers" {
    try aheadSame(4, false);
}

test "hy41_tp ahead: from the five rows too two ranks say what they say without a lead, and leave the same caches: 1 layer" {
    try aheadSame(1, true);
}

test "hy41_tp ahead: from the five rows too two ranks say what they say without a lead, and leave the same caches: 4 layers" {
    try aheadSame(4, true);
}

test "hy41_tp ahead: one machine alone begins 1 to 4 layers and says the same" {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    var caches: u64 = undefined;
    for ([_]?u32{ null, 1, 2, 4 }) |n| {
        setLayers(n);
        var b: Bench = undefined;
        try b.open(.{ .drafts = true }, null, null);
        defer b.close();
        try steps(&b);
        if (n == null) caches = Left.caches[0] else try testing.expectEqual(caches, Left.caches[0]);
        try testing.expectEqual(n orelse 0, Left.layers[0]);
        try testing.expectEqual(@as(u32, if (n == null) 0 else 47), Left.tallies[0][0].taken);
    }
}

/// Each of `layers` begun ahead past the windows' ends against a run that begins nothing early.
fn ringsSame(layers: []const u32) !void {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    var said: @TypeOf(Wraps.said) = undefined;
    var caches: [2]u64 = undefined;
    for (0..layers.len + 1) |i| {
        const n: ?u32 = if (i == 0) null else layers[i - 1];
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        var p: Pair = .{ .job = &Wraps.job };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        if (n) |x| {
            try testing.expectEqualDeep(said, Wraps.said);
            try testing.expectEqualDeep(caches, Wraps.caches);
            for (Wraps.ran, Wraps.layers) |t, got| {
                try testing.expectEqualDeep(start.Tally{ .steps = Wraps.n_steps, .begun = Wraps.n_steps, .taken = Wraps.n_steps - 1 }, t);
                try testing.expectEqual(x, got);
            }
        } else {
            said = Wraps.said;
            caches = Wraps.caches;
        }
    }
}

test "hy41_tp ahead: the windows' rings drop rows inside begun layers, and the words and caches stay the same: up to 2 layers" {
    try ringsSame(&.{ 1, 2 });
}

test "hy41_tp ahead: the windows' rings drop rows inside begun layers, and the words and caches stay the same: 4 layers" {
    try ringsSame(&.{4});
}

/// Plain steps behind `past` tokens at the release's widths, on the GPU: the words, then the caches. Step `wrong` reads another token than the one
/// picked. `crossed`: of the steps' sums.
fn wideSteps(b: *Bench, past: usize, said: []u32, wrong: ?usize, crossed: ?*Crossed) !u64 {
    return wideStepsOf(b, past, said, wrong, crossed, .greedy);
}

/// `how`: the plugin's greedy steps, its steps with the host's sampler, or forwards with that sampler behind each.
fn wideStepsOf(b: *Bench, past: usize, said: []u32, wrong: ?usize, crossed: ?*Crossed, how: enum { greedy, sampled, serial }) !u64 {
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    var first = try reference.newCache();
    defer first.deinit();
    _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
    var mask: [words]bool = @splat(false);
    mask[banned] = true;
    var r: Run = .{ .b = b, .m = m, .mask = try b.g.fromSlice(bool, &mask, &.{words}), .users = 1 };
    try r.enter(0);
    defer r.leave(0);
    const c = &r.caches[0];
    c.kv.reserve(past + 64);
    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*id, k| id.* = @intCast((k * 37 + 11) % 240);
    var id: u32 = undefined;
    for (0..past / ids.len) |_| id = try r.say(0, &ids);
    r.at[0] = c.kv.step;
    const before: Crossed = .now();
    var dice: Dice = .{ .mask = r.mask, .s = b.g.s, .rank = 0 };
    for (said, 0..) |*o, i| {
        const from = if (wrong == i) (id + 1) % banned else id;
        if (how == .serial) {
            var g = b.g.scope();
            defer g.deinit();
            id = try dice.read(&g, try r.row(&g, 0, &.{from}));
        } else id = try nextOf(&r, 0, from, if (how == .sampled) &dice else null);
        o.* = id;
    }
    if (crossed) |n| n.* = Crossed.now().since(before);
    return Left.hash(&r);
}

test "hy41_tp gpu one row: at the release's widths the kernels say the same words and leave the same caches with 1 and 2 layers begun" {
    if (!start.hooked) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    defer unsetLayers();
    var said: [2][40]u32 = undefined;
    var caches: u64 = undefined;
    for ([_]?u32{ null, 1, 2 }) |n| {
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        var b: Bench = undefined;
        try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, null, null);
        defer b.close();
        const got = try wideSteps(&b, 3584, &said[1], null, null);
        if (n == null) {
            said[0] = said[1];
            caches = got;
            continue;
        }
        try testing.expectEqualSlices(u32, &said[0], &said[1]);
        try testing.expectEqual(caches, got);
    }
}

test "hy41_tp sampled gpu one row: at the release's widths a sampled request's own steps say what forwards and the sampler say" {
    if (!start.samples) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    defer unsetLayers();
    var said: [2][40]u32 = undefined;
    var caches: u64 = undefined;
    for ([_]?u32{ null, 0, 2, 4 }) |n| {
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        var b: Bench = undefined;
        try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, null, null);
        defer b.close();
        const got = try wideStepsOf(&b, 3584, &said[1], null, null, if (n == null) .serial else .sampled);
        if (n == null) {
            said[0] = said[1];
            caches = got;
            continue;
        }
        try testing.expectEqualSlices(u32, &said[0], &said[1]);
        try testing.expectEqual(caches, got);
    }
}

test "hy41_tp sampled: two ranks go on from rank 0's draw and say what the serial path says, for one gather more a step" {
    if (!start.samples) return error.SkipZigTest;
    defer unsetLayers();
    defer Drawn.sampled = true;
    for ([_]u32{ 0, 1, 4 }) |n| {
        setLayers(n);
        var gathers: [2]usize = undefined;
        for ([_]bool{ false, true }, &gathers) |sampled, *k| {
            errdefer std.debug.print("{d} layers, sampled {}\n", .{ n, sampled });
            Drawn.sampled = sampled;
            var p: Pair = .{ .job = &Drawn.job };
            try p.open(.{ .drafts = true }, null);
            defer p.close();
            try p.both();
            k.* = p.gathers;
            const early: u32 = if (n > 0) Drawn.n else 0;
            for (Drawn.tallies) |t| try testing.expectEqualDeep(start.Tally{ .steps = Drawn.n, .begun = early, .taken = early -| 1 }, t);
        }
        try testing.expectEqual(gathers[0] + Drawn.n, gathers[1]);
    }
}

test "hy41_tp sampled: ranks set unlike run the steps without beginning any, and one machine alone begins them" {
    if (!start.samples) return error.SkipZigTest;
    defer unsetLayers();
    defer Drawn.parted = false;
    setLayers(2);
    Drawn.parted = true;
    var p: Pair = .{ .job = &Drawn.job };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
    for (Drawn.tallies) |t| try testing.expectEqualDeep(start.Tally{ .steps = Drawn.n }, t);
    Drawn.parted = false;
    setLayers(2);
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try Drawn.job(&b);
    try testing.expectEqual(Drawn.n - 1, Drawn.tallies[0].taken);
}

test "hy41_tp sampled: the server gets sampled steps served where the load was set so, beside the early start" {
    if (!start.samples) return error.SkipZigTest;
    defer unsetLayers();
    defer start.setSampled(null);
    for ([_]bool{ false, true }) |set| {
        start.setSampled(set);
        var b: Bench = undefined;
        try b.open(.{ .drafts = true }, null, null);
        defer b.close();
        // Only what the load saw counts.
        start.setSampled(!set);
        for ([_]bool{ false, true }) |early| {
            start.set(early);
            try testing.expectEqual(set and early, hooks.plain_sampled.?(b.t.model));
        }
    }
}

/// Which sums of the plain steps cross inside the launches.
const Crossed = struct {
    /// By MLX's count.
    waited: u64,
    rung: u64,
    /// By the trunk's: the sums left to their readers, and of these the ones handed over before.
    sums: u64,
    handed: u64,

    fn now() Crossed {
        const n = fast.waits.counts() orelse .{ 0, 0 };
        return .{ .waited = n[0], .rung = n[1], .sums = fast.waits.used.sums, .handed = fast.waits.used.handed };
    }

    fn since(a: Crossed, b: Crossed) Crossed {
        return .{ .waited = a.waited - b.waited, .rung = a.rung - b.rung, .sums = a.sums - b.sums, .handed = a.handed - b.handed };
    }
};

/// Plain steps with 2 layers begun, beside a rank that hands in what this one does, over a link that runs when MLX evaluates the step: with the
/// launches that ring and wait themselves against MLX's way. Without a GPU the small pack, where the trunk leaves the sums to their readers all the
/// same and MLX waits for each.
fn insideSame(gpu: bool, rank: u32) !void {
    if (!start.hooked) return error.SkipZigTest;
    const Later = @import("pair_test.zig").Later;
    defer fast.waits.forced = null;
    defer fast.five.steps = fast.five.kernels;
    if (!gpu) fast.five.steps = five_test.operations;
    defer unsetLayers();
    setLayers(2);
    const layers: u64 = if (gpu) 3 else fixture.layers;
    // Room for the second copies on any machine.
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    machine.device_working_set = 1 << 40;
    var said: [2][12]u32 = undefined;
    var caches: [2]u64 = undefined;
    for (&said, &caches, [_]bool{ false, true }) |*words_of, *left, inside| {
        errdefer std.debug.print("rank {d}, inside: {}\n", .{ rank, inside });
        fast.waits.forced = if (!inside) false else if (gpu) null else true;
        const rings = if (launch.rings) &kit.blocks.qmm.rowqmv.ring_kernel else {};
        const own = if (launch.rings) rings.* else {};
        if (launch.rings and gpu and !inside) rings.* = try @import("fast/ring_test.zig").withoutRing();
        defer if (launch.rings and gpu and !inside) {
            _ = mlx.mlx_fast_metal_kernel_free(rings.*.?);
            rings.* = own;
        };
        const link: kit.abi.plugin.DistOps = .{ .rank = rank, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange };
        // All heads of the release: the link halves them, and a rank has the 16 and 32 that the kernels of one row serve.
        const pack: fixture.Format = .{ .bits = 4, .released = true, .wide = gpu, .drafts = true };
        var b: Bench = undefined;
        if (gpu) try b.openOn(mlx.gpuStream(), pack, &link, null) else try b.open(pack, &link, null);
        defer b.close();
        if (gpu) {
            // The words of the whole head, then of its second copy, with the banned word's mask.
            const upper = &@as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).rounds.?.t.upper;
            if (upper.* == null) return error.NoSecondCopyOfTheHead;
            if (!inside) upper.* = null;
            fast.head4.kernels.last.handle = null;
            fast.indexer.late_kernel.handle = null;
        }
        var n: Crossed = undefined;
        left.* = try wideSteps(&b, 512, words_of, 5, &n);
        if (gpu) {
            try testing.expectEqual(inside, fast.head4.kernels.last.handle != null);
            // No context here is long enough to pick groups: the index rows wait for the query.
            if (fast.indexer.late_kernel.handle == null) return error.IndexRowsDidNotWait;
        }
        // Two sums a layer: of 12 steps, and of the 2 begun layers that nothing took at the other token and at the end. The dense layer's do not ring.
        const sums = 2 * (12 * layers + 2 * 2);
        // MLX waits for the last sum of both begun layers, and for one a step: the first layer's if nothing was begun for it, else the last one's.
        const handed = 12 * 2 + 12;
        var want: Crossed = .{ .waited = 0, .rung = 0, .sums = 0, .handed = 0 };
        if (inside) want = .{ .waited = if (gpu) sums - handed else 0, .rung = if (gpu) sums - (12 + 2) else 0, .sums = sums, .handed = handed };
        try testing.expectEqualDeep(want, n);
    }
    try testing.expectEqualSlices(u32, &said[0], &said[1]);
    try testing.expectEqual(caches[0], caches[1]);
}

test "hy41_tp gpu one row, inside: over a link steps with 2 layers begun say the same words and every sum crosses as it should, on either rank" {
    if (!launch.rings) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    try @import("fast/ring_test.zig").needFastFences();
    if (fast.waits.counts() == null) return error.MlxWithoutThePatch;
    for (0..2) |rank| try insideSame(true, @intCast(rank));
}

test "hy41_tp one row, inside: without a GPU too each sum is left to its reader or handed over, and the words are the same: rank 0" {
    try insideSame(false, 0);
}

test "hy41_tp one row, inside: without a GPU too each sum is left to its reader or handed over, and the words are the same: rank 1" {
    try insideSame(false, 1);
}

/// What one request's plain steps leave with the setting a load has by itself.
fn asLoaded(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 1, 40);
    defer r.end();
    for (0..6) |_| try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
    const got = r.m.rounds.?.records.get(r.slots[0]).?.tally;
    const want: start.Tally = if (start.hooked) .{ .steps = 6, .begun = 6, .taken = 5, .layers = start.most_layers, .crossed = .{ .from = got.crossed.from, .owed = 2 * fixture.layers } } else .{};
    try testing.expectEqualDeep(want, got);
    // Without the hook the ranks do not even ask each other.
    try testing.expectEqual(if (start.hooked) true else null, r.m.rounds.?.alike);
}

test "hy41_tp: plain steps begin early by themselves on a server with the hook, and never on one without" {
    // A setting of the machine that runs the tests does not count.
    start.set(start.parse(null, start.hooked));
    defer start.set(null);
    var p: Pair = .{ .job = &asLoaded };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
    const asks = @hasField(abi.NativeDrafter, "plain_rounds") and hooks.plain_rounds != null;
    try testing.expectEqual(start.hooked, asks);
}

test "hy41_tp: plain steps of one machine alone begin early too" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    start.set(true);
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try steps(&b);
    try testing.expectEqual(47, Left.tallies[0][0].taken);
}

test "hy41_tp: of two ranks set unlike neither begins plain steps early, nor drafts behind them" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    var p: Pair = .{ .job = &unlike };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: two ranks run the same draft rounds of 17, 24 and 32 requests that come and go" {
    var p: Pair = .{ .job = &crowd };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: a group whose drafts are always wrong goes on without the drafter, tries again and stays with drafts that are right" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try rests(&b);
}

test "hy41_tp: drafts begun ahead stay good while other requests take their steps" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try keeps(&b);
}

test "hy41_tp: two ranks keep the same drafts begun ahead while other requests take their steps" {
    var p: Pair = .{ .job = &keeps };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: two ranks rest from the drafter and come back in the same rounds" {
    var p: Pair = .{ .job = &rests };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: after a draft round that broke off, its requests are refused and the others go on" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try broken(&b);
}

test "hy41_tp: two ranks refuse alike after a draft round that broke off" {
    var p: Pair = .{ .job = &broken };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: of two groups that take turns, only the one whose drafts do not pay rests" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    var r: Run = undefined;
    try open(&r, &b, 4, 120);
    defer r.end();
    const own = &r.m.rounds.?;
    for (r.slots[0..4], 0..) |slot, u| try own.records.put(own.a, slot, .{ .gain = .{ .read = 4e6, .kept = if (u < 2) 0 else 3e6, .rounds = 1e6 } });
    for (0..4) |k| {
        try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .reads = if (k > 0) 0 else null }));
        try testing.expectEqual(0, r.begun(&.{ 0, 1 }));
        try testing.expect(try r.play(.{ .who = &.{ 2, 3 } }));
        try testing.expectEqual(2, r.begun(&.{ 2, 3 }));
    }
}

/// Two plain steps of the first request, with the second one's prompt between them or not; whether the second step took what was begun.
const Joined = struct {
    var joins: bool = false;
    var taken: [2]u32 = undefined;

    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 2, 40);
        defer r.end();
        try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
        try testing.expect(r.m.rounds.?.begun != null);
        if (joins) {
            r.leave(1);
            try r.enter(1);
            try r.prompt(1);
            try testing.expect(r.m.rounds.?.begun == null);
        }
        try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
        taken[r.m.base.tp.rank] = counts(&r, 0).taken;
    }
};

test "hy41_tp: another request's prompt between two plain steps lets the begun layers go on both ranks, and the words stay" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    start.set(true);
    for ([_]bool{ false, true }) |x| {
        Joined.joins = x;
        var p: Pair = .{ .job = &Joined.job };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        try testing.expectEqual(@as([2]u32, @splat(@intFromBool(!x))), Joined.taken);
    }
}

/// The plugin's forward, which fails for the layers begun ahead of a step once it has written their caches.
fn breaksOffAhead(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const own: *plugin.Model = @ptrCast(@alignCast(m));
    const v = Host.served.forward(m, f, out);
    return if (v.isOk() and own.rounds.?.side.make != null) .refuse(.failed, "broken off by the test") else v;
}

/// Plain steps whose next one cannot begin: one machine goes on, two ranks refuse the request from there on, both alike.
fn noLead(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 2, 40);
    defer r.end();
    const own = &r.m.rounds.?;
    const pair = r.m.base.tp.active();
    const alone: Call = .{ .who = &.{0}, .cap = 0 };
    for (0..2) |_| try testing.expect(try r.play(alone));
    const held = own.forward;
    own.forward = &breaksOffAhead;
    for (0..3) |_| try testing.expectEqual(!pair, try r.play(alone));
    try testing.expect(own.begun == null);
    own.forward = held;
    for (0..3) |_| try testing.expectEqual(!pair, try r.play(alone));
    try testing.expect(try r.play(.{ .who = &.{1}, .cap = 0 }));
    // Of the eight steps the third took what the second had begun, and the last two what the ones before them had.
    if (!pair) try testing.expectEqualDeep(start.Tally{ .steps = 8, .begun = 5, .taken = 4 }, counts(&r, 0));
}

test "hy41_tp: a plain step keeps its token where the next one cannot begin: one machine goes on" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    start.set(true);
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try noLead(&b);
}

test "hy41_tp: where the next plain step cannot begin two ranks refuse the request alike" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    start.set(true);
    var p: Pair = .{ .job = &noLead };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp gpu one row: a load of a rank makes the pick's kernels, with the head's second copy and without" {
    try @import("fast/testkit.zig").needNax();
    const Later = @import("pair_test.zig").Later;
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    machine.device_working_set = 1 << 40;
    fast.head4.kernels.last.handle = null;
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, &.{ .rank = 0, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
    defer b.close();
    try testing.expect(fast.head4.kernels.last.handle != null);
    const own = &@as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).rounds.?;
    var g = b.g.scope();
    defer g.deinit();
    try testing.expectEqual(5, try own.makePick(&g));
    own.t.upper = null;
    fast.small.pick_kernel.handle = null;
    try testing.expectEqual(2, try own.makePick(&g));
    try testing.expect(fast.small.pick_kernel.handle != null);
}

/// Cache calls that fail at layer 3 for the layers begun ahead of a step.
const BreaksOff = struct {
    var inner: *const abi.CacheOps = undefined;
    var table: abi.CacheOps = undefined;
    var own: *@import("rounds.zig").Rounds = undefined;
    var failed: usize = 0;

    fn fails(layer: u32) bool {
        const x = layer == 3 and own.side.make != null;
        failed += @intFromBool(x);
        return x;
    }

    fn append(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        if (fails(layer)) return .refuse(.failed, "failed by the test");
        return inner.append(cache, layer, k, v, keep, s, out);
    }

    fn appendRing(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, window: u32, ring: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        if (fails(layer)) return .refuse(.failed, "failed by the test");
        return inner.append_ring(cache, layer, k, v, keep, window, ring, s, out);
    }
};

test "hy41_tp: one machine whose next plain step breaks off inside its layers leaves nothing of it to another request" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    start.set(true);
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    var r: Run = undefined;
    // User 2 reads picks from the start, user 0 none.
    try open(&r, &b, 3, 40);
    defer r.end();
    const own = &r.m.rounds.?;
    try testing.expect(try r.play(.{ .who = &.{2}, .cap = 0 }));
    {
        const real = Host.real.?;
        BreaksOff.inner = real;
        BreaksOff.table = real.*;
        BreaksOff.table.append = &BreaksOff.append;
        BreaksOff.table.append_ring = &BreaksOff.appendRing;
        BreaksOff.own = own;
        Host.real = &BreaksOff.table;
        defer Host.real = real;
        try testing.expect(try r.play(.{ .who = &.{2}, .cap = 0 }));
    }
    try testing.expectEqual(1, BreaksOff.failed);
    var left: usize = 0;
    for (own.side.picks) |p| left += @intFromBool(p != null);
    for (0..4) |_| {
        try testing.expect(try r.play(.{ .who = &.{0} }));
    }
    try testing.expectEqual(0, left);
}

test "hy41_tp: the server's own steps of one row count as not asked for, prompts and rounds do not, and its question ends the count" {
    if (!start.hooked) return error.SkipZigTest;
    defer start.set(null);
    start.set(true);
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    var r: Run = undefined;
    try open(&r, &b, 3, 40);
    defer r.end();
    const own = &r.m.rounds.?.unasked;
    own.* = .{};
    try r.stepPlain(1);
    try r.stepPlain(1);
    try testing.expectEqual(2, own.steps);
    // A round with drafts, one without, and the prompt of another request.
    try testing.expect(try r.play(.{ .who = &.{2} }));
    try testing.expect(try r.play(.{ .who = &.{2}, .cap = 0 }));
    r.leave(0);
    try r.enter(0);
    try r.prompt(0);
    try testing.expectEqual(2, own.steps);
    // Switched off, nothing is missed.
    start.set(false);
    try r.stepPlain(1);
    try testing.expectEqual(2, own.steps);
    try testing.expect(!hooks.plain_rounds.?(r.m));
    start.set(true);
    try testing.expect(own.asked and hooks.plain_rounds.?(r.m));
    try r.stepPlain(1);
    try testing.expectEqual(2, own.steps);
}
