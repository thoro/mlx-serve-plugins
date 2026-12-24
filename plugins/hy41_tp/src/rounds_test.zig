//! Draft rounds of the tiny model with the tiny drafter, called as the server calls them, against the same model decoding a token at a time.

const std = @import("std");
const kit = @import("mlx_serve");
const plugin = @import("../plugin.zig");
const reference = @import("reference_test.zig");
const fixture = @import("fixture.zig");
const drafter = @import("drafter.zig");
const Pair = @import("pair_test.zig").Pair;
const tinyDrafter = @import("drafter_test.zig").tinyDrafter;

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

/// Users with prompts as long; the second begins to pick groups within its answer, the third reads picks from the start.
const prompts = [_]usize{ 5, 27, 41 };
const answer = 72;

/// What a user's text is when it is decoded a token at a time, and what the drafter guesses behind each of its tokens.
const Text = struct {
    ids: [prompts[prompts.len - 1] + answer]u32 = undefined,
    n: usize = 0,
    guesses: [prompts[prompts.len - 1] + answer][depth]u32 = undefined,
};

const Run = struct {
    b: *Bench,
    m: *plugin.Model,
    mask: A,
    texts: [prompts.len]Text = @splat(.{}),
    caches: [prompts.len]kit.bases.trunk.Cache = undefined,
    next_slot: u32 = 0,
    slots: [prompts.len]u32 = undefined,

    /// Reads every user's prompt into a new cache.
    fn begin(r: *Run) !void {
        for (&r.caches, &r.slots, &r.texts, prompts) |*c, *slot, *t, n| {
            c.* = try reference.newCache();
            r.next_slot += 1;
            slot.* = r.next_slot;
            // Some text of the pack's words.
            for (t.ids[0..n], 0..) |*id, k| id.* = @intCast((k * 37 + n * 11) % 240);
            c.slot = .{ .kv = &c.kv, .ssm = c.entries };
        }
    }

    fn end(r: *Run) void {
        for (&r.caches, r.slots) |*c, slot| {
            plugin.table.release_slot.?(r.m, slot);
            c.deinit();
        }
    }

    /// The token user `u` says behind `ids`.
    fn say(r: *Run, u: usize, ids: []const u32) !u32 {
        const c = &r.caches[u];
        var g = r.b.g.scope();
        defer g.deinit();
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
        return @intCast((try r.best(&g, try g.adopt(.{ .ctx = out.logits.ctx })))[0]);
    }

    /// The likeliest token the host allows of each row, good as long as `g`.
    fn best(r: *Run, g: *ops.Graph, logits: A) ![]const i32 {
        const ids = try g.astype(try g.argmax(try g.where(r.mask, try g.scalar(-std.math.inf(f32), .float32), logits), 1, false), .int32);
        try ops.eval(ids);
        return (mlx.mlx_array_data_int32(ids) orelse return error.NoData)[0..mlx.mlx_array_size(ids)];
    }

    /// Decodes all the texts a token at a time. The drafter is asked behind each, from what a forward of one row leaves.
    fn plain(r: *Run) !void {
        try r.begin();
        defer r.end();
        for (&r.texts, prompts, 0..) |*t, from, u| {
            t.n = from + answer;
            t.ids[from] = try r.say(u, t.ids[0..from]);
            for (from..t.n) |at| {
                try r.guess(u, at);
                if (at + 1 < t.n) t.ids[at + 1] = try r.say(u, t.ids[at..][0..1]);
            }
        }
    }

    /// Puts what every user will say behind its first `at` tokens in place of the drafts begun ahead.
    fn tell(r: *Run, at: *const [prompts.len]usize) !void {
        const x = &(r.m.rounds.?.ahead orelse return error.NothingBegun);
        var ids: [prompts.len][depth]i32 = undefined;
        for (x.lanes[0..x.users], ids[0..x.users]) |*l, *row| {
            const u = std.mem.indexOfScalar(u32, &r.slots, l.slot).?;
            for (row, r.texts[u].ids[at[u] + 1 ..][0..depth]) |*o, id| o.* = @intCast(id);
        }
        var g = r.b.g.scope();
        defer g.deinit();
        const told = try g.fromSlice(i32, @as([*]const i32, @ptrCast(&ids))[0 .. x.users * depth], &.{ @intCast(x.users), depth });
        _ = mlx.mlx_array_free(x.ids);
        x.ids = g.escape(told);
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
    /// The host copies this many tokens for the first user, all but the fifth right.
    copied: usize = 0,
    stop: ?u32 = null,
    /// The host accepts the drafts itself.
    split: bool = false,
    /// The drafts begun behind the round before are changed for what the model will say: this round reads them.
    told: bool = false,
};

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
    .{ .who = &.{ 2, 0 }, .told = true },
    .{ .who = &.{ 0, 2 }, .told = true, .split = true },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 2, 1, 0 }, .told = true, .stop = spoken[0] },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 0, 1, 2 }, .told = true, .stop = spoken[1], .split = true },
};

fn rounds(b: *Bench) !void {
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
    var d = try tinyDrafter(b.arena.allocator(), &b.g, w.cfg, tp);
    d.correction.out.w = try b.g.mul(d.correction.out.w, try b.g.fromSlice(f32, heard[tp.rank * rows ..][0..rows], &.{ @intCast(rows), 1 }));
    try m.draftWith(d);

    var mask: [words]bool = @splat(false);
    mask[banned] = true;
    var r: Run = .{ .b = b, .m = m, .mask = try b.g.fromSlice(bool, &mask, &.{words}) };
    try r.plain();

    try r.begin();
    defer r.end();
    var at = prompts;
    for (&r.texts, prompts, 0..) |*t, n, u| try testing.expectEqual(t.ids[n], try r.say(u, t.ids[0..n]));
    var kept: usize = 0;
    var refused: usize = 0;
    for (calls) |c| {
        const n = c.who.len;
        var tokens: [prompts.len][1]u32 = undefined;
        var positions: [prompts.len][1]u32 = undefined;
        var handles: [prompts.len][1]abi.Handle = undefined;
        var fs: [prompts.len]abi.Forward = undefined;
        var outs: [prompts.len]abi.ForwardOut = @splat(.{});
        var slots: [prompts.len]u32 = undefined;
        var copy: [16]u32 = undefined;
        const stops: []const u32 = if (c.stop) |*s| s[0..1] else &.{};
        for (c.who, fs[0..n], 0..) |u, *f, i| {
            tokens[i] = .{r.texts[u].ids[at[u]]};
            positions[i] = .{@intCast(at[u])};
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
                .draft_temperature = if (c.split) 1 else 0,
                .settles_round = true,
            };
        }
        if (c.copied > 0) {
            fs[0].accept_cap = 31;
            @memcpy(copy[0..c.copied], r.texts[c.who[0]].ids[at[c.who[0]] + 1 ..][0..c.copied]);
            if (c.copied > 4) copy[4] ^= 1;
            fs[0].draft_ids = .of(copy[0..c.copied]);
        }
        if (c.told) try r.tell(&at);
        const v = if (c.split) hooks.verify_group.?(m, &fs, &outs, @intCast(n)) else if (n == 1) hooks.step(m, &fs[0], &outs[0]) else hooks.step_group.?(m, &fs, &outs, @intCast(n));
        try testing.expect(v.isOk());

        var agreed: [prompts.len]u32 = undefined;
        for (c.who, fs[0..n], outs[0..n], agreed[0..n]) |u, *f, *out, *k| {
            const text = r.texts[u].ids[at[u]..r.texts[u].n];
            const guessed: []const u32 = if (f.draft_ids.len > 0) f.draft_ids.slice() else if (c.told) text[1..][0..depth] else r.texts[u].guesses[at[u]][0..@min(depth, c.cap)];
            const usable = for (guessed, 0..) |id, i| {
                if (std.mem.indexOfScalar(u32, stops, id) != null) break i;
            } else guessed.len;
            k.* = 0;
            while (k.* < usable and guessed[k.*] == text[1 + k.*]) k.* += 1;
            if (f.draft_ids.len == 0) {
                kept += k.*;
                refused += usable - k.*;
            }
            if (c.split) {
                var g = b.g.scope();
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
        if (c.split) try testing.expect(hooks.finish_group.?(m, &slots, &agreed, &outs, @intCast(n)).isOk());
        for (c.who, outs[0..n], agreed[0..n]) |u, *out, k| {
            at[u] += 1 + k;
            try testing.expectEqual(at[u], out.round.position);
            for (r.caches[u].kv.entries) |*e| try testing.expect(e.offset >= at[u]);
            try r.caches[u].kv.truncate(at[u], b.g.s);
        }
    }
    try testing.expect(kept > 0 and refused > 0);
}

test "hy41_tp: draft rounds of one request and of several commit what the model says a token at a time" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    try rounds(&b);
}

test "hy41_tp: two ranks run the same draft rounds" {
    var p: Pair = .{ .job = &rounds };
    try p.open(.{}, null);
    defer p.close();
    try p.both();
}
