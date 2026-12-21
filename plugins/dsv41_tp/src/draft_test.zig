//! Compare draft rounds with plain steps on the same batch schedule. A shared
//! step can change the stored rows. Check the all-solo schedule separately.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const batch_test = @import("batch_test.zig");
const Rig = batch_test.Rig;
const testing = std.testing;

const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

/// Prompts of both parities of the ratio-2 pool, shorter and longer than the window, the last two past the widest
/// decode-width call; `skip`: the rows a prompt must have past the window for its decoder to run on a replayed tail alone.
const prompts = [_]struct { n: usize, skip: usize = 256 }{ .{ .n = 1 }, .{ .n = 7 }, .{ .n = 14 }, .{ .n = 40 }, .{ .n = 40, .skip = 8 } };
/// Tokens each request is followed for.
const follow = 60;

/// `x`'s shape and bytes into `h`.
fn add(h: *std.hash.Wyhash, x: A, s: mlx.mlx_stream) !void {
    var own = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(own);
    try mlx.check(mlx.mlx_contiguous(&own, x, false, s));
    try mlx.check(mlx.mlx_array_eval(own));
    h.update(std.mem.sliceAsBytes(mlx.getShape(own)));
    h.update((mlx.mlx_array_data_uint8(own) orelse return error.NoData)[0 .. mlx.mlx_array_size(own) * mlx.mlx_array_itemsize(own)]);
}

/// Everything a later step can read of `st`: the window rows in reach, the compressed and index rows in use, the open
/// pooling groups, the history, the drafter's windows. A ring's slots past the window hold what a rewind left there.
pub fn digest(m: *const dsv41.Dsv41Model, st: *const dsv41.State) !u64 {
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var h = std.hash.Wyhash.init(0);
    const lo = st.n - @min(st.n, m.cfg.sliding_window);
    h.update(std.mem.asBytes(&st.n));
    h.update(std.mem.sliceAsBytes(st.hist.items));
    for (st.layers) |*ls| {
        if (st.n > 0) try add(&h, try ls.win.read(&sc, lo, st.n), m.s);
        for ([_]?dsv41.Rows{ ls.comp, ls.idx_k }) |rows| if (rows) |r| {
            h.update(std.mem.asBytes(&r.used));
            if (r.used > 0) try add(&h, try sc.slice(r.buf, 0, 0, r.used), m.s);
        };
        for ([_]A{ ls.pend_kv, ls.pend_gate }) |x| if (x.ctx != null) try add(&h, x, m.s) else h.update("none");
    }
    if (st.n > 0) for (st.ds) |r| try add(&h, try r.read(&sc, lo, st.n), m.s);
    return h.final();
}

/// A verify of every length, kept to every length, leaves `mdl`'s state as the kept rows alone leave it. Random rows stand for
/// a layer's, so it needs no GPU.
pub fn rewinds(mdl: *dsv41.Dsv41Model) !void {
    const most = dsv41.RING_SLACK;
    for ([_]usize{ 1, 6, 23 }) |before| for (1..most + 1) |rows| for (0..rows + 1) |keep| {
        // The state the kept rows alone leave.
        var want = try dsv41.initState(mdl, gpa);
        defer want.deinit();
        for (0..before + keep) |t| try step(mdl, &want, t, t);
        var st = try dsv41.initState(mdl, gpa);
        defer st.deinit();
        for (0..before) |t| try step(mdl, &st, t, t);
        const pend = try gpa.alloc(A, mdl.n_layers * rows * 2);
        @memset(pend, .{ .ctx = null });
        st.verify = .{ .n0 = before, .rows = rows, .pend = pend };
        // The rows past the kept ones carry other tokens.
        for (0..rows) |k| try step(mdl, &st, before + k, if (k < keep) before + k else 1000 + k);
        try st.settle(mdl, keep);
        try testing.expectEqual(before + keep, st.n);
        try testing.expectEqual(try digest(mdl, &want), try digest(mdl, &st));
        // And a later step finds the same windows.
        for (0..3) |t| for ([_]*dsv41.State{ &want, &st }) |x| try step(mdl, x, before + keep + t, 50 + t);
        try testing.expectEqual(try digest(mdl, &want), try digest(mdl, &st));
    };
}

/// Token `id` at position `n`: what a one-row step moves in each layer, with rows made from the id.
pub fn step(mdl: *dsv41.Dsv41Model, st: *dsv41.State, n: usize, id: usize) !void {
    var sc = dsv41.Scope.init(gpa, mdl.s);
    defer sc.deinit();
    for (st.layers, 0..) |*ls, li| {
        if (st.verify) |*v| v.mark(li, n - v.n0, ls);
        const value = try sc.f(@floatFromInt(id * 64 + li));
        try ls.win.write(try filled(&sc, value, ls.win.width), n, mdl.s);
        const comp = if (ls.comp) |*c| c else continue;
        const open = try filled(&sc, value, comp.width);
        if (mdl.cfg.dsv4_compress_ratios[li] == 2 and ls.pend_kv.ctx == null) {
            for ([_]*A{ &ls.pend_kv, &ls.pend_gate }) |p| dsv41.hold(p, open);
            continue;
        }
        const pooled = if (ls.pend_kv.ctx != null) try sc.add(open, ls.pend_kv) else open;
        for ([_]*A{ &ls.pend_kv, &ls.pend_gate }) |p| dsv41.hold(p, .{ .ctx = null });
        try comp.append(pooled, mdl.s);
        if (ls.idx_k) |*x| try x.append(try filled(&sc, value, x.width), mdl.s);
    }
    try st.hist.append(gpa, @intCast(id));
    st.n += 1;
}

fn filled(sc: *dsv41.Scope, value: A, width: usize) !A {
    return sc.broadcast(value, &.{ 1, @intCast(width) });
}

fn argmax(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// A proposal is tested against the plain pick *after* the committed input. Stop at
/// the first refusal, since later rows no longer have the plain request's prefix.
fn matchingDrafts(plain: []const u32, proposed: []const u32) u32 {
    var k: u32 = 0;
    while (k < proposed.len and plain[k] == proposed[k]) k += 1;
    return k;
}

test "dsv41_tp drafts: count only proposals through the first mismatch" {
    const plain = [_]u32{ 5, 5, 7, 5 };
    try testing.expectEqual(2, matchingDrafts(&plain, &.{ 5, 5, 5, 5 }));
    try testing.expectEqual(0, matchingDrafts(&plain, &.{}));
    try testing.expectEqual(3, matchingDrafts(&plain, &.{ 5, 5, 7 }));
}

const Decision = struct {
    rows: u32,
    kept: u32,
    next: u32,
    end: u64,
};

const Comparison = struct {
    step: usize,
    plain: Decision,
    round: Decision,
};

const PlainStep = struct { logits: []const f32, state: u64 };

fn expectNext(plain: []const f32, next: u32, solo: ?[]const f32) !void {
    try testing.expectEqual(argmax(plain), next);
    if (solo) |ref| try batch_test.expectRounding(ref, plain);
}

test "dsv41_tp drafts: a shared step can affect later picks only within the solo near-tie bound" {
    const shared = [_]f32{ 0, 1 };
    try expectNext(&shared, 1, &.{ 0.049, 0 });
    try testing.expectError(error.WideGap, expectNext(&shared, 1, &.{ 0.05, 0 }));
    try testing.expectError(error.WideGap, expectNext(&.{ 0, 1, 2 }, 2, &.{ 1, 0.99, 0 }));
}

fn Drive(comptime P: type) type {
    return struct {
        const Self = @This();
        rig: Rig(P) = undefined,
        n: usize = 0,
        /// One request by plain steps: `tokens[t]` follows the prompt and `tokens[0..t]`, picked off `logits[t]`, and
        /// `states[t]` is the digest with those committed.
        tokens: [follow + 1]u32 = undefined,
        logits: [follow + 1][]const f32 = undefined,
        states: [follow + 1]u64 = undefined,
        /// The request in slot 2, which takes the rounds: its tokens so far.
        t: usize = 0,
        kept: usize = 0,
        refused: usize = 0,
        history: [follow]Comparison = undefined,
        rounds: usize = 0,
        scenario: []const u8 = "",

        fn begin(self: *Self, scenario: []const u8) !void {
            _ = try self.start(2, self.n);
            self.scenario = scenario;
            self.t = 0;
            self.rounds = 0;
        }

        fn report(self: *const Self, field: []const u8) void {
            std.debug.print("drafts {s} prompt={d} skip={d} failed {s} (plain / round)\n", .{ self.scenario, self.n, self.rig.m.mdl.ced_min_skip, field });
            for (self.history[0..self.rounds], 0..) |h, i| {
                const a = h.plain;
                const b = h.round;
                std.debug.print("round={d} step={d} rows={d}/{d} kept_drafts={d}/{d} refused={d}/{d} next_token={d}/{d} end_position={d}/{d}\n", .{
                    i, h.step, a.rows, b.rows, a.kept, b.kept, a.rows -| (a.kept + 1), b.rows -| (b.kept + 1), a.next, b.next, a.end, b.end,
                });
            }
        }

        fn verifyRow(self: *const Self, width: usize, k: usize) batch_test.Row {
            return .{ .arm = self.scenario, .width = width, .step = self.t + k, .row = k, .position = self.n + self.t + k };
        }

        fn start(self: *Self, slot: u32, n: usize) ![]const f32 {
            var prompt: [40]u32 = undefined;
            for (prompt[0..n], 0..) |*t, i| t.* = @intCast((n * 31 + i * 17 + 5) % 256);
            return self.rig.call(.prefill, &.{slot}, &.{0}, prompt[0..n]);
        }

        fn state(self: *Self, slot: u32) !u64 {
            return digest(self.rig.m.mdl, self.rig.m.slots.get(slot).?);
        }

        fn runSolo(self: *Self, n: usize) !void {
            self.n = n;
            self.logits[0] = try self.start(1, n);
            for (0..follow + 1) |t| {
                self.tokens[t] = argmax(self.logits[t]);
                self.states[t] = try self.state(1);
                if (t < follow) self.logits[t + 1] = try self.rig.call(.decode, &.{1}, &.{@intCast(n + t)}, &.{self.tokens[t]});
            }
            self.rig.release(1);
        }

        /// A round of the host's: the drafts it copied, or none for the drafter's own; whole, or in halves that keep `halves`.
        fn round(self: *Self, drafts: []const u32, cap: u32, halves: ?u32) !abi.Round {
            const pos: u32 = @intCast(self.n + self.t);
            const f: abi.Forward = .{ .mode = if (halves == null) .decode else .verify, .rows = 1, .tokens = .of(self.tokens[self.t..][0..1]), .slots = .of(&.{2}), .positions = .of(&.{pos}), .accept_cap = cap, .draft_ids = .of(drafts) };
            var out: abi.ForwardOut = .{};
            const v = if (halves == null) P.drafter.step(self.rig.m, &f, &out) else P.drafter.verify.?(self.rig.m, &f, &out);
            if (!v.isOk()) {
                std.debug.print("round: {s}\n", .{v.why.slice()});
                return error.Round;
            }
            if (halves) |accepted| {
                const a: A = .{ .ctx = out.logits.ctx };
                defer _ = mlx.mlx_array_free(a);
                try mlx.check(mlx.mlx_array_eval(a));
                try testing.expectEqualSlices(c_int, &.{ @intCast(out.round.n), @intCast(self.rig.vocab) }, mlx.getShape(a));
                const rows = mlx.mlx_array_data_float32(a) orelse return error.NoData;
                // Each row up to the first wrong draft is the plain step's after the same tokens.
                for (0..out.round.n) |k| {
                    self.verifyRow(out.round.n, k).check(self.logits[self.t + 1 + k], rows[k * self.rig.vocab ..][0..self.rig.vocab], true) catch {
                        self.report("verify logits");
                        std.debug.print("round={d} host_keeps={d} verified_rows={d}\n", .{ self.rounds, accepted, out.round.n });
                        return error.NotThePlainLogits;
                    };
                    if (k + 1 < out.round.n and out.round.tokens[k + 1] != self.tokens[self.t + 1 + k]) break;
                }
                try testing.expect(P.drafter.finish.?(self.rig.m, accepted, &out).isOk());
                out.round.accepted = accepted;
                out.round.n = 1 + accepted;
                out.round.next_token = self.tokens[self.t + 1 + accepted];
            }
            return out.round;
        }

        /// The round `r` committed the plain steps' own tokens and left their state.
        fn took(self: *Self, r: abi.Round, rows: u32, kept: u32, after_batch: ?PlainStep) !void {
            const end = self.t + 1 + kept;
            const plain = after_batch orelse PlainStep{ .logits = self.logits[end], .state = self.states[end] };
            self.history[self.rounds] = .{
                .step = self.t,
                .plain = .{ .rows = rows, .kept = kept, .next = argmax(plain.logits), .end = self.n + end },
                .round = .{ .rows = r.rows, .kept = r.accepted, .next = r.next_token, .end = r.position },
            };
            self.rounds += 1;
            var field: []const u8 = "verified rows";
            // The first extra accepted draft, or the first refused one, is the
            // decision with a common prefix. Later logits cannot explain it.
            var k = @min(kept, r.accepted);
            errdefer {
                self.report(field);
                const picked = if (k < r.accepted and k + 1 < r.tokens.len) r.tokens[k + 1] else r.next_token;
                const row = self.verifyRow(r.rows, k);
                if (after_batch != null) {
                    row.report(plain.logits, picked);
                    std.debug.print("against all-solo history\n", .{});
                }
                row.report(self.logits[self.t + 1 + k], picked);
            }
            try testing.expectEqual(rows, r.rows);
            field = "kept drafts";
            try testing.expectEqual(kept, r.accepted);
            field = "committed rows";
            try testing.expectEqual(r.accepted + 1, r.n);
            field = "committed tokens";
            for (1..r.n) |i| if (r.tokens[i] != self.tokens[self.t + i]) {
                k = @intCast(i - 1);
                break;
            };
            try testing.expectEqualSlices(u32, self.tokens[self.t..][0..r.n], r.tokens[0..r.n]);
            field = "next token";
            try expectNext(plain.logits, r.next_token, if (after_batch != null) self.logits[end] else null);
            field = "end position";
            try testing.expectEqual(self.n + end, r.position);
            field = "state digest";
            if (try self.state(2) != plain.state) return error.NotThePlainState;
            self.t = end;
            self.kept += r.accepted;
            self.refused += r.rows - r.n;
        }

        /// The host's copies, right for `good` ids and wrong after them, at every width a verify takes; then as halves.
        fn copies(self: *Self) !void {
            for ([_]bool{ false, true }) |halves| {
                try self.begin(if (halves) "sampled copies" else "greedy copies");
                for ([_]u32{ 0, 1, 2, 3, 5, 8, 15, 4, 0, 7 }, [_]u32{ 3, 0, 1, 12, 4, 7, 0, 1, 15, 8 }) |good, bad| {
                    var ids: [15]u32 = undefined;
                    @memcpy(ids[0..good], self.tokens[self.t + 1 ..][0..good]);
                    for (ids[good..][0..bad], self.t + 1 + good..) |*id, at| id.* = (self.tokens[@min(at, follow)] + 9) % 256;
                    const r = try self.round(ids[0 .. good + bad], 15, if (halves) good / 2 else null);
                    try self.took(r, 1 + good + bad, if (halves) good / 2 else good, null);
                }
                self.rig.release(2);
            }
        }

        /// The drafter's own drafts.
        fn own(self: *Self) !void {
            try self.begin("DSpark");
            const block: u32 = @intCast(self.rig.m.mdl.dspark.?.block);
            while (self.t + 1 + block <= follow) {
                const r = try self.round(&.{}, block, null);
                const ids = P.last_block.ids[0..P.last_block.n];
                try self.took(r, 1 + P.last_block.n, matchingDrafts(self.tokens[self.t + 1 ..], ids), null);
            }
            self.rig.release(2);
        }

        /// What the host may do around a round: give a verify up, cap it, end it at a stop id, ask for one that cannot start.
        fn edges(self: *Self) !void {
            try self.begin("cap and stop");
            const m = self.rig.m;
            var out: abi.ForwardOut = .{};
            try testing.expect(!P.drafter.finish.?(m, 0, &out).isOk());
            const pos: u32 = @intCast(self.n);
            var f: abi.Forward = .{ .mode = .verify, .rows = 1, .tokens = .of(self.tokens[0..1]), .slots = .of(&.{2}), .positions = .of(&.{pos}), .accept_cap = 15, .draft_ids = .of(&.{ 1, 2, 3, 4, 5, 6 }) };
            try testing.expect(P.drafter.verify.?(m, &f, &out).isOk());
            _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            // The state stands past the open rows: a step from before them is refused.
            try testing.expect(!P.drafter.step(m, &f, &out).isOk());
            try self.took(try self.round(self.tokens[1..4], 2, 2), 3, 2, null);
            f = .{ .mode = .decode, .rows = 1, .tokens = .of(self.tokens[self.t..][0..1]), .slots = .of(&.{2}), .positions = .of(&.{pos + 3}), .accept_cap = 9, .draft_ids = .of(&.{ 1, 300, 2 }), .stop_ids = .of(&.{300}) };
            try testing.expect(P.drafter.step(m, &f, &out).isOk());
            try self.took(out.round, 2, @intFromBool(self.tokens[self.t + 1] == 1), null);
            self.rig.release(2);
            try testing.expectEqual(0, m.slots.count());
        }

        fn share(self: *Self, t: usize) ![]const f32 {
            const other = argmax(try self.start(3, 5));
            defer self.rig.release(3);
            const pos: u32 = @intCast(self.n + t);
            const got = try self.rig.call(.batched_rows, &.{ 3, 2 }, &.{ 5, pos }, &.{ other, self.tokens[t] });
            return got[self.rig.vocab..];
        }

        fn one(self: *Self, t: usize) ![]const f32 {
            return self.rig.call(.decode, &.{2}, &.{@intCast(self.n + t)}, &.{self.tokens[t]});
        }

        /// Both arms share exactly one step. The drafter then has no windows,
        /// and every later round must match a plain step from that same state.
        fn company(self: *Self, plain: *Self) !void {
            try self.begin("before shared step");
            try self.took(try self.round(self.tokens[1..4], 3, null), 4, 3, null);
            _ = try plain.start(2, self.n);
            defer plain.rig.release(2);
            for (0..self.t) |t| _ = try plain.one(t);
            const shared: batch_test.Row = .{ .arm = "shared step", .width = 2, .step = self.t, .row = 1, .position = self.n + self.t };
            const got = try self.share(self.t);
            {
                errdefer self.report("shared logits");
                try shared.check(try plain.share(self.t), got, true);
                try shared.check(self.logits[self.t + 1], got, false);
            }
            self.t += 1;
            try testing.expectEqual(0, self.rig.m.slots.get(2).?.ds.len);
            self.scenario = "after shared step";
            for (0..3) |_| {
                const ref: PlainStep = .{ .logits = try plain.one(self.t), .state = try plain.state(2) };
                try self.took(try self.round(&.{}, 3, null), 1, 0, ref);
            }
            self.rig.release(2);
        }
    };
}

pub fn run(comptime P: type, comptime pack: anytype, rank: u32) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var off: Drive(P) = .{};
    try off.rig.open(pack, rank, false);
    defer off.rig.close();
    try testing.expect(!P.drafter.active.?(off.rig.m));
    var on: Drive(P) = .{};
    try on.rig.open(pack, rank, true);
    defer on.rig.close();
    try testing.expect(P.drafter.active.?(on.rig.m));
    for (prompts) |c| {
        const n = c.n;
        for ([_]*Drive(P){ &off, &on }) |d| d.rig.m.mdl.ced_min_skip = c.skip;
        try off.runSolo(n);
        try on.runSolo(n);
        // The drafter reads the trunk and changes nothing in it.
        for (off.logits, on.logits, 0..) |a, b, t| {
            const row: batch_test.Row = .{ .arm = if (t == 0) "prompt" else "drafter enabled", .width = 1, .step = t -| 1, .row = 0, .position = n + t - 1 };
            try row.check(a, b, true);
        }
        try on.copies();
        on.kept = 0;
        on.refused = 0;
        try on.own();
        std.debug.print("DRAFTS prompt {d}: {d} kept, {d} refused\n", .{ n, on.kept, on.refused });
        try on.edges();
        try on.company(&off);
    }
}
