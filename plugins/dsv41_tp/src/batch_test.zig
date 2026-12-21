//! The reference on the pair is B3 with the same 16 requests. Repeats of one batch and the two
//! ranks must match bit for bit. Different batch shapes may round apart (#727). Here a fixed token
//! stream keeps prefixes aligned, so a change of winner must be a near-tie at every such row.
//! This fixture supplies the other rank's part element by element. pair_test.zig runs both ranks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const wo_a = @import("deepseek_v41/decode/wo_a.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const near_tie_nats: f32 = 0.05;

/// The plugin's near-tie gate is stricter than the host's. At the first divergence,
/// the reference logit gap equals the logprob gap. Check the actual pick even if
/// another candidate is closer to the winner.
pub fn expectRounding(reference: []const f32, got: []const f32) !void {
    try testing.expectEqual(reference.len, got.len);
    var best: usize = 0;
    var picked: usize = 0;
    for (reference, got, 0..) |a, b, i| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteLogit;
        if (a > reference[best]) best = i;
        if (b > got[picked]) picked = i;
    }
    if (reference[best] - reference[picked] >= near_tie_nats) return error.WideGap;
}

test "dsv41_tp batch: a changed pick requires a gap under 0.05 nats" {
    const got = [_]f32{ 0, 1 };
    try expectRounding(&.{ 0.049, 0 }, &got);
    try testing.expectError(error.WideGap, expectRounding(&.{ 0.1, 0 }, &got));
    try testing.expectError(error.WideGap, expectRounding(&.{ near_tie_nats, 0 }, &got));
}

test "dsv41_tp batch: only a near-tied alternative can replace the winner" {
    const ref = [_]f32{ 2, 1.99, 1 };
    try expectRounding(&ref, &.{ 1.99, 2, 1 });
    try testing.expectError(error.WideGap, expectRounding(&ref, &.{ 1.99, 2, 3 }));
    try testing.expectError(error.NonFiniteLogit, expectRounding(&ref, &.{ 2, std.math.nan(f32), 1 }));
}

/// The other rank holds half of what this one does in a sum, and the same rows in a gather.
const Peer = struct {
    /// Sums run since the last look.
    var sums: usize = 0;

    fn ops(rank: u32) abi.DistOps {
        return .{ .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        sums += 1;
        const a: A = .{ .ctx = x.ctx };
        const half = mlx.mlx_array_new_float(0.5);
        defer _ = mlx.mlx_array_free(half);
        var other = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(other);
        var o = mlx.mlx_array_new();
        if (mlx.mlx_multiply(&other, a, half, mlx.gpuStream()) != 0 or mlx.mlx_astype(&other, other, mlx.mlx_array_dtype(a), mlx.gpuStream()) != 0 or
            mlx.mlx_add(&o, a, other, mlx.gpuStream()) != 0) return .refuse(.failed, "sum");
        out.* = .{ .ctx = o.ctx };
        return .ok;
    }

    fn gather(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const a: A = .{ .ctx = x.ctx };
        const both = mlx.mlx_vector_array_new_data(&[_]A{ a, a }, 2);
        defer _ = mlx.mlx_vector_array_free(both);
        var o = mlx.mlx_array_new();
        if (mlx.mlx_concatenate_axis(&o, both, 0, mlx.gpuStream()) != 0) return .refuse(.failed, "gather");
        out.* = .{ .ctx = o.ctx };
        return .ok;
    }
};

/// The requests' prompt lengths: both parities of the ratio-2 pool, under and past the window, one past the widest
/// decode-width call (its prompt takes the wide path).
const lens = [16]usize{ 1, 2, 16, 40, 7, 9, 3, 12, 5, 8, 15, 4, 13, 6, 11, 10 };
/// Steps every request is followed for past its prompt.
const steps = 8;

fn promptToken(k: usize, i: usize) u32 {
    return @intCast((k * 31 + i * 17 + 5) % 256);
}

fn stepToken(k: usize, t: usize) u32 {
    return @intCast((k * 13 + t * 41 + 3) % 256);
}

pub fn Rig(comptime P: type) type {
    return struct {
        const Self = @This();
        arena: std.heap.ArenaAllocator,
        td: testing.TmpDir,
        parsed: abi.Parsed = .{},
        m: *P.Model,
        vocab: usize,
        /// `alone[k][t]`: request k's logits on its own, after its prompt (t 0) and after its t-th step.
        alone: [lens.len][steps + 1][]const f32 = undefined,
        // All calls of a fixed schedule, including the singletons between batches.
        recorded: std.ArrayList([]const f32) = .empty,
        replay: ?usize = null,
        recording: bool = false,

        /// A pack loaded as rank `rank`, its drafter with `drafts` (whatever the kit's host runs).
        pub fn open(self: *Self, comptime pack: anytype, rank: u32, drafts: bool) !void {
            self.recorded = .empty;
            self.replay = null;
            self.recording = false;
            self.arena = .init(gpa);
            errdefer self.arena.deinit();
            const files: []const kit.sdk.fixture.File = try pack(self.arena.allocator(), 7);
            self.td = testing.tmpDir(.{});
            errdefer self.td.cleanup();
            for (files) |f| try self.td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
            var path: [std.fs.max_path_bytes]u8 = undefined;
            const dir = path[0..try self.td.dir.realPath(testing.io, &path)];
            const mem: kit.sdk.fixture.MemDir = .{ .files = files };
            const pd = mem.packDir();
            self.parsed = .{};
            try testing.expect(P.config.parse(&pd, .of(files[0].bytes), .{}, null, false, &self.parsed).isOk());
            errdefer P.config.freeParsed(&self.parsed);
            self.parsed.spec.native_stages = if (drafts) P.config.of(&self.parsed).dsparkStages() else 0;
            P.dist.* = Peer.ops(rank);
            const ctx: abi.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &self.parsed };
            self.m = try P.load(&ctx, mlx.gpuStream(), rank);
            self.vocab = self.m.mdl.vocab;
        }

        pub fn close(self: *Self) void {
            P.unload(self.m);
            P.config.freeParsed(&self.parsed);
            self.td.cleanup();
            self.arena.deinit();
        }

        /// The host's forward: `ids` at `slots`' `positions`, `[slots, vocab]` f32 in the arena. A decode step sums twice a
        /// layer for up to 32 slots together, as it does for one.
        pub fn call(self: *Self, mode: abi.Mode, slots: []const u32, positions: []const u32, ids: []const u32) ![]const f32 {
            const f: abi.Forward = .{ .mode = mode, .rows = @intCast(if (mode == .batched_rows) 1 else ids.len), .tokens = .of(ids), .slots = .of(slots), .positions = .of(positions) };
            var out: abi.ForwardOut = .{};
            Peer.sums = 0;
            const v = P.table.forward(self.m, &f, &out);
            if (!v.isOk()) {
                std.debug.print("forward: {s}\n", .{v.why.slice()});
                return error.Forward;
            }
            if (mode != .prefill) try testing.expectEqual(2 * self.m.mdl.n_layers * ((slots.len + 31) / 32), Peer.sums);
            const a: A = .{ .ctx = out.logits.ctx };
            defer _ = mlx.mlx_array_free(a);
            try mlx.check(mlx.mlx_array_eval(a));
            try testing.expectEqualSlices(c_int, &.{ @intCast(slots.len), @intCast(self.vocab) }, mlx.getShape(a));
            return self.observe((mlx.mlx_array_data_float32(a) orelse return error.NoData)[0 .. slots.len * self.vocab]);
        }

        fn observe(self: *Self, logits: []const f32) ![]const f32 {
            if (self.replay) |*i| {
                try testing.expect(i.* < self.recorded.items.len);
                const want = self.recorded.items[i.*];
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(logits));
                i.* += 1;
                return want;
            }
            const saved = try self.arena.allocator().dupe(f32, logits);
            if (self.recording) try self.recorded.append(self.arena.allocator(), saved);
            return saved;
        }

        /// Request `k`'s prompt in a fresh `slot`.
        pub fn prompt(self: *Self, slot: u32, k: usize) ![]const f32 {
            var ids: [64]u32 = undefined;
            for (ids[0..lens[k]], 0..) |*t, i| t.* = promptToken(k, i);
            return self.call(.prefill, &.{slot}, &.{0}, ids[0..lens[k]]);
        }

        pub fn release(self: *Self, slot: u32) void {
            P.table.release_slot.?(self.m, slot);
        }

        /// Every request on its own, one after another.
        pub fn runAlone(self: *Self) !void {
            for (&self.alone, 0..) |*mine, k| {
                mine[0] = try self.prompt(1, k);
                for (mine[1..], 0..) |*o, t| o.* = try self.call(.decode, &.{1}, &.{@intCast(lens[k] + t)}, &.{stepToken(k, t)});
                self.release(1);
            }
        }

        /// A live request: its slot, which of the sixteen it is, the steps it has taken.
        const Live = struct { slot: u32, k: usize, t: usize = 0 };

        fn start(self: *Self, slot: u32, k: usize) !Live {
            const got = try self.prompt(slot, k);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(self.alone[k][0]), std.mem.sliceAsBytes(got));
            return .{ .slot = slot, .k = k };
        }

        /// One batched step of `live`, taken from `first` on and round: each row must be its request's own.
        fn together(self: *Self, live: []Live, first: usize) !void {
            var slots: [35]u32 = undefined;
            var positions: [35]u32 = undefined;
            var ids: [35]u32 = undefined;
            const n = live.len;
            for (0..n) |i| {
                const r = &live[(first + i) % n];
                slots[i] = r.slot;
                positions[i] = @intCast(lens[r.k] + r.t);
                ids[i] = stepToken(r.k, r.t);
            }
            const got = try self.call(.batched_rows, slots[0..n], positions[0..n], ids[0..n]);
            for (0..n) |i| {
                const r = &live[(first + i) % n];
                r.t += 1;
                try expectRounding(self.alone[r.k][r.t], got[i * self.vocab ..][0..self.vocab]);
            }
        }

        /// Many `wo_a` launches with nothing between them to order them give each the bytes it gives alone. Nothing where the
        /// kernel declines the pack.
        pub fn overlaps(self: *Self) !void {
            const mdl = self.m.mdl;
            const ly = &mdl.layers[0];
            const n = 48;
            var sc = dsv41.Scope.init(gpa, mdl.s);
            defer sc.deinit();
            const h: usize = mdl.cfg.num_attention_heads;
            const vals = try self.arena.allocator().alloc(f32, h * mdl.cfg.head_dim);
            var launched: [2][n]A = undefined;
            for (&launched, [_]bool{ true, false }) |*ys, alone| {
                var rnd: std.Random.DefaultPrng = .init(3);
                for (ys, 0..) |*y, i| {
                    for (vals) |*v| v.* = 2 * rnd.random().float(f32) - 1;
                    const acc = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 1, @intCast(h), 1, @intCast(mdl.cfg.head_dim) }, 4, .float32));
                    const one = try sc.ones(&.{ 1, @intCast(h), 1 }, .float32);
                    y.* = try wo_a.apply(&sc, mdl, ly, mdl.dec.wo_a.?, dsv41.ropeFor(mdl, 0).inv, try sc.ints(&.{ @intCast(i), 1, 0, 8, 24, 0 }, &.{6}), acc, one, one) orelse return;
                    if (alone) try dsv41.evalAll(ys[i .. i + 1]);
                }
                try dsv41.evalAll(ys);
            }
            for (launched[0], launched[1], 0..) |a, b, i| {
                const size = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
                if (std.mem.eql(u8, mlx.mlx_array_data_uint8(a).?[0..size], mlx.mlx_array_data_uint8(b).?[0..size])) continue;
                std.debug.print("wo_a launch {d} of {d}: other bytes beside the others than alone\n", .{ i, n });
                return error.LaunchesShareState;
            }
        }

        /// A short prompt runs as two forwards, the second built before the first has finished on the GPU: the same bytes every
        /// time.
        pub fn repeats(self: *Self, times: usize) !void {
            for (0..times) |_| for (lens, 0..) |n, k| if (n > 2 and n <= 9) {
                _ = try self.start(1, k);
            };
            self.release(1);
        }

        /// From one request to more than a step takes, of mixed lengths, their order turning from step to step. Past 16 a
        /// step runs some launches in parts.
        pub fn widths(self: *Self, sizes: []const usize) !void {
            for (sizes) |n| {
                var live: [35]Live = undefined;
                for (live[0..n], 0..) |*r, i| r.* = try self.start(@intCast(100 + i), i % lens.len);
                for (0..3) |t| try self.together(live[0..n], t);
                for (live[0..n]) |r| self.release(r.slot);
                try testing.expectEqual(0, self.m.slots.count());
            }
        }

        /// A request ends in the middle of a batch, another takes its slot id while the rest go on, and one steps alone between
        /// two batches.
        pub fn churn(self: *Self) !void {
            var live: [4]Live = undefined;
            for (&live, [_]usize{ 4, 1, 3, 2 }, 0..) |*r, k, i| r.* = try self.start(@intCast(10 + i), k);
            for (0..2) |t| try self.together(&live, t);
            self.release(live[1].slot);
            try testing.expectEqual(3, self.m.slots.count());
            var rest = [_]Live{ live[0], live[2], live[3] };
            try self.together(&rest, 0);
            live = .{ rest[0], try self.start(11, 5), rest[1], rest[2] };
            try self.together(&live, 2);
            const one = &live[2];
            try expectRounding(self.alone[one.k][one.t + 1], try self.call(.decode, &.{one.slot}, &.{@intCast(lens[one.k] + one.t)}, &.{stepToken(one.k, one.t)}));
            one.t += 1;
            try self.together(&live, 1);
            // A prompt on a live slot id starts it over (the host's warmup slot does this).
            live[0] = try self.start(live[0].slot, 6);
            try self.together(&live, 3);
            for (live) |r| self.release(r.slot);
            try testing.expectEqual(0, self.m.slots.count());
        }
    };
}

pub fn run(comptime P: type, comptime pack: anytype, rank: u32) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, rank, false);
    defer rig.close();
    try rig.overlaps();
    try rig.runAlone();
    try rig.repeats(10);
    const tracing = &rig.m.mdl.batch.trace;
    tracing.* = null;
    rig.recording = true;
    for (0..2) |pass| {
        if (pass == 1) rig.replay = 0;
        try rig.widths(&.{ 1, 2, 4, 16, 17, 31, 32, 35 });
        try rig.churn();
        // `DSV41TP_PROFILE`: waiting at the stages on the repeat must preserve the bytes.
        if (pass == 1) tracing.* = .{};
        try rig.widths(&.{ 2, 16 });
    }
    try testing.expectEqual(rig.recorded.items.len, rig.replay.?);
    try testing.expectEqual(2, tracing.*.?.waited);
}

/// A full group on the release kernels. All slots reject their drafts on the first pass through
/// the trunk, so the second token follows the same prefix as the fixed-input reference. A slot
/// with a zero cap in round one must be able to draft in round two.
pub fn groups(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    try rig.runAlone();
    const nd = P.drafter;
    const n = lens.len;
    var saved: [2][n]abi.Round = undefined;
    rig.recording = true;
    for (0..2) |pass| {
        if (pass == 1) rig.replay = 0;
        var slots: [n]u32 = undefined;
        for (&slots, 0..) |*slot, i| {
            slot.* = @intCast(100 - i);
            _ = try rig.start(slot.*, i);
        }
        defer for (slots) |slot| rig.release(slot);
        for (&saved, 0..) |*rounds, t| {
            var ids: [n]u32 = undefined;
            var pos: [n]u32 = undefined;
            var fs: [n]abi.Forward = undefined;
            var outs: [n]abi.ForwardOut = @splat(.{});
            var keep: [n]u32 = undefined;
            for (&fs, 0..) |*f, i| {
                ids[i] = stepToken(i, t);
                pos[i] = @intCast(lens[i] + t);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .slots = .of(slots[i..][0..1]),
                    .tokens = .of(ids[i..][0..1]),
                    .positions = .of(pos[i..][0..1]),
                    .accept_cap = if (t == 0) @intCast(i % 4) else 3,
                    .settles_round = true,
                };
                keep[i] = if (t == 0) 0 else @intCast(i % 4);
            }
            Peer.sums = 0;
            try testing.expect(nd.verify_group.?(rig.m, &fs, &outs, n).isOk());
            defer for (outs) |o| {
                _ = mlx.mlx_array_free(.{ .ctx = o.logits.ctx });
            };
            const mdl = rig.m.mdl;
            try testing.expectEqual(2 * (mdl.n_layers + mdl.dspark.?.stages.len), Peer.sums);
            for (outs, fs, 0..) |o, f, i| {
                try testing.expectEqual(f.accept_cap + 1, o.round.n);
                try testing.expectEqual(ids[i], o.round.tokens[0]);
                if (pass == 0) rounds[i] = o.round else try testing.expectEqualDeep(rounds[i], o.round);
                const x: A = .{ .ctx = o.logits.ctx };
                try mlx.check(mlx.mlx_array_eval(x));
                try testing.expectEqualSlices(c_int, &.{ @intCast(o.round.n), @intCast(rig.vocab) }, mlx.getShape(x));
                const rows = try rig.observe(mlx.mlx_array_data_float32(x).?[0 .. o.round.n * rig.vocab]);
                try expectRounding(rig.alone[i][t + 1], rows[0..rig.vocab]);
            }
            try testing.expect(nd.finish_group.?(rig.m, &slots, &keep, &outs, n).isOk());
            for (outs, 0..) |o, i| try testing.expectEqual(pos[i] + 1 + keep[i], o.round.position);
        }
    }
    try testing.expectEqual(rig.recorded.items.len, rig.replay.?);
}
