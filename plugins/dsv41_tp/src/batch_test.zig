//! Batched decode against each request alone, through the plugin's own table: a request's logits must be the same bytes
//! whoever shares its steps. One rank runs here. The other rank's part of a collective is made from this rank's own, element
//! by element, so a request's sums depend on its own row alone, as they do on a pair; `pair_test.zig` runs both ranks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const batch = @import("deepseek_v41/batch.zig");
const attn = @import("deepseek_v41/decode/attn.zig");
const wo_a = @import("deepseek_v41/decode/wo_a.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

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

        /// A pack loaded as rank `rank`, its drafter with `drafts` (whatever the kit's host runs).
        pub fn open(self: *Self, comptime pack: anytype, rank: u32, drafts: bool) !void {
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
            return self.arena.allocator().dupe(f32, (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0 .. slots.len * self.vocab]);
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
            try self.same(try self.prompt(slot, k), k, 0);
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
                try self.same(got[i * self.vocab ..][0..self.vocab], r.k, r.t);
            }
        }

        fn same(self: *Self, got: []const f32, k: usize, t: usize) !void {
            const want = self.alone[k][t];
            if (std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want))) return;
            var worst: f32 = 0;
            for (got, want) |a, b| worst = @max(worst, @abs(a - b));
            std.debug.print("request {d} (prompt {d}) step {d}: not its own logits, off by up to {e}\n", .{ k, lens[k], t, worst });
            return error.NotItsOwnLogits;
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
            try self.same(try self.call(.decode, &.{one.slot}, &.{@intCast(lens[one.k] + one.t)}, &.{stepToken(one.k, one.t)}), one.k, one.t + 1);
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

const widths = [_]usize{ 2, 3, 8, 9, 16 };

fn randomArray(sc: *dsv41.Scope, rnd: std.Random, shape: []const c_int, dt: mlx.mlx_dtype) !A {
    var len: usize = 1;
    for (shape) |d| len *= @intCast(d);
    const vals = try gpa.alloc(f32, len);
    defer gpa.free(vals);
    for (vals) |*v| v.* = 2 * rnd.float(f32) - 1;
    return sc.astype(try sc.keep(mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float32)), dt);
}

/// Both launches have been evaluated. Compare the raw words, including f32 mixes and route weights.
fn expectRow(stage: []const u8, got: A, n: usize, i: usize, lone: A) !void {
    try testing.expectEqual(mlx.mlx_array_dtype(lone), mlx.mlx_array_dtype(got));
    try testing.expectEqual(1, mlx.getShape(lone)[0]);
    try testing.expectEqual(@as(c_int, @intCast(n)), mlx.getShape(got)[0]);
    try testing.expectEqualSlices(c_int, mlx.getShape(lone)[1..], mlx.getShape(got)[1..]);
    const size = mlx.mlx_array_size(lone) * mlx.mlx_array_itemsize(lone);
    const want = mlx.mlx_array_data_uint8(lone).?[0..size];
    const have = mlx.mlx_array_data_uint8(got).?[i * size ..][0..size];
    if (!std.mem.eql(u8, want, have)) {
        std.debug.print("{s} row {d} of {d} differs from its lone launch\n", .{ stage, i, n });
        return error.NotItsOwnRow;
    }
}

fn checkFfnPre(m: *const dsv41.Dsv41Model) !void {
    var rnd: std.Random.DefaultPrng = .init(7);
    const d: c_int = @intCast(m.cfg.hidden_size);
    const hc: c_int = @intCast(m.cfg.dsv4_hc_mult);
    for (widths) |n| {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const rows: c_int = @intCast(n);
        const x = try randomArray(&sc, rnd.random(), &.{ rows, hc, d }, m.act);
        const ao = try randomArray(&sc, rnd.random(), &.{ rows, d }, m.act);
        const z = try randomArray(&sc, rnd.random(), &.{ rows, (2 + hc) * hc }, .float32);
        const sa = try dsv41.hcSplitWide(&sc, m, z, try dsv41.hcEps(&sc, m));
        const got = try batch.ffnIn(&sc, m, 0, x, ao, &sa);
        try dsv41.evalAll(&got);
        for (0..n) |i| {
            const sp: dsv41.Split = .{
                .pre = try sc.slice(sa.pre, 0, i, i + 1),
                .post = try sc.slice(sa.post, 0, i, i + 1),
                .comb = try sc.slice(sa.comb, 0, i, i + 1),
            };
            var lone: [7]A = undefined;
            try testing.expect(try dsv41.ffnPreOne(&sc, m, &m.layers[0], try sc.slice(x, 0, i, i + 1), try sc.slice(ao, 0, i, i + 1), &sp, &lone));
            try dsv41.evalAll(&lone);
            for (got, lone, [_][]const u8{ "stream", "pre", "post", "comb", "norm", "routes", "weights" }) |a, b, name|
                try expectRow(name, a, n, i, b);
        }
    }
}

fn checkWoA(m: *const dsv41.Dsv41Model) !void {
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(11);
    const h: c_int = @intCast(m.cfg.num_attention_heads);
    const inv = dsv41.ropeFor(m, 0).inv;
    var at: [16]usize = undefined;
    var parts: [16]attn.Partials = undefined;
    var lone: [16]A = undefined;
    for (&at, &parts, &lone, 0..) |*pos, *p, *y, i| {
        pos.* = (997 * i + 41) % 4096;
        p.* = .{
            .acc = try randomArray(&sc, rnd.random(), &.{ 1, h, 3, 512 }, .float32),
            .m = try randomArray(&sc, rnd.random(), &.{ 1, h, 3 }, .float32),
            .l = try sc.ones(&.{ 1, h, 3 }, .float32),
            .splits = 3,
        };
        const meta = try sc.ints(&.{ @intCast(pos.*), 1, 0, 8, 24, 0 }, &.{6});
        y.* = try wo_a.apply(&sc, m, &m.layers[0], m.dec.wo_a.?, inv, meta, p.acc, p.m, p.l) orelse return error.LoneWoADeclined;
        try dsv41.evalAll(lone[i .. i + 1]);
    }
    // Include odd runs past three, where the vector loop takes a final unpaired row.
    for (2..17) |n| {
        const got = try batch.joinedWoA(&sc, m, 0, m.batch.wo_a.?, at[0..n], parts[0..n]) orelse return error.BatchWoADeclined;
        try dsv41.evalAll(&.{got});
        for (lone[0..n], 0..) |y, i| try expectRow("wo_a", got, n, i, y);
    }
}

fn checkQmvTwin(m: *const dsv41.Dsv41Model) !void {
    const twin = m.batch.twin orelse return error.QmvTwinDisabled;
    const l = &m.layers[0].wo_b;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(13);
    const x = try randomArray(&sc, rnd.random(), &.{ 16, 4 * mlx.getShape(l.w)[1] }, m.act);
    var lone: [16]A = undefined;
    for (&lone, 0..) |*y, i| y.* = try l.apply(&sc, try sc.slice(x, 0, i, i + 1));
    try dsv41.evalAll(&lone);
    for (widths) |n| {
        const got = try sc.keep(try twin.linear(sc.s, try sc.slice(x, 0, 0, n), l.w, l.s) orelse return error.QmvTwinDeclined);
        try dsv41.evalAll(&.{got});
        for (lone[0..n], 0..) |y, i| try expectRow("qmv_twin", got, n, i, y);
    }
}

pub fn run(comptime P: type, comptime pack: anytype, rank: u32) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, rank, false);
    defer rig.close();
    if (comptime pack == @import("deepseek_v4/fixture.zig").v41ReleaseFiles) {
        try checkFfnPre(rig.m.mdl);
        try checkWoA(rig.m.mdl);
        try checkQmvTwin(rig.m.mdl);
    }
    try rig.overlaps();
    try rig.runAlone();
    try rig.repeats(10);
    const tracing = &rig.m.mdl.batch.trace;
    tracing.* = null;
    try rig.widths(&.{ 1, 2, 3, 4, 8, 9, 16, 17, 31, 32, 35 });
    try rig.churn();
    // `DSV41TP_PROFILE`: the steps that wait and the ones between them give the same bytes.
    tracing.* = .{};
    try rig.widths(&.{ 2, 16 });
    try testing.expectEqual(2, tracing.*.?.waited);
}
