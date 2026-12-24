//! The drafter against the reference implementation's numbers, on the target's rows as the reference computed them.
//! `drafter.safetensors`: two blocks, one behind so few tokens that the target's layers read them all and one behind more.

const std = @import("std");
const kit = @import("mlx_serve");
const fixture = @import("fixture.zig");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const drafter = @import("drafter.zig");

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const testing = std.testing;
const A = mlx.mlx_array;

const near = 1e-3;
const gpa = std.heap.c_allocator;
const tiny: drafter.Facts = .{ .targets = &.{ 1, 5 }, .mask_id = 245, .block = 8 };

const Shape = struct { []const u8, []const c_int };
const layer_shapes = [_]Shape{
    .{ "input_layernorm.weight", &.{64} },
    .{ "post_attention_layernorm.weight", &.{64} },
    .{ "self_attn.q_a_proj.weight", &.{ 64, 64 } },
    .{ "self_attn.q_a_layernorm.weight", &.{64} },
    .{ "self_attn.q_b_proj.weight", &.{ 128, 64 } },
    .{ "self_attn.kv_a_proj_with_mqa.weight", &.{ 72, 64 } },
    .{ "self_attn.kv_a_layernorm.weight", &.{64} },
    .{ "self_attn.kv_b_proj.weight", &.{ 224, 64 } },
    .{ "self_attn.linear_gate.weight", &.{ 128, 64 } },
    .{ "self_attn.o_proj.weight", &.{ 64, 128 } },
    .{ "self_attn.post_proj_norm.weight", &.{64} },
    .{ "self_attn.learnable_sink_param", &.{4} },
    .{ "mlp.gate_proj.weight", &.{ 128, 64 } },
    .{ "mlp.up_proj.weight", &.{ 128, 64 } },
    .{ "mlp.down_proj.weight", &.{ 64, 128 } },
};
const other_shapes = [_]Shape{
    .{ "final_norm.weight", &.{64} },
    .{ "mtp_fusion.enorm.weight", &.{64} },
    .{ "mtp_fusion.hnorm.weight", &.{64} },
    .{ "mtp_fusion.eh_proj.weight", &.{ 64, 128 } },
    .{ "mtp_fusion.gate", &.{64} },
    .{ "mtp_fusion.gate1", &.{64} },
    .{ "mtp_fusion.gate2", &.{64} },
    .{ "logit_correction.hidden_norm.weight", &.{64} },
    .{ "logit_correction.embed_norm.weight", &.{64} },
    .{ "logit_correction.gate_proj.weight", &.{ 64, 128 } },
    .{ "logit_correction.up_proj.weight", &.{ 64, 128 } },
    .{ "logit_correction.down_proj.weight", &.{ 64, 64 } },
    .{ "logit_correction.out_proj.weight", &.{ 256, 64 } },
    .{ "logit_correction.slot_scale", &.{7} },
    .{ "confidence_head.proj.weight", &.{ 1, 128 } },
    .{ "confidence_head.proj.bias", &.{1} },
};

/// Tensor `name` by the reference's formula.
fn tensor(g: *ops.Graph, name: []const u8, shape: []const c_int) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const x = try g.a.alloc(f32, n);
    defer g.a.free(x);
    fixture.fill(name, x);
    return g.fromSlice(f32, x, shape);
}

fn put(g: *ops.Graph, pack: *weights.Pack, name: []const u8, shape: []const c_int) !void {
    var own = g.scope();
    defer own.deinit();
    try pack.put(name, g.escape(try tensor(&own, name, shape)));
}

/// The tiny drafter; `g` holds its weights, `a` its slices.
pub fn tinyDrafter(a: std.mem.Allocator, g: *ops.Graph, cfg: *const config.Config, tp: weights.Tp) !drafter.Drafter {
    var pack: weights.Pack = .init(testing.allocator);
    defer pack.deinit();
    for (0..tiny.targets.len) |i| for (layer_shapes) |s| try put(g, &pack, try std.fmt.allocPrint(a, "model.dfly_layers.{d}.{s}", .{ i, s[0] }), s[1]);
    for (other_shapes) |s| try put(g, &pack, try std.fmt.allocPrint(a, "model.dfly_layers.{s}", .{s[0]}), s[1]);
    const d: drafter.Drafter = try .read(a, &.{ .g = g, .src = &pack, .cfg = cfg, .tp = tp }, &tiny);
    // Every tensor of the drafter is read, by its own name.
    try testing.expectEqual(0, pack.count());
    return d;
}

/// The drafter and what it reads of the target, whole or as one rank.
const Bench = struct {
    g: ops.Graph,
    arena: std.heap.ArenaAllocator,
    parsed: abi.Parsed = .{},
    ref: kit.weights.load.Weights,
    d: drafter.Drafter,
    t: drafter.Target,

    fn open(b: *Bench, tp: weights.Tp) !void {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "reference", .data = @embedFile("drafter.safetensors") });
        b.arena = .init(testing.allocator);
        errdefer b.arena.deinit();
        const a = b.arena.allocator();
        var path: [std.fs.max_path_bytes]u8 = undefined;
        b.ref = try kit.weights.load.loadWeightsSingleFile(testing.allocator, try std.fmt.allocPrint(a, "{s}/reference", .{path[0..try tmp.dir.realPath(testing.io, &path)]}));
        errdefer b.ref.deinit();
        // The file goes with this call.
        var it = b.ref.map.valueIterator();
        while (it.next()) |x| try ops.eval(x.*);
        b.g = .init(gpa, mlx.mlx_default_cpu_stream_new());
        errdefer b.g.deinit();
        const none: kit.sdk.fixture.MemDir = .{ .files = &.{} };
        b.parsed = .{};
        try testing.expect(config.parse(&none.packDir(), .of(fixture.config_json), .{}, null, true, &b.parsed).isOk());
        errdefer config.freeParsed(&b.parsed);
        const cfg = config.of(&b.parsed);

        b.d = try tinyDrafter(a, &b.g, cfg, tp);
        var pack: weights.Pack = .init(testing.allocator);
        defer pack.deinit();
        for ([_][]const u8{ "model.embed_tokens.weight", "lm_head.weight" }) |name| try put(&b.g, &pack, name, &.{ 256, 64 });
        const r: weights.Reader = .{ .g = &b.g, .src = &pack, .cfg = cfg, .tp = tp };
        b.t = .{ .cfg = cfg, .embed = try r.get("model.embed_tokens.weight", .{}), .head = try r.matrix("lm_head", .{}), .turns = try facts.turns(&b.g, cfg), .tp = tp };
    }

    fn close(b: *Bench) void {
        config.freeParsed(&b.parsed);
        b.g.deinit();
        b.ref.deinit();
        b.arena.deinit();
    }

    /// The reference's block `which`; the caches go on behind it with rows it may not read.
    fn source(b: *Bench, g: *ops.Graph, a: std.mem.Allocator, which: usize) !drafter.Source {
        const k: c_int = @intCast(which);
        const past: u32 = @intCast((mlx.mlx_array_data_int32(b.ref.get("past").?) orelse return error.NoData)[which]);
        const history = try a.alloc(A, tiny.targets.len);
        const best = b.t.cfg.index_topk / config.pool - 1;
        const seen = (mlx.mlx_array_data_uint8(b.ref.get("picked").?) orelse return error.NoData);
        const own = (past - 1) / config.pool;
        for (history, 0..) |*h, i| {
            const l: c_int = @intCast(i);
            const cached = try g.reshape(try g.sliceAxis(b.ref.get("latents").?, 0, l, l + 1), &.{ 98, 72 });
            if (own <= best) {
                h.* = try drafter.history(g, cached, null, past);
                continue;
            }
            const ids = try a.alloc(i32, best);
            var n: usize = 0;
            for (0..own) |at| if (seen[(i * 2 + which) * 98 + at * config.pool] != 0) {
                ids[n] = @intCast(at);
                n += 1;
            };
            try testing.expectEqual(best, n);
            h.* = try drafter.history(g, cached, try g.fromSlice(i32, ids, &.{ 1, @intCast(best) }), past);
        }
        return .{ .past = past, .hidden = try g.sliceAxis(b.ref.get("final").?, 0, k, k + 1), .history = history };
    }

    /// The blocks `which` as one pass of `depth` drafts, held to the reference.
    fn expectNear(b: *Bench, which: []const usize, depth: usize) !void {
        var g = b.g.scope();
        defer g.deinit();
        const a = b.arena.allocator();
        const from = try a.alloc(drafter.Source, which.len);
        const order = try a.alloc(i32, which.len);
        for (from, order, which) |*f, *o, w| {
            f.* = try b.source(&g, a, w);
            o.* = @intCast(w);
        }
        const rows = try g.fromSlice(i32, order, &.{@intCast(which.len)});
        const first = try g.take(b.ref.get("ids").?, try g.take(b.ref.get("past").?, rows, 0), 0);
        const n: c_int = @intCast(depth);
        const h = try drafter.block(&b.d, &b.t, &g, from, first, depth);
        try expectClose(&g, try g.reshape(h, &.{ @intCast(which.len), n, 64 }), try g.sliceAxis(try g.take(b.ref.get("hidden").?, rows, 0), 1, 0, n));
        const got = try drafter.draft(&b.d, &b.t, &g, from, first, depth);
        try expectClose(&g, got.sure, try g.sliceAxis(try g.take(b.ref.get("confidence").?, rows, 0), 1, 0, n));
        const want = try g.sliceAxis(try g.take(b.ref.get("tokens").?, rows, 0), 1, 0, n);
        try expectClose(&g, try g.astype(got.ids, .float32), try g.astype(want, .float32));
    }
};

fn expectClose(g: *ops.Graph, got: A, want: A) !void {
    try testing.expectEqualSlices(c_int, ops.shape(want), ops.shape(got));
    const far = try g.max(try g.reshape(try g.abs(try g.sub(got, want)), &.{-1}), 0, false);
    try ops.eval(far);
    var d: f32 = undefined;
    try mlx.check(mlx.mlx_array_item_float32(&d, far));
    if (!(d < near)) return error.FarFromReference;
}

test "hy41_tp: the drafter gives the reference's rows, tokens and confidences, for one block and for several at any depth" {
    var b: Bench = undefined;
    try b.open(.{});
    defer b.close();
    try b.expectNear(&.{0}, 7);
    try b.expectNear(&.{1}, 7);
    try b.expectNear(&.{1}, 1);
    try b.expectNear(&.{ 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0 }, 5);
}

/// The link between two ranks that run in turns, over and over. What a rank hands in for a draft hangs on the drafts before it alone, so
/// each run is given one more true part of the other rank, and the last one all of them.
const Link = struct {
    ranks: [2]Bench = undefined,
    parts: [2][tiny.block - 1]A = @splat(@splat(.{})),
    running: usize = 0,
    gathers: usize = 0,

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const l: *Link = @ptrCast(@alignCast(ctx.?));
        const y = l.join(.{ .ctx = x.ctx }) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn sum(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
        return .refuse(.failed, "the drafter sums nothing over the ranks");
    }

    fn join(l: *Link, x: A) !A {
        try ops.eval(x);
        const mine = &l.parts[l.running][l.gathers];
        const other = l.parts[l.running ^ 1][l.gathers];
        l.gathers += 1;
        const g = &l.ranks[l.running].g;
        mine.* = try g.keep(x);
        const theirs = if (other.ctx == null) x else other;
        const y = try g.concat(if (l.running == 0) &.{ x, theirs } else &.{ theirs, x }, 0);
        try ops.eval(y);
        return g.escape(y);
    }
};

test "hy41_tp: two ranks, each with half of the vocabulary, draft the reference's tokens with one gather a draft and no sum" {
    var l: Link = .{};
    for (&l.ranks, 0..) |*b, rank| {
        errdefer if (rank == 1) l.ranks[0].close();
        try b.open(.{ .rank = @intCast(rank), .world_size = 2, .ops = .{ .ctx = &l, .rank = @intCast(rank), .world_size = 2, .all_sum = &Link.sum, .all_gather = &Link.gather } });
    }
    defer for (&l.ranks) |*b| b.close();
    const depth = tiny.block - 1;
    for (0..depth + 1) |run| for (&l.ranks, 0..) |*b, rank| {
        l.running = rank;
        l.gathers = 0;
        const near_it = b.expectNear(&.{ 0, 1 }, depth);
        if (run == depth) try near_it else near_it catch |e| if (e != error.FarFromReference) return e;
        try testing.expectEqual(depth, l.gathers);
    };
}
