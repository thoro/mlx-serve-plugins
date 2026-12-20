//! dsv41-tp: DeepSeek-V4.1 served on a two-Mac tensor pair through the server's generic tensor route. Each Mac holds
//! half of every expert and attention head and runs the whole forward on the same ids; the ranks meet only in the
//! collectives the host lends (`LoadCtx.distOps`). The model is the server's own, copied (`src/deepseek_v41`, pinned by
//! `MLX_SERVE_REF`); this file is its table for the pair. A load anywhere but on a two-rank tensor group is refused by
//! name, so a marked pack on one Mac fails its load rather than running on another path.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const dsv41 = @import("src/deepseek_v41/deepseek_v41.zig");
const bill_mod = @import("src/deepseek_v41/bill.zig");
const shard = @import("src/shard.zig");
const fixture = @import("src/deepseek_v4/fixture.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "dsv41-tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill_mod.bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .release_slot = &releaseSlot,
    .cache = &.{ .layout = &layout, .state_bytes = &stateBytes },
    .weights = &.{ .keep_key = &keepNone, .resident_bytes = &residentBytes },
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline },
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const Model = struct {
    cfg: config.Config,
    weights: kit.weights.resident.Weights,
    mdl: *dsv41.Dsv41Model,
    s: mlx.mlx_stream,
};

/// The host's collectives for this load: the copied model's sum and gather hooks reach them here.
var dist: abi.DistOps = undefined;

fn collective(comptime which: enum { sum, gather }) *const fn (A) anyerror!A {
    return &struct {
        fn call(x: A) anyerror!A {
            const f = if (which == .sum) dist.all_sum else dist.all_gather;
            var out: abi.Array = .{};
            const v = f(dist.ctx, .{ .ctx = x.ctx }, &out);
            if (!v.isOk()) {
                std.log.err("dsv41-tp: the tensor {t} failed: {s}", .{ which, v.why.slice() });
                return error.Dsv41TpCollective;
            }
            return .{ .ctx = out.ctx };
        }
    }.call;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d = ctx.distOps() orelse {
        out.* = Verdict.refuse(.unsupported, "dsv41-tp: serves a two-Mac tensor pair only (--dist tensor); this load has no tensor group. Remove mlx-serve-dsv41-tp.json from the pack to serve it on one Mac");
        return null;
    };
    if (d.world_size != 2 or d.rank > 1) {
        out.* = Verdict.refuse(.unsupported, "dsv41-tp: serves a two-Mac tensor pair only; this tensor group is not two ranks");
        return null;
    }
    dist = d.*;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    return loadModel(ctx, s, d.rank) catch |e| {
        std.log.err("dsv41-tp: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "dsv41-tp: out of memory"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

fn loadModel(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, rank: u32) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = ctx.model_dir.slice();
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.cfg = config.of(ctx.parsed).*;
    m.s = s;
    m.weights = try dsv41.loadPack(io, gpa, dir);
    errdefer m.weights.deinit();
    const sh: kit.weights.shard.Shard = .{ .rank = rank, .size = 2 };
    try shard.shardExperts(&m.weights, sh);
    dsv41.clusterHooks().tp_sum = collective(.sum);
    dsv41.clusterHooks().tp_gather = collective(.gather);
    errdefer dsv41.clusterHooks().* = .{};
    m.mdl = try dsv41.init(gpa, &m.cfg, &m.weights, s, .{ .tp = sh, .pack_dir = dir });
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.mdl.deinit();
    m.weights.deinit();
    dsv41.clusterHooks().* = .{};
    gpa.destroy(m);
}

/// One forward on the module's one state, the same on both ranks: the host hands each rank the same ids, position
/// and logits mode. A prompt comes whole (`Caps.whole_prompt_prefill`).
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (f.mode == .batched_rows or f.slots.len > 1 or f.rows == 0) return Verdict.refuse(.unsupported, "dsv41-tp: one slot's rows at a time");
    if (f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "dsv41-tp: no layer capture");
    const ids = f.tokens.slice();
    if (ids.len != f.rows) return Verdict.refuse(.unsupported, "dsv41-tp: the tensor route hands the ids on the host");
    const pos: usize = if (f.positions.len > 0) f.positions.slice()[0] else 0;
    if (pos != 0 and (m.mdl.dec_state == null or m.mdl.dec_state.?.n != pos)) return Verdict.refuse(.failed, "dsv41-tp: the position does not follow the model's state");
    for (ids) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41-tp: token id past the vocabulary");
    const progress = if (f.size >= @offsetOf(abi.Forward, "progress") + @sizeOf(?*u64)) f.progress else null;
    const logits = run(m, ids, pos, f.logits, progress) catch |e| {
        std.log.err("dsv41-tp: the forward failed: {t}", .{e});
        return Verdict.named(.failed, @errorName(e));
    };
    if (f.logits == .none) {
        if (logits.ctx != null) _ = mlx.mlx_array_free(logits);
    } else out.logits = .{ .ctx = logits.ctx };
    return .ok;
}

/// A fresh prompt runs as the server's own pair runs it: every id but the last in chunks, the last as a step of its own.
fn run(m: *Model, ids: []const u32, pos: usize, want: abi.Logits, progress: ?*u64) !A {
    const mdl = m.mdl;
    var at: usize = 0;
    if (pos == 0) {
        try dsv41.reset(mdl, gpa);
        if (want != .all_rows) {
            try dsv41.armPrompt(mdl, ids);
            const prefix = ids.len - 1;
            while (at < prefix) {
                const end = dsv41.chunkEnd(mdl, at, prefix);
                try dsv41.extendPrompt(mdl, gpa, ids[at..end], ids.len - end);
                at = end;
                if (progress) |p| @atomicStore(u64, p, at, .monotonic);
            }
        }
    }
    const logits = try (if (want == .all_rows) dsv41.extendAll(mdl, gpa, ids) else dsv41.extendLast(mdl, gpa, ids[at..]));
    if (progress) |p| @atomicStore(u64, p, ids.len, .monotonic);
    if (want == .none) {
        // Both ranks finish the step's collectives here: the host evaluates nothing it was not handed.
        defer if (logits.ctx != null) {
            _ = mlx.mlx_array_free(logits);
        };
        if (logits.ctx != null) try mlx.check(mlx.mlx_array_eval(logits));
        return .{ .ctx = null };
    }
    defer _ = mlx.mlx_array_free(logits);
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, logits, &[_]c_int{ -1, @intCast(mdl.vocab) }, 2, m.s));
    return o;
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    _ = slot;
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.mdl.dec_state) |*st| st.deinit();
    m.mdl.dec_state = null;
}

/// A KV source grows its compressed rows; a compressed layer that is not one reads the last source at or above it;
/// a ratio-0 layer keeps its window. All of it lives in the module's state, never in the engine's cache.
fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    _ = span;
    const c = config.of(p);
    const n = @min(c.num_hidden_layers, cap);
    var source: i16 = -1;
    for (out[0..n], 0..) |*l, li| {
        const ratio = c.dsv4_compress_ratios[li];
        const own = (c.dsv41_kv_sources >> @intCast(li)) & 1 != 0;
        if (own) source = @intCast(li);
        l.* = if (ratio == 0)
            .{ .kind = .sliding, .window = c.sliding_window, .kv_heads = 1, .k_dim = c.head_dim }
        else
            .{ .kind = .full, .kv_source = if (own) -1 else source, .kv_heads = 1, .k_dim = c.head_dim / ratio };
    }
    return n;
}

fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    return if (m.mdl.dec_state) |*st| dsv41.stateBytes(st) else 0;
}

/// The plugin reads its own weights (`dsv41.loadPack`) and cuts its half itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    _ = settings_json;
    out.* = dsv41.residentDiskBytes(gpa, model_dir.slice(), config.of(p), shards) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn distPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn distServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "dsv41-tp: a tensor pair only, never a layer split");
}

/// Two ranks, each holding half of every head, output group and expert width in whole quant groups.
fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    const c = config.of(p);
    const group = @max(c.quant_group_size, 1);
    return hosts == 2 and c.num_attention_heads % 2 == 0 and c.dsv4_o_groups % 2 == 0 and
        (c.moe_intermediate_size / 2) % group == 0 and c.moe_intermediate_size % 2 == 0;
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

/// The oracle's tiny V4.1 pack, marked for a pair. The suite's load has no tensor group, so the load refuses it as
/// unsupported, by name.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const files = try fixture.v41Files(a, 7);
    const marked = try a.alloc(kit.sdk.fixture.File, files.len + 1);
    @memcpy(marked[0..files.len], files);
    marked[files.len] = .{ .name = config.marker, .bytes = "{}\n" };
    return .{ .files = marked };
}

// ── tests ──

const testing = std.testing;
const pair_test = @import("src/pair_test.zig");

fn noCollective(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.failed, "no collective in a test");
}

test "dsv41-tp: a load off a two-rank tensor group is refused by name, before anything loads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try conformanceFixture(arena.allocator());
    const mem: kit.sdk.fixture.MemDir = .{ .files = fx.files };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_marker, config.claims(.of("deepseek_v41"), .of(fixture.v41_config), &dir));
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, .of(fixture.v41_config), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    var ctx: abi.LoadCtx = .{ .model_dir = .of("/nonexistent"), .dir = &dir, .parsed = &p };
    var v: Verdict = .ok;
    try testing.expect(load(&ctx, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "two-Mac tensor pair") != null);
    const three: abi.DistOps = .{ .rank = 0, .world_size = 3, .all_sum = &noCollective, .all_gather = &noCollective };
    ctx.dist = &three;
    v = .ok;
    try testing.expect(load(&ctx, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "not two ranks") != null);
}

test "dsv41-tp: a pack splits across exactly two ranks and never by layers" {
    var p: abi.Parsed = .{};
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = config.marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const d = table.dist.?;
    try testing.expect(d.supportsTensor(&p, 2));
    try testing.expect(!d.supportsTensor(&p, 3) and !d.supportsTensor(&p, 4));
    try testing.expect(!d.supportsPipeline(&p, 2));
}

test "dsv41-tp: each rank keeps its half of a cut tensor and all of a whole one" {
    const vals = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    for ([_]u32{ 0, 1 }) |rank| {
        var w = kit.weights.resident.Weights.init(testing.allocator);
        defer w.deinit();
        try w.put("layers.0.attn.wq_b.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 4, 2 }, 2, .float32));
        try w.put("layers.0.ffn.experts.w2.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 2, 4 }, 3, .float32));
        try w.put("layers.0.ffn.gate.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4 }, 2, .float32));
        try shard.shardExperts(&w, .{ .rank = rank, .size = 2 });
        const want = [_][3][]const f32{
            .{ &.{ 0, 1, 2, 3 }, &.{ 0, 1, 4, 5 }, &vals },
            .{ &.{ 4, 5, 6, 7 }, &.{ 2, 3, 6, 7 }, &vals },
        };
        for ([_][]const u8{ "layers.0.attn.wq_b.weight", "layers.0.ffn.experts.w2.weight", "layers.0.ffn.gate.weight" }, want[rank]) |name, exp| {
            const a = w.get(name).?;
            try mlx.check(mlx.mlx_array_eval(a));
            try testing.expectEqualSlices(f32, exp, (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..exp.len]);
        }
    }
}

test "dsv41-tp: both ranks of a pair end a prompt and the steps after it on the same logits" {
    try pair_test.run(Model, loadModel, unload, run, &dist, conformanceFixture, config);
}

test {
    _ = config;
    _ = @import("src/deepseek_v41/prompt/seq_split.zig");
    _ = @import("src/wide_tail.zig");
    _ = @import("src/deepseek_v41/prompt/hc_tiles.zig");
    _ = @import("src/deepseek_v41/prompt/dense_tiles.zig");
    _ = @import("src/deepseek_v41/prompt/woa_bands.zig");
}
