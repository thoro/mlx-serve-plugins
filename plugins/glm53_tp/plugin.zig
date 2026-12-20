//! glm53_tp: GLM-5.3-Flash's FP8 release served on a two-Mac tensor pair through the server's generic tensor route.
//! Each Mac holds half of every head, dense layer and expert and runs the whole forward on the same ids; the ranks meet
//! only in the collectives the host lends (`LoadCtx.distOps`). The trunk is the kit's KDA-hybrid base, the layer loop a
//! copy of the server's own GLM's (`src/glm`), the FP8 kernels ours (`src/fp8`). A load anywhere but on a two-rank tensor
//! group is refused by name, so a marked pack on one Mac fails its load rather than running on another path.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const base = kit.bases.kda_hybrid;
const Shard = kit.weights.shard.Shard;
const fp8 = @import("src/fp8/fp8_dynamic.zig");
const layers = @import("src/glm/forward.zig");
const pack = @import("src/load.zig");
const Rank = @import("src/rank.zig").Rank;
const logitsOf = @import("src/rank.zig").logits;
const fixture = @import("src/fixture.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "glm53_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &layout },
    .weights = &.{ .keep_key = &keepNone },
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline },
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const Model = struct {
    /// The config at this rank's widths, which the trunk points at.
    cfg: config.Config,
    rank: Rank,
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d = ctx.distOps() orelse {
        out.* = Verdict.refuse(.unsupported, "glm53_tp: serves a two-Mac tensor pair only (--dist tensor); this load has no tensor group. Remove mlx-serve-glm53_tp.json from the pack to serve it without the plugin");
        return null;
    };
    if (d.world_size != 2 or d.rank > 1) {
        out.* = Verdict.refuse(.unsupported, "glm53_tp: serves a two-Mac tensor pair only; this tensor group is not two ranks");
        return null;
    }
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or mlx.virtualGpu()) {
        out.* = Verdict.refuse(.unsupported, "glm53_tp: its FP8 kernels need a physical Apple GPU on both Macs");
        return null;
    }
    return loadModel(ctx, s, d.*) catch |e| {
        std.log.err("glm53_tp: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "glm53_tp: out of memory"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

/// The model of rank `d.rank` of `d.world_size`.
pub fn loadModel(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, d: abi.DistOps) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const whole = config.of(ctx.parsed);
    const sh: Shard = .{ .rank = d.rank, .size = d.world_size };
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.cfg = pack.rankConfig(whole, sh.size);
    var res = kit.weights.resident.Resident.adopt(try pack.rankWeights(io, gpa, ctx.model_dir.slice(), whole, sh, s));
    // The trunk holds its own references: the map's go once it has read them.
    defer res.deinit();
    const src = res.source();
    var parsed = ctx.parsed.*;
    parsed.private = &m.cfg;
    // No host and no settings: neither a quant plugin nor the expert stream may take a tensor of a cut pack.
    m.rank = .{ .dist = d, .trunk = try base.trunk.load(&.{ .model_dir = ctx.model_dir, .dir = ctx.dir, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &src }, .{}) };
    errdefer base.host.unload(m.rank.trunk);
    try checkWeights(m.rank.trunk);
    // The stacked experts' sources stay in MLX's pool otherwise, at sizes no forward asks for.
    try mlx.check(mlx.mlx_clear_cache());
    return m;
}

/// Every FP8 projection on its 128 x 128 grid, before a forward reaches a kernel with one that is not.
fn checkWeights(t: *const base.trunk.Model) !void {
    for (t.layers) |*l| {
        switch (l.mlp) {
            .dense => |*w| try checkSwiglu(w),
            .moe => |*w| {
                try checkSwiglu(w);
                try checkSwiglu(&(w.shared orelse return error.MissingWeight));
            },
        }
        if (l.mixer == .dsa) inline for (.{ "q_a", "kv_a", "q_b", "o" }) |p| try checkGrid(@field(l.mixer.dsa, p));
    }
}

fn checkSwiglu(w: anytype) !void {
    inline for (.{ "gate", "up", "down" }) |p| try checkGrid(@field(w, p));
}

fn checkGrid(l: anytype) !void {
    if (!fp8.claims(l.w, l.s)) return error.InvalidFp8Grid;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    base.host.unload(m.rank.trunk);
    gpa.destroy(m);
}

/// One slot's rows, the same on both ranks: the host hands each rank the same ids, position and logits mode.
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (f.mode != .prefill and f.mode != .decode) return Verdict.refuse(.unsupported, "glm53_tp: prompt and decode rows only");
    if (f.caches.len != 1 or f.positions.len != 1 or f.rows == 0) return Verdict.refuse(.unsupported, "glm53_tp: one slot's rows at a time");
    if (f.media.ctx != null or f.embeds.ctx != null or f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "glm53_tp: text rows only, no layer capture");
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "glm53_tp: a forward without cache_ops");
    run(m, ops, f, out) catch |e| {
        std.log.err("glm53_tp: the forward failed: {t}", .{e});
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

/// The call's rows in spans of at most one prompt launch: the host's chunk is wider than the kernels take. Each span
/// but the last is evaluated with the state it leaves, so the spans' memory does not add up and both ranks finish a
/// span's sums before the next one's.
fn run(m: *Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const t = m.rank.trunk;
    var g = kit.mlx_ops.Graph.init(gpa, t.s);
    defer g.deinit();
    const ids = try g.adopt(try base.host.tokenIds(f));
    const rows: c_int = @intCast(f.rows);
    var hidden: std.ArrayList(A) = .empty;
    defer hidden.deinit(gpa);
    var at: c_int = 0;
    while (at < rows) {
        const end = @min(rows, at + fp8.max_rows);
        const pos = [_]u32{f.positions.slice()[0] + @as(u32, @intCast(at))};
        const st: layers.Step = .{ .slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = &pos }, .eval_every = f.eval_every };
        const h = try g.adopt(try layers.hidden(&m.rank, &st, try g.sliceAxis(ids, 1, at, end)));
        if (end < rows) try st.slots.evalWith(h, @intCast(t.layers.len));
        try hidden.append(gpa, h);
        at = end;
    }
    const last = hidden.items[hidden.items.len - 1];
    const all = if (f.want_hidden or f.logits == .all_rows) try g.concat(hidden.items, 1) else last;
    if (f.logits != .none) {
        const n = mlx.getShape(last)[1];
        const read = if (f.logits == .all_rows) all else try g.sliceAxis(last, 1, n - 1, n);
        out.logits = .{ .ctx = (try logitsOf(&m.rank, read)).ctx };
    } else if (!f.want_hidden) try mlx.check(mlx.mlx_array_eval(last));
    if (f.want_hidden) out.hidden = .{ .ctx = g.escape(all).ctx };
}

/// KDA layers keep a recurrent state; every fourth layer caches one latent row `k` and the indexer's key and pool gate
/// `v` a token, unrotated and whole on each rank.
fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    _ = span;
    const c = config.of(p);
    const n = @min(c.num_hidden_layers, cap);
    for (out[0..n], 0..) |*l, li| l.* = if (c.isLinearLayer(@intCast(li)))
        .{ .kind = .linear }
    else
        .{ .kind = .full, .nope = true, .kv_heads = 1, .k_dim = c.dsa_kv_lora_rank, .v_dim = 2 * c.dsa_index_head_dim };
    return n;
}

/// A rank's own bytes: the caches are whole on each, the recurrent state is its half of the heads.
fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{
        .kv_per_token = @as(u64, c.attnLayerCount()) * (c.dsa_kv_lora_rank + 2 * c.dsa_index_head_dim) * 2,
        .ssm_checkpoint = pack.rankConfig(c, 2).ssmCheckpointBytes(4),
        .prefill_attn_keys = &attentionKeys,
    };
}

/// A query reads its selected pools and the one it is in.
fn attentionKeys(p: *const abi.Parsed, seq: u64) callconv(.c) u64 {
    const c = config.of(p);
    return @min(seq, @as(u64, c.dsa_index_topk) + c.dsa_index_kpool - 1);
}

/// The plugin reads the pack and cuts its half itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn distPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn distServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "glm53_tp: a tensor pair only, never a layer split");
}

fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    return hosts == 2 and pack.splits(config.of(p), hosts);
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

/// The tiny FP8 pack, marked for a pair. The suite's load has no tensor group, so the load refuses it as unsupported,
/// by name.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{ .files = try fixture.files(a) };
}

// ── tests ──

const testing = std.testing;

fn noCollective(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.failed, "no collective in a test");
}

/// The tiny pack's `load` on `dist`, which must refuse it as unsupported, naming `why`, before it reads the pack.
fn expectRefused(dist: ?*const abi.DistOps, why: []const u8) !void {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = fixture.config_json }, .{ .name = config.marker, .bytes = "{}" } } };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, .of(fixture.config_json), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var v: Verdict = .ok;
    try testing.expect(load(&.{ .model_dir = .of("/nonexistent"), .dir = &dir, .parsed = &p, .stream = .{ .ctx = s.ctx }, .dist = dist }, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), why) != null);
}

test "glm53_tp: a load without a tensor group is refused by name" {
    try expectRefused(null, "two-Mac tensor pair only (--dist tensor)");
}

test "glm53_tp: a load on a group of three ranks is refused by name" {
    try expectRefused(&.{ .world_size = 3, .all_sum = &noCollective, .all_gather = &noCollective }, "not two ranks");
}

test "glm53_tp: a rank without a physical Apple GPU is refused by name" {
    if (mlx.metalKernelsAvailable() and !mlx.noGpuBackend() and !mlx.virtualGpu()) return error.SkipZigTest;
    try expectRefused(&.{ .world_size = 2, .all_sum = &noCollective, .all_gather = &noCollective }, "physical Apple GPU");
}

test "glm53_tp: a pack splits across exactly two ranks, in whole scale blocks, and never by layers" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = fixture.config_json }} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const d = table.dist.?;
    try testing.expect(d.supportsTensor(&p, 2));
    try testing.expect(!d.supportsTensor(&p, 3) and !d.supportsTensor(&p, 4));
    try testing.expect(!d.supportsPipeline(&p, 2));
    // An expert one block wide has no half.
    @constCast(config.of(&p)).moe_intermediate_size = 128;
    try testing.expect(!d.supportsTensor(&p, 2));
}

test "glm53_tp: the host takes this plugin's manifest" {
    const m = kit.dylib.Manifest(@This(), "pin").value;
    try testing.expect(kit.abi.dylib.negotiate(&m, "pin").isOk());
}

test {
    _ = config;
    _ = @import("src/load.zig");
    _ = @import("src/pair_test.zig");
    _ = @import("src/fp8/contract.zig");
    _ = @import("src/fp8/plan.zig");
    _ = @import("src/fp8/split_test.zig");
}
