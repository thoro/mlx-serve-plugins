//! dsv41-tp: DeepSeek-V4.1 served on a two-Mac tensor pair through the server's generic tensor route. Each Mac holds
//! half of every expert and attention head and runs the whole forward on the same ids; the ranks meet only in the
//! collectives the host lends (`LoadCtx.distOps`). The model is the server's own, copied (`src/deepseek_v41`, pinned by
//! `MLX_SERVE_REF`); this file is its table for the pair. A load anywhere but on a two-rank tensor group is refused by
//! name, so a marked pack on one Mac fails its load rather than running on another path.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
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
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &layout, .state_bytes = &stateBytes },
    .weights = &.{ .keep_key = &keepNone, .resident_bytes = &residentBytes },
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline },
};

const Verdict = abi.Verdict;

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d = ctx.distOps() orelse {
        out.* = Verdict.refuse(.unsupported, "dsv41-tp: serves a two-Mac tensor pair only (--dist tensor); this load has no tensor group. Remove mlx-serve-dsv41-tp.json from the pack to serve it on one Mac");
        return null;
    };
    if (d.world_size != 2 or d.rank > 1) {
        out.* = Verdict.refuse(.unsupported, "dsv41-tp: serves a two-Mac tensor pair only; this tensor group is not two ranks");
        return null;
    }
    out.* = no_model;
    return null;
}

const no_model = Verdict.refuse(.unsupported, "dsv41-tp: this build has no model yet");

fn bill(_: *const abi.Parsed, _: *const abi.Shape, _: *abi.Bill) callconv(.c) void {}

fn unload(_: *anyopaque) callconv(.c) void {}

fn forward(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return no_model;
}

fn stateBytes(_: *anyopaque) callconv(.c) u64 {
    return 0;
}

fn residentBytes(_: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    out.* = shards;
    return .ok;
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

/// The plugin reads its own weights (`dsv41.loadPack`) and cuts its half itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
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

test {
    _ = config;
    _ = @import("src/deepseek_v41/engram.zig");
}
