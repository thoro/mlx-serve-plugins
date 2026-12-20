//! dsv41_tp's claim and parse (MLX-free): a DeepSeek-V4.1 pack carrying the sidecar `mlx-serve-dsv41_tp.json`, served
//! on a two-Mac tensor pair. Every other pack stays with the server's own `deepseek_v41`: this plugin claims by marker
//! only, and a marker outranks a `model_type` match.
//!
//! The shell names the pack `deepseek_v41_tp`, never `deepseek_v41`: the cluster keys its own DeepSeek-V4.1 pair
//! protocol on that type, and a pair this plugin serves takes the generic tensor route on both ranks instead.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const v41 = @import("src/deepseek_v41/config.zig");

/// The sidecar a pair's pack copies carry.
pub const marker = "mlx-serve-dsv41_tp.json";
/// The engine-facing type of a pack this plugin serves.
pub const model_type = "deepseek_v41_tp";
pub const model_types = [_][]const u8{"deepseek_v41"};

pub const Config = v41.Config;
pub const of = v41.of;
pub const freeParsed = v41.freeParsed;

pub fn claims(t: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = config_json;
    if (!std.mem.eql(u8, t.slice(), model_types[0])) return .no;
    return if (dir.has(marker)) .by_marker else .no;
}

/// The copied V4.1 parse, then what a pair serves: text, each request's prompt whole in one forward (the plugin cuts it),
/// the live requests' decode tokens as one step (`tensor_batched`, each with a state of its own). No prefix cache, images,
/// DSpark, ablation or steering, none of which the generic tensor worker mirrors: the host refuses or skips each by these.
pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    const v = v41.parse(dir, config_json, settings_json, span, stub, out);
    if (!v.isOk()) return v;
    const c: *Config = @constCast(of(out));
    if (c.dsv41_streamed) {
        freeParsed(out);
        return abi.Verdict.refuse(.unsupported, "dsv41_tp: a tensor pair holds half of every expert resident; turn stream_experts off");
    }
    c.dsv41_vision = false;
    c.has_vision = false;
    out.shell.model_type = abi.Str.of(model_type);
    out.caps.cluster_plan = false;
    out.caps.slot_state = true;
    out.caps.batches_decode = true;
    out.caps.tensor_batched = true;
    out.caps.prefix_cache = false;
    out.caps.images = false;
    out.caps.ablation = false;
    out.caps.glp = false;
    out.caps.experts_stream = false;
    out.caps.whole_prompt_prefill = true;
    out.placeholder_ids.image = 0;
    out.spec.native_stages = 0;
    return .ok;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("src/deepseek_v4/fixture.zig");

test "dsv41_tp: claims a V4.1 pack by its marker only" {
    const cfg = fixture.v41_config;
    const marked: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = cfg }, .{ .name = marker, .bytes = "{}" } } };
    const plain: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg }} };
    try testing.expectEqual(abi.Claim.by_marker, claims(.of("deepseek_v41"), .of(cfg), &marked.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("deepseek_v41"), .of(cfg), &plain.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("deepseek_v4"), .of(cfg), &marked.packDir()));
}

test "dsv41_tp: the shell names deepseek_v41_tp and the prompt comes whole" {
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    var p: abi.Parsed = .{};
    try testing.expect(parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqualStrings(model_type, p.shell.model_type.slice());
    try testing.expect(p.caps.whole_prompt_prefill and !p.caps.cluster_plan);
    try testing.expectEqualStrings("deepseek_v41", of(&p).model_type);
}

test "dsv41_tp: the caps ask the host for batched text decode and for nothing a tensor worker does not mirror" {
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    var p: abi.Parsed = .{};
    try testing.expect(parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer freeParsed(&p);
    const c = p.caps;
    // What the host's `tensorSlots` reads (src/engines/mlx/cluster/distributed.zig): without any one of these it serves one
    // request at a time.
    try testing.expect(c.tensor_batched and c.batches_decode and c.owns_decode_state and c.slot_state and !c.streamed_weights);
    // Drafts, the prefix cache, ablation and grouped prompts are refused or skipped by the host where these are off.
    try testing.expect(!c.verify_truncates and !c.spec_rollback and !c.spec_tree and !c.drafter and !c.dflash_capture);
    try testing.expectEqual(0, p.spec.native_stages);
    try testing.expect(!c.prefix_cache and !c.ablation and !c.glp and !c.lora and !c.images and !c.batches_prefill);
}
