//! Hy4.1-flash's text model (`hy_v4_flash`) as an outside plugin, whole or as one rank of a tensor pair.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const bill = @import("src/bill.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "hy41_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = .of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill.bill,
    .passes = &.{ .widest = &bill.widestPass, .chunk = &bill.passRows },
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &config.layout },
    .weights = &.{ .keep_key = &keepNone },
    .dist = &.{ .plan = &noPlan, .serve = &noStage, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline },
};

/// The load reads the pack itself: the engine would hold every tensor whole until it is done.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    return hosts == 2 and config.splits(config.of(p));
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

fn noPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn noStage(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
    return .refuse(.unsupported, "hy41_tp: no layer split");
}

fn load(_: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    out.* = .refuse(.unsupported, "hy41_tp: the forward is not built yet");
    return null;
}

fn unload(_: *anyopaque) callconv(.c) void {}

fn forward(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
    return .refuse(.unsupported, "hy41_tp: the forward is not built yet");
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{ .files = try @import("src/fixture.zig").files(a, .float, null) };
}

// ── tests ──

test "hy41_tp: the host takes this plugin's manifest" {
    const M = kit.dylib.Manifest(@This(), "test");
    try std.testing.expectEqualStrings("hy41_tp", M.value.name.slice());
}

test {
    _ = config;
    _ = bill;
}
