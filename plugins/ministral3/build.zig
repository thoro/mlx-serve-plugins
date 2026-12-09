//! Builds ministral3 with the mlx-serve plugin kit (`.kit/kit` at the repository root: a staged kit at the server's
//! MLX pin, `zig build kit` in an mlx-serve checkout).
//! - `zig build -Doptimize=ReleaseFast`: the dylib (`zig-out/lib/libministral3.dylib`).
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding its
//!   libmlx.dylib and libmlxc.dylib); MINISTRAL3_MODEL + MINISTRAL3_FIXTURE add the mlx-lm parity test.

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    _ = kit_build.plugin(b, .{ .name = "ministral3" });
    const mlx_lib = b.option([]const u8, "mlx-lib", "The server's MLX lib directory, for gpu-test") orelse return;
    const kit = b.dependency("mlx_serve_kit", .{});
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const tc = b.addTranslateC(.{ .root_source_file = kit.path("include/mlx/c/mlx.h"), .target = target, .optimize = optimize });
    tc.addIncludePath(kit.path("include"));
    const steel = b.createModule(.{ .root_source_file = kit.path("lib/mlx_steel_sources.zig"), .target = target, .optimize = optimize });
    const mlx_serve = b.createModule(.{ .root_source_file = kit.path("src/kit.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "mlx_steel_sources", .module = steel }} });
    const m = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "mlx_serve", .module = mlx_serve }, .{ .name = "mlx_c", .module = tc.createModule() } },
    });
    kit_build.testHost(b, m, mlx_lib);
    const t = b.addTest(.{ .root_module = m });
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&b.addRunArtifact(t).step);
}
