//! Builds dsv41_tp with the mlx-serve plugin kit (`.kit/kit` at the repository root: a staged kit at the server's
//! MLX pin, `zig build kit` in an mlx-serve checkout).
//! - `zig build -Doptimize=ReleaseFast`: the plugin library (.dylib on macOS, .so on Linux).
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding
//!   libmlx and libmlxc); the kernel tests and the pair check run on a Mac's GPU only.
//! - `zig build fixture -- <dir>`: the pair check's tiny pack, marked for this plugin, written into an empty folder.

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "dsv41_tp" });
    const root = lib.root_module.import_table.get("plugin").?;
    // The prompt's gate GEMM inlines MLX's steel headers, which the kit embeds for its own blocks.
    const steel = root.import_table.get("mlx_serve").?.import_table.get("mlx_steel_sources").?;
    root.addImport("mlx_steel_sources", steel);
    const writer = b.addExecutable(.{ .name = "write-fixture", .root_module = b.createModule(.{
        .root_source_file = b.path("src/write_fixture.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "plugin", .module = root }},
    }) });
    const write = b.addRunArtifact(writer);
    write.has_side_effects = true;
    write.addPassthruArgs();
    b.step("fixture", "Write the pair check's pack into an empty folder (-- <dir>)").dependOn(&write.step);

    const mlx_lib = b.option([]const u8, "mlx-lib", "The server's MLX lib directory, for gpu-test") orelse return;
    const m = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_steel_sources", .module = steel },
        },
    });
    kit_build.testHost(b, m, mlx_lib);
    const bench = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"m9 routed activation microbenchmark"} }));
    bench.has_side_effects = true;
    bench.setEnvironmentVariable("DSV41TP_MOE_BENCH", "1");
    b.step("moe-bench", "Compare original and interleaved M9 routed gate/up on Metal").dependOn(&bench.step);
    const nax = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"moe nax microbenchmark"} }));
    nax.has_side_effects = true;
    nax.setEnvironmentVariable("DSV41TP_MOE_NAX_BENCH", "1");
    b.step("moe-nax-bench", "Compare the M9 expert launches with the matrix-unit ones on Metal").dependOn(&nax.step);
    const proj = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"wide proj microbenchmark"} }));
    proj.has_side_effects = true;
    proj.setEnvironmentVariable("DSV41TP_WIDE_PROJ_BENCH", "1");
    b.step("wide-proj-bench", "Compare a wide round's projections with MLX's quantized product on Metal").dependOn(&proj.step);
    const head = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"int8 head microbenchmark"} }));
    head.has_side_effects = true;
    head.setEnvironmentVariable("DSV41TP_INT8_HEAD_BENCH", "1");
    b.step("int8-head-bench", "Compare the 8-bit output head with the int8 one on Metal").dependOn(&head.step);
    const engram = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"engram projection microbenchmark"} }));
    engram.has_side_effects = true;
    engram.setEnvironmentVariable("DSV41TP_ENGRAM_BENCH", "1");
    b.step("engram-bench", "Compare the Engram projection's one-row twin with MLX's matrix-unit product on Metal").dependOn(&engram.step);
    const draw = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"sampled draw microbenchmark"} }));
    draw.has_side_effects = true;
    draw.setEnvironmentVariable("DSV41TP_SAMPLED_BENCH", "1");
    b.step("sampled-bench", "Time a sampled round's draws on Metal").dependOn(&draw.step);
    const t = b.addTest(.{ .root_module = m });
    const run = b.addRunArtifact(t);
    // Never from the cache: launches that race on the GPU can pass once.
    run.has_side_effects = true;
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&run.step);
}
