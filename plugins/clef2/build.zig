const std = @import("std");
const kit = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit.plugin(b, .{ .name = "clef2" });
    // Decision jobs decode WebP directly from the request body.
    lib.root_module.linkSystemLibrary("webp", .{});
    lib.root_module.addCSourceFile(.{ .file = b.path("src/stb_image_impl.c"), .flags = &.{ "-O2", "-fvisibility=hidden" } });
}
