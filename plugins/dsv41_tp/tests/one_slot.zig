//! One request at a time through the plugin's prompt loop: a digest of every logits row, for two revisions to print alike.
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const testing = std.testing;
const A = mlx.mlx_array;

fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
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

pub fn digest(comptime name: []const u8, comptime pack: anytype, comptime config: type, comptime load: anytype, comptime unload: anytype, comptime forward: anytype, dist: *abi.DistOps, lens: []const usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const files: []const kit.sdk.fixture.File = try pack(arena.allocator(), 7);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&pd, .of(files[0].bytes), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    for ([_]u32{ 0, 1 }) |rank| {
        dist.* = .{ .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
        const ctx: abi.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &p };
        const m = try load(&ctx, mlx.gpuStream(), rank);
        defer unload(m);
        for (lens) |n| {
            const ids = try arena.allocator().alloc(u32, n);
            for (ids, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 256);
            var h = std.hash.Wyhash.init(0);
            for (0..25) |step| {
                const a: A = if (step == 0) try forward(m, ids, 0) else try forward(m, &.{@intCast((step * 41 + 3) % 256)}, n + step - 1);
                defer _ = mlx.mlx_array_free(a);
                try mlx.check(mlx.mlx_array_eval(a));
                h.update(std.mem.sliceAsBytes((mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..mlx.mlx_array_size(a)]));
            }
            std.debug.print("ONE-SLOT {s} rank {d} prompt {d}: {x:0>16}\n", .{ name, rank, n, h.final() });
        }
    }
}
