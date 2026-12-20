//! The pair in one process: both ranks' models over the tiny fixture pack, their collectives met without a wire.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const testing = std.testing;

const A = mlx.mlx_array;

/// Two ranks on one thread: a collective meets the other rank's part from its latest run of the same program, and each
/// pass reruns both ranks' whole program until no part changes (a part depends only on those before it, so a pass fixes
/// at least one more). A part not there yet stands as zeros. Sums add in rank order on both ranks.
const Group = struct {
    var rank: usize = 0;
    var parts: [2]std.ArrayList(A) = @splat(.empty);
    var prev: [2]std.ArrayList(A) = @splat(.empty);

    fn ops(r: u32) abi.DistOps {
        return .{ .rank = r, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn begin(r: usize) void {
        rank = r;
        clear(&prev[r]);
        std.mem.swap(std.ArrayList(A), &prev[r], &parts[r]);
    }

    fn leave() void {
        for (&parts, &prev) |*a, *b| for ([_]*std.ArrayList(A){ a, b }) |l| {
            clear(l);
            l.deinit(testing.allocator);
            l.* = .empty;
        };
    }

    fn clear(l: *std.ArrayList(A)) void {
        for (l.items) |a| _ = mlx.mlx_array_free(a);
        l.clearRetainingCapacity();
    }

    /// Both ranks' parts of this collective, this rank's kept for the other's next run.
    fn meet(x: A) ![2]A {
        try mlx.check(mlx.mlx_array_eval(x));
        var kept = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&kept, x));
        try parts[rank].append(testing.allocator, kept);
        const k = parts[rank].items.len - 1;
        const there = parts[1 - rank].items;
        var both = [2]A{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        try mlx.check(mlx.mlx_array_set(&both[rank], x));
        const other = &both[1 - rank];
        if (k < there.len and mlx.mlx_array_dtype(there[k]) == mlx.mlx_array_dtype(x) and std.mem.eql(c_int, mlx.getShape(there[k]), mlx.getShape(x)))
            try mlx.check(mlx.mlx_array_set(other, there[k]))
        else {
            const sh = mlx.getShape(x);
            try mlx.check(mlx.mlx_zeros(other, sh.ptr, sh.len, mlx.mlx_array_dtype(x), mlx.gpuStream()));
        }
        return both;
    }

    fn combine(x: A, comptime gathers: bool) !A {
        const both = try meet(x);
        defer for (both) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        if (gathers) {
            const vec = mlx.mlx_vector_array_new_data(&both, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, mlx.gpuStream()));
        } else try mlx.check(mlx.mlx_add(&o, both[0], both[1], mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        out.* = .{ .ctx = (combine(.{ .ctx = x.ctx }, false) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }

    fn gather(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        out.* = .{ .ctx = (combine(.{ .ctx = x.ctx }, true) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }

    fn settled() !bool {
        for (parts, prev) |now, was| {
            if (now.items.len != was.items.len) return false;
            for (now.items, was.items) |a, b| if (!try same(a, b)) return false;
        }
        return true;
    }
};

fn same(a: A, b: A) !bool {
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b) or !std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    for ([_]A{ a, b }) |x| try mlx.check(mlx.mlx_array_eval(x));
    const n = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    return std.mem.eql(u8, (mlx.mlx_array_data_uint8(a) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint8(b) orelse return error.NoData)[0..n]);
}

/// Both ranks load `pack` and run `program` through the plugin's own `forward` and `together`. Their logits must be the same
/// words, and a batched step's row the words its request got alone.
pub fn run(
    comptime Model: type,
    comptime load: anytype,
    comptime unload: anytype,
    comptime forward: anytype,
    comptime together: anytype,
    dist: *abi.DistOps,
    comptime pack: anytype,
    comptime config: type,
) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files: []const kit.sdk.fixture.File = try pack(arena.allocator(), 7);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (files) |f| if (std.fs.path.dirname(f.name)) |sub| try td.dir.createDirPath(testing.io, sub);
    for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&pd, .of(files[0].bytes), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    defer Group.leave();
    var ranks: [2]*Model = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |m| unload(m);
    for (&ranks, 0..) |*m, r| {
        dist.* = Group.ops(@intCast(r));
        const ctx: abi.LoadCtx = .{ .model_dir = .of(dir), .dir = &pd, .parsed = &p };
        m.* = try load(&ctx, mlx.gpuStream(), @intCast(r));
        m.*.mdl.span = 32;
        made += 1;
    }
    var prompt: [97]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
    // A prompt of three narrow spans (so its wide layers split their rows) and two steps after it; a second request alone;
    // then that request again in a third slot, its steps batched with the first's, in either order.
    var logits: [2][9]A = @splat(@splat(.{ .ctx = null }));
    defer for (logits) |row| for (row) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    var passes: usize = 2;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (ranks, &logits, 0..) |m, *out, r| {
            Group.begin(r);
            for (out, 0..) |*o, step| {
                if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
                const n: u32 = prompt.len;
                o.* = try switch (step) {
                    0 => forward(m, 1, &prompt, 0, .last_row, null),
                    1, 2 => forward(m, 1, &.{@intCast(step)}, n + step - 1, .last_row, null),
                    3, 6 => forward(m, @intCast(step), prompt[2..7], 0, .last_row, null),
                    4, 5 => forward(m, 3, &.{@intCast(step)}, 5 + step - 4, .last_row, null),
                    7 => together(m, &.{ 6, 1 }, &.{ 4, 3 }, .last_row),
                    else => together(m, &.{ 1, 6 }, &.{ 4, 5 }, .last_row),
                };
                try mlx.check(mlx.mlx_array_eval(o.*));
            }
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try testing.expect(try Group.settled());
    try testing.expectEqual(Group.parts[0].items.len, Group.parts[1].items.len);
    for (logits[0], logits[1]) |a, b| try testing.expect(try same(a, b));
    for ([_]usize{ 4, 5 }, [_]usize{ 7, 8 }, [_]c_int{ 0, 1 }) |alone, batched, at| {
        const width = mlx.getShape(logits[0][alone])[1];
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, logits[0][batched], &[_]c_int{ at, 0 }, 2, &[_]c_int{ at + 1, width }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
        var own = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_contiguous(&own, row, false, mlx.gpuStream()));
        try testing.expect(try same(logits[0][alone], own));
    }
}
