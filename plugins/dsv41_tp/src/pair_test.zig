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

/// Both ranks load the fixture pack and run a prompt of three narrow spans (so its wide layers split their rows) and two
/// steps after it through the plugin's own prompt loop `forward`. Their logits must be the same words.
pub fn run(
    comptime Model: type,
    comptime load: anytype,
    comptime unload: anytype,
    comptime forward: anytype,
    dist: *abi.DistOps,
    comptime pack: anytype,
    comptime config: type,
) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try pack(arena.allocator());
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (fx.files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = fx.files };
    const pd = mem.packDir();
    var p: abi.Parsed = .{};
    const cfg_json = for (fx.files) |f| {
        if (std.mem.eql(u8, f.name, "config.json")) break f.bytes;
    } else return error.NoConfig;
    try testing.expect(config.parse(&pd, .of(cfg_json), .{}, null, false, &p).isOk());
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
    var logits: [2][3]A = @splat(@splat(.{ .ctx = null }));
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
                o.* = if (step == 0) try forward(m, 1, &prompt, 0, .last_row, null) else try forward(m, 1, &.{@intCast(step)}, prompt.len + step - 1, .last_row, null);
                try mlx.check(mlx.mlx_array_eval(o.*));
            }
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try testing.expect(try Group.settled());
    try testing.expectEqual(Group.parts[0].items.len, Group.parts[1].items.len);
    for (logits[0], logits[1]) |a, b| try testing.expect(try same(a, b));
}
