//! The plugin's table against the reference implementation's numbers, driven as the server drives it over its own KV cache.
//! `reference.safetensors`: 98 ids, and at `rows` of them the logits and the four streams after each layer, for the pack of `fixture.zig`.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const driver = kit.bases.trunk;
const fixture = @import("fixture.zig");
const plugin = @import("../plugin.zig");
const table = plugin.table;
const declined = @import("declined.zig");
const config = @import("../config.zig");
const bill = @import("bill.zig");

const abi = kit.abi.plugin;
const testing = std.testing;
const A = mlx.mlx_array;

/// Float32 rounding stays under this; a token group, an expert or a table row chosen wrongly lands far above it.
const near = 1e-3;

/// The reference's tokens.
const ids_len: c_int = 98;

/// Not the testing allocator: it walks the stack at each call, and the stack `pair_test.zig` gives the second rank has no end it can find.
const gpa = std.heap.c_allocator;

/// The host's caches, but a forward may not look at what a growing cache holds before it appends to it: MLX would copy the cache whole.
const Host = struct {
    var real: *const abi.CacheOps = undefined;
    var guarded: abi.CacheOps = undefined;
    var cfg: *const config.Config = undefined;

    fn view(cache: abi.Handle, layer: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        if (cfg.indexed(layer) and cfg.keeper(layer) != layer) return .named(.failed, "a growing cache read before its append");
        return real.view(cache, layer, s, out);
    }

    fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
        const m: *plugin.Model = @ptrCast(@alignCast(mp));
        cfg = m.base.weights.cfg;
        real = f.cache_ops.?;
        guarded = real.*;
        guarded.view = &view;
        var own = f.*;
        own.cache_ops = &guarded;
        const v = table.forward(mp, &own, out);
        if (!v.isOk()) std.debug.print("the forward failed: {s}\n", .{v.why.slice()});
        return v;
    }

    const served: abi.ModelTable = blk: {
        var t = table;
        t.forward = &forward;
        break :blk t;
    };
};

/// At the reference's rows, the streams after each layer `[layers, rows, streams, hidden]` and the logits `[rows, vocabulary]`.
pub const Numbers = struct { streams: A, logits: A };

/// A model over the tiny pack, whole or as one rank, and the reference's numbers.
pub const Bench = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    g: ops.Graph,
    ref: kit.weights.load.Weights,
    /// The numbers to be near: the reference's, or those of another bench over the same weights.
    want: Numbers,
    /// Of every logit `expectNear` read.
    seen: std.hash.Wyhash,
    t: driver.Trunk,

    pub fn open(b: *Bench, format: fixture.Format, dist: ?*const abi.DistOps, part: ?kit.weights.shard.Shard) !void {
        return b.openOn(mlx.mlx_default_cpu_stream_new(), format, dist, part);
    }

    fn openOn(b: *Bench, s: mlx.mlx_stream, format: fixture.Format, dist: ?*const abi.DistOps, part: ?kit.weights.shard.Shard) !void {
        const a = testing.allocator;
        b.tmp = testing.tmpDir(.{});
        errdefer b.tmp.cleanup();
        b.arena = .init(a);
        errdefer b.arena.deinit();
        b.g = .init(gpa, s);
        errdefer b.g.deinit();
        const mem: kit.sdk.fixture.MemDir = .{ .files = try fixture.files(b.arena.allocator(), format, part) };
        for (mem.files) |f| try b.tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        // Not `.safetensors`: the pack's loader reads every such file of its folder.
        try b.tmp.dir.writeFile(testing.io, .{ .sub_path = "reference", .data = @embedFile("reference.safetensors") });
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path[0..try b.tmp.dir.realPath(testing.io, &path)];
        b.ref = try kit.weights.load.loadWeightsSingleFile(a, try std.fmt.allocPrint(b.arena.allocator(), "{s}/reference", .{dir}));
        errdefer b.ref.deinit();
        b.want = .{ .streams = b.ref.get("streams").?, .logits = b.ref.get("logits").? };
        b.seen = .init(0);
        b.t = try .parse(testing.io, a, dir, &.{&Host.served}, "{}");
        errdefer b.t.close(false);
        b.t.s = b.g.s;
        var why: abi.Verdict = .{};
        b.t.model = table.load(&.{ .model_dir = .of(dir), .dir = &mem.packDir(), .parsed = &b.t.parsed, .stream = .{ .ctx = b.g.s.ctx }, .dist = dist }, &why) orelse {
            if (std.mem.eql(u8, why.why.slice(), "WeightLayout")) return error.WeightLayout;
            std.debug.print("the load failed: {s}\n", .{why.why.slice()});
            return error.LoadFailed;
        };
    }

    pub fn close(b: *Bench) void {
        b.t.close(true);
        b.ref.deinit();
        b.g.deinit();
        b.arena.deinit();
        b.tmp.cleanup();
    }

    /// Reads the next `n` ids into `cache`: the streams after each layer and the logits of all of them, owned by `g`.
    fn step(b: *Bench, g: *ops.Graph, cache: *driver.Cache, at: c_int, n: c_int) !struct { streams: [fixture.layers]A, logits: A } {
        const ids = try g.reshape(try g.sliceAxis(b.ref.get("ids").?, 0, at, at + n), &.{ 1, n });
        var layers: [fixture.layers]u32 = undefined;
        for (&layers, 0..) |*v, i| v.* = @intCast(i);
        var streams: [fixture.layers]A = @splat(.{});
        const logits = try g.adopt(try b.t.forward(cache, ids, .{ .hidden = false, .capture_layers = &layers, .captured = &streams }));
        for (&streams) |*x| x.* = try g.adopt(x.*);
        return .{ .streams = streams, .logits = logits };
    }

    /// What this model says at the reference's rows, for as long as it is open.
    pub fn numbers(b: *Bench) !Numbers {
        var cache = try newCache();
        defer cache.deinit();
        const out = try b.step(&b.g, &cache, 0, ids_len);
        const rows = b.ref.get("rows").?;
        const got: Numbers = .{ .streams = try b.g.take(try b.g.concat(&out.streams, 0), rows, 1), .logits = try b.g.reshape(try b.g.take(out.logits, rows, 1), ops.shape(b.want.logits)) };
        try ops.evalMany(&.{ got.streams, got.logits });
        return got;
    }

    /// Reads the ids from `from` on in `parts` into `cache`; every reference row's streams after each layer and logits must be near `want`.
    pub fn expectNear(b: *Bench, cache: *driver.Cache, from: c_int, parts: []const c_int) !void {
        const rows = b.ref.get("rows").?;
        try ops.eval(rows);
        const row = mlx.mlx_array_data_int32(rows).?[0..mlx.mlx_array_size(rows)];
        var at = from;
        for (parts) |n| {
            var g = b.g.scope();
            defer g.deinit();
            const out = try b.step(&g, cache, at, n);
            try ops.eval(out.logits);
            // A cached row left out of the forward's graph would hold what it is made of until some later one reads it.
            for (cache.kv.entries) |e| for ([_]A{ e.keys, e.values }) |x| try testing.expect(mlx.arrayIsAvailable(x));
            b.seen.update(std.mem.sliceAsBytes(mlx.mlx_array_data_float32(out.logits).?[0..mlx.mlx_array_size(out.logits)]));
            for (row, 0..) |r, i| if (r >= at and r < at + n) {
                const k: c_int = @intCast(i);
                for (out.streams, 0..) |x, v| {
                    const want = try g.sliceAxis(try g.sliceAxis(b.want.streams, 0, @intCast(v), @intCast(v + 1)), 1, k, k + 1);
                    try expectRow(&g, try g.sliceAxis(x, 1, r - at, r - at + 1), want, "layer", v, r);
                }
                const want = try g.reshape(try g.sliceAxis(b.want.logits, 0, k, k + 1), &.{ 1, 1, -1 });
                try expectRow(&g, try g.sliceAxis(out.logits, 1, r - at, r - at + 1), want, "logits after layer", fixture.layers - 1, r);
            };
            at += n;
        }
        try testing.expectEqual(ids_len, at);
    }

    /// Builds a forward of `n` tokens behind what `cache` holds, and does not compute it.
    fn unread(b: *Bench, cache: *driver.Cache, n: u32) !void {
        var g = b.g.scope();
        defer g.deinit();
        _ = try g.adopt(try b.t.forward(cache, try g.zeros(&.{ 1, @intCast(n) }, .int32), .{ .hidden = false }));
    }

    /// Reads `n` tokens that do not follow into `cache`.
    fn stray(b: *Bench, cache: *driver.Cache, n: c_int) !void {
        var g = b.g.scope();
        defer g.deinit();
        const logits = try g.adopt(try b.t.forward(cache, try g.reshape(try g.arange(100, @floatFromInt(100 + n), 1, .int32), &.{ 1, n }), .{ .hidden = false }));
        try ops.eval(logits);
    }
};

pub fn newCache() !driver.Cache {
    return .init(gpa, fixture.layers);
}

pub fn expectRow(g: *ops.Graph, got: A, want: A, what: []const u8, layer: usize, row: i32) !void {
    try testing.expectEqualSlices(c_int, ops.shape(want), ops.shape(got));
    const far = try g.max(try g.reshape(try g.abs(try g.sub(got, want)), &.{-1}), 0, false);
    try ops.eval(far);
    var d: f32 = undefined;
    try mlx.check(mlx.mlx_array_item_float32(&d, far));
    if (d < near) return;
    std.debug.print("{s} {d}, row {d}: {e} from the reference\n", .{ what, layer, row, d });
    return error.FarFromReference;
}

test "hy41_tp: a prompt gives the reference's streams after every layer and its logits" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    try b.expectNear(&cache, 0, &.{98});
}

test "hy41_tp: a prompt in parts and single steps behind it give them too" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    // The parts end inside a token group, one of them in the window's first fill.
    for ([_][]const c_int{ &.{ 90, 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 1, 1, 9, 26, 30, 23, 1, 1, 1, 1, 1, 1, 1, 1 } }) |parts| {
        var cache = try newCache();
        defer cache.deinit();
        try b.expectNear(&cache, 0, parts);
    }
}

test "hy41_tp: rows cut back at any place of a token group leave nothing behind" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    for ([_]c_int{ 86, 87, 88, 89 }) |keep| {
        var cache = try newCache();
        defer cache.deinit();
        try b.stray(&cache, 3);
        try cache.kv.truncate(0, b.g.s);
        cache.pos = 0;
        const ids = try b.g.reshape(try b.g.sliceAxis(b.ref.get("ids").?, 0, 0, keep), &.{ 1, keep });
        const logits = try b.g.adopt(try b.t.forward(&cache, ids, .{ .hidden = false }));
        try ops.eval(logits);
        try b.stray(&cache, 7);
        try cache.kv.truncate(@intCast(keep), b.g.s);
        cache.pos = @intCast(keep);
        try b.expectNear(&cache, keep, &.{ 1, 4, 98 - 5 - keep });
    }
}

test "hy41_tp: packed matrices give the numbers their codes stand for, with 4, 5, 6 and 8 bits in the experts" {
    for ([_]u5{ 4, 5, 6, 8 }) |bits| {
        var plain: Bench = undefined;
        try plain.open(.{ .bits = bits, .decoded = true }, null, null);
        defer plain.close();
        var b: Bench = undefined;
        try b.open(.{ .bits = bits }, null, null);
        defer b.close();
        b.want = try plain.numbers();
        var cache = try newCache();
        defer cache.deinit();
        try b.expectNear(&cache, 0, &.{ 90, 1, 7 });
    }
}

test "hy41_tp: a pack in the release's types caches in BF16, and its streams and logits are F32" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true }, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    for ([_][2]c_int{ .{ 0, 90 }, .{ 90, 1 } }) |k| {
        var g = b.g.scope();
        defer g.deinit();
        const out = try b.step(&g, &cache, k[0], k[1]);
        for (out.streams) |x| try testing.expectEqual(.float32, ops.dtype(x));
        try testing.expectEqual(.float32, ops.dtype(out.logits));
        try ops.eval(out.logits);
    }
    for (cache.kv.entries) |e| for ([_]A{ e.keys, e.values }) |x| try testing.expectEqual(.bfloat16, ops.dtype(x));
}

test "hy41_tp: at the release's widths the kernels of attention, index, experts and streams miss only the GPU" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    inline for (.{ .attention, .picks, .index_rows, .experts, .streams }) |k| declined.reasons(k).* = .empty;
    var cache = try newCache();
    defer cache.deinit();
    // Nothing is computed: the calls depend on shapes and places only.
    var at: u32 = 0;
    while (at < 2100) : (at += 31) try b.unread(&cache, 31);
    for ([_]u32{ 1, 1, 1, 1, 8 }) |n| try b.unread(&cache, n);
    try testing.expect(declined.reasons(.attention).eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.reasons(.picks).eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.reasons(.index_rows).eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.reasons(.experts).eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.reasons(.streams).eql(.initOne(.no_gpu)));
}

test "hy41_tp: the kernels together give what the plain path does, for a prompt, single rows and a draft's rows" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    // Every kernel declines F32.
    var plain: Bench = undefined;
    try plain.openOn(mlx.gpuStream(), .{ .bits = 4, .wide = true }, null, null);
    defer plain.close();
    inline for (.{ .attention, .picks, .index_rows, .experts, .streams }) |k| declined.reasons(k).* = .empty;
    var caches = [_]driver.Cache{ try newCache(), try newCache() };
    defer for (&caches) |*c| c.deinit();
    var at: u32 = 0;
    for ([_]u32{ 2100, 1, 1, 1, 1, 8, 1 }) |n| {
        var g = b.g.scope();
        defer g.deinit();
        const ids = try g.call(mlx.mlx_remainder, .{ try g.mul(try g.arange(@floatFromInt(at), @floatFromInt(at + n), 1, .int32), try g.fromSlice(i32, &.{37}, &.{1})), try g.fromSlice(i32, &.{241}, &.{1}) });
        const got = try g.adopt(try b.t.forward(&caches[0], try g.reshape(ids, &.{ 1, -1 }), .{ .hidden = false }));
        const want = try g.adopt(try plain.t.forward(&caches[1], try g.reshape(ids, &.{ 1, -1 }), .{ .hidden = false }));
        const far = try g.sqrt(try g.div(try g.sum(try g.reshape(try g.square(try g.sub(got, want)), &.{-1}), 0, false), try g.sum(try g.reshape(try g.square(want), &.{-1}), 0, false)));
        try ops.eval(far);
        var d: f32 = undefined;
        try mlx.check(mlx.mlx_array_item_float32(&d, far));
        errdefer std.debug.print("{d} rows from {d}: {e} from the plain path\n", .{ n, at, d });
        // Rounding to BF16 alone moves them by 1 to 3 %; a call made wrongly, by about their own size.
        try testing.expect(d < 0.15);
        at += n;
    }
}

test "hy41_tp: the prompt bill holds what a pass allocates, and not twice that" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    const ids = try b.g.zeros(&.{ 1, 512 }, .int32);
    for (0..2) |i| {
        var before: usize = undefined;
        var most: usize = undefined;
        try mlx.check(mlx.mlx_get_active_memory(&before));
        try mlx.check(mlx.mlx_reset_peak_memory());
        const logits = try b.t.forward(&cache, ids, .{ .hidden = false });
        defer _ = mlx.mlx_array_free(logits);
        try ops.eval(logits);
        try mlx.check(mlx.mlx_get_peak_memory(&most));
        cache.kv.evalState();
        const c = config.of(&b.t.parsed);
        const seq = 512 * (i + 1);
        // The tiny pack's streams are F32, so its caches are too: twice the bytes the bill counts.
        const billed = bill.passBytes(c, seq, 512) + 2 * bill.cached(c, seq, seq);
        errdefer std.debug.print("pass {d}: {d} bytes allocated, {d} billed\n", .{ i, most - before, billed });
        try testing.expect(most - before <= billed and billed < 2 * (most - before));
    }
}
