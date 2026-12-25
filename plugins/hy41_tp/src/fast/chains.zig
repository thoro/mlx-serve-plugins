//! What a launch costs beside its work. Each chain runs in two lengths, behind work that keeps the GPU busy until the host has handed the chain
//! over: the difference is what one more layer takes the GPU. Beside it stands what an evaluation alone shows, as the other groups time it.

const std = @import("std");
const kit = @import("mlx_serve");
const experts = @import("experts.zig");
const l = @import("launch.zig");
const timing = @import("timing.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Array = l.Array;
const Graph = l.Graph;
const Stopwatch = kit.util.io_util.Stopwatch;

const mib = 1 << 20;
const pool_mib = 2048;
const hidden = timing.hidden;

/// About 10 ms of the matrix unit. Its result, one number, is all but zero.
const Lead = struct {
    a: Array,
    times: usize = 1,

    fn init(io: std.Io, g: *Graph) !Lead {
        var x: Lead = .{ .a = try timing.normal(g, &.{ 4096, 4096 }, .bfloat16, 1e-3) };
        while (true) : (x.times *= 2) {
            // The first evaluation of a length may compile.
            var took: u64 = 0;
            for (0..2) |_| {
                var h = Graph.init(std.heap.c_allocator, mlx.gpuStream());
                defer h.deinit();
                const out = try x.work(&h);
                const clock = Stopwatch.init(io);
                try ops.eval(out);
                took = clock.read();
            }
            if (took > 10 * std.time.ns_per_ms) return x;
        }
    }

    fn work(x: *const Lead, g: *Graph) !Array {
        var y = x.a;
        for (0..x.times) |_| y = try g.matmul(y, x.a);
        return g.astype(try g.reshape(try g.slice(y, &.{ 0, 0 }, &.{ 1, 1 }), &.{1}), .float32);
    }
};

const runs = 7;
/// Us of one evaluation: from the start of the lead to the chain's end, of the host for the chain, and of the chain by itself.
const Took = struct { behind: f64, host: f64, alone: f64 };

fn once(io: std.Io, lead: *const Lead, layers: usize, ctx: anytype) !Took {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const first = try lead.work(&g);
    const clock = Stopwatch.init(io);
    try ops.asyncMany(&.{first});
    const from = clock.read();
    const last = try ctx.build(&g, layers, first);
    try ops.asyncMany(&.{last});
    const host = clock.read() - from;
    try ops.eval(last);
    const behind = clock.read();
    const again = try ctx.build(&g, layers, first);
    const second = Stopwatch.init(io);
    try ops.eval(again);
    return .{ .behind = us(behind), .host = us(host), .alone = us(second.read()) };
}

fn us(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e3;
}

/// The runs of one length, each of the three times sorted by itself.
const Runs = struct {
    behind: [runs]f64,
    host: [runs]f64,
    alone: [runs]f64,

    fn put(r: *Runs, i: usize, t: Took) void {
        r.behind[i] = t.behind;
        r.host[i] = t.host;
        r.alone[i] = t.alone;
    }

    fn sort(r: *Runs) void {
        for ([_]*[runs]f64{ &r.behind, &r.host, &r.alone }) |t| std.mem.sort(f64, t, {}, std.sort.asc(f64));
    }
};

/// Prints a layer of `ctx`, which reads `bytes`, by chains of `n[0]` and `n[1]` layers. The host's time holds building and encoding a layer,
/// and the waits MLX puts in when too many command buffers are out. A form that does not build is only noted.
fn line(io: std.Io, lead: *const Lead, n: [2]usize, bytes: usize, comptime label: []const u8, args: anytype, ctx: anytype) !void {
    var all: [2]Runs = undefined;
    for (0..runs + 1) |i| for (n, &all) |layers, *r| {
        const took = once(io, lead, layers, ctx) catch |e| {
            std.debug.print("  " ++ label ++ ": {t}\n", args ++ .{e});
            return;
        };
        if (i > 0) r.put(i - 1, took);
    };
    for (&all) |*r| r.sort();
    const short, const long = all;
    const more: f64 = @floatFromInt(n[1] - n[0]);
    const gpu = (long.behind[0] - short.behind[0]) / more;
    const alone = (long.alone[0] - short.alone[0]) / more;
    std.debug.print("  " ++ label ++ ": {d:.2} us (by the middle runs {d:.2}), {d:.2} MB, {d:.0} GB/s; host {d:.2}; alone {d:.2} and {d:.0} a call\n", args ++ .{
        gpu,
        (long.behind[runs / 2] - short.behind[runs / 2]) / more,
        @as(f64, @floatFromInt(bytes)) / 1e6,
        @as(f64, @floatFromInt(bytes)) / 1e3 / gpu,
        (long.host[0] - short.host[0]) / more,
        alone,
        short.alone[0] - alone * @as(f64, @floatFromInt(n[0])),
    });
}

var read_kernel: l.Kernel = .{
    .name = "hy41tp_chain_read",
    .inputs = &.{ "words", "before" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/chain_read.metal"),
};

var tile_kernel: l.Kernel = .{
    .name = "hy41tp_chain_tile",
    .inputs = &.{ "words", "before" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/chain_tile.metal"),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

/// Launches of one kernel, `wide` of them between two barriers.
const Links = struct {
    kernel: *l.Kernel,
    at: l.Grid,
    ints: []const l.Int,
    /// Numbers that a launch writes.
    out: c_int,
    wide: usize = 1,
    /// What the launches read, in turn, on from where the chain before ended.
    words: []const Array,
    next: usize = 0,

    pub fn build(c: *Links, g: *Graph, layers: usize, first: Array) !Array {
        var x: [4]Array = @splat(first);
        for (0..layers) |_| for (x[0..c.wide]) |*lane| {
            lane.* = (try l.launch(g, c.kernel, &.{ c.words[c.next % c.words.len], lane.* }, c.at, c.ints, 1, .{.{ &.{c.out}, .float32 }}))[0];
            c.next += 1;
        };
        var sum = x[0];
        for (x[1..c.wide]) |lane| sum = try g.add(sum, lane);
        return sum;
    }
};

/// The front of `pool` cut into pieces of `bytes`, at most as many as `out` holds.
fn pieces(g: *Graph, pool: Array, bytes: usize, out: []Array) ![]Array {
    const n = @min(out.len, pool_mib * mib / bytes);
    const words: c_int = @intCast(bytes / 4);
    for (out[0..n], 0..) |*x, i| {
        const at = words * @as(c_int, @intCast(i));
        x.* = try g.sliceAxis(pool, 0, at, at + words);
    }
    try ops.evalMany(out[0..n]);
    return out[0..n];
}

const Read = struct {
    wide: usize = 1,
    /// Threadgroups that read, times 4 KiB for each.
    busy: c_int,
    loads: c_int,
    /// Threadgroups in all.
    groups: c_int,
    /// Always the same bytes.
    kept: bool = false,
};

fn reads(io: std.Io, lead: *const Lead, g: *Graph, pool: Array, n: [2]usize, r: Read) !void {
    const bytes: usize = @intCast(r.busy * r.loads * 4096);
    var held: [pool_mib]Array = undefined;
    const words = try pieces(g, pool, @max(bytes, mib), &held);
    var c: Links = .{
        .kernel = &read_kernel,
        .at = .{ .grid = .{ r.groups * 256, 1, 1 }, .group = 256 },
        .ints = &.{ .{ "BUSY", r.busy }, .{ "LOADS", r.loads } },
        .out = r.busy * 8,
        .wide = r.wide,
        .words = if (r.kept) words[0..1] else words,
    };
    try line(io, lead, n, bytes * r.wide, "{d} at a level, {d} groups of {d} KiB in a grid of {d}{s}", .{ r.wide, r.busy, r.loads * 4, r.groups, if (r.kept) ", the same bytes again" else "" }, &c);
}

/// Sixteen experts of 4 bits: their codes, and how many tiles of 32 outputs over 1536 inputs these make.
const tile_bytes = 16 * 3 * 768 * 1536 / 2;
const tile_count = 16 * 3 * 768 / 32;

fn tiles(io: std.Io, lead: *const Lead, words: []const Array, rows: c_int, parts: c_int, kept: bool) !void {
    var c: Links = .{
        .kernel = &tile_kernel,
        .at = .{ .grid = .{ tile_count * parts * 32, 1, 1 }, .group = 64 },
        .ints = &.{ .{ "K", 1536 }, .{ "ROWS", rows }, .{ "PARTS", parts }, .{ "TILES", if (kept) 64 else tile_count } },
        .out = tile_count * parts,
        .words = words,
    };
    try line(io, lead, .{ 4, most }, if (kept) 0 else tile_bytes, "tiles of {d} rows, their inputs in {d} parts{s}", .{ rows, parts, if (kept) ", 1.5 MiB again and again" else "" }, &c);
}

/// The layers of a long chain of the plugin's own launches.
const most = 40;

/// The experts' two products by plans made before.
const Passes = struct {
    w: *const experts.Weights,
    low: Array,
    ids: [most]Array,
    plans: [most]Array,

    pub fn build(p: *const Passes, g: *Graph, layers: usize, first: Array) !Array {
        var low = try g.add(p.low, try g.astype(first, .bfloat16));
        const r = ops.shape(p.low)[0];
        for (p.ids[0..layers], p.plans[0..layers]) |ids, by| low = try g.sliceAxis(try experts.passes(g, &experts.expert_kernel, p.w, low, ids, by, l.gpuCores()), 0, 0, r);
        return low;
    }
};

/// A step's passes, then the same passes with every weight read from one expert.
fn passes(io: std.Io, lead: *const Lead, g: *Graph, w: *const experts.Weights, s: [2]usize) !void {
    var prng = std.Random.DefaultPrng.init(1);
    const rows = s[0] * s[1];
    const r: c_int = @intCast(rows);
    var p: Passes = .{ .w = w, .low = try timing.normal(g, &.{ r, 1536 }, .bfloat16, 1), .ids = undefined, .plans = undefined };
    var named: usize = 0;
    for (&p.ids, &p.plans) |*a, *by| {
        var ids: [experts.decode_rows][experts.topk]u32 = undefined;
        named += timing.picks(prng.random(), ids[0..rows], s[1]);
        a.* = try g.fromSlice(u32, @as([*]const u32, @ptrCast(&ids))[0 .. rows * experts.topk], &.{ r, experts.topk });
        by.* = try experts.plan(g, a.*, r, 512);
        try ops.eval(by.*);
    }
    // Scales and biases add an eighth to the codes.
    try line(io, lead, .{ 4, most }, named * (tile_bytes / 16) / most * 9 / 8, "{d} users x {d} rows", .{ s[0], s[1] }, &p);
    const one = try g.zeros(&.{ r, experts.topk }, .uint32);
    try ops.eval(one);
    p.ids = @splat(one);
    try line(io, lead, .{ 4, most }, 0, "  the same passes over one expert", .{}, &p);
}

/// Square matrices of 8 bits by the kit's row kernel.
const Square = struct {
    x: Array,
    each: [most]l.Packed,

    pub fn build(s: *const Square, g: *Graph, layers: usize, first: Array) !Array {
        var x = try g.add(s.x, try g.astype(first, .bfloat16));
        for (s.each[0..layers]) |w| x = try w.times(g, x, 8);
        return x;
    }
};

/// The router's product and pick, its matrix as `x @ w` takes it or `turned` for `x @ w.T`.
const Router = struct {
    x: Array,
    bias: Array,
    each: [most]Array,
    turned: bool,

    pub fn build(r: *const Router, g: *Graph, layers: usize, first: Array) !Array {
        var x = try g.add(r.x, first);
        for (r.each[0..layers]) |w| {
            const y = try g.matmul(x, if (r.turned) try g.transpose(w, &.{ 1, 0 }) else w);
            const to = (try experts.route(g, y, r.bias, 3.998)) orelse return error.Declined;
            x = try g.add(r.x, try g.sliceAxis(to.weights, 1, 0, 1));
        }
        return x;
    }
};

pub fn chains(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const lead: Lead = try .init(io, &g);
    const cores = l.gpuCores();
    const pool = try g.call(mlx.mlx_random_bits, .{ &[_]c_int{pool_mib * mib / 4}, @as(usize, 1), @as(c_int, 4), mlx.mlx_array{ .ctx = null } });
    try ops.eval(pool);

    std.debug.print(" launches that read nothing\n", .{});
    for (1..5) |wide| try reads(io, &lead, &g, pool, .{ 100, 1100 }, .{ .wide = wide, .busy = 1, .loads = 0, .groups = 1 });
    try reads(io, &lead, &g, pool, .{ 100, 1100 }, .{ .busy = cores, .loads = 0, .groups = cores });

    std.debug.print(" launches that read\n", .{});
    for ([_]bool{ false, true }) |kept| {
        for ([_]Read{ .{ .busy = 16, .loads = 16, .groups = 16 }, .{ .busy = 16, .loads = 16, .groups = cores }, .{ .busy = 64, .loads = 4, .groups = 64 }, .{ .busy = 64, .loads = 4, .groups = cores } }) |r| {
            var x = r;
            x.kept = kept;
            try reads(io, &lead, &g, pool, .{ 20, 220 }, x);
        }
        try reads(io, &lead, &g, pool, .{ 20, 120 }, .{ .busy = 96, .loads = 16, .groups = 96, .kept = kept });
        try reads(io, &lead, &g, pool, .{ 20, 120 }, .{ .busy = 384, .loads = 4, .groups = 384, .kept = kept });
        try reads(io, &lead, &g, pool, .{ 4, 44 }, .{ .busy = 480, .loads = 16, .groups = 480, .kept = kept });
        try reads(io, &lead, &g, pool, .{ 2, 20 }, .{ .busy = 1600, .loads = 16, .groups = 1600, .kept = kept });
    }
    for (2..5) |wide| try reads(io, &lead, &g, pool, .{ 10, 80 }, .{ .wide = wide, .busy = 96, .loads = 16, .groups = 96 });

    std.debug.print(" the matrix unit alone over 28.3 MB of 4-bit codes\n", .{});
    var held: [64]Array = undefined;
    const words = try pieces(&g, pool, tile_bytes, &held);
    for ([_]c_int{ 16, 8, 4 }) |rows| {
        for ([_]c_int{ 1, 2, 4 }) |parts| try tiles(io, &lead, words, rows, parts, false);
        try tiles(io, &lead, words, rows, 1, true);
    }

    std.debug.print(" the experts' products at 4 bits\n", .{});
    const w = try timing.expertsOf(&g, 4);
    for ([_][2]usize{ .{ 1, 1 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 8 } }) |s| try passes(io, &lead, &g, &w, s);

    std.debug.print(" square matrices of 8 bits\n", .{});
    var square: Square = .{ .x = undefined, .each = undefined };
    for (&square.each) |*m| m.* = try timing.matrix(&g, &.{hidden}, hidden, 8);
    for ([_]bool{ false, true }) |kept| {
        if (kept) square.each = @splat(square.each[0]);
        for ([_]c_int{ 1, 16, 32, 128 }) |rows| {
            square.x = try timing.normal(&g, &.{ rows, hidden }, .bfloat16, 1);
            try line(io, &lead, .{ 4, most }, if (kept) 0 else hidden * hidden * 68 / 64, "{d} rows{s}", .{ rows, if (kept) ", the same matrix again" else "" }, &square);
        }
    }

    std.debug.print(" the router\n", .{});
    var router: Router = .{ .x = undefined, .bias = try timing.normal(&g, &.{512}, .float32, 0.05), .each = undefined, .turned = false };
    for ([_]bool{ false, true }) |turned| {
        router.turned = turned;
        for (&router.each) |*m| m.* = try timing.normal(&g, if (turned) &.{ 512, hidden } else &.{ hidden, 512 }, .float32, 0.02);
        for ([_]c_int{ 1, 8, 32 }) |rows| {
            router.x = try timing.normal(&g, &.{ rows, hidden }, .float32, 1);
            try line(io, &lead, .{ 4, most }, hidden * 512 * 4, "{d} rows{s}", .{ rows, if (turned) ", the matrix turned" else "" }, &router);
        }
    }
}
