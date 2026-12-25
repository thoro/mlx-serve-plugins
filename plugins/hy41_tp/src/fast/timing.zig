//! Times this folder's kernels alone, on random numbers of the release's shapes: `zig build timing -Dmlx-lib=<dir> -- [group]`.
//! Each line runs a chain of layers with weights of their own, each layer's launch waiting for the one before, as in the model.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const experts = @import("experts.zig");
const hc = @import("hc.zig");
const head = @import("head.zig");
const indexer = @import("indexer.zig");
const l = @import("launch.zig");
const trials = @import("trials.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Array = l.Array;
const Graph = l.Graph;

const hidden = 3072;
const groups = .{ .attention = attention, .router = router, .experts = routed, .streams = streams, .indexer = index, .drafter = drafter, .head = logits, .loads = loads, .apart = apart, .near = near, .trials = tried, .wide = wide };

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    mlx.installErrorHandler();
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !l.ready(mlx.gpuStream())) std.process.fatal("these kernels need a Metal GPU with matrix units", .{});
    var known = false;
    inline for (@typeInfo(@TypeOf(groups)).@"struct".field_names) |name| if (args.len < 2 or std.mem.eql(u8, args[1], name)) {
        known = true;
        std.debug.print("{s}\n", .{name});
        try @field(groups, name)(init.io);
    };
    if (!known) std.process.fatal("no group {s}", .{args[1]});
}

/// Random numbers that are in memory before the clock starts.
fn normal(g: *Graph, shape: []const c_int, dt: ops.Dtype, scale: f32) !Array {
    const x = try g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, dt, @as(f32, 0), scale, mlx.mlx_array{ .ctx = null } });
    try ops.eval(x);
    return x;
}

/// `[lead.., k]` weights of about 0.05 at `bits`.
fn matrix(g: *Graph, lead: []const c_int, k: c_int, bits: c_int) !l.Packed {
    var sh: [4]c_int = undefined;
    @memcpy(sh[0..lead.len], lead);
    const shape = sh[0 .. lead.len + 1];
    shape[lead.len] = @divExact(k * bits, 32);
    const w = try g.call(mlx.mlx_random_bits, .{ shape.ptr, shape.len, @as(c_int, 4), mlx.mlx_array{ .ctx = null } });
    try ops.eval(w);
    shape[lead.len] = @divExact(k, 64);
    const step = 0.17 / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(bits)));
    const s = try constant(g, shape, step);
    return .{ .w = w, .scales = s, .biases = try constant(g, shape, -0.085) };
}

fn constant(g: *Graph, shape: []const c_int, v: f32) !Array {
    const x = try g.contiguous(try g.astype(try g.full(shape, try g.fromSlice(f32, &.{v}, &.{}), .float32), .bfloat16));
    try ops.eval(x);
    return x;
}

const runs = 7;

/// The quickest and the middle of `runs` evaluations of what `build` returns, a layer; the first, which compiles, is not counted.
fn time(io: std.Io, layers: usize, bytes: usize, comptime label: []const u8, args: anytype, ctx: anytype) !void {
    var us: [runs]f64 = undefined;
    for (0..runs + 1) |i| {
        var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
        defer g.deinit();
        const out = try ctx.build(&g);
        const clock = kit.util.io_util.Stopwatch.init(io);
        try ops.eval(out);
        if (i > 0) us[i - 1] = @as(f64, @floatFromInt(clock.read())) / 1e3 / @as(f64, @floatFromInt(layers));
    }
    std.mem.sort(f64, &us, {}, std.sort.asc(f64));
    std.debug.print("  " ++ label ++ ": {d:.1} us a layer (middle {d:.1}), {d:.1} MB read, {d:.0} GB/s\n", args ++ .{ us[0], us[runs / 2], @as(f64, @floatFromInt(bytes)) / 1e6, @as(f64, @floatFromInt(bytes)) / 1e3 / us[0] });
}

/// The same launches without the empty threadgroups of `l.filled`.
fn unfilled(io: std.Io, layers: usize, bytes: usize, ctx: anytype) !void {
    l.fills = false;
    defer l.fills = true;
    try time(io, layers, bytes, "  the same, not filled up", .{}, ctx);
}

// ── attention ──

const Attention = struct {
    const layers = 12;
    calls: [layers]attn.Call,
    read: *const attn.Read = &attn.partials,

    /// A layer's gate is the layer before's output, which has its shape.
    pub fn build(x: *const Attention, g: *Graph) !Array {
        var out = x.calls[0].gate;
        for (x.calls) |c| {
            var call = c;
            call.gate = out;
            out = (try attn.attendBy(g, &call, x.read)) orelse return error.Declined;
        }
        return out;
    }
};

/// `block`: the rows of drafters' blocks, behind so many tokens.
/// `keys`: which tokens a window layer's rows read, each those up to its own as in the model, all the same or none that another row reads.
const Reads = struct { h: c_int, users: usize, per: usize, picks: c_int = 0, block: usize = 0, keys: enum { neighbouring, same, separate } = .neighbouring };
const window_prompt: Reads = .{ .h = 32, .users = 1, .per = 2048, .picks = 0 };

fn attention(io: std.Io) !void {
    // One Mac's heads: 32 of a window layer, 16 of an indexed one.
    for ([_]Reads{
        .{ .h = 32, .users = 1, .per = 1, .picks = 0 },
        .{ .h = 32, .users = 1, .per = 8, .picks = 0 },
        .{ .h = 32, .users = 16, .per = 1, .picks = 0 },
        .{ .h = 32, .users = 16, .per = 8, .picks = 0 },
        .{ .h = 16, .users = 1, .per = 1, .picks = 511 },
        .{ .h = 16, .users = 1, .per = 8, .picks = 511 },
        .{ .h = 16, .users = 16, .per = 1, .picks = 511 },
        .{ .h = 16, .users = 16, .per = 8, .picks = 511 },
        window_prompt,
        .{ .h = 16, .users = 1, .per = 2048, .picks = 511 },
    }) |s| try attended(io, s, .none);
}

/// How much of what several rows load comes from a cache: the same launch and as many loads, over keys that are shared or not.
fn loads(io: std.Io) !void {
    for ([_]usize{ 8, 128 }) |per| inline for (.{ .same, .neighbouring, .separate }) |keys| {
        std.debug.print("  {t} keys\n", .{keys});
        try attended(io, .{ .h = 32, .users = 1, .per = per, .keys = keys }, .none);
    };
}

/// A decode step's window rows, with a load of the keys for each and with one for up to four.
fn near(io: std.Io) !void {
    for ([_][2]usize{ .{ 1, 1 }, .{ 1, 4 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 2 }, .{ 16, 4 }, .{ 16, 8 } }) |s| try attended(io, .{ .h = 32, .users = s[0], .per = s[1] }, .near);
}

fn drafter(io: std.Io) !void {
    for ([_]Reads{ .{ .h = 32, .users = 1, .per = 7, .block = 2041 }, .{ .h = 32, .users = 1, .per = 4, .block = 2041 }, .{ .h = 32, .users = 16, .per = 7, .block = 2041 } }) |s| try attended(io, s, .none);
}

/// Times the plugin's reads and, beside them, trial ones: a prompt's with one and two or with four rows to a load of the window, or a decode step's
/// in tiles of 64 and 128 keys.
fn attended(io: std.Io, s: Reads, trial: enum { none, narrow, wide, near }) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const n = s.users * s.per;
    const r: c_int = @intCast(n);
    const tokens: c_int = if (s.block > 0) @intCast(s.block) else if (s.picks > 0) 16384 else if (s.keys == .separate) @intCast(512 * n) else 2560;
    var rows: [attn.max_rows]attn.Row = undefined;
    for (rows[0..n], 0..) |*w, i| {
        const at: u32 = @intCast(switch (s.keys) {
            .neighbouring => @as(usize, @intCast(tokens)) - s.per + i % s.per,
            .same => @as(usize, @intCast(tokens)) - 1,
            .separate => 512 * i + 511,
        });
        w.* = if (s.block > 0) .{ .user = @intCast(i / s.per), .first = 0, .count = @intCast(s.block), .cap = @intCast(s.block) } else if (s.picks > 0) .{ .user = @intCast(i / s.per), .first = at / 4 * 4, .count = at % 4 + 1, .cap = @intCast(tokens) } else .{ .user = @intCast(i / s.per), .first = at - 511, .count = 512, .cap = @intCast(tokens), .token = at - 511 };
    }
    var kv: [Attention.layers][attn.max_users]Array = undefined;
    var x: Attention = .{ .calls = undefined };
    const ids = try std.heap.c_allocator.alloc(i32, n * @as(usize, @intCast(s.picks)));
    defer std.heap.c_allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i % 511 * 7);
    for (&x.calls, &kv) |*c, *k| {
        for (k[0..s.users]) |*a| a.* = try normal(&g, &.{ tokens, attn.row_width }, .bfloat16, 1);
        c.* = .{
            .q = try normal(&g, &.{ r, s.h * attn.value }, .bfloat16, 1),
            .angles = try normal(&g, &.{ r, attn.rotary }, .float32, 1),
            .kv_b = try matrix(&g, &.{s.h * (attn.key + attn.value)}, attn.latent, 8),
            .kv = k[0..s.users],
            .rows = rows[0..n],
            .picks = if (s.picks > 0) try g.fromSlice(i32, ids, &.{ r, s.picks }) else null,
            .own = if (s.block > 0) try normal(&g, &.{ r, attn.row_width }, .bfloat16, 1) else null,
            .sinks = try normal(&g, &.{s.h}, .float32, 1),
            .gate = try normal(&g, &.{ r, s.h * attn.value }, .bfloat16, 1),
        };
    }
    const read: usize = if (s.block > 0) s.block else if (s.picks > 0) attn.budget else 512;
    // 16 heads of a row load its keys for the scores and their latent parts again for the sums, and their queries again for each 32 keys.
    const h: usize = @intCast(s.h);
    const row_loads = n * h / 16 * read * 2 * (attn.row_width + attn.latent);
    const kv_b = h * (attn.key + attn.value) * (attn.latent + 32) + n * h / 16 * read * attn.row_width;
    const four_loads = row_loads / s.per * ((s.per + 3) / 4);
    const bytes = (if (s.block > 0) four_loads else row_loads) + kv_b;
    try time(io, Attention.layers, bytes, "{d} users x {d} rows, {d} heads, {d} tokens a row", .{ s.users, s.per, s.h, read }, &x);
    if (n == 1) try unfilled(io, Attention.layers, bytes, &x);
    if (s.block > 0) {
        for (&x.calls) |*c| c.own = null;
        try time(io, Attention.layers, row_loads + kv_b, "  the same without the blocks' own tokens, a load for each row", .{}, &x);
    }
    if (trial == .near) inline for (.{ 64, 128 }) |tile| {
        x.read = trials.near(tile);
        try time(io, Attention.layers, four_loads + kv_b, "  the same, up to 4 rows to a load, {d} keys a threadgroup", .{tile}, &x);
    };
    inline for (.{ 1, 2, 4 }) |rows_a_load| if (trial == if (rows_a_load == 4) .wide else .narrow) {
        x.read = trials.window(rows_a_load);
        try time(io, Attention.layers, row_loads / rows_a_load + kv_b, "  the same, {d} rows to a load", .{rows_a_load}, &x);
    };
}

// ── experts ──

const Experts = struct {
    const layers = 12;
    w: experts.Weights,
    h: Array,
    ids: [layers]Array,
    weights: Array,

    /// A layer's input is the layer before's output.
    pub fn build(x: *const Experts, g: *Graph) !Array {
        var h = x.h;
        for (x.ids) |ids| h = (try experts.half(g, &x.w, h, ids, x.weights)) orelse return error.Declined;
        return h;
    }
};

/// The experts' plan and two products alone.
const Products = struct {
    x: *const Experts,
    kernel: *l.Kernel,

    /// A layer's latent rows are the first of the parts of the layer before.
    pub fn build(p: *const Products, g: *Graph) !Array {
        const r = ops.shape(p.x.h)[0];
        var low = try g.sliceAxis(p.x.h, 1, 0, 1536);
        for (p.x.ids) |ids| {
            const by = try experts.plan(g, ids, r, 512);
            low = try g.sliceAxis(try experts.passes(g, p.kernel, &p.x.w, low, ids, by, l.gpuCores()), 0, 0, r);
        }
        return low;
    }
};

/// The picks of users with `per` rows each, a fifth of a later row's taken over from the user's first, and how many experts they name.
fn picks(random: std.Random, ids: [][experts.topk]u32, per: usize) usize {
    var named: std.StaticBitSet(512) = .empty;
    for (ids, 0..) |*row, r| for (row, 0..) |*id, j| {
        id.* = if (r % per > 0 and random.float(f32) < 0.2) ids[r - r % per][j] else random.uintLessThan(u32, 512);
        while (std.mem.indexOfScalar(u32, row[0..j], id.*) != null) id.* = random.uintLessThan(u32, 512);
        named.set(id.*);
    };
    return named.count();
}

fn routed(io: std.Io) !void {
    try chosen(io, false);
}

/// Times the experts' half of a layer, or for `forms` its two products alone in both forms.
fn chosen(io: std.Io, forms: bool) !void {
    const k = 1536;
    const n = 768;
    var prng = std.Random.DefaultPrng.init(1);
    for ([_]c_int{ 4, 5, 6, 8 }) |bits| {
        var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
        defer g.deinit();
        var x: Experts = undefined;
        x.w = .{
            .latent = try matrix(&g, &.{k}, hidden, 8),
            .shared = try matrix(&g, &.{2 * n}, hidden, 8),
            .close = try matrix(&g, &.{hidden}, k + n, 8),
            .gate_up = try matrix(&g, &.{ 512, 2, n }, k, bits),
            .down = try matrix(&g, &.{ 512, k }, n, bits),
            .bits = bits,
            .limit = 10,
        };
        for ([_][2]usize{ .{ 1, 1 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 8 }, .{ 1, 2048 } }) |s| {
            const rows = s[0] * s[1];
            if (rows > experts.decode_rows and (forms or bits == 5 or bits == 6)) continue;
            const r: c_int = @intCast(rows);
            x.h = try normal(&g, &.{ r, hidden }, .bfloat16, 1);
            x.weights = try normal(&g, &.{ r, experts.topk }, .float32, 0.2);
            var named: usize = 0;
            for (&x.ids) |*a| {
                var ids: [experts.max_rows][experts.topk]u32 = undefined;
                named += picks(prng.random(), ids[0..rows], s[1]);
                a.* = try g.fromSlice(u32, @as([*]const u32, @ptrCast(&ids))[0 .. rows * experts.topk], &.{ r, experts.topk });
            }
            const expert = 3 * n * k * (@as(usize, @intCast(bits)) * 8 + 4) / 64;
            const dense = hidden * (k + 2 * n + k + n) * 68 / 64;
            const what = .{ bits, s[0], s[1], named / Experts.layers };
            if (!forms) {
                try time(io, Experts.layers, named * expert / Experts.layers + dense, "{d} bits, {d} users x {d} rows, {d} experts read", what, &x);
                continue;
            }
            try time(io, Experts.layers, named * expert / Experts.layers, "{d} bits, {d} users x {d} rows, {d} experts read, products alone, codes into the matrix unit", what, &Products{ .x = &x, .kernel = &experts.expert_kernel });
            try time(io, Experts.layers, named * expert / Experts.layers, "  the same, unpacked to BF16 first", .{}, &Products{ .x = &x, .kernel = &trials.unpacked });
        }
    }
}

// ── kernels that the plugin does not launch, beside its own ──

fn apart(io: std.Io) !void {
    try sublayers(io, true);
}

fn tried(io: std.Io) !void {
    try attended(io, window_prompt, .narrow);
    try chosen(io, true);
}

/// By itself, because a pipeline may be granted fewer than its 512 threads.
fn wide(io: std.Io) !void {
    try attended(io, window_prompt, .wide);
}

// ── head ──

const Head = struct {
    w: l.Packed,
    x: Array,
    form: enum { own, f32_rows, bf16 },

    /// The likeliest token of each row.
    pub fn build(h: *const Head, g: *Graph) !Array {
        const y = switch (h.form) {
            .own => try head.times(g, h.w, h.x, 8),
            .f32_rows => try g.qmm(try g.astype(h.x, .float32), h.w.w, h.w.scales, h.w.biases, l.Packed.group, 8),
            .bf16 => try h.w.times(g, h.x, 8),
        };
        return g.argmax(y, 1, false);
    }
};

fn logits(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const w = try matrix(&g, &.{60416}, hidden, 8);
    const bytes = 60416 * hidden * 68 / 64;
    for ([_]c_int{ 1, 8, 16, 128 }) |rows| {
        var h: Head = .{ .w = w, .x = try normal(&g, &.{ rows, hidden }, .bfloat16, 1), .form = .own };
        try time(io, 1, bytes, "{d} rows and their best tokens, F32", .{rows}, &h);
        h.form = .f32_rows;
        if (rows < head.least) try time(io, 1, bytes * @as(usize, @intCast(rows)), "  the same, not filled up", .{}, &h);
        h.form = .bf16;
        try time(io, 1, bytes, "  the same in BF16", .{}, &h);
    }
}

// ── router ──

const Router = struct {
    const layers = 41;
    x: Array,
    bias: Array,
    weights: [layers]Array,

    /// The product as the plain forward makes it, in F32, then the pick; a layer's input waits for the picks before it.
    pub fn build(r: *const Router, g: *Graph) !Array {
        var x = r.x;
        for (&r.weights) |w| {
            const to = (try experts.route(g, try g.matmul(x, w), r.bias, 3.998)) orelse return error.Declined;
            x = try g.add(r.x, try g.sliceAxis(to.weights, 1, 0, 1));
        }
        return x;
    }
};

fn router(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    var x: Router = .{ .x = undefined, .bias = try normal(&g, &.{512}, .float32, 0.05), .weights = undefined };
    for (&x.weights) |*w| w.* = try normal(&g, &.{ hidden, 512 }, .float32, 0.02);
    for ([_]c_int{ 1, 8, 16, 128, 2048 }) |rows| {
        x.x = try normal(&g, &.{ rows, hidden }, .float32, 1);
        try time(io, Router.layers, hidden * 512 * 4, "{d} rows", .{rows}, &x);
    }
}

// ── hyper-connections ──

const Sites = struct {
    const count = 84;
    x: hc.Streams,
    sites: [count]hc.Site,
    /// Threadgroups for each row, or for each eight in one launch or in two, the mixes of eight in so many slices.
    by: union(enum) { row: hc.Cut, eight, apart: c_int },

    /// Each sublayer hands its input back as its output.
    pub fn build(s: *const Sites, g: *Graph) !Array {
        var x = s.x;
        for (&s.sites) |*site| {
            const eps: hc.Eps = .{ .norm = 1e-5, .hc = 1e-3, .magnitude = 1 };
            const in = switch (s.by) {
                .row => |cut| try hc.enterBy(g, x, site, eps, cut),
                .eight => try hc.enterBy(g, x, site, eps, null),
                .apart => |slices| try trials.enterApart(g, x, site, eps, slices),
            };
            x = .{ .h = in.h, .gates = in.gates, .y = in.x, .norm = site.norm };
        }
        return x.y;
    }
};

fn streams(io: std.Io) !void {
    try sublayers(io, false);
}

/// Times the plugin's two forms, or for `forms` the one for many rows beside its work in two launches.
fn sublayers(io: std.Io, forms: bool) !void {
    const d = 3072;
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    var s: Sites = undefined;
    for (&s.sites) |*site| site.* = .{ .mixes = try normal(&g, &.{ 8, 4 * d }, .float32, 0.02), .scale = try normal(&g, &.{2}, .float32, 1), .base = try normal(&g, &.{8}, .float32, 1), .norm = try normal(&g, &.{d}, .float32, 1) };
    for ([_]c_int{ 1, 2, 8, 16, 32, 64, 128, 2048 }) |r| {
        const rows: usize = @intCast(r);
        s.x = .{ .h = try normal(&g, &.{ r, 4, d }, .float32, 1), .gates = try normal(&g, &.{ r, 8 }, .float32, 1), .y = try normal(&g, &.{ r, d }, .bfloat16, 1), .norm = try normal(&g, &.{d}, .float32, 1) };
        // A row's own numbers: its streams read, written and read again.
        const own = rows * 3 * 4 * d * 4;
        const weights = 8 * 4 * d * 4;
        const shared = weights * ((rows + 7) / 8) + own;
        s.by = .eight;
        try time(io, Sites.count, shared, "{d} rows, eight a threadgroup", .{r}, &s);
        if (forms) {
            for ([_]c_int{ 4, 8, 16 }) |slices| {
                s.by = .{ .apart = slices };
                try time(io, Sites.count, shared, "  the same in two launches, the mixes of eight in {d} threadgroups", .{slices}, &s);
            }
            continue;
        }
        if (r <= 128) for ([_]hc.Cut{ .{}, .{ .slices = 48, .threads = 256 }, .{ .threads = 256 } }) |by| {
            s.by = .{ .row = by };
            try time(io, Sites.count, weights * rows + own, "{d} rows, {d} threadgroups of {d} a row", .{ r, by.slices, by.threads }, &s);
            if (r <= 2) try unfilled(io, Sites.count, weights * rows + own, &s);
        };
    }
}

// ── indexer ──

const Index = struct {
    const layers = 12;
    q: Array,
    share: Array,
    angles: Array,
    caches: [layers][attn.max_users]Array,
    users: usize,
    tokens: []const indexer.Token,

    /// A layer waits for the one before by its angles, made from that one's picks in one more small launch.
    pub fn build(x: *const Index, g: *Graph) !Array {
        var angles = x.angles;
        for (&x.caches) |*c| {
            const picked = (try indexer.picks(g, x.q, x.share, c[0..x.users], x.tokens, angles)) orelse return error.Declined;
            angles = try g.astype(try g.sliceAxis(picked, 1, 0, attn.rotary), .float32);
        }
        return angles;
    }
};

fn index(io: std.Io) !void {
    for ([_][3]usize{ .{ 1, 1, 20_000 }, .{ 1, 8, 20_000 }, .{ 16, 1, 20_000 }, .{ 16, 8, 20_000 }, .{ 1, 1, 100_000 }, .{ 1, 8, 100_000 }, .{ 1, 1, 1_000_000 }, .{ 1, 2048, 32_000 }, .{ 1, 2048, 128_000 } }) |s| {
        var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
        defer g.deinit();
        const n = s[0] * s[1];
        const r: c_int = @intCast(n);
        var tokens: [attn.max_rows]indexer.Token = undefined;
        for (tokens[0..n], 0..) |*k, i| k.* = .{ .user = @intCast(i / s[1]), .at = @intCast(s[2] - s[1] + i % s[1]) };
        var x: Index = .{ .q = try normal(&g, &.{ r, indexer.heads * indexer.dim }, .bfloat16, 1), .share = try normal(&g, &.{ r, indexer.heads }, .bfloat16, 1), .angles = try normal(&g, &.{ r, attn.rotary }, .float32, 1), .caches = undefined, .users = s[0], .tokens = tokens[0..n] };
        for (&x.caches) |*c| for (c[0..s[0]]) |*a| {
            a.* = try normal(&g, &.{ @intCast(s[2]), indexer.dim }, .bfloat16, 1);
        };
        // Of each user's rows, every fourth.
        try time(io, Index.layers, s[0] * s[2] / 4 * indexer.dim * 2, "{d} users x {d} rows, {d} tokens", .{ s[0], s[1], s[2] }, &x);
    }
}
