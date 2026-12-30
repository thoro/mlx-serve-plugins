//! The last prompt chunk and a writers' round share only expert launches.
//! Each keeps its own attention, index, state and reductions. Changing the rows of an expert launch can change rounding.
//! Both ranks must agree before the host can call back into the plugin.

const std = @import("std");
const trial = @import("../trial.zig");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const log = kit.log;
const mlx = kit.mlx;
const A = mlx.mlx_array;
const narrow = @import("../narrow.zig");

pub const available = @hasField(abi.ModelTable, "forward_company");

/// Tests of the trunk can still run against a kit without the hook.
pub const Company = if (@hasDecl(abi, "Company")) abi.Company else extern struct {
    ctx: ?*anyopaque = null,
    decoding: u32 = 0,
    round: *const fn (ctx: ?*anyopaque) callconv(.c) abi.Verdict,
};

/// The fewest writers whose round is worth it, and the fewest rows of a prompt's last chunk: a shorter one reads fewer experts than the round does.
/// Changed by tests alone.
pub var least_writers: usize = 8;
pub var least_rows: usize = 256;

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = true;
/// The rounds that rode in every layer, and their rows.
pub var ran: [2]u32 = .{ 0, 0 };

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_RIDE_ROUNDS");
    return configure(if (v) |p| std.mem.span(p) else null);
}

fn configure(v: ?[]const u8) u8 {
    set(false);
    setting = narrow.parse(v) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    ran = .{ 0, 0 };
}

pub fn on() bool {
    return setting;
}

/// Opt in on both ranks to extending a short cut's second expert call for the round.
var half = false;
pub var half_layers: std.atomic.Value(u32) = .init(0);

pub fn readHalf() u8 {
    const v = std.c.getenv("DSV41TP_RIDE_HALF");
    return configureHalf(if (v) |p| std.mem.span(p) else null);
}

fn configureHalf(v: ?[]const u8) u8 {
    setHalf(false);
    const value = v orelse return 0;
    half = narrow.parse(value) catch return unknown;
    return @intFromBool(half);
}

pub fn setHalf(to: bool) void {
    half = to;
    half_layers.store(0, .monotonic);
}

/// Only a short cut supplies a parent. Limit the joint call to the original
/// chunk's workspace and the model's bound for a single expert group.
pub fn halfWidth(parent: usize, rows: usize, writers: usize, limit: usize) usize {
    if (!trial.enabled(.ride_half, half) or writers > @min(parent, limit) -| rows) return rows;
    return rows + writers;
}

/// A wide cut already admits writers that fit in its padding. Only extend B
/// when those rows would otherwise run apart. Never shrink a padded launch.
pub fn wideWidth(chunk: ?usize, width: usize, rows: usize, writers: usize, limit: usize) usize {
    const parent = chunk orelse return width;
    if (writers <= width - rows or writers > @min(parent, limit) -| rows) return width;
    return if (trial.enabled(.ride_wide, false)) rows + writers else width;
}

pub fn noteHalf(rows: usize, writers: usize) void {
    trial.note(.ride_half);
    if (half_layers.fetchAdd(1, .monotonic) == 0)
        log.info("[dsv41-ride-half] second half of {d} rows shares its expert launch with {d} writer rows\n", .{ rows, writers });
}

test "dsv41_tp ride half: extending B is a separate opt-in and never admits a round" {
    defer setHalf(false);
    defer set(true);
    set(false);
    try std.testing.expectEqual(1, configureHalf("1"));
    try std.testing.expect(half and !asks(28, 4200));
    try std.testing.expectEqual(2280, halfWidth(4200, 2152, 128, 8192));
    try std.testing.expectEqual(2152, halfWidth(4200, 2152, 128, 2279));
    try std.testing.expectEqual(2152, halfWidth(2279, 2152, 128, 8192));
    try std.testing.expectEqual(0, configureHalf(null));
    try std.testing.expect(!half);
    try std.testing.expectEqual(2152, halfWidth(4200, 2152, 128, 8192));
    try std.testing.expectEqual(0, configureHalf("0"));
    try std.testing.expectEqual(unknown, configureHalf("2"));
    try std.testing.expect(!half);
}

test "dsv41_tp ride wide: only a shortage of padding within both bounds, independent of short cuts" {
    const t = std.testing;
    const pair = struct {
        fn agree(_: trial.Words) !void {}
        fn refuse(_: trial.Words) !void {
            return error.RanksDiffer;
        }
    };
    defer _ = trial.begin(null);
    try t.expectEqual(512, trial.bit(.ride_wide));
    _ = trial.begin("1");
    const control = [_]u32{ 1, 90817, 7321, 0, 0, 4, 513, 65, 577, 32769 };
    try t.expectError(error.RanksDiffer, trial.begins(&control, 0, pair.refuse));
    try t.expectEqual(4096, wideWidth(8192, 4096, 4096, 112, 8192));
    try trial.begins(&control, 0, pair.agree);
    for ([_]bool{ true, false, true, false }, [_]bool{ false, true, true, false }) |wide_on, short_on| {
        try trial.begins(&.{ 11, 12 }, 30000, pair.agree);
        const want: usize = if (wide_on) 4208 else 4096;
        try t.expectEqual(want, wideWidth(8192, 4096, 4096, 112, 8192));
        try t.expectEqual(want, wideWidth(4208, 4096, 4096, 112, 4208));
        try t.expectEqual(4096, wideWidth(4207, 4096, 4096, 112, 8192));
        try t.expectEqual(4096, wideWidth(8192, 4096, 4096, 112, 4207));
        try t.expectEqual(4096, wideWidth(null, 4096, 4096, 112, 8192));
        try t.expectEqual(4096, wideWidth(7000, 4096, 3672, 112, 8192));
        try t.expectEqual(4096, wideWidth(8080, 4096, 3984, 112, 8192));
        try t.expectEqual(8192, wideWidth(16384, 8192, 8192, 112, 8192));
        try t.expectEqual(16384, wideWidth(32768, 16384, 16384, 112, 8192));
        try t.expectEqual(@as(usize, if (short_on) 2264 else 2152), halfWidth(4200, 2152, 112, 8192));
        try t.expectEqual(0, trial.observed.took);
    }
    _ = trial.begin(null);
    try t.expectEqual(4096, wideWidth(8192, 4096, 4096, 112, 8192));
}

/// Whether a prompt's last chunk of `rows` rows asks for a round of `writers` requests.
pub fn asks(writers: usize, rows: usize) bool {
    return writers >= least_writers and rows >= least_rows and on();
}

/// A round of `rows` rows that a prompt's chunk took through `rode` of `layers` layers.
pub fn note(rows: usize, rode: usize, layers: usize) void {
    if (rode < layers) return log.warn("[dsv41-ride-rounds] a prompt's pass took a round through {d} of {d} layers\n", .{ rode, layers });
    if (ran[0] == 0) log.info("[dsv41-ride-rounds] a round of {d} rows runs in a prompt's pass\n", .{rows});
    ran[0] +|= 1;
    ran[1] +|= @intCast(rows);
}

/// A round whose layers run inside a prompt's chunk.
pub const Rider = struct {
    ctx: *anyopaque,
    rows: usize,
    /// The layer it waits at; the model's layers once it is through.
    next: usize = 0,
    /// Builds layer `next` up to its experts: their input, routes and weights.
    front: *const fn (ctx: *anyopaque, li: usize) anyerror![3]A,
    /// This rank's expert part of the round's rows: the layer's end. `now`: it goes to the GPU at once, else with the next layer's front.
    back: *const fn (ctx: *anyopaque, li: usize, part: A, now: bool) anyerror!void,
};

/// A prompt's last chunk, which the next round's trunk runs inside itself, or whoever holds it afterwards.
pub const Chunk = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque) anyerror!void,
    state: enum { waits, broken, done } = .waits,

    /// Broken until it is through: a round that fails inside takes the prompt with it.
    pub fn go(c: *Chunk) !void {
        std.debug.assert(c.state == .waits);
        c.state = .broken;
        try c.run(c.ctx);
        c.state = .done;
    }

    /// Behind the company's turn: the chunk runs alone where no round took it.
    pub fn finish(c: *Chunk) !void {
        switch (c.state) {
            .waits => try c.go(),
            .broken => return error.Dsv41RiddenChunk,
            .done => {},
        }
    }
};

test "dsv41_tp ride rounds: on unless set to zero, for many writers and a prompt of some rows" {
    const t = std.testing;
    defer set(true);
    try t.expectEqual(1, configure(null));
    try t.expect(asks(least_writers, least_rows));
    try t.expect(!asks(least_writers - 1, 3000));
    try t.expect(!asks(28, least_rows - 1));
    try t.expectEqual(0, configure("0"));
    try t.expect(!asks(28, 3000));
    try t.expectEqual(1, configure("1"));
    try t.expect(asks(28, 3000));
    try t.expectEqual(unknown, configure("2"));
    try t.expect(!asks(28, 3000));
}

test "dsv41_tp ride rounds: a prompt's chunk runs once, inside the round or behind it, and never again after a failure" {
    const t = std.testing;
    const Runs = struct {
        n: usize = 0,
        fails: bool = false,

        fn run(ctx: *anyopaque) anyerror!void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.n += 1;
            if (r.fails) return error.Planted;
        }
    };
    for ([_]bool{ false, true }) |inside| {
        var runs: Runs = .{};
        var chunk: Chunk = .{ .ctx = &runs, .run = &Runs.run };
        if (inside) try chunk.go();
        try chunk.finish();
        try t.expectEqual(1, runs.n);
    }
    var runs: Runs = .{ .fails = true };
    var chunk: Chunk = .{ .ctx = &runs, .run = &Runs.run };
    try t.expectError(error.Planted, chunk.go());
    try t.expectError(error.Dsv41RiddenChunk, chunk.finish());
    try t.expectEqual(1, runs.n);
}
