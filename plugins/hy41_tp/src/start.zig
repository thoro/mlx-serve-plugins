//! One request's plain step waits for the GPU once, and the first `layers` layers of the next one run behind it, from the pick on the GPU: while its
//! queue runs empty the next hand-over begins about 0.2 ms late. `HY41TP_START=0` switches it off.
//!
//! It changes the order of the link's calls, so both ranks do it or neither (`Rounds.agreed`). `E`: the tables' rows (gather), `S`: a layer's two
//! sums, `H`: the pick (gather).
//!   off:                   E S0 S1 .. H | wait | E S0 S1 .. H
//!   with N layers begun:   SN .. H E' S0' .. S(N-1)' | wait | SN .. H E' S0' .. S(N-1)'     (': of the next step)
//! What is begun is asked for by what both ranks hold alike and always runs to its end, so a stop, a cancellation or a second request
//! leaves no call half met.
//! The numbers stay too: the same arrays are computed by the same launches.

const std = @import("std");
const kit = @import("mlx_serve");
const streams = @import("streams.zig");
const waits = @import("fast/waits.zig");

const mlx = kit.mlx;
const A = mlx.mlx_array;

/// Whether the server this library is built for asks the drafter for plain steps (`plain_rounds`). Without that they come as forwards, which
/// begin nothing: it is then off whatever is set, and the ranks do not ask each other about it.
pub const hooked = @hasField(kit.abi.plugin.NativeDrafter, "plain_rounds");

var setting: ?bool = null;

/// On unless `text` says otherwise: `4` is on too, as builds before 0.3.11 had it, anything else is off. Never on a server without the hook.
pub fn parse(text: ?[]const u8, with_hook: bool) bool {
    return with_hook and if (text) |t| std.mem.eql(u8, t, "4") else true;
}

pub fn on() bool {
    if (setting == null) setting = parse(if (std.c.getenv("HY41TP_START")) |v| std.mem.span(v) else null, hooked);
    return setting.?;
}

/// For tests; null reads the variable again.
pub fn set(early: ?bool) void {
    setting = early;
}

/// The most layers of a plain step that begin ahead of it.
pub const most_layers = 4;
/// How many do. Tests compare with fewer. It joins link calls: both ranks must have the same.
pub var layers: u32 = most_layers;

/// A plain step's first layers, submitted before the host knew its token: what the layers behind read of them.
///
/// Their caches grow, and MLX copies a cache whole if an append meets a read in flight. The host cuts the rows these wrote off again, as it
/// cuts refused drafts, and the step that takes this writes them once more when the reads are long over, with a hand-over in
/// its middle. Behind its last layer the next step's appends would come while the GPU still has the launch that orders the writes, which holds the
/// caches: MLX then copies them.
pub const Begun = struct {
    slot: u32,
    /// Tokens before its row, and the row's token once the host knows it.
    at: u32,
    id: u32 = 0,
    /// The token before its row, and the two before it where the host knows both.
    before: u32,
    past: ?[2]u32,
    /// Layers 0 to `layers` - 1 are here.
    layers: u32 = 1,
    /// The streams behind the last of them; `norm` is the weights'.
    x: streams.Streams = .{ .h = .{}, .gates = .{}, .y = .{}, .norm = .{} },
    found: A = .{},
    /// `indexer.openRows`, the slice this owner's.
    open: []A = &.{},
    /// `drafter.Side.picks` of these layers, the slice this owner's.
    picks: []?A = &.{},
    /// Each layer's index row, if it has one.
    index: [most_layers]A = @splat(.{}),
    /// What each layer's cache takes of the row.
    row: [most_layers][2]A = @splat(@splat(.{})),

    pub fn deinit(b: *Begun, a: std.mem.Allocator) void {
        for ([_]A{ b.x.h, b.x.gates, b.x.y, b.found }) |x| free(x);
        for (b.index, b.row) |i, row| for ([_]A{ i, row[0], row[1] }) |x| free(x);
        for (b.open) |x| free(x);
        for (b.picks) |p| if (p) |x| free(x);
        a.free(b.open);
        a.free(b.picks);
    }

    fn free(x: A) void {
        if (x.ctx != null) _ = mlx.mlx_array_free(x);
    }
};

/// What became of one request's plain steps. One that was begun and not taken was thrown away.
pub const Tally = struct {
    steps: u32 = 0,
    begun: u32 = 0,
    taken: u32 = 0,
    /// Layers of the last one begun.
    layers: u32 = 0,
    crossed: waits.Count = .{},

    /// The request's line at its end.
    pub fn end(t: *const Tally, slot: u32) void {
        if (t.steps > 0) kit.log.debug("[start] slot={d} steps={d} begun={d} taken={d} thrown={d} layers={d}\n", .{ slot, t.steps, t.begun, t.taken, t.begun - t.taken, t.layers });
        t.crossed.end(t.steps);
    }
};

test "hy41_tp start: on unless set, off with 0 and with what no build knew as this alone" {
    for ([_]?[]const u8{ null, "4" }) |x| try std.testing.expect(parse(x, true));
    for ([_][]const u8{ "0", "", "1", "2", "3", "7", "8", "on", "-1" }) |x| try std.testing.expect(!parse(x, true));
}

test "hy41_tp start: on a server without the hook no plain step begins early, whatever is set" {
    for ([_]?[]const u8{ null, "0", "4" }) |x| try std.testing.expect(!parse(x, false));
}
