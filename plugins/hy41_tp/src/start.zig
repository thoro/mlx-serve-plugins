//! `HY41TP_START`: what is handed to the GPU earlier at the start of a draft round or a plain step, a sum of the parts below, `plain` unless set.
//! Each time the GPU's queue runs empty the next hand-over begins about 0.2 ms late, so a small one ahead of a big one costs a start.
//!
//! For `history` and `tables` the order of the link calls stays: the drafter's gathers, the tables' rows, then each layer's two sums. So the
//! ranks need not be set alike. `plain` changes it, on both ranks or on neither (`Rounds.agreed`). `E`: the tables' rows (gather), `S`: a
//! layer's two sums, `H`: the pick (gather).
//!   plain step, off:       E S0 S1 .. H | wait | E S0 S1 .. H
//!   plain step, `plain`:   S1 .. H E' S0' | wait | S1 .. H E' S0'     (': of the next step)
//! What is begun is asked for by what both ranks hold alike and always runs to its end, so a stop, a cancellation or a second request
//! leaves no call half met.
//! The numbers stay too: the same arrays are computed by the same launches.

const std = @import("std");
const kit = @import("mlx_serve");
const streams = @import("streams.zig");

const mlx = kit.mlx;
const A = mlx.mlx_array;

/// The cached rows a drafter's pass reads go with its first layer.
pub const history: u8 = 1;
/// The tables' rows go with the open index rows, before layer 0 is built, and layer 0 does not wait for the ranks to exchange them.
pub const tables: u8 = 2;
/// One request's plain step waits for the GPU once, and all of the next step up to layer 0 runs behind it, from the pick on the GPU.
pub const plain: u8 = 4;

/// Whether the server this library is built for asks the drafter for plain steps (`plain_rounds`). Without that they come as forwards, which
/// begin nothing: `plain` is then off whatever is set, and the ranks do not ask each other about it.
pub const hooked = @hasField(kit.abi.plugin.NativeDrafter, "plain_rounds");

var setting: ?u8 = null;
/// For tests: how often each part was used.
pub var used: struct { history: usize = 0, tables: usize = 0 } = .{};

/// The parts that `text` names, `plain` where there is none; what is no sum of them is none. `plain` only on a server with the hook.
pub fn parse(text: ?[]const u8, with_hook: bool) u8 {
    const all = history | tables | plain;
    const v = if (text) |t| std.fmt.parseInt(u8, t, 10) catch 0 else plain;
    if (v & ~all != 0) return 0;
    return if (with_hook) v else v & ~plain;
}

pub fn on(part: u8) bool {
    if (setting == null) setting = parse(if (std.c.getenv("HY41TP_START")) |v| std.mem.span(v) else null, hooked);
    return setting.? & part != 0;
}

/// For tests; null reads the variable again.
pub fn set(parts: ?u8) void {
    setting = parts;
}

/// A plain step's part up to layer 0, submitted before the host knew its token: what the layers behind read of it.
///
/// Layer 0's cache grows, and MLX copies a cache whole if an append meets a read in flight. The host cuts the row this wrote off again, as it
/// cuts refused drafts, and the step that takes this writes it once more behind its last layer, when the read is long over.
pub const Begun = struct {
    slot: u32,
    /// Tokens before its row, and the row's token once the host knows it.
    at: u32,
    id: u32 = 0,
    /// The streams behind layer 0; `norm` is the weights'.
    x: streams.Streams = .{ .h = .{}, .gates = .{}, .y = .{}, .norm = .{} },
    found: A = .{},
    /// `indexer.openRows`, the slice this owner's.
    open: []A = &.{},
    /// Layer 0's index row, if it has one.
    index: A = .{},
    /// What layer 0's cache takes of the row.
    row: [2]A = @splat(.{}),

    pub fn deinit(b: *Begun, a: std.mem.Allocator) void {
        for ([_]A{ b.x.h, b.x.gates, b.x.y, b.found, b.index, b.row[0], b.row[1] }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (b.open) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        a.free(b.open);
    }
};

/// What became of one request's plain steps. One that was begun and not taken was thrown away.
pub const Tally = struct {
    steps: u32 = 0,
    begun: u32 = 0,
    taken: u32 = 0,

    /// The request's line at its end.
    pub fn end(t: *const Tally, slot: u32) void {
        if (t.steps > 0) kit.log.info("[start] slot={d} steps={d} begun={d} taken={d} thrown={d}\n", .{ slot, t.steps, t.begun, t.taken, t.begun - t.taken });
    }
};

test "hy41_tp start: a sum of the parts, the plain step's unless set" {
    try std.testing.expectEqual(plain, parse(null, true));
    try std.testing.expectEqual(0, parse("0", true));
    try std.testing.expectEqual(history | tables, parse("3", true));
    try std.testing.expectEqual(plain, parse("4", true));
    for ([_][]const u8{ "", "8", "on", "-1" }) |x| try std.testing.expectEqual(0, parse(x, true));
}

test "hy41_tp start: on a server without the hook no plain step begins early, whatever is set" {
    try std.testing.expectEqual(0, parse(null, false));
    try std.testing.expectEqual(0, parse("4", false));
    try std.testing.expectEqual(history | tables, parse("7", false));
}
