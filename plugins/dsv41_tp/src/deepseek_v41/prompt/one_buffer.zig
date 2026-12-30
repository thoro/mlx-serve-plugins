//! A prompt's experts at 1,280 to 6,143 rows a call, 20 to 95 an expert: they run on the one-buffer schedule that the wider calls have, whose
//! matrix-unit calls read the weights, and in the down pass the rows too, from memory. The double-buffered one copies both into registers first. The
//! depth order and the roundings are the same, so the words are. Up to 2,048 rows the packed weights of the next 128 inputs are read before the matrix
//! calls of these; from 3,072 on that brought less than the plain schedule. There a kernel bench took 1 to 3.6 % off a layer's experts with 96 rows a
//! tile in place of 128, with even and with skewed picks; below 3,072 rows with skewed picks alone. Until a load has shown it, only a trial's bit asks.
//! From 256 to 1,536 rows, 4 to 24 an expert, another bit asks for tiles of 32 rows by 128 outputs that stage their rows once (`team`): in the bench 6 to
//! 17 % less for a layer's experts to 1,280 rows, 2 to 13 at 1,536, and 2 % more at 2,048. There 64 rows a tile lost too, with skewed picks.
//! `DSV41TP_PROMPT_SEG`, 1 unless set, 0 for the double-buffered schedule; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("../narrow.zig");
const trial = @import("../trial.zig");

/// The rows of a tile, whether the next weights are read ahead, and whether four blocks of 32 outputs share the tile's rows.
pub const Tile = struct { bm: c_int, look: bool, team: bool = false };

/// By the rows of a call, up to and with `last`. Both gathers and the counting sort before them ask here.
const table = [_]struct { first: c_int, last: c_int, tile: Tile }{
    .{ .first = 1280, .last = 2048, .tile = .{ .bm = 64, .look = true } },
    .{ .first = 2049, .last = 3071, .tile = .{ .bm = 64, .look = false } },
    .{ .first = 3072, .last = 6143, .tile = .{ .bm = 128, .look = false } },
};

const team = struct {
    const first = 256;
    const last = 1536;
    const tile = Tile{ .bm = 32, .look = false, .team = true };
};

/// Null where the double-buffered schedule stays.
pub fn of(rows: c_int) ?Tile {
    if (rows >= team.first and rows <= team.last and trial.enabled(.team_rows, false)) return team.tile;
    for (table) |l| if (rows >= l.first and rows <= l.last)
        return if (l.tile.bm == 128 and trial.enabled(.tiles_96, false)) .{ .bm = 96, .look = l.tile.look } else l.tile;
    return null;
}

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
var logged = false;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_PROMPT_SEG");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    logged = false;
}

pub fn on() bool {
    return setting;
}

pub fn note(pairs: c_int, tile: Tile) void {
    if (tile.team) trial.note(.team_rows) else if (tile.bm == 96) trial.note(.tiles_96);
    if (!logged) log.info("[dsv41-one-buffer] a prompt's experts on the one-buffer schedule: {d} pairs of row and expert\n", .{pairs});
    logged = true;
}

fn agree(_: trial.Words) anyerror!void {}

/// For tests: a trial's prompts take turns between tiles of 96 rows, today's and shared rows with codes in pairs, until `endTurns`.
pub fn takeTurns() !void {
    _ = trial.begin("1");
    const masks = [_]u32{ trial.bit(.index_shared) | trial.bit(.tiles_96), trial.bit(.index_shared), trial.bit(.index_shared) | trial.bit(.team_rows) | trial.bit(.code_pairs) };
    try trial.begins(&([_]u32{ 1, trial.magic[0], trial.magic[1], 0, 0, masks.len } ++ masks), 0, agree);
}

pub fn endTurns() void {
    _ = trial.begin(null);
}

/// For tests: the next prompt of `takeTurns`.
pub fn nextPrompt() !void {
    try trial.begins(&.{ 11, 12 }, 0, agree);
}

test "dsv41_tp one buffer: 96 rows a tile only from 3,072 rows on, shared rows only from 256 to 1,536, and only for the prompts whose mask asks" {
    const t = std.testing;
    defer endTurns();
    endTurns();
    try t.expectEqual(Tile{ .bm = 128, .look = false }, of(3072).?);
    try t.expectEqual(null, of(1279));
    try takeTurns();
    for (0..6) |i| {
        try nextPrompt();
        for ([_]c_int{ 1537, 2048, 2049, 3071, 3072, 6143 }) |rows| {
            const wide = rows >= 3072;
            const tile = of(rows).?;
            try t.expectEqual(Tile{ .bm = if (!wide) 64 else if (i % 3 == 0) 96 else 128, .look = rows <= 2048 }, tile);
            trial.observed.took = 0;
            note(6 * rows, tile);
            try t.expectEqual(if (wide and i % 3 == 0) trial.bit(.tiles_96) else 0, trial.observed.took);
        }
        for ([_]c_int{ 256, 1279, 1280, 1536 }) |rows| {
            const other: ?Tile = if (rows < 1280) null else .{ .bm = 64, .look = true };
            try t.expectEqual(if (i % 3 == 2) team.tile else other, of(rows));
            trial.observed.took = 0;
            if (of(rows)) |tile| note(6 * rows, tile);
            try t.expectEqual(if (i % 3 == 2) trial.bit(.team_rows) else 0, trial.observed.took);
        }
        try t.expectEqual(null, of(255));
        try t.expectEqual(null, of(6144));
    }
}
