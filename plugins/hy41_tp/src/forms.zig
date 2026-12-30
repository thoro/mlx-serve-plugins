//! Launch accounting and the capabilities established before the first pass.
const std = @import("std");
const kit = @import("mlx_serve");

pub var agreed = false;
pub var draw_ready = false;

pub inline fn large(users: usize) bool {
    return users > @import("gap.zig").most_users;
}

pub const most_rows = 8;

pub fn few(rows: usize) bool {
    return rows > 1 and rows <= most_rows;
}

/// What passes of 2 to 8 rows launched. Totals of the process, whose GPU calls come from one thread; a test with two ranks looks at each alone.
pub const Count = struct {
    /// By the rows that go behind layer 0.
    passes: u64 = 0,
    rows: u64 = 0,
    /// Layers of a few rows. One that goes on with its last row alone is not in it.
    layers: u64 = 0,
    /// `route`'s launches.
    routed: u64 = 0,
    /// `many`'s products.
    many: u64 = 0,
    /// Hand-overs inside the passes.
    handed: u64 = 0,
    /// Streams' launches that waited for the link, and those that made the streams twice.
    waited: u64 = 0,
    twice: u64 = 0,
    /// Layers' experts for 5 rows of one request by `near`.
    nears: u64 = 0,
    /// Drafts of blocks alone, and those picked by `chain`.
    drafts: u64 = 0,
    chained: u64 = 0,
    /// Fused proposal depths and settlement calls.
    draw_picks: u64 = 0,
    draw_checks: u64 = 0,
    /// Layers of requests whose places came from the host.
    host_places: u64 = 0,
    /// Drafts of which this rank read half (`drafter.Share`).
    halved: u64 = 0,

    pub fn since(n: Count, was: Count) Count {
        var out: Count = undefined;
        inline for (@typeInfo(Count).@"struct".field_names) |f| @field(out, f) = @field(n, f) - @field(was, f);
        return out;
    }
};
pub var count: Count = .{};

/// Vocabulary products of every width, including drafts. Count only the implementation that accepted the call.
pub const Heads = struct {
    codes: u64 = 0,
    expanded: u64 = 0,
    pack: u64 = 0,
    mlx: u64 = 0,
};
pub var heads: Heads = .{};

/// A pass goes on with `rows`.
pub fn pass(rows: usize) void {
    if (!few(rows)) return;
    count.passes += 1;
    count.rows += rows;
}

/// Adds to `count`, of a pass of `rows` alone.
pub fn ran(comptime what: std.meta.FieldEnum(Count), rows: usize) void {
    if (few(rows)) @field(count, @tagName(what)) += 1;
}

/// A line at a request's end: what ran since the line before. Requests beside each other share theirs.
pub fn tell(slot: u32) void {
    const S = struct {
        var was: Count = .{};
        var previous: Heads = .{};
    };
    const old = S.previous;
    S.previous = heads;
    if (!std.meta.eql(old, heads)) kit.log.debug("[heads] slot={d} codes={d} bf16={d} pack={d} mlx={d}\n", .{ slot, heads.codes - old.codes, heads.expanded - old.expanded, heads.pack - old.pack, heads.mlx - old.mlx });
    const n = count.since(S.was);
    S.was = count;
    if (n.passes > 0) kit.log.debug("[rows] slot={d} passes {d} rows {d} layers {d} routed {d} many {d} handed {d} waited {d} twice {d} nears {d} drafts {d} chained {d}\n", .{ slot, n.passes, n.rows, n.layers, n.routed, n.many, n.handed, n.waited, n.twice, n.nears, n.drafts, n.chained });
}

test "hy41_tp forms: few rows and larger groups have distinct boundaries" {
    for (0..10) |n| {
        try std.testing.expectEqual(n >= 2 and n <= 8, few(n));
        try std.testing.expectEqual(n > 4, large(n));
    }
}
