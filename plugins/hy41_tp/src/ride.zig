//! A writers' round inside a prompt pass. The pass's two halves and the round share only the expert launches (`read_once.zig`);
//! each keeps its own attention, caches, streams and sums. The round's rows then go through the prompt's sorted kernels: rounding only.
//! Both ranks decide alike: by the host's count of writers, the pass's rows and the trial's mask.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const log = kit.log;

pub const available = @hasField(abi.ModelTable, "forward_company");

/// Tests of the trunk still run against a kit without the hook.
pub const Company = if (@hasDecl(abi, "Company")) abi.Company else extern struct {
    ctx: ?*anyopaque = null,
    decoding: u32 = 0,
    round: *const fn (ctx: ?*anyopaque) callconv(.c) abi.Verdict,
};

/// The trial's lever `ride_rounds`. Off, a pass with an offer runs today's calls.
pub var on = false;
/// Both ranks listen to the trial's control prompts, so both have the lever at the same mask. One Mac alone: true.
pub var agreed = false;
/// The fewest writers whose round is worth a later first word of the prompt: a round of up to 8 rows shares no layer (`trunk.zig`), so
/// both ranks decline its offer before the host begins it. Changed by tests alone.
pub var least_writers: u32 = 9;
/// The trial's lever `ride_short`, apart from `on`: a pass too narrow for halves is cut in two all the same where a round rides in it. A cut
/// costs a narrow pass a second reading of its experts; with a round all three parts read them once.
pub var short = false;
/// The fewest rows of such a pass: each half has a tile of the experts. Changed by tests alone.
pub var short_rows: c_int = 129;
/// Those passes.
pub var shorts: u32 = 0;
/// The rounds that rode, and the layers they shared.
pub var ran: [2]u32 = .{ 0, 0 };
/// Layers a round's forward ran a pass's with so far, and those of them whose experts all three read in one launch: a round's line says
/// how many were its own (`trial.zig`). Where a kernel declines, a layer is hosted and not joined.
pub var shared: u32 = 0;
pub var joined: u32 = 0;
/// Rounds that a pass hosted and that shared no layer with it: the prompt waited a round for nothing.
pub var idle: u32 = 0;
/// Passes under way that took an offer: the trial's mask holds until the last of them is over.
pub var holding: u32 = 0;

/// A rank's own, for the forward that the host made an offer with and those that run inside it.
pub const State = struct {
    /// The offer, until a pass takes it.
    offered: ?*const Company = null,
    /// The pass whose layers a round's forward runs with its own (`trunk.zig`).
    hosting: ?*anyopaque = null,
    took: bool = false,

    /// Whether `take` gives the offer. `narrow`: the pass has too few rows to be cut in halves without a round.
    pub fn wants(s: *const State, narrow: bool) bool {
        const c = s.offered orelse return false;
        return (if (narrow) short else on) and agreed and c.decoding >= least_writers;
    }

    /// The offer, where a round is to ride in this pass: at most once.
    pub fn take(s: *State, narrow: bool) ?*const Company {
        if (!s.wants(narrow)) return null;
        const c = s.offered.?;
        s.offered = null;
        s.took = true;
        holding += 1;
        return c;
    }
};

/// A round of `rows` rows shared the experts of `rode` layers with a pass.
pub fn note(rows: usize, rode: usize) void {
    if (rode == 0) {
        idle +%= 1;
        return;
    }
    if (ran[0] == 0) log.info("[hy41-ride-rounds] a round of {d} rows runs in a prompt's pass through {d} layers, {d} with one expert read so far\n", .{ rows, rode, joined });
    ran[0] +|= 1;
    ran[1] +|= @intCast(rode);
}

/// A pass of `rows` rows was cut for its round alone.
pub fn noteShort(rows: c_int) void {
    if (shorts == 0) log.info("[hy41-ride-rounds] a pass of {d} rows was cut in two for the round that rides in it\n", .{rows});
    shorts +|= 1;
}

test "hy41_tp ride: an offer is taken once, with the lever on and enough writers" {
    const none = struct {
        fn round(_: ?*anyopaque) callconv(.c) abi.Verdict {
            return .ok;
        }
    };
    defer on = false;
    defer agreed = false;
    agreed = true;
    var c: Company = .{ .decoding = 9, .ctx = null, .round = &none.round };
    var s: State = .{};
    try std.testing.expect(s.take(false) == null);
    s.offered = &c;
    try std.testing.expect(s.take(false) == null);
    on = true;
    c.decoding = 8;
    try std.testing.expect(s.take(false) == null);
    c.decoding = 9;
    agreed = false;
    try std.testing.expect(s.take(false) == null);
    agreed = true;
    defer holding = 0;
    // A narrow pass asks its own lever, and that one no other pass.
    try std.testing.expect(s.take(true) == null);
    defer short = false;
    short = true;
    on = false;
    try std.testing.expect(!s.wants(false) and s.wants(true));
    on = true;
    short = false;
    try std.testing.expect(s.take(false) == &c);
    try std.testing.expect(s.took and holding == 1);
    try std.testing.expect(s.take(false) == null);
    try std.testing.expectEqual(1, holding);
}
