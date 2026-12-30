//! What a pass does otherwise than the plainest way, each a form of its own. All are on; `NAME=0` in the server's environment switches one off. Both
//! ranks run what both have on: some change the order of the link's calls or a call's size, and the ranks must round alike.

const std = @import("std");
const kit = @import("mlx_serve");

pub const Form = enum(u5) {
    /// Passes of 2 to 8 rows, a draft round of one request or a step of as many: the router, the pick and the weights of all rows in one launch, from
    /// the router's BF16 numbers (`fast.experts.routeRows`).
    route = 2,
    /// The same passes: the GPU gets the first layer and every fourth behind it, not each.
    fourth = 4,
    /// Passes of 2 to 8 rows and the drafter's blocks: 8-bit products by a vector kernel that gives each row the words it has alone
    /// (`fast.Packed.many`). Another rounding than without it: there MLX has a kernel of its own for 2 to 5 rows, and from 6 on the matrix unit has another.
    many = 5,
    /// A lone block's drafts are picked one after the other in four launches and the confidence's few each (`fast.small.Chain`), not in some twenty.
    chain = 6,
    /// The experts of 5 rows of one request on the vector units, as those of 2 to 4, not in tiles. Another rounding than without it: the one 2 to 4 have.
    near = 7,
    /// Passes of 2 to 8 rows on a pair: the launch that reads a sum of all rows waits for the link itself (`fast.waits`), as one row's does.
    inside = 9,
    /// The same passes: the streams' launch makes the new streams a second time in place of reading them back (`hc_row_one.metal`), as one row's does.
    again = 10,
    /// A draft round's start and layer 0 go to the GPU behind its drafts, before the host reads them (`gap.zig`).
    start = 11,
    /// The next round's drafts go to the GPU behind the trunk's picks, before the host reads those (`gap.zig`).
    behind = 12,
    /// Small batches of sampled drafts. Bit 13 is the drawn-round protocol.
    draw_fused = 14,
    /// Trial: a group never goes without the drafter.
    never_rest = 15,
    /// Trial: a group's rounds are priced as today's kernels run them (`rounds.group_ms`).
    round_prices = 16,
    /// Trial: a group's drafts count as often as such have stayed (`chances.zig`), not as the drafter says.
    true_chances = 17,
    /// The streams' mix with its first loop unrolled and its columns in pairs (`fast/hc.zig`).
    mix_unroll = 21,
    /// From 17 users on a layer's attention is two calls: each stage of both side by side (`fast.attn.attendTogether`).
    two_parts = 18,
    /// Rounds of several users from 28 rows on: a row's keys in fewer splits, read by four simdgroups (`fast.attn.fewer`). Another rounding.
    few_splits = 19,
    /// Rounds of several users: `attn_out` and `kv_row` with a shorter dependent path, the same words (`fast/attn.zig`).
    short_path = 20,
    /// Trial: the router of 33 to 384 rows from its BF16 numbers on the matrix units (`fast.router_wide`). Another rounding.
    wide_router = 22,
    /// Rounds of 5 to 32 users with a temperature: the next drafts are drawn at a round's end, not when the server calls again (`Rounds.drawAhead`).
    drafter_behind = 26,
    /// Trial: gather probability summaries in a separate diagnostic block.
    prefix_score = 29,

    pub fn variable(f: Form) [:0]const u8 {
        return switch (f) {
            .route => "HY41TP_ROWS_ROUTER",
            .fourth => "HY41TP_ROWS_HANDOVER",
            .many => "HY41TP_ROWS_PRODUCTS",
            .chain => "HY41TP_DRAFT_PICKS",
            .near => "HY41TP_ROWS_EXPERTS",
            .inside => "HY41TP_ROWS_WAIT",
            .again => "HY41TP_ROWS_TWICE",
            .start => "HY41TP_ROUND_START",
            .behind => "HY41TP_DRAFT_BEHIND",
            .draw_fused => "HY41TP_DRAW_FUSED",
            .never_rest => "HY41TP_NEVER_REST",
            .round_prices => "HY41TP_ROUND_PRICES",
            .true_chances => "HY41TP_TRUE_CHANCES",
            .mix_unroll => "HY41TP_MIX_UNROLL",
            .two_parts => "HY41TP_TWO_PARTS",
            .few_splits => "HY41TP_FEW_SPLITS",
            .short_path => "HY41TP_SHORT_PATH",
            .wide_router => "HY41TP_WIDE_ROUTER",
            .drafter_behind => "HY41TP_DRAFTER_BEHIND",
            .prefix_score => "HY41TP_PREFIX_SCORE",
        };
    }
};

pub const Mask = u32;

/// From this bit on: the levers of the team's trial, which a client switches between the rounds (`trial.zig`). The ranks exchange an i32.
pub const first_lever = 15;
/// Both ranks listen to such a client.
pub const listens: Mask = 1 << 30;

pub fn mask(comptime forms: []const Form) Mask {
    comptime var out: Mask = 0;
    inline for (forms) |f| out |= 1 << @backingInt(f);
    return out;
}

/// `HY41TP_DRAWN`: drafts of requests with a temperature are drawn. Not in `every`: it changes who settles a round, no pass.
pub const drawn: Mask = 1 << 13;
/// All but the levers of the trial.
pub const every: Mask = mask(std.enums.values(Form)) & (1 << first_lever) - 1;
/// Forms that can change rounding, including the draw's reduction tree.
pub const rounding: Mask = mask(&.{ .many, .near, .draw_fused });

var active: Mask = every;
var agreed = false;

pub fn draws() bool {
    return agreed and active & drawn != 0;
}

pub fn on(f: Form) bool {
    return active >> @backingInt(f) & 1 != 0;
}

/// For tests: these alone. The next load sets them anew.
pub fn set(to: Mask) void {
    active = to;
    agreed = true;
}

/// `text` is a variable's value: unset or `1` is on, anything else off.
fn parse(text: ?[]const u8) bool {
    return if (text) |x| std.mem.eql(u8, x, "1") else true;
}

/// This rank's forms as the environment has them.
pub fn wanted() Mask {
    var out: Mask = 0;
    for (std.enums.values(Form)) |f| {
        const v = if (std.c.getenv(f.variable())) |v| std.mem.span(v) else null;
        // A lever of the trial is off unless it is asked for.
        if (parse(v) and (v != null or @backingInt(f) < first_lever)) out |= @as(Mask, 1) << @backingInt(f);
    }
    if (parse(if (std.c.getenv("HY41TP_DRAWN")) |v| std.mem.span(v) else null)) out |= drawn;
    if (std.c.getenv("MLXTP_TRIAL")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
        out |= listens;
    };
    return out;
}

/// A load begins with this rank's own.
pub fn load() void {
    agreed = false;
    tellings = 0;
    active = wanted();
    for (std.enums.values(Form)) |f| if (!on(f) and @backingInt(f) < first_lever) kit.log.info("hy41_tp: {s} switches it off\n", .{f.variable()});
    if (active & drawn == 0) kit.log.info("hy41_tp: HY41TP_DRAWN switches it off\n", .{});
}

/// The levers that change the rule of a group's drafts, as a number: each keeps its own record of what drafts bring.
pub fn rule() u3 {
    return @truncate(active >> first_lever);
}

pub fn own() Mask {
    return active;
}

/// It goes on with what the other ranks have on too.
pub fn agree(others: Mask) void {
    for (std.enums.values(Form)) |f| {
        if (on(f) and others >> @backingInt(f) & 1 == 0) kit.log.warn("hy41_tp: {s} switches it off on the other Mac, so on both\n", .{f.variable()});
    }
    if (active & drawn != 0 and others & drawn == 0) kit.log.warn("hy41_tp: HY41TP_DRAWN switches it off on the other Mac, so on both\n", .{});
    active &= others;
    agreed = true;
}

pub const most_rows = 8;

pub fn few(rows: usize) bool {
    return rows > 1 and rows <= most_rows;
}

/// Whether a pass of `rows` takes `f`, one of the forms for a few rows. One row alone has them in its own launches; more rows never do.
pub fn takes(f: Form, rows: usize) bool {
    return few(rows) and on(f);
}

/// Says once a load whether what lever `f` asks for runs: a trial must show that.
pub fn told(comptime f: Form, serves: bool) void {
    if (tellings >> @backingInt(f) & 1 != 0) return;
    tellings |= @as(Mask, 1) << @backingInt(f);
    kit.log.info("[trial] {t} {s}\n", .{ f, if (serves) "serves" else "DECLINES" });
}
var tellings: Mask = 0;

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

    pub fn since(n: Count, was: Count) Count {
        var out: Count = undefined;
        inline for (@typeInfo(Count).@"struct".field_names) |f| @field(out, f) = @field(n, f) - @field(was, f);
        return out;
    }
};
pub var count: Count = .{};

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
    };
    const n = count.since(S.was);
    S.was = count;
    if (n.passes > 0) kit.log.debug("[rows] slot={d} passes {d} rows {d} layers {d} routed {d} many {d} handed {d} waited {d} twice {d} nears {d} drafts {d} chained {d}\n", .{ slot, n.passes, n.rows, n.layers, n.routed, n.many, n.handed, n.waited, n.twice, n.nears, n.drafts, n.chained });
}

test "hy41_tp forms: only 2 to 8 rows ask" {
    defer set(every);
    set(mask(&.{.route}));
    for ([_]struct { usize, bool }{ .{ 0, false }, .{ 1, false }, .{ 2, true }, .{ 8, true }, .{ 9, false } }) |x| {
        try std.testing.expectEqual(x[1], takes(.route, x[0]));
        try std.testing.expect(!takes(.fourth, x[0]));
    }
}

test "hy41_tp forms: each has a variable of its own and is on unless that is set to anything but 1" {
    const t = std.testing;
    for (std.enums.values(Form), 0..) |f, i| for (std.enums.values(Form)[0..i]) |other| try t.expect(!std.mem.eql(u8, f.variable(), other.variable()));
    for ([_]?[]const u8{ null, "1" }) |x| try t.expect(parse(x));
    for ([_][]const u8{ "0", "", "2", "on" }) |x| try t.expect(!parse(x));
    // Nothing set: every pass, and drawn drafts.
    try t.expectEqual(every | drawn, wanted());
}

test "hy41_tp forms: two ranks run what both have on" {
    defer set(every);
    set(every);
    agree(every & ~mask(&.{.draw_fused}));
    try std.testing.expect(!on(.draw_fused));
    set(every & ~mask(&.{.draw_fused}));
    agree(every);
    try std.testing.expect(!on(.draw_fused));
    set(every);
    agree(every & ~mask(&.{.start}));
    try std.testing.expect(!on(.start) and on(.behind));
    set(every & ~mask(&.{.behind}));
    agree(every);
    try std.testing.expect(on(.start) and !on(.behind));
}
