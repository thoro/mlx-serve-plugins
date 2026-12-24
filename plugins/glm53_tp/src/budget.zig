//! The rows a round of several requests reads: each one's committed token, then the drafts likeliest to stay, as many as
//! give the most tokens a ms. Both ranks hold the same counts, and no clock is read: they choose alike.

const std = @import("std");
const rounds = @import("mlx_serve").spec.rounds;

/// The most requests of a round.
pub const max_requests = 16;
/// The most rows it reads.
pub const max_rows = 64;
/// The most drafts of one request, guessed or copied.
pub const max_drafts = rounds.MAX_DRAFTS;
/// The widest round whose rows each get the words they have alone.
const exact_rows = rounds.MAX_ROWS;
/// Groups of up to this many keep to `exact_rows`.
const exact_requests = 3;
/// The requests whose records are kept: with more of them alive than a round takes, groups draft in turn.
const max_records = 4 * max_requests;

/// A round's time by its rows, in ms, on two M5 Ultra over Thunderbolt. One rank's part is measured, the link's is an
/// estimate. Only the ratios matter.
const Cost = struct {
    fixed: f32,
    row: f32,

    const exact: Cost = .{ .fixed = 15, .row = 4.4 };
    const wide: Cost = .{ .fixed = 91, .row = 1.22 };

    fn of(rows: usize) f32 {
        const c: Cost = if (rows <= exact_rows) exact else wide;
        return c.fixed + c.row * @as(f32, @floatFromInt(rows));
    }
};

/// The drafts one request could verify.
pub const Offer = struct {
    /// The chance that a draft stays, and so do all before it.
    chance: [max_drafts]f32 = undefined,
    n: usize,
    /// How many of them the round reads.
    take: usize = 0,

    /// `each[k]`: the chance of draft k where those before it stayed.
    fn init(each: []const f32) Offer {
        var o: Offer = .{ .n = each.len };
        var all: f32 = 1;
        for (each, o.chance[0..each.len]) |p, *chance| {
            all *= p;
            chance.* = all;
        }
        return o;
    }
};

/// The most rows a round of `requests` reads.
pub fn limit(requests: usize) usize {
    return if (requests <= exact_requests) exact_rows else max_rows;
}

/// Fills every offer's `take`.
pub fn share(offers: []Offer) void {
    var order: [max_rows]u8 = undefined;
    var n: usize = 0;
    var paid: usize = 0;
    var tokens: f32 = @floatFromInt(offers.len);
    var best = tokens / Cost.of(offers.len);
    while (offers.len + n < limit(offers.len)) {
        const i = likeliest(offers) orelse break;
        tokens += offers[i].chance[offers[i].take];
        offers[i].take += 1;
        order[n] = @intCast(i);
        n += 1;
        const rate = tokens / Cost.of(offers.len + n);
        if (rate > best) {
            best = rate;
            paid = n;
        }
    }
    for (order[paid..n]) |i| offers[i].take -= 1;
}

/// The offer with the likeliest next draft; of equal ones the first with the fewest taken.
fn likeliest(offers: []const Offer) ?usize {
    var best: ?usize = null;
    for (offers, 0..) |*o, i| {
        if (o.take == o.n) continue;
        const b = &offers[
            best orelse {
                best = i;
                continue;
            }
        ];
        const a, const c = .{ o.chance[o.take], b.chance[b.take] };
        if (a > c or (a == c and o.take < b.take)) best = i;
    }
    return best;
}

/// What the rounds of one request kept.
pub const Record = struct {
    /// The host's id of the request; null: free.
    request: ?u32 = null,
    /// The turn that asked for it last.
    used: u64 = 0,
    guesses: rounds.Acceptance = .{ .prior = rounds.Acceptance.GREEDY },
    copies: rounds.CopyStats = .{},

    pub const Kind = enum { guess, copy };

    /// `sampled`: this round's guesses are drawn. The host says so only with the rounds that guess.
    pub fn offer(r: *Record, kind: Kind, n: usize, sampled: bool) Offer {
        var each: [max_drafts]f32 = undefined;
        switch (kind) {
            .guess => {
                r.guesses.prior = if (sampled) rounds.Acceptance.SAMPLED else rounds.Acceptance.GREEDY;
                r.guesses.fill(each[0..n]);
            },
            // The host copies only where a long stretch before agrees.
            .copy => @memset(each[0..n], r.copies.probability(rounds.CopyStats.STRONG)),
        }
        return .init(each[0..n]);
    }

    pub fn learn(r: *Record, kind: Kind, read: u32, kept: u32) void {
        switch (kind) {
            // Without a guess the counts fade, so the request guesses again.
            .guess => if (read == 0) r.guesses.idle() else r.guesses.observe(read, kept, kept == read),
            .copy => if (read > 0) r.copies.observe(rounds.CopyStats.STRONG, read, kept),
        }
    }
};

/// The records of the requests that draft together.
pub const Book = struct {
    records: [max_records]Record = @splat(.{}),
    turn: u64 = 0,

    /// `request`'s record; a new one takes a free place, or that of the record asked for the longest ago.
    pub fn of(b: *Book, request: u32) *Record {
        b.turn += 1;
        var oldest = &b.records[0];
        const found = for (&b.records) |*r| {
            if (r.request == request) break r;
            if (r.used < oldest.used) oldest = r;
        } else null;
        const r = found orelse new: {
            oldest.* = .{ .request = request };
            break :new oldest;
        };
        r.used = b.turn;
        return r;
    }

    /// `request` has ended; its id may name another one.
    pub fn release(b: *Book, request: u32) void {
        for (&b.records) |*r| if (r.request == request) {
            r.* = .{};
        };
    }
};

const testing = std.testing;

fn alike(comptime n: usize, each: []const f32) [n]Offer {
    return @splat(.init(each));
}

fn rowsOf(offers: []const Offer) usize {
    var n: usize = offers.len;
    for (offers) |o| n += o.take;
    return n;
}

test "glm53_tp: a full group reads three guesses each where nearly all stay, two where fewer do, none where few do" {
    for ([_]struct { [3]f32, usize }{
        .{ .{ 0.96, 0.96, 0.96 }, 3 },
        .{ .{ 0.72, 0.58, 0.45 }, 2 },
        .{ .{ 0.2, 0.2, 0.2 }, 0 },
    }) |c| {
        var offers = alike(max_requests, &c[0]);
        share(&offers);
        for (offers) |o| try testing.expectEqual(c[1], o.take);
    }
}

test "glm53_tp: a round never reads more than its rows, and up to three requests stay within an exact one" {
    const long: [max_drafts]f32 = @splat(0.99);
    var most = alike(max_requests, &long);
    share(&most);
    try testing.expectEqual(max_rows, rowsOf(&most));
    inline for (.{ 2, 3 }) |n| {
        var few = alike(n, &long);
        share(&few);
        try testing.expectEqual(exact_rows, rowsOf(&few));
        for (few) |o| try testing.expect(o.take >= exact_rows / n - 1);
    }
}

test "glm53_tp: the drafts likeliest to stay are read first, whoever offers them" {
    const copy: [max_drafts]f32 = @splat(0.98);
    var offers = alike(max_requests, &.{ 0.9, 0.5, 0.5 });
    for (offers[0..4]) |*o| o.* = .init(&copy);
    offers[15] = .init(&.{});
    share(&offers);
    try testing.expect(rowsOf(&offers) <= max_rows);
    for (offers[0..4]) |o| try testing.expect(o.take >= 5);
    for (offers[4..15]) |o| try testing.expectEqual(1, o.take);
    try testing.expectEqual(0, offers[15].take);
}

test "glm53_tp: a request's record follows its own rounds, and a new request starts afresh" {
    var b: Book = .{};
    for (0..20) |_| {
        b.of(1).learn(.guess, 3, 0);
        b.of(2).learn(.guess, 3, 3);
        b.of(2).learn(.copy, 4, 0);
    }
    try testing.expect(b.of(1).offer(.guess, 1, false).chance[0] < 0.2);
    try testing.expect(b.of(2).offer(.guess, 3, false).chance[2] > 0.8);
    try testing.expect(b.of(2).offer(.copy, 1, false).chance[0] < 0.4);
    // The first one ends, and its id names another request.
    b.release(1);
    try testing.expectApproxEqAbs(rounds.Acceptance.GREEDY, b.of(1).offer(.guess, 1, false).chance[0], 1e-6);
    try testing.expect(b.of(2).offer(.copy, 1, false).chance[0] < 0.4);
    // One that made no guess for a while tries again.
    const r = b.of(3);
    for (0..20) |_| r.learn(.guess, 1, 0);
    for (0..64) |_| r.learn(.guess, 0, 0);
    try testing.expect(r.offer(.guess, 1, false).chance[0] > 0.6);
}

test "glm53_tp: requests that draft in turn, more than one round takes, each keep their record" {
    var b: Book = .{};
    const alive = 2 * max_requests;
    for (0..20) |_| for (0..alive) |id| b.of(@intCast(id)).learn(.guess, 3, 0);
    for (0..alive) |id| try testing.expect(b.of(@intCast(id)).offer(.guess, 1, false).chance[0] < 0.2);
}

test "glm53_tp: a sampled request's first guesses start from a sampled one's odds, whatever its rounds before read" {
    for ([_]struct { Record.Kind, u32 }{ .{ .copy, 4 }, .{ .guess, 0 } }) |before| {
        var r: Record = .{};
        _ = r.offer(before[0], before[1], false);
        r.learn(before[0], before[1], before[1]);
        try testing.expectApproxEqAbs(rounds.Acceptance.SAMPLED, r.offer(.guess, 1, true).chance[0], 1e-6);
    }
}
