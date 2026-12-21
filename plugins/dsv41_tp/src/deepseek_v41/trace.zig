//! Rank zero samples every other plain step, solo verify and group round independently.
//! A sampled round waits at stage boundaries on both sides of the draft/verify split.
//! The waits slow it down. Never feed these measurements back into token decisions.
const std = @import("std");

pub const Kind = enum { plain, group_verify, group_draft, verify };
pub const Stage = enum { between, setup, head, span_in, in_proj, wq_b, state_graph, win, compress, index, attn, wo_a, attn_out, attn_sum, ffn_pre, experts, moe_sum, hc_expand, draft_staging, cut_overhead, accept, commit };

pub fn wanted(value: ?[]const u8) bool {
    const v = value orelse return false;
    return v.len > 0 and !std.mem.eql(u8, v, "0");
}

/// Microseconds on a clock that only goes forward.
pub fn now() i64 {
    return @intCast(@divTrunc(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).toNanoseconds(), 1000));
}

pub inline fn startCut(timer: ?*Timer) i64 {
    return if (timer != null) now() else 0;
}

pub inline fn endCut(timer: ?*Timer, start: i64) void {
    if (timer) |t| t.cut(start, now());
}

pub const Timer = struct {
    us: std.EnumArray(Stage, i64) = .initFill(0),
    t: i64 = 0,

    pub fn lap(p: *Timer, stage: Stage, at: i64) void {
        p.us.getPtr(stage).* += at - p.t;
        p.t = at;
    }

    /// Take the host work of cutting and joining launches out of the surrounding
    /// stage. Never wait here or charge the kernel itself to this bucket.
    pub fn cut(p: *Timer, start: i64, end: i64) void {
        p.us.getPtr(.cut_overhead).* += end - start;
        p.t += end - start;
    }

    fn total(p: *const Timer) i64 {
        var sum = -p.us.get(.between);
        for (p.us.values) |v| sum += v;
        return sum;
    }

    /// Keep the plain prefix for the window's step_split reader. It treats every
    /// numeric key after total as milliseconds, so put round counts before total.
    fn write(p: *const Timer, w: *std.Io.Writer, kind: Kind, states: usize, rows: usize, calls: u32, round: ?*const Round) !void {
        try w.print("[dsv41-dprof] states={d} rows={d} calls={d}", .{ states, rows, calls });
        if (round) |r| try w.print(" round={d} staged={d} block={d} stage_rows={d} accepted={d}", .{ r.id, r.staged, r.block, r.staged * r.block, r.accepted });
        try w.print(" total={d:.2} kind={t}", .{ ms(p.total(), calls), kind });
        for (std.enums.values(Stage)) |s| {
            const show = switch (s) {
                .draft_staging, .accept, .commit => kind == .verify or kind == .group_verify,
                .cut_overhead => kind != .plain,
                else => false,
            };
            if (show or p.us.get(s) != 0) try w.print(" {t}={d:.2}", .{ s, ms(p.us.get(s), calls) });
        }
    }
};

/// One open verify per model. Keep the two timers separate until finish, when
/// both the actual row count after capping and the accepted count are known.
/// Starting a replacement round drops the abandoned sample in its entirety.
pub const Round = struct {
    id: u64,
    states: usize,
    rows: usize = 0,
    staged: usize = 0,
    block: usize = 0,
    accepted: usize = 0,
    draft: Timer = .{},
    verify: Timer,
    waits: bool,

    pub fn beginDraft(r: *Round, staged: usize, block: usize, at: i64) ?*Timer {
        r.staged = staged;
        r.block = block;
        r.verify.lap(.draft_staging, at);
        r.draft.t = at;
        return if (r.waits and r.states > 1 and staged > 0) &r.draft else null;
    }

    pub fn endDraft(r: *Round, at: i64) void {
        if (r.states > 1 and r.staged > 0) {
            r.draft.lap(.head, at);
            r.verify.t = at; // draft has a separate line
        }
        // Solo drafts stay in draft_staging on the solo verify line.
    }

    pub fn timer(r: *Round) ?*Timer {
        return if (r.waits) &r.verify else null;
    }

    pub fn line(r: *const Round, buf: []u8, kind: Kind) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        const t = if (kind == .group_draft) &r.draft else &r.verify;
        t.write(&w, kind, r.states, r.rows, 1, r) catch unreachable;
        return w.buffered();
    }
};

/// A linear fit at exactly 16 slots, using only rounds without stage waits.
/// Like B3, price verification through the host's decision, before commit.
/// No seeds or estimates from other widths. A fixed depth cannot identify a slope.
const Costs = struct {
    n: u32 = 0,
    x: f64 = 0,
    y: f64 = 0,
    xx: f64 = 0,
    xy: f64 = 0,
    draft_us: i64 = 0,
    drafts: u32 = 0,
    slots: usize = 0,
    rows: usize = 0,
    kept: usize = 0,
    staged: usize = 0,
    held: usize = 0,
    free_kept: usize = 0,
    free_us: i64 = 0,

    const interval = 64;

    fn add(c: *Costs, r: *const Round) void {
        c.slots += r.states;
        c.rows += r.rows;
        c.kept += r.states + r.accepted;
        c.staged += r.staged;
        if (r.staged == 0 and r.rows == r.states) c.held += 1;
        if (r.waits) return;
        c.free_kept += r.states + r.accepted;
        c.free_us += r.draft.total() + r.verify.total();
        if (r.states != 16) return;
        if (r.staged == 16) {
            c.draft_us += r.draft.total();
            c.drafts += 1;
        }
        const x: f64 = @floatFromInt(r.rows - r.states);
        const y = ms(r.verify.total() - r.verify.us.get(.draft_staging) - r.verify.us.get(.commit), 1);
        c.n += 1;
        c.x += x;
        c.y += y;
        c.xx += x * x;
        c.xy += x * y;
    }

    fn line(c: *Costs, buf: []u8, block: usize) []const u8 {
        defer c.* = .{};
        var w: std.Io.Writer = .fixed(buf);
        w.writeAll("[dspark-group] measured costs: ") catch unreachable;
        const n: f64 = @floatFromInt(c.n);
        const denom = n * c.xx - c.x * c.x;
        if (denom > 0) {
            const slope = (n * c.xy - c.x * c.y) / denom;
            const plain = (c.y - slope * c.x) / n;
            w.print("plain {d:.1} ms at 16 slots, draft rows add {d:.2} ms a row", .{ plain, slope }) catch unreachable;
        } else {
            w.writeAll("need two row counts at 16 slots to fit plain and draft rows") catch unreachable;
        }
        if (c.drafts > 0) w.print(", draft {d:.1} ms at 16 staged (block {d})", .{ ms(c.draft_us, c.drafts), block }) catch unreachable;
        // Match the window's B3 COSTS reader. Rate covers the plugin round,
        // including host acceptance, on just the half without stage waits.
        const rate = @as(f64, @floatFromInt(c.free_kept)) * 1e6 / @as(f64, @floatFromInt(@max(1, c.free_us)));
        w.print(" ({d} verifies at 16 slots without waits); last {d} rounds a round: {d:.1} slots, {d:.1} rows, {d:.1} kept, {d:.1} staged, {d} held plain by the group; {d:.0} tok/s", .{
            c.n, interval, mean(c.slots), mean(c.rows), mean(c.kept), mean(c.staged), c.held, rate,
        }) catch unreachable;
        return w.buffered();
    }

    fn mean(sum: usize) f64 {
        return @as(f64, @floatFromInt(sum)) / interval;
    }
};

pub const Trace = struct {
    plain: Timer = .{},
    /// Plain steps of one width, those with waits, and the others' host time.
    rows: usize = 0,
    steps: u32 = 0,
    waited: u32 = 0,
    host: i64 = 0,
    t_end: ?i64 = null,
    round: Round = undefined,
    groups: u64 = 0,
    solos: u64 = 0,
    costs: Costs = .{},

    pub fn beginRound(p: *Trace, states: usize, at: i64) void {
        p.t_end = null;
        const id = 1 + if (states > 1) p.groups else p.solos;
        p.round = .{ .id = id, .states = states, .waits = id % 2 == 1, .verify = .{ .t = at } };
    }

    pub fn endRound(p: *Trace, accepted: usize, at: i64) void {
        const r = &p.round;
        r.verify.lap(.commit, at);
        r.accepted = accepted;
        if (r.states > 1) {
            p.groups += 1;
            p.costs.add(r);
        } else p.solos += 1;
    }

    pub fn costLine(p: *Trace, buf: []u8) ?[]const u8 {
        if (p.round.states <= 1 or p.groups % Costs.interval != 0) return null;
        return p.costs.line(buf, p.round.block);
    }

    pub fn begin(p: *Trace, rows: usize, at: i64) ?*Timer {
        // The host between two plain steps: sampling and the scheduler. A second's gap is idle.
        if (p.t_end) |e| if (at - e < 1_000_000) {
            p.plain.us.getPtr(.between).* += at - e;
        };
        p.rows = rows;
        p.plain.t = at;
        return if (p.steps % 2 == 0) &p.plain else null;
    }

    pub fn end(p: *Trace, at: i64) void {
        const waited = p.steps % 2 == 0;
        p.steps += 1;
        p.t_end = if (waited) at else null;
        if (waited) {
            // Include the state updates and cleanup after the last head wait.
            p.plain.lap(.cut_overhead, at);
            p.waited += 1;
        } else p.host += at - p.plain.t;
    }

    pub fn due(p: *const Trace, next: usize) bool {
        return p.steps == 32 or (p.waited > 0 and next != p.rows);
    }

    /// Only plain steps are averaged. Flush on width changes, before a verify and on unload.
    pub fn line(p: *Trace, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        p.plain.write(&w, .plain, p.rows, p.rows, p.waited, null) catch unreachable;
        const free = p.steps - p.waited;
        if (free > 0) w.print(" host:{d:.2} (of {d} steps without waits)", .{ ms(p.host, free), free }) catch unreachable;
        p.plain = .{};
        p.steps = 0;
        p.waited = 0;
        p.host = 0;
        return w.buffered();
    }
};

fn ms(us: i64, n: u32) f64 {
    return @as(f64, @floatFromInt(us)) / 1000 / @as(f64, @floatFromInt(n));
}

test "dsv41_tp trace: off unless the variable says so; 32 plain steps make one line" {
    const t = std.testing;
    try t.expect(!wanted(null) and !wanted("") and !wanted("0") and wanted("1"));
    var p: Trace = .{};
    var buf: [1024]u8 = undefined;
    var at: i64 = 5;
    for (0..32) |k| {
        try t.expect(!p.due(16));
        const timer = p.begin(16, at);
        try t.expectEqual(k % 2 == 0, timer != null);
        for ([_]Stage{ .setup, .attn, .attn, .head }) |s| {
            at += 1000;
            if (timer) |tr| tr.lap(s, at);
        }
        p.end(at);
        at += 500;
    }
    try t.expect(p.due(16));
    try t.expectEqualStrings("[dsv41-dprof] states=16 rows=16 calls=16 total=4.00 kind=plain between=0.50 setup=1.00 head=1.00 attn=2.00 host:4.00 (of 16 steps without waits)", p.line(&buf));
    const timer = p.begin(15, at + 2_000_000).?;
    timer.lap(.head, at + 2_004_000);
    p.end(at + 2_004_250);
    try t.expect(!p.due(15) and p.due(14));
    try t.expectEqualStrings("[dsv41-dprof] states=15 rows=15 calls=1 total=4.25 kind=plain head=4.00 cut_overhead=0.25", p.line(&buf));
}

test "dsv41_tp trace: draft and verify partition a mixed round through acceptance and commit" {
    const t = std.testing;
    var p: Trace = .{};
    var buf: [1024]u8 = undefined;
    p.beginRound(3, 0);
    const r = &p.round;
    const draft = r.beginDraft(2, 3, 500).?;
    draft.lap(.attn, 1500);
    draft.lap(.wo_a, 2000);
    draft.lap(.attn_out, 2250);
    draft.lap(.experts, 3500);
    r.endDraft(4500);
    r.verify.lap(.draft_staging, 5000);
    r.rows = 10;
    r.verify.lap(.cut_overhead, 5500);
    const verify = r.timer().?;
    verify.lap(.attn, 7500);
    verify.cut(8000, 8500);
    verify.lap(.wo_a, 9000);
    verify.lap(.attn_out, 9500);
    verify.lap(.experts, 11000);
    verify.lap(.head, 13000);
    verify.lap(.cut_overhead, 13500);
    verify.lap(.accept, 14500);
    p.endRound(3, 15500);
    try t.expectEqual(15500, r.draft.total() + r.verify.total());
    try t.expectEqualStrings("[dsv41-dprof] states=3 rows=10 calls=1 round=1 staged=2 block=3 stage_rows=6 accepted=3 total=4.00 kind=group_draft head=1.00 attn=1.00 wo_a=0.50 attn_out=0.25 experts=1.25 cut_overhead=0.00", r.line(&buf, .group_draft));
    try t.expectEqualStrings("[dsv41-dprof] states=3 rows=10 calls=1 round=1 staged=2 block=3 stage_rows=6 accepted=3 total=11.50 kind=group_verify head=2.00 attn=2.00 wo_a=1.00 attn_out=0.50 experts=1.50 draft_staging=1.00 cut_overhead=1.50 accept=1.00 commit=1.00", r.line(&buf, .group_verify));

    p.beginRound(16, 20000);
    try t.expect(r.beginDraft(16, 3, 21000) == null and r.timer() == null);
    // Replace that group without finishing. Solo drafting belongs to its verify.
    p.beginRound(1, 30000);
    try t.expect(r.beginDraft(1, 3, 31000) == null);
    r.endDraft(32000);
    r.rows = 2;
    r.verify.lap(.draft_staging, 33000);
    r.verify.lap(.head, 34000);
    p.endRound(0, 34000);
    try t.expectEqualStrings("[dsv41-dprof] states=1 rows=2 calls=1 round=1 staged=1 block=3 stage_rows=3 accepted=0 total=4.00 kind=verify head=1.00 draft_staging=3.00 cut_overhead=0.00 accept=0.00 commit=0.00", r.line(&buf, .verify));
    try t.expectEqual(1, p.groups);
}

test "dsv41_tp trace: fit only unimpeded verifies at 16 slots, reset every 64 completed groups" {
    const t = std.testing;
    var p: Trace = .{};
    var buf: [1024]u8 = undefined;
    for (0..128) |i| {
        const slots: usize = if (i % 8 == 3) 8 else 16;
        const extra: usize = if (i < 64 and i % 4 == 1) 32 else 16;
        p.beginRound(slots, 0);
        const r = &p.round;
        _ = r.beginDraft(slots, 5, 1000);
        r.endDraft(9000);
        r.rows = slots + extra;
        r.verify.lap(.draft_staging, 10000);
        const elapsed: i64 = if (r.waits or slots != 16) 999000 else 45500 + 1100 * @as(i64, @intCast(extra));
        r.verify.lap(.wo_a, 10000 + elapsed - 1000);
        r.verify.lap(.cut_overhead, 10000 + elapsed - 500);
        r.verify.lap(.accept, 10000 + elapsed);
        p.endRound(8, 20000 + elapsed);
        const line = p.costLine(&buf);
        if (i == 63) {
            try t.expectEqualStrings("[dspark-group] measured costs: plain 45.5 ms at 16 slots, draft rows add 1.10 ms a row, draft 8.0 ms at 16 staged (block 5) (24 verifies at 16 slots without waits); last 64 rounds a round: 15.0 slots, 35.0 rows, 23.0 kept, 15.0 staged, 0 held plain by the group; 68 tok/s", line.?);
        } else if (i == 127) {
            try t.expect(std.mem.containsAtLeast(u8, line.?, 1, "need two row counts"));
        } else try t.expect(line == null);
    }
}
