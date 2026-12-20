//! `DSV41TP_PROFILE`: where a batched decode step's time goes, on rank 0, in the server's own `[dsv41-dprof]` line
//! (`DecodeProf`, deepseek_v41.zig at 60ae12c3). Every second step waits for the GPU at each stage's end (`batch.Step.lap`),
//! so its stages are shares of a slower step. The others run as ever, timed only for the host's part. MLX-free.

const std = @import("std");

pub const Stage = enum { between, setup, head, span_in, in_proj, wq_b, state_graph, win, compress, index, attn, attn_out, attn_sum, ffn_pre, experts, moe_sum, hc_expand };

pub fn wanted(value: ?[]const u8) bool {
    const v = value orelse return false;
    return v.len > 0 and !std.mem.eql(u8, v, "0");
}

/// Microseconds on a clock that only goes forward.
pub fn now() i64 {
    return @intCast(@divTrunc(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).toNanoseconds(), 1000));
}

pub const Trace = struct {
    us: std.EnumArray(Stage, i64) = .initFill(0),
    /// The requests of the steps being summed, the steps so far, how many of them waited, and the others' host time.
    rows: usize = 0,
    steps: u32 = 0,
    waited: u32 = 0,
    host: i64 = 0,
    /// The step's start or its last stage's end, and the last step's end where that one waited.
    t: i64 = 0,
    t_end: ?i64 = null,
    waits: bool = false,

    /// A step over `rows` requests starts (`due(rows)` asked first): true where it is to wait at its stages.
    pub fn begin(p: *Trace, rows: usize, at: i64) bool {
        // The host between two steps: sampling and the scheduler. A second's gap is idle.
        if (p.t_end) |e| if (at - e < 1_000_000) {
            p.us.getPtr(.between).* += at - e;
        };
        p.rows = rows;
        p.t = at;
        p.waits = p.steps % 2 == 0;
        return p.waits;
    }

    pub fn lap(p: *Trace, stage: Stage, at: i64) void {
        p.us.getPtr(stage).* += at - p.t;
        p.t = at;
    }

    pub fn end(p: *Trace, at: i64) void {
        p.steps += 1;
        p.t_end = if (p.waits) at else null;
        if (p.waits) p.waited += 1 else p.host += at - p.t;
    }

    /// Whether the sums are to be logged before a step over `next` requests: 32 steps, or fewer of another width.
    pub fn due(p: *const Trace, next: usize) bool {
        return p.steps == 32 or (p.waited > 0 and next != p.rows);
    }

    /// The sums as one line, ms a step, and a fresh start. `total` is every stage but `between`. The host's part has no `=`: a
    /// reader that adds up the stages must not take it for one.
    pub fn line(p: *Trace, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        var total = -p.us.get(.between);
        for (p.us.values) |v| total += v;
        w.print("[dsv41-dprof] states={d} rows={d} calls={d} total={d:.2}", .{ p.rows, p.rows, p.waited, ms(total, p.waited) }) catch {};
        for (std.enums.values(Stage)) |s| if (p.us.get(s) != 0) w.print(" {t}={d:.2}", .{ s, ms(p.us.get(s), p.waited) }) catch {};
        const free = p.steps - p.waited;
        if (free > 0) w.print(" host:{d:.2} (of {d} steps without waits)", .{ ms(p.host, free), free }) catch {};
        p.* = .{ .t_end = p.t_end };
        return w.buffered();
    }
};

fn ms(us: i64, n: u32) f64 {
    return @as(f64, @floatFromInt(us)) / 1000 / @as(f64, @floatFromInt(@max(n, 1)));
}

test "dsv41_tp trace: off unless the variable says so; 32 steps make one line of the server's form" {
    const t = std.testing;
    try t.expect(!wanted(null) and !wanted("") and !wanted("0") and wanted("1"));
    var p: Trace = .{};
    var buf: [512]u8 = undefined;
    var at: i64 = 5;
    for (0..32) |k| {
        try t.expect(!p.due(16));
        try t.expectEqual(k % 2 == 0, p.begin(16, at));
        for ([_]Stage{ .setup, .attn, .attn, .head }) |s| {
            at += 1000;
            if (p.waits) p.lap(s, at);
        }
        p.end(at);
        at += 500;
    }
    try t.expectEqualStrings("[dsv41-dprof] states=16 rows=16 calls=16 total=4.00 between=0.50 setup=1.00 head=1.00 attn=2.00 host:4.00 (of 16 steps without waits)", p.line(&buf));
    _ = p.begin(15, at + 2_000_000);
    p.lap(.head, at + 2_004_000);
    p.end(at + 2_004_000);
    try t.expect(!p.due(15) and p.due(14));
    try t.expectEqualStrings("[dsv41-dprof] states=15 rows=15 calls=1 total=4.00 head=4.00", p.line(&buf));
}
