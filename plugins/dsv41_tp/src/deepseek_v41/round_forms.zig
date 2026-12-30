//! Both ranks compare the requested forms before either may give up a local copy of weights.

const std = @import("std");
const trial = @import("trial.zig");

pub const Form = enum(u4) {
    nib = 1,
    one_merge = 2,
    mix_wait = 3,
    rope_in = 4,
    compress_once = 5,
    keep4 = 6,
    heads_blocks = 7,
    low_steps = 8,
    step0 = 9,
    pack_latent = 10,
    pool_pages = 11,
    draft_out = 12,
    draft_layers = 13,
    eight_parts = 14,
    heads_codes = 15,
};

pub fn bit(form: Form) u16 {
    return @as(u16, 1) << @backingInt(form);
}

const valid: u16 = blk: {
    var mask: u16 = 0;
    for (std.enums.values(Form)) |f| mask |= bit(f);
    break :blk mask;
};
/// Released forms. Test-only switches require an explicit request.
pub const all: u16 = valid & ~(bit(.pack_latent) | bit(.pool_pages) | bit(.draft_out) | bit(.draft_layers) | bit(.eight_parts) | bit(.heads_codes));
pub const unknown = std.math.maxInt(u16);

fn parse(value: ?[]const u8) u16 {
    const mask = std.fmt.parseInt(u16, value orelse return all, 0) catch return unknown;
    return if (mask & ~valid == 0) mask else unknown;
}

/// The host can bill a pack before loading it. Only the original request crosses the link.
pub const Plan = struct {
    requested: u16,
    allowed: u16,

    pub fn read() Plan {
        const mask = parse(if (std.c.getenv("DSV41TP_ROUND_FORMS")) |v| std.mem.span(v) else null);
        return .{ .requested = mask, .allowed = mask };
    }
};

var active: u16 = all;
/// Whose round this thread runs: none, up to four users, more.
const Who = enum { none, small, wide };
threadlocal var who: Who = .none;

pub fn use(mask: u16) void {
    active = mask;
}

pub fn current() u16 {
    // The rank check must also see an invalid request, before any group runs.
    return if (who == .small) 0 else active;
}

/// Long copied drafts can put even four users above a wide kernel's row threshold.
/// Two ranks can run on separate threads in the same process.
pub fn enter(slots: usize) Who {
    const saved = who;
    who = if (slots <= 4) .small else .wide;
    return saved;
}

pub fn leave(saved: Who) void {
    who = saved;
}

pub inline fn on(form: Form) bool {
    if (who == .small) return false;
    const requested = active & bit(form) != 0;
    return switch (form) {
        .pack_latent => trial.enabled(.pack_latent, requested),
        .pool_pages => trial.enabled(.pool_pages, requested),
        .draft_out => trial.enabled(.draft_out, requested),
        .draft_layers => trial.enabled(.draft_layers, requested),
        // Two bits of a prompt's pass. In a group's round, and only there, they stand for these.
        .eight_parts => if (who == .wide) trial.enabled(.early_inputs, requested) else requested,
        .heads_codes => if (who == .wide) trial.enabled(.full_window, requested) else requested,
        else => requested,
    };
}

/// A bit of a prompt's pass that stands for a form of a wide group's round, and only there. Such a form has no setting.
pub fn onTrial(lever: trial.Form) bool {
    return who == .wide and trial.enabled(lever, false);
}

pub fn set(these: []const Form) void {
    active = 0;
    for (these) |f| active |= bit(f);
}

test "dsv41_tp round forms: eight parts and heads on codes run only where asked, by the setting or by their trial bits" {
    const t = std.testing;
    defer use(all);
    defer _ = trial.begin(null);
    const Rank = struct {
        fn agree(_: trial.Words) !void {}
    };
    try t.expect(!on(.eight_parts) and !on(.heads_codes));
    set(&.{ .eight_parts, .heads_codes });
    try t.expect(on(.eight_parts) and on(.heads_codes));
    use(all);
    _ = trial.begin("1");
    try t.expect(!on(.eight_parts) and !on(.heads_codes));
    const masks = [_]u32{ 1, 1 | 1 << 2, 1 | 1 << 7, 1 | 1 << 14, 1 | 1 << 7 | 1 << 14 };
    try trial.begins(&(.{ 1, 90817, 7321, 1, 0, masks.len } ++ masks), 0, Rank.agree);
    for (masks) |m| {
        trial.round(100);
        for ([_]usize{ 28, 4 }) |slots| {
            const saved = enter(slots);
            defer leave(saved);
            try t.expectEqual(slots > 4 and m & 1 << 7 != 0, on(.eight_parts));
            try t.expectEqual(slots > 4 and m & 1 << 2 != 0, onTrial(.short_span));
            try t.expectEqual(slots > 4 and m & 1 << 14 != 0, on(.heads_codes));
        }
        // A prompt's piece outside a round keeps its launches: there the two bits mean something else.
        try t.expect(!on(.eight_parts) and !on(.heads_codes) and !onTrial(.short_span));
    }
}

test "dsv41_tp round forms: one to four users keep the previous launches, even between wide groups" {
    const t = std.testing;
    defer use(all);
    for ([_]u16{ 0, bit(.mix_wait), all & ~bit(.heads_blocks), all, valid }) |mask| {
        use(mask);
        for ([_]usize{ 32, 1, 2, 3, 4, 5 }) |slots| {
            const saved = enter(slots);
            defer leave(saved);
            try t.expectEqual(if (slots <= 4) 0 else mask, current());
        }
        try t.expectEqual(mask, current());
    }
}

test "dsv41_tp copies: packed latent is opt-in" {
    try std.testing.expectEqual(0x3fe, parse(null));
    try std.testing.expectEqual(0x400, parse("1024"));
    try std.testing.expectEqual(0x7fe, parse("0x7fe"));
}

test "dsv41_tp copies: the draft output and cache bits are independent" {
    try std.testing.expectEqual(2048, parse("2048"));
    try std.testing.expectEqual(4096, parse("4096"));
    try std.testing.expectEqual(8190, parse("0x1ffe"));
    try std.testing.expectEqual(8192, parse("8192"));
    try std.testing.expectEqual(0, all & bit(.draft_layers));
}

test "dsv41_tp round forms: unset, zero, a single bit, and invalid settings" {
    const t = std.testing;
    defer use(all);
    try t.expectEqual(1022, parse(null));
    try t.expectEqual(all, parse("0x3fe"));
    for ([_][]const u8{ "", "-1", "1", "3", "16385", "0x8001", "65535", "65536", "no" }) |bad| {
        use(parse(bad));
        try t.expectEqual(unknown, current());
    }
    const forms = std.enums.values(Form);
    for (forms, 1..) |f, i| {
        use(parse(null));
        try t.expectEqual(i <= 9, on(f));
        use(parse("0"));
        try t.expect(!on(f));
        var buf: [8]u8 = undefined;
        use(parse(try std.fmt.bufPrint(&buf, "{d}", .{@as(u16, 1) << @intCast(i)})));
        for (forms) |other| try t.expectEqual(f == other, on(other));
    }
}
