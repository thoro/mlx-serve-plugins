//! How a prompt's pass runs, by its rows: whether it is cut in two halves where it would run whole, and how its sums cross between the Macs. One
//! table for all of it, to be filled from a run of the pair that reads the same texts in every form. On the release fixture no form changed a bit of the
//! logits or the kept state at 1,024, 2,048 and 4,096 rows (M5 Ultra, 29 December).
//! `DSV41TP_PROMPT_FORMS`, 1 unless set, 0 for the plain form at every size; both Macs must have the same.

const std = @import("std");
const log = @import("mlx_serve").log;
const narrow = @import("../narrow.zig");

pub const Form = struct {
    /// Two halves that overlap on the link. Acts from 2,048 to 6,416 rows; a longer pass has its own halves.
    cut: bool = false,
    /// The experts' sum crosses in pieces, and the next layer starts on the first. Acts from 1,024 to 8,192 rows in an uncut pass.
    pipe: bool = false,
    /// Each Mac sends only the rows the other one owns. Acts up to 8,192 rows where the Macs share the rows.
    scatter: bool = false,
    /// Behind the encoder only the compressor's rows and the replayed ones cross. Acts in an uncut pass whose rows the Macs share.
    ced: bool = false,
};

pub const Line = struct { from: usize, form: Form };

/// A line holds from its rows on up to the next line. Below the first a pass keeps the plain form. Empty until the pair has been timed.
const table = [_]Line{};

/// What the ranks compare for a setting that is neither 0 nor 1.
pub const unknown = narrow.unknown;

var setting = false;
var forced: ?Form = null;
var logged = false;

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_PROMPT_FORMS");
    set(false);
    setting = narrow.parse(if (v) |p| std.mem.span(p) else null) catch return unknown;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    logged = false;
}

/// For tests: every pass takes this form, null for the table's.
pub fn force(form: ?Form) void {
    forced = form;
}

/// The form of a pass of `rows` rows. Its halves ask with the pass's rows, not with their own.
pub fn of(rows: usize) Form {
    return forced orelse pick(setting, &table, rows);
}

fn pick(on: bool, lines: []const Line, rows: usize) Form {
    var form: Form = .{};
    if (!on) return form;
    for (lines) |l| if (rows >= l.from) {
        form = l.form;
    };
    return form;
}

pub fn note(rows: usize) void {
    const f = of(rows);
    if (logged or std.meta.eql(f, .{})) return;
    log.info("[dsv41-prompt-forms] a pass of {d} rows: cut {}, pipe {}, scatter {}, ced {}\n", .{ rows, f.cut, f.pipe, f.scatter, f.ced });
    logged = true;
}

test "dsv41_tp prompt forms: a line holds up to the next one, and off is the plain form everywhere" {
    const t = std.testing;
    defer set(false);
    const lines = [_]Line{ .{ .from = 1024, .form = .{ .pipe = true } }, .{ .from = 2048, .form = .{ .cut = true, .scatter = true } }, .{ .from = 6417, .form = .{} } };
    for ([_]usize{ 1, 1023, 1024, 2047, 2048, 6416, 6417, 32768 }, [_]Form{ .{}, .{}, lines[0].form, lines[0].form, lines[1].form, lines[1].form, .{}, .{} }) |rows, want| {
        try t.expectEqual(want, pick(true, &lines, rows));
        try t.expectEqual(Form{}, pick(false, &lines, rows));
    }
    for ([_]bool{ false, true }) |on| {
        set(on);
        for ([_]usize{ 1, 1500, 3000, 6200, 8000, 32768 }) |rows| try t.expectEqual(pick(on, &table, rows), of(rows));
    }
}

test "dsv41_tp prompt forms: the table's lines ascend, and none asks for what a cut pass cannot do" {
    var last: usize = 0;
    for (table) |l| {
        try std.testing.expect(l.from > last);
        try std.testing.expect(!l.form.cut or !l.form.pipe and !l.form.ced);
        last = l.from;
    }
}
