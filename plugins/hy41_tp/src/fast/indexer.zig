//! The indexer of the indexed layers, for up to 16 users' rows or a prompt's in one pass: `rows` makes the index rows the cache keeps, `picks` the 511
//! groups each row reads beside its own group. A cache's index row is its token's own key, at a group's last token the group's key.
//! `refusal` names what is not served; the caller keeps its plain path.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const l = @import("launch.zig");

const Array = l.Array;
const Graph = l.Graph;
const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

pub const dim = 128;
pub const heads = 16;
/// Groups a row reads beside its own.
pub const best = attn.budget / attn.group - 1;
pub const max_rows = attn.max_rows;
const max_users = attn.max_users;
const group = attn.group;

/// A row of the call: the place of its user's cache in `index`, and its token's position there.
pub const Token = struct { user: u32, at: u32 };

/// The pooling's weights, F32; the matrices `[out, in]`, as the pack has them.
pub const Weights = struct { key_norm: Array, value: Array, gate: Array, place: Array, group_norm: Array };

pub const Refusal = enum { no_matrix_unit, rows, users, formats, reads };

fn callRefusal(index: []const Array, tokens: []const Token) ?Refusal {
    if (tokens.len < 1 or tokens.len > max_rows) return .rows;
    if (index.len < 1 or index.len > max_users) return .users;
    for (tokens) |t| if (t.user >= index.len) return .users;
    for (index) |x| if (x.ctx != null) {
        const sh = kit.mlx_ops.shape(x);
        if (kit.mlx_ops.dtype(x) != .bfloat16 or sh.len < 2 or sh[sh.len - 1] != dim) return .formats;
    };
    return null;
}

/// Whether the cache of `x` holds the first `n` rows.
fn holds(x: Array, n: usize) bool {
    if (n == 0) return true;
    if (x.ctx == null) return false;
    const sh = kit.mlx_ops.shape(x);
    return sh[sh.len - 2] >= n;
}

/// The rows right before `i` that are the same user's tokens before it, up to the three its group can need.
pub fn before(tokens: []const Token, i: usize) u32 {
    var n: u32 = 0;
    while (n < i and n < group - 1 and tokens[i - n - 1].user == tokens[i].user and tokens[i - n - 1].at + n + 1 == tokens[i].at) n += 1;
    return n;
}

fn withCaches(comptime first: []const [*:0]const u8, comptime last: []const [*:0]const u8) [first.len + max_users + last.len][*:0]const u8 {
    var out: [first.len + max_users + last.len][*:0]const u8 = undefined;
    @memcpy(out[0..first.len], first);
    for (0..max_users) |u| out[first.len + u] = std.fmt.comptimePrint("kv{d}", .{u});
    @memcpy(out[first.len + max_users ..], last);
    return out;
}

/// The caches for a launch: every slot bound, an empty one to `stand_in`, which no row reads.
fn caches(index: []const Array, stand_in: Array) [max_users]Array {
    var out: [max_users]Array = @splat(stand_in);
    for (index, out[0..index.len]) |x, *o| if (x.ctx != null) {
        o.* = x;
    };
    return out;
}

/// What the launches know of each row; `n` groups are the most one has before its own.
fn metaArray(g: *Graph, tokens: []const Token, n: usize) !Array {
    const meta = try g.a.alloc([8]i32, tokens.len);
    defer g.a.free(meta);
    for (tokens, meta, 0..) |t, *m, i| m.* = .{ @intCast(t.user), @intCast(t.at), @intCast(before(tokens, i)), @intCast(t.at / group), @intCast(n), 0, 0, 0 };
    return g.fromSlice(i32, @as([*]const i32, @ptrCast(meta.ptr))[0 .. 8 * meta.len], &.{ @intCast(meta.len), 8 });
}

const row_inputs = withCaches(&.{"x"}, &.{ "key_norm", "value", "gate", "place", "group_norm", "rot", "meta", "eps" });
var row_kernel: l.Kernel = .{ .name = "hy41tp_idx_row", .inputs = &row_inputs, .outputs = &.{"out"}, .body = @embedFile("kernels/idx_row.metal") };

pub fn rowsRefusal(s: kit.mlx_ops.Stream, w: *const Weights, x: Array, index: []const Array, tokens: []const Token, angles: Array) ?Refusal {
    if (callRefusal(index, tokens)) |why| return why;
    const r: c_int = @intCast(tokens.len);
    const fits = l.is(x, .bfloat16, &.{ r, dim }) and l.is(angles, .float32, &.{ r, attn.rotary }) and l.is(w.key_norm, .float32, &.{dim}) and l.is(w.group_norm, .float32, &.{dim}) and
        l.is(w.value, .float32, &.{ dim, dim }) and l.is(w.gate, .float32, &.{ dim, dim }) and l.is(w.place, .float32, &.{ group, dim });
    if (!fits) return .formats;
    for (tokens, 0..) |t, i| {
        const here = before(tokens, i);
        if (t.at % group == group - 1 and here < group - 1 and !holds(index[t.user], t.at - here)) return .reads;
    }
    return if (kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(s)) null else .no_matrix_unit;
}

/// The index rows of `tokens`, BF16 `[R, 128]`, from their keys `x` (token_key_projection's product, that shape) and their users' caches
/// so far. `angles` as `attn.Call.angles`, but each row's of its group's first token. Null where `rowsRefusal` names a reason.
pub fn rows(g: *Graph, w: *const Weights, x: Array, index: []const Array, tokens: []const Token, angles: Array, eps: f32) !?Array {
    if (rowsRefusal(g.s, w, x, index, tokens, angles) != null) return null;
    const r: c_int = @intCast(tokens.len);
    const args = [_]Array{x} ++ caches(index, x) ++ [_]Array{ w.key_norm, w.value, w.gate, w.place, w.group_norm, angles, try metaArray(g, tokens, 0), try g.fromSlice(f32, &.{eps}, &.{1}) };
    const out = try l.launch(g, &row_kernel, &args, .{ .grid = .{ r * 128, 1, 1 }, .group = 128 }, &.{}, 1, .{.{ &.{ r, dim }, .bfloat16 }});
    return out[0];
}

/// Whether some row has more groups before its own than it may read. If none has, `picks` has nothing to leave out.
pub fn needed(tokens: []const Token) bool {
    for (tokens) |t| if (t.at / group > best) return true;
    return false;
}

/// The run of tokens a row reads itself, in a cache of `cap` rows: its own group so far beside `picks`, else all up to its own.
pub fn run(t: Token, picked: bool, cap: u32) attn.Row {
    const first = if (picked) t.at / group * group else 0;
    return .{ .user = t.user, .first = first, .count = t.at + 1 - first, .cap = cap };
}

const score_inputs = withCaches(&.{"q"}, &.{ "w", "rot", "meta" });
var score_kernel: l.Kernel = .{ .name = "hy41tp_idx_score", .inputs = &score_inputs, .outputs = &.{"scores"}, .body = @embedFile("kernels/idx_score.metal"), .header = nax_header };
var top_kernel: l.Kernel = .{ .name = "hy41tp_idx_top", .inputs = &.{ "scores", "ids", "meta" }, .outputs = &.{ "picks", "best" }, .body = @embedFile("kernels/idx_top.metal"), .header = @embedFile("kernels/idx_top_header.metal") };

const top_threads = 512;
/// Scores a thread holds at most.
const top_each = 16;

/// How the pick cuts `n` scores a row: the scores a thread holds, and the pieces.
pub fn pieces(n: usize) struct { each: c_int, count: c_int } {
    const each: usize = @min(top_each, std.math.ceilPowerOfTwoAssert(usize, @max(1, (n + top_threads - 1) / top_threads)));
    return .{ .each = @intCast(each), .count = @intCast((n + top_threads * each - 1) / (top_threads * each)) };
}

pub fn picksRefusal(s: kit.mlx_ops.Stream, q: Array, share: Array, index: []const Array, tokens: []const Token, angles: Array) ?Refusal {
    if (callRefusal(index, tokens)) |why| return why;
    const r: c_int = @intCast(tokens.len);
    if (!l.is(q, .bfloat16, &.{ r, heads * dim }) or !l.is(share, .bfloat16, &.{ r, heads }) or !l.is(angles, .float32, &.{ r, attn.rotary })) return .formats;
    if (!needed(tokens)) return .reads;
    for (tokens) |t| {
        if (!holds(index[t.user], t.at / group * group)) return .reads;
        if (tokens.len > attn.decode_rows and t.user != tokens[0].user) return .users;
    }
    return if (l.ready(s)) null else .no_matrix_unit;
}

/// The groups each row reads beside its own, i32 `[R, 511]`, ascending, -1 behind them where it has fewer: for `attn.Call.picks`. `q` BF16
/// `[R, 2048]` is query_projection's product, `share` BF16 `[R, 16]` head_weight_projection's, `angles` the rows' own; the caches hold every
/// group before each row's own. More than 128 rows must be one user's. Four bytes a row and group before it are held while it runs. Null where
/// `picksRefusal` names a reason.
pub fn picks(g: *Graph, q: Array, share: Array, index: []const Array, tokens: []const Token, angles: Array) !?Array {
    if (picksRefusal(g.s, q, share, index, tokens, angles) != null) return null;
    var n: usize = 0;
    for (tokens) |t| n = @max(n, t.at / group);
    const meta = try metaArray(g, tokens, n);
    const r: c_int = @intCast(tokens.len);
    const together: usize = if (tokens.len > attn.decode_rows) 4 else 1;
    const sets = (tokens.len + together - 1) / together;
    // A tile of 32 groups a threadgroup, until the GPU is full.
    const shares = @min((n + 31) / 32, @max(32, 5120 / sets));
    const args = [_]Array{q} ++ caches(index, q) ++ [_]Array{ share, angles, meta };
    const scores = try l.launch(g, &score_kernel, &args, .{ .grid = .{ @intCast(sets * 32), @intCast(shares), 1 }, .group = 32 }, &.{.{ "ROWS", @intCast(together) }}, 1, .{.{ &.{ r, @intCast(n) }, .float32 }});
    var left = scores[0];
    var ids: ?Array = null;
    while (true) {
        // The best of every piece, until a row is one piece.
        const cut = pieces(n);
        n = @as(usize, @intCast(cut.count)) * best;
        const shape = [_]c_int{ r, @intCast(n) };
        const got = try l.launch(g, &top_kernel, &.{ left, ids orelse meta, meta }, .{ .grid = .{ cut.count * top_threads, r, 1 }, .group = top_threads }, &.{
            .{ "TG", top_threads }, .{ "EPT", cut.each }, .{ "K", best }, .{ "MAPPED", @intFromBool(ids != null) },
        }, 2, .{ .{ &shape, .int32 }, .{ &shape, .float32 } });
        if (cut.count == 1) return got[0];
        ids = got[0];
        left = got[1];
    }
}
