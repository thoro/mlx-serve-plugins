//! One trunk pass for a plain decode batch or a group of draft blocks. Each rank follows the host's slot order,
//! with each slot's rows together in token order. Each layer sums attention and experts once across the batch,
//! and the output head gathers once. The kernels can split a large batch into smaller launches.
//!
//! Plain steps and group verifies run the head once across all slots, even when drafts take the batch past 16 rows.
//! Each request keeps its own position, window, pool, picks and attention scores.
//! Both ranks and repeats of a batch must agree bit for bit. Changing the batch shape can change
//! rounding (see batch_test.expectRounding).
//!
//! Each slot takes its rows in order, each before the next reads it. Solo verifies keep the
//! one-row products so each row matches its corresponding plain step.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const dsv41 = @import("deepseek_v41.zig");
const ablation = @import("ablation.zig");
const engram = @import("engram.zig");
const round = @import("round.zig");
const engram_wide = @import("engram_wide.zig");
const sampled = @import("sampled.zig");
const expert_vote = @import("expert_vote.zig");
const dspark = @import("dspark.zig");
const trace = @import("trace.zig");
const dkern = @import("decode/decode.zig");
const wob = @import("decode/wo_b.zig");
const gtwin = @import("decode/gemv_twin.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Model = dsv41.Dsv41Model;
const Scope = dsv41.Scope;
const State = dsv41.State;
const Split = dsv41.Split;

/// The most requests one plain step takes. A group can have more rows, up to a ring's slack per slot.
pub const max_states = 32;
pub const verify_rows = dsv41.RING_SLACK;
/// The most rows one pass takes: sixteen requests' longest blocks. More requests share them.
pub const max_rows = @max(max_states, round.default_slots * verify_rows);
/// The product twins and experts have independent launch limits.
const launch_rows = @min(gtwin.max_rows, dkern.qmv_twin.max_rows);

/// Only an explicit opt-in permits re-quantization or the reduced-precision
/// grouped attention path. Unknown values retain the pack's original weights.
pub const Speed = enum(i32) {
    off,
    head8,
    fast,
    prefix,

    pub fn quantizeHead(self: Speed) bool {
        return self == .head8 or self == .fast;
    }

    pub fn splitPrompt(self: Speed) bool {
        return self == .prefix or self == .fast;
    }

    fn parse(value: []const u8) Speed {
        if (std.mem.eql(u8, value, "1")) return .fast;
        if (std.mem.eql(u8, value, "head8")) return .head8;
        if (std.mem.eql(u8, value, "prefix")) return .prefix;
        return .off;
    }

    pub fn requested() Speed {
        const value = std.c.getenv("DSV41TP_SPEED") orelse return .off;
        return parse(std.mem.span(value));
    }
};

/// What a step submits before it waits for the first Engram packet. The two ranks exchange in this order, so both must
/// have the same.
pub const Overlap = enum(u2) {
    none,
    /// Layer zero's attention, ahead of the layer's first sum.
    attention,
    /// Layer zero up to its experts, between its two sums: the exchange runs while the experts do.
    experts,

    fn parse(value: ?[]const u8) Overlap {
        const v = value orelse return .none;
        return if (std.mem.eql(u8, v, "1")) .attention else if (std.mem.eql(u8, v, "2")) .experts else .none;
    }
};

/// What changes a wide round's cuts, routes, shared rounding or exchanges. Both ranks must have the same: the load check
/// compares `word`.
pub const Group = struct {
    nax: bool = false,
    rows: usize = dsv41.tp_moe_cap,
    vote: expert_vote.Setting = .{},
    /// A wide draft group's experts.
    draft: expert_vote.Draft = .{},
    /// The Engram projection on the matrix units (engram_wide.zig).
    engram: bool = false,
    /// The output projections and the index layers' products on wide launches (wide_proj.zig).
    proj: bool = false,
    /// The output head in int8 (int8_head.zig).
    int8: bool = false,
    /// The next drafts, submitted when a greedy round closes.
    ahead: bool = false,
    /// Sampled requests in the fused round (sampled.zig).
    sampled: bool = false,
    /// Drafts a block, past what the pack's drafter was trained for; 0: the pack's.
    block: usize = 0,
    /// The most requests a round groups.
    slots: usize = round.default_slots,
    overlap: Overlap = .none,
    /// The most splits a round of 33 and more rows cuts a row's attention into.
    splits: usize = dkern.attn.MAX_SPLITS,

    /// The row limit, the vote and wider groups need the matrix-unit experts.
    fn parse(nax: ?[]const u8, rows: ?[]const u8, vote: ?[]const u8, engram_on: ?[]const u8, slots: ?[]const u8) Group {
        var g: Group = .{ .engram = std.mem.eql(u8, engram_on orelse "", "1") };
        if (!std.mem.eql(u8, nax orelse "", "1")) return g;
        g.nax = true;
        g.rows = round.rowLimit(rows, dsv41.tp_moe_cap, dkern.moe_nax.max_rows);
        g.vote = .parse(vote);
        g.slots = round.slotLimit(slots, g.rows);
        return g;
    }

    pub fn requested() Group {
        if (Speed.requested() != .fast) return .{};
        var v: [5]?[]const u8 = undefined;
        for (&v, [_][*:0]const u8{ "DSV41TP_MOE_NAX", "DSV41TP_ROUND_ROWS", "DSV41TP_EXPERT_VOTE", "DSV41TP_ENGRAM_WIDE", "DSV41TP_GROUP_SLOTS" }) |*o, name| o.* = if (std.c.getenv(name)) |s| std.mem.span(s) else null;
        var g = parse(v[0], v[1], v[2], v[3], v[4]);
        g.overlap = .parse(if (std.c.getenv("DSV41TP_OVERLAP_ENGRAM")) |s| std.mem.span(s) else null);
        if (g.nax) g.draft = .parse(if (std.c.getenv("DSV41TP_DRAFT_EXPERTS")) |s| std.mem.span(s) else null);
        g.proj = if (std.c.getenv("DSV41TP_WIDE_PROJ")) |s| std.mem.eql(u8, std.mem.span(s), "1") else false;
        g.int8 = if (std.c.getenv("DSV41TP_INT8_HEAD")) |s| std.mem.eql(u8, std.mem.span(s), "1") else false;
        g.block = round.longBlock(if (std.c.getenv("DSV41TP_DRAFT_BLOCK")) |s| std.mem.span(s) else null);
        g.ahead = if (std.c.getenv("DSV41TP_DRAFT_AHEAD")) |s| std.mem.eql(u8, std.mem.span(s), "1") else false;
        g.sampled = if (std.c.getenv("DSV41TP_SAMPLED")) |s| std.mem.eql(u8, std.mem.span(s), "1") else false;
        g.splits = dkern.attn.mostSplits(if (std.c.getenv("DSV41TP_ATTN_SPLITS")) |s| std.mem.span(s) else null);
        return g;
    }

    pub fn word(g: Group) i32 {
        var h: std.hash.Wyhash = .init(0);
        std.hash.autoHash(&h, g);
        return @bitCast(@as(u32, @truncate(h.final())));
    }
};

test "group settings: no row limit, vote or wider group without the matrix-unit experts, and every difference shows in the word" {
    try std.testing.expectEqual(Group{}, Group.parse(null, "128", "3", null, "64"));
    try std.testing.expectEqual(Group{}, Group.parse("0", "80", "3", "0", "32"));
    try std.testing.expectEqual(Group{ .engram = true }, Group.parse(null, "80", "3", "1", null));
    try std.testing.expectEqual(Group{ .nax = true, .rows = 80, .vote = .{ .best = 3 } }, Group.parse("1", "80", "3", null, null));
    try std.testing.expectEqual(Group{ .nax = true, .rows = 128, .slots = 64 }, Group.parse("1", "128", null, null, "64"));
    const all = [_]Group{ .{}, .{ .int8 = true }, .{ .ahead = true }, .{ .sampled = true }, .{ .block = 7 }, .{ .engram = true }, .parse("1", null, null, null, null), .parse("1", "80", null, null, null), .parse("1", "128", null, null, null), .parse("1", "80", "2", null, null), .parse("1", "80", "2,1,65", null, null), .parse("1", "80", "2,1,65,3", null, null), .parse("1", "80", "3", null, null), .parse("1", "128", "5", null, null), .parse("1", "80", "3", "1", null), .parse("1", "128", null, null, "32"), .parse("1", "128", null, null, "64"), .parse("1", "128", "5", "1", "64"), .parse("1", "128", "3,2", "1", "32"), .parse("1", "128", "3,2", "1", "64"), .parse("1", "128", "3,1", "1", "64"), .parse("1", "128", "3", "1", "64"), .parse("1", "128", "5,5", "1", "64"), .{ .overlap = .attention }, .{ .overlap = .experts }, .{ .splits = 5 }, .{ .proj = true }, .{ .draft = .{ .on = true } }, .{ .draft = .{ .on = true, .rule = .{ .best = 2, .alone = 2 } } }, .{ .draft = .{ .on = true, .rule = .{ .best = 1, .alone = 2 } } }, .parse("1", "128", "3,2,65", "1", "32"), .parse("1", "128", "3,2,66", "1", "32") };
    for (all, 0..) |a, i| for (all[0..i]) |b| try std.testing.expect(a.word() != b.word());
    for ([_]?[]const u8{ null, "", "0", "3", "12", "true" }) |v| try std.testing.expectEqual(Overlap.none, Overlap.parse(v));
    try std.testing.expectEqual(Overlap.attention, Overlap.parse("1"));
    try std.testing.expectEqual(Overlap.experts, Overlap.parse("2"));
}

test "only explicit speed settings permit a lossy conversion" {
    for ([_][]const u8{ "", "0", "false", "typo" }) |v| try std.testing.expectEqual(Speed.off, Speed.parse(v));
    try std.testing.expectEqual(Speed.head8, Speed.parse("head8"));
    try std.testing.expectEqual(Speed.fast, Speed.parse("1"));
    try std.testing.expectEqual(Speed.prefix, Speed.parse("prefix"));
    try std.testing.expect(!Speed.prefix.quantizeHead() and Speed.prefix.splitPrompt());
    try std.testing.expect(Speed.head8.quantizeHead() and !Speed.head8.splitPrompt());
    try std.testing.expect(Speed.fast.quantizeHead() and Speed.fast.splitPrompt());
    try std.testing.expect(!Speed.off.quantizeHead() and !Speed.off.splitPrompt());
}

const merge_rows = dsv41.patched(dsv41.ATTN_MERGE_SOURCE, "meta[0] + i", "meta[i]");

/// Two attention launches with the same split count. Select the input block
/// once per row. Only the input index is local, so output and RoPE positions
/// keep their original sequence across the block boundary.
fn buildSplitMerge() !mlx.mlx_fast_metal_kernel {
    const source = comptime dsv41.patched(merge_rows,
        \\const int H = pm_shape[1];
        \\const size_t base = (size_t(i) * H + h) * S;
    ,
        \\const int H = left_m_shape[1], first_rows = left_m_shape[0];
        \\const bool use_right = i >= first_rows;
        \\const device float* pacc = use_right ? right_acc : left_acc;
        \\const device float* pm = use_right ? right_m : left_m;
        \\const device float* pl = use_right ? right_l : left_l;
        \\const size_t base = (size_t(use_right ? i - first_rows : i) * H + h) * S;
    );
    return dsv41.buildKernel("dsv41tp_split_merge", &.{ "left_acc", "left_m", "left_l", "right_acc", "right_m", "right_l", "sink", "meta", "periods" }, &.{"out"}, source, dsv41.UNROPE_HEADER);
}

/// What a step over several requests launches that one request's step does not.
pub const Kernels = struct {
    fast: bool = false,
    wide_hc: bool = false,
    /// The experts' matrix-unit launches at `dkern.moe_nax.serves` rows; null: M9 in parts of `dsv41.tp_moe_cap`.
    moe_nax: ?dkern.moe_nax.Kernels = null,
    /// The most rows a greedy group verifies in one round. Above one M9 pass only where the matrix-unit experts run:
    /// every stage then drafts its whole block and `round.fit` keeps the likeliest.
    round_rows: usize = dsv41.tp_moe_cap,
    /// The most requests a round groups. The host learns it from `group_width`.
    group_slots: usize = round.default_slots,
    /// Lossy (expert_vote.zig): the second route of a grouped round, and its rules.
    vote: ?mlx.mlx_fast_metal_kernel = null,
    votes: expert_vote.Setting = .{},
    draft_experts: expert_vote.Draft = .{},
    /// The Engram projection of 33 and more rows on the matrix units.
    engram_wide: bool = false,
    /// A wide round's output projections; with it the index layers' products take every row at once.
    wide_proj: ?dkern.wide_proj.Kernel = null,
    int8_head: ?dkern.int8_head.Kernel = null,
    /// The last round's winners before the exchange, held for the audit only.
    int8_best: A = none,
    int8_seen: dkern.int8_head.Seen = .{},
    draft_act: ?@import("draft_act.zig").Activation = null,
    markov: ?@import("markov.zig").Kernels = null,
    overlap_engram: Overlap = .none,
    /// A greedy round's close submits the next drafts, so they run while the host hands out tokens and plans.
    draft_ahead: bool = false,
    /// A group round takes sampled requests too, each row drawing its own word.
    sampled: bool = false,
    draws: sampled.Draws = .{},
    splits: usize = dkern.attn.MAX_SPLITS,
    // Optional CPU timestamps for the private two-rank comparison. No extra GPU fences.
    audit: bool = false,
    winner_us: i64 = 0,
    gather_us: i64 = 0,
    sum_us: i64 = 0,
    moved: bool = false,
    overlap_seen: if (@import("builtin").is_test) Overlap else void = if (@import("builtin").is_test) .none else {},
    /// B3's position vector variants of the query, window and merge kernels.
    rope: ?mlx.mlx_fast_metal_kernel = null,
    kv_row: ?mlx.mlx_fast_metal_kernel = null,
    merge: ?mlx.mlx_fast_metal_kernel = null,
    split_merge: ?mlx.mlx_fast_metal_kernel = null,
    users: ?mlx.mlx_fast_metal_kernel = null,
    users_logged: [2]bool = @splat(false),
    /// `dkern.wo_a` with a position a row.
    wo_a: ?dkern.wo_a.Kernel = null,
    /// MLX's one-row mxfp8 product over several rows; null where this GPU's words are not MLX's (`twinAgrees`).
    twin: ?dkern.qmv_twin.Twin = null,
    /// Only six-row solo speed-mode verifies, compared with six-row MLX on this shard.
    solo_wo_b: ?wob.Kernel = null,
    /// Enabled only when this rank's dense head matches one-row MLX products bit for bit.
    dense_head_twin: bool = false,
    /// `DSV41TP_PROFILE` on rank 0, for plain steps and draft rounds; null: no clock, no wait.
    trace: ?trace.Trace = null,

    pub fn init(gpa: std.mem.Allocator, m: *const Model) !Kernels {
        var k: Kernels = .{ .wo_a = try dkern.wo_a.buildRows(), .fast = m.speed == .fast };
        if (m.speed != .off) log.info("[dsv41_tp] DSV41TP_SPEED={s} enables lossy optimizations\n", .{@tagName(m.speed)});
        errdefer k.deinit();
        const rope = comptime dsv41.patched(dsv41.ROPE_TAIL_SOURCE, "float(row + off)", "float(off[row])");
        const kv = comptime dsv41.patched(dsv41.KV_ROW_SOURCE, "float(l + off)", "float(off[l])");
        k.rope = try dsv41.buildKernel("dsv41tp_rope_rows", &.{ "x", "periods", "off", "scal" }, &.{"out"}, rope, dsv41.FP8_HEADER);
        k.kv_row = try dsv41.buildKernel("dsv41tp_kv_rows", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, kv, dsv41.FP8_HEADER);
        k.merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
        if (std.c.getenv("DSV41TP_SPLIT_MERGE")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
            k.split_merge = try buildSplitMerge();
            log.info("[dsv41_tp] DSV41TP_SPLIT_MERGE=1 enabled for pairs of matching attention blocks\n", .{});
        };
        if (k.fast) {
            if (std.c.getenv("DSV41TP_OFFER_AUDIT")) |v| k.audit = std.mem.eql(u8, std.mem.span(v), "1");
            if (k.audit) log.info("[dsv41_tp] offer audit enabled rank={d}\n", .{m.tp.rank});
            if (std.c.getenv("DSV41TP_MOE_ACT_ROWS")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
                k.draft_act = try @import("draft_act.zig").Activation.init(gpa, m);
                log.info("[dsv41_tp] DSV41TP_MOE_ACT_ROWS=1 solo draft activation {s}\n", .{if (k.draft_act != null) "on" else "off"});
            };
            if (std.c.getenv("DSV41TP_MARKOV_SHARD")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
                k.markov = try dspark.checkedMarkov(gpa, m);
                log.info("[dsv41_tp] DSV41TP_MARKOV_SHARD=1 solo three-word gathers {s}\n", .{if (k.markov != null) "on" else "off"});
            };
            if (std.c.getenv("DSV41TP_WIDE_HC")) |v| {
                k.wide_hc = std.mem.eql(u8, std.mem.span(v), "1") and m.resident_hc_fuse and
                    m.hc_tg == 1024 and m.act == .bfloat16 and m.cfg.hidden_size == 5120 and m.cfg.dsv4_hc_mult == 4;
                if (k.wide_hc) log.info("[dsv41_tp] DSV41TP_WIDE_HC=1 expands once before FFN mixes at 17 to 128 rows\n", .{});
            }
            const group: Group = .requested();
            k.engram_wide = group.engram and kit.mlx_device.naxAvailable();
            if (group.engram) log.info("[dsv41_tp] DSV41TP_ENGRAM_WIDE=1 matrix-unit Engram projection from 33 rows {s}\n", .{if (k.engram_wide) "on" else "off"});
            if (group.proj) {
                if (kit.mlx_device.naxAvailable() and kit.mlx_device.device().osAtLeast(27, 0)) k.wide_proj = try dkern.wide_proj.Kernel.build();
                log.info("[dsv41_tp] DSV41TP_WIDE_PROJ=1 wide output and index projections at 33 to 128 rows {s}\n", .{if (k.wide_proj != null) "on" else "off"});
            }
            if (group.int8) {
                if (m.head_part.int8 != null) k.int8_head = try dkern.int8_head.Kernel.build();
                log.info("[dsv41_tp] DSV41TP_INT8_HEAD=1 int8 output head at 33 to 256 rows, the trunk's winners scored again in BF16 {s}\n", .{if (k.int8_head != null) "on" else "off"});
            }
            if (group.nax) {
                if (kit.mlx_device.naxAvailable()) k.moe_nax = try dkern.moe_nax.build();
                log.info("[dsv41_tp] DSV41TP_MOE_NAX=1 matrix-unit experts at 33 to 128 rows {s}\n", .{if (k.moe_nax != null) "on" else "off"});
            }
            if (k.moe_nax != null and group.rows > dsv41.tp_moe_cap) {
                k.round_rows = group.rows;
                log.info("[dsv41_tp] DSV41TP_ROUND_ROWS: greedy groups verify up to {d} rows a round\n", .{k.round_rows});
            }
            if (k.moe_nax != null and group.slots > round.default_slots) {
                k.group_slots = group.slots;
                log.info("[dsv41_tp] DSV41TP_GROUP_SLOTS: up to {d} requests a round\n", .{k.group_slots});
            }
            if (k.moe_nax != null and group.vote.best != 0) {
                k.vote = try expert_vote.build();
                k.votes = group.vote;
                log.info("[dsv41_tp] DSV41TP_EXPERT_VOTE={d} LOSSY: at 33 to 128 rows an expert only one row wants, past its {d} best, is not read\n", .{ group.vote.best, group.vote.best });
                if (group.vote.pairs > 0) log.info("[dsv41_tp] DSV41TP_EXPERT_VOTE={d},{d} LOSSY: from {d} rows neither is one at most {d} rows want, past their {d} best\n", .{ group.vote.best, group.vote.pairs, group.vote.from, group.vote.shared, group.vote.pairs });
            }
            if (k.moe_nax != null and group.draft.on) {
                k.draft_experts = group.draft;
                // Its own rule needs the kernel even where the trunk does not vote.
                if (group.draft.rule != null and k.vote == null) k.vote = try expert_vote.build();
                const r = group.draft.rule orelse group.vote.rule(dkern.moe_nax.max_rows);
                log.info("[dsv41_tp] DSV41TP_DRAFT_EXPERTS=1 matrix-unit experts in drafts of 33 to 160 rows, best={d} alone={d}{s}\n", .{ r.best, r.alone, if (group.draft.rule == null) " at most, as the trunk" else "" });
            }
            k.overlap_engram = group.overlap;
            k.draft_ahead = group.ahead and m.dspark != null;
            if (group.ahead) log.info("[dsv41_tp] DSV41TP_DRAFT_AHEAD=1 submits the next drafts when a greedy round closes {s}\n", .{if (k.draft_ahead) "on" else "off"});
            k.sampled = group.sampled;
            if (group.sampled) log.info("[dsv41_tp] DSV41TP_SAMPLED=1 a sampled request's round runs whole, alone or in a group\n", .{});
            k.splits = group.splits;
            if (group.splits < dkern.attn.MAX_SPLITS) log.info("[dsv41_tp] DSV41TP_ATTN_SPLITS={d} cuts a row's attention into at most that many parts from 33 rows, where its keys fit\n", .{group.splits});
            switch (group.overlap) {
                .none => {},
                .attention => log.info("[dsv41_tp] DSV41TP_OVERLAP_ENGRAM=1 submits local attention before the first Engram gather\n", .{}),
                .experts => log.info("[dsv41_tp] DSV41TP_OVERLAP_ENGRAM=2 submits layer zero's experts before the first Engram gather\n", .{}),
            }
        }
        if (m.dec.attn != null) k.users = try dkern.attn.buildUsers();
        k.twin = try dkern.qmv_twin.Twin.build();
        const on = try twinAgrees(gpa, m, &k.twin.?);
        if (!on) {
            k.twin.?.deinit();
            k.twin = null;
        }
        if (k.fast and m.dspark != null) {
            k.solo_wo_b = checkedWoB(gpa, m) catch |err| blk: {
                if (err != error.MlxError and err != error.MetalKernelCompileFailed) return err;
                var buf: [1024]u8 = undefined;
                log.info("[dsv41_tp] six-row wo_b probe failed: {s}\n", .{mlx.takeError(&buf) orelse @errorName(err)});
                break :blk null;
            };
            log.info("[dsv41_tp] six-row wo_b NAX twin {s}\n", .{if (k.solo_wo_b != null) "on" else "off"});
        }
        if (m.dspark != null and m.head_part.lin.s.ctx == null) {
            k.dense_head_twin = try denseHeadAgrees(gpa, m);
            log.info("[dsv41_tp] solo dense head GEMV twin {s}\n", .{if (k.dense_head_twin) "on" else "off"});
        }
        log.info("[dsv41_tp] batched decode: up to {d} requests a step, qmv_twin {s}\n", .{ max_states, if (on) "on" else "off" });
        if (m.tp.rank == 0 and trace.wanted(if (std.c.getenv("DSV41TP_PROFILE")) |v| std.mem.span(v) else null)) {
            k.trace = .{};
            log.info("[dsv41_tp] DSV41TP_PROFILE: every second batched step and draft round waits at each stage, so it is slower\n", .{});
        }
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.trace) |*t| logTrace(t, 0);
        if (k.markov) |*mk| mk.deinit();
        if (k.draft_act) |*a| a.deinit();
        if (k.moe_nax) |x| x.deinit();
        if (k.wide_proj) |x| x.deinit();
        if (k.int8_head) |x| x.deinit();
        k.draws.drop();
        dsv41.hold(&k.int8_best, none);
        if (k.vote) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.rope) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.kv_row) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.merge) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.split_merge) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.users) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.wo_a) |x| x.deinit();
        if (k.twin) |*t| t.deinit();
        if (k.solo_wo_b) |v| v.deinit();
        k.* = .{};
    }
};

fn probeRows(sc: *Scope, k: usize) !A {
    const vals = try sc.a.alloc(f32, launch_rows * k);
    defer sc.a.free(vals);
    var rnd: std.Random.DefaultPrng = .init(1);
    // Over 16 binary orders, so that a row's sum rounds: sums of like values come out exact in any order of adding.
    for (vals) |*v| v.* = (2 * rnd.random().float(f32) - 1) * @exp2(-16 * rnd.random().float(f32));
    return sc.astype(try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ launch_rows, ci(k) }, 2, .float32)), .bfloat16);
}

/// Compare loaded MXFP8 weights with MLX at six rows. The one-row probe
/// exercises a different reduction, so it cannot validate this launch.
fn checkedWoB(gpa: std.mem.Allocator, m: *const Model) !?wob.Kernel {
    if (!mlx.streamIsGpu(m.s) or !kit.mlx_device.naxAvailable() or m.act != .bfloat16 or m.layers.len == 0) return null;
    for (m.layers) |*ly| if (!wob.serves(&ly.wo_b)) return null;
    const k = try wob.Kernel.build();
    var keep = false;
    defer if (!keep) k.deinit();
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const x = try sc.slice(try probeRows(&sc, wob.inputs), 0, 0, wob.rows);
    for (m.layers) |*ly| {
        const y = try k.apply(&sc, &ly.wo_b, x) orelse return null;
        if (!try sameBytes(y, try ly.wo_b.apply(&sc, x), &sc)) return null;
    }
    keep = true;
    return k;
}

/// Probe the loaded head against one-row MLX, warming each GEMV launch shape in the process.
/// A declined shape or a different result leaves the original solo projections enabled.
fn denseHeadAgrees(gpa: std.mem.Allocator, m: *const Model) !bool {
    const l = &m.head_part.lin;
    if (!mlx.streamIsGpu(m.s) or l.s.ctx != null or m.act != .bfloat16 or mlx.mlx_array_dtype(l.w) != m.act) return false;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const x = try probeRows(&sc, dim(l.w, 1));
    const each = try eachRow(&sc, l, x);
    for (2..launch_rows + 1) |n| {
        if (n > gtwin.chunk_rows + 1 and n != launch_rows) continue;
        const y = try sc.keep(try gtwin.linear(sc.s, try sc.slice(x, 0, 0, n), l.w) orelse return false);
        if (!try sameBytes(y, try sc.slice(each, 0, 0, n), &sc)) return false;
    }
    return true;
}

/// Check the first layer's `wo_b` against MLX's one-row words on this GPU and version. Exercise both kernels
/// and the eight-row kernel's second chunk, once partial and once full.
fn twinAgrees(gpa: std.mem.Allocator, m: *const Model, twin: *const dkern.qmv_twin.Twin) !bool {
    const l = &m.layers[0].wo_b;
    if (!isMxfp8(l) or m.act != .bfloat16) return false;
    const k: usize = 4 * dim(l.w, 1);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const x = try probeRows(&sc, k);
    const each = try eachRow(&sc, l, x);
    for ([_]usize{ 4, 8, 9, launch_rows }) |n| {
        const y = try sc.keep(try twin.linear(sc.s, try sc.slice(x, 0, 0, n), l.w, l.s) orelse return false);
        if (!try sameBytes(y, try sc.slice(each, 0, 0, n), &sc)) return false;
    }
    return true;
}

fn sameBytes(a: A, b: A, sc: *Scope) !bool {
    const eq = try sc.keep(blk: {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_equal(&o, try sc.view(a, .uint16), try sc.view(b, .uint16), false, sc.s));
        break :blk o;
    });
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

fn isMxfp8(l: *const dsv41.Lin) bool {
    return l.s.ctx != null and l.b.ctx == null and l.qp.mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32;
}

/// `l` over `x`, a row a request, each row the words `l.apply` gives it alone.
pub fn rowWords(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A, timer: ?*trace.Timer) !A {
    // Put adjacent row tiles of each output in the same grid so they can share cached weights.
    if (dim(x, 0) > launch_rows and isMxfp8(l)) {
        if (m.batch.twin) |*t| if (try t.linear(sc.s, x, l.w, l.s)) |y| return sc.keep(y);
    }
    var ys: [max_rows]A = undefined;
    var i: usize = 0;
    while (cut(dim(x, 0), launch_rows, i)) |r| : (i += 1) {
        const start = trace.startCut(timer);
        const part = try sc.slice(x, 0, r[0], r[1]);
        trace.endCut(timer, start);
        ys[i] = try launchWords(sc, m, l, part);
    }
    const join = trace.startCut(timer);
    defer trace.endCut(timer, join);
    return sc.concat(ys[0..i], 0);
}

fn launchWords(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A) !A {
    if (l.s.ctx == null) {
        if (try gtwin.linear(sc.s, x, l.w)) |y| return sc.keep(y);
    } else if (isMxfp8(l)) if (m.batch.twin) |*t| if (try t.linear(sc.s, x, l.w, l.s)) |y| return sc.keep(y);
    return eachRow(sc, l, x);
}

fn eachRow(sc: *Scope, l: *const dsv41.Lin, x: A) !A {
    var ys: [max_rows]A = undefined;
    const n = dim(x, 0);
    for (ys[0..n], 0..) |*y, k| y.* = try l.apply(sc, try row(sc, x, k));
    return sc.concat(ys[0..n], 0);
}

fn row(sc: *Scope, x: A, k: usize) !A {
    return sc.slice(x, 0, k, k + 1);
}

fn splitRows(sc: *Scope, sp: *const Split, lo: usize, hi: usize) !Split {
    return .{ .pre = try sc.slice(sp.pre, 0, lo, hi), .post = try sc.slice(sp.post, 0, lo, hi), .comb = try sc.slice(sp.comb, 0, lo, hi) };
}

fn joinSplits(sc: *Scope, parts: []const Split) !Split {
    var out: Split = undefined;
    inline for (.{ "pre", "post", "comb" }) |f| {
        var xs: [max_rows]A = undefined;
        for (parts, xs[0..parts.len]) |p, *x| x.* = @field(p, f);
        @field(out, f) = try sc.concat(xs[0..parts.len], 0);
    }
    return out;
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Part `i` of `n` rows cut into near-equal runs of at most `most`; null past the last.
fn cut(n: usize, most: usize, i: usize) ?[2]usize {
    const parts = (n + most - 1) / most;
    return if (i < parts) .{ i * n / parts, (i + 1) * n / parts } else null;
}

/// Sampled steps evaluate a stage's outputs together. Untraced calls leave the graph alone.
pub inline fn waitStage(timer: ?*trace.Timer, gpa: std.mem.Allocator, stage: trace.Stage, xs: anytype) !void {
    if (timer) |t| try evalStage(t, gpa, stage, xs);
}

fn evalStage(t: *trace.Timer, gpa: std.mem.Allocator, stage: trace.Stage, xs: anytype) !void {
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    try dsv41.collectArrays(gpa, &ev, xs);
    if (ev.items.len > 0) try dsv41.evalAll(ev.items);
    t.lap(stage, trace.now());
}

/// What crosses layers in a step: every row of the stream and its mix in one array each (`sp`, one span for the
/// batch), and the picks each row's layers hand down.
const Step = struct {
    slots: usize,
    /// Row k is `states[k]`'s token at position `at[k]`.
    states: []const *State,
    at: []const usize,
    sp: *const dsv41.Spans,
    /// A verify's main rows at each of the drafter's target layers.
    targets: usize = 0,
    main: [8]A = @splat(none),
    /// Set in a step that waits at its stages.
    trace: ?*trace.Timer = null,
    topks: [max_rows]A = @splat(none),
    cands: [max_rows]A = @splat(none),

    /// Count all rows against the region limit, including drafts. A solo verify stays byte-exact.
    fn fewRows(b: *const Step) bool {
        return b.slots > 1 and b.states.len <= dsv41.region_rows;
    }

    fn deinit(b: *Step) void {
        for (b.topks[0..b.states.len], b.cands[0..b.states.len]) |*t, *c| {
            dsv41.hold(t, none);
            dsv41.hold(c, none);
        }
        for (&b.main) |*x| dsv41.hold(x, none);
    }

    /// Row k is about to enter layer `li`'s state: a verify notes what a rewind to that row needs.
    fn enter(b: *const Step, li: usize, k: usize) void {
        const st = b.states[k];
        if (st.verify) |*v| {
            const start = trace.startCut(b.trace);
            v.mark(li, b.at[k] - v.n0, &st.layers[li]);
            trace.endCut(b.trace, start);
        }
    }

    /// Slice each slot's target rows before finish can commit any prefix to its stage windows.
    fn saveMain(b: *const Step, sc: *Scope) !void {
        const all = try sc.concat(b.main[0..b.targets], -1);
        var lo: usize = 0;
        while (lo < b.states.len) {
            const st = b.states[lo];
            const v = &st.verify.?;
            const hi = lo + v.rows;
            if (st.ds.len > 0) dsv41.hold(&v.main, if (v.rows == b.states.len) all else try sc.slice(all, 0, lo, hi));
            lo = hi;
        }
    }

    /// `stage` ends: its arrays `xs` are waited for and the time since the last stage is its own. Nothing in an untraced step.
    fn lap(b: *const Step, stage: trace.Stage, xs: anytype) !void {
        if (b.trace) |t| try evalStage(t, b.states[0].gpa, stage, xs);
    }

    /// The laps of layer `li`'s state work, every request's together: building its graphs (no wait), then each part.
    fn lapStates(b: *const Step, li: usize) !void {
        if (b.trace == null) return;
        try b.lap(.state_graph, .{});
        const N = b.states.len;
        // A slot's final window and pool cover all its rows. The picks below
        // are per row. Avoid asking MLX to wait for the same buffer repeatedly.
        var win: [max_states]dsv41.Ring = undefined;
        var pooled: [max_states]struct { ?dsv41.Rows, ?dsv41.Rows, A, A } = undefined;
        var slots: usize = 0;
        for (b.states, 0..) |st, k| {
            if (k > 0 and st == b.states[k - 1]) continue;
            const ls = &st.layers[li];
            win[slots] = ls.win;
            pooled[slots] = .{ ls.comp, ls.idx_k, ls.pend_kv, ls.pend_gate };
            slots += 1;
        }
        try b.lap(.win, win[0..slots]);
        try b.lap(.compress, pooled[0..slots]);
        try b.lap(.index, .{ b.topks[0..N], b.cands[0..N] });
    }

    fn shared(b: *const Step, k: usize) dsv41.Shared {
        return .{ .topk = b.topks[k], .cand = b.cands[k] };
    }

    fn keep(b: *Step, k: usize, sh: *const dsv41.Shared) void {
        dsv41.hold(&b.topks[k], sh.topk);
        dsv41.hold(&b.cands[k], sh.cand);
    }
};

/// `ids[k]` forwarded at `states[k]`'s end, for each k: the rows' logits `[N, vocab]` f32 in that order (caller frees). N is
/// 1..`max_states`, no state twice; the requests draft no more. After an error the states are not usable: some layers hold the token and some do not.
pub fn step(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32) !A {
    const N = states.len;
    if (N < 1 or N > max_states or ids.len != N) return error.Dsv41BatchWidth;
    for (states, 0..) |st, k| {
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        if (std.mem.indexOfScalar(*State, states[0..k], st) != null) return error.Dsv41BatchState;
    }
    // Only the plain fallback goes through this entry. A one-row member of a group goes through
    // verify, so even a tick with no drafts keeps its stage windows current.
    for (states) |st| st.stopDrafting();
    const timer = if (m.batch.trace) |*t| blk: {
        logTrace(t, N);
        break :blk t.begin(N, trace.now());
    } else null;
    const logits = try run(m, gpa, states, ids, N, timer, null);
    if (m.batch.trace) |*t| {
        t.end(trace.now());
        logTrace(t, N);
    }
    return logits;
}

pub const Block = struct { st: *State, ids: []const u32, law: sampled.Law = .{} };

/// Open one verify per slot. Each caller-owned result covers just its block. Greedy steps supply
/// a greedy_mask (possibly empty) for token ids, drawn by each block's law. Split verifies need full logits.
pub fn verify(m: *Model, gpa: std.mem.Allocator, blocks: []const Block, results: []A, greedy_mask: ?A) !void {
    if (blocks.len == 0 or blocks.len > round.max_slots or blocks.len != results.len) return error.Dsv41BatchWidth;
    var total: usize = 0;
    for (blocks) |block| total += block.ids.len;
    if (total > max_rows) return error.Dsv41BatchWidth;
    if (m.batch.trace) |*t| t.round.verify.lap(.draft_staging, trace.now());
    var states: [max_rows]*State = undefined;
    var ids: [max_rows]u32 = undefined;
    var n: usize = 0;
    const draws = &m.batch.draws;
    draws.begin();
    for (blocks) |block| {
        const st = block.st;
        const rows = block.ids.len;
        if (rows == 0 or rows > verify_rows) return error.Dsv41BatchWidth;
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        if (st.verify != null) return error.Dsv41BatchState;
        const pend = try st.gpa.alloc(A, m.n_layers * rows * 2);
        @memset(pend, none);
        st.verify = .{ .n0 = st.n, .rows = rows, .pend = pend };
        @memset(states[n..][0..rows], st);
        @memcpy(ids[n..][0..rows], block.ids);
        draws.add(block.law, rows);
        n += rows;
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const timer = if (m.batch.trace) |*t| blk: {
        t.round.rows = n;
        t.round.verify.lap(.cut_overhead, trace.now());
        break :blk t.round.timer();
    } else null;
    const all = try sc.keep(try run(m, gpa, states[0..n], ids[0..n], blocks.len, timer, greedy_mask));
    var lo: usize = 0;
    for (blocks, results) |block, *out| {
        const hi = lo + block.ids.len;
        out.* = if (blocks.len == 1) all else try sc.slice(all, 0, lo, hi);
        lo = hi;
    }
    if (timer != null) try dsv41.evalAll(results);
    for (results) |*out| out.* = sc.out(out.*);
}

fn run(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32, slots: usize, timer: ?*trace.Timer, greedy_mask: ?A) !A {
    const N = states.len;
    m.ablation = try .rows(gpa, states);
    defer m.ablation.close(gpa);
    var at: [max_rows]usize = undefined;
    var targets: usize = 0;
    for (at[0..N], states, 0..) |*p, st, k| {
        p.* = if (k > 0 and st == states[k - 1]) at[k - 1] + 1 else st.n;
        if (st.ds.len > 0) targets = m.dspark.?.targets.len;
    }

    // Every request's n-grams off its own history, read and exchanged as one grid.
    const cols: usize = if (m.hash) |*h| h.cols() else 0;
    const eng_ids = try gpa.alloc(u32, N * m.engrams.len * cols);
    defer gpa.free(eng_ids);
    for (states, 0..) |st, k| {
        const mine = try dsv41.engramIds(m, gpa, st, ids[k..][0..1]);
        defer gpa.free(mine);
        @memcpy(eng_ids[k * mine.len ..][0..mine.len], mine);
    }
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    for (m.engrams, tables[0..m.engrams.len]) |*e, *t| t.* = &e.table;
    const prefetch: ?*engram.Prefetch = if (m.engrams.len > 0) try .start(gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = N, .ids = eng_ids }}, cols, N) else null;
    defer if (prefetch) |pf| pf.finish();
    var flight: dsv41.EngramFlight = .{ .layers = m.engrams };
    defer flight.deinit();

    var held: [4]A = @splat(none);
    defer for (&held) |*x| dsv41.hold(x, none);
    var sp = dsv41.spansOf(&held, 1, N, N, 0);
    sp.eng_ids = eng_ids;
    sp.ncols = cols;
    sp.prefetch = prefetch;
    sp.flight = &flight;
    var b: Step = .{ .slots = slots, .states = states, .at = at[0..N], .sp = &sp, .targets = targets, .trace = timer };
    defer b.deinit();
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const emb = try m.embed.rows(&sc, try sc.ints(@ptrCast(ids), &.{ci(N)}), m.act);
        dsv41.hold(&sp.xs[0], try sc.broadcast(try sc.expand(emb, 1), &.{ ci(N), ci(m.cfg.dsv4_hc_mult), ci(m.cfg.hidden_size) }));
        dsv41.hold(&sp.pres[0], try dsv41.onehotPre(&sc, m, N));
    }
    try b.lap(.setup, .{ sp.xs[0], sp.pres[0] });

    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    for (0..m.n_layers) |li| {
        // The prefetch reader is already running. Layer zero can use its own
        // inputs before the packet for layer one becomes available.
        const overlap: Overlap = if (li == 0 and prefetch != null and
            m.engrams.len > 0 and m.engrams[0].layer == 1 and mlx.streamIsGpu(m.s)) m.batch.overlap_engram else .none;
        if (li == 0 and m.batch.audit) m.batch.moved = overlap != .none;
        if (overlap == .none) {
            if (li == 0 and m.batch.audit) m.batch.gather_us = trace.now();
            try sp.sendEngram(li);
        }
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try layer(&sc, m, &b, li, overlap);
        // As one request's step: each layer goes to the GPU as it is built.
        ev.clearRetainingCapacity();
        try ev.appendSlice(gpa, &.{ sp.xs[0], sp.pres[0] });
        for (states, b.topks[0..N], b.cands[0..N], 0..) |st, t, c, k| {
            for ([_]A{ t, c }) |x| if (x.ctx != null) try ev.append(gpa, x);
            if (k + 1 == N or states[k + 1] != st) try dsv41.appendLayerState(gpa, &ev, &st.layers[li]);
        }
        try dsv41.asyncEvalAll(ev.items);
        if (timer) |t| t.lap(.cut_overhead, trace.now());
    }

    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const result = if (greedy_mask) |mask| if (m.batch.draws.sampled)
        try m.batch.draws.pick(&sc, m, try headRows(&sc, m, &b), mask)
    else
        try int8Winners(&sc, m, &b, mask) orelse try dspark.greedyHead(&sc, m, try headRows(&sc, m, &b), mask)
    else
        try dsv41.headJoin(&sc, m, try headRows(&sc, m, &b));
    try dsv41.asyncEvalAll(&.{result});
    try b.lap(.head, result);
    for (states) |st| st.n += 1;
    if (targets > 0) {
        try b.saveMain(&sc);
        if (timer) |t| t.lap(.draft_staging, trace.now());
    }
    return sc.out(result);
}

/// A wide greedy group's winners by the int8 head, or null where it does not serve them.
fn int8Winners(sc: *Scope, m: *Model, b: *const Step, mask: A) !?A {
    const k = m.batch.int8_head orelse return null;
    const w = if (m.head_part.int8) |*w| w else return null;
    if (b.slots < 2 or b.slots > m.batch.group_slots or b.states.len < dkern.int8_head.least) return null;
    const h = try sc.rms(try dsv41.hcCollapse(sc, b.sp.xs[0], b.sp.pres[0]), m.norm, m.cfg.rms_norm_eps);
    const best = try k.best(sc, w, h, mask, m.head_part.lo) orelse return null;
    if (m.batch.audit) dsv41.hold(&m.batch.int8_best, best);
    return try dspark.joinBest(sc, m, try sc.slice(best, 1, 0, 2));
}

/// B3 collapses each request separately, then normalizes and projects the joined rows.
fn headRows(sc: *Scope, m: *const Model, b: *const Step) !A {
    // A wide verify can join its proposals. For plain steps above 16 slots,
    // MLX may choose a different reduction, breaking their exact solo logits.
    const together = (b.slots > 1 and b.slots <= m.batch.group_slots) or
        (b.slots == 1 and m.batch.fast and b.states.len > 1);
    // Collapse along the hidden-copy axis once for the whole step. Each token
    // has its own weights. A batched product can choose a different reduction.
    if (m.batch.fast and together)
        return dsv41.headOf(sc, m, try dsv41.hcCollapse(sc, b.sp.xs[0], b.sp.pres[0]));
    const dense = b.slots == 1 and b.states.len > 1 and m.batch.dense_head_twin;
    var parts: [max_rows]A = undefined;
    const rows = parts[0..b.states.len];
    for (rows, 0..) |*p, k| {
        const start = trace.startCut(b.trace);
        const x = try row(sc, b.sp.xs[0], k);
        const pre = try row(sc, b.sp.pres[0], k);
        trace.endCut(b.trace, start);
        const h = try dsv41.hcCollapse(sc, x, pre);
        p.* = if (together) h else if (dense) try sc.rms(h, m.norm, m.cfg.rms_norm_eps) else try dsv41.headOf(sc, m, h);
    }
    const joined = try sc.concat(rows, 0);
    if (dense) {
        // Keep each row's one-token collapse, norm and reduction. The rows share the head weights.
        const logits = try rowWords(sc, m, &m.head_part.lin, joined, b.trace);
        return dsv41.vocabPad(sc, &m.head_part, logits);
    }
    return if (together) dsv41.headOf(sc, m, joined) else joined;
}

pub fn logTrace(t: *trace.Trace, next: usize) void {
    var buf: [1024]u8 = undefined;
    if (t.due(next)) log.info("{s}\n", .{t.line(&buf)});
}

/// Submit `local`, then wait for the next layer's Engram packet and send it.
fn sendBehind(m: *Model, sp: *const dsv41.Spans, li: usize, local: A, overlap: Overlap) !void {
    try dsv41.asyncEvalAll(&.{local});
    if (m.batch.audit) m.batch.gather_us = trace.now();
    try sp.sendEngram(li);
    if (@import("builtin").is_test) m.batch.overlap_seen = overlap;
}

/// Layer `li` over every request's row: `dsv41.block` with its two sums joined.
fn layer(sc: *Scope, m: *Model, b: *Step, li: usize, overlap: Overlap) !void {
    const ly = &m.layers[li];
    const sp = b.sp;
    const x = try engramIn(sc, m, sp, li, b.trace);
    try b.lap(.span_in, x);
    if (b.targets > 0) if (m.dspark.?.target(li)) |t| {
        // A wide mean preserves the token axis but may choose a different reduction tree.
        if (m.batch.fast and sp.L > 1) {
            dsv41.hold(&b.main[t], try dspark.mainRow(sc, m, x));
        } else {
            var xs: [max_rows]A = undefined;
            for (xs[0..sp.L], 0..) |*o, k| o.* = try dspark.mainRow(sc, m, try row(sc, x, k));
            dsv41.hold(&b.main[t], try sc.concat(xs[0..sp.L], 0));
        }
        try b.lap(.draft_staging, b.main[t]);
    };
    var sa: Split = undefined;
    const ao = try fusedAttention(sc, m, b, li, x, &sa) orelse try rowAttention(sc, m, b, li, x, &sa);
    try b.lap(.attn_out, ao);
    // Keep the gather before the first sum on both ranks. Only local
    // computation may be submitted ahead of the packet wait.
    if (overlap == .attention) try sendBehind(m, sp, li, ao, overlap);
    if (li == 0 and overlap != .experts and m.batch.audit) m.batch.sum_us = trace.now();
    const attended = try ablation.attn(sc, m, li, try dsv41.tpDecodeSum(sc, m, ao));
    try b.lap(.attn_sum, attended);
    const p = try ffnIn(sc, m, li, x, attended, &sa, b.trace);
    try b.lap(.ffn_pre, p);
    const experts = (if (m.batch.moe_nax != null and sp.L > dsv41.tp_moe_cap) try expertRows(sc, m, ly, p[4..7], dkern.moe_nax.max_rows, b.trace) else null) orelse
        try expertRows(sc, m, ly, p[4..7], dsv41.tp_moe_cap, b.trace) orelse
        (if (sp.L > dkern.moe_fp4.max_rows) try expertRows(sc, m, ly, p[4..7], dkern.moe_fp4.max_rows, b.trace) else null) orelse
        (try expertRows(sc, m, ly, p[4..7], 1, b.trace)).?;
    try b.lap(.experts, experts);
    // Both ranks: the layer's first sum, the gather, its second sum. Submitting the experts submits the first sum.
    if (overlap == .experts) {
        try sendBehind(m, sp, li, experts, overlap);
        if (m.batch.audit) m.batch.sum_us = trace.now();
    }
    const mixed = try dsv41.tpDecodeSum(sc, m, experts);
    try b.lap(.moe_sum, mixed);
    dsv41.hold(&sp.xs[0], try dsv41.hcExpand(sc, p[0], mixed, &.{ .pre = p[1], .post = p[2], .comb = p[3] }));
    dsv41.hold(&sp.pres[0], p[1]);
    try b.lap(.hc_expand, sp.xs[0]);
}

/// This rank's experts over every row's normed input, routes and weights `h`, at most `most` rows a launch; null where the
/// fused kernels decline several rows.
fn expertRows(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: *const [3]A, most: usize, timer: ?*trace.Timer) !?A {
    const rows = dim(h[0], 0);
    if (rows <= most and most > 1) return dsv41.moeFused(sc, m, ly, h[0], h[1], h[2]);
    var ys: [max_rows]A = undefined;
    var i: usize = 0;
    while (cut(rows, most, i)) |r| : (i += 1) {
        const start = trace.startCut(timer);
        var part: [3]A = undefined;
        for (h, &part) |x, *o| o.* = try sc.slice(x, 0, r[0], r[1]);
        trace.endCut(timer, start);
        ys[i] = try dsv41.moeFused(sc, m, ly, part[0], part[1], part[2]) orelse
            if (most > 1) return null else try dsv41.moePartial(sc, m, ly, part[0], part[1], part[2]);
    }
    const join = trace.startCut(timer);
    defer trace.endCut(timer, join);
    return try sc.concat(ys[0..i], 0);
}

/// The stream entering layer `li`, its Engram write in it (`dsv41.spanIn`).
fn engramIn(sc: *Scope, m: *const Model, sp: *const dsv41.Spans, li: usize, timer: ?*trace.Timer) !A {
    for (m.engrams, 0..) |*e, ek| if (e.layer == li) {
        const rows = try sc.reshape(try dsv41.prefetchedEngram(sc, sp, e, ek, 0), &.{ ci(sp.L), -1 });
        const x = try sc.astype(rows, m.act);
        const wide = if (m.batch.engram_wide) try engram_wide.project(sc, &e.wkv, x) else null;
        return dsv41.engramGate(sc, m, e.qk, sp.xs[0], wide orelse try rowWords(sc, m, &e.wkv, x, timer));
    };
    return sp.xs[0];
}

/// B3's two compiled regions. The query latent also feeds the indexer. Keep the existing
/// profile buckets for attention input and query projection.
const Queries = struct { h: A, q: A, kv: A, qr: A };

fn qRows(sc: *Scope, m: *const Model, b: *const Step, li: usize, x: A, sa: *Split) !?Queries {
    if (!b.fewRows() and !(m.batch.fast and b.slots > 1)) return null;
    var a: [4]A = undefined;
    try dsv41.runRegion(sc, m, li, .attn_in, &.{ x, b.sp.pres[0] }, &a);
    try b.lap(.in_proj, a);
    sa.* = .{ .pre = a[0], .post = a[1], .comb = a[2] };
    var q: [3]A = undefined;
    try dsv41.runRegion(sc, m, li, .q_rows, &.{a[3]}, &q);
    // Submit the first local projections while the CPU prepares the slots' positions.
    if (li == 0 and m.batch.fast and b.slots > 1 and mlx.streamIsGpu(sc.s)) try dsv41.asyncEvalAll(&q);
    return .{ .h = a[3], .q = q[0], .kv = q[1], .qr = q[2] };
}

/// The compiled projections leave the window, compressor and indexer to this step.
/// Take every RoPE position from the owning request.
pub fn projectRows(sc: *Scope, m: *Model, li: usize, at: []const usize, q: Queries, rows: []dsv41.FusedRows, timer: ?*trace.Timer) !void {
    _ = try projectBlock(sc, m, li, at, q, rows, timer, false);
}

/// An index layer's product over the round's rows: `rowWords`, or MLX's own over all of them with `wide_proj`.
fn indexRows(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A, timer: ?*trace.Timer) !A {
    if (m.batch.wide_proj != null and dim(x, 0) >= dkern.wide_proj.least) return l.apply(sc, x);
    return rowWords(sc, m, l, x, timer);
}

fn projectBlock(sc: *Scope, m: *Model, li: usize, at: []const usize, q: Queries, rows: []dsv41.FusedRows, timer: ?*trace.Timer, grouped: bool) !dsv41.FusedRows {
    const ly = &m.layers[li];
    const pos = try positions(sc, at);
    const fwd = dsv41.ropeFor(m, li).fwd;
    const heads = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, q.q, fwd, pos, 1, null, null);
    const kv = try dsv41.kvRowOn(sc, m, m.batch.kv_row.?, ly, fwd, q.kv, pos);
    var comp: ?A = null;
    if (ly.comp) |*cw| {
        if (ly.ratio == 1) {
            comp = try indexRows(sc, m, &cw.wkv, q.h, timer);
        } else {
            const h = try sc.astype(q.h, .float32);
            comp = if (dsv41.denseF32xServes(&cw.wkv, h)) try dsv41.denseF32xRows(sc, m, &cw.wkv, h) else try eachRow(sc, &cw.wkv, h);
        }
    }
    var iw: ?A = null;
    var iq: ?A = null;
    if (ly.idx) |*idx| {
        iw = try indexRows(sc, m, &idx.weights_proj, q.h, timer);
        const y = try indexRows(sc, m, &idx.wq_b, q.qr, timer);
        const z = try sc.reshape(y, &.{ ci(at.len), ci(m.cfg.dsv4_index_n_heads), ci(m.cfg.dsv4_index_head_dim) });
        iq = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, z, m.rope_yarn.fwd, pos, 1, .fp4_ue8m0, .float32);
    }
    const split = trace.startCut(timer);
    defer trace.endCut(timer, split);
    const all: dsv41.FusedRows = .{ .q = heads, .kv = kv, .comp = comp, .iw = iw, .iq = iq };
    try splitProjections(sc, rows, all, grouped);
    return all;
}

/// A grouped launch reads the query block directly and writes each slot's window once.
/// Only a declined attention launch needs individual query views.
fn splitProjections(sc: *Scope, rows: []dsv41.FusedRows, all: dsv41.FusedRows, grouped: bool) !void {
    for (rows, 0..) |*o, k| o.* = .{
        .q = if (grouped) none else try row(sc, all.q, k),
        .kv = if (grouped) none else try row(sc, all.kv, k),
        .comp = if (all.comp) |c| try row(sc, c, k) else null,
        .iw = if (all.iw) |c| try row(sc, c, k) else null,
        .iq = if (all.iq) |c| try row(sc, c, k) else null,
    };
}

fn queryRow(sc: *Scope, rw: dsv41.FusedRows, qblock: ?A, k: usize) !A {
    return if (rw.q.ctx != null) rw.q else row(sc, qblock.?, k);
}

const max_projection_runs = (max_rows + dkern.max_rows - 1) / dkern.max_rows;

fn projectionLimit(slots: usize) usize {
    return if (slots > 1) max_rows else dkern.max_rows;
}

/// Keep draft blocks on their original short launches.
pub fn fusedProjections(sc: *Scope, m: *Model, ly: *const dsv41.Layer, at: []const usize, x: A, pre: A, sa: *Split, out: []dsv41.FusedRows, timer: ?*trace.Timer) !?[]const dsv41.FusedRows {
    return projectRuns(sc, m, ly, at, x, pre, sa, out, timer, dkern.max_rows);
}

/// Multi-request steps tile over all rows inside each projection. A solo verify
/// keeps the same near-equal cuts it had before tiling.
fn projectRuns(sc: *Scope, m: *Model, ly: *const dsv41.Layer, at: []const usize, x: A, pre: A, sa: *Split, out: []dsv41.FusedRows, timer: ?*trace.Timer, most: usize) !?[]const dsv41.FusedRows {
    const kp = &(m.dec.in_proj orelse return null);
    const kq = m.dec.wq_b orelse return null;
    var sas: [max_projection_runs]Split = undefined;
    var ins: [max_projection_runs]dkern.in_proj.Out = undefined;
    var i: usize = 0;
    while (cut(at.len, most, i)) |r| : (i += 1) {
        const lo, const hi = r;
        const start = trace.startCut(timer);
        const pos = try positions(sc, at[lo..hi]);
        const xr = if (at.len <= most) x else try sc.slice(x, 0, lo, hi);
        const pr = if (at.len <= most) pre else try sc.slice(pre, 0, lo, hi);
        trace.endCut(timer, start);
        const a = try dkern.in_proj.run(sc, kp, m, ly, xr, pr) orelse return null;
        const w = try dkern.wq_b.run(sc, m, kq, ly, a.qa, a.kv, a.z, pos) orelse return null;
        ins[i] = a;
        sas[i] = w.sa;
        out[i] = .{ .q = w.q, .kv = w.kv_row, .comp = a.comp, .iw = a.iw, .iq = w.q_idx };
    }
    try waitStage(timer, sc.a, .in_proj, ins[0..i]);
    try waitStage(timer, sc.a, .wq_b, .{ out[0..i], sas[0..i] });
    sa.* = if (i == 1) sas[0] else try joinSplits(sc, sas[0..i]);
    if (timer) |t| t.lap(.cut_overhead, trace.now());
    return out[0..i];
}

/// This rank's attention output. No state moves until all projection kernels have accepted the layer.
fn fusedAttention(sc: *Scope, m: *Model, b: *Step, li: usize, x: A, sa: *Split) !?A {
    const N = b.states.len;
    var rows: [max_rows]dsv41.FusedRows = undefined;
    // Keep the solo reductions where the fused kernels serve the layer. Small
    // differences in the latent also feed the quantized index queries.
    var solo: ?dsv41.FusedRows = null;
    var joined: ?dsv41.FusedRows = null;
    const grouped = b.slots > 1 and m.batch.users != null;
    var launches: [max_projection_runs]dsv41.FusedRows = undefined;
    const runs = if (m.batch.fast and b.slots > 1) null else try projectRuns(sc, m, &m.layers[li], b.at, x, b.sp.pres[0], sa, &launches, b.trace, projectionLimit(b.slots));
    if (runs) |parts| {
        const start = trace.startCut(b.trace);
        defer trace.endCut(b.trace, start);
        if (parts.len == 1) {
            joined = parts[0];
            if (b.slots == 1 and N > 1) solo = parts[0];
        }
        var lo: usize = 0;
        for (parts) |part| {
            const hi = lo + dim(part.q, 0);
            // A solo block already writes the full window and reads the full
            // queries. Materialize individual queries only if soloOut declines.
            const block_qkv = (grouped and joined != null) or (m.batch.fast and solo != null);
            try splitProjections(sc, rows[lo..hi], part, block_qkv);
            lo = hi;
        }
    } else {
        const q = try qRows(sc, m, b, li, x, sa) orelse return null;
        joined = try projectBlock(sc, m, li, b.at, q, rows[0..N], b.trace, grouped);
        try b.lap(.wq_b, joined.?);
    }
    const first = b.states[0];
    const fresh = if (solo) |run_rows| try dsv41.writeWindow(sc, m, &first.layers[li], run_rows.kv, b.at[0]) else null;
    var pooled = if (solo) |*run_rows| try dsv41.poolVerify(sc, m, first, li, run_rows) else false;
    var reads: [max_rows]dsv41.FusedReads = undefined;
    for (b.states, rows[0..N], reads[0..N], 0..) |st, *rw, *rd, k| {
        var sh = b.shared(k);
        if (grouped and (k == 0 or st != b.states[k - 1])) {
            const count = if (st.verify) |v| v.rows else 1;
            pooled = false;
            if (joined) |block| {
                // All positions of a slot are consecutive and the grouped
                // read is clipped to each token's own visible key count.
                const kv = try sc.slice(block.kv, 0, k, k + count);
                try st.layers[li].win.write(kv, b.at[k], sc.s);
                if (count > 1) if (block.comp) |comp| {
                    var mine = block;
                    mine.comp = try sc.slice(comp, 0, k, k + count);
                    pooled = try dsv41.poolVerify(sc, m, st, li, &mine);
                };
            } else try writeWindow(sc, &st.layers[li].win, b.at[k], rows[k..][0..count]);
        }
        if (!pooled) b.enter(li, k);
        rd.* = if (grouped or solo != null) try dsv41.fusedPicks(sc, m, st, li, rw, b.at[k], 1, &sh, pooled) else try dsv41.fusedReads(sc, m, st, li, rw, b.at[k], &sh);
        b.keep(k, &sh);
    }
    try b.lapStates(li);
    if (solo) |run_rows| if (try soloOut(sc, m, b, li, run_rows.q, fresh, reads[0..N])) |ao| return ao;
    const qblock = if (joined) |j| j.q else null;
    if (try joinedOut(sc, m, b, li, rows[0..N], reads[0..N], qblock)) |ao| return ao;
    var ys: [max_rows]A = undefined;
    for (ys[0..N], b.states, 0..) |*y, st, k| {
        rows[k].q = try queryRow(sc, rows[k], qblock, k);
        y.* = try dsv41.fusedAttnOut(sc, m, st, li, &rows[k], b.at[k], reads[k]);
    }
    return try sc.concat(ys[0..N], 0);
}

/// A ring has a full verify block of slack. Even after the last write the first query
/// still sees its entire window. The kernel stops at each row's own position.
fn writeWindow(sc: *Scope, win: *dsv41.Ring, p0: usize, rows: []const dsv41.FusedRows) !void {
    var kv: [verify_rows]A = undefined;
    for (rows, kv[0..rows.len]) |rw, *k| k.* = rw.kv;
    try win.write(try sc.concat(kv[0..rows.len], 0), p0, sc.s);
}

/// A query's split boundaries depend on its pick width. Never pad to join unequal widths.
/// At equal widths each query keeps its picks, and the last cache contains every earlier prefix.
fn soloOut(sc: *Scope, m: *const Model, b: *const Step, li: usize, q: A, fresh: ?dkern.attn.Fresh, reads: []const dsv41.FusedReads) !?A {
    const ka = m.dec.attn orelse return null;
    const ly = &m.layers[li];
    if (m.batch.wo_a == null or !isMxfp8(&ly.wo_a)) return null;
    const last = reads[reads.len - 1];
    const width = pickWidth(last);
    var picks: [dkern.max_rows]A = undefined;
    for (reads, 0..) |rd, k| {
        if (pickWidth(rd) != width) return null;
        picks[k] = rd.topk;
    }
    const ids = if (width > 0) try sc.concat(picks[0..reads.len], 0) else none;
    const win = b.states[0].layers[li].win;
    const p = try dsv41.tailPartials(sc, m, ka, q, win, fresh, last.comp, ids, b.at[0], dsv41.attnScale(m)) orelse return null;
    // Speed mode permits the consecutive kernel to round the merged heads
    // to BF16 before the matrix unit projection. Its positions start at b.at[0].
    if (m.batch.fast and reads.len >= 4) if (m.dec.wo_a) |kw| {
        try waitStage(b.trace, sc.a, .attn, p);
        if (try dkern.wo_a.apply(sc, m, ly, kw, ly.rope(m).inv, try positions(sc, b.at), p.acc, p.m, p.l)) |oa| {
            try waitStage(b.trace, sc.a, .wo_a, oa);
            if (reads.len == wob.rows) if (m.batch.solo_wo_b) |k| {
                if (try k.apply(sc, &ly.wo_b, oa)) |out| return out;
            };
            return try ly.wo_b.apply(sc, oa);
        }
    };
    return fusedOutput(sc, m, ly, b.at, &.{p}, b.trace);
}

fn pickWidth(rd: dsv41.FusedReads) usize {
    return if (rd.comp.ctx == null) 0 else dim(rd.topk, 1);
}

/// Group only adjacent rows of the same pick width. A transition from no picks to
/// compressed keys may occur in the middle of a slot.
fn attentionParts(sc: *Scope, m: *Model, b: *const Step, li: usize, rows: []const dsv41.FusedRows, reads: []const dsv41.FusedReads, qblock: ?A, parts: []dkern.attn.Partials) !?[]const dkern.attn.Partials {
    const ka = m.dec.attn orelse return null;
    const scale = dsv41.attnScale(m);
    var lo: usize = 0;
    var n: usize = 0;
    while (lo < rows.len) : (n += 1) {
        const picks = dkern.attn.picks(reads[lo]);
        if (b.slots > 1 and dkern.attn.servesPicks(picks)) if (m.batch.users) |ku| {
            var users: [dkern.attn.USERS]dkern.attn.User = undefined;
            var count: usize = 0;
            var hi = lo;
            while (count < users.len and hi < rows.len and dkern.attn.picks(reads[hi]) == picks) : (count += 1) {
                const st = b.states[hi];
                const start = hi;
                hi += 1;
                while (hi < rows.len and b.states[hi] == st and dkern.attn.picks(reads[hi]) == picks) hi += 1;
                users[count] = .{ .win = st.layers[li].win, .p0 = b.at[start], .reads = reads[start..hi] };
            }
            if (hi > lo + 1) {
                const q = if (qblock) |all| try sc.slice(all, 0, lo, hi) else blk: {
                    var qs: [dkern.attn.USERS * verify_rows]A = undefined;
                    for (rows[lo..hi], qs[0 .. hi - lo]) |rw, *x| x.* = rw.q;
                    break :blk try sc.concat(qs[0 .. hi - lo], 0);
                };
                if (try dkern.attn.usersPartials(sc, ku, m, q, users[0..count], scale, if (b.states.len > 32) m.batch.splits else dkern.attn.MAX_SPLITS)) |p| {
                    const logged = &m.batch.users_logged[@intFromBool(picks > 0)];
                    if (!logged.*) {
                        log.info("[dsv41_tp] grouped attention engaged slots={d} rows={d} picks={d}\n", .{ count, hi - lo, picks });
                        logged.* = true;
                    }
                    parts[n] = p;
                    lo = hi;
                    continue;
                }
            }
        };
        const rd = reads[lo];
        parts[n] = try dsv41.tailPartials(sc, m, ka, try queryRow(sc, rows[lo], qblock, lo), b.states[lo].layers[li].win, rd.fresh, rd.comp, rd.topk, b.at[lo], scale) orelse return null;
        lo += 1;
    }
    return parts[0..n];
}

fn joinedOut(sc: *Scope, m: *Model, b: *const Step, li: usize, rows: []const dsv41.FusedRows, reads: []const dsv41.FusedReads, qblock: ?A) !?A {
    const fast = m.batch.fast and b.slots > 1;
    const few = b.fewRows() or fast;
    if (!few and m.batch.wo_a == null) return null;
    var buf: [max_rows]dkern.attn.Partials = undefined;
    const ready = try attentionParts(sc, m, b, li, rows, reads, qblock, buf[0..b.states.len]);
    // The solo MXFP8 kernel keeps the merged heads in f32 through inverse RoPE
    // and sums wo_a in head order. A BF16 merge can change the next index picks.
    const ly = &m.layers[li];
    if (!fast) if (ready) |parts| if (try fusedOutput(sc, m, ly, b.at, parts, b.trace)) |out| return out;
    if (!few) return null;
    var runs: [max_rows]A = undefined;
    if (ready) |parts| return try attnOutRows(sc, m, b, li, try mergeHeads(sc, m, li, b.at, parts, &runs));
    // Even when a split kernel declines, only the scores and inverse RoPE are per request.
    const heads = runs[0..b.states.len];
    for (heads, b.states, b.at, rows, reads, 0..) |*o, st, n, rw, rd, k|
        o.* = try dsv41.attnDecode(sc, m, ly, try queryRow(sc, rw, qblock, k), st.layers[li].win, rd.comp, rd.topk, n, dsv41.attnScale(m), dsv41.ropeFor(m, li).inv);
    return try attnOutRows(sc, m, b, li, heads);
}

/// B3's grouped wo_a and wo_b take every row, even across changes of split count.
fn attnOutRows(sc: *Scope, m: *const Model, b: *const Step, li: usize, runs: []const A) !A {
    const heads = try sc.concat(runs, 0);
    try b.lap(.attn, heads);
    var ao: [1]A = undefined;
    try dsv41.runRegion(sc, m, li, .attn_out, &.{heads}, &ao);
    return ao[0];
}

fn positions(sc: *Scope, at: []const usize) !A {
    var offsets: [max_rows]i32 = undefined;
    for (at, offsets[0..at.len]) |n, *o| o.* = ci(n);
    return sc.ints(offsets[0..at.len], &.{ci(at.len)});
}

fn splitEnd(parts: []const dkern.attn.Partials, lo: usize, limit: usize) usize {
    var hi = lo + 1;
    while (hi < parts.len and hi - lo < limit and parts[hi].splits == parts[lo].splits) hi += 1;
    return hi;
}

fn joinParts(sc: *Scope, parts: []const dkern.attn.Partials) ![3]A {
    var joined: [3]A = undefined;
    inline for (.{ "acc", "m", "l" }, &joined) |f, *j| {
        var xs: [dsv41.region_rows]A = undefined;
        for (parts, xs[0..parts.len]) |p, *o| o.* = @field(p, f);
        j.* = try sc.concat(xs[0..parts.len], 0);
    }
    return joined;
}

/// The paired kernel takes device pointers. MLX binds arrays with fewer than
/// eight elements as constant pointers, so keep the original merge in that case.
fn pairRows(parts: []const dkern.attn.Partials) ?usize {
    if (parts.len != 2 or parts[0].splits != parts[1].splits) return null;
    const shape = mlx.getShape(parts[0].acc);
    if (shape.len != 4 or shape[1] < 8 or shape[2] != parts[0].splits) return null;
    var n: usize = 0;
    for (parts) |p| {
        const dims = mlx.getShape(p.acc);
        if (dims.len != 4 or dims[0] <= 0 or !std.mem.eql(c_int, dims[1..], shape[1..])) return null;
        if (mlx.mlx_array_dtype(p.acc) != .float32) return null;
        for ([_]A{ p.m, p.l }) |a| {
            if (mlx.mlx_array_dtype(a) != .float32 or !std.mem.eql(c_int, mlx.getShape(a), dims[0..3])) return null;
        }
        n += @intCast(dims[0]);
    }
    return n;
}

/// Inverse-rotate the heads at each request's own position. Only the merge needs equal split counts.
/// The paired kernel takes a wider group two blocks at a time: the caller joins the merged heads, a fraction of the FP32 partials.
pub fn mergeHeads(sc: *Scope, m: *const Model, li: usize, at: []const usize, parts: []const dkern.attn.Partials, runs: []A) ![]const A {
    var n: usize = 0;
    var lo: usize = 0;
    var pos: usize = 0;
    while (lo < parts.len) : (n += 1) {
        if (m.batch.split_merge) |kernel| if (pairRows(parts[lo..@min(parts.len, lo + 2)])) |count| {
            const a = parts[lo];
            const b = parts[lo + 1];
            const meta = try positions(sc, at[pos..][0..count]);
            runs[n] = try dsv41.attnMergeBlocks(sc, m, kernel, &m.layers[li], .{ a.acc, a.m, a.l }, .{ b.acc, b.m, b.l }, a.splits, meta, dsv41.ropeFor(m, li).inv);
            lo += 2;
            pos += count;
            continue;
        };
        const hi = splitEnd(parts, lo, dsv41.region_rows);
        const joined = try joinParts(sc, parts[lo..hi]);
        const count = dim(joined[0], 0);
        runs[n] = try dsv41.attnMergeOn(sc, m, m.batch.merge.?, &m.layers[li], joined, parts[lo].splits, try positions(sc, at[pos..][0..count]), dsv41.ropeFor(m, li).inv);
        lo = hi;
        pos += count;
    }
    std.debug.assert(pos == at.len);
    return runs[0..n];
}

/// Charge the FP32 merge, inverse RoPE and wo_a once. The caller ends attn_out after wo_b.
pub fn fusedOutput(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, at: []const usize, parts: []const dkern.attn.Partials, timer: ?*trace.Timer) !?A {
    const kw = m.batch.wo_a orelse return null;
    if (!isMxfp8(&ly.wo_a)) return null;
    try waitStage(timer, sc.a, .attn, parts);
    const oa = try joinedWoA(sc, m, ly, kw, at, parts, timer) orelse return null;
    try waitStage(timer, sc.a, .wo_a, oa);
    return try rowWords(sc, m, &ly.wo_b, oa, timer);
}

/// Merge adjacent rows with the same split count. Each has its own inverse RoPE position.
pub fn joinedWoA(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, kw: dkern.wo_a.Kernel, at: []const usize, parts: []const dkern.attn.Partials, timer: ?*trace.Timer) !?A {
    var oas: [max_rows]A = undefined;
    var n: usize = 0;
    var lo: usize = 0;
    var pos: usize = 0;
    while (lo < parts.len) {
        const start = trace.startCut(timer);
        var count = dim(parts[lo].acc, 0);
        var hi = lo + 1;
        while (hi < parts.len and parts[hi].splits == parts[lo].splits) : (hi += 1) {
            const next = dim(parts[hi].acc, 0);
            if (hi - lo >= dsv41.region_rows or count + next > dkern.wo_a.grid_rows) break;
            count += next;
        }
        const joined = try joinParts(sc, parts[lo..hi]);
        trace.endCut(timer, start);
        // Each grid shares the weight rows across independent eight-row tiles.
        var off: usize = 0;
        while (off < count) : (n += 1) {
            const cut_start = trace.startCut(timer);
            const end = @min(count, off + dkern.wo_a.grid_rows);
            var piece = joined;
            if (count > dkern.wo_a.grid_rows) for (&piece) |*x| {
                x.* = try sc.slice(x.*, 0, off, end);
            };
            const offsets = try positions(sc, at[pos + off .. pos + end]);
            trace.endCut(timer, cut_start);
            oas[n] = try dkern.wo_a.apply(sc, m, ly, kw, ly.rope(m).inv, offsets, piece[0], piece[1], piece[2]) orelse return null;
            off = end;
        }
        lo = hi;
        pos += count;
    }
    std.debug.assert(pos == at.len);
    const join = trace.startCut(timer);
    defer trace.endCut(timer, join);
    return try sc.concat(oas[0..n], 0);
}

/// `fusedAttention` where the fused kernels decline: each request's row through the one-row step's compiled stretches.
fn rowAttention(sc: *Scope, m: *Model, b: *Step, li: usize, x: A, sa: *Split) !A {
    var ys: [max_rows]A = undefined;
    var sas: [max_rows]Split = undefined;
    const N = b.states.len;
    for (b.states, ys[0..N], sas[0..N], 0..) |st, *y, *s, k| {
        var a: [4]A = undefined; // the attention's pre, post, comb; its input
        try dsv41.runRegion(sc, m, li, .attn_in, &.{ try row(sc, x, k), try row(sc, b.sp.pres[0], k) }, &a);
        s.* = .{ .pre = a[0], .post = a[1], .comb = a[2] };
        var sh = b.shared(k);
        b.enter(li, k);
        y.* = try dsv41.attentionPart(sc, m, st, li, a[3], b.at[k], &sh, null);
        b.keep(k, &sh);
    }
    sa.* = try joinSplits(sc, sas[0..N]);
    return sc.concat(ys[0..N], 0);
}

fn useWideHc(k: *const Kernels, n: usize) bool {
    return k.fast and k.wide_hc and n > dsv41.region_rows and n <= 128;
}

test "dsv41_tp batch: wide FFN mix requires fast mode, opt-in and 17 to 128 rows" {
    var k: Kernels = .{};
    for ([_]bool{ false, true }) |fast| for ([_]bool{ false, true }) |enabled| {
        k.fast = fast;
        k.wide_hc = enabled;
        for (0..max_rows + 1) |n| try std.testing.expectEqual(fast and enabled and n >= 17 and n <= 128, useWideHc(&k, n));
    };
}

/// Keep the lone step's fused launch. From two rows use the compiled region, whose gate sums each row on its own.
/// A wide group's routes over the normed rows `h`, voted on where it has a rule.
fn wideRoutes(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: A, rule: ?expert_vote.Rule, draft: bool) !dsv41.Routes {
    const logits = try dsv41.gateRows(sc, m, ly, h);
    const own = try dsv41.routeFrom(sc, m, ly, logits);
    const r = rule orelse return own;
    const kern = m.batch.vote orelse return own;
    expert_vote.note(dim(h, 0), r, m.tp.rank, draft);
    return dsv41.routeOn(sc, kern, .of(m, ly), logits, .{ .picks = own.idx, .rule = r });
}

/// This rank's experts over a draft group's rows `h`, routed and launched as the trunk's; null where the group is too
/// narrow, too wide, or the setting is off.
pub fn draftExperts(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: A) !?A {
    const N = dim(h, 0);
    const d = m.batch.draft_experts;
    const kf = m.dec.moe_fp4 orelse return null;
    const nax = m.batch.moe_nax orelse return null;
    if (!d.on or !dkern.moe_nax.servesDraft(N)) return null;
    const r = try wideRoutes(sc, m, ly, h, d.rule orelse if (m.batch.votes.best > 0) m.batch.votes.rule(N) else null, true);
    return dkern.moe_nax.fused(sc, m, kf, nax, ly, h, r.idx, r.wts, &m.tp_units[N - 1]);
}

pub fn ffnIn(sc: *Scope, m: *const Model, li: usize, x: A, ao: A, sa: *const Split, timer: ?*trace.Timer) ![7]A {
    const N = dim(x, 0);
    var out: [7]A = undefined;
    if (N == 1) {
        try dsv41.ffnPre(sc, m, li, x, ao, sa, &out);
        return out;
    }
    if (N > dsv41.region_rows and mlx.streamIsGpu(sc.s)) {
        // A wide stage otherwise rebuilds each expanded row for every mix.
        // On the aligned Flash shape the wide mix visits each lane in the same order.
        const ly = &m.layers[li];
        const pf = if (useWideHc(&m.batch, N))
            try dsv41.hcExpandNormFused(sc, m, x, ao, sa, sa.pre, &ly.hc_ffn, ly.ffn_norm)
        else
            try dsv41.hcStage(sc, m, x, .{ .y = ao, .sp = sa }, sa.pre, &ly.hc_ffn, ly.ffn_norm);
        const r = try wideRoutes(sc, m, ly, pf.h, if (m.batch.votes.best > 0 and dkern.moe_nax.serves(N)) m.batch.votes.rule(N) else null, false);
        return .{ pf.x1, pf.sp.pre, pf.sp.post, pf.sp.comb, pf.h, r.idx, r.wts };
    }
    const most = dsv41.region_rows;
    const runs = (max_rows + most - 1) / most;
    var parts: [runs][7]A = undefined;
    var i: usize = 0;
    while (cut(N, most, i)) |r| : (i += 1) {
        const lo, const hi = r;
        const start = trace.startCut(timer);
        const xr = if (N <= most) x else try sc.slice(x, 0, lo, hi);
        const ar = if (N <= most) ao else try sc.slice(ao, 0, lo, hi);
        const sr = if (N <= most) sa.* else try splitRows(sc, sa, lo, hi);
        trace.endCut(timer, start);
        try dsv41.runRegion(sc, m, li, .ffn_pre, &.{ xr, ar, sr.pre, sr.post, sr.comb }, &parts[i]);
    }
    if (i == 1) return parts[0];
    const join = trace.startCut(timer);
    defer trace.endCut(timer, join);
    for (&out, 0..) |*o, j| {
        var xs: [runs]A = undefined;
        for (parts[0..i], xs[0..i]) |p, *v| v.* = p[j];
        o.* = try sc.concat(xs[0..i], 0);
    }
    return out;
}

test "dsv41_tp batch: merging attention heads stops at the limit or a change of splits" {
    var parts: [16]dkern.attn.Partials = undefined;
    for (&parts) |*p| p.splits = 2;
    for ([_]usize{ 2, 3, 8, 9, 16 }) |n| {
        const hi = splitEnd(parts[0..n], 0, dkern.wo_a.lone_rows);
        try std.testing.expectEqual(@min(n, 8), hi);
        if (hi < n) try std.testing.expectEqual(n, splitEnd(parts[0..n], hi, dkern.wo_a.lone_rows));
    }
    try std.testing.expectEqual(16, splitEnd(&parts, 0, dsv41.region_rows));
    parts[5].splits = 1;
    try std.testing.expectEqual(5, splitEnd(&parts, 0, dkern.wo_a.lone_rows));
    try std.testing.expectEqual(6, splitEnd(&parts, 5, dkern.wo_a.lone_rows));
    try std.testing.expectEqual(14, splitEnd(&parts, 6, dkern.wo_a.lone_rows));
}

/// Count calls at a region boundary and echo the first argument in up to seven outputs.
const RegionProbe = struct {
    fn call(out: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
        const calls: *usize = @ptrCast(@alignCast(payload.?));
        calls.* += 1;
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        if (mlx.mlx_vector_array_get(&x, in, 0) != 0) return -1;
        const ys: [7]A = @splat(x);
        out.* = mlx.mlx_vector_array_new_data(&ys, ys.len);
        return 0;
    }
};

test "dsv41_tp batch: the compiled fallback runs attn_in and q_rows once for 2 through 16 plain or group rows" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.batch = .{};
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.regions = &regions;
    var calls: [2]usize = undefined;
    for ([_]dsv41.Region{ .attn_in, .q_rows }, &calls) |kind, *count|
        regions[0].fns[@backingInt(kind)] = mlx.mlx_closure_new_func_payload(&RegionProbe.call, count, null);
    defer for (regions[0].fns) |f| {
        if (f.ctx != null) _ = mlx.mlx_closure_free(f);
    };
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    const states: [max_states]*State = @splat(&st);
    var ids: [max_states]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = ci(i);
    for (1..max_states + 1) |n| {
        calls = .{ 0, 0 };
        const x = try sc.ints(ids[0..n], &.{ci(n)});
        var held: [4]A = @splat(x);
        const sp = dsv41.spansOf(&held, 1, n, n, 0);
        var b: Step = .{ .slots = n, .states = states[0..n], .sp = &sp, .at = undefined };
        var sa: Split = undefined;
        const got = try qRows(&sc, &m, &b, 0, x, &sa);
        const few = n >= 2 and n <= 16;
        try t.expectEqual(few, got != null);
        for (calls) |count| try t.expectEqual(@as(usize, @intFromBool(few)), count);
        if (got) |q| for ([_]A{ sa.pre, sa.post, sa.comb, q.h, q.q, q.kv, q.qr }) |y| {
            try t.expectEqual(n, dim(y, 0));
            try t.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
        };
        st.verify = .{ .n0 = 0, .rows = n, .pend = &.{} };
        b.slots = 1;
        try t.expect(try qRows(&sc, &m, &b, 0, x, &sa) == null);
        if (n >= 2) {
            b.slots = 2;
            try t.expectEqual(few, try qRows(&sc, &m, &b, 0, x, &sa) != null);
        }
        st.verify = null;
    }
}

test "dsv41_tp batch: the compiled attn_out fallback projects all heads in one call across split boundaries" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.batch = .{};
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.regions = &regions;
    var calls: usize = 0;
    const f = mlx.mlx_closure_new_func_payload(&RegionProbe.call, &calls, null);
    defer _ = mlx.mlx_closure_free(f);
    regions[0].fns[@backingInt(dsv41.Region.attn_out)] = f;
    var ids: [16]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = ci(i);
    const states: [16]*State = undefined;
    for (2..17) |n| {
        calls = 0;
        const b: Step = .{ .slots = n, .states = states[0..n], .sp = undefined, .at = undefined };
        const first = try sc.ints(ids[0..1], &.{1});
        const rest = try sc.ints(ids[1..n], &.{ci(n - 1)});
        const y = try attnOutRows(&sc, &m, &b, 0, &.{ first, rest });
        try t.expectEqual(1, calls);
        try dsv41.evalAll(&.{y});
        try t.expectEqual(n, dim(y, 0));
        try t.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
    }
}

test "dsv41_tp batch: one head product for plain steps and wide grouped verification, preserving row order and vocabulary padding" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    // Row i selects column i. The three logits of the last shard are padded to four
    // for the gather, so the shape [rows, 3] identifies the actual head product.
    const d = 64;
    var x: [max_states][d]f32 = @splat(@splat(0));
    for (&x, 0..) |*r, i| r[i] = 1;
    const stream = try sc.keep(mlx.mlx_array_new_data(&x, &[_]c_int{ max_states, 1, d }, 3, .float32));
    const pre = try sc.ones(&.{ max_states, 1 }, .float32);
    var m: Model = undefined;
    m.batch = .{};
    m.cfg.rms_norm_eps = 0;
    m.norm = try sc.ones(&.{d}, .float32);
    const w = try sc.reshape(try sc.astype(try sc.arange(0, 3 * d), .float32), &.{ 3, d });
    m.head_part = .{ .lin = .{ .w = w }, .lo = 4, .hi = 7, .rows = 4, .size = 2 };
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    const states: [max_states]*State = @splat(&st);
    for ([_]usize{ 0, 1, 2 }) |verify_slots| {
        const limit = if (verify_slots == 1) @as(usize, verify_rows) else max_states;
        for (@max(1, verify_slots)..limit + 1) |n| {
            if (verify_slots != 0) st.verify = .{ .n0 = 0, .rows = n / verify_slots, .pend = &.{} };
            var held = [_]A{ try sc.slice(stream, 0, 0, n), try sc.slice(pre, 0, 0, n), none, none };
            const sp = dsv41.spansOf(&held, 1, n, n, 0);
            const b: Step = .{ .slots = if (verify_slots == 0) n else verify_slots, .states = states[0..n], .sp = &sp, .at = undefined };
            var step_sc = Scope.init(t.allocator, s);
            defer step_sc.deinit();
            const y = try headRows(&step_sc, &m, &b);
            const width = if (verify_slots == 2 or (verify_slots == 0 and n <= 16)) n else 1;
            var products: usize = 0;
            for (step_sc.items.items) |a| {
                const shape = mlx.getShape(a);
                if (shape.len != 2 or shape[1] != 3 or shape[0] == d) continue;
                try t.expectEqual(ci(width), shape[0]);
                products += 1;
            }
            try t.expectEqual(n / width, products);
            try t.expectEqualSlices(c_int, &.{ ci(n), 4 }, mlx.getShape(y));
            try dsv41.evalAll(&.{y});
            if (n > 1 and n <= 16) {
                m.batch.fast = true;
                defer m.batch.fast = false;
                const z = try headRows(&step_sc, &m, &b);
                try dsv41.evalAll(&.{z});
                try t.expectEqualSlices(c_int, mlx.getShape(y), mlx.getShape(z));
                try t.expectEqualSlices(f32, mlx.mlx_array_data_float32(y).?[0 .. n * 4], mlx.mlx_array_data_float32(z).?[0 .. n * 4]);
            }
            const data = mlx.mlx_array_data_float32(y).?;
            for (0..n) |i| {
                for (0..3) |j| try t.expectApproxEqAbs(@as(f32, @floatFromInt(8 * (j * d + i))), data[4 * i + j], 0.001);
                try t.expectEqual(0, data[4 * i + 3]);
            }
        }
    }
}

test "dsv41_tp batch: CPU fallback runs ffn_pre once per cut up to a full verify group" {
    // Count calls at the region boundary on CPU. Echo the stream in all seven outputs.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.dec = .{};
    var layers: [1]dsv41.Layer = undefined;
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.layers = &layers;
    m.regions = &regions;
    var calls: usize = 0;
    const f = mlx.mlx_closure_new_func_payload(&RegionProbe.call, &calls, null);
    defer _ = mlx.mlx_closure_free(f);
    m.regions[0].fns[@backingInt(dsv41.Region.ffn_pre)] = f;
    var ids: [max_rows]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    for (2..max_rows + 1) |n| {
        if (n > max_states and n != 33 and n != 79 and n != max_rows) continue;
        calls = 0;
        const x = try sc.ints(ids[0..n], &.{ci(n)});
        const ys = try ffnIn(&sc, &m, 0, x, x, &.{ .pre = x, .post = x, .comb = x }, null);
        try std.testing.expectEqual((n + 15) / 16, calls);
        try dsv41.evalAll(&ys);
        for (ys) |y| {
            try std.testing.expectEqual(n, dim(y, 0));
            try std.testing.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
        }
    }
}

test "dsv41_tp batch: a step's rows are cut into near-equal runs, every row in one" {
    const t = std.testing;
    for (1..max_rows + 1) |n| for ([_]usize{ 1, 3, 6, 8 }) |most| {
        var at: usize = 0;
        var i: usize = 0;
        while (cut(n, most, i)) |r| : (i += 1) {
            try t.expectEqual(at, r[0]);
            try t.expect(r[1] > r[0] and r[1] - r[0] <= most);
            at = r[1];
        }
        try t.expectEqual(n, at);
    };
}

extern "c" fn _mlx_array_is_available(res: *bool, x: A) c_int;

test "dsv41_tp trace: a stage's arrays are evaluated in a traced step only" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var st: State = .{ .gpa = std.testing.allocator, .layers = &.{} };
    var t: trace.Timer = .{};
    for ([_]?*trace.Timer{ null, &t }) |tr| {
        const b: Step = .{ .slots = 1, .states = &.{&st}, .at = &.{0}, .sp = undefined, .trace = tr };
        const x = try sc.add(try sc.f(1), try sc.f(2));
        try b.lap(.experts, .{ @as([]const A, &.{x}), @as(?A, null) });
        var ready = false;
        try mlx.check(_mlx_array_is_available(&ready, x));
        try std.testing.expectEqual(tr != null, ready);
    }
}

test "dsv41_tp group: pooling marks and target rows start over at each slot" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.s = s;
    m.act = .float32;
    m.n_layers = 1;
    m.cfg = .{ .head_dim = 4, .sliding_window = 4 };
    var stages: [1]dsv41.Layer = undefined;
    m.dspark = .{ .stages = &stages, .targets = &.{0}, .block = 3, .trained = 3, .heads = undefined };
    var a = try dsv41.initState(&m, t.allocator);
    defer a.deinit();
    var b = try dsv41.initState(&m, t.allocator);
    defer b.deinit();
    const states = [_]*State{ &a, &a, &a, &b, &b };
    var batch_step: Step = .{ .slots = 2, .states = &states, .at = &.{ 12, 13, 14, 5, 6 }, .targets = 1, .sp = undefined };
    defer batch_step.deinit();
    const main = try sc.ints(&.{ 11, 12, 13, 41, 42 }, &.{ 5, 1 });
    dsv41.hold(&batch_step.main[0], main);
    for ([_]*State{ &a, &b }, [_]usize{ 12, 5 }, [_]usize{ 3, 2 }) |st, pos, rows| {
        const pend = try t.allocator.alloc(A, 2 * rows);
        @memset(pend, none);
        st.verify = .{ .n0 = pos, .rows = rows, .pend = pend };
        st.n = pos + rows;
    }
    for (states, 0..) |st, k| {
        dsv41.hold(&st.layers[0].pend_kv, try sc.i(ci(k + 1)));
        batch_step.enter(0, k);
    }
    try batch_step.saveMain(&sc);
    for ([_]*State{ &a, &b }, [_][]const i32{ &.{ 11, 12, 13 }, &.{ 41, 42 } }, [_]usize{ 2, 1 }) |st, want, keep| {
        const x = st.verify.?.main;
        try mlx.check(mlx.mlx_array_eval(x));
        try t.expectEqualSlices(i32, want, mlx.mlx_array_data_int32(x).?[0..want.len]);
        // The real stage projection is Metal-only. Check the restored pooling state on CPU.
        dsv41.hold(&st.verify.?.main, none);
        try st.settle(&m, keep);
        var value: i32 = undefined;
        try mlx.check(mlx.mlx_array_item_int32(&value, st.layers[0].pend_kv));
        try t.expectEqual(if (st == &a) @as(i32, 3) else 5, value);
    }
}

test "dsv41_tp batch: verify experts run in full or balanced 64-row parts independently of product cuts" {
    const t = std.testing;
    try t.expectEqual(64, dsv41.tp_moe_cap);
    for ([_]usize{ 5, 16, 17, 48, 64, 65, 96, 129, 256 }) |n| {
        var i: usize = 0;
        var end: usize = 0;
        while (cut(n, dsv41.tp_moe_cap, i)) |r| : (i += 1) {
            try t.expectEqual(end, r[0]);
            try t.expect(r[1] - r[0] <= 64);
            try t.expect(r[1] - r[0] >= @min(n, 32));
            end = r[1];
        }
        try t.expectEqual((n + 63) / 64, i);
        try t.expectEqual(n, end);
    }
}

test "dsv41_tp batch: a grouped ring write retains every proposal's causal window across wrap and rewind" {
    const t = std.testing;
    const window = 8;
    const cap = window + verify_rows;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const old = try sc.reshape(try sc.arange(0, cap), &.{ cap, 1 });
    var ring: dsv41.Ring = .{ .buf = sc.out(old), .cap = cap, .width = 1 };
    defer _ = mlx.mlx_array_free(ring.buf);
    const start = cap - 2;
    var rows: [verify_rows]dsv41.FusedRows = undefined;
    for (&rows, 0..) |*rw, i| rw.kv = try sc.ints(&.{ci(start + i + 100)}, &.{ 1, 1 });
    try writeWindow(&sc, &ring, start, &rows);
    for (0..verify_rows) |i| {
        const lo = start + i + 1 - window;
        const got = try ring.read(&sc, lo, lo + window);
        try dsv41.evalAll(&.{got});
        for (0..window) |k| try t.expectEqual(ci(if (lo + k < start) lo + k else lo + k + 100), mlx.mlx_array_data_int32(got).?[k]);
    }
    const next = start + 3;
    rows[0].kv = try sc.ints(&.{-1}, &.{ 1, 1 });
    try writeWindow(&sc, &ring, next, rows[0..1]);
    const got = try ring.read(&sc, next + 1 - window, next + 1);
    try dsv41.evalAll(&.{got});
    try t.expectEqualSlices(i32, &.{ 18, 19, 20, 21, 122, 123, 124, -1 }, mlx.mlx_array_data_int32(got).?[0..window]);
}

test "wide trunk projections take every position in one pass and leave solo cuts alone" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var at: [max_rows]usize = undefined;
    for (&at, 0..) |*p, i| p.* = (i % verify_rows) + (i / verify_rows) * 317;
    const pos = try positions(&sc, &at);
    try dsv41.evalAll(&.{pos});
    const got = mlx.mlx_array_data_int32(pos).?;
    for (at, 0..) |p, i| try t.expectEqual(ci(p), got[i]);
    for ([_]usize{ 7, 16, 64, 68, max_rows }) |n| {
        try t.expectEqual([2]usize{ 0, n }, cut(n, projectionLimit(round.max_slots), 0).?);
        try t.expect(cut(n, projectionLimit(round.max_slots), 1) == null);
    }
    try t.expectEqual(dkern.max_rows, projectionLimit(1));
}

test "dsv41_tp solo dense head: GEMV supports the release shard and a short last rank" {
    const t = std.testing;
    const d = 5120;
    for ([_]usize{ 64640, 64639 }) |n| {
        const plan = gtwin.plan(n, d);
        for (2..verify_rows + 1) |rows| {
            const v = gtwin.served(plan, n, d, rows);
            try t.expectEqual(@min(rows, gtwin.chunk_rows), v.nr);
            const tile = gtwin.tiled(plan, n, v) orelse return error.UnsupportedHeadShape;
            try t.expectEqual(plan.sn, tile.sn);
            try t.expectEqual(plan.bn, tile.bn);
            try t.expectEqual(plan.tn, tile.tn);
        }
    }
}

test "dsv41_tp solo dense head: Metal verify matches single-row MLX products bitwise through padding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    defer gtwin.deinit();
    const t = std.testing;
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const d = 5120;
    // Keep the release shape's MLX tiling with a smaller resident weight.
    const real: usize = 4096;
    const width = real + 1;
    const base = try probeRows(&sc, d);
    const w = try sc.reshape(try sc.broadcast(try sc.expand(base, 0), &.{ real / launch_rows, launch_rows, d }), &.{ real, d });
    try dsv41.evalAll(&.{w});
    var m: Model = undefined;
    m.s = s;
    m.act = .bfloat16;
    m.cfg.rms_norm_eps = 1e-5;
    m.norm = try sc.ones(&.{d}, .bfloat16);
    m.head_part = .{ .lin = .{ .w = w }, .lo = width, .hi = width + real, .rows = width, .size = 2 };
    m.batch = .{ .dense_head_twin = try denseHeadAgrees(t.allocator, &m) };
    try t.expect(m.batch.dense_head_twin);
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    const states: [verify_rows]*State = @splat(&st);
    const stream = try sc.expand(base, 1);
    const pre = try sc.ones(&.{ verify_rows, 1 }, .float32);
    var held = [_]A{ stream, pre, none, none };
    var ref: [verify_rows]A = undefined;
    for (&ref, 0..) |*r, k| {
        const h = try dsv41.hcCollapse(&sc, try row(&sc, stream, k), try row(&sc, pre, k));
        r.* = try dsv41.headOf(&sc, &m, h);
    }
    const gold = try sc.concat(&ref, 0);
    for ([_]usize{ 2, 5, 6, 8, 9, verify_rows }) |n| {
        const sp = dsv41.spansOf(&held, 1, n, n, 0);
        const b: Step = .{ .slots = 1, .states = states[0..n], .sp = &sp, .at = undefined };
        const got = try headRows(&sc, &m, &b);
        try t.expectEqualSlices(c_int, &.{ ci(n), width }, mlx.getShape(got));
        try t.expect(try sameBytes(got, try sc.slice(gold, 0, 0, n), &sc));
    }
}

test "grouped projections keep index rows and recover exact queries on fallback" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const x = try sc.reshape(try sc.arange(0, 12), &.{ 4, 3 });
    const all: dsv41.FusedRows = .{ .q = x, .kv = x, .comp = x, .iw = x, .iq = x };
    var rows: [4]dsv41.FusedRows = undefined;
    for ([_]bool{ true, false }) |grouped| {
        const before = sc.items.items.len;
        try splitProjections(&sc, &rows, all, grouped);
        try t.expectEqual(rows.len * @as(usize, if (grouped) 3 else 5), sc.items.items.len - before);
        for (rows, 0..) |rw, k| {
            const q = try queryRow(&sc, rw, if (grouped) x else null, k);
            for ([_]A{ q, rw.iw.?, rw.iq.?, rw.comp.? }) |a| {
                try mlx.check(mlx.mlx_array_eval(a));
                try t.expectEqualSlices(i32, &.{ ci(k * 3), ci(k * 3 + 1), ci(k * 3 + 2) }, mlx.mlx_array_data_int32(a).?[0..3]);
            }
        }
    }
}

test "dsv41_tp solo speed: deferred queries recover each row without slicing keys" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const x = try sc.slice(try probeRows(&sc, 8), 0, 0, wob.rows);
    var rs: [wob.rows]dsv41.FusedRows = undefined;
    try splitProjections(&sc, &rs, .{ .q = x, .kv = x, .comp = x, .iw = null, .iq = null }, true);
    for (rs, 0..) |r, i| {
        try std.testing.expect(r.q.ctx == null and r.kv.ctx == null);
        const q = try queryRow(&sc, r, x, i);
        try std.testing.expect(try sameBytes(q, r.comp.?, &sc));
    }
}

test "dsv41_tp solo wo_b: require packed MXFP8 on both axes with no affine bias" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const w = try sc.zeros(&.{ wob.outputs, wob.inputs / 4 }, .uint32);
    const scales = try sc.zeros(&.{ wob.outputs, wob.inputs / 32 }, .uint8);
    try dsv41.evalAll(&.{ w, scales });
    var l: dsv41.Lin = .{ .w = w, .s = scales, .qp = .{ .group_size = 32, .bits = 8, .mode = .mxfp8 } };
    try std.testing.expect(wob.serves(&l));
    l.b = scales;
    try std.testing.expect(!wob.serves(&l));
    l.b = none;
    l.qp.group_size = 64;
    try std.testing.expect(!wob.serves(&l));
    l.qp.group_size = 32;
    l.w = try sc.slice(w, 0, 0, wob.outputs - 1);
    try std.testing.expect(!wob.serves(&l));
    l.w = w;
    l.s = try sc.slice(scales, 1, 0, wob.inputs / 32 - 1);
    try std.testing.expect(!wob.serves(&l));
}

test "dsv41_tp solo wo_b: Metal matches MLX on six rows and declines five" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = std.testing.allocator;
    var sc = Scope.init(a, s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(41);
    const codes = try a.alloc(u8, wob.outputs * wob.inputs);
    defer a.free(codes);
    rnd.random().bytes(codes);
    for (codes) |*c| c.* &= 0xbf;
    const w = try sc.keep(mlx.mlx_array_new_data(codes.ptr, &.{ wob.outputs, wob.inputs / 4 }, 2, .uint32));
    @memset(codes[0 .. wob.outputs * wob.inputs / 32], 120);
    const scales = try sc.keep(mlx.mlx_array_new_data(codes.ptr, &.{ wob.outputs, wob.inputs / 32 }, 2, .uint8));
    var layers: [1]dsv41.Layer = undefined;
    layers[0].wo_b = .{ .w = w, .s = scales, .qp = .{ .group_size = 32, .bits = 8, .mode = .mxfp8 } };
    var m: Model = undefined;
    m.s = s;
    m.layers = &layers;
    m.act = .bfloat16;
    const k = try checkedWoB(a, &m) orelse return error.SixRowWoBMismatch;
    defer k.deinit();
    const x = try sc.slice(try probeRows(&sc, wob.inputs), 0, 0, 5);
    try std.testing.expect(try k.apply(&sc, &layers[0].wo_b, x) == null);
}

test "dsv41_tp paired attention merge requires matching FP32 partials" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const Part = dkern.attn.Partials;
    var parts: [2]Part = undefined;
    for (&parts, [_]c_int{ 3, 5 }) |*p, n| p.* = .{
        .acc = try sc.zeros(&.{ n, 16, 8, 512 }, .float32),
        .m = try sc.ones(&.{ n, 16, 8 }, .float32),
        .l = try sc.ones(&.{ n, 16, 8 }, .float32),
        .splits = 8,
    };
    try t.expectEqual(@as(?usize, 8), pairRows(&parts));
    try t.expect(pairRows(parts[0..1]) == null);
    try t.expect(pairRows(&(parts ++ [_]Part{parts[0]})) == null);
    var bad = parts;
    bad[1].splits = 4;
    try t.expect(pairRows(&bad) == null);
    bad = parts;
    bad[1].m = parts[0].m;
    try t.expect(pairRows(&bad) == null);
    bad = parts;
    bad[1].l = try sc.astype(bad[1].l, .bfloat16);
    try t.expect(pairRows(&bad) == null);
    bad = parts;
    bad[1].acc = try sc.slice(bad[1].acc, 1, 0, 8);
    try t.expect(pairRows(&bad) == null);
}

test "dsv41_tp grouped attention: fewer splits give the same heads within rounding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    for ([_]usize{ 512, 0 }) |picks| try checkFewSplits(picks);
}

/// 32 requests of four rows with a 128-row window each and `picks` picks a row. DSV41TP_SPLIT_BENCH=1 also times attention
/// and merge together at 64, 96 and 128 rows.
fn checkFewSplits(picks: usize) !void {
    const t = std.testing;
    const slots = 32;
    const each = 4;
    const caps = [_]usize{ dkern.attn.MAX_SPLITS, 5, 2, 1 };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(merge);
    const pair = try buildSplitMerge();
    defer _ = mlx.mlx_fast_metal_kernel_free(pair);
    const kern = try dkern.attn.buildUsers();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    var ly: [1]dsv41.Layer = undefined;
    ly[0].sink = try sc.ones(&.{ 1, 32, 1 }, .float32);
    var m: Model = undefined;
    m.n_layers = 1;
    m.layers = &ly;
    m.act = .bfloat16;
    m.cfg.sliding_window = 128;
    m.cfg.dsv4_compress_ratios[0] = 0;
    m.cfg.dsv4_rope_head_dim = 64;
    m.rope_plain.inv = try sc.astype(try sc.arange(1, 33), .float32);
    m.batch = .{ .merge = merge, .split_merge = pair };

    var rnd: std.Random.DefaultPrng = .init(61);
    const Draw = struct {
        fn normal(scope: *Scope, r: std.Random, shape: []const c_int) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const v = try t.allocator.alloc(f32, n);
            defer t.allocator.free(v);
            for (v) |*x| x.* = r.floatNorm(f32);
            const x = try scope.astype(try scope.keep(mlx.mlx_array_new_data(v.ptr, shape.ptr, @intCast(shape.len), .float32)), .bfloat16);
            try dsv41.evalAll(&.{x});
            return x;
        }
    };
    const cap = m.cfg.sliding_window + dsv41.RING_SLACK;
    const pool = 1024;
    const q = try Draw.normal(&sc, rnd.random(), &.{ slots * each, 32, 512 });
    var reads: [slots * each]dsv41.FusedReads = undefined;
    var users: [slots]dkern.attn.User = undefined;
    var at: [slots * each]usize = undefined;
    for (&users, 0..) |*u, i| {
        const block = reads[i * each ..][0..each];
        u.* = .{ .win = .{ .buf = try Draw.normal(&sc, rnd.random(), &.{ ci(cap), 512 }), .cap = cap, .width = 512 }, .p0 = 5000 + 97 * i, .reads = block };
        const comp = if (picks > 0) try Draw.normal(&sc, rnd.random(), &.{ pool, 512 }) else none;
        for (block, 0..) |*rd, r| {
            at[i * each + r] = u.p0 + r;
            rd.* = .{ .fresh = null, .comp = comp };
            var ids: [512]i32 = undefined;
            const step_ = pool / ids.len;
            for (&ids, 0..) |*o, k| o.* = @intCast(k * step_ + rnd.random().uintLessThan(usize, step_));
            if (picks > 0) {
                rd.topk = try sc.ints(ids[0..picks], &.{ 1, ci(picks) });
                try dsv41.evalAll(&.{rd.topk});
            }
        }
    }
    const Run = struct {
        fn heads(scope: *Scope, model: *const Model, k: mlx.mlx_fast_metal_kernel, query: A, all: []const dkern.attn.User, positions_: []const usize, most: usize) !A {
            var parts: [slots / dkern.attn.USERS]dkern.attn.Partials = undefined;
            const n = all.len / dkern.attn.USERS;
            const rows = dkern.attn.USERS * each;
            for (parts[0..n], 0..) |*o, i|
                o.* = try dkern.attn.usersPartials(scope, k, model, try scope.slice(query, 0, i * rows, (i + 1) * rows), all[i * dkern.attn.USERS ..][0..dkern.attn.USERS], 0.0442, most) orelse return error.UsersDeclined;
            var runs: [slots / dkern.attn.USERS]A = undefined;
            return scope.concat(try mergeHeads(scope, model, 0, positions_[0 .. n * rows], parts[0..n], &runs), 0);
        }
    };
    var out: [caps.len]A = undefined;
    for (&out, caps) |*o, most| o.* = try sc.astype(try Run.heads(&sc, &m, kern, q, &users, &at, most), .float32);
    try dsv41.evalAll(&out);
    const size = slots * each * 32 * 512;
    const want = mlx.mlx_array_data_float32(out[0]).?[0..size];
    var top: f32 = 0;
    for (want) |v| top = @max(top, @abs(v));
    for (out[1..], caps[1..]) |o, most| {
        var off: f32 = 0;
        for (want, mlx.mlx_array_data_float32(o).?[0..size]) |a, b| off = @max(off, @abs(a - b));
        // Two BF16 steps at the largest head value.
        t.expect(top > 0 and off <= top / 64) catch |err| {
            std.debug.print("{d} picks, at most {d} splits: off by {d} of {d}\n", .{ picks, most, off, top });
            return err;
        };
    }
    if (std.c.getenv("DSV41TP_SPLIT_BENCH") == null) return;
    for ([_]usize{ 16, 24, 32 }) |n| {
        const reps = 8;
        var us: [caps.len][11]i64 = undefined;
        for (0..us[0].len) |i| for (0..caps.len) |j| {
            const arm = (i + j) % caps.len;
            var tmp = Scope.init(std.heap.c_allocator, s);
            defer tmp.deinit();
            var ys: [reps]A = undefined;
            const start = trace.now();
            // One after the other, as layers run: each launch reads the one before.
            var x = try tmp.slice(q, 0, 0, n * each);
            for (&ys) |*y| {
                y.* = try Run.heads(&tmp, &m, kern, x, users[0..n], &at, caps[arm]);
                x = y.*;
            }
            try dsv41.evalAll(&.{x});
            us[arm][i] = trace.now() - start;
        };
        for (caps, &us) |most, *v| {
            std.mem.sort(i64, v, {}, std.sort.asc(i64));
            std.debug.print("[splits] picks={d} rows={d} most={d} us a layer: median {d} min {d} max {d}\n", .{ picks, n * each, most, @divTrunc(v[5], reps), @divTrunc(v[0], reps), @divTrunc(v[10], reps) });
        }
    }
}

test "dsv41_tp paired attention merge: Metal matches concatenation bitwise across unequal blocks and position resets" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    try checkPairedMerge(.{ 3, 8, 29, 24 }, 4, 8, 41);
    // Compare the full pair with both split counts seen in grouped verification.
    try checkPairedMerge(.{ 32, 32, 32, 32 }, 4, 8, 42);
    try checkPairedMerge(.{ 31, 33, 24, 40 }, 8, 4, 43);
    try checkPairedMerge(.{ 1, 63, 63, 1 }, 4, 8, 44);
    try checkPairedMerge(.{ 31, 29, 30, 31 }, 8, 4, 45);
    // Four blocks of one split count, a group of 32 requests: two pairs against one concatenation.
    try checkPairedMerge(.{ 32, 32, 32, 32 }, 4, 4, 46);
    try checkPairedMerge(.{ 3, 40, 24, 29 }, 8, 8, 47);
}

fn checkPairedMerge(rows: [4]usize, sa: usize, sb: usize, seed: u64) !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const kernel = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    const pair = try buildSplitMerge();
    defer _ = mlx.mlx_fast_metal_kernel_free(pair);
    var ly: [1]dsv41.Layer = undefined;
    ly[0].sink = try sc.ones(&.{ 1, 32, 1 }, .float32);
    var m: Model = undefined;
    m.n_layers = 1;
    m.layers = &ly;
    m.act = .bfloat16;
    m.cfg.dsv4_compress_ratios[0] = 0;
    m.cfg.dsv4_rope_head_dim = 64;
    m.rope_plain.inv = try sc.astype(try sc.arange(1, 33), .float32);
    var positions_buf: [128]usize = undefined;
    const at = positions_buf[0 .. rows[0] + rows[1] + rows[2] + rows[3]];
    for (at, 0..) |*p, i| p.* = if (i % 8 == 0) 0 else (997 * i + 41) % 32768;
    var rnd: std.Random.DefaultPrng = .init(seed);
    // Two pairs of blocks. Different split counts force two merges, so the
    // second pair must read a suffix of the positions, after the first pair.
    var parts: [4]dkern.attn.Partials = undefined;
    for (&parts, rows, [_]usize{ sa, sa, sb, sb }) |*p, n, splits| {
        const size = n * 32 * splits;
        const vals = try t.allocator.alloc(u32, size * 512);
        defer t.allocator.free(vals);
        rnd.random().bytes(std.mem.sliceAsBytes(vals));
        // Finite signed FP32 inputs, distributed across multiple exponents.
        for (vals) |*v| v.* = (v.* & 0x83ffffff) | 0x3c000000;
        const shape = [_]c_int{ ci(n), 32, ci(splits), 512 };
        const acc = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &shape, 4, .float32));
        for (vals[0..size], 0..) |*v, i| {
            if (i % 7 == 0) v.* = @bitCast(-std.math.inf(f32));
        }
        const mx = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &shape, 3, .float32));
        for (vals[0..size], 0..) |*v, i| v.* = if (i % 7 == 0) 0 else v.* & 0x7fffffff;
        const total = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &shape, 3, .float32));
        p.* = .{ .acc = acc, .m = mx, .l = total, .splits = ci(splits) };
    }
    m.batch = .{ .merge = kernel };
    var gold: [4]A = undefined;
    const ref = try mergeHeads(&sc, &m, 0, at, &parts, &gold);
    try t.expectEqual(@as(usize, if (sa == sb) 1 else 2), ref.len);
    m.batch.split_merge = pair;
    var paired: [4]A = undefined;
    const got = try mergeHeads(&sc, &m, 0, at, &parts, &paired);
    try t.expectEqual(2, got.len);
    for (got, [_]c_int{ ci(rows[0] + rows[1]), ci(rows[2] + rows[3]) }) |y, n| try t.expectEqualSlices(c_int, &.{ n, 32, 512 }, mlx.getShape(y));
    try t.expect(try sameBytes(try sc.concat(ref, 0), try sc.concat(got, 0), &sc));
    // An odd block at the end takes the original merge, whose join of one block copies nothing.
    if (sa == sb) {
        const three = rows[0] + rows[1] + rows[2];
        const odd = try mergeHeads(&sc, &m, 0, at[0..three], parts[0..3], &paired);
        try t.expectEqual(2, odd.len);
        try t.expect(try sameBytes(try sc.slice(ref[0], 0, 0, three), try sc.concat(odd, 0), &sc));
    }
    if (std.c.getenv("DSV41TP_MERGE_BENCH") == null or (seed != 42 and seed != 46)) return;
    const width: usize = if (sa == sb) 4 else 2;
    for (0..4 / width) |block| {
        const batch = parts[width * block ..][0..width];
        const reps = 8;
        var samples: [2][11]i64 = undefined;
        for (0..samples[0].len) |i| for (0..2) |j| {
            const arm = (i + j) % 2;
            m.batch.split_merge = if (arm == 0) null else pair;
            var tmp = Scope.init(std.heap.c_allocator, s);
            defer tmp.deinit();
            var out: [reps]A = undefined;
            const start = trace.now();
            for (&out) |*o| {
                var runs: [4]A = undefined;
                o.* = try tmp.concat(try mergeHeads(&tmp, &m, 0, at[0 .. 32 * width], batch, &runs), 0);
            }
            try dsv41.evalAll(&out);
            samples[arm][i] = trace.now() - start;
        };
        std.debug.print("\n[merge] splits={d} rows={d} reps={d} concat={any} paired={any}\n", .{ batch[0].splits, 32 * width, reps, samples[0], samples[1] });
    }
}
