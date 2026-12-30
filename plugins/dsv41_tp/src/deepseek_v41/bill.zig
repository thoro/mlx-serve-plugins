//! DeepSeek-V4.1's memory bill: its compressed caches per token, the keys a prefill query reads, and the prompt
//! pass's working set (`dsv41_mod.prefillBytes`).
//! copied_from: mlx-serve src/plugins/deepseek_v41/bill.zig at 60ae12c3 (trimmed).

const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const cfg_mod = @import("config.zig");
const dsv41_mod = @import("deepseek_v41.zig");
const forms = @import("round_forms.zig");
const trial = @import("trial.zig");
const kit = @import("mlx_serve");
const system = kit.system;
const int8_head = @import("decode/int8_head.zig");

const PREFILL_RUNTIME_FLOOR_BYTES = @import("mlx_serve").bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES;

/// The ranks of every load: the plugin refuses any other tensor group.
const ranks = 2;

const copies: u16 = forms.bit(.heads_blocks) | forms.bit(.nib);

const Copies = struct {
    heads_blocks: u64,
    nib: u64,

    fn of(c: *const cfg_mod.Config, drafts: bool) Copies {
        const trunk = @as(u64, c.num_hidden_layers) * c.num_experts;
        const stages = if (drafts) @as(u64, c.dsparkStages()) * c.dsv41_dspark_experts else 0;
        // Gate, up and down each have one scale per 32 weights, two scales per byte.
        return .{
            .nib = 3 *| (trunk +| stages) *| c.hidden_size *| c.moe_intermediate_size / 64,
            .heads_blocks = dsv41_mod.denseKeepBytes(c).heads_blocks,
        };
    }

    fn supported(c: *const cfg_mod.Config, drafts: bool) Copies {
        var costs = of(c, drafts);
        if (!int8_head.available()) costs.heads_blocks = 0;
        if (!kit.mlx_device.naxAvailable()) costs.nib = 0;
        return costs;
    }

    fn bytes(self: Copies, mask: u16) u64 {
        const heads = if (mask & forms.bit(.heads_blocks) != 0) self.heads_blocks else 0;
        return heads +| if (mask & forms.bit(.nib) != 0) self.nib else 0;
    }

    fn fit(self: Copies, mask: u16, base: u64, available: u64, comptime whole: bool) u16 {
        var allowed = mask;
        for ([_]forms.Form{ .heads_blocks, .nib }) |f| {
            if (self.bytes(allowed & forms.bit(f)) == 0) continue;
            const total = base +| self.bytes(allowed);
            // Mirror the host's tensorShare and loadRequirementBytes. The worker checks its actual resident bytes.
            const local = if (whole) total / ranks + total / 10 else total;
            const need = local +| @min(local / 8, 6 << 30) +| (1 << 30);
            if (need <= available) break;
            allowed &= ~forms.bit(f);
        }
        return allowed;
    }
};

/// The codes of the trunk's `wo_a` in blocks, a byte a weight.
fn outBlocks(c: *const cfg_mod.Config) u64 {
    return @as(u64, c.num_hidden_layers) * c.num_attention_heads * c.head_dim * c.dsv4_o_lora_rank;
}

/// What a trial's load holds beside the forms' copies. It is not left out for want of memory: a trial without it would compare nothing.
fn trialBytes(c: *const cfg_mod.Config) u64 {
    return if (trial.asked() and int8_head.available()) outBlocks(c) else 0;
}

fn availableBytes(active: u64) u64 {
    const proc = system.getProcAvailableMemBytes();
    const ram = active +| if (proc != 0) proc else system.getLoadAvailableMemBytes();
    const gpu = system.deviceWorkingSet();
    return if (gpu != 0) @min(ram, gpu) else ram;
}

/// The host may rebill a load without accelerators to meet its resident cap.
fn accelerators(settings: []const u8) bool {
    const parsed = std.json.parseFromSlice(struct { accel: bool = true }, std.heap.page_allocator, settings, .{ .ignore_unknown_fields = true }) catch return true;
    defer parsed.deinit();
    return parsed.value.accel;
}

pub fn withCopies(c: *cfg_mod.Config, drafts: bool, settings: []const u8, weights: u64) u64 {
    const base = weights +| trialBytes(c);
    var plan = c.dsv41_round_forms orelse forms.Plan.read();
    const costs = Copies.supported(c, drafts);
    plan.allowed = if (accelerators(settings)) costs.fit(plan.requested, base, availableBytes(0), true) else plan.requested & ~copies;
    c.dsv41_round_forms = plan;
    return base +| costs.bytes(plan.allowed);
}

fn restrict(allowed: u16) void {
    inline for (.{ forms.Form.heads_blocks, forms.Form.nib }) |f| {
        if (forms.on(f) and allowed & forms.bit(f) == 0)
            kit.log.warn("[dsv41_tp] {t} left out on this Mac to fit the load in memory\n", .{f});
    }
    forms.use(forms.current() & allowed);
}

pub fn admit(allowed: u16, settings: []const u8) void {
    restrict(if (accelerators(settings)) allowed else allowed & ~copies);
}

/// A worker may have had no preflight. Recheck both Macs after all required weights are resident.
pub fn fitLocal(c: *const cfg_mod.Config, drafts: bool) void {
    if (forms.current() & copies == 0) return;
    const costs = Copies.supported(c, drafts);
    if (costs.bytes(forms.current()) == 0) return;
    var active: usize = 0;
    if (kit.mlx.mlx_get_active_memory(&active) != 0) return restrict(~copies);
    restrict(costs.fit(forms.current(), active +| trialBytes(c), availableBytes(active), false));
}

/// A prompt pass's working set (`dsv41_mod.prefillBytes`) on one rank of the pack `whole` describes. A step may hold a
/// whole prompt, which the plugin reads in chunks of its own.
pub fn prefillAt(whole: *const cfg_mod.Config, seq: u64, chunk: u64) u64 {
    const c = dsv41_mod.rankConfig(whole, ranks);
    return dsv41_mod.prefillBytes(&c, kvPerToken(&c), seq, @min(chunk, dsv41_mod.prompt_chunk), PREFILL_RUNTIME_FLOOR_BYTES);
}

/// The plugin cuts a prompt itself (`dsv41_mod.chunkEnd`), whatever the launch asks for. Without these the host bills a
/// prompt it hands over whole as one chunk, by the in-tree model's formula.
pub const passes: abi.PassHooks = .{ .widest = &widest, .chunk = &chunkRows };

fn widest(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    _ = .{ p, budget, context, explicit, ladder };
    return dsv41_mod.prompt_chunk;
}

fn chunkRows(p: *const abi.Parsed, rows: u64, pinned: u32) callconv(.c) u32 {
    _ = .{ p, pinned };
    return @intCast(@min(rows, dsv41_mod.prompt_chunk));
}

/// The table's `bill`: only the KV sources' compressed latents and index keys grow per token (bf16); the windows
/// are a fixed ring per slot inside the module's state.
pub fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    _ = shape;
    out.* = .{ .kv_per_token = kvPerToken(cfg_mod.of(p)), .prefill_attn_keys = &attnKeys, .prefill_bytes = &prefillBytes };
}

pub fn kvPerToken(c: *const cfg_mod.Config) u64 {
    var sum: u64 = 0;
    for (0..c.num_hidden_layers) |l| {
        const r: u64 = c.dsv4_compress_ratios[l];
        if (r == 0 or (c.dsv41_kv_sources >> @intCast(l)) & 1 == 0) continue;
        sum += c.head_dim / r;
        if ((c.dsv41_index_sources >> @intCast(l)) & 1 != 0) sum += c.dsv4_index_head_dim / r;
    }
    return sum * 2;
}

/// Every layer reads its window plus the indexer's top-k compressed entries, plus the sink.
fn attnKeys(p: *const abi.Parsed, seq: u64) callconv(.c) u64 {
    const c = cfg_mod.of(p);
    return @min(seq, @as(u64, c.sliding_window) + c.dsv4_index_topk + 1);
}

fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 {
    _ = kv_bits;
    _ = warm;
    return prefillAt(cfg_mod.of(p), seq, chunk);
}

/// The release's text model as a whole pack's config.json gives it.
const whole_pack =
    \\{"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 129280, "hidden_size": 5120,
    \\  "moe_intermediate_size": 2304, "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
    \\  "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8, "n_routed_experts": 384, "num_experts_per_tok": 6,
    \\  "sliding_window": 128, "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    \\  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], "kv_source_layer_ids": [2, 8, 14, 20],
    \\  "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36], "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    \\  "candidate_source_layer_id": 20, "candidate_topk_blocks": 2048, "candidate_block_size": 8, "hc_mult": 4,
    \\  "num_nextn_predict_layers": 3, "dspark_block_size": 5, "dspark_n_routed_experts": 128, "dspark_target_layer_ids": [37, 38, 39]}}
;

test "dsv41_tp bill: copies only for the enabled forms, the drafter's experts only with drafts" {
    const t = std.testing;
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = whole_pack }} };
    var p: abi.Parsed = .{};
    try t.expect(cfg_mod.parse(&mem.packDir(), .of(whole_pack), .{}, true, &p).isOk());
    defer cfg_mod.freeParsed(&p);
    const whole = cfg_mod.of(&p);
    const half = dsv41_mod.rankConfig(whole, ranks);
    const local = Copies.of(&half, true);
    try t.expectEqual(0, local.bytes(0));
    try t.expectEqual(40 * 32 * 512 * 1280 * 2, local.bytes(forms.bit(.heads_blocks)));
    try t.expectEqual(40 * 384 * 3 * 5120 * 1152 / 64, Copies.of(&half, false).nib);
    try t.expectEqual((40 * 384 + 3 * 128) * 3 * 5120 * 1152 / 64, local.bytes(forms.bit(.nib)));
    try t.expectEqual(local.heads_blocks + local.nib, local.bytes(forms.all));
    // A trial's codes in blocks: 640 MiB a rank, and nothing in any other load.
    try t.expectEqual(640 << 20, outBlocks(&half));
    try t.expectEqual(2 * outBlocks(&half), outBlocks(whole));
    try t.expectEqual(0, trialBytes(&half));
    try t.expectEqual(2 * local.bytes(forms.all), Copies.of(whole, true).bytes(forms.all));
    var cfg = whole.*;
    cfg.dsv41_round_forms = .{ .requested = forms.all, .allowed = forms.all };
    try t.expectEqual(1234, withCopies(&cfg, true, "{\"accel\":false}", 1234));
    try t.expectEqual(forms.all, cfg.dsv41_round_forms.?.requested);
    try t.expectEqual(forms.all & ~copies, cfg.dsv41_round_forms.?.allowed);
}

test "dsv41_tp bill: local and pair limits drop heads before nib without changing any other form" {
    const t = std.testing;
    const costs: Copies = .{ .heads_blocks = 2 << 30, .nib = 4 << 30 };
    const base = 100 << 30;
    const nib_only = forms.all & ~forms.bit(.heads_blocks);
    const neither = forms.all & ~copies;
    try t.expectEqual(forms.all, costs.fit(forms.all, base, 113 << 30, false));
    try t.expectEqual(nib_only, costs.fit(forms.all, base, (113 << 30) - 1, false));
    try t.expectEqual(nib_only, costs.fit(forms.all, base, 111 << 30, false));
    try t.expectEqual(neither, costs.fit(forms.all, base, (111 << 30) - 1, false));
    try t.expectEqual(0, costs.fit(0, base, 0, false));
    try t.expectEqual(forms.bit(.heads_blocks), costs.fit(forms.bit(.heads_blocks), base, 109 << 30, false));
    try t.expectEqual(forms.all, costs.fit(forms.all, base, 71 << 30, true));
    try t.expectEqual(nib_only, costs.fit(forms.all, base, 70 << 30, true));
    try t.expectEqual(neither, costs.fit(forms.all, base, 69 << 30, true));
    defer forms.use(forms.all);
    forms.use(forms.all);
    admit(nib_only, "{}");
    try t.expectEqual(nib_only, forms.current());
    admit(forms.all, "{\"accel\":false}");
    try t.expectEqual(neither, forms.current());
}

test "dsv41_tp bill: the host's bill of a whole pack is one rank's, a prompt it hands over whole by the plugin's chunks" {
    const t = std.testing;
    const table = &@import("../../plugin.zig").table;
    // The host asks a model for its prompt bill only where the table has pass hooks.
    const hooks = table.passHooks() orelse return error.NoPassHooks;
    const mem: @import("mlx_serve").sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = whole_pack }} };
    var p: abi.Parsed = .{};
    try t.expect(table.parse(&mem.packDir(), .of(whole_pack), .{}, null, true, &p).isOk());
    defer cfg_mod.freeParsed(&p);
    var b: abi.Bill = .{};
    table.bill(&p, &.{ .context = 306_049 }, &b);
    // Three sources pool pairs and one keeps every row, latents and index keys in 16 bits. Both ranks hold them whole.
    try t.expectEqual((3 * (256 + 64) + 512 + 128) * 2, b.kv_per_token);
    const chunk = hooks.widest(&p, 1, 1 << 20, 2048, 8192);
    try t.expectEqual(dsv41_mod.prompt_chunk, chunk);
    try t.expectEqual(9000, hooks.chunk(&p, 9000, chunk));
    try t.expectEqual(chunk, hooks.chunk(&p, 306_049, chunk));
    const bytes = b.prefill_bytes.?;
    try t.expect(bytes(&p, 306_049, chunk / 2, 16, 0) < bytes(&p, 306_049, chunk, 16, 0));
    try t.expectEqual(bytes(&p, 306_049, chunk, 16, 0), bytes(&p, 306_049, 306_049, 16, 0));
    var half = cfg_mod.of(&p).*;
    half.num_attention_heads = 32;
    half.moe_intermediate_size = 1152;
    half.dsv4_o_groups = 4;
    try t.expectEqual(dsv41_mod.prefillBytes(&half, b.kv_per_token, 306_049, chunk, PREFILL_RUNTIME_FLOOR_BYTES), bytes(&p, 306_049, chunk, 16, 0));
}
