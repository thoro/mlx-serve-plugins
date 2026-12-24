//! hy41_tp's claim and parse (MLX-free): the text model of a Hy4.1-flash pack.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const sliding_ring = kit.config.sliding_ring;
const Axis = kit.weights.shard.Shard.Axis;

const gpa = std.heap.c_allocator;

pub const model_types = [_][]const u8{"hy_v4_flash"};
pub const claims = kit.sdk.claimsByType(&model_types);

const Rope = struct { rope_theta: f32, rope_type: enum { default } };

/// `text_config` under its own key names: a missing key without a default here refuses the pack, and so does a word its enum lacks.
pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    intermediate_size: u32,
    max_position_embeddings: u32,
    rms_norm_eps: f32,
    hidden_act: enum { silu },
    attention_bias: bool = false,
    tie_word_embeddings: bool = false,
    eos_token_id: u32,

    num_attention_heads: u32,
    swa_num_attention_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    swa_qk_nope_head_dim: u32,
    swa_qk_rope_head_dim: u32,
    swa_v_head_dim: u32,
    layer_types: []const enum { deepseek_sparse_attention, sliding_attention },
    sliding_window: u32,
    rope_parameters: struct { sliding_attention: Rope, deepseek_sparse_attention: Rope },

    index_topk: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    compressed_indexer_compress_ratio: u32,

    mlp_layer_types: []const enum { dense, sparse },
    moe_intermediate_size: u32,
    routed_expert_hidden_size: u32,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    n_group: u32,
    topk_group: u32,
    swiglu_limit: f32,

    hc_mult: u32,
    hc_magnitude: f32,
    hc_eps: f32,

    /// Counted from one, as the layers' names in `engram_layer_head_vocab_sizes` are.
    engram_layer_ids: []const u32,
    engram_max_ngram_size: u32,
    engram_n_head_per_ngram: u32,
    engram_n_embed_per_ngram: u32,
    engram_pad_id: u32,
    engram_seed: u32,
    engram_layer_head_vocab_sizes: std.json.ArrayHashMap([]const []const u32),

    pub fn indexed(c: *const Config, layer: usize) bool {
        return c.layer_types[layer] == .deepseek_sparse_attention;
    }

    pub fn heads(c: *const Config, layer: usize) u32 {
        return if (c.indexed(layer)) c.num_attention_heads else c.swa_num_attention_heads;
    }

    pub fn theta(c: *const Config, layer: usize) f32 {
        const r = &c.rope_parameters;
        return if (c.indexed(layer)) r.deepseek_sparse_attention.rope_theta else r.sliding_attention.rope_theta;
    }

    /// The layer whose cache the n-grams take the last tokens from.
    pub fn firstWindow(c: *const Config) ?u32 {
        for (0..c.num_hidden_layers) |i| if (!c.indexed(i)) return @intCast(i);
        return null;
    }

    /// The hash heads of one Engram table, and the numbers each looks up.
    pub fn hashHeads(c: *const Config) u32 {
        return (c.engram_max_ngram_size - 1) * c.engram_n_head_per_ngram;
    }
    pub fn hashWidth(c: *const Config) u32 {
        return c.engram_n_embed_per_ngram / c.engram_n_head_per_ngram;
    }

    /// The rows of each hash head's part of Engram layer `id`'s table, by n-gram length; null when the config does not list them all.
    pub fn hashSizes(c: *const Config, id: u32) ?[]const []const u32 {
        var name: [10]u8 = undefined;
        const sizes = c.engram_layer_head_vocab_sizes.map.get(std.fmt.bufPrint(&name, "{d}", .{id}) catch unreachable) orelse return null;
        if (sizes.len != c.engram_max_ngram_size - 1) return null;
        for (sizes) |order| if (order.len != c.engram_n_head_per_ngram) return null;
        return sizes;
    }

    /// The rows of Engram layer `id`'s table.
    pub fn tableRows(c: *const Config, id: u32) u64 {
        var sum: u64 = 0;
        for (c.hashSizes(id).?) |order| for (order) |n| {
            sum += n;
        };
        return sum;
    }

    fn served(c: *const Config) bool {
        const sizes = [_]u32{ c.vocab_size, c.hidden_size, c.num_hidden_layers, c.intermediate_size, c.num_attention_heads, c.swa_num_attention_heads, c.q_lora_rank, c.kv_lora_rank, c.qk_nope_head_dim, c.qk_rope_head_dim, c.v_head_dim, c.sliding_window, c.index_topk, c.index_n_heads, c.compressed_indexer_compress_ratio, c.moe_intermediate_size, c.routed_expert_hidden_size, c.num_experts_per_tok, c.hc_mult, c.engram_n_head_per_ngram, c.engram_n_embed_per_ngram };
        for (sizes) |n| if (n == 0 or n > 1 << 20) return false;
        if (c.engram_max_ngram_size != 3 or c.engram_n_embed_per_ngram % c.engram_n_head_per_ngram != 0 or c.engram_pad_id >= c.vocab_size) return false;
        for (c.engram_layer_ids) |id| {
            if (id == 0 or id > c.num_hidden_layers or c.hashSizes(id) == null or c.tableRows(id) > std.math.maxInt(i32)) return false;
        }
        return c.layer_types.len == c.num_hidden_layers and c.mlp_layer_types.len == c.num_hidden_layers and c.firstWindow() != null and
            c.swa_qk_nope_head_dim == c.qk_nope_head_dim and c.swa_qk_rope_head_dim == c.qk_rope_head_dim and c.swa_v_head_dim == c.v_head_dim and
            c.qk_rope_head_dim % 2 == 0 and c.index_head_dim >= c.qk_rope_head_dim and c.index_topk % c.compressed_indexer_compress_ratio == 0 and
            c.num_experts_per_tok < c.n_routed_experts and c.n_shared_experts == 1 and c.norm_topk_prob and c.n_group == 1 and c.topk_group == 1 and
            !c.attention_bias and !c.tie_word_embeddings;
    }
};

const Root = struct {
    text_config: Config,
    image_token_id: u32,
    video_token_id: u32,
    quantization_config: ?struct {} = null,
};
const Document = std.json.Parsed(Root);

fn refuse(comptime why: []const u8) abi.Verdict {
    return .refuse(.unsupported, "hy41_tp: " ++ why);
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return refuse("no layer split");
    const doc = gpa.create(Document) catch return .refuse(.failed, "hy41_tp: out of memory");
    // The host frees `config_json` after this call.
    doc.* = std.json.parseFromSlice(Root, gpa, config_json.slice(), .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch {
        gpa.destroy(doc);
        return refuse("config.json lacks a key of the Hy4.1-flash release, or gives one a value this plugin does not know");
    };
    const c = &doc.value.text_config;
    out.* = .{ .private = doc };
    if (doc.value.quantization_config != null) {
        freeParsed(out);
        return refuse("reads its own weight layout only (README), not one named by a quantization_config, as the release's INT4 pack and EXL3 packs are");
    }
    if (!c.served()) {
        freeParsed(out);
        return refuse("a model shape this plugin does not serve");
    }
    out.caps = .{ .moe = true, .prompt_last_row = true };
    out.shell = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.swa_num_attention_heads,
        .num_key_value_heads = 1,
        .head_dim = c.qk_nope_head_dim + c.qk_rope_head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .model_type = .of(model_types[0]),
    };
    kit.generation.addEos(&out.shell, c.eos_token_id);
    out.cache.sliding_ring = sliding_ring.rows(c.sliding_window);
    if (!stub) kit.generation.apply(dir, &out.shell);
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const doc: *Document = @ptrCast(@alignCast(ptr));
        doc.deinit();
        gpa.destroy(doc);
    }
    p.private = null;
}

fn root(p: *const abi.Parsed) *const Root {
    const doc: *const Document = @ptrCast(@alignCast(p.private.?));
    return &doc.value;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return &root(p).text_config;
}

/// The tokens Engram adds nothing at: padding, and the places of images and videos.
pub fn silent(p: *const abi.Parsed) [3]u32 {
    return .{ root(p).text_config.engram_pad_id, root(p).image_token_id, root(p).video_token_id };
}

/// The axis on which the ranks of a pair share the pack's tensor `name`, rank 0 holding the first half: heads, a feed-forward's inner
/// width, an Engram table's rows and the vocabulary. Null: each rank holds it whole.
pub fn axisOf(name: []const u8) ?Axis {
    var stem = name;
    for ([_][]const u8{ ".weight", ".scales", ".biases" }) |end| if (std.mem.endsWith(u8, name, end)) {
        stem = name[0 .. name.len - end.len];
    };
    if (std.mem.eql(u8, stem, "lm_head")) return .rows;
    const layers = "model.layers.";
    if (!std.mem.startsWith(u8, stem, layers)) return null;
    const at = std.mem.indexOfScalarPos(u8, stem, layers.len, '.') orelse return null;
    const rules = [_]struct { []const u8, Axis }{
        .{ "self_attn.q_b_proj", .rows },
        .{ "self_attn.kv_b_proj", .rows },
        .{ "self_attn.linear_gate", .rows },
        .{ "self_attn.learnable_sink_param", .vec },
        .{ "self_attn.o_proj", .cols },
        .{ "mlp.gate_proj", .rows },
        .{ "mlp.up_proj", .rows },
        .{ "mlp.down_proj", .cols },
        .{ "mlp.shared_experts.gate_proj", .rows },
        .{ "mlp.shared_experts.up_proj", .rows },
        .{ "mlp.shared_experts.down_proj", .cols },
        // Stored as `[experts, 2, inner, latent]`, so gate and up are halved each.
        .{ "mlp.experts.gate_up_proj", .rows },
        .{ "mlp.experts.down_proj", .cols },
        .{ "engram_layer.multi_head_embedding.embedding", .rows },
    };
    for (rules) |r| if (std.mem.eql(u8, stem[at + 1 ..], r[0])) return r[1];
    return null;
}

/// Weights are packed in affine groups of this many inputs.
pub const group = 64;

/// Whether two ranks can share the model: whole heads, even tables, and whole groups in each half's inputs.
pub fn splits(c: *const Config) bool {
    if (c.num_attention_heads % 2 != 0 or c.swa_num_attention_heads % 2 != 0 or c.vocab_size % 2 != 0) return false;
    for (c.engram_layer_ids) |id| if (c.tableRows(id) % 2 != 0) return false;
    for ([_]u32{ c.num_attention_heads * c.v_head_dim, c.swa_num_attention_heads * c.v_head_dim, c.intermediate_size, c.moe_intermediate_size }) |n| if (n % (2 * group) != 0) return false;
    return true;
}

/// The numbers a token id takes in the cache, each below `id_base`, so a BF16 row holds them exactly.
pub const id_digits = 3;
pub const id_base = 128;
comptime {
    std.debug.assert(id_base * id_base * id_base > 1 << 20);
}

/// The cache of a layer, all of which is cut back with its rows. Keys: the latent row, then the rotated key all heads share. Values: on an
/// indexed layer the index row (`src/indexer.zig`), on a window layer the token's id, which the n-grams of the next two tokens need.
pub fn entry(c: *const Config, layer: usize) abi.LayerCache {
    const indexed = c.indexed(layer);
    return .{
        .kind = if (indexed) .full else .sliding,
        .window = if (indexed) 0 else c.sliding_window,
        .kv_heads = 1,
        .k_dim = c.kv_lora_rank + c.qk_rope_head_dim,
        .v_dim = if (indexed) c.index_head_dim else id_digits,
    };
}

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const n = @min(of(p).num_hidden_layers, cap);
    for (out[0..n], 0..) |*o, i| o.* = entry(of(p), i);
    return n;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("src/fixture.zig");

fn parseJson(json: []const u8, out: *abi.Parsed) abi.Verdict {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    return parse(&mem.packDir(), .of(json), .{}, null, true, out);
}

test "hy41_tp: an indexed layer caches every row with an index row, a window layer its newest rows with the token ids" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    var got: [8]abi.LayerCache = undefined;
    try testing.expectEqual(6, layout(&p, null, &got, got.len));
    for ([_]bool{ true, true, false, false, false, true }, got[0..6]) |indexed, e| {
        try testing.expectEqual(if (indexed) abi.LayerKind.full else .sliding, e.kind);
        try testing.expectEqual(@as(u32, if (indexed) 0 else 24), e.window);
        try testing.expectEqual(64 + 8, e.k_dim);
        try testing.expectEqual(@as(u32, if (indexed) 16 else 3), e.v_dim);
    }
    try testing.expectEqual(2, of(&p).firstWindow());
    try testing.expectEqual(24 + 2048, p.cache.sliding_ring);
    try testing.expectEqual([3]u32{ 248, 249, 245 }, silent(&p));
}

test "hy41_tp: a pair shares heads, inner widths, Engram rows and the vocabulary; all that picks rows or experts is whole" {
    const at = "model.layers.7.";
    for ([_]struct { []const u8, ?Axis }{
        .{ "lm_head.weight", .rows },
        .{ "lm_head.scales", .rows },
        .{ at ++ "self_attn.q_b_proj.weight", .rows },
        .{ at ++ "self_attn.kv_b_proj.biases", .rows },
        .{ at ++ "self_attn.linear_gate.weight", .rows },
        .{ at ++ "self_attn.learnable_sink_param", .vec },
        .{ at ++ "self_attn.o_proj.scales", .cols },
        .{ at ++ "mlp.down_proj.weight", .cols },
        .{ at ++ "mlp.shared_experts.up_proj.weight", .rows },
        .{ at ++ "mlp.experts.gate_up_proj", .rows },
        .{ at ++ "mlp.experts.gate_up_proj.scales", .rows },
        .{ at ++ "mlp.experts.down_proj", .cols },
        .{ at ++ "engram_layer.multi_head_embedding.embedding.weight", .rows },
        .{ at ++ "engram_layer.multi_head_embedding.embedding.scales", .rows },
        .{ at ++ "engram_layer.value_proj.weight", null },
        .{ at ++ "mlp.routed_expert_down_proj.weight", null },
        .{ at ++ "mlp.routed_expert_up_proj.weight", null },
        .{ at ++ "mlp.gate.weight", null },
        .{ at ++ "self_attn.q_a_proj.weight", null },
        .{ at ++ "self_attn.compressed_indexer.query_projection.weight", null },
        .{ at ++ "hc_attn_layer.hc_pre.hc_fn", null },
        .{ "model.embed_tokens.weight", null },
        .{ "model.dfly_layers.0.mlp.down_proj.weight", null },
    }) |k| {
        errdefer std.debug.print("{s}\n", .{k[0]});
        try testing.expectEqual(k[1], axisOf(k[0]));
    }
}

test "hy41_tp: another weight layout, a missing key, an unknown word and a shape not served are refused by name" {
    const a = testing.allocator;
    const cases = [_]struct { old: []const u8, new: []const u8, why: []const u8 }{
        .{ .old = "\"text_config\"", .new = "\"quantization_config\":{\"quant_method\":\"compressed-tensors\"},\"text_config\"", .why = "quantization_config" },
        .{ .old = "\"swiglu_limit\"", .new = "\"unread\"", .why = "config.json" },
        .{ .old = "\"rope_type\":\"default\"", .new = "\"rope_type\":\"yarn\"", .why = "config.json" },
        .{ .old = "\"engram_layer_ids\":[2,5]", .new = "\"engram_layer_ids\":[2,4]", .why = "shape" },
        .{ .old = "\"n_group\":1", .new = "\"n_group\":2", .why = "shape" },
    };
    for (cases) |k| {
        const json = try std.mem.replaceOwned(u8, a, fixture.config_json, k.old, k.new);
        defer a.free(json);
        try testing.expect(!std.mem.eql(u8, json, fixture.config_json));
        var p: abi.Parsed = .{};
        const v = parseJson(json, &p);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), k.why) != null);
    }
}

test "hy41_tp: two ranks need whole groups in each half" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    var c = of(&p).*;
    try testing.expect(splits(&c));
    c.moe_intermediate_size = 192;
    try testing.expect(!splits(&c));
}
