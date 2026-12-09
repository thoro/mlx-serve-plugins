//! Ministral 3 packs (mlx-lm's `mistral3` wrapper around a `ministral3` text model, or a bare `ministral3`): the claim,
//! and the parse into `Parsed` plus this plugin's own fields. MLX-free. The text model only, as mlx-lm serves it: the
//! vision tower and projector are not read. A Llama decoder with YaRN rope and Llama 4's query temperature.
//! Ported from the llama plugin's config (mlx-serve `src/plugins/llama/config.zig`), trimmed to this family.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const rope_scaling = kit.config.rope_scaling;

pub const model_types = [_][]const u8{ "mistral3", "ministral3" };

pub const claims = kit.sdk.claimsByType(&model_types);

/// Llama 4's query temperature (`llama_4_scaling_beta`): the rotated queries times `1 + beta * ln(1 + floor(p / window))`
/// at position p, the window being `original_max_position_embeddings`.
pub const QueryTemp = struct {
    beta: f32,
    window: u32,

    /// The factor at position `p`, in f32 as mlx-lm computes it.
    pub fn at(t: QueryTemp, p: u64) f32 {
        const k: f32 = @floatFromInt(p / t.window);
        return 1 + t.beta * @log(1 + k);
    }
};

/// The fields the forward and the load read.
pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    rope: rope_scaling.Scaling = .none,
    q_temp: QueryTemp,
    max_position_embeddings: u32 = 0,
    tie_word_embeddings: bool = false,
    /// The `quantization` block (bits 0 = a dense pack); each weight's own params resolve from its geometry at load.
    quant: abi.Quant = .{},
};

const gpa = std.heap.c_allocator;

/// A config value as the engine reads it: JSON null is absent.
fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn int(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    if (x != .integer) return null;
    return std.math.cast(u32, x.integer);
}

fn float(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

/// Keys whose presence means a shape this plugin does not serve (a tower is allowed only on the wrapper's root).
const foreign_keys = [_][]const u8{
    "query_pre_attn_scalar", "vision_config",               "num_experts",
    "num_local_experts",     "pooling_mode",                "expert_quant",
    "modules",               "use_bidirectional_attention", "linear_num_key_heads",
    "hidden_size_per_layer_input",
};

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "ministral3: " ++ why);
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "ministral3: config.json does not parse");
    if (doc != .object) return abi.Verdict.refuse(.failed, "ministral3: config.json is not an object");
    const root = doc.object;
    const mt = field(root, "model_type") orelse return unsupported("no model_type");
    if (mt != .string) return unsupported("no model_type");
    const type_name = for (model_types) |t| {
        if (std.mem.eql(u8, t, mt.string)) break t;
    } else return unsupported("another model_type");
    const cfg = if (field(root, "text_config")) |tc| (if (tc == .object) tc.object else return unsupported("text_config")) else root;
    const wrapper = std.mem.eql(u8, type_name, "mistral3");
    const text_type = if (field(cfg, "model_type")) |v| (if (v == .string) v.string else "") else type_name;
    if (!std.mem.eql(u8, text_type, "ministral3")) return unsupported("a mistral3 language model other than ministral3");
    if (kit.config.quantization_config.foreign(root)) return unsupported("a quantization_config naming a quant_method");
    for (foreign_keys) |k| {
        const tower = wrapper and std.mem.eql(u8, k, "vision_config");
        if (field(cfg, k) != null or (!tower and field(root, k) != null)) return unsupported("a key this plugin does not model");
    }
    if (!kit.config.json.allFullAttention(cfg)) return unsupported("layer_types other than full attention");
    if (field(cfg, "hidden_act")) |act| if (act != .string or !std.mem.eql(u8, act.string, "silu")) return unsupported("hidden_act other than silu");

    var c: Config = .{
        .vocab_size = int(field(cfg, "vocab_size")) orelse return unsupported("vocab_size"),
        .hidden_size = int(field(cfg, "hidden_size")) orelse return unsupported("hidden_size"),
        .intermediate_size = int(field(cfg, "intermediate_size")) orelse return unsupported("intermediate_size"),
        .num_hidden_layers = int(field(cfg, "num_hidden_layers")) orelse return unsupported("num_hidden_layers"),
        .num_attention_heads = int(field(cfg, "num_attention_heads")) orelse return unsupported("num_attention_heads"),
        .num_key_value_heads = int(field(cfg, "num_key_value_heads")) orelse return unsupported("num_key_value_heads"),
        .head_dim = 0,
        .rms_norm_eps = @floatCast(float(field(cfg, "rms_norm_eps")) orelse return unsupported("rms_norm_eps")),
        .rope_theta = 0,
        .q_temp = undefined,
    };
    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.num_hidden_layers == 0 or c.num_hidden_layers > 1024 or c.num_attention_heads == 0 or
        c.num_key_value_heads == 0 or c.num_attention_heads % c.num_key_value_heads != 0 or c.intermediate_size == 0 or
        !(c.rms_norm_eps > 0))
        return unsupported("dimensions out of range");
    c.head_dim = if (field(cfg, "head_dim")) |v| int(v) orelse return unsupported("head_dim") else c.hidden_size / c.num_attention_heads;
    // The copied attention carries no fused hd-256 decode path for a plain (unnormed) q/k.
    if (c.head_dim == 0 or c.head_dim % 2 != 0 or c.head_dim == 256 or c.head_dim > 512) return unsupported("head_dim");
    const rp: ?std.json.ObjectMap = if (field(cfg, "rope_parameters")) |v| (if (v == .object) v.object else null) else null;
    const theta = (if (rp) |o| float(field(o, "rope_theta")) else null) orelse float(field(cfg, "rope_theta")) orelse
        return unsupported("no rope_theta");
    c.rope_theta = @floatCast(theta);
    if (rp) |o| if (field(o, "partial_rotary_factor")) |v| {
        if ((float(v) orelse return unsupported("a partial rotary factor")) != 1.0) return unsupported("a partial rotary factor");
    };
    c.rope = rope_scaling.parse(cfg);
    if (c.rope == .dynamic or c.rope == .unmodeled) return unsupported("a rope scaling this plugin does not model");
    c.q_temp = (queryTemp(cfg) catch return unsupported("llama_4_scaling_beta")) orelse
        return unsupported("no llama_4_scaling_beta");
    inline for (.{ root, cfg }) |o| if (field(o, "tie_word_embeddings")) |v| if (v == .bool) {
        c.tie_word_embeddings = v.bool;
    };

    var p: abi.Parsed = .{ .caps = .{ .batches_decode = true } };
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .act_dtype = .bf16,
        .model_type = abi.Str.of(type_name),
    };
    readShell(cfg, root, s) catch return unsupported("a token id or the context out of range");
    c.max_position_embeddings = @intCast(s.max_position_embeddings);
    c.quant = readQuant(root) catch return unsupported("the quantization block");
    s.quant = c.quant;
    if (rope_scaling.layoutNamespace(c.rope)) |ns| p.cache.layout_namespace = abi.Str.of(ns);
    // Discovery's stub parse stops at config.json; the load's parse reads the sidecar too.
    if (!stub) kit.generation.apply(dir, s);

    const cfg_out = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "ministral3: out of memory");
    cfg_out.* = c;
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

/// The rope block's query temperature; null when it names no `llama_4_scaling_beta`.
fn queryTemp(cfg: std.json.ObjectMap) error{Unsupported}!?QueryTemp {
    const rs = field(cfg, "rope_scaling") orelse field(cfg, "rope_parameters") orelse return null;
    if (rs != .object) return null;
    const beta = float(field(rs.object, "llama_4_scaling_beta") orelse return null) orelse return error.Unsupported;
    const window = float(field(rs.object, "original_max_position_embeddings")) orelse return error.Unsupported;
    if (beta < 0 or window < 1 or window > std.math.maxInt(u32)) return error.Unsupported;
    return .{ .beta = @floatCast(beta), .window = @intFromFloat(window) };
}

/// The context, bos and eos ids (`text_config` first, then the root).
fn readShell(cfg: std.json.ObjectMap, root: std.json.ObjectMap, s: *abi.Shell) error{Unsupported}!void {
    var max_pos = int(field(cfg, "max_position_embeddings")) orelse 0;
    if (max_pos == 0) max_pos = int(field(root, "max_position_embeddings")) orelse 0;
    s.max_position_embeddings = max_pos;
    s.context_cap = max_pos;
    if (field(cfg, "bos_token_id")) |v| if (v == .integer and v.integer >= 0) {
        s.bos = int(v) orelse return error.Unsupported;
    };
    if (field(root, "eos_token_id")) |v| switch (v) {
        .integer => kit.generation.addEos(s, int(v) orelse return error.Unsupported),
        .array => |arr| for (arr.items) |item| if (item == .integer) kit.generation.addEos(s, int(item) orelse return error.Unsupported),
        else => {},
    };
}

fn quantMode(name: []const u8) ?abi.QuantMode {
    inline for (.{ .affine, .nvfp4, .mxfp4, .mxfp8 }) |m| if (std.mem.eql(u8, name, @tagName(m))) return m;
    return null;
}

/// The root `quantization` block (absent or bits 0 = a dense pack). Refused: modes MLX does not serve, affine widths
/// without kernels, and 2-bit group 128.
fn readQuant(root: std.json.ObjectMap) error{Unsupported}!abi.Quant {
    const q = field(root, "quantization") orelse return .{};
    if (q != .object) return error.Unsupported;
    var out: abi.Quant = .{ .bits = std.math.cast(u8, int(field(q.object, "bits")) orelse 0) orelse return error.Unsupported, .group_size = 64, .mode = .affine };
    if (field(q.object, "group_size")) |g| out.group_size = int(g) orelse return error.Unsupported;
    if (field(q.object, "mode")) |m| if (m == .string) {
        out.mode = quantMode(m.string) orelse return error.Unsupported;
    };
    // Per-tensor overrides resolve from each tensor's geometry at load; their modes must be ones MLX serves.
    var it = q.object.iterator();
    while (it.next()) |kv| if (kv.value_ptr.* == .object) if (kv.value_ptr.object.get("mode")) |m| {
        if (m != .string or quantMode(m.string) == null) return error.Unsupported;
    };
    if (out.mode == .affine and out.bits != 0) switch (out.bits) {
        3, 4, 5, 6, 8 => {},
        2 => if (out.group_size == 128) return error.Unsupported,
        else => return error.Unsupported,
    };
    return if (out.bits == 0) .{} else out;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| gpa.destroy(@as(*Config, @ptrCast(@alignCast(ptr))));
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;

fn parseJson(json: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(json), .{}, null, stub, out);
}

/// mistralai/Ministral-3-8B-Instruct-2512-BF16's config.json (its vision_config shortened), and its text model.
const ministral3_text =
    \\"attention_dropout":0.0,"head_dim":128,"hidden_act":"silu","hidden_size":4096,"initializer_range":0.02,
    \\ "intermediate_size":14336,"max_position_embeddings":262144,"model_type":"ministral3","num_attention_heads":32,
    \\ "num_hidden_layers":34,"num_key_value_heads":8,"rms_norm_eps":1e-05,"rope_parameters":{"beta_fast":32.0,
    \\ "beta_slow":1.0,"factor":16.0,"llama_4_scaling_beta":0.1,"mscale":1.0,"mscale_all_dim":1.0,
    \\ "original_max_position_embeddings":16384,"rope_theta":1000000.0,"rope_type":"yarn","type":"yarn"},
    \\ "sliding_window":null,"use_cache":true,"vocab_size":131072
;
const ministral3_8b = "{\"architectures\":[\"Mistral3ForConditionalGeneration\"],\"dtype\":\"bfloat16\",\"image_token_index\":10," ++
    "\"model_type\":\"mistral3\",\"multimodal_projector_bias\":false,\"projector_hidden_act\":\"gelu\",\"spatial_merge_size\":2," ++
    "\"tie_word_embeddings\":false,\"text_config\":{" ++ ministral3_text ++ "},\"transformers_version\":\"5.0.0.dev0\"," ++
    "\"vision_config\":{\"head_dim\":64,\"hidden_size\":1024,\"model_type\":\"pixtral\",\"num_hidden_layers\":24},\"vision_feature_layer\":-1}";

test "ministral3 config: the release serves its language model with YaRN and the query temperature, text only" {
    const text_only = "{\"tie_word_embeddings\":false," ++ ministral3_text ++ "}";
    inline for (.{ ministral3_8b, text_only }, .{ "mistral3", "ministral3" }) |json, mt| {
        var p: abi.Parsed = .{};
        try testing.expect(parseJson(json, true, &p).isOk());
        defer freeParsed(&p);
        const c = of(&p);
        try testing.expectEqualStrings(mt, p.shell.model_type.slice());
        try testing.expectEqual(@as(u32, 34), p.shell.num_hidden_layers);
        try testing.expectEqual(@as(u32, 128), p.shell.head_dim);
        try testing.expectEqual(@as(u64, 262144), p.shell.max_position_embeddings);
        try testing.expectEqual(@as(f32, 1e6), c.rope_theta);
        try testing.expectEqual(rope_scaling.Yarn{ .factor = 16, .original_max_position_embeddings = 16384, .mscale_all_dim = 1 }, c.rope.yarn);
        try testing.expectEqual(QueryTemp{ .beta = 0.1, .window = 16384 }, c.q_temp);
        try testing.expect(!c.tie_word_embeddings and p.caps.batches_decode);
        try testing.expectEqualStrings("scaled-rope-v1", p.cache.layout_namespace.slice());
    }
}

test "ministral3 config: an MLX 4-bit pack's quantization block reads per pack, its overrides per weight" {
    const q4 = ministral3_8b[0 .. ministral3_8b.len - 1] ++ ",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"," ++
        "\"language_model.lm_head\":{\"group_size\":64,\"bits\":8}}}";
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(q4, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(abi.Quant{ .bits = 4, .group_size = 64, .mode = .affine }, of(&p).quant);
}

test "ministral3 config: another mistral3 language model, no temperature, a tower on the text model, a foreign quant: refused" {
    const a = testing.allocator;
    const cases = [_][2][]const u8{
        .{ "\"model_type\":\"ministral3\"", "\"model_type\":\"mistral4\"" },
        .{ "\"llama_4_scaling_beta\":0.1,", "" },
        .{ "\"sliding_window\":null", "\"vision_config\":{}" },
        .{ "\"dtype\":\"bfloat16\"", "\"quantization_config\":{\"quant_method\":\"fp8\"}" },
        .{ "\"rope_type\":\"yarn\",\"type\":\"yarn\"", "\"rope_type\":\"dynamic\",\"type\":\"dynamic\"" },
    };
    for (cases) |cs| {
        const json = try std.mem.replaceOwned(u8, a, ministral3_8b, cs[0], cs[1]);
        defer a.free(json);
        try testing.expect(!std.mem.eql(u8, json, ministral3_8b));
        var p: abi.Parsed = .{};
        const v = parseJson(json, true, &p);
        try testing.expect(v.code == .unsupported and p.private == null);
    }
}

test "ministral3 config: the temperature is 1 inside the first window and grows with each window past it" {
    const t: QueryTemp = .{ .beta = 0.1, .window = 16384 };
    try testing.expectEqual(@as(f32, 1), t.at(0));
    try testing.expectEqual(@as(f32, 1), t.at(16383));
    try testing.expectEqual(1 + 0.1 * @log(@as(f32, 2)), t.at(16384));
    try testing.expectEqual(1 + 0.1 * @log(@as(f32, 4)), t.at(3 * 16384 + 5));
}
