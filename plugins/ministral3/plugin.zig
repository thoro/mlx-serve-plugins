//! Ministral 3 (mlx-lm's `mistral3` / `ministral3`) as an outside plugin: the text model only. The forward is the dense
//! decoder base `Decoder(TableEmbed, RmsNorm, Attention, SwiGlu, ResidualTail, LmHead)` with the attention's rotated
//! queries times Llama 4's per-position temperature; batched rows too. The load reads bf16 and MLX quantized packs and
//! joins quantized q|k|v and gate|up rows, as the in-tree llama plugin does.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const run_mod = kit.bases.run;
const rope_scaling = kit.config.rope_scaling;
const scaled = kit.blocks.rope.scaled;
const kb = kit.bases.blocks;
const loader = @import("src/load.zig");
const attention = @import("src/decoder_attention.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.12";

pub const plugin = kit.sdk.Plugin{
    .name = "ministral3",
    .kind = .model,
    .claims = &config.model_types,
};

pub const Dense = @import("src/decoder.zig").Decoder(.{
    .embed = kb.embed.TableEmbed,
    .norm = @import("src/norm.zig").RmsNorm,
    .mixer = attention.DecoderAttention(.{}),
    .mlp = @import("src/mlp.zig").SwiGlu,
    .seam = @import("src/seam.zig").ResidualTail,
    .head = kb.head.LmHead,
});

comptime {
    if (!Dense.batches_decode) @compileError("ministral3: config declares batches_decode, the base does not serve it");
}

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{},
    .weights = &.{},
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Array = mlx.mlx_array;
const Linear = kb.linear.Linear;

/// Every term is the engine's default arithmetic over the shell (full attention at the shell's geometry).
fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

const Loaded = struct {
    base: run_mod.Model(Dense),
    layers: []Dense.Layer = &.{},
    owned: loader.Owned = .{},

    fn release(m: *Loaded) void {
        m.owned.release();
        gpa.free(m.layers);
        m.base.shared.deinit();
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    m.release();
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    return run_mod.tableForward(Dense, &m.base, f, out);
}

/// The weight-name prefixes mlx-lm writes: the wrapper's text model, a bare text model, HF's newer nesting.
const prefixes = [_][]const u8{ "language_model.model", "model", "model.language_model" };

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    var r = try loader.Reader.open(ctx, c.quant, &prefixes, "embed_tokens.weight");
    defer r.close();
    const s = r.s;

    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    m.* = .{ .base = .{ .weights = undefined, .shared = kit.bases.block.Shared.init(c.rms_norm_eps, c.rms_norm_eps), .a = gpa, .s = s } };
    errdefer m.release();
    m.layers = try gpa.alloc(Dense.Layer, c.num_hidden_layers);
    const o = &m.owned;

    scaled.logScaling(ctx.parsed.shell.model_type.slice(), c.rope);
    const freqs: Array = (try scaled.freqs(c.rope, c.head_dim, c.rope_theta)) orelse .{};
    if (freqs.ctx != null) try o.own(freqs);

    const hidden = c.hidden_size;
    const q_rows = c.num_attention_heads * c.head_dim;
    var nb: [256]u8 = undefined;
    for (m.layers, 0..) |*L, i| {
        var q = try r.proj(try r.name(&nb, "layers.{d}.self_attn.q_proj", .{i}), hidden);
        var k = try r.proj(try r.name(&nb, "layers.{d}.self_attn.k_proj", .{i}), hidden);
        var v = try r.proj(try r.name(&nb, "layers.{d}.self_attn.v_proj", .{i}), hidden);
        const ow = try r.proj(try r.name(&nb, "layers.{d}.self_attn.o_proj", .{i}), q_rows);
        var gate = try r.proj(try r.name(&nb, "layers.{d}.mlp.gate_proj", .{i}), hidden);
        var up = try r.proj(try r.name(&nb, "layers.{d}.mlp.up_proj", .{i}), hidden);
        const down = try r.proj(try r.name(&nb, "layers.{d}.mlp.down_proj", .{i}), c.intermediate_size);
        const qkv = if (q.s.ctx != null) try loader.join(&r, o, &.{ &q, &k, &v }) else kb.linear.Joined{};
        const gu = if (gate.s.ctx != null) try loader.join(&r, o, &.{ &gate, &up }) else kb.linear.Joined{};
        for ([_]Linear{ q, k, v, ow, gate, up, down }) |l| try o.linear(l);
        const input_norm = try r.need(try r.name(&nb, "layers.{d}.input_layernorm.weight", .{i}));
        try o.own(input_norm);
        const post_norm = try r.need(try r.name(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}));
        try o.own(post_norm);
        L.* = .{
            .input_norm = input_norm,
            .post_norm = post_norm,
            .mixer = .{
                .q = q,
                .k = k,
                .v = v,
                .o = ow,
                .qkv = qkv,
                .geo = .{
                    .heads = @intCast(c.num_attention_heads),
                    .kv_heads = @intCast(c.num_key_value_heads),
                    .head_dim = @intCast(c.head_dim),
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
                    .rope_dims = @intCast(c.head_dim),
                    .rope_base = c.rope_theta,
                    .rope_scale = rope_scaling.positionScale(c.rope),
                    .freqs = freqs,
                    .mscale = @floatCast(rope_scaling.mscale(c.rope)),
                    .q_temp = c.q_temp,
                },
            },
            .mlp = .{ .gate = gate, .up = up, .down = down, .gu = gu, .rows_joined = qkv.built() },
        };
    }

    const embed = try r.tableAt(try r.name(&nb, "embed_tokens", .{}), hidden);
    try o.linear(embed);
    const final_norm = try r.need(try r.name(&nb, "norm.weight", .{}));
    try o.own(final_norm);
    m.base.weights = .{
        .embed = .{ .table = embed, .hidden = @intCast(hidden), .act = .bfloat16 },
        .layers = m.layers,
        .final_norm = final_norm,
        .head = try loader.headOf(&r, o, embed, hidden, c.tie_word_embeddings),
    };
    return m;
}

/// The tiny pack the conformance suite runs: two layers, width 64, seeded random f32 weights, a temperature window of
/// 8 positions so every path crosses it.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const fx = kit.sdk.fixture;
    const v = 64;
    const h = 64;
    const inter = 128;
    const heads = 2;
    const kv_heads = 1;
    const hd = 32;
    var tensors: std.ArrayList(fx.Tensor) = .empty;
    var seed: u64 = 1;
    const put = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(fx.Tensor), sd: *u64, name: []const u8, shape: []const u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            sd.* += 1;
            try list.append(al, .{ .name = name, .shape = shape, .data = try fx.randomF32(al, sd.*, n, scale) });
        }
    }.f;
    const ones = try a.alloc(f32, h);
    @memset(ones, 1);
    try put(a, &tensors, &seed, "language_model.model.embed_tokens.weight", &.{ v, h }, 0.5);
    try put(a, &tensors, &seed, "language_model.lm_head.weight", &.{ v, h }, 0.1);
    try tensors.append(a, .{ .name = "language_model.model.norm.weight", .shape = &.{h}, .data = ones });
    for (0..2) |i| {
        const L = struct {
            fn n(al: std.mem.Allocator, li: usize, leaf: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "language_model.model.layers.{d}.{s}", .{ li, leaf });
            }
        };
        try tensors.append(a, .{ .name = try L.n(a, i, "input_layernorm.weight"), .shape = &.{h}, .data = ones });
        try tensors.append(a, .{ .name = try L.n(a, i, "post_attention_layernorm.weight"), .shape = &.{h}, .data = ones });
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.q_proj.weight"), &.{ heads * hd, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.k_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.v_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.o_proj.weight"), &.{ h, heads * hd }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.gate_proj.weight"), &.{ inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.up_proj.weight"), &.{ inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.down_proj.weight"), &.{ h, inter }, 0.1);
    }
    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes =
        \\{"model_type":"mistral3","tie_word_embeddings":false,"vision_config":{"model_type":"pixtral"},
        \\ "text_config":{"model_type":"ministral3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":64,"rms_norm_eps":1e-5,
        \\ "max_position_embeddings":4096,"hidden_act":"silu",
        \\ "rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":8,"beta_fast":32.0,
        \\   "beta_slow":1.0,"mscale":1.0,"mscale_all_dim":1.0,"llama_4_scaling_beta":0.1,"rope_theta":10000.0}},
        \\ "eos_token_id":2}
        },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6,\"eos_token_id\":[2,3]}" },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors.items) },
    }) };
}

// ── tests ──

test {
    _ = config;
    _ = loader;
    _ = @import("src/gate_up_cuda.zig");
    _ = @import("src/slot_reads.zig");
    _ = attention;
    _ = @import("src/parity_test.zig");
}
