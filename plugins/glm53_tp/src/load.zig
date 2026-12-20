//! The pack as one rank holds it, under the names the KDA-hybrid trunk reads: this rank's half of every cut tensor
//! (a whole pack is cut here, a rank pack is already), the hyper-connections and the latent's two expansions where the
//! trunk looks for them, and each layer's experts stacked into one bank a projection.
//! copied_from: mlx-serve src/engines/mlx/load/glm_adapt.zig and src/sdk/config/model.zig at 70727897, and
//! src/sdk/weights/glm5_cut.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const Weights = kit.weights.resident.Weights;
const Shard = kit.weights.shard.Shard;
const Config = @import("../config.zig").Config;

const Array = mlx.mlx_array;

fn endsWithAny(name: []const u8, tails: []const []const u8) bool {
    for (tails) |t| if (std.mem.endsWith(u8, name, t)) return true;
    return false;
}

/// Which axis of the text model's tensor `name` the ranks share; null: each holds it whole. An FP8 weight and its
/// scale grid share the same axis.
pub fn axisOf(name: []const u8) ?Shard.Axis {
    const stem = for ([_][]const u8{ ".weight_scale_inv", ".weight" }) |leaf| {
        if (std.mem.endsWith(u8, name, leaf)) break name[0 .. name.len - leaf.len];
    } else name;
    if (std.mem.eql(u8, stem, "lm_head")) return .rows;
    if (std.mem.indexOf(u8, stem, ".self_attn.")) |at| {
        const part = stem[at + ".self_attn.".len ..];
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "f_b_proj", "g_b_proj", "b_proj", "q_b_proj", "kv_b_proj" }) |p| if (std.mem.eql(u8, part, p)) return .rows;
        for ([_][]const u8{ "q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias" }) |p| if (std.mem.eql(u8, part, p)) return .vec;
        return if (std.mem.eql(u8, part, "o_proj")) .cols else null;
    }
    if (std.mem.indexOf(u8, stem, ".mlp.") == null) return null;
    if (endsWithAny(stem, &.{ ".gate_proj", ".up_proj" })) return .rows;
    return if (std.mem.endsWith(u8, stem, ".down_proj")) .cols else null;
}

/// Whether a text load reads `name`: not the vision tower, nor the draft layer stored past the trunk's.
fn keeps(ctx: *const anyopaque, name: []const u8) bool {
    const c: *const Config = @ptrCast(@alignCast(ctx));
    const at = std.mem.indexOf(u8, name, ".layers.") orelse return true;
    const rest = name[at + ".layers.".len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return true;
    const layer = std.fmt.parseUnsigned(u32, rest[0..dot], 10) catch return true;
    return layer < c.num_hidden_layers;
}

/// The pack in `dir` as rank `sh` holds it. Every tensor stays unread until its bank, or the trunk, evaluates it.
pub fn rankWeights(io: std.Io, a: std.mem.Allocator, dir: []const u8, c: *const Config, sh: Shard, s: mlx.mlx_stream) !Weights {
    var w = try kit.weights.load.loadWeightsOpt(io, a, dir, .{ .shard_experts = true, .nocache = true, .keep_key = .{ .ctx = c, .keep = &keeps } });
    errdefer w.deinit();
    try cut(&w, sh);
    try renameHyperConnections(&w);
    try splitLatent(&w, c, sh, s);
    try stackExperts(&w, c, s);
    return w;
}

/// Keeps this rank's slice of every tensor `axisOf` cuts. A tensor the pack holds cut already (`Weights.tensor_parts`)
/// must be this rank's part.
pub fn cut(w: *Weights, sh: Shard) !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var it = w.map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const axis = axisOf(name);
        if (w.tensor_parts.get(name)) |part| {
            if (axis == null or part.rank != sh.rank or part.size != sh.size) {
                log.err("[dist] {s} holds tensor part {d}/{d}, incompatible with load {d}/{d}\n", .{ name, part.rank, part.size, sh.rank, sh.size });
                return error.DistTensorPartMismatch;
            }
            continue;
        }
        const shape = mlx.getShape(kv.value_ptr.*);
        const ax = (axis orelse continue).of(shape.len);
        const ranks: c_int = @intCast(sh.size);
        if (@rem(shape[ax], ranks) != 0) {
            log.err("[dist] {d} ranks cannot split {s} ({d} wide) evenly\n", .{ sh.size, name, shape[ax] });
            return error.DistShardUneven;
        }
        const part = @divExact(shape[ax], ranks);
        var start: [4]c_int = @splat(0);
        var stop: [4]c_int = undefined;
        const strides: [4]c_int = @splat(1);
        @memcpy(stop[0..shape.len], shape);
        start[ax] = part * @as(c_int, @intCast(sh.rank));
        stop[ax] = start[ax] + part;
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, kv.value_ptr.*, &start, shape.len, &stop, shape.len, &strides, shape.len, s));
        const owned = try kit.mlx_array.materializedOwnedCopy(s, view);
        _ = mlx.mlx_array_free(kv.value_ptr.*);
        kv.value_ptr.* = owned;
    }
    w.tensor_parts.clearAndFree(w.allocator);
}

/// The map's names `keep` holds for, copied: a caller renames or drops them while it walks.
fn names(w: *const Weights, a: std.mem.Allocator, comptime tail: []const u8, comptime anywhere: bool) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = w.map.keyIterator();
    while (it.next()) |k| {
        if (if (anywhere) std.mem.indexOf(u8, k.*, tail) != null else std.mem.endsWith(u8, k.*, tail)) try out.append(a, try a.dupe(u8, k.*));
    }
    return out.items;
}

/// `layers.N.hc_attn_fn` is `layers.N.attn_hc.fn` to the trunk.
fn renameHyperConnections(w: *Weights) !void {
    var arena = std.heap.ArenaAllocator.init(w.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    inline for (.{ "attn", "ffn" }) |which| {
        const tag = ".hc_" ++ which ++ "_";
        for (try names(w, a, tag, true)) |name| {
            const at = std.mem.indexOf(u8, name, tag).?;
            const kv = w.map.fetchRemove(name).?;
            w.allocator.free(kv.key);
            try w.put(try std.mem.concat(a, u8, &.{ name[0..at], "." ++ which ++ "_hc.", name[at + tag.len ..] }), kv.value);
        }
    }
}

/// The latent's expansion `kv_b_proj` (this rank's heads, each its key rows then its value rows) as the trunk's two
/// halves per head: `embed_q` `[H, latent, d]` and `unembed_out` `[H, d, latent]`.
fn splitLatent(w: *Weights, c: *const Config, sh: Shard, s: mlx.mlx_stream) !void {
    var arena = std.heap.ArenaAllocator.init(w.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h: c_int = @intCast(c.num_attention_heads / sh.size);
    const d: c_int = @intCast(c.dsa_head_dim);
    const r: c_int = @intCast(c.dsa_kv_lora_rank);
    const tail = ".kv_b_proj.weight";
    for (try names(w, a, tail, false)) |name| {
        var g = kit.mlx_ops.Graph.init(w.allocator, s);
        defer g.deinit();
        const x = w.get(name).?;
        if (!std.mem.eql(c_int, mlx.getShape(x), &.{ h * 2 * d, r })) return error.GlmKvBGeometry;
        const cube = try g.reshape(x, &.{ h, 2 * d, r });
        const key = try g.contiguous(try g.transpose(try g.sliceAxis(cube, 1, 0, d), &.{ 0, 2, 1 }));
        const val = try g.contiguous(try g.sliceAxis(cube, 1, d, 2 * d));
        try evalAll(&.{ key, val });
        const base = name[0 .. name.len - tail.len];
        try w.put(try std.mem.concat(a, u8, &.{ base, ".embed_q.weight" }), g.escape(key));
        try w.put(try std.mem.concat(a, u8, &.{ base, ".unembed_out.weight" }), g.escape(val));
        w.remove(name);
    }
}

/// Each routed layer's experts, stored one by one, as one `[E, out, in]` bank and scale grid a projection. A bank is
/// evaluated before the next is stacked, so one bank's sources at most sit beside it.
fn stackExperts(w: *Weights, c: *const Config, s: mlx.mlx_stream) !void {
    var arena = std.heap.ArenaAllocator.init(w.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tail = ".mlp.experts.0.gate_proj.weight";
    for (try names(w, a, tail, false)) |first| {
        const base = first[0 .. first.len - ".0.gate_proj.weight".len];
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            for ([_][]const u8{ "weight", "weight_scale_inv" }, [_][]const u8{ "weight", "scales" }) |leaf, bank_leaf| {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                for (0..c.num_experts) |e| {
                    const name = try std.fmt.allocPrint(a, "{s}.{d}.{s}.{s}", .{ base, e, proj, leaf });
                    const x = w.get(name) orelse {
                        log.err("MISSING WEIGHT: {s}\n", .{name});
                        return error.MissingWeight;
                    };
                    try mlx.check(mlx.mlx_vector_array_append_value(vec, x));
                    w.remove(name);
                }
                var bank = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(bank);
                try mlx.check(mlx.mlx_stack_axis(&bank, vec, 0, s));
                try mlx.check(mlx.mlx_array_eval(bank));
                try w.put(try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ base, proj, bank_leaf }), bank);
            }
        }
    }
}

fn evalAll(xs: []const Array) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// The trunk's config at a rank's widths: its share of the heads, the dense and the expert widths.
pub fn rankConfig(c: *const Config, ranks: u32) Config {
    var r = c.*;
    inline for (.{ "linear_num_key_heads", "linear_num_value_heads", "num_attention_heads", "num_key_value_heads", "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size" }) |f| @field(r, f) /= ranks;
    return r;
}

/// Whether `ranks` ranks can share the pack: whole heads and an even vocabulary, and every FP8 width they split in
/// whole 128-wide scale blocks.
pub fn splits(c: *const Config, ranks: u32) bool {
    const block = ranks * 128;
    return c.linear_num_key_heads % ranks == 0 and c.num_attention_heads % ranks == 0 and c.vocab_size % ranks == 0 and
        c.num_attention_heads * c.dsa_head_dim % block == 0 and c.intermediate_size % block == 0 and
        c.moe_intermediate_size % block == 0 and c.shared_expert_intermediate_size % block == 0;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");
const config = @import("../config.zig");

test "glm53_tp: each rank holds its half of the tiny pack under the trunk's names" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.files(arena.allocator());
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    var p: kit.abi.plugin.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const at = "model.language_model.layers.";
    for ([_]u32{ 0, 1 }) |rank| {
        var w = try rankWeights(testing.io, testing.allocator, dir, config.of(&p), .{ .rank = rank, .size = 2 }, s);
        defer w.deinit();
        for ([_]struct { []const u8, []const c_int }{
            .{ "lm_head.weight", &.{ 128, 128 } },
            .{ "model.language_model.embed_tokens.weight", &.{ 256, 128 } },
            .{ at ++ "0.attn_hc.fn", &.{ 24, 512 } },
            .{ at ++ "0.self_attn.q_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.self_attn.q_conv1d.weight", &.{ 128, 1, 4 } },
            .{ at ++ "0.self_attn.f_a_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.self_attn.A_log", &.{1} },
            .{ at ++ "0.self_attn.o_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.mlp.gate_proj.weight", &.{ 128, 128 } },
            .{ at ++ "0.mlp.down_proj.weight_scale_inv", &.{ 1, 1 } },
            .{ at ++ "3.self_attn.embed_q.weight", &.{ 1, 128, 128 } },
            .{ at ++ "3.self_attn.unembed_out.weight", &.{ 1, 128, 128 } },
            .{ at ++ "3.self_attn.indexer.wq_b.weight", &.{ 256, 128 } },
            .{ at ++ "3.mlp.gate.weight", &.{ 3, 128 } },
            .{ at ++ "3.mlp.experts.up_proj.weight", &.{ 3, 128, 128 } },
            .{ at ++ "3.mlp.experts.down_proj.scales", &.{ 3, 1, 1 } },
            .{ at ++ "3.mlp.shared_experts.down_proj.weight", &.{ 128, 128 } },
        }) |want| try testing.expectEqualSlices(c_int, want[1], mlx.getShape(w.get(want[0]) orelse return error.MissingWeight));
        for ([_][]const u8{ at ++ "4.enorm.weight", "model.visual.post_layernorm.weight", at ++ "3.mlp.experts.2.up_proj.weight" }) |gone| try testing.expect(w.get(gone) == null);
    }
}

test "glm53_tp: a whole tensor is cut to the rank's part, and a part cut for the other rank is refused" {
    const vals = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const name = "model.language_model.layers.0.mlp.down_proj.weight";
    for ([_]u32{ 0, 1 }, [_][4]f32{ .{ 0, 1, 4, 5 }, .{ 2, 3, 6, 7 } }) |rank, want| {
        var w = Weights.init(testing.allocator);
        defer w.deinit();
        try w.put(name, mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4 }, 2, .float32));
        try cut(&w, .{ .rank = rank, .size = 2 });
        const x = w.get(name).?;
        try mlx.check(mlx.mlx_array_eval(x));
        try testing.expectEqualSlices(f32, &want, (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..4]);
        try w.tensor_parts.put(w.allocator, w.map.getKey(name).?, .{ .rank = rank, .size = 2 });
        try cut(&w, .{ .rank = rank, .size = 2 });
        try testing.expectEqualSlices(c_int, &.{ 2, 2 }, mlx.getShape(w.get(name).?));
        try w.tensor_parts.put(w.allocator, w.map.getKey(name).?, .{ .rank = rank ^ 1, .size = 2 });
        try testing.expectError(error.DistTensorPartMismatch, cut(&w, .{ .rank = rank, .size = 2 }));
    }
}
