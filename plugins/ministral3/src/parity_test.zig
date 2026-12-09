//! This plugin's table, driven as the server's driver drives it (`kit.bases.trunk`), against mlx-lm's `mistral3`
//! model (`tests/dump_ministral3_fixtures.py`). Batched rows: `mlx-serve plugin check` (conformance) over the fixture.
//! copied_from: mlx-serve src/plugins/llama/ministral3_fixtures.zig (thoro/mlx-serve pr/ministral3), over the kit's
//! trunk in place of the engine's driver.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const parity = kit.testing.parity;
const Trunk = kit.bases.trunk.Trunk;
const Cache = kit.bases.trunk.Cache;
const table = @import("../plugin.zig").table;

const testing = std.testing;

const Fixture = struct {
    trunk: Trunk,
    fx: kit.weights.load.Weights,
    ids: []const i32,
    ref: []f32,
    no_temp: []f32,
    v: usize,
    s: mlx.mlx_stream,

    /// The pack and logits `MINISTRAL3_MODEL` / `MINISTRAL3_FIXTURE` name; SkipZigTest without them.
    fn open(f: *Fixture) !void {
        const model_dir = std.mem.span(std.c.getenv("MINISTRAL3_MODEL") orelse return error.SkipZigTest);
        const fixture_path = std.mem.span(std.c.getenv("MINISTRAL3_FIXTURE") orelse return error.SkipZigTest);
        if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        f.s = mlx.gpuStream();
        f.trunk = try Trunk.parse(io, a, model_dir, &.{&table}, "{}");
        errdefer f.trunk.close(false);
        try f.trunk.load(io, a, model_dir, f.s, null);
        errdefer f.trunk.table.unload(f.trunk.model);
        f.fx = try kit.weights.load.loadWeightsSingleFile(a, fixture_path);
        errdefer f.fx.deinit();
        const ids_arr = f.fx.get("input_ids") orelse return error.MissingFixtureTensor;
        try mlx.check(mlx.mlx_array_eval(ids_arr));
        f.ids = (mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable)[0..mlx.mlx_array_size(ids_arr)];
        f.v = f.trunk.parsed.shell.vocab_size;
        f.ref = try parity.qwen4ReadF32(a, f.fx.get("logits_full") orelse return error.MissingFixtureTensor, f.s);
        errdefer a.free(f.ref);
        f.no_temp = try parity.qwen4ReadF32(a, f.fx.get("logits_no_temp") orelse return error.MissingFixtureTensor, f.s);
    }

    fn close(f: *Fixture) void {
        testing.allocator.free(f.no_temp);
        testing.allocator.free(f.ref);
        f.fx.deinit();
        f.trunk.close(true);
    }

    fn row(f: *const Fixture, all: []const f32, t: usize) []const f32 {
        return all[t * f.v ..][0..f.v];
    }

    /// The logits of `ids` after what `cache` holds, read to the host (owned by the testing allocator).
    fn logits(f: *Fixture, cache: *Cache, ids: []const i32) ![]f32 {
        const arr = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
        defer _ = mlx.mlx_array_free(arr);
        const out = try f.trunk.forward(cache, arr, .{ .hidden = false });
        defer _ = mlx.mlx_array_free(out);
        return parity.qwen4ReadF32(testing.allocator, out, f.s);
    }
};

test "ministral3 fixture: one-shot and chunked prefill + decode vs mlx-lm's mistral3 (MINISTRAL3_MODEL, MINISTRAL3_FIXTURE)" {
    // 40 tokens across an 8-token rope window: YaRN's spectrum and four steps of the query temperature.
    // Bar: rows agree, no decided row picks another token, and beta 0's logits are farther away than the pack's beta.
    var f: Fixture = undefined;
    try f.open();
    defer f.close();
    const a = testing.allocator;
    const T = f.ids.len;
    const layers = f.trunk.parsed.shell.num_hidden_layers;

    var one = try Cache.init(a, layers);
    defer one.deinit();
    const ours = try f.logits(&one, f.ids);
    defer a.free(ours);
    const want = parity.qwen4CompareRows(ours, f.ref, T, f.v);
    const without = parity.qwen4CompareRows(ours, f.no_temp, T, f.v);
    std.debug.print("[ministral3 fixture] one-shot {d} rows: min cos {d:.5} (beta 0: {d:.5}), argmax {d}/{d}\n", .{ want.rows, want.min_cos, without.min_cos, want.argmax_agree, want.rows });
    try testing.expect(want.min_cos > 0.995 and parity.decidedMisses(ours, f.ref, T, f.v) == 0);
    try testing.expect(want.min_cos > without.min_cos + 1e-3);

    var chunked = try Cache.init(a, layers);
    defer chunked.deinit();
    const t_pre = T - 10;
    for ([_][2]usize{ .{ 0, 5 }, .{ 5, t_pre } }) |c| a.free(try f.logits(&chunked, f.ids[c[0]..c[1]]));
    var worst: f64 = 1.0;
    var misses: usize = 0;
    for (t_pre..T) |t| {
        const r = try f.logits(&chunked, f.ids[t .. t + 1]);
        defer a.free(r);
        worst = @min(worst, parity.qwen4CompareRows(r, f.row(f.ref, t), 1, f.v).min_cos);
        misses += parity.decidedMisses(r, f.row(f.ref, t), 1, f.v);
    }
    std.debug.print("[ministral3 fixture] chunked prefill + {d} decode steps: min cos {d:.5}, decided misses {d}\n", .{ T - t_pre, worst, misses });
    try testing.expect(worst > 0.995 and misses == 0);
}
