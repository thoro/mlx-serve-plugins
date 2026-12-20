# glm53_tp

GLM-5.3-Flash's FP8 release on two Macs, as an outside model plugin. Each Mac holds half of every attention head, dense
layer, expert and vocabulary row. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load: two sums a layer, and one gather for the logits.

The weights stay as released: E4M3 codes with one F32 scale per 128 x 128 block. Activations are scaled at run time, per
row and 128 columns. The plugin brings its own Metal kernels for that: up to 16 rows as a GEMV, 17 to 2,048 as a GEMM. A
wider call is cut into spans of at most 2,048 rows, because the host's prompt chunk defaults to 8,192.

The plugin claims a `glm5_next` pack only when the pack holds the sidecar `mlx-serve-glm53_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name:

- on one Mac, or on a group that is not two ranks;
- without a physical Apple GPU;
- with any other weight layout than `quant_method` fp8, `fmt` e4m3, `activation_scheme` dynamic and
  `weight_block_size` [128, 128].

**Served:** text, one request at a time. **Not served:** images, speculative decoding, the prefix cache, streamed
experts, layer capture. Each turn reads its whole prompt again.

There is no speculative decoding on this route. The host runs a plugin's draft rounds on rank 0 only (mlx-serve
`src/engines/mlx/spec/wiring.zig:61`, `src/engines/mlx/plugin/driver.zig:1937`), so a drafter would leave rank 1
behind in its sums. The plugin therefore sets no `native_drafter` and no `Caps.verify_truncates`.

## What it needs

- mlx-serve main at or after `3b69b6236`, where [#1793](https://github.com/ddalcu/mlx-serve/pull/1793) merged. It loads
  packs whose tensors are already cut for one rank. Build the server and the kit from that same tree (tested with
  `7072789773b4`).
- The host fix for plugins that keep no host weights (link pending). Without it a pair's load ends in `NoWeightFiles`.
- Two Macs with 256 GB, joined over Thunderbolt. A rank holds about 161 GB of weights.

## The pack

Either the whole release on both Macs (328 GB each, cut while it loads), or on each Mac the pack of its own rank
(166 GB) in #1793's format. Every tensor keeps its name; a cut one keeps the first half on rank 0:

| Tensors | Cut |
|---|---|
| `lm_head`; KDA `q/k/v_proj`, `f_b/g_b/b_proj`; sparse attention `q_b_proj`, `kv_b_proj` | rows |
| `q/k/v_conv1d`, `A_log`, `dt_bias` | first axis |
| every `self_attn.o_proj` | columns |
| `gate_proj`, `up_proj` of dense layers, experts and shared experts | rows |
| their `down_proj` | columns |
| everything else | whole on both |

An FP8 weight and its `weight_scale_inv` are cut on the same axis. Main's `dist-cut` does not know this layout.

## Build and test

```sh
# in an mlx-serve checkout of main at or after 3b69b6236
zig build kit -Doptimize=ReleaseFast
ln -sfn "$PWD"/zig-out/kit/mlx-serve-plugin-kit-* <this repo>/.kit/kit
mlx_lib="$PWD/lib/mlx/lib"

cd <this repo>/plugins/glm53_tp
zig build test
zig build gpu-test -Dmlx-lib="$mlx_lib"
zig build -Doptimize=ReleaseFast
mlx-serve plugin check zig-out/lib/libglm53_tp.dylib
mlx-serve plugin install zig-out/lib/libglm53_tp.dylib
```

`gpu-test` runs the kernel, split and pair tests on a Mac's GPU only; elsewhere they are skipped.

Install on both Macs, set `"enabled": true` for `glm53_tp` in `~/.mlx-serve/plugins.json`, and put
`mlx-serve-glm53_tp.json` beside `config.json` in each Mac's pack. Then start the pair with `--dist tensor`.

## Layout

| Path | What it is |
|---|---|
| `config.zig`, `plugin.zig` | The claim, the parse, the refusals, the prompt's spans |
| `src/load.zig` | A rank's half of the pack, its experts stacked into banks |
| `src/trunk.zig` | Those weights bound into the kit's KDA-hybrid trunk (copied, trimmed). The kit's own loader can also stream experts, which a plugin cannot link in its tests |
| `src/rank.zig` | A rank's half of each sublayer, and the sums that join the halves |
| `src/glm/` | The layer loop, hyper-connections and sparse attention of mlx-serve's `glm5_next` (copied, trimmed) |
| `src/fp8/` | The FP8 kernels with their host reference and kernel contract (copied), and the two-rank split held to it |
| `src/fixture.zig`, `src/pair_test.zig` | A tiny FP8 pack, and both ranks over it in one process against the whole model |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it. The kernels come from a branch that is not upstream (`467a3883e`), the two-rank sublayers from our
first pair (`c5ab97a54`).
