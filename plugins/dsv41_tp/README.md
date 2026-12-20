# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin. Each Mac holds half of every attention head, output group and
expert, and half of every Engram table. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load. The model code is a copy of the one in the server build at
`60ae12c3e`.

The plugin claims a `deepseek_v41` pack only when the pack holds the sidecar `mlx-serve-dsv41_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name on one Mac, on a group that is not
two ranks, on a GPU without matrix units (before Apple M5), and where a rank's Engram tables were cut for the other
rank. The last two refuse on both Macs before either reads a weight.

**Served:** text, one request at a time. **Not served:** images, speculative decoding, the prefix cache, ablation,
steering, streamed experts. Each turn reads its whole prompt again.

## What it needs

- mlx-serve main plus [#1793](https://github.com/ddalcu/mlx-serve/pull/1793) (head `08abc55df`), which loads packs whose
  tensors are already cut for one rank. Build the server and the kit from that same tree.
- TODO: once #1793 merges, move `MLX_SERVE_REF` to a main commit that has it. Until then `MLX_SERVE_REF` names the
  commit the model was copied from.
- Two Macs with an M5 or later, joined over Thunderbolt.

## Build and test

```sh
# in an mlx-serve checkout of main with #1793 merged
zig build kit -Doptimize=ReleaseFast
ln -sfn "$PWD"/zig-out/kit/mlx-serve-plugin-kit-* <this repo>/.kit/kit
mlx_lib="$PWD/lib/mlx/lib"

cd <this repo>/plugins/dsv41_tp
zig build test
zig build gpu-test -Dmlx-lib="$mlx_lib"
zig build -Doptimize=ReleaseFast
mlx-serve plugin check zig-out/lib/libdsv41_tp.dylib
mlx-serve plugin install zig-out/lib/libdsv41_tp.dylib
```

`gpu-test` runs the kernel and pair tests on an M5 or later only; elsewhere they are skipped.

Install on both Macs, set `"enabled": true` for `dsv41_tp` in `~/.mlx-serve/plugins.json`, and put
`mlx-serve-dsv41_tp.json` beside `config.json` in each Mac's pack. A pack that `dist-cut` already split works as it is:
only the sidecar is new. Then start the pair with `--dist tensor`.

## Layout

| Path | What it is |
|---|---|
| `config.zig`, `plugin.zig` | The claim, the refusals, the two ranks' load check, the forward |
| `src/engram_table.zig`, `src/deepseek_v41/engram.zig` | Engram tables read by row, whole or cut for a rank, and the row exchange (copied and changed) |
| `src/shard.zig` | The cut of a rank's half from a whole pack (copied) |
| `src/cell.zig`, `src/kernel_text.zig` | The copied code's process-wide state and kernel text |
| `src/pair_test.zig` | Both ranks in one process, which must end on the same logits |
| `src/deepseek_v41/`, `src/deepseek_v4/`, `src/glm5_next/`, `src/kernels/`, `src/gather_qmm_nax.zig`, `src/wide_tail.zig` | Copied from mlx-serve |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it.
