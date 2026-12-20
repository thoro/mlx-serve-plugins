# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin. Each Mac holds half of every attention head, output group and
expert, and half of every Engram table. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load. The model code is a copy of the one in the server build at
`60ae12c3e`.

The plugin claims a `deepseek_v41` pack only when the pack holds the sidecar `mlx-serve-dsv41_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name on one Mac, on a group that is not
two ranks, on a GPU without matrix units (before Apple M5), and where a rank's Engram tables were cut for the other
rank. The last two refuse on both Macs before either reads a weight.

**Served:** text. The live requests decode together, one token each a step. **Not served:** images, speculative decoding,
the prefix cache, ablation, steering, streamed experts. Each turn reads its whole prompt again, and a prompt runs alone: the
other requests wait for it.

## Batched decode

Each request has a decode state of its own (window, compressed rows, index keys, open pool, token history, the prompt's
read-ahead), named by the host's slot id, made by the request's first forward and freed by `release_slot`. A step over N
requests makes the same three kinds of exchange one request's step makes, each carrying N rows: two sums a layer, one gather
an Engram layer, one gather for the logits. The host's `--max-concurrent` sets how many requests are live; past 16 a step
runs as several.

A request's logits do not depend on who shares its steps. Work on a request's state runs on its own. A weight is read once
for several rows only by kernels that compute each row apart or that copy MLX's one-row kernel, and the load checks the copy
against MLX on that GPU (`batch.zig`). The output head, and a layer the fused kernels decline, run a row at a time.

There is no speculative decoding on this route. The host runs a plugin's draft rounds on rank 0 only, so a drafter would
leave rank 1 behind in its sums. The plugin therefore sets no `native_drafter` and no `Caps.verify_truncates`, and it
refuses a verify forward by name.

## What it needs

- mlx-serve with batched text decode for tensor plugins (`Caps.tensor_batched`) and the loader fix for plugins that keep no
  host weights. Neither is on main yet (links pending); this version was built against `8d9d4bfb3`, which has both on top of
  [#1793](https://github.com/ddalcu/mlx-serve/pull/1793). Build the server and the kit from that same tree.
  `MLX_SERVE_REF` stays the commit the model code was copied from (`60ae12c3e`, see `NOTICE`).
- The same plugin version on both Macs: the load refuses two different ones.
- Two Macs with an M5 or later, joined over Thunderbolt.

## Build and test

```sh
# in an mlx-serve checkout that has both changes above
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

`gpu-test` runs the kernel, pair and batch tests on an M5 or later only; elsewhere they are skipped. Its slot and refusal
tests run everywhere, and so does "the host's weight load accepts a pack this plugin keeps nothing of", which fails with
`NoWeightFiles` without the loader fix above.

`tests/test_one_slot_pin.sh "$PWD/../../.kit/kit" "$mlx_lib"` builds this version and `07234cb` and compares one request's
logits byte for byte. Run it after any change to the decode path (M5 or later).

To try a real server without a real pack, write the pair test's tiny one, already marked, into a new or empty folder on
each Mac:

```sh
zig build fixture -- /path/to/models/dsv41-tiny
```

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
| `src/deepseek_v41/batch.zig` | One decode step over several requests |
| `src/pair_test.zig` | Both ranks in one process, which must end on the same logits |
| `src/batch_test.zig` | Batched steps against each request alone, byte for byte |
| `tests/` | The one-request pin against `07234cb` |
| `src/write_fixture.zig` | `zig build fixture`: the pair test's pack, on disk |
| `src/deepseek_v41/`, `src/deepseek_v4/`, `src/glm5_next/`, `src/kernels/`, `src/gather_qmm_nax.zig`, `src/wide_tail.zig` | Copied from mlx-serve |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it.
