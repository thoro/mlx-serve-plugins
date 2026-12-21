# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin. Each Mac holds half of every attention head, output group and
expert, and half of every Engram table. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load. The model code is a copy of the one in the server build at
`60ae12c3e`.

The plugin claims a `deepseek_v41` pack only when the pack holds the sidecar `mlx-serve-dsv41_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name on one Mac, on a group that is not
two ranks, on a GPU without matrix units (before Apple M5), and where a rank's Engram tables were cut for the other
rank. The last two refuse on both Macs before either reads a weight.

**Served:** text. The live requests decode together, one token each a step, and a request alone drafts with the model's own
DSpark stages. **Not served:** images, the prefix cache, ablation, steering, streamed experts. Each turn reads its whole
prompt again, and a prompt runs alone: the other requests wait for it.

## Batched decode

Each request has a decode state of its own (window, compressed rows, index keys, open pool, token history, the prompt's
read-ahead), named by the host's slot id, made by the request's first forward and freed by `release_slot`. A step over N
requests makes the same three kinds of exchange one request's step makes, each carrying N rows: two sums a layer, one gather
an Engram layer, one gather for the logits. The host's `--max-concurrent` sets how many requests are live; past 32 a step
runs as several.

Plain steps of 2–16 requests use the same fused attention input and query projections as a solo step
in groups of up to six. Where those kernels decline, B3's compiled projections take all rows together.
For MXFP8 output weights the fused kernel merges up to eight rows at once, keeping the heads in FP32 through
inverse RoPE and the grouped `wo_a` sums. Rounding them earlier can change which compressed rows the next
layer selects. Where that kernel declines, the batch uses B3's compiled attention output.
After each request's hidden state is collapsed, a single final norm and vocabulary projection cover the whole batch.
One request, draft verification and steps of 17–32 requests keep their original kernels.
Each request reads and updates its own state. The two ranks must agree on verified IDs and logits, and a repeat
of the same batch must be bit-exact. Changing the batch shape can change rounding, as in mlx-serve #727.
For the 16-user comparison, repeat B3 and the plugin with the same requests in the same order. Check that each
build repeats exactly. At the first differing greedy token of a request, B3's top-two logprob gap on the shared
prefix must be **under 0.05 nats**. If the plugin picks a lower-ranked token, its gap from B3's winner must
also meet that bound. The fixture applies the same rule using solo logits on fixed prefixes.

## Drafts

A pack with DSpark stages drafts for a request that decodes alone: the stages propose a block of tokens, the trunk checks
them in one step, and the round commits the ones the trunk would have picked itself. Greedy output is the same with drafts
as without, byte for byte, because a round's rows run on the batched step's one-row words (`batch.verify`) and a refused
draft leaves nothing behind in the request's state. Both Macs hold half of every stage, draft the same block and verify the
same rows: the ids and confidences both act on are gathered. A request that shares a step decodes plainly from then on.

The draft test checks the exact kept prefix against plain steps with the same batch history. A shared
step can change rounding in the stored window and compressed rows, even if the winning token stays
the same. The next three rounds must each commit one token and match the plain continuation after
that same shared step. Against an entirely solo run, each changed pick must still be within the
strict 0.05-nat bound on the same input prefix.

The host must run a plugin's draft rounds on both ranks (`Caps.tensor_native_drafter`). Built against a kit without that bit
the plugin loads no stages. `--no-mtp`, or the model's `"mtp": false` on both Macs, leaves them out too.

## What it needs

- mlx-serve with batched text decode for tensor plugins (`Caps.tensor_batched`), the loader fix for plugins that keep no
  host weights, and for drafts `Caps.tensor_native_drafter`. None is on main yet (links pending); this version was built
  against `229dc29ac`, which has all three on top of [#1793](https://github.com/ddalcu/mlx-serve/pull/1793).
  Build the server and the kit from that same tree.
  `MLX_SERVE_REF` stays the commit the model code was copied from (`60ae12c3e`, see `NOTICE`).
- The same plugin version on both Macs: the load refuses two different ones.
- Two Macs with an M5 or later, joined over Thunderbolt.

## Build and test

```sh
# in an mlx-serve checkout that has the changes above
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

`gpu-test` runs the kernel, pair, batch and draft tests on an M5 or later only; elsewhere they are skipped. Its slot and refusal
tests run everywhere, and so does "the host's weight load accepts a pack this plugin keeps nothing of", which fails with
`NoWeightFiles` without the loader fix above.
`DSV41TP_PROFILE=1` on rank 0 logs where a batched decode step's time goes, every 32 steps (`src/deepseek_v41/trace.zig`).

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
| `src/deepseek_v41/dspark.zig`, `src/deepseek_v41/round.zig` | The drafter (copied and changed), and what a round verifies and keeps |
| `src/pair_test.zig` | Both ranks in one process, which must end on the same logits and the same draft rounds |
| `src/batch_test.zig` | Exact batch repeats and near-tied picks against solo steps |
| `src/draft_test.zig` | Draft rounds against plain steps: tokens, logits and the state left behind |
| `tests/` | The one-request pin against `07234cb` |
| `src/write_fixture.zig` | `zig build fixture`: the pair test's pack, on disk |
| `src/deepseek_v41/`, `src/deepseek_v4/`, `src/glm5_next/`, `src/kernels/`, `src/gather_qmm_nax.zig`, `src/wide_tail.zig` | Copied from mlx-serve |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it.
