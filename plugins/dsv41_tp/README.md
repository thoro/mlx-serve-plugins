# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin. Each Mac holds half of every attention head, output group and
expert, and half of every Engram table. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load. The model code is a copy of the one in the server build at
`60ae12c3e`.

It needs a server that runs a plugin's group, draft and image rounds on both ranks. Version 0.5.1 is built and tested
with [mlx-serve mac-20261223](https://github.com/thoro/mlx-serve/releases/tag/mac-20261223).

The plugin claims a `deepseek_v41` pack only when the pack holds the sidecar `mlx-serve-dsv41_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name on one Mac, on a group that is not
two ranks, on a GPU without matrix units (before Apple M5), and where a rank's Engram tables were cut for the other
rank. The last two refuse on both Macs before either reads a weight.

The plugin serves text, and images where the pack has the vision tower and the host has `Caps.tensor_media`. Live
requests decode together and can draft together with the model's DSpark stages. Steering and streamed experts
are unsupported. See Ablation for what it takes of that.

## Images

Rank zero reads the vision tower (785 MB) from the pack for each image and frees it after. The host then sends each
prompt step's image rows to both ranks. An image's rows replace the image token's embedding, pick their experts by the
router's image bias (`ffn.gate.bias_vl`) and pass the Engram layers unwritten, and no n-gram reaches across them, as in
the server's own `deepseek_v41`. The load logs how many layers have the image bias. Decode steps and drafts carry no
image rows. A saved prompt is found again only with the same images.

## RAM prefix cache

A host that mirrors the plugin cache hooks across tensor ranks can reuse a previous prompt through its
penultimate token. The last token runs again to produce fresh logits. By default a longer prompt starts
cold and saves its own boundary. With `DSV41TP_SPEED=prefix` or `1`, a longer prompt can resume at a
shorter saved boundary. This changes prefill shapes and can change token probabilities. Both ranks must hold matching snapshots. A mismatch restarts
the request cold.

Each rank retains its own windows, compressed rows, index keys, unfinished pooling rows, Engram history
and DSpark windows. The host owns the snapshots and budgets their resident bytes. The plugin supports
whole boundaries in RAM only. Shorter cuts, incomplete prefill chunks and disk import or export are
unsupported. Prefix caching uses the existing weight and compute precision for the loaded model.

## Weight precision and speed

With no setting, or with `DSV41TP_SPEED=0`, a dense vocabulary head stays dense. The plugin checks that
the two ranks selected the same setting before loading the weights. Set the environment variable on both
processes before launch. Unknown values fall back to the default.

**To serve at full speed, set `DSV41TP_SPEED=all` on both ranks.** It is `1` plus every setting below that was measured
as a gain on two M5 Ultra Macs, at the value it was measured with (`src/deepseek_v41/settings.zig`). A setting given on
its own keeps its own value, and `0` turns it off. The expert vote is not part of it, because it runs fewer experts: add
`DSV41TP_EXPERT_VOTE=3,1,65` for more speed from about 16 requests.

| DSV41TP_SPEED | Vocabulary head | Multi-slot attention |
|---|---|---|
| `0` | As stored in the pack | FP32 merge through inverse RoPE and MXFP8 `wo_a` when available |
| `prefix` | As stored in the pack | Same as `0`, also reuse shorter prompt boundaries |
| `head8` | Convert a dense head to affine 8-bit, as B3 does by default | Same as `0` |
| `1` | Same as `head8` | Use grouped projections and round merged heads to the activation dtype before `wo_a` |

All three opt-ins can change rounding or precision. They can change the next token, and early rounding can change subsequent index picks.
Speed mode batches the hidden-copy reductions for the vocabulary head and the drafter's target
activations. Each token keeps its own weights. Grouped speed mode permits compiled attention
inputs up to 64 rows. It batches the projections
and normalization of accepted draft rows across slots. When a draft has more than 16 rows across
multiple slots, adjacent slots with equal window lengths share the stage attention launches.
For a solo verify, `1` also permits a joined vocabulary projection and the matrix-unit output projection
for four to six consecutive queries. At six queries a specialized MXFP8 `wo_b` kernel can run
after a load-time probe matches MLX's six-row output byte for byte on every layer of the shard.
The dense solo projection shares weights across verified tokens
only after a byte comparison against the loaded shard's one-row products.

## Batched decode

Each request has a decode state of its own (window, compressed rows, index keys, open pool, token history, the prompt's
read-ahead), named by the host's slot id, created by a prompt or restore and freed by `release_slot`. A step over N
requests makes the same three kinds of exchange one request's step makes, each carrying N rows: two sums a layer, one gather
an Engram layer, one gather for the logits. The host's `--max-concurrent` sets how many requests are live; past 32 a step
runs as several.

Grouped verification supports 16 slots, up to 64 with `DSV41TP_GROUP_SLOTS`, and up to 256 total rows. The input and query projections put
six-row tiles in the same grid. Up to eight slots share an attention launch when their index widths
match. Each slot writes its own window once and each query sees only its causal prefix. The MXFP8 output
projection uses independent eight-row tiles, with separate counters to preserve head summation order.
The expert kernels process up to 64 rows at a time. Plain steps above 16 slots retain per-row vocabulary
products. Greedy verification exchanges a score and token ID per row on each rank.

Set `DSV41TP_SPLIT_MERGE=1` to let a grouped attention merge read two matching
blocks of FP32 partials directly. This avoids an intermediate concatenation and
preserves the per-row reduction order and RoPE positions. It defaults off.
A group with more blocks, above 16 requests, merges them two at a time.

With `DSV41TP_SPEED=1`, set `DSV41TP_OVERLAP_ENGRAM=1` on both ranks to
submit local attention for layer zero while the first Engram packet is
being prepared for layer one. The gather still precedes the first sum.
With `2` layer zero's first sum and its experts are submitted too, and the
gather runs between the layer's two sums. The two Macs refuse to load with
different settings. This scheduling experiment defaults off.

Set `DSV41TP_MOE_PACK=1` on both ranks to try interleaved FP32 activations for
the routed MXFP4 gate and up projections at 32–64 rows. The kernel widens each
BF16 word once, preserving its bits and every row's product order. The shared
expert still reads the original rows. This experiment defaults off and needs
one extra 1.25 MiB buffer per outstanding 64-row layer at width 5120.

With `DSV41TP_SPEED=1`, more settings change grouped rounds. All default off,
and the load is refused unless both ranks have the same values.

| Setting | Effect |
|---|---|
| `DSV41TP_MOE_NAX=1` | runs the experts of 33 to 128 rows on the matrix units, in one launch each way. Rounding differs. The next two need it. |
| `DSV41TP_ROUND_ROWS=80` | lets a greedy group verify up to 80 rows a round, 64 to 128, instead of 64. Above 64 each request drafts its whole block and the likeliest rows are kept. |
| `DSV41TP_EXPERT_VOTE=3` | **lossy.** Each row keeps its 3 strongest experts, 1 to 5. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. A reply then depends on the requests it shares a round with. |
| `DSV41TP_EXPERT_VOTE=3,2` | **lossy.** The same up to 96 rows. From 97 rows each row keeps only its 2 strongest experts, and a weaker pick that only two rows share moves too. `3,2,65` starts that at 65 rows, and `3,1,65,3` also moves weaker picks that three rows share (2 to 5). |
| `DSV41TP_ATTN_SPLITS=5` | rounding. From 33 rows a grouped round cuts each row's attention into at most 5 parts, or as many as its keys need, where a single request takes up to 8. |
| `DSV41TP_ENGRAM_WIDE=1` | runs the two Engram projections of 33 and more rows on the matrix units. Rounding differs. `zig build engram-bench` compares both paths. |
| `DSV41TP_DRAFT_EXPERTS=1` | runs the experts of a draft group of 33 to 160 rows on the matrix units, with the vote of `DSV41TP_EXPERT_VOTE` if it is on. `=B,A` votes by a rule of its own: a row keeps its `B` strongest picks, and other picks of at most `A` rows move. The trunk checks every draft, so this changes how many are accepted, not the reply. Needs `DSV41TP_MOE_NAX`. |
| `DSV41TP_WIDE_PROJ=1` | from 33 rows, runs the attention output projections on kernels that feed the FP8 codes to the matrix units (macOS 27 and later), and the index layers' products over all rows at once. Rounding differs. `zig build wide-proj-bench` compares both paths. |
| `DSV41TP_INT8_HEAD=1` | from 33 rows, runs the output head as int8 times int8 on the matrix units (macOS 27 and later). Drafts take its scores, which changes how many are accepted. The trunk's greedy picks are scored again from the pack's BF16 weights, so they no longer carry the 8-bit head's rounding. Keeps about 1 GB more a Mac. `zig build int8-head-bench` compares both heads. |
| `DSV41TP_DRAFT_AHEAD=1` | submits the next round's drafts when a greedy round closes, so they run while the host hands out the tokens and plans. Drafts of a request that leaves are dropped, a new request is drafted inside its first round. Set `MLX_SERVE_TP_STEP_BELL=1` on the host with it: a plan sent on the RDMA link waits behind the drafts' exchanges |
| `DSV41TP_SAMPLED=1` | runs the round of a sampled request, alone or in a group, as one fused round. Each verify row draws a word from its own temperature, top-p, top-k and min-p, and a draft stays while it is the word drawn, so replies follow the same distribution as before. The ranks exchange a few drawn words and masses a row in place of the whole vocabulary. Off, or for a request with both top-k and top-p, it takes the split round. `zig build sampled-bench` times the draw |
| `DSV41TP_DRAFT_BLOCK=7` | drafts up to 7 tokens a request (at most 8) where the pack's drafter was trained on 5, as long as a group's drafts fit one launch of 160 rows. The trunk checks every draft, so replies keep their quality. How many of the extra tokens hold is up to the drafter. The solo Markov kernels take 5 only, so a longer block uses the plain chain |
| `DSV41TP_GROUP_SLOTS=32` | groups up to that many requests a round, 16 to 64, at most half of `DSV41TP_ROUND_ROWS`. Needs `DSV41TP_MOE_NAX`, and a server that carries groups above 16 to the second Mac. |

Use `zig build moe-bench -Doptimize=ReleaseFast -Dmlx-lib=<MLX lib directory>`
on Metal to check the experiment without loading the model. The benchmark
allocates about 2.3 GiB of synthetic weights for one rank and uses a common
route plan for both kernels. It requires identical BF16 gate/up outputs before
reporting the median time per launch in microseconds, including packing.
The `[m9-pack]` lines cover 48, 60 and 64 rows. Positive `saved_us` favors packing.

Each request reads and updates its own state. The two ranks must agree on verified IDs and logits, and a repeat
of the same batch must be bit-exact. Changing the batch shape can change rounding, as in mlx-serve #727.
For the 16-user comparison, repeat each build with the same requests in the same order. Check that each
build repeats exactly. At the first differing greedy token, use solo logits on the shared prefix. Both the
top-two logprob gap and the deficit of the changed pick must be **under 0.05 nats**. Compare B3 against
its own solo answers too, since its grouped kernels can change picks. Compare like head precisions.

## Ablation

A request or a model setting can name an ablation profile (`--ablation-profiles` on the host) when the profile is layered
(manifest version 2) and its one site is the attention output. Each trunk layer then writes `y - s (y . q) r` with that
layer's rows of the profile, on both ranks. Other profiles are refused. The DSpark stages draft without it and the
trunk checks every draft. An ablated request drafts in rounds of its own, outside the groups. It continues only a prompt
cache written under the same profile and strength, unless its setting shares the cache.

## Drafts

With DSpark enabled, P9 can send up to 16 slots together (see `DSV41TP_GROUP_SLOTS` for more). Staged drafts reserve a row per slot for its
committed token and fit the proposals in the remaining rows of one 64-row expert pass. This leaves
three proposals per slot at 16 users and the full five at ten or fewer. Host copies may be longer.
If a greedy group would exceed 64 rows, it keeps the prefixes with the highest estimated probability of
surviving verification. Stage probabilities come from calibrated confidence, and copy probabilities from
accepted copy positions. Split verifies retain the full host copy budget. The trunk still verifies every
accepted proposal. Both ranks use the same inputs to decide the row counts.
For 2–16 proposal rows across multiple slots,
the stages use the same fused queries and FP32 output projection as batched decode when the weights allow it.
Each query sees its own slot's committed window and entire proposal block, even across launch boundaries.
Both ranks gather candidates at each draft position and use the winning ID and rank zero's confidence.
Copies from the host and slots with a zero draft budget join the same trunk pass in rank zero's order.

For a greedy group, `step_group` applies the shared suppress mask and gathers each rank's best score and local
token ID per verified row. Both ranks evaluate the winners together and commit the same prefix for each slot.
If any slot samples, the whole group uses `verify_group` to return each slot's verified IDs and logits.
Rank zero decides the accepted counts and calls `finish_group` on both ranks. Either way each slot keeps its
first token and accepted drafts, restores its history and open pools and adds only those rows to its DSpark windows.
The stage projections share one batch of the committed rows with a separate position for each row.

A solo request still uses `step` or `verify` and `finish`. P9 retains its plain decode fallback for requests
without a group partner or above the group width. Only plain batched decode releases the drafter's windows.

The draft test checks the exact kept prefix against plain steps with the same batch history. A shared
step can change rounding in the stored window and compressed rows, even if the winning token stays
the same. The next three rounds must each commit one token and match the plain continuation after
that same shared step. Against an entirely solo run, each changed pick must still be within the
strict 0.05-nat bound on the same input prefix.

The host must run a plugin's draft rounds on both ranks (`Caps.tensor_drafts`, or `tensor_native_drafter` in our older releases). Built against a kit without that bit
the plugin loads no stages. `--no-mtp`, or the model's `"mtp": false` on both Macs, leaves them out too.

## What it needs

- Build the server and its plugin kit at the commit in this folder's `MLX_SERVE_REF` (`93bdd6d491`, release mac-20261223).
  The plugin imports its ABI through the staged kit. The copied model sources retain their original revision in
  `NOTICE` and their `copied_from` lines.
- The same plugin version on both Macs: the load refuses two different ones.
- Two Macs with an M5 or later, joined over Thunderbolt.

## Build and test

```sh
# Start at this repo's root. Set host to the pinned mlx-serve checkout with MLX staged.
host=/path/to/mlx-serve
test "$(git -C "$host" rev-parse HEAD)" = "$(cat plugins/dsv41_tp/MLX_SERVE_REF)" || exit 1
(cd "$host" && zig build kit -Doptimize=ReleaseFast)
mkdir -p .kit
ln -sfn "$host"/zig-out/kit/mlx-serve-plugin-kit-*/ .kit/kit
mlx_lib="$host/lib/mlx/lib"

cd plugins/dsv41_tp
zig build test
zig build gpu-test -Dmlx-lib="$mlx_lib"
zig build -Doptimize=ReleaseFast
mlx-serve plugin check zig-out/lib/libdsv41_tp.dylib
mlx-serve plugin install zig-out/lib/libdsv41_tp.dylib
```

`gpu-test` runs the slot, refusal, loader and rewind tests on CPU. A CPU pair with synthetic heads checks two
and three slots, per-slot counts, matching IDs and logits, and a full 256-row verify. The real stages, Engram
pair and 16-slot release kernels require an M5 or later. These Metal tests skip elsewhere.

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

## Timing a round

Set `DSV41TP_PROFILE=1` on rank zero. With profiling off, the plugin skips trace clocks, waits and logging.
Every other plain step, solo verify and grouped round waits for stage outputs. The waits slow down those samples.
Only plain steps are averaged, over up to 32 consecutive steps of one width. The `host:` value is the average
host time of the plain steps without waits.

On each sampled group, match the `[dsv41-dprof]` lines by `round`. Both lines describe the same `states` slots
and `rows` verified tokens. Subtract `states` from `rows` for the extra draft rows. The `group_draft` line
covers the `staged` slots sent to DSpark, which computes `stage_rows = staged × block` proposals before caps.
Copies and slots with a zero budget skip the stages. A group with no staged slots has only a `group_verify` line.
Add the two totals for elapsed milliseconds from round setup through commit. A solo `verify` includes its draft.

The stage values are milliseconds per call. On the fused path, `attn` ends at the attention partials,
`wo_a` covers the FP32 merge, inverse RoPE and first output projection, and `attn_out` covers `wo_b`.
The compiled fallback charges both output projections to `attn_out`.
`draft_staging` includes preparing blocks, applying caps and
saving target rows. `cut_overhead` includes splitting and joining launches, per-slot rewind marks, submission
and slicing the logits. `accept` includes the host's decision and broadcast between the two callbacks.
`commit` covers settling each slot and waiting for the kept stage windows. `between` is outside the plain total.

Every 64 completed groups, `[dspark-group] measured costs` fits verify time through acceptance against extra rows
using the 16-slot rounds without stage waits. The intercept estimates the plain cost. A fixed row count leaves
the slope unknown. The draft time averages rounds with all 16 slots staged. The rate counts tokens kept per
second inside rounds without waits. The held count includes groups with no stages run and no draft rows verified.
For a stage breakdown, fit the individual stage times from sampled lines separately at 16 slots.

## Layout

| Path | What it is |
|---|---|
| `config.zig`, `plugin.zig` | The claim, the refusals, the two ranks' load check, the forward |
| `src/engram_table.zig`, `src/deepseek_v41/engram.zig` | Engram tables read by row, whole or cut for a rank, and the row exchange (copied and changed) |
| `src/shard.zig` | The cut of a rank's half from a whole pack (copied) |
| `src/cell.zig`, `src/kernel_text.zig` | The copied code's process-wide state and kernel text |
| `src/deepseek_v41/batch.zig` | Plain decode or one batched trunk verify over several requests |
| `src/deepseek_v41/dspark.zig`, `src/deepseek_v41/round.zig` | The drafter (copied and changed), and what a round verifies and keeps |
| `src/pair_test.zig` | Both ranks in one process, which must end on the same logits and the same draft rounds |
| `src/batch_test.zig` | Exact batch repeats and near-tied picks against solo steps |
| `src/draft_test.zig` | Draft rounds against plain steps: tokens, logits and the state left behind |
| `tests/` | The one-request pin against `07234cb` |
| `src/write_fixture.zig` | `zig build fixture`: the pair test's pack, on disk |
| `src/deepseek_v41/`, `src/deepseek_v4/`, `src/glm5_next/`, `src/kernels/`, `src/gather_qmm_nax.zig`, `src/wide_tail.zig` | Copied from mlx-serve |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it.
