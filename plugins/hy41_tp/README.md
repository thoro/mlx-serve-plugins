# hy41_tp

Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`) for [mlx-serve](https://github.com/ddalcu/mlx-serve), split by tensor over
two Macs (`--dist tensor`). Text only. The release's own drafter, DFly2.1, is on by default.

## What fits what

| This plugin | Server |
|---|---|
| `hy41_tp` 0.3.18, in [`pair-20261230c`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230c) | [`mac-20261230c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230c), commit `4112908f5` |
| `hy41_tp` 0.3.17, in [`pair-20261230b`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230b) | [`mac-20261230b`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230b), commit `81c96acad` |
| `hy41_tp` 0.3.16, in [`pair-20261230a`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230a) | [`mac-20261230a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230a), commit `133d472c1` |
| `hy41_tp` 0.3.15, in [`pair-20261229c`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229c) | [`mac-20261229d`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229d), commit `966e768d2` |
| `hy41_tp` 0.3.14, in [`pair-20261229b`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229b) | [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c), commit `6aa5dea30` |
| `hy41_tp` 0.3.13, in [`pair-20261229`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229) | [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229), commit `e85f8b774` |
| `hy41_tp` 0.3.3, in [`pair-20261228`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261228) | [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228), commit `303236f18` |
| `hy41_tp` 0.3.0, in [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227) | [`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227), commit `3f07e3416` |
| `hy41_tp` 0.2.0, in [`pair-20261226`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261226) | [`mac-20261226`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261226), commit `59d543af5` |
| `hy41_tp-0.1.0` | [`mac-20261225`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261225), commit `d264eceb8` |

- **Use only these pairs.** Servers number the plugin's abilities in another order under the same interface version, so a wrong pairing loads
  without an error and is misread. That goes for every pair plugin in `~/.mlx-serve/plugins`, not only for this one.

## What it needs

- Two Macs joined over Thunderbolt 5 with RDMA, which needs macOS 26.2 or later. It ran on two M5 Ultra with 256 GB each. No other Mac was tried.
- Memory: a rank holds 80 GB of weights. Before 0.3.18 it held 4-bit experts twice, 41.8 GB more; see [the experts held once](#less-memory-the-experts-held-once).
  Of the head it holds the upper four bits a second time where two contexts of 1,048,576 tokens and 20 GB of kept prompts still fit, 0.09 GB, and says so in a line of its own.
- Peak of a version that held the experts twice, context 1,048,576, on the server of `mac-20261228`: two conversations of 998,368 tokens each, answered at the
  same time, took 156.7 GB on the first Mac and 156.6 GB on the second. The least free memory was 34 % and 28 %, nothing was swapped out and no request was refused.
  With 0.3.0 on the server of `mac-20261226` the same took 190.6 GB and 173.6 GB.
- Peak without it (builds before 0.3.0): 87 GB with a prompt of 131,000 tokens, 129.5 GB with one of 1,040,000 tokens. Three hours of serving with a context
  of 1,048,576, 32 requests at once and a prompt cache of 32 GB peaked at 126.8 GB.
- Disk: the release is 441 GB, both packs together are 162 GB. Each Mac needs only its own pack, 81 GB.

## Make the two packs

The weights are not part of this plugin. You download them from Tencent and are bound by their licence (below). The release's INT4 pack and
EXL3 packs are refused by name. `tools/cut.py` needs Python 3 with NumPy, `tools/finish.py` only Python 3.

```sh
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff --local-dir Hy4.1-flash
python3 tools/cut.py Hy4.1-flash packs --jobs 2 --keep-gb 200
python3 tools/finish.py Hy4.1-flash packs/rank0
python3 tools/finish.py Hy4.1-flash packs/rank1
```

- `cut.py` reads every shard back from the disk and compares it with the original. Start it again after a break: finished shards are skipped.
  It leaves 20 GB of the disk free (`--free-gb`) and waits when there is less.
- `--experts 5`, `6` or `8` stores the experts with more bits. Only 4 bits, the default, ran on Macs.
- Our packs were cut on Linux, with 2 jobs in 8 GB of memory. Nobody has run the two scripts on macOS yet.

Copy `packs/rank0` to the first Mac and `packs/rank1` to the second, under **the same folder name**, here `~/models/Hy4.1-flash-tp2`.
`shasum -a 256 -c SHA256SUMS` in that folder checks the copy. The plugin claims a pack only by the file
`mlx-serve-hy41_tp.json`, which `finish.py` writes. A pack made before 0.3.2 lacks it: put one with `{}` in it beside `config.json` on both Macs.
Do not edit `config.json`: the server pairs only Macs whose copies are the same.

### Packs without loss

On two M5 Ultra with 256 GB each, 30 December, against the 4-bit pack of release 1230c: one user without drafts 62.2 tokens/s for 119.7, 32 users 840 for 1,307 on new code
and 556 for 866 on prose, 2,000 new tokens behind a kept chat read in 541 ms for 416. Every weight but the Engram tables is bit for bit the release's: the experts' BF16 numbers in 12 bits,
all other matrices and the drafter in BF16. The Engram tables are FP8 rows with a scale, as in every pack: the release's own code rounds each row
it looks up this way before it uses it, so the model computes with the same numbers.

```sh
python3 tools/cut.py Hy4.1-flash lossless --experts lossless --jobs 2 --keep-gb 200 --no-engram
python3 tools/finish.py Hy4.1-flash lossless/rank0 --engram packs/rank0
python3 tools/finish.py Hy4.1-flash lossless/rank1 --engram packs/rank1
```

- The Engram tables are the same files in both kinds: `--no-engram` leaves them out, `--engram` links them from the 4-bit pack on the same disk (hard links, 32 GB a rank).
  Without the two options the pack brings its own.
- A rank is 155 GB, 122 GB of it new beside the 4-bit pack, and holds 154 GB of weights in memory. Calculated: with two conversations of 1,048,576 tokens, a pass and
  20 GB of kept prompts it needs 243 of the 258 GB that the GPU may hold. The load prints this bill.
- `config.json` names the kind (`hy41_pack.kind`). Both Macs need the same one; a kind the plugin does not know is refused by its name.
- The load makes a copy of the head in 4 bits from its BF16 numbers, 105 MB a Mac. A greedy step of one row looks there first and scores in full only the columns
  that can still win: the same word. Not timed on a pair yet.
- The load's log says which launch the experts take at every number of rows, for both kinds, and what the 4-bit pack has that this one goes without.

## Install and start

On both Macs, with the server of `mac-20261229`:

```sh
./mlx-serve plugin install libhy41_tp.dylib
```

Then set `"enabled": true` in `~/.mlx-serve/plugins.json`. RDMA has to be on (`rdma_ctl enable` in Recovery), and each Thunderbolt port needs
an IPv4 address. In the commands, replace `IP` with the first Mac's address on that link and `rdma_en3` with the port that `ibv_devinfo` shows; two cables
are written `rdma_en3+rdma_en4`, in the same order on both Macs.

First Mac (rank 0, the one that answers requests):

```sh
./mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/Hy4.1-flash-tp2 \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 131072 --max-concurrent 32 --prefix-cache-mem 10GB --prefill-decode-share 0
```

`--prefill-decode-share 0` lets a prompt that arrives beside running answers go in passes of 2,048 tokens, 1,024 without it. With 4 users the first token came
after 1,264 ms on average, 1,824 without it. The cost: a running answer paused for up to 528 ms, 346 without it, and was 20 % slower beside prompts. Leave the flag
out if steady output matters more. One user alone sees no difference. Measured with 0.2.0 on two M5 Ultra, one load each.

Second Mac (rank 1), once the first one is listening:

```sh
./mlx-serve worker --coordinator IP:7100 --device rdma_en3 --model-dir ~/models
```

The worker ends when the first Mac is not listening; start it again then. Load the model and ask:

```sh
curl http://127.0.0.1:11234/v1/load-model -H 'Content-Type: application/json' -d "{\"model\": \"$HOME/models/Hy4.1-flash-tp2\"}"
curl http://127.0.0.1:11234/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Hy4.1-flash-tp2", "messages": [{"role": "user", "content": "What is the capital of Austria?"}]}'
```

Both logs say `hy41_tp: kernels on; drafter on`. `--no-mtp` on the first Mac turns the drafter off.

### Prompt passes

An ordinary single prompt pass of 960 rows or more runs in two halves. Both halves read the experts in one launch, including a short
tail merged into the widest pass. If a peer supports the joint launch only through 2,560 rows, both keep that upper limit.
`HY41TP_READ_ONCE=0` on either Mac gives each half its own launch again on both Macs and raises the threshold for halves to 1,536 rows.
Each half keeps its attention, router and last expert product. If a kernel declines, the halves launch their experts apart, with
the agreed order of sums on the link.

The sorted experts of a prompt read the weights in the same 64-input blocks as the rounds. Where a load holds the experts twice, `HY41TP_PROMPT_BLOCKS=0` goes
back to the other copy; each Mac decides for itself. Words stay the same with both.

Behind a long chat the two Macs share the search of the index. `HY41TP_INDEX_SHARE=0` on either Mac turns that off on both.
The pass must be split in two and begin with at least 32,768 tokens in the cache. In each part, the first rank picks groups
for the first half of the rows and the second rank for the rest. They exchange the selected group IDs before reading attention.
Both ranks keep every cache row. The last layer reads a single query as usual. Writing rounds and unsplit passes stay local.

### Less memory: the experts held once

A load holds the 4-bit experts once, as 64-input blocks. Earlier versions held them as rows too, 41.8 GB more on each Mac.
`HY41TP_ONE_EXPERTS=0` on both Macs brings the second copy back, where it fits beside two contexts of 1M tokens and 20 GB of kept prompts. Words stay the same.
If the two Macs differ, the load ends with `HY41TP_ONE_EXPERTS_Mismatch`.

Two M5 Ultra with 256 GB each, up to 32 short chats, one load each: the peak went from 131.9 to 89.7 GB. A round took 0.23 ms longer of 15.2 for two users who
write prose (95 % range 0.08 to 0.40) and 0.39 ms longer of 18.1 for four (0.16 to 0.61). One user, new code for two and four, and eight users showed no clear difference.
That was with the readers of the last version. The new ones for one to eight rows read the blocks in runs of 16 output rows: for four users 0.43 ms less a step, worked out from
times of the kernels alone.

## Speed, 1 to 32 users

These tables were measured with 0.3.3. The speeds of this version are in the notes of [`pair-20261229`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229).

<!-- numbers-hy41 -->

While all users write, tok/s of all together, 0.3.0 → 0.3.3:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 → 171 | 243 → 247 | 353 → 366 | 534 → 550 | 782 → 828 | 1,185 → 1,213 |
| code_edit | 360 → 359 | 552 → 560 | 776 → 814 | 1,183 → 1,185 | 1,641† → 1,751† | 1,560† → 2,247† |
| prose | 78.0 → 81.3 | 137 → 137 | 224 → 224 | 305 → 307 | 496 → 498 | 744 → 759 |
| prose, no drafts | 76.3 → 76.2 | – | – | – | 490 → 491 | – |

Whole waves, prompts included, tok/s of all together, 0.3.0 → 0.3.3:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 → 171 | 228 → 224 | 307 → 326 | 465 → 478 | 642 → 682 | 921 → 997 |
| code_edit | 360 → 359 | 431 → 442 | 510 → 539 | 596 → 630 | 688 → 733 | 699 → 791 |
| prose | 78.0 → 81.3 | 135 → 135 | 215 → 218 | 291 → 296 | 459 → 470 | 662 → 696 |
| prose, no drafts | 76.3 → 76.2 | – | – | – | 454 → 466 | – |

- Greedy, drafts on where nothing else is said. Tokens a reply: 400; 1,200 where † stands, in a run of its own.
- The fastest wave of a point lay up to 40 % (before) and 34 % (now) above its slowest. Read smaller differences as none.

<!-- /numbers-hy41 -->

<!-- long-hy41 -->

Seconds to the first token, one user, 0.3.0 → 0.3.3:

| | 500 | 8K | 32K | 128K |
|---|---|---|---|---|
| A new prompt of this length | 0.173 → 0.153 | 1.54 → 1.51 | 5.98 → 5.94 | 25.6 → 24.9 |
| 500 new tokens behind a kept chat of this length | – | 0.176 → 0.153 | 0.187 → 0.153 | 0.254 → 0.164 |

<!-- /long-hy41 -->

Prompts of 256K and 512K tokens were last measured for [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227).

## Changes from 0.3.17 to 0.3.18

Changes for long chats and for reading. Words stay the same, but passes of 960 to 1,535 rows run in halves now and round as two passes do. Two M5 Ultra with 256 GB each, each change switched in turn within one load. The first three with 32 agents (95 % range), the others with one user, 2 to 4 pairs a size (least to most):

| Change | Effect |
|---|---|
| The host works out which rows of a long chat a round's drafts read, where the GPU took six small launches a request and layer (`HY41TP_HOST_PLACES=0`) | -1.8 ms of a round of 89 (-2.3 to -1.5) |
| Both halves of a prompt pass read the experts in one launch (`HY41TP_READ_ONCE=0`) | -16.7 ms of a pass of 412 with 1,536 to 2,560 rows (-19.2 to -14.1) |
| Prompts read the experts' 64-input copy (`HY41TP_PROMPT_BLOCKS=0`) | -11.9 ms of the same pass (-14.4 to -9.5), -9.4 of 235 with 385 to 1,535 rows (-12.1 to -6.9) |
| Behind 32,768 tokens and more each Mac searches the index for half the rows (`HY41TP_INDEX_SHARE=0`) | first token of 4,000 new tokens behind 100,000: -31 ms of 793 (-36 to -29); behind 33,200 -11 of 780 for 4,200, -6 of 411 for 2,000 |
| The experts are held once, not twice (`HY41TP_ONE_EXPERTS=0`) | 42 GB less on each Mac; speed [above](#less-memory-the-experts-held-once) |
| Halves from 960 rows on, not 1,536 (with `HY41TP_READ_ONCE`) | -9 ms of 229 for 1,000 new tokens (-9 to -4), -10 of 289 for 1,200 behind 33,200 (-12 to -8) |

Groups of five or more requests also use the following changes by default.
The [switches for larger groups](#rounds-of-five-or-more-requests) work independently.

| Form | What changes | Effect on words |
|---|---|---|
| `mix_unroll` | The stream mix reads pairs of columns and unrolls its inner loop. | Same words |
| `two_parts` | From 17 requests on, the GPU runs each stage of the attention calls side by side. | Same words on its own |
| `few_splits` | From 28 rows on, fewer groups of threads share each attention sum. | Rounding can change |
| `short_path` | More threads share the work of writing the KV rows and combining attention sums. | Same words |
| `wide_router` | The matrix units read the router weights in BF16 and accumulate in F32. | Rounding can change |
| `drafter_behind` | When every request samples, the drafter draws the next drafts while the server hands out this round's tokens. | The words for a seed can change. Each draw keeps the model's probabilities. |
| `step_prices` | From 9 requests on, draft counts and rests use the cost of each tile and the length of the chats. Draft chances follow how often guesses stay. `HY41TP_STEP_PRICES=0` on either Mac restores the old rule on both. | The words for a seed can change. Measured gains in tokens per second of round time (95% intervals) for prose and new code respectively were +14.8% (11.6 to 18.6) and +2.2% (−0.8 to 5.8) at 16 requests, +7.4% (1.9 to 12.2) and +3.2% (0.7 to 5.6) at 28. With 32 agents the change was +0.2% (−2.6 to 3.3). |

## Changes from 0.3.16 to 0.3.17

**Requests with a temperature are drafted from the drafter's own chances, no longer with its best word.** `HY41TP_DRAWN=0` on one Mac turns it off on both.
Two M5 Ultra with 256 GB each, 30 December, temperature 1.0 with thinking, no filter, old and new form in turn within one load, tok/s of all writers:

| | Before | Now | Gain, 95 % range |
|---|---|---|---|
| 28 users, new code | 626 | 811 | +29.5 % (27.9 to 31.1) |
| 28 users, prose | 641 | 697 | +8.8 % (6.1 to 11.4) |
| 1 user, new code | 119 | 129 | +8.5 % (4.3 to 13.5) |
| 1 user, prose | 116 | 116 | +0.5 % (-0.9 to +2.6) |

- A switch that changed nothing read +0.6 % with 28 users and +0.7 % (-1.0 to +2.4) with one. Groups of 2 to 19 users and other temperatures were not measured.
- One user's figures cover the whole reply, also its stretches without drafts: 58 % of the time on code, 80 % on prose.
- It needs a temperature and no `top_p`, `top_k` or `min_p`. One request with a filter sends its whole group the way of 0.3.16. Greedy requests are as before.
- Every word keeps the model's own chances: the plugin checks a draft against them, replaces a refused one from the difference and draws the word behind the
  last draft from the model. **The words for a seed change** against 0.3.16.
- For one to four such users the first layer starts before the drafts are read and the drafter behind the trunk, as for greedy requests.

The drafter now draws and checks drafts in fewer Metal launches, which can change the words for a seed.
Set `HY41TP_DRAW_FUSED=0` on either Mac to use the previous draw on both.

| Users | 1, new code | 1, prose | 4 | 16 | 28 |
|---|---|---|---|---|---|
| A round, ms | 19.9 | 20.3 | 34.8 | 60.5 | 65.4 |
| Fewer launches, ms | -1.17 | -1.28 | -1.38 | -1.91 | -1.02 |
| A switch that changed nothing, ms | 0.00 | +0.04 | 0.00 | -0.10 | -0.15 |

Measured on two M5 Ultra on 30 December: 19,572 rounds in one load, temperature 1.0 with thinking, compared between rounds of equal rows. The tokens a second
of this run moved by +0.7 to +2.9 %, less than its noise.

## 0.3.16

The same code as 0.3.15, built for the server [`mac-20261230a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230a). Use it only with that server.

## 0.3.15

The same code as 0.3.14, built for the server [`mac-20261229d`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229d). Use it only with that server.

## 0.3.14

The same code as 0.3.13, built for the server [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c). Use it only with that server.

## Changes from 0.3.12 to 0.3.13

Draft rounds of 1 to 4 users and steps of 2 to 8 rows take less time. Two M5 Ultra with 256 GB each, 28 December, new code and prose, greedy, measured in trial
builds with a switch for each part, not in this version. µs a round or step saved, in brackets the standard error where it was worked out:

| Part | Off with | 1 user, drafts | 4 users, no drafts | Words |
|---|---|---|---|---|
| A round's first layer starts before its drafts are read | `HY41TP_ROUND_START=0` | 356 | – | rounds of fewer than 8 rows can differ |
| The drafter runs behind the trunk | `HY41TP_DRAFT_BEHIND=0` | 270 | – | same |
| The router, its pick and the weights in one launch | `HY41TP_ROWS_ROUTER=0` | not measured alone | 668 | same |
| Every 8-bit product of 2 to 8 rows by one vector kernel | `HY41TP_ROWS_PRODUCTS=0` | 1,507 (151) | 396 | another rounding |
| The new streams are made twice, not read back | `HY41TP_ROWS_TWICE=0` | 605 (37), 682 (42) | 483 | same |
| A block's drafts are picked in fewer launches | `HY41TP_DRAFT_PICKS=0` | 277 (15), 259 (16) | – | same |
| The launch that reads the Macs' sum waits for it itself | `HY41TP_ROWS_WAIT=0` | 230 (15), 231 (8) | 196 | same |
| The GPU gets the first layer and every fourth, not each | `HY41TP_ROWS_HANDOVER=0` | 70 (13), 59 (19) | 57 | same |

- Two numbers in a cell are two windows. A switch that changed nothing read -18 (19) and +34 (9) in them, and 0 with 4 users (95 % range: -44 to +44).
- The first two parts together saved 626 µs a round with one user, and 823 with two users on code. Three and four users were not measured with them.
- What all parts give together is not measured. In the trial builds each group ran without the other.
- **One part of no measured use:** the experts of 5 rows of one request on the vector units (`HY41TP_ROWS_EXPERTS=0`), -35 µs a round of 5 rows with a standard error of
  143. Another rounding.
- **Words can change.** With `HY41TP_ROWS_PRODUCTS` a product of 2 to 8 rows gives each row the number it gets alone. In 0.3.12 it took MLX's kernel for few rows (2 to 5)
  or the matrix unit (6 to 8). Where two tokens score almost the same, the other one can win. The error against exact sums is at most 5 % above the
  matrix unit's. One user's plain steps and passes of more than 8 rows keep their numbers.
- **A request with a temperature** takes one user's plain steps with one wait too, and the next step's first layers behind it (`HY41TP_SAMPLED=0`). Such a step
  took 8.61 ms, worked out from whole replies of a trial build. The replies for a seed stay the same.

Which requests take what by default:

| | 1 user, greedy | 1 user, temperature | 2 to 4 users | 8 and more |
|---|---|---|---|---|
| `HY41TP_ROUND_START` | yes | yes | yes | no: 5 users and more are not measured |
| `HY41TP_DRAWN` | – | yes, without a filter | with a temperature and without a filter | the same |
| `HY41TP_DRAFT_BEHIND` | yes, but for the few rounds where a text passes 2,048 tokens | with `HY41TP_DRAWN`; else no, the server says which drafts stay | the same | no |
| `HY41TP_DRAFT_PICKS` | yes | yes | no: it serves one block of drafts | no |
| `HY41TP_ROWS_…` | rounds of 2 to 8 rows | rounds of 2 to 8 rows | rounds and plain steps of 2 to 8 rows in all | plain steps of 8 users; no more rows |

A round is counted by the rows that go on behind layer 0. No two parts exclude each other: a test runs all of them in one round.

## Changes from 0.3.11 to 0.3.12

Small faults, found by reading. No speed was measured.

- One Mac alone: if the next plain step broke off inside its layers, the picks of the layers that ran stayed behind, and the next request could draft from
  them. Its words were right, since the model checks every draft, but fewer drafts were kept. Two Macs end the link there.
- The load makes one row's kernel for the experts' second product in every form the pack has. Before, it stopped at the first expert layer, and with
  a pack whose layers differ a reply waited for Metal's compiler.
- The log says at load if `HY41TP_START` is `0` or has an unknown value, and once if the server sends plain steps without asking for `plain_rounds`.

## Changes from 0.3.10 to 0.3.11

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved, in brackets the 95 % range:

| Part | Chat of about 62 tokens | About 4,000 tokens | Words |
|---|---|---|---|
| The query's product where a layer begins with five rows, by 256 threads a group in place of 64 | 50 (35 to 65) | 42 (23 to 62) | same |

It was measured in a trial build with a switch, not in this version. More than one row in a step does not take it.

A reader's findings in 0.3.9:

- A head whose scales or biases are F32 loads. Before, the load ended with `WeightLayout` where the memory had room for the head's second copy.
- With `HY41TP_START=0` on one Mac only, each plain step began a whole pass of the drafter that nobody read. Now none does.
- The load makes the greedy pick's kernels too. The server's warm requests do not run again for a new build of this plugin.
- One Mac alone keeps a token whose next step cannot begin. Two Macs still end that request.
- `HY41TP_START=1` and `2` are gone. `0` is off, unset and `4` are on, anything else is off.
- `MLX_SERVE_REF` names a server with `NativeDrafter.plain_rounds`. A library built without it says so at load.

## Changes from 0.3.9 to 0.3.10

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Chat of about 62 tokens, 300 written | About 4,000 tokens, 300 written | Words |
|---|---|---|---|
| The experts' second product, a kernel with its sizes as constants | 31 (8 to 55) | 36 (17 to 55) | same |
| Attention's last launch, a kernel for each number of splits from 1 to 7 | 35 (26 to 44) | not used there | same |
| Past 2,048 tokens: an indexed layer's index row is made beside the launches in front of its picks | not used there | 49 (40 to 57) | same |

In brackets the 95 % range. It was measured in a trial build with one switch for each part, not in this version.

The load makes these kernels, so no reply waits for Metal's compiler, and logs how many and how long it took. Where one cannot be made the load says so, and
one user's steps take the kernel they took in 0.3.9. The last layer of a prompt goes on with one row and has the first part too.

Several users in one step, rounds with drafts and prompts otherwise have more than one row and none of the three parts: they take what they took in 0.3.9.

## Changes from 0.3.8 to 0.3.9

One user's steps without drafts in a chat of up to 448 tokens, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Saved | 95 % range | Words |
|---|---|---|---|
| Attention's last launch for reads of 1 to 448 tokens too, which took an older and slower one | 207 | 196 to 218 | same in 136 of 136 replies |

With the three parts of 0.3.8 a step takes 8.256 ms where it took 8.541 without all four, 121.1 tok/s for one user. It was measured in a trial build with prompts of
about 62 tokens and 300 written, not in this version. Behind more than 448 tokens a step takes what it took in 0.3.8.

The bound of the head's second copy now has room for numbers so small that the GPU takes them for zero. No text's rows come near that.

No reply should change against 0.3.6, for the reasons given below for 0.3.8.

## Changes from 0.3.7 to 0.3.8

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Short chat | Behind 1,900 tokens | Words |
|---|---|---|---|
| The token from a second copy of the head with the upper four bits of its codes: only the columns that can still win are scored in full | 62.9 (50.1 to 75.7) | 61.9 (50.8 to 72.9) | same |
| Attention's last launch asks for the sums it joins before it knows their weights, from 449 tokens on | – | 61.0 (40.9 to 81.2) | same |
| An indexed layer's index row beside the reads of the cache, no longer in front of them, up to 2,048 tokens | 23.1 (4.6 to 41.6) | 11.3 (2.5 to 20.1) | same |
| All three | 86.3: 8.546 → 8.460 ms | 137.5: 8.649 → 8.512 ms | same in 256 of 256 replies |

In brackets the 95 % range. It was measured in a trial build that already had the router of 0.3.7, not in this version.

- **The head's second copy** takes 93 MB on each Mac and is part of what the server counts as weights. The load makes it and says how long that took. Where it does not
  fit, the load says `no_room` and every token comes from the whole head as before. Steps of more than one row, sampled replies and Macs without the matrix unit
  use the whole head too.
- **No reply should change against 0.3.6.** The parts of 0.3.7 and 0.3.8 choose and add the same numbers in the same order. The kernel tests compare every word
  with the launches they take the place of, and 256 of 256 replies in the trial build were the same with the parts on and off. A column of the head is
  left out only where a bound that holds for every row says that it cannot win. One exception, not seen in any reply: a router's key that is no number (0.3.7).

## Changes from 0.3.6 to 0.3.7

One user's steps without drafts, two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved:

| Part | Saved | 95 % range | Words |
|---|---|---|---|
| The router's 16 experts by two rankings, not in 16 rounds, and their weights in a launch beside the experts' first products | 82 | 68 to 96 | same |

It was measured in a trial build, not in this version. A router's key that is no number now counts as the lowest; that came after the measurement.

## Changes from 0.3.5 to 0.3.6

One user's steps without drafts are faster once more. Two M5 Ultra with 256 GB each, 28 December, greedy, µs a step saved by each part:

| Part | Saved | 95 % range | Words |
|---|---|---|---|
| What an Engram table adds to the streams, made of its products in one launch | 240 | 219 to 262 | same |
| The hashes of a token and the rows they read of all Engram tables in one launch | 66 | 48 to 83 | same |
| The two products of a layer that go to the link tell the CPU themselves that they are done, without a launch of MLX's behind each | 31 in a short chat, 84 behind 1,815 tokens | | same |
| The launches that read the ranks' sum wait for it themselves, without a launch of MLX's in front of each; a layer's first two products are in one launch with the streams' mix, so that one launch reads the sum | 218 in a short chat, 216 behind 1,815 tokens | 200 to 237 in the short chat | same |

Each was measured in a trial build, not in this version, and they need not add up.

The last two need a server whose MLX has the patch `mlx-metal-fence-inside`, a library built with that server's kit, and `MLX_METAL_FAST_SYNCH=1` when the server
starts. `mac-20261228` does not have the patch: MLX's launches run there as before. The load says in the log whether MLX has it, and the end of each reply of
32 plain steps says how many sums crossed so: `inside the launches: of O sums in S steps N rung for, M waited for`, once with a warning where under half did.
Behind it stands the longest wait of a launch since the last such line, whichever request it was for.
A launch that waits some seconds for a sum gives up: then the server sends nothing more over the link, ends its requests with an error and exits.

## Changes from 0.3.4 to 0.3.5

One user's steps without drafts are faster again. Two M5 Ultra with 256 GB each, 27 December, greedy, µs a step saved by each part:

| Part | Saved | Words |
|---|---|---|
| The router of 512 experts in 64 groups of threads | 272 | same |
| The first two products of a layer's attention run beside the launch that makes their input, from the five rows it is a sum of | 154 to 199 | **other rounding** |
| A sublayer's streams are made twice and not read back | 176 | same |
| Attention's last product in a shorter kernel for reads of 449 to 2,048 tokens | 133 for those of more than 512 | same |
| Four layers of the next step begin before the server has read the token, where 0.3.4 began one | 122, on a server that sends a step's message past the queue of the link | same |
| The logits straight from BF16 scales, the Engram rows of both tables in one launch, an indexed layer's query norm inside the product behind it, the pick in one launch on each side of the link | 55, 45, 42, 25 | same |
| An Engram layer's products beside earlier launches | 14, inside the noise | same |

Each was measured in a trial build, not in this version, and they need not add up. The launches also come in another order, with fewer waits between them.
Beside the same step in F32 the five rows' error is 0.59 to 0.93 of the one before. A greedy reply can differ from one of 0.3.4.

Both Macs need the same version: the order of the link's calls changed.

## Changes from 0.3.3 to 0.3.4

One user's steps without drafts are faster. Two M5 Ultra with 256 GB each, 27 December, milliseconds a step, each change switched on and off within one load:

| Change | ms a step | 95 % range | Words |
|---|---|---|---|
| The router, its picks and their weights in one launch, from BF16 weights | -0.42 | -0.44 to -0.40 | same |
| Attention's two products beside the reads on the vector units | -0.32 | -0.37 to -0.28 | **other rounding** |
| A step's layers go to the GPU four at a time | -0.20 | -0.24 to -0.17 | same |
| A window layer's query norm inside the product behind it | -0.05 | -0.06 to -0.05 | same |

- The next plain step begins before the server has read the token of the one before: 13.03 -> 12.56 ms a step, one load each. This needs a server that knows
  `NativeDrafter.plain_rounds`, which `mac-20261228` does not. `HY41TP_START=0` switches it off.
- A greedy reply can differ from one of 0.3.3, one with drafts too: a round that reads one row, and the last layer of a prompt, take the kernels of one row.
- The routers are held in F32 and in BF16: 129 MB more a Mac.

## Changes from 0.3.0 to 0.3.3

For the server [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228). Use it only with that server.

- A draft round of many requests reads up to 384 tokens, 192 before.
- The search for the older tokens that a long conversation attends to takes less time.
- Pieces of 193 to 384 tokens, of a prompt too, go through the experts' kernels for small steps, so replies can differ from those of 0.3.0.
- A prompt's last token is read in the pass before it and no longer alone, and the server no longer copies a kept conversation for the next turn. Both are
  always on. Milliseconds to the first token of a new message, drafts off, the middle of 5 sends, one load each.
  Before is a build without both, on the server `mac-20261227`, 26 December; now is 0.3.3 on `mac-20261228`, 27 December:

  | New tokens | nothing kept, before | now | 8K kept, before | now | 131K kept, before | now |
  |---|---|---|---|---|---|---|
  | about 500 | 174 | 154 | 189 | 164 | 263 | 194 |
  | about 1,000 | 265 | 242 | 289 | 254 | 366 | 286 |

- A pack is claimed by its marker file `mlx-serve-hy41_tp.json`. A pack made before 0.3.2 needs an empty `{}` under that name in its folder on both Macs.

## Changes from 0.2.0 to 0.3.0

- 4-bit experts are held a second time in the order in which the matrix unit reads them, where the memory allows it (above).
- The kernels for 8-bit matrices are compiled at load. Before, the first rounds of several users waited for them.

Tokens a second of all requests together, two M5 Ultra with 256 GB each, context 262,144, one load each on 26 December:

| | First to last token, 0.2.0 | 0.3.0 | While all run, 0.2.0 | 0.3.0 |
|---|---|---|---|---|
| Write a piece of code again, 1 request | 297.1 | 311.2 | 297.1 | 311.2 |
| the same, 4 at once | 480.7 | 500.2 | 723.1 | 769.7 |
| the same, 16 at once | 652.6 | 694.9 | 1,503.9 | 1,699.4 |
| Prose, 1 request | 76.4 | 79.6 | 76.4 | 79.6 |
| the same, 4 at once | 215.0 | 216.7 | 223.4 | 224.4 |
| the same, 16 at once | 432.1 | 458.0 | 467.9 | 496.8 |
| Prose without drafts, 1 request | 76.4 | 76.4 | 76.4 | 76.4 |
| the same, 4 at once | 215.9 | 216.0 | 222.0 | 222.2 |
| the same, 16 at once | 429.1 | 454.7 | 463.6 | 489.8 |

- One prose request with drafts kept 1.65 tokens a round, 1.53 with 0.2.0, so the two did different work.
- Greedy replies can differ from those of 0.2.0: 27 of 32 code replies were the same with 16 at once, none of the prose with drafts.
- Four prompts of 7,402 to 7,951 tokens had their first token after 1,437 to 1,547 ms, 1,442 to 1,556 with 0.2.0: no difference.
- The peak in this run was 129.5 GB on one Mac and 129.2 GB on the other, 87.8 and 87.5 GB with 0.2.0.

One conversation that grew to 998,368 tokens, context 1,048,576, with 0.3.0:

| Tokens in the conversation | New tokens read | Tokens a second |
|---|---|---|
| 498,740 | 498,740 | 3,677 |
| 748,502 | 249,763 | 2,081 |
| 998,368 | 249,867 | 1,567 |

## Changes in 0.2.0

- A new prompt is read faster: its passes go through in two halves, so that one half computes while the other's sums cross the link.
- A draft round of many requests reads up to 192 tokens, 128 before.
- A group whose drafts do not pay waits twice as long after each try that fails, up to 128 rounds.

Milliseconds to the first token, two M5 Ultra with 256 GB each, one load each on 26 December:

| New tokens of a prompt | 0.1.0 | 0.2.0 |
|---|---|---|
| 8K | 1,693 | 1,475 |
| 32K | 6,551 | 5,823 |
| 128K | 27,556 | 24,457 |
| 2,000 more in a conversation | 487 | 459 |

16 requests at once that write code again: 603 and 655 tokens a second.

## Speed

This table is from 0.1.0. Two M5 Ultra with 256 GB each, experts at 4 bits, drafter on, greedy, up to 400 tokens a reply, one run each. Tokens a second of all requests together, from
the first token to the last:

| Requests at once | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| Write a piece of code again with type hints | 405 | 487 | 573 | 624 |
| Prose | - | 210 | - | - |

- The code task repeats much of its prompt, which suits drafts. Prose gains little from them.
- A prompt of 58,845 tokens was read in 12.4 s.
- An earlier build read new prompts of 8,056 / 32,507 / 131,209 / 524,700 / 1,039,904 tokens at 4,730 / 4,802 / 4,552 / 3,286 / 2,205 tokens a second.
- 15 minutes of mixed requests from up to 40 clients: 666 replies, none failed.

## Limits

- **Text only.** A request with an image is refused with a 400.
- **Two ranks only.** The converter makes packs for two, and no other number was run.
- A greedy reply with drafts can differ from one without: where two tokens score almost the same, rounding decides.
- **The same prompt sent twice can be answered in other words.** The first time its last token is read together with the tokens before it. The second time
  the prompt is kept already and that token is read alone, which rounds differently.
  In a test 1 of 3 prompts got the same reply again, 3 of 3 before this change.
- With drafts, two loads of the same build can also choose other words. Without drafts one test reply had the same words in both loads.
- The packs are rounded (table below), but for [those without loss](#packs-without-loss), so replies are not those of the original weights word for word.

## Licence

The code is under the MIT licence of this repository; `NOTICE` names the parts that come from others.

**The weights are under the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE).** You download them, and
you are bound by it, also for the packs you make: they are Derivative Works. `finish.py` puts the licence and a note of the changes into each pack; keep both when you
pass a pack on. Section 10.2 says:

> Notwithstanding Sections 2 and 3, and except as provided in Section 10.3, if You operate a MaaS business, You must obtain a separate written license to use
> the Work or any Derivative Works from Licensor (including by email), in either of the following cases:
>
> (a) if Your aggregate worldwide gross revenue exceeds US$50 million (or the equivalent in other currencies) in any consecutive 12-month period, whether or not
> such revenue is derived from the Work or any Derivative Works, before using (or continuing to use) the Work or any Derivative Works; or
>
> (b) before using the Work or any Derivative Works in or for any product or service provided by You that has more than 100 million monthly active users in any
> calendar month.

Section 10.1 says what a MaaS business is, 10.3 exempts purely internal use, and 10.4 names the contact, hy_partners@tencent.com. Read the licence itself; this is no legal advice.

## How it works

The drafter guesses up to 7 tokens a round, for one request or for several together. A group of requests whose drafts do not pay goes 32 rounds
without the drafter, then tries again; each time that fails at once it waits twice as long, up to 128 rounds.

In a greedy draft round the two ranks exchange each row's likeliest token and its score, and so they do in a greedy plain step where the server knows
`NativeDrafter.plain_rounds`. Any other plain step and a sampled round exchange all
logits of their rows, 242 KB a row from each rank: the server picks the token there and does not say how.

## How the pack stores its tensors

`config.json`, the tokenizer files and the tensor names are the release's. Three things differ in how tensors are stored:

| Tensors | Stored as |
|---|---|
| Matrices of attention, the dense layer, the shared expert, the latent projections, Engram's key and value projections, the head | MLX affine, 8 bits, groups of 64 |
| Experts | MLX affine, 4, 5, 6 or 8 bits, groups of 64 |
| Experts of a pack without loss | five tensors for a bank: `.sign_mant` (U8: sign, 7 bits of mantissa), `.exps` (two codes of 4 bits a byte: exponent less `.base`, 15 = outlier), `.places` (U32) and `.escapes` (BF16): the outliers in rising order, 1 to 50 in 10,000 numbers, and an end mark |
| The drafter's matrices (`model.dfly_layers`) | the same, but `kv_b_proj` with 8 bits |
| Engram tables (`...multi_head_embedding.embedding`) | `.weight`: one FP8 (E4M3) byte a number. `.scales`: one BF16 number a row. The model rounds its table this way itself, so nothing is lost |

An affine matrix is three tensors: `.weight` (U32 codes), `.scales` and `.biases` (BF16), also for the experts, whose names in the
release have no `.weight`. The number of bits is read from the shapes. A matrix may also stay a float under the release's name.
Embedding, norms, router, hyper-connections, sinks and the indexer stay as released. A `quantization_config` is refused.

A pack can hold one rank's part (`mlx-serve`'s tensor cut metadata). `cutOf` and `partOf` in `config.zig` say what that is: half of the
heads, inner widths and vocabulary, half of the gate and half of the up rows of each expert, and of the Engram tables the rows of the
hash heads for two tokens (rank 0) or for three (rank 1). Both ranks hold the drafter whole, but for `logit_correction.out_proj`, whose
rows are the vocabulary.

## A setting

One request's greedy plain step waits for the GPU once, and the first four layers of the next step run behind it. The replies stay the same.

| `HY41TP_START` | |
|---|---|
| unset, or `4` | on |
| `0` | off; the log says so at load |
| anything else | off; the log says at load that the value is unknown |

It needs a server that knows `NativeDrafter.plain_rounds`. A library built for any other never does it, and says so when it loads. An older server that loads
this library does not say that it is older. So the log of the first Mac has one line when 32 steps of one row have come as forwards and the server has not
asked for `plain_rounds` until then. A newer server does not ask for requests with penalties, a grammar or log-probabilities: if only such came, the line means nothing.

It works only if both Macs have it on, otherwise neither does it. With it each request ends with a `[start]` line in both logs at the level `debug`: the
plain steps, and how many of them were begun early, taken and thrown away. Another request's prompt between two plain steps throws the begun layers away.

A request with a temperature takes the same steps where the server knows `NativeDrafter.plain_sampled`: the server's sampler picks from the whole row, and
the replies for a seed stay the same. The Macs exchange the row and the token, where a greedy step exchanges 8 bytes or 16. `HY41TP_SAMPLED=0` switches that off;
it is read when the model loads, on the Mac that takes the requests.
### Steps and rounds of a few rows

`HY41TP_ROWS_ROUTER`, `HY41TP_ROWS_PRODUCTS`, `HY41TP_ROWS_HANDOVER`, `HY41TP_ROWS_WAIT`, `HY41TP_ROWS_TWICE`, `HY41TP_ROWS_EXPERTS` and `HY41TP_DRAFT_PICKS` are on unless they are set to anything but `1`. All
switches of this kind are read when the model loads, and a form runs if both Macs have it on. The log says at load which ones are off. At the level
`debug` each request ends with a `[rows]` line that counts the passes of 2 to 8 rows and what they launched.

### The wait between two draft rounds

One to four requests with drafts. The GPU no longer waits while the server reads the drafts or the picks:

| Off with | |
|---|---|
| `HY41TP_ROUND_START=0` | the next round starts, and runs layer 0, before its drafts are read. The rows are picked while layer 0 runs |
| `HY41TP_DRAFT_BEHIND=0` | the drafter runs behind the trunk. The GPU counts the accepted drafts itself |

The first works with a temperature too, the second does not: there the server draws the tokens and says which drafts stay. With five or more requests in a
round neither does anything. A round of fewer than 8 rows computes layer 0 with all 8 and rounds there as 8 rows do, so its words can differ from those
with the first one off. The second changes no word.

A form runs if both Macs have it on. The log says at load which ones are off. At the level `debug` each request ends with a `[gap]` line in both logs, and the load
with the sum:

- `begun`, `taken`, `thrown`: rounds whose layer 0 was handed over early, and what became of it. `ahead`: how many of them before the drafts were ready.
- `cut`, `rows`: rounds that went on with fewer rows after layer 0, and how many rows that dropped.
- `drafted`, `read`, `unread`, `left`: drafter passes begun behind the trunk, those used, those let go, and rounds that had to draft the old way.

### Rounds of five or more requests

Both Macs read these variables at load. Unset or `1` enables a form. Set it to `0` on either Mac to turn it off on both.

| Off with | When it runs |
|---|---|
| `HY41TP_HOST_PLACES=0` | Rounds with drafts where a chat is over 2,048 tokens and the host has already read the picks; groups of one to four mostly draft before that |
| `HY41TP_MIX_UNROLL=0` | Stream mix from 17 rows on, with 3,072 columns and 4 or 16 slices |
| `HY41TP_TWO_PARTS=0` | More than 16 requests when all parts can use the attention kernels |
| `HY41TP_FEW_SPLITS=0` | At least 28 rows read together, for attention calls with several requests and up to 128 rows each |
| `HY41TP_SHORT_PATH=0` | KV rows at 17 to 384 rows, and attention output at 9 to 128 rows with several requests and 1, 2, 4 or 16 splits |
| `HY41TP_WIDE_ROUTER=0` | 33 to 384 rows with BF16 router weights and inputs |
| `HY41TP_DRAFTER_BEHIND=0` | 5 to 32 requests with a temperature, with `HY41TP_DRAWN` active and the drafter working |

The server can read a prompt between rounds. Each request keeps only its own drafts until it moves on or releases its slot.
With `MLX_SERVE_DIAG=round-gaps`, both ranks log a `[hy-round]` line per sampled group. Its `ahead` count gives the number of requests using drafts drawn at the previous round's end.

## Files

| File | Holds |
|---|---|
| `config.zig` | claim, config, cache layout, the cut for two ranks |
| `plugin.zig` | the table the server calls |
| `src/trunk.zig` | the forward over all layers, load |
| `src/start.zig` | `HY41TP_START`: the first layers of the next plain step, begun behind the one before |
| `src/forms.zig` | what a round or a step of a few rows does otherwise than the plainest way, a switch each |
| `src/gap.zig` | the two forms between draft rounds, with their counts |
| `src/rows.zig` | whose token each row of a forward is, its place, its rotary angles |
| `src/weights.zig` | reads the pack, cut to one rank |
| `src/fast/packed12.zig` | the experts of a pack without loss: BF16 numbers in 12 bits |
| `src/streams.zig` | the four residual streams |
| `src/attention.zig`, `src/indexer.zig` | latent attention, and which token groups an indexed layer reads |
| `src/experts.zig` | router, experts, shared expert, dense layer |
| `src/engram.zig` | n-gram hashes, tables and what they add to the streams |
| `src/drafter.zig` | the drafter's forward |
| `src/rounds.zig`, `src/budget.zig` | draft rounds as the server asks for them, and how many guesses the target reads |
| `src/bill.zig` | memory for the server's admission |
| `src/fast/` | Metal kernels. A call outside a kernel's shapes takes the plain path |
| `src/declined.zig` | logs why a call took the plain path |
| `tools/cut.py`, `tools/finish.py` | make the two packs from the release |
| `src/fixture.zig` | the packs the tests build: a tiny one, and one of the release's widths |

## Build and test

Link the plugin kit of the server commit in `MLX_SERVE_REF` at `.kit/kit` in the repository's root (`zig build kit` in a checkout of that commit). Then
`zig build -Doptimize=ReleaseFast` builds the library, `zig build test` runs the tests that need no MLX, and
`MLX_ENABLE_INT8_QMM=0 zig build gpu-test -Dmlx-lib=<dir>` runs all of them against the server's MLX; the server sets that variable itself.
