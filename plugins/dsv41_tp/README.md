# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin for [mlx-serve](https://github.com/ddalcu/mlx-serve). Each Mac
holds half of every attention head, expert and Engram table. Both run the same forward on the same tokens and join
their halves through the server's `--dist tensor` route.

## What it serves

- Text, for up to 32 requests in one decode step. More live requests run as several steps.
- Images, where the pack has the vision tower.
- Drafts with the pack's DSpark stages, for 1 to 32 requests in one round, greedy or sampled. The model checks every
  draft. A request that sets both top-k and top-p lets the server draw its tokens.
- A prompt cache in memory.
- Layered ablation profiles whose one site is the attention output. Such a request drafts outside the groups, and its
  DSpark stages draft without the profile.

It does not serve steering, streamed experts, layer capture, a prompt cache on disk, one Mac, or more than two.

The plugin claims a `deepseek_v41` pack only when `mlx-serve-dsv41_tp.json` lies beside its `config.json`. An empty
`{}` is enough. Every other pack stays with the server. A marked pack fails its load, with the reason, on one Mac, on
a group that is not two ranks, on a GPU without matrix units, on two Macs that would run different kernels, and where a
rank's Engram tables are missing or cut for the other rank.

## What it needs

- Two Macs with an M5 or later, joined over Thunderbolt 5. Both need the same chip and number of GPU cores, because
  each runs parts of the model whole and the two results must be equal to the last bit.
- macOS 27 or later on both, or an older one on both. From macOS 27 on, wide rounds also run the attention output
  projections and an int8 copy of the vocabulary head on the matrix units.
- The same version of this plugin on both Macs, and the pack on each, whole or cut for its rank by
  `mlx-serve dist-cut`.
- An mlx-serve whose plugin ABI has the features below. Some of them are still in open pull requests. The plugin
  builds without those that are not required, and leaves out what they carry.

| In the server's plugin ABI | Without it |
|---|---|
| `Caps.tensor_batched`, `ModelTable.passes`, and prompt cache hooks that run on both ranks | Required |
| `Caps.tensor_media` | Text only |
| `Caps.tensor_drafts` | One token a step, no drafts |
| `Ablation.rows`, `Ablation.reads` and `Ablation.sites`, all three | No ablation |

## Install

Build it with the kit of the server commit in `MLX_SERVE_REF`, and load it only there. Under the same interface version other servers can number the
plugin's abilities in another order: they load the library without an error and misread it.

```sh
# From this repository's root. host is an mlx-serve checkout with MLX staged.
host=/path/to/mlx-serve
(cd "$host" && zig build kit -Doptimize=ReleaseFast)
mkdir -p .kit
ln -sfn "$host"/zig-out/kit/mlx-serve-plugin-kit-*/ .kit/kit

cd plugins/dsv41_tp
zig build -Doptimize=ReleaseFast
mlx-serve plugin check zig-out/lib/libdsv41_tp.dylib
mlx-serve plugin install zig-out/lib/libdsv41_tp.dylib
```

Do this on both Macs. Then set `"enabled": true` for `dsv41_tp` in `~/.mlx-serve/plugins.json`, put
`mlx-serve-dsv41_tp.json` beside each pack's `config.json`, and start the pair with `--dist tensor`.

## The one setting

`DSV41TP_EXPERT_VOTE` trades quality for speed when many requests run together. It is off by default. It is lossy:
rounds of 33 rows and more read fewer experts, and a reply then depends on the requests it shares a round with. A row
is one token of one request, a draft included.

| Value | Effect |
|---|---|
| `3` | Each row keeps its 3 strongest experts. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. |
| `3,1,65` | The same up to 64 rows. From 65 rows each row keeps only its strongest expert, and a weaker pick that only two rows share moves too. |

The first two numbers can be 1 to 5, the third 33 to 128. Any other value turns the vote off, and each rank then logs
`DSV41TP_EXPERT_VOTE=<value> cannot be used: the vote is off` at load. Set it in the environment of both processes: a
load with two different values is refused.

The server's own options work as usual, except for `--prefill-chunk`. It has no effect, because the plugin cuts a prompt
itself, in chunks of 32,768 tokens. `--max-concurrent` sets how many requests are live. `--no-mtp` leaves the drafter
out, and so does `"mtp": false` in the model's settings on both Macs.

## Prompt cache, vocabulary head and memory

Each rank keeps its half of a prompt's state: attention windows, compressed rows, index keys, Engram history and
drafter windows. The server pairs the two halves, bounds their memory and frees them. A prompt is saved up to its
second to last token, because the last one runs again for fresh logits. The same prompt, or a longer one with the same
start, continues from there. A longer prompt that continues is cut into other chunks than the same prompt read cold, so
it rounds differently and its reply can differ. A saved prompt cannot be cut shorter, so prompts that share only a start
gain from the cache when the server saves that start on its own. Images and ablation are part of the match.

A vocabulary head that the pack stores dense is always converted to 8 bit at load, and no setting keeps it dense. On
macOS 27 and later, greedy rounds of 33 rows and more read an int8 copy instead. It takes about 1 GB more on each Mac:
its own codes, and the pack's weights, which score the picks again.

Rank zero reads the vision tower from the pack for each image and frees it afterwards.

## Speed, 1 to 32 users

<!-- numbers-dsv41x -->

### The default

#### Decode, all users writing (tok/s, all users together)

*Default: every row reads its own experts.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 195 | 253 | 361 | 534 | 763 | 958 |
| code_edit | 281 | 400 | 666 | 938 | 1,015† | 981† |
| prose | 86.8 | 140 | 208 | 308 | 449 | 654 |
| prose, no drafts | 81.5 | – | – | – | 377 | – |
| tokens a round: new / edit / prose | 4.8 / 10.0 / 1.3 | 4.6 / 10.0 / 1.8 | 4.6 / 11.6 / 1.8 | 4.6 / 12.1 / 1.8 | 4.5 / 9.7 / 1.8 | 3.9 / 6.2 / 1.8 |

Only the time in which every user writes: from the last user's first token to the first user's last one. No new prompt is read in it. Tokens a round: for each user, over the whole reply.

† 16 users: 2 waves, all writing for 8.1 s or more and 32 users: 2 waves, all writing for 6.2 s or more. A run of its own with 1,200 tokens a reply, same prompts, same build.

#### Whole wave, prompts included (tok/s, all users together)

*Default: every row reads its own experts.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 195 | 240 | 327 | 455 | 615 | 735 |
| code_edit | 281 | 333 | 424 | 510 | 523 | 536 |
| prose | 86.8 | 133 | 194 | 277 | 389 | 536 |
| prose, no drafts | 81.5 | – | – | – | 342 | – |

From the first token of the first user to the last token of the last one, so the reading of the other users' prompts, one after the other, is in it (up to 13.7 s until the last first token, `code_edit` with 32 users and 1,311 tokens each).

#### One user (tok/s that each user sees, mean)

*Default: every row reads its own experts.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 195 | 130 | 90.0 | 65.0 | 44.9 | 29.2 |
| code_edit | 281 | 192 | 143 | 93.0 | 55.0 | 31.2 |
| prose | 86.8 | 70.5 | 51.3 | 37.9 | 27.0 | 19.4 |
| prose, no drafts | 81.5 | – | – | – | 22.7 | – |

From a user's own first token to their last. Where others' prompts are read meanwhile, that time is in it.

- `code_new` writes a new module. `code_edit` writes a file of about 1,326 tokens again with type hints, so most of the reply stands in the prompt. `prose` writes a story.
- Drafts copied from the prompt gave 77 % of the tokens of `code_edit`, 75 % with one user and 80 % with 16.
- Drafts on, greedy, thinking off, every user with a prompt of its own. Tokens a reply: 400; more where † stands.
- 32 users ran as one group, no request waited for a place. Prompts are read in turn: the last first token came after up to 13.7 s.
- Middle of 2 waves, 3 with one user; the fastest wave of a point is up to 11 % above its slowest.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless: experts in MXFP4, the shared expert and the dense weights in MXFP8. One load of the model, 2026-12-26. Started with `DSV41TP_EXPERT_VOTE` not set, the default: every row reads its own experts; `--prefill-decode-share 0`.

<!-- /numbers-dsv41x -->

<!-- numbers-dsv41 -->

### With the lossy expert vote

#### Decode, all users writing (tok/s, all users together)

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 194 | 259 | 355 | 604 | 952 | 1,212 |
| code_edit | 301 | 438 | 759 | 1,161 | 1,268† | 1,239† |
| prose | 87.7 | 139 | 204 | 309 | 506 | 793 |
| prose, no drafts | 81.7 | – | – | – | 377 | – |
| tokens a round: new / edit / prose | 4.8 / 11.4 / 1.3 | 4.7 / 11.0 / 1.7 | 4.5 / 11.6 / 1.8 | 4.5 / 12.2 / 1.8 | 4.5 / 9.7 / 1.8 | 3.9 / 5.8 / 1.8 |

Only the time in which every user writes: from the last user's first token to the first user's last one. No new prompt is read in it. Tokens a round: for each user, over the whole reply.

† 16 users: 2 waves, all writing for 6.5 s or more and 32 users: 2 waves, all writing for 5.8 s or more. A run of its own with 1,200 tokens a reply, same prompts, same build.

#### Whole wave, prompts included (tok/s, all users together)

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 194 | 245 | 325 | 493 | 724 | 863 |
| code_edit | 301 | 343 | 456 | 573 | 587 | 594 |
| prose | 87.7 | 132 | 190 | 279 | 422 | 622 |
| prose, no drafts | 81.7 | – | – | – | 343 | – |

From the first token of the first user to the last token of the last one, so the reading of the other users' prompts, one after the other, is in it (up to 13.1 s until the last first token, `code_edit` with 32 users and 1,311 tokens each).

#### One user (tok/s that each user sees, mean)

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 194 | 130 | 88.9 | 72.0 | 55.5 | 35.5 |
| code_edit | 301 | 211 | 161 | 109 | 64.1 | 35.4 |
| prose | 87.7 | 69.5 | 50.3 | 37.8 | 30.2 | 23.1 |
| prose, no drafts | 81.7 | – | – | – | 22.7 | – |

From a user's own first token to their last. Where others' prompts are read meanwhile, that time is in it.

- `code_new` writes a new module. `code_edit` writes a file of about 1,326 tokens again with type hints, so most of the reply stands in the prompt. `prose` writes a story.
- Drafts copied from the prompt gave 60 % of the tokens of `code_edit`, 76 % with one user and 61 % with 16.
- Drafts on, greedy, thinking off, every user with a prompt of its own. Tokens a reply: 400; more where † stands.
- 32 users ran as one group, no request waited for a place. Prompts are read in turn: the last first token came after up to 13.1 s.
- Middle of 2 waves, 3 with one user; the fastest wave of a point is up to 19 % above its slowest.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless: experts in MXFP4, the shared expert and the dense weights in MXFP8. One load of the model, 2026-12-26. Started with `DSV41TP_EXPERT_VOTE=3,1,65`, which is off by default and lossy; `--prefill-decode-share 0`.

<!-- /numbers-dsv41 -->

<!-- long-dsv41 -->

### Long prompts

The vote acts only in rounds of 33 rows and more, and one user never has that many. So these numbers and the columns for one user above hold with and without it.

One user: a new prompt, then decode of 400 tokens behind it:

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Prompt | First token (s) | Server's own prompt time (s) | Prompt tok/s | Decode, prose, no drafts (tok/s) | Decode, prose with drafts (tok/s) | Decode, new code with drafts (tok/s) |
|---|---|---|---|---|---|---|
| 500 | 0.245 | 0.244 | 1,858 | 80.9 | 86.3 | 182 |
| 8K | 1.00 | 0.999 | 8,121 | 80.0 | 86.0 | 172 |
| 32K | 3.24 | 3.23 | 10,099 | 79.5 | 88.7 | 171 |
| 64K | 6.11 | 6.09 | 10,721 | 78.2 | 84.7 | 174 |
| 128K | 12.7 | 12.7 | 10,337 | 77.6 | 85.2 | 163 |
| 256K | 25.0 | 25.0 | 10,470 | 77.2 | 85.8 | 153 |
| 512K | 51.7 | 51.6 | 10,143 | 75.6 | 89.5 | 165 |

One user: a turn in a running chat, 500 new tokens behind a chat that is kept:

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Kept chat | First token (s) | Server's own prompt time (s) | New tokens |
|---|---|---|---|
| 8K | 0.221 | 0.219 | 472 |
| 32K | 0.231 | 0.227 | 472 |
| 128K | 0.262 | 0.247 | 471 |
| 256K | 0.304 | 0.277 | 469 |
| 512K | 0.416 | 0.366 | 471 |

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Prompt | Peak memory, Mac 1 / Mac 2 (GB) | Lowest free memory, Mac 1 / Mac 2 |
|---|---|---|
| 500 | 160 / 161 | 34 % / 30 % |
| 8K | 161 / 161 | 33 % / 28 % |
| 32K | 167 / 167 | 29 % / 26 % |
| 64K | 169 / 169 | 27 % / 25 % |
| 128K | 171 / 171 | 25 % / 24 % |
| 256K | 173 / 174 | 25 % / 23 % |
| 512K | 181 / 181 | 23 % / 19 % |

The peak is that of the server's own memory from its start up to the end of that length, with the prompts it keeps. Free memory is the whole Mac's.

- K is 1,024 tokens. Sends: 5 at 500; two at 8K, 32K, 64K, 128K, 256K; one at 512K. The middle is shown, with two sends the mean. Answers behind 500 tokens: one send. Turns: three behind each chat, the middle is shown.
- The texts are Python sources, another one in every send. Nothing came from the prompt cache. First token: from sending the request to the first streamed token as the client sees it, on Mac 1 itself, so with chat template, tokenizer and cache look-up. Prompt tok/s is the prompt over that time. The server's own prompt time is from its log.
- The answers continue the same chat: the long text stays in the prompt cache. New code and stories are not in the prompt. Greedy, thinking off.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless: experts in MXFP4, the shared expert and the dense weights in MXFP8. One load of the model, 2026-12-26, context 1,048,576. Started with `DSV41TP_EXPERT_VOTE=3,1,65`, which is off by default and lossy; `--prefill-chunk 32768`, `--prefill-decode-share 0`, `--prefix-cache-mem 32GB`.

<!-- /long-dsv41 -->

## Changes since 0.6.1

- The load reads the codes of the first Engram table, 49 GB on each Mac, into the system's file cache, if an eighth of the memory stays available
  beside them. A prompt needs that table first. The system can take this memory back at any time.
- A round with drafts scores and picks the index blocks of all rows of a request in one launch. Before, each row had its own.
- In steps of 256 threadgroups and more the attention runs with four SIMD groups in each instead of sixteen.
- The decode kernels read BF16 as a type of its own.
- The server of `MLX_SERVE_REF` keeps up to 16 GB of freed buffers for a pair, before 8 GB. The numbers below include that.

Two M5 Ultra with 80 GPU cores and 256 GB each, 26 December, greedy, `DSV41TP_EXPERT_VOTE=3,1,65`, one load of each version. First token of a new prompt, median of three:

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| New tokens | 0.6.1 | 0.6.2 | Change |
|---|---|---|---|
| 8K | 1,059 ms | 1,020 ms | -4 % |
| 32K | 3,564 ms | 3,212 ms | -10 % |
| 44K | 5,146 ms | 4,341 ms | -16 % |
| 109K | 11,060 ms | 10,571 ms | -4 % |

Tokens a second of all requests together, with drafts. The first task is to write a piece of code from the prompt again; three quarters
of the tokens came from copied drafts (the server's log), so drafts hit far more often than in new text:

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| | 1 request, 0.6.1 | 0.6.2 | 16 at once, 0.6.1 | 0.6.2 |
|---|---|---|---|---|
| Write code from the prompt again | 269 | 278 | 1,242 | 1,255 |
| the same behind prompts of 32K tokens | | | 1,157 | 1,208 |
| A new story | 84 | 85 | 499 | 515 |
| A new Python module | 179 | 185 | 977 | 978 |
| Without drafts, code again | 80.9 | 81.6 | 353.7 | 356.9 |

The single waves of the two versions overlap for 16 stories, 16 modules and 16 short pieces of code.

**Which words come back:** without drafts, one request at a time, 12 of 12 replies were the same after a second start of one version, and the same in
0.6.1 and 0.6.2. With drafts two starts of one version need not write the same words: 1 of 12 replies was the same, in 0.6.1 and in 0.6.2.

**Memory:** two conversations of 998,921 tokens each, answered at the same time, took 182.5 GB on the first Mac and 180.1 GB on the second. The least
free memory was 24 % and 18 %, and nothing was swapped out.

## Changes from 0.6.0 to 0.6.1

- A request that decoded beside too many others, or beside one that cannot draft, drafts again once they have left. 0.6.0 freed what its
  drafter reads, so the request stayed without drafts to its end. This also needs the server's half, which the commit in `MLX_SERVE_REF` has.
- `NOTICE` names oMLX and MLX for the sorted experts' matrix product, and the text of the Apache License 2.0 is in this folder.

## Changes from 0.5.1 to 0.6.0

Against 0.5.1 without any setting, each of these can change the tokens of a reply:

- A dense vocabulary head is always converted to 8 bit. 0.5.1 kept it as the pack stores it.
- A longer prompt continues from a shorter saved one. 0.5.1 read it cold.
- What `DSV41TP_SPEED=all` turned on is always on, so rounds of many requests round as they did under it.

`DSV41TP_EXPERT_VOTE` is the only variable left. The others have no effect.

## How it is split

A layer makes two sums between the Macs, one after its attention and one after its experts. An Engram layer adds a
gather of the table rows the other Mac holds, and the end of a step gathers each rank's half of the vocabulary scores.
A greedy round gathers each row's best score and token instead, and a sampled one a few drawn tokens and their masses.
A step over many requests makes the same exchanges as a step of one, with a row for each request.

A round verifies up to 128 rows, or 256 where the server draws the tokens. When its drafts do not fit, the ones most
likely to hold stay. Both Macs decide this from the same gathered numbers, and keep the same tokens.

The same batch gives the same bits again. Another batch shape rounds differently, so a request's tokens can differ
between a run alone and a run in company.

## Build and test

```sh
zig build test                       # the claim and the round rules, without MLX
zig build gpu-test -Dmlx-lib=<dir>   # every test; <dir> is lib/mlx/lib of the mlx-serve checkout
zig build fixture -- <new folder>    # a tiny marked pack, to try a real pair with
```

`gpu-test` also runs on a machine without a GPU, on MLX's CPU backend. The tests of the Metal kernels and of a whole
pair need an M5 or later and skip elsewhere.

## Layout

| Path | What it is |
|---|---|
| `plugin.zig`, `config.zig` | The plugin's table, the claim, the refusals, the load check of the two ranks, the rounds |
| `src/deepseek_v41/deepseek_v41.zig` | The model |
| `src/deepseek_v41/batch.zig`, `src/deepseek_v41/decode/` | Steps and rounds over several requests, and their kernels |
| `src/deepseek_v41/prompt/` | How a prompt is cut into chunks, and the kernels of a chunk |
| `src/deepseek_v41/dspark.zig`, `round.zig`, `sampled.zig` | The drafter, what a round verifies and keeps, sampled draws |
| `src/deepseek_v41/engram.zig`, `src/engram_table.zig` | The Engram tables and the exchange of their rows |
| `src/deepseek_v41/prefix.zig`, `media.zig`, `ablation.zig`, `expert_vote.zig` | Prompt cache, images, ablation, the setting |
| `src/pair_test.zig`, `batch_test.zig`, `draft_test.zig` | Both ranks in one process: logits, repeats, draft rounds |

Most of `src/` started as a copy of mlx-serve's own DeepSeek-V4.1. A copied file names its source and commit in a
`copied_from` line, where `(trimmed)` means that code this plugin never runs was cut. See `NOTICE` for the license.
