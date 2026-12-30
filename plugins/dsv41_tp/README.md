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
  projections and the drafter's int8 copy of the vocabulary head on the matrix units.
- The same version of this plugin on both Macs, and the pack on each, whole or cut for its rank by
  `mlx-serve dist-cut`.
- An mlx-serve whose plugin ABI has the features below. Some of them are still in open pull requests. The plugin
  builds without those that are not required, and leaves out what they carry.

| In the server's plugin ABI | Without it |
|---|---|
| `Caps.tensor_batched`, `ModelTable.passes`, and prompt cache hooks that run on both ranks | Required |
| `Caps.tensor_media` | Text only |
| `Caps.tensor_drafts` | One token a step, no drafts |
| `ModelTable.forward_company` | Writers and prompts run separately |
| `Ablation.rows`, `Ablation.reads` and `Ablation.sites`, all three | No ablation |

## Install

The library of [`pair-20261230c`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230c) belongs to the server [`mac-20261230c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230c). Use it only there. To build it
yourself take the kit of the server commit in `MLX_SERVE_REF`. Under the same interface version other servers can number the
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

## The vote

`DSV41TP_EXPERT_VOTE` trades quality for speed when many requests run together. It is off by default. It is lossy:
rounds of 33 rows and more read fewer experts, and a reply then depends on the requests it shares a round with. A row
is one token of one request, a draft included.

| Value | Effect |
|---|---|
| `3` | Each row keeps its 3 strongest experts. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. |
| `3,1,65` | The same up to 64 rows. From 65 rows each row keeps only its strongest expert, and a weaker pick that only two rows share moves too. |

**The price.** With `3,1,65` 1,623 of 1,947 test questions were answered right, without the vote 1,653: 68 were lost and 38 won (exact McNemar test,
p 0.005). Many requests ran together, so most of the tokens came from rounds with more than 64 rows. What it gains in speed stands [below](#speed-1-to-32-users).

| Tests | Questions | Right without the vote | with `3,1,65` | p |
|---|---|---|---|---|
| General: AIME, MATH-500, MMLU-Pro, IFEval | 1,263 | 1,141 | 1,122 | 0.020 |
| Writing a file again with type hints | 438 | 302 | 290 | 0.088 |
| Code: HumanEval+, CanItEdit | 246 | 210 | 211 | 1.000 |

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

A chat's saved states and the request that goes on from the last one hold their compressed rows and index keys once, on both
Macs. A state adds only its windows and open groups. A request that leaves the chat in the middle while the chat goes on gets
a copy of the rows. `DSV41TP_ROWS_ONCE=0`, on both Macs, gives each state its own copy again.

Every token comes from the vocabulary head as the pack stores it, with sums in 32 bits. The drafter reads an int8 copy, 331 MB on each Mac: it only
proposes, and what it proposes is judged by the pack's head. `DSV41TP_HEAD_8BIT=1`, on both Macs, takes the tokens from a copy rounded to 8 bits instead.
That is lossy and off by default. A load with two different values is refused, and a load with `1` says so in its log.

One user's plain steps without sampling look at the head in 4 bits first: 166 MB on each Mac, counted with the weights. Every column that could still be
the best is then scored from the pack's head, so the token is the one the whole head gives. The load makes this copy where an eighth of the memory stays
available beside it, and says in the log how long that took. Without it every token comes from the whole head.
Where the server's MLX lets a kernel look at the link itself, the two Macs also tell each other what their best column reaches. What only one Mac can do,
neither does: if one has no room for the copy, the other lets go of its own, and if one has no such server, neither tells. The pair loads, and one line in
both logs names the rank and the reason.

Rank zero reads the vision tower from the pack for each image and frees it afterwards.

## Speed, 1 to 32 users

These tables were measured with 0.6.3. The speeds of this version are in the notes of [`pair-20261229`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229).

### Without the vote, the default

<!-- numbers-dsv41x -->

While all users write, tok/s of all together, 0.6.2 → 0.6.3:

*Default: every row reads its own experts.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 195 → 192 | 253 → 260 | 361 → 366 | 534 → 557 | 763 → 766 | 958 → 1,021 |
| code_edit | 281 → 309 | 400 → 427 | 666 → 685 | 938 → 966 | 1,015† → 1,275† | 981† → 1,673† |
| prose | 86.8 → 88.2 | 140 → 141 | 208 → 211 | 308 → 314 | 449 → 476 | 654 → 674 |
| prose, no drafts | 81.5 → 81.5 | – | – | – | 377 → 388 | – |

Whole waves, prompts included, tok/s of all together, 0.6.2 → 0.6.3:

*Default: every row reads its own experts.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 195 → 192 | 240 → 245 | 327 → 333 | 455 → 464 | 615 → 615 | 735 → 767 |
| code_edit | 281 → 309 | 333 → 341 | 424 → 443 | 510 → 526 | 523 → 582 | 536 → 624 |
| prose | 86.8 → 88.2 | 133 → 133 | 194 → 195 | 277 → 282 | 389 → 409 | 536 → 548 |
| prose, no drafts | 81.5 → 81.5 | – | – | – | 342 → 351 | – |

- Greedy, drafts on where nothing else is said. Tokens a reply: 400; 1,200 where † stands, in a run of its own.
- The fastest wave of a point lay up to 11 % (before) and 25 % (now) above its slowest. Read smaller differences as none.

<!-- /numbers-dsv41x -->

### With the vote

The same library with `DSV41TP_EXPERT_VOTE=3,1,65`. It is an option with [a price](#the-vote).

<!-- numbers-dsv41 -->

While all users write, tok/s of all together, 0.6.2 → 0.6.3:

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 194 → 184 | 259 → 256 | 355 → 361 | 604 → 643 | 952 → 1,010 | 1,212 → 1,282 |
| code_edit | 301 → 298 | 438 → 458 | 759 → 788 | 1,161 → 1,153 | 1,268† → 1,499† | 1,240† → 1,850† |
| prose | 87.7 → 90.9 | 139 → 142 | 204 → 210 | 309 → 313 | 506 → 545 | 793 → 823 |
| prose, no drafts | 81.7 → 81.6 | – | – | – | 377 → 388 | – |

Whole waves, prompts included, tok/s of all together, 0.6.2 → 0.6.3:

*With `DSV41TP_EXPERT_VOTE=3,1,65`, off by default and lossy.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 194 → 184 | 245 → 245 | 325 → 329 | 493 → 523 | 724 → 742 | 863 → 912 |
| code_edit | 301 → 298 | 343 → 353 | 456 → 476 | 573 → 575 | 587 → 636 | 594 → 668 |
| prose | 87.7 → 90.9 | 132 → 138 | 190 → 196 | 279 → 281 | 422 → 451 | 622 → 637 |
| prose, no drafts | 81.7 → 81.6 | – | – | – | 343 → 352 | – |

- Greedy, drafts on where nothing else is said. Tokens a reply: 400; 1,200 where † stands, in a run of its own.
- The fastest wave of a point lay up to 19 % (before) and 28 % (now) above its slowest. Read smaller differences as none.
- One user with `code_new`: the table's point has three prompts. Over 40 prompts the speed was the same, +0.1 % (95 % range -1.2 to +1.3).

<!-- /numbers-dsv41 -->

<!-- long-dsv41 -->

Seconds to the first token, one user, 0.6.2 → 0.6.3:

| | 500 | 8K | 32K | 128K |
|---|---|---|---|---|
| A new prompt of this length | 0.245 → 0.229 | 1.00 → 1.01 | 3.24 → 3.21 | 12.7 → 12.3 |
| 500 new tokens behind a kept chat of this length | – | 0.221 → 0.210 | 0.231 → 0.218 | 0.262 → 0.238 |

The vote acts only in rounds of 33 rows and more. One user never has that many, so this table holds with and without it.

<!-- /long-dsv41 -->

Prompts of 256K and 512K tokens were last measured for [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227).

## Changes from 0.6.20 to 0.6.21

Nine changes shorten rounds of five or more writers. Prompts and rounds of one to four writers keep the launches of 0.6.20.
Each row below compares one change with its previous operation at the same width. A change in rounding can change the reply.

Set `DSV41TP_ROUND_FORMS` on both Macs before loading. Unset enables all nine, as does `1022` (`0x3fe`). Use `0` for the
launches of 0.6.20. The last column gives the mask for turning off just that row. To disable several, clear their bits.
Both Macs must request the same number. Invalid values and bits outside 1 through 12 refuse the load. `DSV41TP_INDEX_SHARED`
remains independent.

| Bit | Form | What changes | Result | Mask with this bit off |
|---|---|---|---|---|
| 1 | `nib` | Read two routed expert scales per byte and restore each scale exactly. | Same words | 1020 |
| 2 | `one_merge` | Merge matching attention blocks directly into the layout the output projection reads. | Same words | 1018 |
| 3 | `mix_wait` | Mix the streams while the Macs exchange sums and prepare the next attention input one operation earlier. | Same words | 1014 |
| 4 | `rope_in` | Rotate query heads for their positions in the operation that computes them. | Same words | 1006 |
| 5 | `compress_once` | Project the whole group through the compressor together instead of reading its weights for each row. | Different rounding | 990 |
| 6 | `keep4` | Sum four parts of the long query and window projection at 97 to 128 rows. | Different rounding | 958 |
| 7 | `heads_blocks` | Read a second copy of the query weights arranged in contiguous tiles. | Same words | 894 |
| 8 | `low_steps` | Use measured round times to choose draft lengths for 13 to 16 writers too. | Different lengths can change rounding and words | 766 |
| 9 | `step0` | Fill draft windows before the host reads the picks. Only the accepted prefix becomes visible. | Draft projections can round differently | 510 |
| 10 | `pack_latent` | Experimental, off by default. Set `2046` (`0x7fe`) to add it to the nine above. The wide BF16 projection stores all query rows followed by all window rows. | Same words expected | 1022 |
| 11 | `pool_pages` | Experimental, off by default. Set `3070` (`0xbfe`) to pad a pool buffer seen moving at fixed capacity with at least 20 users. Costs a copy on conversion. Compare fresh loads. | Same words expected | 1022 |
| 12 | `draft_out` | Experimental, off by default. Set `5118` (`0x13fe`) to group the wide draft heads inside inverse RoPE and join the two projections' layouts. | Same words expected | 1022 |

Each Mac budgets the extra weights separately. If memory is tight it leaves out `heads_blocks` first, then `nib`,
and logs each omission. The original weights remain available. Layers whose scales cannot be restored exactly use the original bytes.

## Changes after 0.6.19

**In 0.6.20, one user writing at a temperature gets more tokens per second.** The drafter now samples possible next words.
The GPUs decide which drafts to keep and can start the next round's drafts while the host is still waiting for the answer.

The 30 December trial covered 35,599 rounds with drafts on two Macs, with one user, temperature 1.0 and thinking on.
The pair loaded the model once and switched methods in blocks of 20 rounds. Speeds are tokens per second, with 95% ranges for the gains.

| Task | Greedy drafts | Sampled drafts, separate operations | Sampled drafts, fused operations | Gain over greedy drafts |
|---|---:|---:|---:|---:|
| New code | 161.4 | 164.0 | 173.2 | +7.4% (+3.9 to +11.3%) |
| Prose | 103.8 | 105.0 | 110.8 | +6.7% (+3.8 to +9.7%) |

Combining the GPU operations added 5.7% on code (+2.6 to +8.9%) and 5.5% on prose (+2.8 to +8.4%) over running them separately.
At the same row count, sampling added 0 to 0.2 ms per round with the operations combined and 0.8 to 1.0 ms with them separate.
Drafts paused 3% of the time on code and 36% on prose. We estimate a **4 to 5% gain for a whole prose reply**.

**Two users and more also draw their drafts in fewer operations**, with one product over the draft head for everybody's rows. A round takes 0.8 to 1.5 ms less:

| Users | Round before, ms | Now | Change, ms (95% range) |
|---:|---:|---:|---:|
| 2 | 33.1 | 32.3 | −0.78 (−0.88 to −0.68) |
| 4 | 46.1 | 45.2 | −0.93 (−1.17 to −0.69) |
| 8 | 62.4 | 61.3 | −1.11 (−1.61 to −0.68) |
| 16 | 86.5 | 85.0 | −1.47 (−2.24 to −0.76) |
| 28 | 112.3 | 111.3 | −1.07 (−2.83 to +0.83), not certain |

Rounds with the same number of rows, half new code and half prose, temperature 1.0, thinking on, two Macs, 30 December, one load that switched
between both ways every 20 rounds. Switching between two equal ways moved a round by −0.4 to +0.6 ms.

**One user's rounds with drafts write 0.93 % more tokens a second on new code (± 0.21) and 0.59 % on prose (± 0.32)**, greedy, in the same words in 56 of 56
replies. The experts are read once at 3, 4 and 6 rows, their second product runs in groups of 64 threads at 5 to 8 rows, and the attention's last product takes
the server's own one-row text at 2 to 5 rows. Two M5 Ultra with 80 GPU cores each, 30 December, one load of a trial build on 0.6.13, 95 % ranges. Reading the
experts once is an idea and a kernel by bradleypeters, see `NOTICE`.

## Changes from 0.6.18 to 0.6.19

For the server commit in [`MLX_SERVE_REF`](MLX_SERVE_REF). Use it only with that server.

- **Prompts of 1,000 to 3,800 new tokens get their first token sooner**: 9 ms less of 274 with 1,000 new tokens, 8 of 311 with 1,300, 25 of 391 with 2,000,
  37 of 450 with 2,500, 40 of 507 with 3,000, measured in one load of a trial build. The two Macs share the rows of such a pass, which ran whole on both. Words
  can change: the router and the query projection round otherwise for fewer rows. The first token was the same in 228 of 234 readings, and in the other
  six two words were nearly level. `DSV41TP_PROMPT_FORMS=0` turns it off, with the forms of 0.6.18.
- **The second Engram table no longer pushes the first one out of the system's file cache.** With 32 requests 70 to 76 % of the first table were left there
  after 12 minutes, because the rows of the second went through the same cache. They are now always read past it. The rule that reads a prompt of 4,096 new
  tokens and more in two parts counted the rows of both tables that were not in memory. It now asks for the first table alone, and reads in two parts from
  3,072 missing rows on. Time to the first token behind a kept chat of 33,200 tokens, 30 December, a trial build, 6 texts a size with each rule:

  | New tokens | 78 % of the first table in memory, before | Now | All of it in memory |
  |---|---|---|---|
  | 4,500 | 695 ms | 677 ms (-17.7 ± 6.6) | no change |
  | 5,600 | 833 ms | 789 ms (-43.4 ± 16.4) | no change |
  | 6,200 | 913 ms | 859 ms (-53.7 ± 13.2) | no change |
  | 8,000 | 1,054 ms | 1,055 ms (+0.7 ± 8.9) | no change |

  Whether the first table now stays in memory through a long run with many agents is not measured. No setting turns this off.
- **Many users with long chats: 1.5 ms less a round** (1.0 to 1.9) of 121, with 28 users whose chats held 30,000 to 160,000 tokens, in the same words. The
  chats are dealt out by their length, and each Mac searches the index for its own part. `DSV41TP_INDEX_SHARED=0` turns it off.

## Changes from 0.6.17 to 0.6.18

For the server commit in [`MLX_SERVE_REF`](MLX_SERVE_REF). Use it only with that server.

- **A prompt is no longer read in two passes because of where its chat ends.** Where that end lay 512 to 1,706 rows behind a multiple of 8,192, counted from the
  chat's first token, those last rows ran as a pass of their own and read all experts once more. That was one in eight of real agents' prompts with 1,000
  new tokens and more. The cut cost 83 ms more with 3,500 new tokens and 73 with 4,200. Words can change. `DSV41TP_WHOLE_TAIL=0` cuts as before.
- **A kept chat's next prompt gets its first token sooner**, in the same words. Two changes, each measured by itself in a trial build:
  - The rows of the first Engram table are copied out of memory, where they lie anyway, in place of one read each: 19 ms less of 310 with 1,100 new
    tokens, 46 of 569 with 3,000, 132 of 1,084 with 8,000. `DSV41TP_HELD_ROWS=0` turns it off.
  - Passes of 1,280 to 6,143 rows run their experts on the schedule of the longer ones: 13 ms less with 2,000 new tokens, 15 with 3,000. Up to 2,048
    rows they also read their next weights ahead, which is not in these numbers. `DSV41TP_PROMPT_SEG=0` turns both off.
- **Prompts of 2,500 to 6,400 new tokens run in the form that was fastest at their size**: 24 ms less of 509 with 3,000 new tokens, 64 of 657 with 4,200, 76 of
  724 with 5,000, 112 of 877 with 6,200, in one load of a trial build with the changes above. Words can change. `DSV41TP_PROMPT_FORMS=0` turns it off.
- **Two users and more who write at a temperature: 7.0 % more tokens a second** (3.5 to 10.7), measured with 28 in a trial build. Their drafts are drawn
  from the drafter's own probabilities in place of its best word. Replies follow the model's own probabilities as before, but the same seed can give
  other words. `DSV41TP_DRAWN=0` brings the old drafts back.

All settings must be the same on both Macs. The numbers are under [A setting](#a-setting).

## Changes from 0.6.16 to 0.6.17

For the server commit in [`MLX_SERVE_REF`](MLX_SERVE_REF). Use it only with that server.

- **17 users and more with drafts: 3.7 to 3.9 % more tokens a second**, measured in a trial build. A round takes about 8.5 ms longer each time its rows
  pass a multiple of 16. The plugin learns that price while it runs and moves a round's end to such a step where that brings more tokens a second. The
  rounds are cut elsewhere, so words can change. `DSV41TP_ROW_STEPS=0` turns it off; it must be the same on both Macs. The numbers are under
  [A setting](#a-setting).

## Changes from 0.6.14 to 0.6.16

For the server commit in [`MLX_SERVE_REF`](MLX_SERVE_REF). Use it only with that server. 0.6.15 is the number of a draft for another collection of plugins.

- **Many users with long chats.** The index work of all users goes together also when some of their chats are longer than 16,384 tokens, and a round's
  attention launches are no longer submitted one by one. The words are the same. `DSV41TP_INDEX_LONG=0` and `DSV41TP_TABLES=0` turn them off.
- **Short prompts and the end of every prompt.** Pieces of 17 to 192 rows run their experts on the launches of many users' steps: a prompt of 100 new
  tokens took 122 ms in place of 146, one of 500 tokens and more 12 ms less. Words can change. `DSV41TP_PROMPT_END_KERNELS=0` turns it off.
- **A chat's kept states hold its compressed rows and index keys once**, where each had a copy of 3.4 MB per 1,000 tokens. `DSV41TP_ROWS_ONCE=0` turns it off.

What each saves is under [A setting](#a-setting), measured in a trial build with the first two parts. All four settings must be the same on both Macs.

## Changes from 0.6.13 to 0.6.14

For the server [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c). Use it only with that server.

- **A question asked beside a chat starts at the chat's end.** A prompt's state is now taken where the server asks, four tokens before the prompt's end. A
  request that repeats the chat and ends in another question, as Claude Code's progress labels for its agents do, then reads the question only. Before, the
  kept state was too long for it by a few tokens, and it read the chat's last turn again. `MLX_SERVE_SAVE_BEFORE_REPLY=0` on the server turns it off.

## Changes from 0.6.12 to 0.6.13

For the server [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229). Use it only with that server.

- **Plain steps of 2 to 32 users.** The GPU picks each user's token, and up to four layers of the next step start before the host has read them. A step
  waits for the GPU once. `DSV41TP_TOGETHER=0` turns it off. It needs a server that knows `NativeDrafter.plain_group`; with the server's rule for groups,
  requests that may draft get such steps too while drafts do not pay.
- **Plain steps of 2 to 4 users** also run the launches that one user's rounds got in 0.6.12, and the input and query launch of such a round. The words
  round otherwise. `DSV41TP_ROWS=0` turns them off, with one user's.
- **One user's rounds with drafts**: the next drafts start behind the trunk, and the drafter runs on joined launches. See `DSV41TP_GAP` below.
- **8 users and more**, plain steps and rounds with drafts: the attention's index work goes a kind of launch at a time, for all users, and no longer user
  by user. The words are the same. `DSV41TP_INDEX=0` turns it off.
- No drafts are started behind a round that read none of its own: a plain step comes next.
- Late rows of the Engram tables are read without the server's safetensors reader.

Two M5 Ultra with 80 GPU cores each, 28 December, new code, plain steps, in trial builds, not in this version. What the two give together was not measured.

| Users | A step before | Next step started early | The launches of few rows | Tokens a second a user with those launches |
|---|---|---|---|---|
| 2 | 15.4 ms | -7.3 % | -1.16 ms (-1.52 to -0.80) | 64.8 → 70.1 |
| 4 | 21.4 ms | -5.2 % | -1.61 ms (-2.75 to -0.46) | 46.7 → 50.5 |
| 8 | 30.4 ms | -3.9 % | not used | – |
| 32 | 60.3 ms | -1.5 % | not used | – |

At 8 users the input and query launch lost about 0.4 ms a step in a short run (48 replies), and the other two showed no sure gain.
The third column is the mean of three loads, with drafts off, greedy and with a temperature. The ranges are 95 %.

The index work of 8, 16 and 32 users, with drafts and without, contexts of 1,200 to 7,500 tokens: 1.7 % (±0.7) less time a token over 16 cells, in a trial
build without the early start of the next step.

## Changes from 0.6.11 to 0.6.12

One user's rounds with drafts run three launches in other forms. `DSV41TP_ROWS=0` brings back those of 0.6.11.

| Form | Rows | Words |
|---|---|---|
| The hidden stream, the router and its picks in one launch | 2 to 6 | the same |
| The attention's last product (`wo_b`) on vectors | 2 to 5 | rounded otherwise: a row has the words it has alone |
| The query product (`wq_b`) on twice the threadgroups | 2 and 3 | the same |

Two M5 Ultra with 80 GPU cores each, 28 December, one user, µs a round (standard error), in a trial build, not in this version:

| Rows | One launch, code | One launch, prose | `wo_b`, code | `wo_b`, prose |
|---|---|---|---|---|
| 2 | – | -531 (9) | – | -499 (26) |
| 3 | -215 (19) | -205 (6) | -588 (36) | -558 (14) |
| 4 | -129 (16) | -132 (5) | -380 (69) | -462 (35) |
| 5 | -167 (13) | -190 (17) | -230 (33) | -142 (68) |
| 6 | -58 (11) | -98 (36) | +97 (43) | +97 (223) |

The third form saves little: 26 µs (8) at 2 rows of prose and 45 (10) at 3 rows of code, and 6 µs (14) more at 3 rows of prose by another reading.
Several users keep the launches and the words of 0.6.11. Their rounds with drafts have more rows, and on one Mac the first two forms are slower from
7 rows on. In plain steps of 4 users no gain was found: -14 µs a step (95 % range -151 to 123) and +29 (-77 to 135). A prompt runs as before.

A request with a temperature takes the plain steps of a greedy one, see `DSV41TP_SAMPLED` below.

## Changes from 0.6.10 to 0.6.11

The log says at load if `DSV41TP_START` is `0` or the library was built for a server without `plain_rounds`, and once if the server sends plain
steps without asking for `plain_rounds`. In 0.6.10 plain steps were slower then and no line said why.

The load also makes the kernels that pick one user's greedy token, with and without blocked tokens. Before, the first greedy reply waited for Metal's
compiler. How long was not measured. If one cannot be compiled, a slower way gives the same token, and the log says so.

That neither Mac can share its half of the head, because both servers' MLX has no kernels for it, is a warning now. It costs speed only.

## Changes from 0.6.9 to 0.6.10

- **A pair where only one Mac can share its half of the head loads again.** 0.6.9 refused it. Now neither Mac shares, and where only one has the second copy
  of the head, neither uses one. One line in both logs says so, with the rank and the reason: `one user's token: rank 1 has no room for the head's second
  copy in 4 bits, so neither Mac uses one: every token comes from the whole head`. The words are the same either way.

One user without drafts also gets each token sooner, in the same words. Two M5 Ultra with 80 GPU cores each, 28 December, greedy, µs a token saved by each part:

| Part | Behind a short prompt | Behind 1,850 tokens |
|---|---|---|
| The attention's last product asks for the attention's sums before its first weights, where it waited for the weights first | 61 | 73 |
| The attention runs only over the parts of its list that hold a key. The list has 512 places, mostly empty behind a short prompt and full in every layer from 866 tokens on | 23 | – |

Measured in a trial build, not in this version; all 224 replies had the same words. The load compiles these kernels, so no reply waits for one. If one
cannot be compiled the kernel of 0.6.9 stays in its place, and the log says so once. Steps of several rows, drafts and prompts run as before.

## Changes from 0.6.8 to 0.6.9

One user without drafts gets each token sooner once more, in the same words: 56 µs a token (95 % range 43 to 68; two M5 Ultra with 80 GPU cores each,
28 December, greedy, a trial build, not this version). All 120 replies had the same words.

- **What is new.** Each Mac scores its half of the head's columns. The one without the best column had many left that could still win its own half. Now
  both tell each other what their best one reaches, and leave out what cannot reach the higher of the two. Nothing waits for that word: if it comes late,
  the Mac scores more columns, and the token is the same.
- **One exchange more a plain step**, 16 bytes from each Mac, and for nothing else: not for layers begun early and thrown away, not in a round with drafts,
  not for sampled replies or several users at once. A step that runs again after a slow read of an Engram table has it twice.
- **A new reason to refuse a load**, in 0.6.9 only: just one of the two Macs can do this.

## Changes from 0.6.7 to 0.6.8

One user without drafts gets each token sooner, in the same words. Two M5 Ultra with 80 GPU cores each, 28 December, greedy, µs a token saved by each part:

| Part | Saved |
|---|---|
| The token from the upper four bits of the head's codes: only the columns that can still win are scored in full | 36 |
| The router finds its six experts by two rankings, where it took one round for each | 20 |
| The attention's last product runs in 160 threadgroups, where 1,280 had to report before the CPU was told | 56 |
| The pick of the token from a whole head reads four neighbours at a time | 15 |

Each was measured in a trial build, not in this version. The last one now serves only where the first does not, so the two do not add up.

- **No reply should change.** Each part picks or adds the same numbers in the same order. The kernel tests compare every word with the launches that wider
  steps take, or with the whole head's pick. A column of the head is left out only where a bound that holds for every row says that it cannot win.
- One exception, not seen in any reply: a router's key that is no number. It counts as the lowest key. Where fewer than six keys are numbers, the lowest
  experts fill up.
- Steps of several rows, sampled replies and drafts use the whole head as before.

## Changes from 0.6.6 to 0.6.7

- **A slow drive no longer ends the pair.** In a plain step of one user the rows of both Engram tables come late, while the GPUs already work. 0.6.5 and
  0.6.6 waited 1 s for them, and then the step failed on both Macs. Now the wait ends 250 ms after the read began. Both Macs then run that step again from the
  state before it, with reads the host waits for, as long as the drive takes. The words stay the same. Each time both logs say so: `Engram rows for
  a plain step, rank 0: there, rank 1: not there after 250 ms; the step ran again with reads the host waits for, in N ms`. A read that fails there too ends the
  request as before.
- Why 250 ms: while a row is missing the GPUs of both Macs stand still, for everyone. Running a step again costs about as much as a step, some 10 ms, and the
  drive's time. So a longer wait gains nothing.
- **What the limit on a launch's wait covers.** A launch that waits for the other Mac's part itself gives up after 6,500,000 looks, about 2.7 s (1.6 to 3.3 s by how
  long a look takes), and both servers end. Only steps of one row have such launches. The first 2,000 waits of a server have no limit, since the other Mac may
  still compile its kernels. The layers in front of a table that the host waits for leave the wait to MLX, which has no limit of its own, and so do steps
  of several rows. New in this version is the part about the table: before, a slow read there could trip the limit.
- `DSV41TP_START` is `0` or `1`. The parts 2, 4 and 8 are gone.
- The `[start]` line at a request's end is in the log at level `debug` only.

## Changes from 0.6.5 to 0.6.6

One user without drafts gets each token sooner once more, in the same words. Two M5 Ultra with 80 GPU cores each, 28 December, greedy, µs a token saved by
each part:

| Part | Saved |
|---|---|
| The token's row goes into a layer's window by one launch beside the attention, where MLX copied the window and wrote the row behind it | 45 |
| The begun layer 0's stream comes out of the embedding in its four copies, without four small launches | 13 |
| The launches that make a sum's part, the attention's last product and the experts', tell the CPU themselves that it is there, without a launch of MLX's behind each | 83 |
| The launches that read a sum, the router and the streams' expand, wait for it themselves, without a launch of MLX's in front of each | 109 |

Each was measured in a trial build, not in this version. All four in one build saved 246 (95 % range 223 to 270): 9.98 to 9.73 ms a token.

The last two need a server whose MLX has the patch `mlx-metal-fence-inside`, a library built with that server's kit, and `MLX_METAL_FAST_SYNCH=1` when the
server starts. Without them MLX's launches run there as before. The load says in the log whether MLX has the patch, and the end of each
reply of 32 plain steps says how many sums crossed so: `inside the launches: of O sums in S steps N rung for, M waited for`, once with a warning where under half did.
Behind it stands the longest wait of a launch since the last such line, whichever request it was for.
A launch that waits some seconds for a sum gives up: then the server sends nothing more over the link, ends its requests with an error and exits.

## Changes from 0.6.4 to 0.6.5

One user without drafts gets each token sooner again. Two M5 Ultra with 80 GPU cores each, greedy, µs a token saved by each part:

| Part | Saved |
|---|---|
| Up to four layers of the next step start before the host has read the token, where 0.6.4 started one. The rows of both Engram tables come late and hold nobody | 217 |
| The router reads eight neighbours of its row and gate at once, in a shorter kernel | 191 to 196 |
| The attention's last product runs on the server's one-row kernel | 145 to 148 |
| The experts' last product gives each of the shared expert's two outputs a SIMD group | 11 to 28 |
| The mixes of a layer's stream are computed beside its attention | 21 to 22 |
| Both splits of a layer's mixes run earlier, out of the way of the wait for the other Mac | 54 to 62 |
| The best token, the drafter's row and the last collapse with its norm take a launch each (both ranks' best token one more) | about 25, inside the noise |

Each was measured in a trial build, not in this version, and they need not add up. The first part needs a server that sends a step's message
past the queue of the link; without that it can cost time. All but the attention's last product keep their words. That one adds in another order, so a reply can
differ from 0.6.4's; its error against float64 is the same.

The router is no longer held a second time: 157 MB less on each Mac than 0.6.4.

## Changes from 0.6.3 to 0.6.4

One user without drafts gets each token sooner, in the same words. Two M5 Ultra with 80 GPU cores each, greedy, µs a token
saved by each part, with the 95 % range where one was taken:

| Part | Saved |
|---|---|
| The next step's first layer starts before the host has read the token (`DSV41TP_START=1`, now the default). Needs a server with `NativeDrafter.plain_rounds` | 450 |
| `wo_a` in 160 smaller groups of threads | 135 (101 to 169) |
| The drafter's window rows are written before the next draft, all in one product | 109 (102 to 117) |
| The router reads its row and gate in pairs | 102 (96 to 109) |
| Each Mac computes half of an Engram projection | 55 (45 to 65) |
| Four layers go to the GPU at once | 47 (36 to 58) |
| The experts' last product reads an activation once for two outputs | 45 (35 to 56) |
| The query projection on twice the groups of threads | 38 (22 to 54) |

Each was measured in a trial build, not in this version, and they need not add up. Steps of several requests and rounds with
drafts keep their kernels.

- Steps and rounds of up to eight rows halve the Engram projections and hand over four layers at once too. The speed of that is not
  measured.
- The router is held a second time in the order the pairs need: 157 MB more on each Mac.

## Changes from 0.6.2 to 0.6.3

For the server [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228). Use it only with that server.

- A greedy round of many requests verifies up to 384 rows, 128 before.
- With `DSV41TP_EXPERT_VOTE`, rounds of 129 to 256 rows where the server draws the tokens read fewer experts too.
- A prompt's piece of 257 to 1792 tokens runs whole on both Macs. Before, they shared the rows of most lengths.

## Changes from 0.6.1 to 0.6.2

- The load reads the codes of the first Engram table, 49 GB on each Mac, into the system's file cache, if an eighth of the memory stays available
  beside them. A prompt needs that table first. The system can take this memory back at any time.
- A round with drafts scores and picks the index blocks of all rows of a request in one launch. Before, each row had its own.
- In steps of 256 threadgroups and more the attention runs with four SIMD groups in each instead of sixteen.
- The decode kernels read BF16 as a type of its own.
- The server `mac-20261227` keeps up to 16 GB of freed buffers for a pair, before 8 GB. The numbers below include that.

Two M5 Ultra with 80 GPU cores and 256 GB each, 26 December, greedy, `DSV41TP_EXPERT_VOTE=3,1,65`, one load of each version. First token of a new prompt, median of three:

| New tokens | 0.6.1 | 0.6.2 | Change |
|---|---|---|---|
| 8K | 1,059 ms | 1,020 ms | -4 % |
| 32K | 3,564 ms | 3,212 ms | -10 % |
| 44K | 5,146 ms | 4,341 ms | -16 % |
| 109K | 11,060 ms | 10,571 ms | -4 % |

Tokens a second of all requests together, with drafts. The first task is to write a piece of code from the prompt again; three quarters
of the tokens came from copied drafts (the server's log), so drafts hit far more often than in new text:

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

## A setting

`DSV41TP_START` submits work before the host has read the token it follows, for one request alone. It is `1` unless set, `0`
switches it off, and both Macs need the same value. Any other value refuses the load. A greedy plain step then waits for the GPU once, and up to four layers of the next step run
behind it, with the same tokens. It needs a server that knows `NativeDrafter.plain_rounds`. With a library built for any other it stays off,
and the log says so at load, as it does for `0`. An older server that loads this library does not say that it is older. So the log of the first Mac has one
line when 32 steps of one row have come as forwards and the server has not asked for `plain_rounds` until then. A newer server does not ask for
requests with penalties, a grammar or log-probabilities: if only such came, the line means nothing.

With it on, each request ends with a `[start]` line in both logs, at level `debug`: the plain steps that waited once, how many next steps they
began, took and threw away, the layers they began, and the steps that ran again for want of a late row.

A request with a temperature takes the same steps where the server knows `NativeDrafter.plain_sampled`: the server's sampler picks from the whole
row, and the replies for a seed stay the same. The Macs exchange the row and the token. `DSV41TP_SAMPLED=0` switches that off; it is read when the
model loads, on the Mac that takes the requests.

`DSV41TP_ROWS` is `1` unless set; `0` turns the forms of 0.6.12 for 2 to 6 rows off, and with them those for plain steps of 2 to 4 users. Both Macs need the
same value, and any other refuses the load.

`DSV41TP_TOGETHER` is `1` unless set; `0` gives several users' plain steps back to the server's own picks, one step at a time. `DSV41TP_START=0` does so too.
Both Macs need the same value, and any other refuses the load. The begun layers are used when the next step has the same users in the same order, with the
tokens the GPU picked. Else they are thrown away, and after several in a row the plugin begins more seldom. Nothing is begun for a request that ends with
the step. A request with a temperature needs the server's sampler, which sees the whole row; without it it draws in a round of its own. Each request ends
with a `[start] .. beside others` line in both logs at `info`: steps, begun, taken, thrown away.

`DSV41TP_GAP` is `1` unless set; `0` turns two things off that one user's draft rounds do. Both Macs need the same value, and any other refuses the load.

- The next drafts go out behind the trunk, before the host has read the round: the GPU counts the drafts that stay. The words are the same. A request of
  fewer than 128 tokens starts them as before.
- The drafter runs on the launches that several users' drafts take. It can draft other tokens, and then a round has other rows and can round otherwise.

Two M5 Ultra with 80 GPU cores each, 28 December, one user, greedy, µs a round (95 % range), in a trial build on 0.6.11, not in this version:

| Part | Code | Prose |
|---|---|---|
| The drafts behind the trunk | -194 (-218 to -170) | -189 (-251 to -128) |
| The joined launches | -155 (-176 to -134) | -134 (-217 to -52) |

Requests with a temperature and thinking take the same path. Where the server draws itself (`top_k` together with `top_p`, penalties, a grammar) nothing
starts early, and with several users neither part acts. Each request ends with a `[gap]` line in both logs at level `debug`, and the load with one at
`info`: how many drafts could start early, did, were taken and thrown away, and the drafter's layers on the joined launches.

`DSV41TP_INDEX` is `1` unless set; `0` gives 8 users and more the index work user by user again, in the same words. Both Macs need the same value, and any
other refuses the load.

`DSV41TP_INDEX_LONG` is `1` unless set; `0` sends an index layer of all users back to user by user as soon as one of them has more than 16,384 keys in it:
5 of the 8 index layers from a chat of 16,384 tokens on, all 8 from 32,768. The words are the same. Both Macs need the same value, and any other refuses
the load. It has no effect with `DSV41TP_INDEX=0`, and a chat of over about a million keys sends the layer back in any case.

`DSV41TP_INDEX_SHARED` is `1` unless set; with `0` both Macs score every key of every chat, as before 0.6.19. A layer is dealt out only where that spares
each Mac at least 700,000 scores, rows times keys, because the picks then cross the link once a layer. Rounds of few users or short chats stay as they
were. The words are the same. Both Macs need the same value, and any other refuses the load. It has no effect with `DSV41TP_INDEX=0`.

Two M5 Ultra with 80 GPU cores each, 29 December, 28 users with chats of 12,000 to 80,000 tokens, temperature 1.0, drafts on, in one load of a trial build,
not in this version, each form switched every 10 rounds. Without them a round of 97 rows took 117.1 ms:

| Setting | Saved a round (95 % range) |
|---|---|
| `DSV41TP_INDEX_LONG` | 2.80 ms (1.85 to 3.79) |
| `DSV41TP_TABLES` | 1.68 ms (0.70 to 2.84) |
| Both, with two more forms that are not in this version | 3.17 ms (1.94 to 4.20) |
| None, for the noise | -0.03 ms (-1.03 to 1.02) |

8 users showed no loss with all of them on (-0.45 ms saved of 59.6, -1.20 to 0.36), and one user's rounds of equal rows differed by 0.1 %.

`DSV41TP_TABLES` is `1` unless set; `0` leaves MLX's own limit of a command buffer alone. MLX ends a buffer once its launches bind more than 50 x 2^20
numbers, which one attention launch over eight chats of 13,000 tokens does, so nearly every such launch was submitted by itself. A round of several users
raises the limit to 512 and puts it back. The words are the same. Both Macs need the same value, and any other refuses the load.

`DSV41TP_ROW_STEPS` defaults to `1`. It applies from 13 writers, or from 17 with bit 8 of `DSV41TP_ROUND_FORMS` clear.
Set it to `0` to restore the draft widths of 0.6.16 at every group size. Both Macs need the same value. Other values refuse the load.

Two M5 Ultra with 80 GPU cores each, 29 December, 28 users, temperature 1.0, drafts on, in one load of a trial build, not in this version, switched every
10 rounds:

| Chats | Tokens a second (95 % range) | A round | Rounds |
|---|---|---|---|
| 12,000 to 80,000 tokens | +3.74 % (+0.16 to +7.75) | 8.5 ms shorter | 637 |
| Short | +3.89 % (+2.96 to +4.73) | 7.7 ms shorter | 924 |

Both Macs start with the widths of 0.6.16 and learn from rank zero's times. The fastest of the first eight timed rounds sets the initial cost.
Widths stay unchanged until the measured costs distinguish the choices reliably. In the three loads above this took 18, 110 and 124 rounds.

`DSV41TP_DRAWN` defaults to `1`. Set it to `0` on both Macs to restore greedy proposals. A mismatch or any other value refuses the load.
The stages sample drafts for a single request or a group at positive temperature without a filter. In a group the request must share
the first request's suppress mask. Copies, greedy and filtered requests and other masks keep their previous rule. The server still settles split verifies.
With `DSV41TP_GAP` on and a full window, one request using top-p, top-k or min-p can start its next greedy drafts before
the host reads the result. If the host has to draw the next word, both Macs discard those drafts. Nothing starts
early behind a copy. A missing proposal uses the greedy picks for this round and prepares sampled drafts for the next.

The greedy chain sets the widths. A second chain uses its own previous token and samples at the request's temperature.
Each Mac keeps scores within ln(50) of its own best and removes stop ids. The two halves together define the proposal distribution `q`.
The model's masked distribution `p` gives forbidden words zero chance of acceptance. A proposal stays with probability `min(1, p/q)`.
The first refusal draws a replacement from the positive part of `p - q`. If every proposal stays, the bonus comes from `p`.
For one continuing request the GPUs exchange a replacement even when they end up using the bonus. The host handles groups
and rounds that cannot start early, including cuts at a limit or a stop word. It asks for replacements only on a refusal.
For one request, both paths use the same probabilities from the model.
At load each Mac runs the fused chain and checks both acceptance and replacement without using the link. If either check fails
on either Mac, both use the previous graph. With one request in a draft pass the scoring kernel multiplies the Markov head
directly. From two requests on, one MLX product per position serves all greedy and sampled histories. The count includes
greedy requests in that pass. The confidence calculation uses only greedy histories.
The output still follows `p`. The fused kernels add weights in a different order, so rounding can change a seeded reply in a group of any size.
During verification of sampled proposals the whole group skips `DSV41TP_EXPERT_VOTE`, so later drafts cannot change earlier probabilities.

On two M5 Ultra Macs with 28 writers, temperature 1 and thinking on, the trial gained **7.0% tokens per second**
(95% range +3.5% to +10.7%, 201 blocks of ten rounds in one load, 29 December). New code gained 8.7% and prose 3.4%
(−0.2% to +7.7% for prose). With `MLX_SERVE_DIAG=round-gaps`, compare total tokens per total time and check
`drawn_offered`, `drawn_kept`, `drawn_refused`, `drawn_missed` and `old_why` for fallback counts. `reused` counts slots that used drafts
prepared earlier. `early=1` means the GPUs started the next drafts before the host read this round.

`DSV41TP_RIDE_ROUNDS` defaults to `1`. When the server offers a round through `ModelTable.forward_company`, the last chunk of a text prompt
can share expert launches with the writers. This takes at least 8 writers and 256 rows in that chunk. Each keeps its own attention,
index and sums between the Macs. Rounding can change the words. Set `0` to run the two separately, as on a server without this
callback. Build both plugins with the same server kit. The Macs must agree on hook support and on `0` or `1` for the model to load.
Hosted rounds report `hosted=1` and the usual counts under `round-gaps`. Their prompt and writer work overlaps, so the line
omits the timings of individual phases and table reads.

`DSV41TP_LAST_ROWS` defaults to `0`. Set `1` on both Macs to run a short text suffix with the last eligible prompt chunk.
The saved prefix still ends before the suffix. The decoder replays the extra rows too. A hosted round can still join the
extended chunk under the usual rules. Its writers keep separate states. Ineligible prompts use the separate suffix step.
The larger launches can change rounding and words. Invalid settings or disagreement refuse the load.

`DSV41TP_RIDE_HALF` defaults to `0`. Set it to `1` on both Macs to let a round already riding a short split prompt
join the second half's expert call. The extra rows must fit the original chunk and the expert group limit.
Each side still sums its own rows. The first use logs `[dsv41-ride-half]`. Rounding can change the words.
Both Macs must agree on `0` or `1` at load.

`DSV41TP_PROMPT_END_KERNELS` is `1` unless set; `0` turns off what a prompt's pieces of 17 to 192 rows do: their experts run on the launches of many users'
steps, which read each expert once for all its rows. These pieces are a longer prompt's last 128 rows in layers 20 to 39 and a short prompt in all layers.
The sums run in another order and round less often, so words can change. Both Macs need the same value, and any other refuses the load.

Two M5 Ultra with 80 GPU cores each, 29 December, 119 prompts, each read with it and without, in one load of a trial build, not in this version. The whole
request for one token, middle value, and what it saves with the 95 % range:

| New tokens | Without | With | Saved |
|---|---|---|---|
| 100 | 146.4 ms | 122.4 ms | 23.8 (22.7 to 25.4) |
| 141 | 170.4 ms | 144.2 ms | 25.5 (24.7 to 28.0) |
| 500 | 218.6 ms | 207.0 ms | 11.6 (11.1 to 12.2) |
| 2,000 | 407.2 ms | 395.0 ms | 11.9 (10.6 to 12.5) |
| 6,000 | 844.1 ms | 833.9 ms | 14.4 (5.6 to 18.1) |

The first token was the same in 97 of 102 prompts. In the other five the first choice led the second by 0 to 0.625 in the logarithm of its probability.

`DSV41TP_HELD_ROWS` is `1` unless set; `0` reads the rows of the first Engram table one by one again when a prompt starts behind kept rows. It acts only
while the table lies in memory: 64 rows are sampled before each read, and with more than 3 missing the prompt reads as before.

`DSV41TP_PROMPT_SEG` is `1` unless set; `0` gives a prompt's experts of 1,280 to 6,143 rows a call the schedule of 0.6.17 again. Calls of up to 2,048 rows
also read the packed weights of the next 128 inputs before the matrix calls of these. One M5 Ultra with 80 GPU cores, 29 December, one layer's experts
alone with weights that were not in the cache, against the schedule of 0.6.17, five turns, for picks spread evenly over the experts and for uneven ones:

| Rows a call | The schedule alone | With the weights read ahead |
|---|---|---|
| 1,024 | +2.4 / +0.4 % | not timed |
| 1,280 | -4.1 / -2.5 % | **-8.5 / -4.3 %** |
| 1,536 | -7.8 / -4.9 % | **-14.2 / -6.3 %** |
| 2,048 | -11.5 / -8.1 % | **-17.3 / -9.2 %** |
| 3,072 | **uneven -9.6 %** | uneven -5.0 % |
| 4,096 | **uneven -7.1 %** | uneven -3.6 % |

The bold form is the one that runs, the schedule alone also from 2,049 to 3,071 rows. Below 1,280 rows the old one stays. Every result was equal to the
last bit. The pair's two tables further down were measured with the schedule alone, from 1,024 rows on.

`DSV41TP_PROMPT_FORMS` is `1` unless set; `0` runs every prompt pass in its plain form. The forms are lines of one table, by the rows of the pass, in
`src/deepseek_v41/prompt/forms.zig`: whether the pass is cut in two halves, whether the Macs share its rows, and how its sums cross between the Macs. A form has a
line only where it was surely faster at two neighbouring sizes. In a test on a small pack the cut and the exchange changed no bit of the logits or the kept
state at 1,024, 2,048 and 4,096 rows, and on the pair every first token was the same (144 of 144). Where the rows do not end on a block of 256, the halves
hold other rows than the whole pass and round otherwise (seen at 2,497 rows). Sharing the rows of a pass that ran whole before rounds otherwise, too. A test
compares both with a whole pass on five random texts per size, using two ordinary passes to measure rounding. It covers shared
passes from 460 to 3,501 rows and cuts from 2,305 to 4,189, including the short final spans below.

`DSV41TP_SHORT_SPAN` defaults to `0`. Set `1` on both Macs to keep the selected form for BF16 passes of 2,305 to 6,416 rows
that end 1 to 16 rows past a multiple of 256. With prompt forms on, the Macs share rows up to 3,839 and use overlapping
halves from 3,840. The last attention span keeps its real size. The exchange keeps its usual padding. These forms can change
rounding and words. With prompt forms off this has no effect. Invalid values or disagreement refuse the load.

`DSV41TP_WHOLE_TAIL` is `1` unless set; `0` gives a prompt's last 512 to 1,706 rows behind a multiple of 8,192 a pass of their own, as up to 0.6.17. That
cut came from a server whose prompts ran in chunks of 8,192 rows: MLX multiplies so few rows by the router's weights in another order of additions, and
the longer passes copied it to give the same words. It was never made for speed. A new prompt's first pass keeps the cut where it would be longer than
32,768 rows with the tail. What the rows round to, against float64: the router's sums are 5.6e-7 off in a longer pass and 1.9 to 3.1e-7 in one of their
own (calculated), where the rounding of a row's own numbers before the router moves them by 4.6e-4 to 1.7e-3. The longer pass is the one that the prompts
of all other chats ran already.

Both Macs need the same values, and any other refuses the load. The first two change no word.

Two M5 Ultra with 80 GPU cores each, 29 December, new texts behind a kept chat of 30,000 tokens, each read once with every setting, in one load of a trial
build, not in this version. Time to the first token, and what each saves by itself, with half of the 95 % range:

| New tokens | 0.6.17 | Held rows | Experts |
|---|---|---|---|
| 1,100 | 309.6 ms | 19.3 ± 1.2 | 4.0 ± 1.2 |
| 2,000 | 437.0 ms | 34.3 ± 3.3 | 12.7 ± 3.3 |
| 3,000 | 569.2 ms | 46.0 ± 2.3 | 14.9 ± 2.3 |
| 4,200 | 786.2 ms | 43.8 ± 4.8 | 20.9 ± 4.8 |
| 6,200 | 982.0 ms | 104.6 ± 8.7 | does not act |
| 8,000 | 1,083.7 ms | 132.4 ± 10.9 | 21.6 ± 10.9 |

The cut tail, another load of that trial build with the first two on: the same new tokens behind a chat of 33,200 tokens, where nothing is cut, and behind
one of 30,000, whose end falls into the range at 3,500 and 4,200 new tokens and not at 5,000:

| New tokens | Behind 33,200 | Behind 30,000 | Passes behind 30,000 |
|---|---|---|---|
| 3,500 | 558.2 ms | +82.6 ± 3.8 | 2,772 + 728 |
| 4,200 | 657.4 ms | +73.4 ± 2.4 | 2,772 + 1,428 |
| 5,000 | 723.6 ms | -4.9 ± 3.2 | 5,000 |

The forms by size, same load, ms to the first token against the plain form. From 3,840 rows on the table takes the bold one:

| New tokens | Plain | Cut in halves, each Mac sends only the rows the other owns | Whole, the same, and behind layer 19 only the rows still needed |
|---|---|---|---|
| 2,500 | 452.0 ms | -2.6 ± 1.7 | does not act |
| 3,000 | 509.4 ms | -23.6 ± 2.6 | does not act |
| 3,500 | 558.2 ms | -14.5 ± 3.8 | -35.9 ± 3.8 |
| 4,090 | 625.2 ms | **-50.6 ± 3.6** | -31.5 ± 3.6 |
| 4,200 | 657.4 ms | **-63.9 ± 2.0** | -46.0 ± 2.0 |
| 5,000 | 723.6 ms | **-75.6 ± 3.2** | -44.2 ± 3.2 |
| 5,600 | 785.0 ms | **-70.0 ± 7.0** | -46.1 ± 7.0 |
| 6,200 | 876.5 ms | **-111.6 ± 10.3** | -53.0 ± 10.3 |

From 6,417 rows on a pass has halves of its own and no line. There the second column's exchange alone gave -4.2 ± 1.9 ms at 7,000 new tokens and -3.3 ± 1.8 at
8,000, and +14.0 ± 10.9 at 8,000 in another load.

Rows shared, another load of a trial build on the same day, with the held rows and the schedule alone. Behind a kept chat of 33,200 tokens, 6 to 8 texts a size,
each read once in every form, ms to the first token with half of the 95 % range. The table takes the bold ones:

| New tokens | Plain | Rows shared, on Mac 1 + Mac 2 | Cut in halves |
|---|---|---|---|
| 300 | 208.0 ms | +21.4 ± 0.6 (256 + 44) | |
| 500 | 203.7 ms | -0.5 ± 0.5 (256 + 244) | |
| 750 | 237.4 ms | +5.8 ± 0.7 (512 + 238) | |
| 1,000 | 274.2 ms | **-8.8 ± 0.6** (512 + 488) | |
| 1,300 | 310.8 ms | **-7.8 ± 0.9** (768 + 532) | |
| 1,600 | 343.9 ms | **-6.2 ± 0.9** (1,024 + 576) | |
| 2,000 | 390.9 ms | **-24.7 ± 0.8** (1,024 + 976) | |
| 2,500 | 449.9 ms | **-37.2 ± 1.1** (1,280 + 1,220) | -0.5 ± 1.1 |
| 3,000 | 507.4 ms | **-40.0 ± 1.0** (1,536 + 1,464) | -23.8 ± 1.0 |
| 3,500 | 557.2 ms | **-41.4 ± 1.3** (1,792 + 1,708) | -14.8 ± 1.3 |

A Mac takes whole blocks of 256 rows, so at 1,041 rows one has 768 and the other 273. From 1,025 to 1,115 rows a pass therefore runs whole: shared it would
take up to 3 ms longer (calculated from the sizes measured). A pass with 1 to 16 rows past a multiple of 256 also runs whole, as before.

In the log of real agents' prompts of that day the cut ones with 1,800 to 32,768 new tokens took 50 ms longer than others of their length (95 % range 42 to
58, 225 of 1,770 prompts).

## Changes from 0.5.1 to 0.6.0

Against 0.5.1 without any setting, each of these can change the tokens of a reply:

- A dense vocabulary head is always converted to 8 bit. 0.5.1 kept it as the pack stores it.
- A longer prompt continues from a shorter saved one. 0.5.1 read it cold.
- What `DSV41TP_SPEED=all` turned on is always on, so rounds of many requests round as they did under it.

`DSV41TP_EXPERT_VOTE`, `DSV41TP_START`, `DSV41TP_SAMPLED`, `DSV41TP_ROWS`, `DSV41TP_GAP`,
`DSV41TP_TOGETHER`, `DSV41TP_INDEX`, `DSV41TP_INDEX_LONG`, `DSV41TP_INDEX_SHARED`, `DSV41TP_TABLES`, `DSV41TP_ROWS_ONCE`, `DSV41TP_ROW_STEPS`, `DSV41TP_DRAWN`,
`DSV41TP_RIDE_ROUNDS`, `DSV41TP_RIDE_HALF`, `DSV41TP_LAST_ROWS`, `DSV41TP_SHORT_SPAN`, `DSV41TP_PROMPT_END_KERNELS`, `DSV41TP_HELD_ROWS`,
`DSV41TP_PROMPT_SEG`, `DSV41TP_PROMPT_FORMS`, `DSV41TP_WHOLE_TAIL` and `DSV41TP_ROUND_FORMS` are the release settings.
This measurement branch also accepts `MLXTP_TRIAL` as described below.

### Read trial on two Macs

Only on this branch, set `MLXTP_TRIAL=1` on both Macs before loading to let requests
change the settings. Keep it unset on servers that accept untrusted requests.
Add `round-gaps` to `MLX_SERVE_DIAG` for the writer timings.

Send a fresh prompt beginning with `[id, 90817, 7321, rounds, fifth, n, mask_0, ..., mask_(n-1)]`.
The first ID and any trailing IDs are ordinary tokens. Supply 1 to 512 masks, each with
bit 0 set. `Form` in `src/deepseek_v41/trial.zig` names the bits. Bit 15 is a dummy.
These masks leave the nine release round forms alone. Both ranks check the mask before
choosing the prompt's cuts. The prompt log gives new and retained rows, requested mask
and the bits used (`took`). Only actual conversions count for `pool_pages`. A buffer
padded earlier may still have spare capacity after the bit is cleared.

With zero rounds, `fifth` limits the length of a prefix handed to the cache. Each following
multi-token prompt, including a suffix behind a restored prefix, takes the next mask in
a cycle starting at mask 0. With positive rounds, `fifth` salts the prefix keys. Every
block of that many standalone multi-request draft rounds takes one mask. Over 1,000
(1010: blocks of 10) the rounds of one writer count, too. Reads use
the preceding round's mask, initially mask 0. A round hosted by a prompt shares its mask.

## How it is split

A layer makes two sums between the Macs, one after its attention and one after its experts. An Engram layer adds a
gather of the table rows the other Mac holds, and the end of a step gathers each rank's half of the vocabulary scores.
A greedy round gathers each row's best score and token instead, and a sampled one a few drawn tokens and their masses.
A step over many requests makes the same exchanges as a step of one, with a row for each request.

A round verifies up to 384 rows, or 256 where the server draws the tokens. Past 128 a greedy one takes only drafts likely
enough to pay for their row. When its drafts do not fit, the ones most likely to hold stay. Both Macs decide this from the same gathered numbers, and keep the same tokens.

The same batch gives the same bits again. Another batch shape rounds differently, so a request's tokens can differ
between a run alone and a run in company.

## Build and test

```sh
zig build test                       # the claim and the round rules, without MLX
zig build gpu-test -Dmlx-lib=<dir>   # every test; <dir> is lib/mlx/lib of the mlx-serve checkout
zig build fixture -- <new folder>    # a tiny marked pack, to try a real pair with
```

`gpu-test` also runs on a machine without a GPU, on MLX's CPU backend. The tests of the Metal kernels and of a whole
pair need an M5 or later and skip elsewhere. Add `-Dtest-filter='dsv41_tp drawn'` to run the two-rank sampling tests,
including the masked server entry and the distribution of the first token and the second given the first. One test counts words in 1,500
group rounds. Another plays 1,536 rounds twice, with and without the server's mask, and checks that host and GPU settlement agree on every word.

## Layout

| Path | What it is |
|---|---|
| `plugin.zig`, `config.zig` | The plugin's table, the claim, the refusals, the load check of the two ranks, the rounds |
| `src/deepseek_v41/deepseek_v41.zig` | The model |
| `src/deepseek_v41/batch.zig`, `src/deepseek_v41/decode/` | Steps and rounds over several requests, and their kernels |
| `src/deepseek_v41/prompt/` | How a prompt is cut into chunks, and the kernels of a chunk |
| `src/deepseek_v41/dspark.zig`, `round.zig`, `sampled.zig`, `drawn.zig`, `draw_fused.zig` | The drafter, what a round verifies and keeps, sampled draws |
| `src/deepseek_v41/engram.zig`, `engram_parts.zig`, `src/engram_table.zig` | The Engram tables, the exchange of their rows, and the projection in halves |
| `src/deepseek_v41/start.zig`, `late_rows.zig` | What starts before the host has read a token, and the table rows of a token still being picked |
| `src/deepseek_v41/prefix.zig`, `media.zig`, `ablation.zig`, `expert_vote.zig` | Prompt cache, images, ablation, the setting |
| `src/pair_test.zig`, `batch_test.zig`, `draft_test.zig` | Both ranks in one process: logits, repeats, draft rounds |
| `src/lone_test.zig` | The kernels of a row alone against those that more rows take |
| `src/ahead_test.zig` | Steps whose first layers were begun ahead against steps that begin layer 0 alone |
| `src/together_test.zig`, `gap_test.zig` | Several users' plain steps, and one user's drafts begun early, against those that begin nothing |
| `src/rows_test.zig` | The launches of few rows against those of a row alone |

Most of `src/` started as a copy of mlx-serve's own DeepSeek-V4.1. A copied file names its source and commit in a
`copied_from` line, where `(trimmed)` means that code this plugin never runs was cut. See `NOTICE` for the license.
