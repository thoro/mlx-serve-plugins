# nemochonk_tp

NemoChonk Nano 95B-A7B and Flash 422B-A24B on two Macs, as an outside model plugin. Each Mac holds half of every head
group and expert and half of the output layer. Both run the same forward on the same ids and join their parts through
the collectives the host lends a `--dist tensor` load. The model code comes from mlx-serve (see `NOTICE`), with
draft rounds of its own.

The plugin claims a NemoChonk pack only when the pack folder holds `mlx-serve-nemochonk_tp.json` (an empty `{}` is
enough). Every other NemoChonk pack stays with the server's own plugin. A marked pack also loads on one Mac if it fits.

## What it serves

- Text, and images where the pack has the vision tower. Rank zero runs the tower and the host sends every rank the image
  rows of each prompt step.
- Live requests decode together, up to 16 in one step.
- Requests draft together with the pack's MTP head, sampled ones too. The trunk checks every draft, so a greedy reply is
  the reply plain steps give, up to the rounding of a shared step. The number of drafts follows the measured cost of a
  round and how often this request's drafts held. A request that starts with some 30 plain steps
  and no draft round costs the head nothing from then on; if it drafts later, the head starts empty.
- Copies the host finds in the prompt are checked in the same round as the drafts.
- Prompts run in passes of up to 4,096 rows. `--prefill-chunk` sets another width. A pass of 1,536 rows or more goes through in two halves,
  so that one half computes while the other's sums cross the link. A shorter one goes whole.
- The host's prompt cache. The head starts with an empty history after a restored prompt, so fewer of its drafts hold there.

Quantized (oQ) packs, pipeline mode, streamed experts and steering are not supported.

## Speed switches

Every speedup that keeps the weights' precision is on and has no switch. Two more trade quality for speed. They are off,
are set on the plugin's page in the app or in the environment, and must be the same on every Mac: the first request to a group that differs fails and says so.

| Variable | Effect |
|---|---|
| `NEMOCHONK_TP_FAST=1` | The dense weights in 8 bits, for generation and for prompts. Next tokens can change |
| `NEMOCHONK_TP_EXPERT_VOTE=3` | In a step of 9 to 32 rows each row keeps its 3 strongest experts and takes the others from experts the step already reads (1 to 9). `3,2` also keeps an expert only for more than 2 rows. A reply then depends on the requests it shares a step with |

One more speedup is the server's: with `MLX_SERVE_TP_STEP_OVERLAP=1` in the environment of the Mac that takes the requests, it
submits the next step without drafts while the last one still runs. The replies stay the same.

Some of the default speedups round in another order than the server's own plugin, so a greedy reply can differ from
it at a close call between two tokens.

## What it needs

- Macs with an M5 or later for full speed. Older Macs take slower kernels with the same results.
- Two Macs with the same chip, joined over Thunderbolt with RDMA. Groups of 4 or 8 load where the pack's head counts divide.
- The server and its plugin kit at the commit in `MLX_SERVE_REF`, and the same build of this plugin on every Mac. Do not load it into another
  server: under the same interface version it can number the plugin's abilities in another order and misread them without an error.

## Start

Put the same pack, under the same folder name and with its marker file, into `~/models` on both Macs. `IP` is the first Mac's address on the Thunderbolt link,
`rdma_en3` the port that `ibv_devinfo` shows. First Mac:

```sh
mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/PACK \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 200000 --max-concurrent 16 --prefill-decode-share 0
```

Second Mac, once the first one is listening:

```sh
mlx-serve worker --coordinator IP:7100 --device rdma_en3 --model-dir ~/models
```

`--prefill-decode-share 0` lets a prompt that arrives beside running answers go in passes of 2,048 tokens, 1,024 without it. With 4 users the median wait for the
first token was 9 to 10 % shorter, measured with 0.1.0 and Flash on two M5 Ultra, one wave each. The cost: the longest pause of a running answer was 0.83 s with the flag (0.2.0)
and 0.53 s without it (0.1.0). Leave the flag out if steady output matters more. One user alone sees no difference.

## Speed, 1 to 32 users

<!-- numbers-nemo -->

#### Decode, all users writing (tok/s, all users together)

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 94.1 | 144 | 232 | 332 | 479 | – |
| code_edit | 96.8 | 160 | 233 | 326 | 463 | – |
| prose | 85.1 | 138 | 219 | 315 | 496 | – |
| prose, no drafts | 61.0 | – | – | – | 427 | – |
| tokens a round: new / edit / prose | 2.3 / 2.5 / 2.1 | 2.3 / 2.6 / 2.1 | 2.3 / 2.5 / 2.1 | 2.4 / 2.5 / 2.1 | 1.7 / 1.8 / 1.7 | 1.7 / 1.8 / 1.7 |

Only the time in which every user writes: from the last user's first token to the first user's last one. No new prompt is read in it. Tokens a round: for each user, over the whole reply.

– at 32 users: the server serves 16 at once, so 32 never write together.

#### Whole wave, prompts included (tok/s, all users together)

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 94.1 | 141 | 214 | 304 | 401 | 405 |
| code_edit | 96.8 | 136 | 181 | 226 | 204 | 202 |
| prose | 85.1 | 136 | 209 | 291 | 414 | 413 |
| prose, no drafts | 61.0 | – | – | – | 374 | – |

From the first token of the first user to the last token of the last one, so the reading of the other users' prompts, one after the other, is in it (up to 25.6 s until the last first token, `code_edit` with 32 users and 1,263 tokens each).

#### One user (tok/s that each user sees, mean)

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 94.1 | 72.0 | 58.2 | 41.5 | 28.9 | 27.8 |
| code_edit | 96.8 | 77.2 | 53.1 | 34.9 | 19.5 | 16.5 |
| prose | 85.1 | 69.0 | 54.3 | 39.1 | 29.4 | 28.2 |
| prose, no drafts | 61.0 | – | – | – | 25.8 | – |

From a user's own first token to their last. Where others' prompts are read meanwhile, that time is in it.

- NemoChonk always thinks first; these replies are its thoughts, so `code_edit` has almost nothing to copy. The kinds are what was asked for: a new module, a file of about 1,272 tokens again with type hints, a story.
- Drafts copied from the prompt gave 2 % of the tokens of `code_edit`, 3 % with one user and 1 % with 16.
- Drafts on, greedy, thinking at its default, high, every user with a prompt of its own. Tokens a reply: 400 at 1, 2, 4, 8 users; 200 at 16, 32 users.
- 32 users: the server serves 16 at once. The other 16 waited until an answer had ended; the last first token came after up to 25.6 s.
- Middle of 2 waves, 3 with one user; the fastest wave of a point is up to 13 % above its slowest.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack NemoChonk-Flash-422B-A24B-Preview: experts in MXFP4, the dense weights run in 8 bits. One load of the model, 2026-12-26. Started with `NEMOCHONK_TP_FAST=1`, which is off by default and can change answers; `MLX_SERVE_TP_STEP_OVERLAP=1`, `--prefill-decode-share 0`.

`code_edit` once more with `reasoning_effort: "low"` and every reply to its end (6 of 22 stopped at 3,000 tokens):

- The thoughts: One user: 92 tok/s; 3,000 tokens a reply, 2.5 a round, 3 % copied. One user without drafts: 55 tok/s; 2,866 tokens a reply. 4 users: 227 tok/s together while all are at it, for 6.9 s, 54 a user; 978 tokens a reply, 2.3 a round, copies not told apart: 39 % of the whole replies. 16 users: 442 tok/s together while all are at it, for 7.4 s, 24 a user; 1,160 tokens a reply, 1.8 a round, copies not told apart: 13 % of the whole replies.
- The code: One user: 1 of 1 replies have none. One user without drafts: 54 tok/s; 134 tokens a reply. 4 users: never all at it together for a second, 124 a user; 1,221 tokens a reply, 4.8 a round, copies not told apart: 39 % of the whole replies. 16 users: 1 of 16 replies have none.

<!-- /numbers-nemo -->

<!-- long-nemo -->

### Long prompts

One user: a new prompt, then decode of 400 tokens behind it:

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Prompt | First token (s) | Server's own prompt time (s) | Prompt tok/s | Decode, prose, no drafts (tok/s) | Decode, prose with drafts (tok/s) | Decode, new code with drafts (tok/s) |
|---|---|---|---|---|---|---|
| 500 | 0.320 | 0.291 | 1,420 | 60.8 | 89.3 | 88.1 |
| 8K | 2.53 | 2.50 | 3,219 | 52.8 | 73.7 | 87.4 |
| 32K | 9.15 | 9.10 | 3,578 | 50.0 | 72.1 | 87.6 |
| 64K | 18.2 | 18.1 | 3,594 | 47.7 | 62.8 | 78.8 |
| 128K | 41.0 | 40.9 | 3,202 | 43.5 | 61.1 | 73.0 |
| 256K | 109.5 | 109.2 | 2,394 | 37.1 | 54.5 | 67.3 |
| 512K | 264.7 | 264.3 | 1,980 | 29.0 | 44.4 | 55.9 |

One user: a turn in a running chat, 500 new tokens behind a chat that is kept:

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Kept chat | First token (s) | Server's own prompt time (s) | New tokens |
|---|---|---|---|
| 8K | 0.380 | 0.348 | 502 |
| 32K | 0.389 | 0.349 | 497 |
| 128K | 0.475 | 0.398 | 501 |
| 256K | 0.653 | 0.508 | 498 |
| 512K | 0.922 | 0.658 | 500 |

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Prompt | Peak memory, Mac 1 / Mac 2 (GB) | Lowest free memory, Mac 1 / Mac 2 |
|---|---|---|
| 500 | 148 / 148 | 38 % / 34 % |
| 8K | 153 / 154 | 35 % / 33 % |
| 32K | 158 / 160 | 33 % / 31 % |
| 64K | 167 / 167 | 30 % / 27 % |
| 128K | 174 / 174 | 27 % / 25 % |
| 256K | 185 / 186 | 24 % / 21 % |
| 512K | 194 / 194 | 20 % / 18 % |

The peak is that of the server's own memory from its start up to the end of that length, with the prompts it keeps. Free memory is the whole Mac's.

- K is 1,024 tokens. Sends: 5 at 500; two at 8K, 32K, 64K, 128K; one at 256K, 512K. The middle is shown, with two sends the mean. Answers behind 500 tokens: one send. Turns: three behind each chat, the middle is shown.
- The texts are Python sources, another one in every send. Nothing came from the prompt cache. First token: from sending the request to the first streamed token as the client sees it, on Mac 1 itself, so with chat template, tokenizer and cache look-up. Prompt tok/s is the prompt over that time. The server's own prompt time is from its log.
- The answers continue the same chat: the long text stays in the prompt cache, except at 500, where it was read again for some answers or turns. Greedy. NemoChonk always thinks first: what follows the prompt are its thoughts, for "prose" as for "new code".
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack NemoChonk-Flash-422B-A24B-Preview: experts in MXFP4, the dense weights run in 8 bits. One load of the model, 2026-12-26, context 528,384. Started with `NEMOCHONK_TP_FAST=1`, which is off by default and can change answers; `MLX_SERVE_TP_STEP_OVERLAP=1`, `--prefill-chunk 4096`, `--prefill-decode-share 0`, `--prefix-cache-mem 24GB`.

<!-- /long-nemo -->

## 0.2.1

The code of 0.2.0 with one change, built for the server [`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227). Use it only with that server.

It keeps 8 GB of freed buffers for the next step, where that server gives a pair up to 16. `MLX_SERVE_CACHE_LIMIT` in the environment of both Macs sets another limit.

## Changes in 0.2.0, since 0.1.0

- A prompt pass of fewer than 1,536 rows is no longer halved. Each half read nearly every expert's weights again.
- A pass with an odd number of rows keeps the faster attention kernel. Before, all its rows ran on the older one, about 0.09 ms a row more
  on two M5 Ultra.

## Build and test

```sh
# Start at this repo's root. Set host to the mlx-serve checkout at MLX_SERVE_REF with MLX staged.
host=/path/to/mlx-serve
(cd "$host" && zig build kit -Doptimize=ReleaseFast)
mkdir -p .kit
ln -sfn "$host"/zig-out/kit/mlx-serve-plugin-kit-*/ .kit/kit

cd plugins/nemochonk_tp
zig build test
zig build gpu-test -Dmlx-lib="$host/lib/mlx/lib"
zig build -Doptimize=ReleaseFast
mlx-serve plugin check zig-out/lib/libnemochonk_tp.dylib
mlx-serve plugin install zig-out/lib/libnemochonk_tp.dylib
```

`gpu-test` runs every test: loader, refusals, two ranks in one process, draft rounds against plain steps, and each kernel
against a float64 reference. The kernel tests need a Mac's GPU and skip elsewhere. The reference comparisons with the
PyTorch model skip without their fixture files.

Install on every Mac, set `"enabled": true` for `nemochonk_tp` in `~/.mlx-serve/plugins.json`, and put
`mlx-serve-nemochonk_tp.json` into the pack folder there.
