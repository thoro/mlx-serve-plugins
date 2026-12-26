# hy41_tp

Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`) for [mlx-serve](https://github.com/ddalcu/mlx-serve), split by tensor over
two Macs (`--dist tensor`). Text only. The release's own drafter, DFly2.1, is on by default.

## What fits what

| This plugin | Server |
|---|---|
| `hy41_tp` 0.3.0, in [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227) | [`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227), commit `3f07e3416` |
| `hy41_tp` 0.2.0, in [`pair-20261226`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261226) | [`mac-20261226`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261226), commit `59d543af5` |
| `hy41_tp-0.1.0` | [`mac-20261225`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261225), commit `d264eceb8` |

- **Use only these pairs.** Servers number the plugin's abilities in another order under the same interface version, so a wrong pairing loads
  without an error and is misread. That goes for every pair plugin in `~/.mlx-serve/plugins`, not only for this one.

## What it needs

- Two Macs joined over Thunderbolt 5 with RDMA, which needs macOS 26.2 or later. It ran on two M5 Ultra with 256 GB each. No other Mac was tried.
- Memory: a rank holds 80 GB of weights. Where every expert is stored with 4 bits it holds the experts a second time, laid out for the matrix unit:
  41.8 GB more, 121.7 GB together. It does so only where two contexts of 1,048,576 tokens and 20 GB of kept prompts still fit; the load says which in one line.
- Peak with the second copy (0.3.0), context 1,048,576: two conversations of 998,368 tokens each, answered at the same time, took 190.6 GB on the first Mac
  and 173.6 GB on the second. The least free memory was 26 % and 22 %, nothing was swapped out and no request was refused.
  That run used the server of `mac-20261226`, which keeps up to 8 GB of freed buffers; `mac-20261227` keeps up to 16 GB.
<!-- memory -->
- With hy41_tp 0.3.0 on mac-20261227 and its limit of 16 GB, two conversations of 998,368 tokens at the same time peaked at 190.6 GB and 173.6 GB. The least free memory was 23 % and 21 %, and nothing was swapped out.
<!-- /memory -->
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
`shasum -a 256 -c SHA256SUMS` in that folder checks the copy. Do not edit `config.json`: the server pairs only Macs whose copies are the same.

## Install and start

On both Macs, with the server of `mac-20261227`:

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

For long prompts `--prefill-chunk 8192` is an option, with a context (`--ctx-size`) of up to 256K tokens. A prompt then goes in passes of 8,192 tokens, 4,096 without it. The first
token came 3 % sooner at 32K tokens, 5 % at 128K and 3 % at 256K, and at 8K at the same time. It takes more memory and was not tested with two conversations of 1M tokens.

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

## Speed, 1 to 32 users

<!-- numbers-hy41 -->

#### Decode, all users writing (tok/s, all users together)

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 | 243 | 353 | 534 | 782 | 1,185 |
| code_edit | 360 | 552 | 776 | 1,183 | 1,641† | 1,560† |
| prose | 78.0 | 137 | 224 | 305 | 496 | 744 |
| prose, no drafts | 76.3 | – | – | – | 490 | – |
| tokens a round: new / edit / prose | 4.5 / 10.8 / 1.3 | 3.7 / 11.2 / 1.0 | 3.6 / 11.0 / 1.0 | 3.7 / 11.6 / 1.0 | 3.9 / 10.7 / 1.0 | 3.4 / 7.0 / 1.0 |

Only the time in which every user writes: from the last user's first token to the first user's last one. No new prompt is read in it. Tokens a round: for each user, over the whole reply.

† 16 users: 2 waves, all writing for 8.0 s or more and 32 users: 2 waves, all writing for 11.7 s or more. A run of its own with 1,200 tokens a reply, same prompts, same build.

#### Whole wave, prompts included (tok/s, all users together)

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 | 228 | 307 | 465 | 642 | 921 |
| code_edit | 360 | 431 | 510 | 596 | 688 | 699 |
| prose | 78.0 | 135 | 215 | 291 | 459 | 662 |
| prose, no drafts | 76.3 | – | – | – | 454 | – |

From the first token of the first user to the last token of the last one, so the reading of the other users' prompts, one after the other, is in it (up to 12.9 s until the last first token, `code_edit` with 32 users and 1,305 tokens each).

#### One user (tok/s that each user sees, mean)

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 173 | 122 | 92.1 | 67.3 | 49.2 | 35.4 |
| code_edit | 360 | 256 | 162 | 111 | 73.6 | 42.9 |
| prose | 78.0 | 68.2 | 55.3 | 37.6 | 30.1 | 22.3 |
| prose, no drafts | 76.3 | – | – | – | 29.7 | – |

From a user's own first token to their last. Where others' prompts are read meanwhile, that time is in it.

- `code_new` writes a new module. `code_edit` writes a file of about 1,312 tokens again with type hints, so most of the reply stands in the prompt. `prose` writes a story.
- Drafts copied from the prompt gave 70 % of the tokens of `code_edit`, 70 % with one user and 74 % with 16.
- Drafts on, greedy, thinking off, every user with a prompt of its own. Tokens a reply: 400; more where † stands.
- 32 users ran as one group, no request waited for a place. Prompts are read in turn: the last first token came after up to 12.9 s.
- Middle of 2 waves, 3 with one user; the fastest wave of a point is up to 40 % above its slowest.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack made with the plugin's script: experts in 4 bits, the other matrices in 8. One load of the model, 2026-12-26. Started with `MLX_METAL_FAST_SYNCH=1`, `--prefill-decode-share 0`.

<!-- /numbers-hy41 -->

<!-- long-hy41 -->

### Long prompts

One user: a new prompt, then decode of 400 tokens behind it:

| Prompt | First token (s) | Server's own prompt time (s) | Prompt tok/s | Decode, prose, no drafts (tok/s) | Decode, prose with drafts (tok/s) | Decode, new code with drafts (tok/s) |
|---|---|---|---|---|---|---|
| 500 | 0.173 | 0.172 | 2,630 | 76.0 | 75.8 | 132 |
| 8K | 1.54 | 1.54 | 5,285 | 74.6 | 77.6 | 132 |
| 32K | 5.98 | 5.97 | 5,469 | 72.7 | 76.0 | 160 |
| 64K | 12.2 | 12.1 | 5,381 | 72.2 | 76.7 | 153 |
| 128K | 25.6 | 25.6 | 5,121 | 71.7 | 77.6 | 147 |
| 256K | 57.5 | 57.4 | 4,559 | 71.2 | 74.1 | 147 |
| 512K | 146.0 | 145.9 | 3,590 | 67.9 | 76.7 | 140 |

One user: a turn in a running chat, 500 new tokens behind a chat that is kept:

| Kept chat | First token (s) | Server's own prompt time (s) | New tokens |
|---|---|---|---|
| 8K | 0.176 | 0.174 | 480 |
| 32K | 0.187 | 0.182 | 480 |
| 128K | 0.254 | 0.240 | 480 |
| 256K | 0.343 | 0.316 | 478 |
| 512K | 0.523 | 0.473 | 482 |

| Prompt | Peak memory, Mac 1 / Mac 2 (GB) | Lowest free memory, Mac 1 / Mac 2 |
|---|---|---|
| 500 | 128 / 128 | 47 % / 42 % |
| 8K | 128 / 129 | 45 % / 38 % |
| 32K | 135 / 136 | 42 % / 36 % |
| 64K | 146 / 145 | 37 % / 32 % |
| 128K | 148 / 148 | 33 % / 31 % |
| 256K | 152 / 152 | 31 % / 30 % |
| 512K | 161 / 161 | 30 % / 26 % |

The peak is that of the server's own memory from its start up to the end of that length, with the prompts it keeps. Free memory is the whole Mac's.

- K is 1,024 tokens. Sends: 5 at 500; two at 8K, 32K, 64K, 128K, 256K; one at 512K. The middle is shown, with two sends the mean. Answers behind 500 tokens: one send. Turns: three behind each chat, the middle is shown.
- The texts are Python sources, another one in every send. Nothing of the text came from the prompt cache, only the chat template's first tokens, at most 19. First token: from sending the request to the first streamed token as the client sees it, on Mac 1 itself, so with chat template, tokenizer and cache look-up. Prompt tok/s is the prompt over that time. The server's own prompt time is from its log.
- The answers continue the same chat: the long text stays in the prompt cache. New code and stories are not in the prompt. Greedy, thinking off.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; pack made with the plugin's script: experts in 4 bits, the other matrices in 8. One load of the model, 2026-12-26, context 1,048,576. Started with `MLX_METAL_FAST_SYNCH=1`, `--prefill-decode-share 0`, `--prefix-cache-mem 20GB`.

<!-- /long-hy41 -->

## Changes since 0.2.0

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
- The packs are rounded (table below), so replies are not those of the original weights word for word.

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

In a greedy draft round the two ranks exchange each row's likeliest token and its score. A plain step and a sampled round exchange all
logits of their rows, 242 KB a row from each rank: the server picks the token there and does not say how.

## How the pack stores its tensors

`config.json`, the tokenizer files and the tensor names are the release's. Three things differ in how tensors are stored:

| Tensors | Stored as |
|---|---|
| Matrices of attention, the dense layer, the shared expert, the latent projections, Engram's key and value projections, the head | MLX affine, 8 bits, groups of 64 |
| Experts | MLX affine, 4, 5, 6 or 8 bits, groups of 64 |
| The drafter's matrices (`model.dfly_layers`) | the same, but `kv_b_proj` with 8 bits |
| Engram tables (`...multi_head_embedding.embedding`) | `.weight`: one FP8 (E4M3) byte a number. `.scales`: one BF16 number a row. The model rounds its table this way itself, so nothing is lost |

An affine matrix is three tensors: `.weight` (U32 codes), `.scales` and `.biases` (BF16), also for the experts, whose names in the
release have no `.weight`. The number of bits is read from the shapes. A matrix may also stay a float under the release's name.
Embedding, norms, router, hyper-connections, sinks and the indexer stay as released. A `quantization_config` is refused.

A pack can hold one rank's part (`mlx-serve`'s tensor cut metadata). `cutOf` and `partOf` in `config.zig` say what that is: half of the
heads, inner widths and vocabulary, half of the gate and half of the up rows of each expert, and of the Engram tables the rows of the
hash heads for two tokens (rank 0) or for three (rank 1). Both ranks hold the drafter whole, but for `logit_correction.out_proj`, whose
rows are the vocabulary.

## Files

| File | Holds |
|---|---|
| `config.zig` | claim, config, cache layout, the cut for two ranks |
| `plugin.zig` | the table the server calls |
| `src/trunk.zig` | the forward over all layers, load |
| `src/rows.zig` | whose token each row of a forward is, its place, its rotary angles |
| `src/weights.zig` | reads the pack, cut to one rank |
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
