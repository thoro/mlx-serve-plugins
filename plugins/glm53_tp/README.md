# glm53_tp

GLM-5.3-Flash's FP8 release on two Macs, as an outside model plugin. Each Mac holds half of every attention head, dense
layer, expert and vocabulary row. Both run the same forward on the same ids and join their parts through the
collectives the host lends a `--dist tensor` load: two sums a layer, and one gather for the logits.

The weights stay as released: E4M3 codes with one F32 scale per 128 x 128 block. Activations are scaled at run time, per
row and 128 columns. The plugin brings its own Metal kernels for that. On an M5 with macOS 27 or later a prompt's rows
read the codes directly on the matrix units, elsewhere through a GEMM that widens them. Up to 16 rows, a token or a
drafted block, run as a GEMV.

The plugin claims a `glm5_next` pack only when the pack holds the sidecar `mlx-serve-glm53_tp.json` (an empty `{}` is
enough). Every other pack stays with the server. A marked pack is refused by name:

- on one Mac, or on a group that is not two ranks;
- without a physical Apple GPU;
- with any other weight layout than `quant_method` fp8, `fmt` e4m3, `activation_scheme` dynamic and
  `weight_block_size` [128, 128].

**Served:** text, for several requests at once, with drafts and the prompt cache. **Not served:** images, streamed
experts, layer capture. The plugin has no settings of its own; for more than 16 users at once start rank 0 with
`--max-concurrent 32` (see 0.4.0 below).

## What it does

- **Prompts.** A prompt goes in passes of up to 8,192 rows, fewer with `--prefill-chunk` or where memory is short. A pass
  of 2,048 rows or more goes through every sublayer as two spans, so one span's kernels run while the other's sum is on
  the wire. A shorter one goes whole: two spans would read nearly every expert twice. The last pass takes a prompt's
  end along and files the state the next turn starts from on its way. The sums of a call with more than one row travel in BF16. Only a pass's last row gets logits.
- **Drafts.** Both ranks load the pack's draft layer (the one past the trunk). A round guesses up to three tokens with
  it, or takes the copy of the context the host found, up to 15 tokens, and reads them behind the committed token as
  one block. For a request alone, every row of the block gets the bits plain decode gives it, and so does its greedy
  reply. It reads as many guesses as are worth their rows: by how far each leads the next likeliest token, what such
  leads were worth in its rounds before, and what a round of each width costs on these Macs, timed at load. After a
  greedy round the first guess of the next one is made while the host settles this one. A sampled request gets the
  block's logits and the law its guesses were drawn from, and the host accepts.
- **Prompt cache.** A rank's state lives in the host's caches: a latent and an index row a token in the sparse
  attention layers, a recurrent state in the others. The host keeps both on each rank and restores them on the next
  turn. The draft layer's rows and the trunk's last output live there too, so a restored prompt drafts at once.
- **Several requests.** A token for each of up to 16 requests runs as the rows of one forward, with the launches and the
  sums of a drafted block. The attention and the recurrent state stay each request's own, and a request gets the bits it
  has alone. Up to 32 requests draft together: the draft layer guesses for all of them at once, and their blocks, each
  of its own length, run as one forward of up to 16 rows a request and 256 in all. Guesses and copies compete for the rows: the plugin adds those
  likeliest to stay, by what each request's rounds have kept, while they give more tokens a millisecond. Four requests
  or more draft only where that beats their plain round by 15 %, and otherwise try one guess each every 31 rounds. A
  round of up to 16 rows keeps every request's bits, and up to three requests never get a wider one. A wider round runs
  on a prompt's kernels and sums, which round differently: where two tokens are nearly equal, a reply can take the other
  one and go on from there. On 16 texts of 32 rows each, 13 of the 512 rows (2.5 %) had another first choice in such a
  round than alone, and 10 when they were read as a prompt. Over a whole reply that adds up: of 16 greedy replies of 300
  tokens, given at once, 12 code edits and no prose stayed the reply given alone.

## What it needs

- An mlx-serve whose tensor ranks run a plugin's own drafter (`Caps.tensor_drafts`), ask it what a rank holds
  (`DistHooks.rank_bytes`) and keep the prompts of models whose state is in the host's caches. mlx-serve main has none of
  the three yet, and the plugin does not compile against its kit. Build the server and the kit from one tree, at the commit in
  `MLX_SERVE_REF`. A server from before that commit's `folds_prompt_tail` for tensor groups does not save the prompts this version reads, and other
  servers can misread the plugin's abilities without an error.
- Two Macs with 256 GB, joined over Thunderbolt. A rank holds about 161 GB of weights.
  Use the same chip and the same macOS on both: where Metal allows fewer than 1,024 threads a group, `hc_pre` adds its parts
  in another order, so two unlike Macs can round the same row differently, and no error says so.

## Speed, 1 to 32 users

These tables were measured with 0.3.1 and 16 places. What 0.4.0 changes stands under [0.4.0](#040).

<!-- numbers-glm -->

#### Decode, all users writing (tok/s, all users together)

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 86.9 | 108 | 126 | 148 | 227 | – |
| code_edit | 122 | 160 | 185 | 301 | 291 | – |
| prose | 63.1 | 84.9 | 120 | 150 | 177 | – |
| prose, no drafts | 52.7 | – | – | – | 182 | – |
| tokens a round: new / edit / prose | 2.8 / 5.4 / 1.8 | 2.4 / 3.9 / 1.6 | 1.5 / 4.1 / 1.0 | 1.1 / 4.3 / 1.0 | 2.2 / 3.4 / 1.1 | 2.4 / 3.5 / 1.1 |

Only the time in which every user writes: from the last user's first token to the first user's last one. No new prompt is read in it. Tokens a round: for each user, over the whole reply.

– at 32 users: the server serves 16 at once, so 32 never write together.

#### Whole wave, prompts included (tok/s, all users together)

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 86.9 | 99.5 | 116 | 135 | 189 | 193 |
| code_edit | 122 | 103 | 118 | 149 | 159 | 171 |
| prose | 63.1 | 80.3 | 113 | 137 | 160 | 161 |
| prose, no drafts | 52.7 | – | – | – | 165 | – |

From the first token of the first user to the last token of the last one, so the reading of the other users' prompts, one after the other, is in it (up to 29.4 s until the last first token, `code_edit` with 32 users and 1,249 tokens each).

#### One user (tok/s that each user sees, mean)

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 86.9 | 54.7 | 32.2 | 18.2 | 13.9 | 13.6 |
| code_edit | 122 | 81.7 | 47.4 | 31.6 | 18.4 | 16.6 |
| prose | 63.1 | 44.2 | 29.5 | 18.3 | 10.8 | 10.6 |
| prose, no drafts | 52.7 | – | – | – | 11.0 | – |

From a user's own first token to their last. Where others' prompts are read meanwhile, that time is in it.

- `code_new` writes a new module. `code_edit` writes a file of about 1,258 tokens again with type hints, so most of the reply stands in the prompt. `prose` writes a story.
- Drafts copied from the prompt gave 51 % of the tokens of `code_edit`, 57 % with one user and 49 % with 16.
- Drafts on, greedy, thinking off, every user with a prompt of its own. Tokens a reply: 200.
- 32 users: the server serves 16 at once. The other 16 waited until an answer had ended; the last first token came after up to 29.4 s.
- Middle of 2 waves, 3 with one user; the fastest wave of a point is up to 26 % above its slowest.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; the FP8 release. One load of the model, 2026-12-26. Started with `MLX_METAL_FAST_SYNCH=1`, `--prefill-decode-share 0`.

<!-- /numbers-glm -->

<!-- long-glm -->

### Long prompts

One user: a new prompt, then decode of 400 tokens behind it:

| Prompt | First token (s) | Server's own prompt time (s) | Prompt tok/s | Decode, prose, no drafts (tok/s) | Decode, prose with drafts (tok/s) | Decode, new code with drafts (tok/s) |
|---|---|---|---|---|---|---|
| 500 | 0.276 | 0.275 | 1,684 | 52.6 | 65.3 | 84.7 |
| 8K | 1.81 | 1.81 | 4,509 | 49.8 | 59.8 | 81.9 |
| 32K | 7.34 | 7.33 | 4,459 | 49.0 | 59.4 | 85.8 |
| 64K | 15.0 | 15.0 | 4,373 | 48.1 | 59.2 | 85.6 |
| 128K | 31.1 | 31.1 | 4,214 | 46.3 | 60.2 | 81.9 |
| 256K | 67.4 | 67.4 | 3,887 | 43.1 | 53.9 | 77.5 |
| 512K | 156.6 | 156.5 | 3,348 | 38.4 | 51.3 | 66.5 |

One user: a turn in a running chat, 500 new tokens behind a chat that is kept:

| Kept chat | First token (s) | Server's own prompt time (s) | New tokens |
|---|---|---|---|
| 8K | 0.283 | 0.281 | 504 |
| 32K | 0.295 | 0.290 | 503 |
| 128K | 0.362 | 0.348 | 502 |
| 256K | 0.479 | 0.451 | 502 |
| 512K | 0.690 | 0.640 | 501 |

| Prompt | Peak memory, Mac 1 / Mac 2 (GB) | Lowest free memory, Mac 1 / Mac 2 |
|---|---|---|
| 500 | 167 / 169 | 31 % / 27 % |
| 8K | 171 / 171 | 29 % / 26 % |
| 32K | 178 / 176 | 25 % / 23 % |
| 64K | 190 / 189 | 22 % / 19 % |
| 128K | 194 / 193 | 19 % / 17 % |
| 256K | 198 / 197 | 18 % / 16 % |
| 512K | 203 / 202 | 17 % / 15 % |

The peak is that of the server's own memory from its start up to the end of that length, with the prompts it keeps. Free memory is the whole Mac's.

- K is 1,024 tokens. Sends: 5 at 500; two at 8K, 32K, 64K, 128K, 256K; one at 512K. The middle is shown, with two sends the mean. Answers behind 500 tokens: one send. Turns: three behind each chat, the middle is shown.
- The texts are Python sources, another one in every send. Nothing came from the prompt cache. First token: from sending the request to the first streamed token as the client sees it, on Mac 1 itself, so with chat template, tokenizer and cache look-up. Prompt tok/s is the prompt over that time. The server's own prompt time is from its log.
- The answers continue the same chat: the long text stays in the prompt cache, except at 500, where it was read again for some answers or turns. New code and stories are not in the prompt. Greedy, thinking off.
- Two Mac Studio M5 Ultra, 256 GB each, macOS 27.2.1, joined over Thunderbolt; the FP8 release. One load of the model, 2026-12-26, context 528,384. Started with `MLX_METAL_FAST_SYNCH=1`, `--prefill-chunk 16384`, `--prefill-decode-share 0`, `--prefix-cache-mem 24GB`.

<!-- /long-glm -->

## 0.4.0

**32 users at once.** Start rank 0 with `--max-concurrent 32`; Mac 2 needs no flag. With 16, as before, requests 17 to 32
wait until an answer has ended. More than 32 is not measured.

Whole waves, prompts included, 0.4.0 against 0.3.1:

| Users | Seconds a wave, 0.3.1 (two loads) | 0.4.0 | Gain |
|---|---|---|---|
| 8 | 18.9 / 19.4 | 17.9 | +6.9 % |
| 16 | 34.9 / 35.1 | 30.5 | +14.8 % |
| 32 | 65.2 / 66.0 | 46.5 | +41.1 % |

0.3.1 ran with 16 places, 0.4.0 with 32. Every user has a Python file of about 5,000 characters written again with one name
changed; 450 tokens a reply, greedy, thinking off, three waves of each width, one load, 27 December 2026. Both ran
on the server `mac-20261227`; on the server this version is built for, the gain is not measured yet.

**Memory.** With 32 places and a context of 200,000 the server's peak was 174.8 GB on Mac 1 and 174.7 GB on Mac 2, and at
least 27 % and 26 % of each Mac's 256 GB stayed free. That is with these prompts of 1,100 to 1,800 tokens and
`--prefix-cache-mem 10GB`. 32 long chats at once need more, and that is not measured.

**Words.** One user got the same reply as with 0.3.1 in 8 of 8 cases. With 8 to 32 users, 85 of 168 replies had the words
of one load of 0.3.1 and 82 those of another; those two loads agree with each other in 80.

- In a round of more than 64 rows, the projections that MLX multiplies are cut into pieces of 17 to 64 rows, so a row's part
  there does not depend on how many others are read with it.
- A round of more than 16 rows keeps one recurrent state a request and layer instead of one a row.

## 0.3.1

The code of 0.3.0 with one change, built for the server [`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227). Use it only with that server.

It keeps 8 GB of freed buffers for the next step, where that server gives a pair up to 16. `MLX_SERVE_CACHE_LIMIT` in the environment of both Macs sets another limit.

## Changes in 0.3.0, since 0.2.0

- Up to 16 requests draft together. Before, four or more wrote without drafts. In a round of more than 16 rows a greedy reply can part from the
  one the request gets alone, where two tokens are nearly equal; one to three requests keep it word for word.
- A prompt's last rows are read in the same pass as the rows before them, and a pass of fewer than 2,048 rows goes whole. Both make a
  conversation's next turn start sooner. They round differently, so a greedy reply can take the other of two nearly equal tokens here too.

## The pack

Either the whole release on both Macs (328 GB each, cut while it loads), or on each Mac the pack of its own rank
(166 GB) in the format of [#1793](https://github.com/ddalcu/mlx-serve/pull/1793). Every tensor keeps its name; a cut
one keeps the first half on rank 0:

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
# in an mlx-serve checkout with the hooks above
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
| `config.zig`, `plugin.zig` | The claim, the parse, the refusals, the calls of the host |
| `src/load.zig` | A rank's half of the pack, its experts stacked into banks |
| `src/trunk.zig` | Those weights bound into the kit's KDA-hybrid trunk (copied, trimmed). The kit's own loader can also stream experts, which a plugin cannot link in its tests |
| `src/rank.zig` | A rank's half of each sublayer, and the sums that join the halves |
| `src/drafts.zig` | A draft round: guess, read, keep, rewind |
| `src/budget.zig` | The rows of a group's round: which drafts it reads, and how many |
| `src/glm/` | The layer loop, hyper-connections, sparse attention, KDA layers, routing and draft layer of our `glm5_next` (copied, trimmed), with their kernels and contracts |
| `src/fp8/` | The FP8 kernels with their host reference and kernel contract (copied), and the two-rank split held to it |
| `src/fixture.zig`, `src/pair_test.zig` | A tiny FP8 pack, and both ranks over it in one process against the whole model |

A copied file says so in a `copied_from` line with its path and commit. `(trimmed)` there means code this plugin never
runs was cut from it. Most come from a branch that is not upstream: the FP8 GEMM and its reference at `467a3883e`, the pair's
kernels and schedule at `b41c29277`.
