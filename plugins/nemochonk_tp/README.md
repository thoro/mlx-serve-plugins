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

Some of the default speedups round in another order than the server's own plugin, so a greedy reply can differ from
it at a close call between two tokens.

## What it needs

- The library of [`pair-20261230c`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230c) belongs to the server [`mac-20261230c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230c), commit `4112908f5`. Use it only there.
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

While all users write, tok/s of all together, 0.2.1 → 0.2.3:

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 94.1 → 93.3 | 144 → 146 | 232 → 243 | 332 → 337 | 479 → 487 | – |
| code_edit | 96.8 → 92.6 | 160 → 149 | 233 → 230 | 326 → 324 | 463 → 478 | – |
| prose | 85.1 → 88.6 | 138 → 134 | 219 → 217 | 315 → 321 | 496 → 496 | – |
| prose, no drafts | 61.0 → 59.0 | – | – | – | 427 → 419 | – |

Whole waves, prompts included, tok/s of all together, 0.2.1 → 0.2.3:

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| code_new | 94.1 → 93.3 | 141 → 140 | 214 → 228 | 304 → 305 | 401 → 407 | 405 → 407 |
| code_edit | 96.8 → 92.6 | 136 → 134 | 181 → 179 | 226 → 225 | 204 → 205 | 202 → 204 |
| prose | 85.1 → 88.6 | 136 → 132 | 209 → 207 | 291 → 301 | 414 → 419 | 413 → 414 |
| prose, no drafts | 61.0 → 59.0 | – | – | – | 374 → 370 | – |

- Greedy, drafts on where nothing else is said. Tokens a reply: 400 at 1, 2, 4, 8 users; 200 at 16, 32 users.
- The fastest wave of a point lay up to 13 % (before) and 15 % (now) above its slowest. Read smaller differences as none.
- The server takes 16 at once; of 32 users 16 wait. Before, decode steps ran overlapped (`MLX_SERVE_TP_STEP_OVERLAP=1`), which this server no longer has. NemoChonk always thinks first; these replies are its thoughts, so `code_edit` has almost nothing to copy.
- Two users with `code_edit`: the table's point has two waves, of other prompts on each side. Over 20 equal waves the speed was the same, 149.9 → 150.0 tok/s, +0.1 % (95 % range -0.2 to +0.3).

<!-- /numbers-nemo -->

<!-- long-nemo -->

Seconds to the first token, one user, 0.2.1 → 0.2.3:

*With `NEMOCHONK_TP_FAST=1`, off by default; it can change answers.*

| | 500 | 8K | 32K | 128K |
|---|---|---|---|---|
| A new prompt of this length | 0.320 → 0.320 | 2.53 → 2.49 | 9.15 → 9.17 | 41.0 → 41.4 |
| 500 new tokens behind a kept chat of this length | – | 0.380 → 0.368 | 0.389 → 0.373 | 0.475 → 0.411 |

<!-- /long-nemo -->

Prompts of 256K and 512K tokens were last measured for [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227).

## 0.2.9

The same code as 0.2.8, built for the server [`mac-20261230c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230c). Use it only with that server.

## 0.2.8

The same code as 0.2.7, built for the server [`mac-20261230b`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230b). Use it only with that server.

## 0.2.7

The same code as 0.2.6, built for the server [`mac-20261230a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230a). Use it only with that server.

## 0.2.6

The same code as 0.2.5, built for the server [`mac-20261229d`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229d). Use it only with that server.

## 0.2.5

The same code as 0.2.4, built for the server [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c). Use it only with that server.

## 0.2.4

The model's code of 0.2.3, built for the server [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229). Use it only with that server. The tables above were measured with 0.2.3.

- The library names its version, and the two Macs compare it when the model loads. Before, two different versions of this plugin could pair without an error.

## Changes from 0.2.1 to 0.2.3

For the server [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228). Use it only with that server.

- Decode steps no longer overlap. The server has no such switch any more, so `MLX_SERVE_TP_STEP_OVERLAP` does nothing.
- With `--no-vision` the memory of the image tower is not counted.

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
