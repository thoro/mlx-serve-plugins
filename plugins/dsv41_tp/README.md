# dsv41_tp

DeepSeek-V4.1 on two Macs, as an outside model plugin for [mlx-serve](https://github.com/ddalcu/mlx-serve). Each Mac
holds half of every attention head, expert and Engram table. Both run the same forward on the same tokens and join
their halves through the server's `--dist tensor` route.

What changed in each version, with its measurements, is in [CHANGELOG.md](CHANGELOG.md).

## What it serves

- Text, for up to 32 requests in one round, or up to 192 with `DSV41TP_GROUP`.
- Images, where the pack has the vision tower.
- Drafts with the pack's DSpark stages, greedy or sampled. The model checks every draft. A request that sets both top-k and top-p lets the server draw its tokens.
- A prompt cache in memory.
- Layered ablation profiles whose one site is the attention output. Such a request drafts outside the groups, and its
  DSpark stages draft without the profile.

Every weight that chooses a token is read as the pack stores it: the experts (4 bits, MXFP4), the trunk (FP8) and the vocabulary
head (BF16). The drafter alone reads a rounded copy of the head. It only proposes tokens, and the whole model judges them.
Two settings give up exactness for speed, the expert vote and the 8-bit head. Both are off by default.

## What it needs

- **Two Macs** with an M5 or later, joined over Thunderbolt 5 with RDMA. Both need the same chip and number of GPU cores,
  because each runs parts of the model whole and the two results must be equal to the last bit. The numbers below are from
  two M5 Ultra with 256 GB each.
- **macOS** 26.2 or later for RDMA, and 27 or later on both or an older one on both. From macOS 27 on, wide rounds also run
  the attention output projections and the drafter's int8 copy of the vocabulary head on the matrix units.
- **Memory:** after loading, each Mac holds 167 GB. Contexts and the prompt cache come on top.
- **Disk:** the pack [DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless](https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless)
  has 512 GB of files. Each Mac needs it whole, or cut for its rank by `mlx-serve dist-cut`.
- **The server** this version was built for: see [which release fits which](../../README.md#which-release-fits-which).
  A server with another plugin interface can load the library without an error and misread it.

The entries of its plugin interface that count for a build of your own:

| In the server's plugin ABI | Without it |
|---|---|
| `Caps.tensor_batched`, `ModelTable.passes`, and prompt cache hooks that run on both ranks | Required |
| `Caps.tensor_media` | Text only |
| `Caps.tensor_drafts` | One token a step, no drafts |
| `ModelTable.forward_company` | Writers and prompts run separately |
| `Ablation.rows`, `Ablation.reads` and `Ablation.sites`, all three | No ablation |

## Install and start

On **both Macs**, with the server and the library of one pair of releases:

```sh
./mlx-serve plugin check libdsv41_tp.dylib
./mlx-serve plugin install libdsv41_tp.dylib
echo '{}' > ~/models/DeepSeek-V4.1/mlx-serve-dsv41_tp.json
```

- `~/models/DeepSeek-V4.1` stands for the folder of the pack. It needs the same name on both Macs. The plugin claims a
  `deepseek_v41` pack only by the file `mlx-serve-dsv41_tp.json` beside `config.json`. Every other pack stays with the server.
- Set `"enabled": true` in `~/.mlx-serve/plugins.json`. This one switch is for all outside plugins.
- RDMA has to be on (`rdma_ctl enable` in Recovery), and each Thunderbolt port needs an IPv4 address.
- Below, replace `IP` with the first Mac's address on that link and `rdma_en3` with the port that `ibv_devinfo` shows. Two
  cables are written `rdma_en3+rdma_en4`, in the same order on both Macs.

First Mac (rank 0, the one that answers requests):

```sh
./mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/DeepSeek-V4.1 \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 131072 --max-concurrent 32 --prefix-cache-mem 10GB
```

Second Mac (rank 1), once the first one is listening:

```sh
./mlx-serve worker --coordinator IP:7100 --device rdma_en3 --model-dir ~/models
```

To use a PEFT or mlx-lm adapter for the trunk's `layers.N.attn.wo_a` weights, add `--lora ~/adapters/NAME` to both commands. Each Mac needs the
same adapter with its `adapter_config.json`. `--lora ~/adapters/NAME:0.5` on both overrides the configured scale. The rank is at most 256.

The worker ends when the first Mac is not listening; start it again then. Load the model and ask:

```sh
curl http://127.0.0.1:11234/v1/load-model -H 'Content-Type: application/json' -d "{\"model\": \"$HOME/models/DeepSeek-V4.1\"}"
curl http://127.0.0.1:11234/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "DeepSeek-V4.1", "messages": [{"role": "user", "content": "What is the capital of Austria?"}]}'
```

`--max-concurrent` sets how many requests are live. `--no-mtp` leaves the drafter out, and so does `"mtp": false` in the
model's settings on both Macs. `--prefill-chunk` has no effect: the plugin cuts a prompt itself, in chunks of 32,768 tokens.

## Speed

Version 0.7.3 on the server `mac-20270103a`, from its [release page](https://github.com/thoro/mlx-serve/releases/tag/mac-20270103a), where 0.7.2 stands beside it:
two M5 Ultra with 80 GPU cores and 256 GB each, <<ds: day of the loads>>, without the expert vote, one load for each table. Two loads of one version
differ by up to 3 % in the work done and 9 % in tokens written. Older versions are in the changelog.

Usual chats: temperature 1.0, thinking on, short questions, up to 800 tokens an answer. Tokens a second of all users together:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Prose | <<dsagain: 1 users, prose>> | <<dsagain: 2 users, prose>> | <<dschat: 4 users, prose>> | <<dschat: 8 users, prose>> | <<dschat: 16 users, prose>> | <<dschat: 32 users, prose>> |
| New code | <<dsagain: 1 users, new code>> | <<dsagain: 2 users, new code>> | <<dschat: 4 users, new code>> | <<dschat: 8 users, new code>> | <<dschat: 16 users, new code>> | <<dschat: 32 users, new code>> |

The first word of a question that comes alone while the others write takes <<dschat: 1 users, first word alone>> with one user and <<dschat: 32 users, first word alone>> with 32, and <<dschat: first word, 32 at once>> when 32 questions come at once.

| Greedy, tokens a second | Plain | New code | Copied code | Prose |
|---|---:|---:|---:|---:|
| One user | <<ds: one user, plain>> | <<ds: one user, new code>> | <<ds: one user, copied code>> | <<ds: one user, prose>> |
| 32 users, while all write | | <<ds: 32 users, new code>> | | <<ds: 32 users, prose>> |

32 agents, each with a chat of its own of 19,000 to 72,000 tokens and about 3,000 new tokens a turn, for 240 seconds:

| Tokens a second | Tokens a round and agent | One round | Answers a minute | First word: median / 90 % below | Whole answer, median | Time in which a prompt is read |
|---:|---:|---:|---:|---:|---:|---:|
| <<ds: agents, tokens a second>> | <<ds: agents, tokens a round>> | <<ds: agents, ms a round>> ms | <<ds: agents, answers a minute>> | <<ds: agents, first word>> | <<ds: agents, whole answer>> | <<ds: agents, share reading>> |

More than 32 at once, with `DSV41TP_GROUP=128` on both Macs and `--max-concurrent 128`: half prose and half new code, temperature 1.0, behind a text of 33,000 tokens:

| Writing at once | 32 | 64 | 96 | 128 |
|---|---:|---:|---:|---:|
| Tokens a second | <<dswide: 32 writers, tok/s>> | <<dswide: 64 writers, tok/s>> | <<dswide: 96 writers, tok/s>> | <<dswide: 128 writers, tok/s>> |

One user and nothing else running, time to the first token:

| New tokens | 500 | 1,000 | 2,000 | 3,000 | 4,200 | 6,200 |
|---|---:|---:|---:|---:|---:|---:|
| Behind a kept chat of 33,000 tokens | <<dsagain: 500 kept, ms>> | <<dsagain: 1000 kept, ms>> | <<dsagain: 2000 kept, ms>> | <<dsagain: 3000 kept, ms>> | <<dsagain: 4200 kept, ms>> | <<dsagain: 6200 kept, ms>> |
| A new prompt | <<dsagain: 500 new, ms>> | <<dsagain: 1000 new, ms>> | <<dsagain: 2000 new, ms>> | <<dsagain: 3000 new, ms>> | <<dsagain: 4200 new, ms>> | <<dsagain: 6200 new, ms>> |

## Settings

Set them in the environment of **both** processes, with the same value. A load with two different values is refused.

| Setting | Default | What it does |
|---|---|---|
| `DSV41TP_EXPERT_VOTE` | off | Trades quality for speed when many requests run together, see below |
| `DSV41TP_RIDE_ROUNDS` | `1` | While someone else's long text prompt is being read, your reply can advance after each pass (about 3 seconds per full pass on our pair). Older servers can advance it only during the last pass. Set `0` on both Macs to disable this. |
| `DSV41TP_GROUP` | `32` | The most requests that write in one round, 32 to 192. Set it to the server's `--max-concurrent` or higher: when more write than a round holds, none of them drafts. The server says at load how the two fit |
| `DSV41TP_HEAD_8BIT` | off | `1` takes the tokens from a copy of the vocabulary head rounded to 8 bits. Lossy; the log says so |

With `--prefill-decode-share 0 --boundary-admit` on the server, a short question can also start
between passes of a long text prompt. This needs a matching server and plugin on both Macs.
The server admits up to four requests with at most 1,024 uncached tokens each. It stops starting
requests once they have used a tenth of the preceding pass. A request already running can finish.

**The vote is lossy.** Rounds of 33 rows and more read fewer experts, and a reply then depends on the requests it shares
a round with. A row is one token of one request, a draft included.

| Value | Effect |
|---|---|
| `3` | Each row keeps its 3 strongest experts. A weaker pick that no other row shares moves to the row's next best expert that is read anyway. |
| `3,1,65` | The same up to 64 rows. From 65 rows each row keeps only its strongest expert, and a weaker pick that only two rows share moves too. |

The first two numbers can be 1 to 5, the third 33 to 128. Any other value turns the vote off, and the log says so. The price
of `3,1,65`, with many requests together (exact McNemar test):

| Tests | Questions | Right without the vote | With `3,1,65` | p |
|---|---:|---:|---:|---:|
| General: AIME, MATH-500, MMLU-Pro, IFEval | 1,263 | 1,141 | 1,122 | 0.020 |
| Writing a file again with type hints | 438 | 302 | 290 | 0.088 |
| Code: HumanEval+, CanItEdit | 246 | 210 | 211 | 1.000 |
| All | 1,947 | 1,653 | 1,623 (68 lost, 38 won) | 0.005 |

## Limits

- No steering, streamed experts, layer capture or prompt cache on disk. Not one Mac, and not more than two.
- A marked pack fails its load, with the reason, on one Mac, on a group that is not two ranks, on a GPU without matrix units,
  on two Macs that would run different kernels, and where a rank's Engram tables are missing or cut for the other rank.
- The same batch gives the same bits again. Another batch shape rounds differently, so a request's tokens can differ between a
  run alone and a run in company, and between a prompt read cold and the same prompt continued from the cache.
- A saved prompt cannot be cut shorter. Prompts that share only a start gain from the cache when the server saves that start
  on its own. Images and ablation are part of the match.

## How it works

A layer makes two sums between the Macs, one after its attention and one after its experts. An Engram layer adds a gather of
the table rows the other Mac holds. The end of a step gathers each rank's half of the vocabulary scores. A greedy round
gathers each row's best score and token instead, and a sampled one a few drawn tokens and their masses.

A round verifies up to 384 rows, or 256 where the server draws the tokens. Past 128 a greedy one takes only drafts likely enough
to pay for their row. When its drafts do not fit, the ones most likely to hold stay. Both Macs decide this from the same numbers.

Each rank keeps its half of a prompt's state, and the server pairs the halves, bounds their memory and frees them. A prompt is
saved up to its second to last token. The states of one chat hold their compressed rows and index keys once.

The drafter's int8 copy of the vocabulary head takes 331 MB on each Mac. One user's plain steps without sampling look at the head
in 4 bits first, another 166 MB; every column that could still be the best is then scored from the pack's head, so the token is
the one the whole head gives. Where memory is short, the load leaves this small copy out and says so in the log. Rank 0 reads the
vision tower from the pack for each image.

| Path | What it is |
|---|---|
| `plugin.zig`, `config.zig` | The plugin's table, the claim, the refusals, the load check of the two ranks, the rounds |
| `src/deepseek_v41/` | The model: steps and rounds (`batch.zig`, `decode/`), prompts (`prompt/`), the drafter (`dspark.zig`), Engram, cache, images, the vote |
| `src/*_test.zig` | Both ranks in one process, and the faster paths against the plain ones |

Most of `src/` started as a copy of mlx-serve's own DeepSeek-V4.1. A copied file names its source and commit in a `copied_from`
line; `(trimmed)` means that code this plugin never runs was cut. See `NOTICE` for the license.

## Build and test

```sh
# From this repository's root. host is an mlx-serve checkout at the commit in MLX_SERVE_REF, with MLX staged.
host=/path/to/mlx-serve
(cd "$host" && zig build kit -Doptimize=ReleaseFast)
mkdir -p .kit
ln -sfn "$host"/zig-out/kit/mlx-serve-plugin-kit-*/ .kit/kit

cd plugins/dsv41_tp
zig build -Doptimize=ReleaseFast     # zig-out/lib/libdsv41_tp.dylib
zig build test                       # the claim and the round rules, without MLX
zig build gpu-test -Dmlx-lib=<dir>   # every test; <dir> is lib/mlx/lib of the mlx-serve checkout
zig build fixture -- <new folder>    # a tiny marked pack, to try a real pair with
```

`gpu-test` also runs on a machine without a GPU, on MLX's CPU backend. The tests of the Metal kernels and of a whole pair need an
M5 or later and skip elsewhere. `-Dtest-filter='dsv41_tp drawn'` runs only the two-rank sampling tests: the distribution of the first two tokens
over 1,500 group rounds, and 1,536 rounds with and without the server's mask, where host and GPU must agree on every word.
