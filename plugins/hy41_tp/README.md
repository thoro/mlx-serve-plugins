# hy41_tp

Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`) on two Macs, as an outside model plugin for
[mlx-serve](https://github.com/ddalcu/mlx-serve). The model is split by tensor (`--dist tensor`): both Macs run every layer,
each with its half of the weights.

What changed in each version, with its measurements, is in [CHANGELOG.md](CHANGELOG.md).

## What it serves

- Text, for one request or for several together, with a prompt cache in memory.
- Drafts with the release's own drafter, DFly2.1, greedy or sampled. It is on by default.

**The weights are rounded.** The usual pack holds the experts in 4 bits. That is lossy: 9.1 % rms error against the BF16
release. The other matrices have 8 bits, and the Engram tables are exact. Replies are not those of the original weights word
for word. This pack is the default and the one we recommend. If you want the release's own numbers, there is a
[pack without loss](#pack-without-loss): it takes twice the memory and writes at about half the speed for one user.

## What it needs

- **Two Macs** joined over Thunderbolt 5 with RDMA. It ran on two M5 Ultra with 256 GB each. No other Mac was tried.
- **macOS** 26.2 or later, for RDMA.
- **Memory:** a rank holds 80 GB of weights. Copies that make it faster take 2 GB more since 0.4.0 ([calculated](CHANGELOG.md#memory)). With up to 32 usual chats the peak was <<hychat: peak>> on a Mac,
  with 32 agents <<hyag: peak>>, both with up to 32 GB of kept chats. [The changelog](CHANGELOG.md#memory-measured-with-033-and-older-versions) has older peaks with contexts of up to 1,048,576 tokens.
- **Disk:** the release is 441 GB, both packs together are 162 GB. Each Mac needs only its own pack, 81 GB.
- **The server** this version was built for: see [which release fits which](../../README.md#which-release-fits-which).
  A server with another plugin interface can load the library without an error and misread it.

### Make the two packs

The weights are not part of this plugin. You download them from Tencent and are bound by their licence. The release's INT4 pack
and EXL3 packs are refused by name. `tools/cut.py` needs Python 3 with NumPy, `tools/finish.py` only Python 3.

```sh
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff --local-dir Hy4.1-flash
python3 tools/cut.py Hy4.1-flash packs --jobs 2 --keep-gb 200
python3 tools/finish.py Hy4.1-flash packs/rank0
python3 tools/finish.py Hy4.1-flash packs/rank1
```

- `cut.py` reads every shard back from the disk and compares it with the original. Start it again after a break: finished shards
  are skipped. It leaves 20 GB of the disk free (`--free-gb`) and waits when there is less.
- `--experts 5`, `6` or `8` stores the experts with more bits. None of the three ran on Macs.
- Our packs were cut on Linux, with 2 jobs in 8 GB of memory. Nobody has run the two scripts on macOS yet.

Copy `packs/rank0` to the first Mac and `packs/rank1` to the second, under **the same folder name**, here `~/models/Hy4.1-flash-tp2`.
`shasum -a 256 -c SHA256SUMS` in that folder checks the copy. The plugin claims a pack only by the file
`mlx-serve-hy41_tp.json`, which `finish.py` writes. Do not edit `config.json`: the server pairs only Macs whose copies are the same.

### Pack without loss

For those who want the release's own numbers and can pay for them in memory and speed. The experts take 12 bits a number without
loss, all other matrices stay BF16. The Engram tables are the same files as in the 4-bit pack.

```sh
python3 tools/cut.py Hy4.1-flash lossless --experts lossless --no-engram --jobs 2 --keep-gb 400
python3 tools/finish.py Hy4.1-flash lossless/rank0 --engram packs/rank0
python3 tools/finish.py Hy4.1-flash lossless/rank1 --engram packs/rank1
```

- `--no-engram` leaves the Engram tables out, and `--engram` links them from the finished 4-bit packs on the same disk (hard links).
  Without a 4-bit pack leave both options away: the pack then gets tables of its own.
- `--keep-gb` must be larger than both packs together. At a smaller number `cut.py` stops there and waits for shards to be carried away.
- Copy and start it like the 4-bit pack, under a folder name of its own. Both Macs need the same kind.

| On each Mac | Without loss | 4 bits |
|---|---:|---:|
| Disk | 155 GB, 123 GB of it beside a 4-bit pack | 81 GB |
| Weights in memory | 155 GB | 80 GB |
| Peak with 32 short chats | 180 to 185 GB | 89.7 GB |

| Speed | Without loss | 4 bits |
|---|---:|---:|
| One user, plain, tokens a second | 62 | 118 |
| One user, new code / copied code / prose | 115 / 240 / 62 | 189 / 420 / 116 |
| 32 users while all write, new code / prose | 876 / 564 | 1,307 / 866 |
| First token behind 33,000 kept tokens, 500 / 2,000 / 6,200 new | 229 / 489 / 1,301 ms | 163 / 415 / 1,161 ms |

Two M5 Ultra with 256 GB each, 30 and 31 December 2026, several loads: without loss trial builds between 0.3.18 and 0.4.0, 4 bits
the same for the first and the last line and 0.3.18 for the others. The peaks without loss include one kept chat of 33,000 tokens.
Agents were not run with it. At 1,014 places of two texts it chose the original's best token 97.5 % of the time, the 4-bit pack
94.1 %; [how that was measured](CHANGELOG.md#a-pack-without-loss).

### Licence

The code is under the MIT licence of this repository; `NOTICE` names the parts that come from others.

**The weights are under the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE).** You
are bound by it, also for the packs you make: they are Derivative Works. `finish.py` puts the licence and a note of the changes into
each pack; keep both when you pass a pack on. Section 10.2 says:

> Notwithstanding Sections 2 and 3, and except as provided in Section 10.3, if You operate a MaaS business, You must obtain a separate written license to use
> the Work or any Derivative Works from Licensor (including by email), in either of the following cases:
>
> (a) if Your aggregate worldwide gross revenue exceeds US$50 million (or the equivalent in other currencies) in any consecutive 12-month period, whether or not
> such revenue is derived from the Work or any Derivative Works, before using (or continuing to use) the Work or any Derivative Works; or
>
> (b) before using the Work or any Derivative Works in or for any product or service provided by You that has more than 100 million monthly active users in any
> calendar month.

Section 10.1 says what a MaaS business is, 10.3 exempts purely internal use, and 10.4 names the contact, hy_partners@tencent.com.
Read the licence itself; this is no legal advice.

## Install and start

On **both Macs**, with the server and the library of one pair of releases:

```sh
./mlx-serve plugin install libhy41_tp.dylib
```

Then set `"enabled": true` in `~/.mlx-serve/plugins.json`; this one switch is for all outside plugins. RDMA has to be on
(`rdma_ctl enable` in Recovery), and each Thunderbolt port needs an IPv4 address. In the commands, replace `IP` with the first Mac's
address on that link and `rdma_en3` with the port that `ibv_devinfo` shows. Two cables are written `rdma_en3+rdma_en4`, in the same
order on both Macs.

First Mac (rank 0, the one that answers requests):

```sh
./mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/Hy4.1-flash-tp2 \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 131072 --max-concurrent 32 --prefix-cache-mem 10GB --prefill-decode-share 0
```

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

Both logs say `hy41_tp: kernels on; drafter on`. `--no-mtp` on the first Mac turns the drafter off. `--prefill-decode-share 0` gives
a new prompt its first token sooner and slows running answers while it is read; leave it out if steady output matters more. One
user alone sees no difference. [Measured with 0.2.0](CHANGELOG.md#--prefill-decode-share-0).

## Speed

Version 0.4.2 on the server `mac-20270102a`, from its [release page](https://github.com/thoro/mlx-serve/releases/tag/mac-20270102a), where 0.4.1 stands beside it:
two M5 Ultra with 80 GPU cores and 256 GB each, <<hy: day of the loads>>, one load for each table. Two loads of one version differ by up to 3 % in the
work done and 9 % in tokens written. Older versions are in the changelog.

Usual chats: temperature 1.0, thinking on, short questions, up to 800 tokens an answer. Tokens a second of all users together:

| Users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Prose | <<hychat: 1 users, prose>> | <<hychat: 2 users, prose>> | <<hychat: 4 users, prose>> | <<hychat: 8 users, prose>> | <<hychat: 16 users, prose>> | <<hychat: 32 users, prose>> |
| New code | <<hychat: 1 users, new code>> | <<hychat: 2 users, new code>> | <<hychat: 4 users, new code>> | <<hychat: 8 users, new code>> | <<hychat: 16 users, new code>> | <<hychat: 32 users, new code>> |

The first word of a question that comes while the others write takes <<hychat: first word, least to most>>, and <<hychat: first word, 32 at once>> when 32 questions come at once.

| Greedy, tokens a second | Plain | New code | Copied code | Prose |
|---|---:|---:|---:|---:|
| One user | <<hy: one user, plain>> | <<hy: one user, new code>> | <<hy: one user, copied code>> | <<hy: one user, prose>> |
| 32 users, while all write | | <<hy: 32 users, new code>> | | <<hy: 32 users, prose>> |

32 agents, each with a chat of its own of 19,000 to 72,000 tokens and about 3,000 new tokens a turn, for 240 seconds:

| Tokens a second | Tokens a round and agent | One round | Answers a minute | First word: median / 90 % below | Whole answer, median | Time in which a prompt is read |
|---:|---:|---:|---:|---:|---:|---:|
| <<hyag: agents, tokens a second>> | <<hyag: agents, tokens a round>> | <<hyag: agents, ms a round>> ms | <<hyag: agents, answers a minute>> | <<hyag: agents, first word>> | <<hyag: agents, whole answer>> | <<hyag: agents, share reading>> |

One user and nothing else running, time to the first token:

| New tokens | 500 | 1,000 | 2,000 | 3,000 | 4,200 | 6,200 |
|---|---:|---:|---:|---:|---:|---:|
| Behind a kept chat of 33,000 tokens | <<hyag: 500 kept, ms>> | <<hyag: 1000 kept, ms>> | <<hyag: 2000 kept, ms>> | <<hyag: 3000 kept, ms>> | <<hyag: 4200 kept, ms>> | <<hyag: 6200 kept, ms>> |
| A new prompt | <<hyag: 500 new, ms>> | <<hyag: 1000 new, ms>> | <<hyag: 2000 new, ms>> | <<hyag: 3000 new, ms>> | <<hyag: 4200 new, ms>> | <<hyag: 6200 new, ms>> |

## Settings

| Setting | Default | What it does |
|---|---|---|
| `HY41TP_ONE_EXPERTS` | `1` | A load holds the experts once. `0` on both Macs holds them twice, as versions before 0.3.18 did: 41.8 GB more on each, only where that fits beside two contexts of 1,048,576 tokens and 20 GB of kept prompts. Words stay the same. Two different values end the load with `HY41TP_ONE_EXPERTS_Mismatch`. A pack without loss holds them once with either value |

## Limits

- **Text only.** A request with an image is refused with a 400.
- **Two ranks only.** The converter makes packs for two, and no other number was run. There is no prompt cache on disk.
- A greedy reply with drafts can differ from one without: where two tokens score almost the same, rounding decides.
- **The same prompt sent twice can be answered in other words.** The first time its last token is read together with the tokens
  before it. The second time the prompt is kept already and that token is read alone, which rounds differently. In a test with 0.3.3
  1 of 3 prompts got the same reply again.
- With drafts, two loads of the same build can also choose other words. Without drafts one test reply had the same words in both loads.

## How it works

The drafter guesses up to 7 tokens a round, for one request or for several together. A group whose drafts do not pay goes 32 rounds
without the drafter, then tries again. Each time that fails at once it waits twice as long, up to 128 rounds.

In a greedy draft round and a greedy plain step the two ranks exchange each row's likeliest token and its score. A round of requests
with a temperature and no `top_p`, `top_k` or `min_p` draws on the Macs and exchanges small summaries. Every other step exchanges
all logits of its rows, 242 KB a row from each rank, and the server picks the token.

The pack keeps the release's `config.json`, tokenizer files and tensor names. What is stored in another way:

| Tensors | Stored as |
|---|---|
| Matrices of attention, dense layer, shared expert, latent and Engram projections, head, drafter | MLX affine, 8 bits, groups of 64. Without loss: BF16 |
| Experts | MLX affine, 4 bits (5, 6 or 8 with `--experts`), groups of 64. Without loss: 12 bits a number |
| Engram tables | One FP8 (E4M3) byte a number, one BF16 scale a row. The model rounds its table this way itself |

`config.zig` says what each rank holds: half of the heads, inner widths and vocabulary, half of every expert, and the Engram rows
for two tokens (rank 0) or for three (rank 1). Both hold the drafter whole, but for one matrix over the vocabulary.

`plugin.zig` is the table the server calls, `src/trunk.zig` the forward and the load, `src/rounds.zig` and `src/drafter.zig` the
drafts, `src/fast/` the Metal kernels, `src/fixture.zig` the packs the tests build.

## Build and test

Link the plugin kit of the server commit in `MLX_SERVE_REF` at `.kit/kit` in the repository's root, as in
[dsv41_tp](../dsv41_tp/README.md#build-and-test). Then, in this folder:

```sh
zig build -Doptimize=ReleaseFast                          # the library
zig build test                                            # the tests that need no MLX
MLX_ENABLE_INT8_QMM=0 zig build gpu-test -Dmlx-lib=<dir>  # all tests; the server sets that variable itself
```
