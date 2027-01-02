# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Clef-2 text and image decisions with BF16, MLX affine 4/8-bit or ModelOpt NVFP4 weights |
| [dsv41_tp](plugins/dsv41_tp) | model | DeepSeek-V4.1 text and images on two M5 Macs, split by tensor (marked packs only) |
| [nemochonk_tp](plugins/nemochonk_tp) | model | NemoChonk Nano 95B-A7B and Flash 422B-A24B on two Macs, with the pack's own draft head |
| [glm53_tp](plugins/glm53_tp) | model | GLM-5.3-Flash FP8 text on two Macs, split by tensor (marked packs only) |
| [hy41_tp](plugins/hy41_tp) | model | Hy4.1-flash text on two Macs, split by tensor, with the release's own drafter |

## Two Macs

`dsv41_tp`, `nemochonk_tp`, `glm53_tp` and `hy41_tp` run one model on two Macs that are joined over Thunderbolt 5. They are built for the
server of [thoro/mlx-serve](https://github.com/thoro/mlx-serve/releases), a fork of mlx-serve, and use features that upstream does not
have yet. To use them:

1. Take a server release and its plugin release from the table below, the same files on both Macs.
2. Unpack the server, and keep `mlx-serve` and its `lib/` folder together. `SHA256SUMS` in the plugin release checks the libraries.
3. Install the plugin and start the pair as its README says: [DeepSeek-V4.1](plugins/dsv41_tp#install-and-start),
   [Hy4.1-flash](plugins/hy41_tp#install-and-start), [NemoChonk](plugins/nemochonk_tp#start), [GLM-5.3-Flash](plugins/glm53_tp#build-and-test).

## Which release fits which

| Server (commit) | Plugins | `dsv41_tp` | `hy41_tp` | `nemochonk_tp` | `glm53_tp` | `ministral3` |
|---|---|---|---|---|---|---|
| [`mac-20270103a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20270103a) (d6516f9e9) | [`pair-20270103a`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20270103a) | 0.7.3 | 0.4.3 | 0.2.13 | 0.4.10 | 0.1.13 |
| [`mac-20270102a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20270102a) (0a090273e) | [`pair-20270102a`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20270102a) | 0.7.2 | 0.4.2 | 0.2.12 | 0.4.9 | 0.1.12 |
| [`mac-20270101a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20270101a) (6954251a0) | [`pair-20270101a`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20270101a) | 0.7.1 | 0.4.1 | 0.2.11 | 0.4.8 | 0.1.11 |
| [`mac-20261231a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261231a) (0b40625b0) | [`pair-20261231a`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261231a) | 0.7.0 | 0.4.0 | 0.2.10 | 0.4.7 | 0.1.10 |
| [`mac-20261230c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230c) (4112908f5) | [`pair-20261230c`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230c) | 0.6.21 | 0.3.18 | 0.2.9 | 0.4.6 | 0.1.9 |
| [`mac-20261230b`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230b) (81c96acad) | [`pair-20261230b`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230b) | 0.6.20 | 0.3.17 | 0.2.8 | 0.4.5 | 0.1.8 |
| [`mac-20261230a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230a) (133d472c1) | [`pair-20261230a`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261230a) | 0.6.19 | 0.3.16 | 0.2.7 | 0.4.4 | 0.1.7 |
| [`mac-20261229d`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229d) (966e768d2) | [`pair-20261229c`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229c) | 0.6.16 | 0.3.15 | 0.2.6 | 0.4.3 | 0.1.6 |
| [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c) (6aa5dea30) | [`pair-20261229b`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229b) | 0.6.14 | 0.3.14 | 0.2.5 | 0.4.2 | 0.1.5 |
| [`mac-20261229b`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229b) (a0c701d1f), [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229) (e85f8b774) | [`pair-20261229`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261229) | 0.6.13 | 0.3.13 | 0.2.4 | 0.4.1 | 0.1.4 |
| [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228) (303236f18) | [`pair-20261228`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261228) | 0.6.3 | 0.3.3 | 0.2.3 | 0.4.0 | 0.1.3 |
| [`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227) (3f07e3416) | [`pair-20261227`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261227) | 0.6.2 | 0.3.0 | 0.2.1 | 0.3.1 | 0.1.2 |
| [`mac-20261226`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261226) (59d543af5) | [`pair-20261226`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261226) | 0.6.1 | 0.2.0 | 0.2.0 | 0.3.0 | 0.1.1 |
| [`mac-20261225`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261225) (d264eceb8) | [`hy41_tp-0.1.0`](https://github.com/thoro/mlx-serve-plugins/releases/tag/hy41_tp-0.1.0) | – | 0.1.0 | – | – | – |
| [`mac-20261224b`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261224b) (202796e18), [`mac-20261224`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261224) (8fd9b67d9) | [`pair-20261224`](https://github.com/thoro/mlx-serve-plugins/releases/tag/pair-20261224) | 0.6.0 | – | 0.1.0 | 0.2.0 | 0.1.0 |

**Use only the pairs of one row**, and the same versions on both Macs. Servers can number a plugin's abilities in another order under the same
interface version. The server does not refuse such a library: it loads it without an error and misreads what it can do. That goes for
every library in `~/.mlx-serve/plugins`. To build a plugin yourself, take the kit of the server commit in its `MLX_SERVE_REF`.

What changed in each version is in each plugin's `CHANGELOG.md`, for `clef2` in its README.

## The other plugins

[`MLX_SERVE_REF`](MLX_SERVE_REF) in this folder pins the server and the plugin kit to
[`4b17a0194`](https://github.com/ddalcu/mlx-serve/commit/4b17a0194ce5279a4f0d7176b610f4ac7b6e0ccf) on upstream main.
That commit merged the [Qwen4 trunk hook (#1803)](https://github.com/ddalcu/mlx-serve/pull/1803), which
[all four Clef-2 packs](plugins/clef2#build-and-check) use. The `ministral3` library of a pair release is built for that
release's server, which the plugin's own `MLX_SERVE_REF` names.

`tools/copy_blocks.py` copies SDK files the kit does not export into a plugin, marks their source with `copied_from`
and rewires their imports to the kit.
