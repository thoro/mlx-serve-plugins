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

`dsv41_tp`, `nemochonk_tp`, `glm53_tp` and `hy41_tp` need server features that are partly still in open pull requests. The server
builds in [thoro/mlx-serve](https://github.com/thoro/mlx-serve/releases) named `mac-<date>` have them, and the plugin
release of the same date holds libraries built with that server's kit. Use both from one date, the same files on both
Macs: a server whose plugin interface differs refuses the library or reads it wrongly. Each of these
plugins names the server commit in its own `MLX_SERVE_REF`.

| Server release | Plugin release that fits it |
|---|---|
| `mac-20261230c` | `pair-20261230c` |
| `mac-20261230b` | `pair-20261230b` |
| `mac-20261230a` | `pair-20261230a` |
| `mac-20261229d` | `pair-20261229c` |
| `mac-20261229c` | `pair-20261229b` |
| `mac-20261229`, `mac-20261229b` | `pair-20261229` |
| `mac-20261228` | `pair-20261228` |
| `mac-20261227` | `pair-20261227` |
| `mac-20261226` | `pair-20261226` |
| `mac-20261225` | `hy41_tp-0.1.0` |
| `mac-20261224`, `mac-20261224b` | `pair-20261224` |

`pair-20261230c` holds `hy41_tp` 0.3.18, `dsv41_tp` 0.6.21, `nemochonk_tp` 0.2.9, `glm53_tp` 0.4.6 and `ministral3` 0.1.9.

Use only these pairs, and the same versions on both Macs. The server does not refuse a wrong library: it loads it and can misread what it can do.

## The other plugins

[`MLX_SERVE_REF`](MLX_SERVE_REF) in this folder pins the server and the plugin kit to
[`4b17a0194`](https://github.com/ddalcu/mlx-serve/commit/4b17a0194ce5279a4f0d7176b610f4ac7b6e0ccf) on upstream main.
That commit merged the [Qwen4 trunk hook (#1803)](https://github.com/ddalcu/mlx-serve/pull/1803), which
[all four Clef-2 packs](plugins/clef2#build-and-check) use. The `ministral3` library of a pair release is built for that
release's server, which the plugin's own `MLX_SERVE_REF` names.

`tools/copy_blocks.py` copies SDK files the kit does not export into a plugin, marks their source with `copied_from`
and rewires their imports to the kit.
