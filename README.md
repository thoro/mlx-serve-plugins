# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Cloudflare Clef-2 BF16 text and image decisions on the registered Qwen4 MoE trunk |
| [dsv41_tp](plugins/dsv41_tp) | model | DeepSeek-V4.1 text and images on two M5 Macs, split by tensor (marked packs only) |
| [nemochonk_tp](plugins/nemochonk_tp) | model | NemoChonk Nano 95B-A7B and Flash 422B-A24B on two Macs, with the pack's own draft head |
| [glm53_tp](plugins/glm53_tp) | model | GLM-5.3-Flash FP8 text on two Macs, split by tensor (marked packs only) |

## Two Macs

`dsv41_tp`, `nemochonk_tp` and `glm53_tp` need server features that are partly still in open pull requests. The server
builds in [thoro/mlx-serve](https://github.com/thoro/mlx-serve/releases) named `mac-<date>` have them, and the plugin
release of the same date holds libraries built with that server's kit. Use both from one date, the same files on both
Macs: a server whose plugin interface differs refuses the library or reads it wrongly. Each plugin's `MLX_SERVE_REF` names the server commit.

## Copied SDK files

The `MLX_SERVE_REF` in this folder is the mlx-serve commit the copied SDK blocks come from. `tools/copy_blocks.py` copies SDK files the kit
does not export into a plugin, marked `copied_from`, with their imports rewired to the kit.
