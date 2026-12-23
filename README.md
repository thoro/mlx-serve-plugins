# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Cloudflare Clef-2 BF16 text and image decisions on the registered Qwen4 MoE trunk |
| [nemochonk_tp](plugins/nemochonk_tp) | model | NemoChonk Nano 95B-A7B and Flash 422B-A24B on two Macs, with the pack's own draft head |

`MLX_SERVE_REF` is the mlx-serve commit the copied SDK blocks come from. `tools/copy_blocks.py` copies SDK files the kit
does not export into a plugin, marked `copied_from`, with their imports rewired to the kit.
