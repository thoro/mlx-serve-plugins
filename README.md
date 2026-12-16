# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Clef-2 text and image decisions with BF16, MLX affine 4/8-bit or ModelOpt NVFP4 weights |

`MLX_SERVE_REF` is the mlx-serve commit the copied SDK blocks come from. `tools/copy_blocks.py` copies SDK files the kit
does not export into a plugin, marked `copied_from`, with their imports rewired to the kit.
