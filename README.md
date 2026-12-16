# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Clef-2 text and image decisions with BF16, MLX affine 4/8-bit or ModelOpt NVFP4 weights |

`MLX_SERVE_REF` pins the server and plugin kit. The current [Clef-2 build](plugins/clef2#build-and-check)
uses the [`clef2-plugin-base`](https://github.com/thoro/mlx-serve/tree/clef2-plugin-base) branch of thoro/mlx-serve
until the Qwen4 hook and ModelOpt fix merge upstream.
`tools/copy_blocks.py` copies SDK files the kit does not export into a plugin, marks their source
with `copied_from` and rewires their imports to the kit.
