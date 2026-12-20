# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Clef-2 text and image decisions with BF16, MLX affine 4/8-bit or ModelOpt NVFP4 weights |

[`MLX_SERVE_REF`](MLX_SERVE_REF) pins the server and plugin kit to
[`4b17a0194`](https://github.com/ddalcu/mlx-serve/commit/4b17a0194ce5279a4f0d7176b610f4ac7b6e0ccf) on upstream main.
This commit merged the [Qwen4 trunk hook (#1803)](https://github.com/ddalcu/mlx-serve/pull/1803)
that [all four Clef-2 packs](plugins/clef2#build-and-check) use.

`tools/copy_blocks.py` copies SDK files the kit does not export into a plugin, marks their source
with `copied_from` and rewires their imports to the kit.
