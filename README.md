# mlx-serve plugins

Outside plugins for [mlx-serve](https://github.com/ddalcu/mlx-serve), in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) on Metal, and on CUDA (GB10, sm_121) |
| [clef2](plugins/clef2) | media | Clef-2 text and image decisions with BF16, MLX affine 4/8-bit or ModelOpt NVFP4 weights |

[`MLX_SERVE_REF`](MLX_SERVE_REF) pins the server and kit to [`696870737`](https://github.com/thoro/mlx-serve/commit/69687073774dc7d5c3cfcada579b9a3ee5882581)
on [`clef2-plugin-base-2`](https://github.com/thoro/mlx-serve/tree/clef2-plugin-base-2).
Upstream has merged Linux plugin support [#1780](https://github.com/ddalcu/mlx-serve/pull/1780)
and the NVFP4 fixes [#1820](https://github.com/ddalcu/mlx-serve/pull/1820),
[#1836](https://github.com/ddalcu/mlx-serve/pull/1836) and [#1844](https://github.com/ddalcu/mlx-serve/pull/1844).
The pin adds the pending Qwen4 trunk hook [#1803](https://github.com/ddalcu/mlx-serve/pull/1803)
for [all four Clef-2 packs](plugins/clef2#build-and-check).

`tools/copy_blocks.py` copies SDK files the kit does not export into a plugin, marks their source
with `copied_from` and rewires their imports to the kit.
