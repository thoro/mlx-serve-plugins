# mlx-serve plugins

Outside mlx-serve plugins for our own use, in the layout of
[CommunityServe/plugins](https://github.com/CommunityServe/plugins): one folder per plugin under `plugins/`, each built
from a staged plugin kit linked at `.kit/kit`.

| Plugin | Kind | Serves |
|---|---|---|
| [ministral3](plugins/ministral3) | model | Ministral 3 text (`mistral3` / `ministral3`) |

`MLX_SERVE_REF` is the mlx-serve commit the copied SDK blocks come from. `tools/copy_blocks.py` copies SDK files the kit
does not export into a plugin, marked `copied_from`, with their imports rewired to the kit.
