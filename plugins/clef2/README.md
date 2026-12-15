# Cloudflare Clef-2

This media plugin serves the [original BF16 pack](https://huggingface.co/Cloudflare/clef-2) on
`POST /v1/decisions`. It reads the tiktoken vocabulary, runs the server's registered Qwen4 MoE trunk,
and scores all fields with the pack's joint head in one pass. Images use the pack's Qwen3-VL tower.

## Build and check

Use Zig 0.17.1 and build the server and kit from the **same checkout and staged MLX**. Both need
the outside Qwen4 trunk hook on `pr/qwen4-plugin-hook` (base `d6aeb8e6`). Linux also needs the
[Linux outside plugin changes](https://github.com/ddalcu/mlx-serve/pull/1780) at `40fc9383`
and `CUDA_HOME` set to the CUDA toolkit directory. Use a host with the stock in-tree Clef-1 plugin.

```sh
# In the server checkout, with its platform dependencies staged
zig build -Doptimize=ReleaseFast
zig build kit -Doptimize=ReleaseFast
export PATH="$PWD/zig-out/bin:$PATH"
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*/)"

# In the plugins repository root
mkdir -p .kit
ln -sfn "${MLX_SERVE_KIT%/}" .kit/kit
cd plugins/clef2
zig build test
zig build -Doptimize=ReleaseFast
lib=zig-out/lib/libclef2.dylib
if [ "$(uname -s)" = Linux ]; then lib=zig-out/lib/libclef2.so; fi
mlx-serve plugin check "$lib"
```

The check uses a tiny text fixture with a byte-level vocabulary, a paged n-gram table and a joint head.
Add `--model /path/to/Cloudflare/clef-2` to check the real pack's claim. To exercise the fixture over HTTP,
write it with `mlx-serve plugin fixture "$lib" /path/to/models/clef2`, install the plugin, load that fixture
as `clef2`, and run `CLEF_HTTP_URL=http://127.0.0.1:8080 bash tests/test_fixture.sh`.

## Install and serve

Run `mlx-serve plugin install "$lib"`. Set `"enabled": true` in `~/.mlx-serve/plugins.json` and restart the
server. Reinstall after rebuilding. The installed plugin name and receipt are **clef**. The built-in Clef
plugin claims the same joint-head marker, and the loader resolves that tie by name. The outside plugin
claims only BF16 `qwen4_moe` packs with that marker and reports type `clef2`. Clef-1 retains type `clef`
and uses the built-in backend. Installing this library replaces any other outside plugin installed as `clef`.

Keep the original files together under `Cloudflare/clef-2` in the server's model directory. Load the pack
on a machine with room for roughly 73 GB of resident weights plus working memory and the host page cache.
The large n-gram table is mapped from its shards. The plugin gathers on the host and declines extra W8A8
banks for this load only. The admission estimate counts the indexed shards and joint head once, excluding
validated mapped payloads. Keep the pack available while the server is running.

Send this JSON to `POST /v1/decisions` on your server.

```json
{
  "model": "Cloudflare/clef-2",
  "state": {"message": "Please refund the damaged order."},
  "questions": {
    "refund": {"type": "noul", "instructions": "Does the customer want a refund?"},
    "route": {"type": "choice", "criteria": {"sales": "New order", "support": "Order problem"}},
    "urgency": {"type": "score", "criteria": ["Routine", "Urgent"]}
  }
}
```

`state` can be a string, object or array. A missing, null or empty-string `instructions` uses the field id.
`images` accepts up to 16 base64 images or data URLs. Remote URLs, video and `media_kwargs` are unsupported.
The input limit is 16,384 tokens or the server's lower limit. The plugin truncates the state to fit by
default. Set `truncate` to `false` to reject oversized input. The image and schema tokens must fit in full.

With the real pack ready, run `CLEF_HTTP_URL=http://127.0.0.1:8080 bash tests/test_clef2_decisions.sh`.
It checks two text cases and a robot image against the reference labels, probabilities and token counts.
Set `CLEF_API_KEY` for authentication. Use `CLEF_MANAGE_MODEL=1` only on a dedicated test server to let
the script load an initially cold pack and unload it if idle.
