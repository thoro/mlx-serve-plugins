# ministral3

Ministral 3 as an outside mlx-serve model plugin: the text model of `mistral3` packs (and bare `ministral3` packs), on
the server's MLX engine with its KV cache, prefix cache and batched decode. Images are not served (the vision tower is
not read).

The model is a Llama decoder with YaRN rope and Llama 4's query temperature: after the rotation, each query row at
position `p` is multiplied by `1 + beta * ln(1 + floor(p / window))` (`llama_4_scaling_beta`, the window being
`original_max_position_embeddings`). Inside the first window the factor is 1.

## 0.1.9

The same code as 0.1.8, built for the server [`mac-20261230c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230c). Use it only with that server.

## 0.1.8

The same code as 0.1.7, built for the server [`mac-20261230b`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230b). Use it only with that server.

## 0.1.7

The same code as 0.1.6, built for the server [`mac-20261230a`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261230a). Use it only with that server.

## 0.1.6

The same code as 0.1.5, built for the server [`mac-20261229d`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229d). Use it only with that server.

## 0.1.5

The same code as 0.1.4, built for the server [`mac-20261229c`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229c). Use it only with that server.

## 0.1.4

The same code as 0.1.3, built for the server [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229). Use it only with that server.

## 0.1.3

The same code as 0.1.2, built for the server [`mac-20261228`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261228). Use it only with that server.

## 0.1.2

The same code as 0.1.1, built for the server [`mac-20261227`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261227). Use it only with that server.

## Layout

- `config.zig`: the claim and parse (MLX-free).
- `plugin.zig`: the table, the load, the conformance fixture.
- `src/load.zig`: tensor reads (bf16, MLX affine, mxfp4/nvfp4/mxfp8; q|k|v and gate|up row joins).
- `src/decoder*.zig`, `src/{norm,mlp,seam,slot_reads,qk_rope}.zig`: copies of mlx-serve SDK blocks the kit does not
  export (each marked `copied_from` with its commit). The attention block applies the query temperature
  in `src/decoder_attention.zig` (`Geo.q_temp`, `tempered`).
- `src/gate_up_cuda.zig` and `src/gate_up.cu` fuse the two BF16 input projections and SwiGLU during prefill
  for the 8B geometry on GB10 (sm_121). The kernel reads the original weights and keeps MLX's BF16 rounding
  at each step. Decode, small prompts, other devices and quantized projections use the existing paths.
- `src/stack.cu` copies two to four short BF16 slot views directly into their padded K/V batches on GB10.
  The attention mask and SDPA call stay the same. `src/cuda.zig` launches both kernels through MLX.
- `src/parity_test.zig`, `tests/dump_ministral3_fixtures.py`: parity against mlx-lm's `mistral3` on a tiny random pack.

## Build and test

Use the server's own MLX stage and build mode for both the kit and the plugin. Linux needs a host with
the `kit` build step and outside `.so` plugin support. On CUDA, set `CUDA_HOME` to the toolkit directory
when running GPU tests.

```sh
# in the mlx-serve checkout the server is built from
zig build kit -Doptimize=ReleaseFast
export MLX_SERVE_KIT="$PWD/zig-out/kit/mlx-serve-plugin-kit-<version>"
mlx_lib="$PWD/lib/mlx/lib"

# from this repository's root
mkdir -p .kit
ln -sfn "$MLX_SERVE_KIT" .kit/kit

cd plugins/ministral3
zig build test                                  # MLX-free config tests
zig build -Doptimize=ReleaseFast
zig build gpu-test -Doptimize=ReleaseFast -Dmlx-lib="$mlx_lib"
lib=zig-out/lib/libministral3.dylib
if [ "$(uname -s)" = Linux ]; then lib=zig-out/lib/libministral3.so; fi
mlx-serve plugin check "$lib" --model "$model_dir"   # set model_dir to the pack
mlx-serve plugin install "$lib"
```

Set `"enabled": true` in `~/.mlx-serve/plugins.json` and restart with `mlx-serve --serve --model "$model_dir"`.
The server loads the library from `~/.mlx-serve/plugins/` and checks its SHA-256 against the installed
`ministral3.json` receipt. Reinstall after rebuilding. The catalog's `plugin.json` stays in the source tree.

For the optional mlx-lm parity fixture on a Mac, run the following from the plugin directory.

```sh
python tests/dump_ministral3_fixtures.py --out /tmp/ministral3-tiny   # needs mlx-lm
MINISTRAL3_MODEL=/tmp/ministral3-tiny/pack-bf16 \
MINISTRAL3_FIXTURE=/tmp/ministral3-tiny/fixture-bf16.safetensors \
  zig build gpu-test -Doptimize=ReleaseFast -Dmlx-lib="$mlx_lib"
```
