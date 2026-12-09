# ministral3

Ministral 3 as an outside mlx-serve model plugin: the text model of `mistral3` packs (and bare `ministral3` packs), on
the server's MLX engine with its KV cache, prefix cache and batched decode. Images are not served (the vision tower is
not read).

The model is a Llama decoder with YaRN rope and Llama 4's query temperature: after the rotation, each query row at
position `p` is multiplied by `1 + beta * ln(1 + floor(p / window))` (`llama_4_scaling_beta`, the window being
`original_max_position_embeddings`). Inside the first window the factor is 1.

## Layout

- `config.zig`: the claim and parse (MLX-free).
- `plugin.zig`: the table, the load, the conformance fixture.
- `src/load.zig`: tensor reads (bf16, MLX affine, mxfp4/nvfp4/mxfp8; q|k|v and gate|up row joins).
- `src/decoder*.zig`, `src/{norm,mlp,seam,slot_reads,qk_rope}.zig`: copies of mlx-serve SDK blocks the kit does not
  export (each marked `copied_from`, at `MLX_SERVE_REF`). The only change is the query temperature in
  `src/decoder_attention.zig` (`Geo.q_temp`, `tempered`).
- `src/parity_test.zig`, `tests/dump_ministral3_fixtures.py`: parity against mlx-lm's `mistral3` on a tiny random pack.

## Build and test

The kit must come from the same mlx-serve build (and MLX) as the server that loads the plugin.

```sh
# in the mlx-serve checkout the server is built from
zig build kit
ln -sfn "$PWD/zig-out/kit/mlx-serve-plugin-kit-<version>" <this repo>/.kit/kit

cd plugins/ministral3
zig build test                                  # MLX-free config tests
zig build -Doptimize=ReleaseFast                # zig-out/lib/libministral3.dylib
python tests/dump_ministral3_fixtures.py --out ~/claude-tmp/ministral3-tiny   # needs mlx-lm
MINISTRAL3_MODEL=~/claude-tmp/ministral3-tiny/pack-bf16 \
MINISTRAL3_FIXTURE=~/claude-tmp/ministral3-tiny/fixture-bf16.safetensors \
  zig build gpu-test -Dmlx-lib=<mlx-serve checkout>/lib/mlx/lib
mlx-serve plugin check zig-out/lib/libministral3.dylib            # conformance, incl. batched rows
mlx-serve plugin check zig-out/lib/libministral3.dylib --model <a Ministral 3 pack>
mlx-serve plugin install zig-out/lib/libministral3.dylib
```
