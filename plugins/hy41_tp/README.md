# hy41_tp

The text model of Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`), on one machine or split over two by tensor
(`--dist tensor`). Images and the draft layers of the release are not read. **Not run on a Mac yet.**

## Weights

`config.json`, the tokenizer files and the tensor names are the release's. Four things differ in how tensors are stored:

| Tensors | Stored as |
|---|---|
| Matrices of attention, the dense layer, the shared expert, the latent projections, Engram's key and value projections, the head | MLX affine, 8 bits, groups of 64 |
| Experts | MLX affine, 4, 5, 6 or 8 bits, groups of 64 |
| `mlp.experts.gate_up_proj` | shape `[512, 2, 1536, 1536]` in place of `[512, 3072, 1536]`: the same bytes, gate rows first |
| Engram tables (`...multi_head_embedding.embedding`) | `.weight`: one FP8 (E4M3) byte a number. `.scales`: one BF16 number a row. The model rounds its table this way itself, so nothing is lost |

An affine matrix keeps its codes (U32) under the release's name. Its `.scales` and `.biases` (BF16) take the place of `.weight`, or
follow the name where it does not end in `.weight`. The number of bits is read from the shapes. A matrix may also stay a float.
Embedding, norms, router, hyper-connections, sinks and the indexer stay as released. A `quantization_config` is refused.

A pack can hold one rank's half (`mlx-serve`'s tensor cut metadata); `axisOf` in `config.zig` says which axis of each tensor is halved.

## Files

| File | Holds |
|---|---|
| `config.zig` | claim, config, cache layout, the cut for two ranks |
| `plugin.zig` | the table the server calls |
| `src/trunk.zig` | the forward over all layers, load |
| `src/weights.zig` | reads the pack, cut to one rank |
| `src/streams.zig` | the four residual streams |
| `src/attention.zig`, `src/indexer.zig` | latent attention, and which token groups an indexed layer reads |
| `src/experts.zig` | router, experts, shared expert, dense layer |
| `src/engram.zig` | n-gram hashes, tables and what they add to the streams |
| `src/bill.zig` | memory for the server's admission |
| `src/fast/` | Metal kernels, each with a plain way beside it |
| `src/fixture.zig` | the tiny pack the tests build |

## Build and test

`zig build -Doptimize=ReleaseFast` builds the library, `zig build test` runs the tests that need no MLX, and
`zig build gpu-test -Dmlx-lib=<dir>` runs all of them against the server's MLX.
