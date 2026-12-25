# hy41_tp

The text model of Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`), on one machine or split over two by tensor
(`--dist tensor`). Images are not read. **Not run on a Mac yet.**

The release's own drafter, DFly2.1, guesses up to 7 tokens a round, for one request or for several together. A group of requests whose
drafts do not pay goes 32 rounds without the drafter, then tries again; each time that fails at once it waits twice as long, up to 128
rounds. The drafter needs a server that runs draft rounds on both ranks (`Caps.tensor_drafts`); built against another, the plugin leaves
it in the file and decodes a token at a time. `--no-mtp` turns it off.

In a greedy draft round the two ranks exchange each row's likeliest token and its score. A plain step and a sampled round exchange all
logits of their rows, 242 KB a row from each rank: the server picks the token there and does not say how.

## Weights

`config.json`, the tokenizer files and the tensor names are the release's. Three things differ in how tensors are stored:

| Tensors | Stored as |
|---|---|
| Matrices of attention, the dense layer, the shared expert, the latent projections, Engram's key and value projections, the head | MLX affine, 8 bits, groups of 64 |
| Experts | MLX affine, 4, 5, 6 or 8 bits, groups of 64 |
| The drafter's matrices (`model.dfly_layers`) | the same, but `kv_b_proj` with 8 bits |
| Engram tables (`...multi_head_embedding.embedding`) | `.weight`: one FP8 (E4M3) byte a number. `.scales`: one BF16 number a row. The model rounds its table this way itself, so nothing is lost |

An affine matrix is three tensors: `.weight` (U32 codes), `.scales` and `.biases` (BF16), also for the experts, whose names in the
release have no `.weight`. The number of bits is read from the shapes. A matrix may also stay a float under the release's name.
Embedding, norms, router, hyper-connections, sinks and the indexer stay as released. A `quantization_config` is refused.

A pack can hold one rank's part (`mlx-serve`'s tensor cut metadata). `cutOf` and `partOf` in `config.zig` say what that is: half of the
heads, inner widths and vocabulary, half of the gate and half of the up rows of each expert, and of the Engram tables the rows of the
hash heads for two tokens (rank 0) or for three (rank 1). Both ranks hold the drafter whole, but for `logit_correction.out_proj`, whose
rows are the vocabulary.

## Files

| File | Holds |
|---|---|
| `config.zig` | claim, config, cache layout, the cut for two ranks |
| `plugin.zig` | the table the server calls |
| `src/trunk.zig` | the forward over all layers, load |
| `src/rows.zig` | whose token each row of a forward is, its place, its rotary angles |
| `src/weights.zig` | reads the pack, cut to one rank |
| `src/streams.zig` | the four residual streams |
| `src/attention.zig`, `src/indexer.zig` | latent attention, and which token groups an indexed layer reads |
| `src/experts.zig` | router, experts, shared expert, dense layer |
| `src/engram.zig` | n-gram hashes, tables and what they add to the streams |
| `src/drafter.zig` | the drafter's forward |
| `src/rounds.zig`, `src/budget.zig` | draft rounds as the server asks for them, and how many guesses the target reads |
| `src/bill.zig` | memory for the server's admission |
| `src/fast/` | Metal kernels. A call outside a kernel's shapes takes the plain path |
| `src/declined.zig` | logs why a call took the plain path |
| `src/fixture.zig` | the packs the tests build: a tiny one, and one of the release's widths |

## Build and test

`zig build -Doptimize=ReleaseFast` builds the library, `zig build test` runs the tests that need no MLX, and
`zig build gpu-test -Dmlx-lib=<dir>` runs all of them against the server's MLX.
