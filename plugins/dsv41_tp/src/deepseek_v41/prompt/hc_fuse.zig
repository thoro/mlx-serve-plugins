//! A wide prompt layer's hyper-connection stages with fewer passes over the stream (`[L, hc, D]`, 671 MB of bf16 at 16K
//! rows).
//!
//! Unfused, the model runs each side's stage as separate kernels. The attention side: hc_mix (the 24 mixes of
//! every row) reads the stream, then hc_norm (the split, and the collapse of the stream with the previous mix
//! rms-normed) reads it again. The FFN side: the hc expand writes the new
//! stream x1 (the x1 region), hc_mix reads it, hc_norm reads it again. Fused: the attention side's mixes and norm are one launch, `kernels/hc_mix_norm.metal`, its mix threadgroups hc_mix's statements and
//! each row group's norm threadgroup hc_norm's (it runs beside the row group's mix threadgroups, which read the same
//! rows); the FFN side's expand and norm are one launch, `kernels/hc_expand_norm.metal` (one threadgroup a row: each
//! thread expands its columns of every copy with the expand's fmas and collapses them from its registers), hc_mix then
//! reads the new stream; both sides take the split from the mixes after (hc_split, the decode stage's own kernel:
//! hc_norm's split statements). The same reductions: every sum over the same threads (`hc_tg`), the same simd sums, the
//! same partials in the same order; a GPU that runs a fused kernel at fewer threads than `hc_tg` refuses it by name at
//! load (the stock kernels serve).
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/hc_fuse.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;

/// The attention side's launch (hc_mix's threadgroups, then each row group's hc_norm threadgroup).
pub const mix_norm_source = kernelSource("plugins/deepseek_v41/kernels/hc_mix_norm.metal");
/// The FFN side's launch.
pub const expand_norm_source = kernelSource("plugins/deepseek_v41/kernels/hc_expand_norm.metal");
