//! DeepSeek-V4.1's decode kernels, one file a kernel: a layer's rows (up to
//! `max_rows`) in about ten dependent launches.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/decode.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;

pub const in_proj = @import("in_proj.zig");
pub const wq_b = @import("wq_b.zig");
pub const idx_score = @import("idx_score.zig");
pub const topk = @import("topk.zig");
pub const attn = @import("attn.zig");
pub const wo_a = @import("wo_a.zig");
pub const qmv_twin = @import("qmv_twin.zig");
pub const ffn_in = @import("ffn_in.zig");
pub const moe_fp4 = @import("moe_fp4.zig");

const A = mlx.mlx_array;

/// The most rows a decode kernel serves in one launch: a plain step or a short tail.
pub const max_rows = 6;
