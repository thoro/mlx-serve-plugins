//! The Metal kernels of Hy4.1-flash and their launchers. Each launcher returns null where it does not serve a call, and the plain path in
//! MLX operations runs: that path is the reference of all of them.

pub const attn = @import("attn.zig");
pub const Packed = @import("launch.zig").Packed;

test {
    _ = attn;
    _ = @import("attn_test.zig");
}
