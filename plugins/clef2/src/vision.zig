//! copied_from: src/host/media/decode.zig@e64c777a
const std = @import("std");
const kit = @import("mlx_serve");
const qwen = kit.vision.qwen_vision;
const Allocator = std.mem.Allocator;

extern "c" fn stbi_load_from_memory([*]const u8, c_int, *c_int, *c_int, *c_int, c_int) ?[*]u8;
extern "c" fn stbi_image_free(?*anyopaque) void;
extern "c" fn WebPDecodeRGB([*]const u8, usize, *c_int, *c_int) ?[*]u8;
extern "c" fn WebPFree(?*anyopaque) void;

pub const ImageData = struct { pixels: []f32, grid_h: u32, grid_w: u32 };
pub const Config = struct {
    image_token_id: u32 = 0,
    video_token_id: u32 = 0,
    vision_start_token_id: u32 = 0,
    vision_end_token_id: u32 = 0,
    vision_config: ?struct {
        depth: u32,
        hidden_size: u32,
        num_heads: u32,
        num_position_embeddings: u32,
        out_hidden_size: u32,
        patch_size: u32,
        temporal_patch_size: u32,
        spatial_merge_size: u32,
    } = null,

    pub fn geometry(self: Config, hidden: u32) !qwen.QwenVision.Geometry {
        const c = self.vision_config orelse return error.ClefNoVision;
        if (c.depth != 27 or c.hidden_size != 1152 or c.num_heads != 16 or c.num_position_embeddings != 2304 or
            c.out_hidden_size != hidden or c.patch_size != patch or c.temporal_patch_size != temporal or c.spatial_merge_size != merge or
            self.image_token_id == 0 or self.vision_start_token_id == 0 or self.vision_end_token_id == 0) return error.ClefUnsupportedVision;
        return .{ .depth = c.depth, .hidden = c.hidden_size, .heads = c.num_heads, .head_dim = c.hidden_size / c.num_heads, .num_pos_emb = c.num_position_embeddings, .out_hidden = hidden, .patch = patch, .temporal_patch = temporal, .merge = merge };
    }
};

pub const patch = 16;
pub const temporal = 2;
pub const merge = 2;

pub fn keep(_: *const anyopaque, name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.visual.");
}

pub fn decode(a: Allocator, input: []const u8) !ImageData {
    if (std.mem.startsWith(u8, input, "http:") or std.mem.startsWith(u8, input, "https:")) return error.ClefImageUrlUnsupported;
    const raw = if (std.mem.startsWith(u8, input, "data:")) blk: {
        const sep = std.mem.indexOf(u8, input, ";base64,") orelse return error.ClefBadImages;
        if (std.mem.eql(u8, input[0..sep], "data:image/x-mlx-pixels")) return error.ClefBadImages;
        break :blk input[sep + 8 ..];
    } else input;
    const decoder = std.base64.standard.Decoder;
    const len = decoder.calcSizeForSlice(raw) catch return error.ClefBadImages;
    if (len == 0 or len > std.math.maxInt(c_int)) return error.ClefBadImages;
    const data = try a.alloc(u8, len);
    defer a.free(data);
    decoder.decode(data, raw) catch return error.ClefBadImages;
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    // The release processor discards alpha without compositing.
    const stb = stbi_load_from_memory(data.ptr, @intCast(len), &w, &h, &channels, 3);
    const rgb = stb orelse WebPDecodeRGB(data.ptr, len, &w, &h) orelse return error.ClefBadImages;
    defer if (stb != null) stbi_image_free(rgb) else WebPFree(rgb);
    if (w <= 0 or h <= 0) return error.ClefBadImages;
    const width: u32 = @intCast(w);
    const height: u32 = @intCast(h);
    const bounds = qwen.effectivePixelBounds(65536, 16777216);
    const r = qwen.smartResizeImage(height, width, patch * merge, bounds.min, bounds.max);
    if (r.h == 0 or r.w == 0 or @as(u64, r.h) * r.w > bounds.max) return error.ClefBadImages;
    const chw = try a.alloc(f32, 3 * r.h * r.w);
    defer a.free(chw);
    try qwen.resizeRgbNormalizedChw(a, chw, rgb[0 .. @as(usize, height) * width * 3], height, width, r.h, r.w, .bicubic);
    const pixels = try a.alloc(f32, chw.len * temporal);
    qwen.buildPixelValues(pixels, chw, 3, r.h, r.w, patch, temporal, merge);
    return .{ .pixels = pixels, .grid_h = r.h / patch, .grid_w = r.w / patch };
}
