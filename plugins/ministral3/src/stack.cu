// One warp per head. The grid's x extent is the longest slot, including any padding.
const int t = blockIdx.x, slot = blockIdx.y;
const int h = threadIdx.x / 32, d = (threadIdx.x % 32) * 4;
const int len = slot == 0 ? a_shape[2] : slot == 1 ? b_shape[2] : slot == 2 ? c_shape[2] : e_shape[2];
const int dst = ((slot * 8 + h) * gridDim.x + t) * 128 + d;
if (t >= len) {
  *reinterpret_cast<uint2 *>(y + dst) = make_uint2(0, 0);
  return;
}
const auto *src = slot == 0 ? a : slot == 1 ? b : slot == 2 ? c : e;
const auto &stride = slot == 0 ? a_strides : slot == 1 ? b_strides : slot == 2 ? c_strides : e_strides;
src += h * stride[1] + t * stride[2] + d * stride[3];
if (stride[3] == 1 && ((size_t)src & 7) == 0) {
  *reinterpret_cast<uint2 *>(y + dst) = *reinterpret_cast<const uint2 *>(src);
} else {
#pragma unroll
  for (int i = 0; i < 4; ++i) y[dst + i] = src[i * stride[3]];
}
