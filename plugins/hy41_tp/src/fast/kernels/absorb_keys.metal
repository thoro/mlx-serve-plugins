// The weights carry their scales, so the query goes as it lies, in one piece.
threadgroup bfloat4 storage[16 * KEY / 4];
threadgroup bfloat* piece = (threadgroup bfloat*)storage;
for (int i = tid; i < 16 * KEY / 4; i += 64) {
  const int m = r0 + i / (KEY / 4);
  const size_t at = size_t(m) * HQ + h * HEAD + (i % (KEY / 4)) * 4;
  storage[i] = m < R ? ((const device bfloat4*)q)[at / 4] : bfloat4(bfloat(0));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
