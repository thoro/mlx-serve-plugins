// attn_out for 1 to 4 rows on the vector units: attn_read's splits joined, each head's latent sum turned into its 256 values and gated.
// A threadgroup is one head and 256 / PC of its values, 8 simdgroups of NR values each; a lane reads 16 inputs of a value at once.
#pragma METAL fp contract(off)
constexpr int KEY = 192, VAL = 256, PER_HEAD = 448, LAT = 512, NR = VAL / PC / 8;
const int H = pm_shape[1], S = pm_shape[2];
const int part = int(threadgroup_position_in_grid.x), h = int(threadgroup_position_in_grid.y);
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), tid = int(thread_index_in_threadgroup);
threadgroup float share[ROWS * MAX_SPLITS];
threadgroup float4 z[ROWS * (LAT / 4)];

// The weights are asked for before the splits are joined.
const int v0 = part * (VAL / PC) + sg * NR;
const size_t w0 = size_t(h) * PER_HEAD + KEY + v0;
const device uint4* cp = (const device uint4*)w + w0 * (LAT / 16) + lane;
uint4 c[NR];
float sc[NR], bi[NR];
_Pragma("clang loop unroll(full)")
for (int j = 0; j < NR; ++j) {
  c[j] = cp[j * (LAT / 16)];
  sc[j] = float(s[(w0 + j) * (LAT / 64) + lane / 4]);
  bi[j] = float(b[(w0 + j) * (LAT / 64) + lane / 4]);
}
if (tid < ROWS) {
  const size_t at = (size_t(tid) * H + h) * S;
  float M = sink[h];
  for (int j = 0; j < S; ++j) M = metal::max(M, pm[at + j]);
  float total = metal::precise::exp(sink[h] - M);
  float e[MAX_SPLITS];
  for (int j = 0; j < S; ++j) {
    e[j] = pl[at + j] > 0.0f ? metal::precise::exp(pm[at + j] - M) : 0.0f;
    total = metal::fma(pl[at + j], e[j], total);
  }
  for (int j = 0; j < S; ++j) share[tid * MAX_SPLITS + j] = e[j] / total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int u = tid; u < ROWS * (LAT / 4); u += 256) {
  const int m = u / (LAT / 4), d = u % (LAT / 4);
  const device float4* y = (const device float4*)pacc + (size_t(m) * H + h) * S * (LAT / 4) + d;
  float4 acc = float4(0.0f);
  for (int j = 0; j < S; ++j) acc = metal::fma(float4(share[m * MAX_SPLITS + j]), y[j * (LAT / 4)], acc);
  z[u] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int m = 0; m < ROWS; ++m) {
  float4 zl[4];
  for (int k = 0; k < 4; ++k) zl[k] = z[m * (LAT / 4) + lane * 4 + k];
  const float4 z4 = (zl[0] + zl[1]) + (zl[2] + zl[3]);
  const float zs = (z4[0] + z4[1]) + (z4[2] + z4[3]);
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < NR; ++j) {
    float4 d = float4(0.0f);
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < 4; ++k) {
      const uint q = c[j][k];
      d = metal::fma(zl[k], float4(float(q & 255u), float((q >> 8) & 255u), float((q >> 16) & 255u), float(q >> 24)), d);
    }
    const float v = metal::simd_sum(metal::fma(sc[j], (d[0] + d[1]) + (d[2] + d[3]), bi[j] * zs));
    if (lane == 0) {
      const size_t at = (size_t(m) * H + h) * VAL + v0 + j;
      const float l = float(gate[at]), y = 1.0f / (1.0f + metal::precise::exp(metal::abs(l)));
      out[at] = bfloat(v * (l < 0.0f ? y : 1.0f - y));
    }
  }
}
