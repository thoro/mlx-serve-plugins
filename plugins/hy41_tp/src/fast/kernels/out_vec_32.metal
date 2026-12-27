// out_vec_32: out_vec for one row whose read has 9 to 32 splits. Same words. As out_vec_8, with a lane for each split; the lanes behind the
// last one load nothing and add nothing. FULL: all 32 are there.
#pragma METAL fp contract(off)
constexpr int KEY = 192, VAL = 256, PER_HEAD = 448, LAT = 512, NR = VAL / PC / 8;
const int H = pm_shape[1];
static_assert(MAX_SPLITS == 32 && ROWS == 1 && PC == 8, "one row of up to 32 splits");
const int S = FULL ? MAX_SPLITS : pm_shape[2];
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

const int gi = h * VAL + v0 + (lane % NR);
const float gl = float(gate[gi]);
const float gy = 1.0f / (1.0f + metal::precise::exp(metal::abs(gl)));
const float factor = gl < 0.0f ? gy : 1.0f - gy;

if (sg == 0) {
  const float peak = lane < S ? pm[h*S+lane] : -INFINITY;
  const float mass = lane < S ? pl[h*S+lane] : 0.0f;
  float M = sink[h];
  #pragma clang loop unroll_count(4)
  for (ushort j = 0; j < S; ++j) M = metal::max(M, simd_shuffle(peak, j));
  const float e = mass > 0.0f ? metal::precise::exp(peak - M) : 0.0f;
  float total = metal::precise::exp(sink[h] - M);
  #pragma clang loop unroll_count(4)
  for (ushort j = 0; j < S; ++j)
    total = metal::fma(simd_shuffle(mass, j), simd_shuffle(e, j), total);
  if (lane < S) share[lane] = e / total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int u = tid; u < ROWS * (LAT / 4); u += 256) {
  const int m = u / (LAT / 4), d = u % (LAT / 4);
  const device float4* y = (const device float4*)pacc + (size_t(m) * H + h) * S * (LAT / 4) + d;
  float4 acc = float4(0.0f);

  #pragma clang loop unroll_count(4)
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
    const float weight = simd_shuffle(factor, ushort(j));
    if (lane == 0) {
      const size_t at = (size_t(m) * H + h) * VAL + v0 + j;
      out[at] = bfloat(v * weight);
    }
  }
}
