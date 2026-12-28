// out_vec_early: out_vec for one row whose read has many splits: 8, or up to 32. Same words. The gate's factors are made while the weights load.
// Up to 16 splits' sums are asked for before their weights are known, by all 256 threads, and the largest score is one reduction; the sums keep
// their order. A lane behind the last split loads nothing and adds nothing. FULL: all MAX_SPLITS are there.
#pragma METAL fp contract(off)
constexpr int KEY = 192, VAL = 256, PER_HEAD = 448, LAT = 512, NR = VAL / PC / 8;
const int H = pm_shape[1];
static_assert(MAX_SPLITS <= 32 && ROWS == 1 && PC == 8, "one row, a lane for each split");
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

constexpr int FIRST = MAX_SPLITS < 16 ? MAX_SPLITS : 16;
const device float2* y = (const device float2*)pacc + size_t(h) * S * (LAT / 2) + tid;
float2 ask[FIRST];
#pragma clang loop unroll(full)
for (int j = 0; j < FIRST; ++j) ask[j] = j < S ? y[j * (LAT / 2)] : float2(0.0f);
if (sg == 0) {
  const float peak = lane < S ? pm[h * S + lane] : -INFINITY;
  const float mass = lane < S ? pl[h * S + lane] : 0.0f;
  const float M = metal::max(sink[h], simd_max(peak));
  const float e = mass > 0.0f ? metal::precise::exp(peak - M) : 0.0f;
  float total = metal::precise::exp(sink[h] - M);
  #pragma clang loop unroll(full)
  for (int j = 0; j < MAX_SPLITS; ++j) total = j < S ? metal::fma(simd_shuffle(mass, ushort(j)), simd_shuffle(e, ushort(j)), total) : total;
  if (lane < S) share[lane] = e / total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float2 acc = float2(0.0f);
#pragma clang loop unroll(full)
for (int j = 0; j < MAX_SPLITS; ++j) if (j < S) acc = metal::fma(float2(share[j]), j < FIRST ? ask[j < FIRST ? j : 0] : y[j * (LAT / 2)], acc);
((threadgroup float2*)z)[tid] = acc;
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
