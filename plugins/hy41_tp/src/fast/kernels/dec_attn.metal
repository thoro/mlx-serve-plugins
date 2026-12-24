// dec_attn: decode attention over the KV rows, up to 16 users in one launch, on the matrix units. A threadgroup is one query
// row, 16 of its heads and one split of its keys. A row's keys are a run of its own (`count` rows from `first`, modulo `cap`:
// the window, or the open group's tokens), then the picked groups of GROUP tokens; split s holds keys CHUNK s to CHUNK (s + 1),
// whatever else the launch carries. Scores read a KV row's 576 numbers, the sums its first 512.
// meta, 8 ints a row: {user, first, count, cap, 0, 0, 0, 0}. A pick below zero is none.
// pacc is a split's unnormalised weighted sum, pm its largest score (-inf: no key) and pl its weight sum.
// copied_from: plugins/dsv41_tp/src/deepseek_v41/kernels/dec_attn.metal and dec_attn_users.metal; edits: KV rows of 576 numbers in
// one buffer a user, picks by group, a fixed key range a split, the scale of 256-wide heads.
constexpr int LAT = 512, WIDE = 576, BK = 128, PSG = 16;
constexpr float SCALE = 0.0625f;
// The 32-wide tiles of the sums a simdgroup owns.
constexpr int NPQ = LAT / 32 / PSG;

const int qi = int(threadgroup_position_in_grid.y), sp = int(threadgroup_position_in_grid.z);
const int head0 = int(threadgroup_position_in_grid.x) * 16;
const int H = int(threadgroups_per_grid.x) * 16, S = int(threadgroups_per_grid.z);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;

const int user = meta[8 * qi], first = meta[8 * qi + 1], count = meta[8 * qi + 2], cap = meta[8 * qi + 3];
const device bfloat* kv = user == 0 ? kv0 : user == 1 ? kv1 : user == 2 ? kv2 : user == 3 ? kv3
                        : user == 4 ? kv4 : user == 5 ? kv5 : user == 6 ? kv6 : user == 7 ? kv7
                        : user == 8 ? kv8 : user == 9 ? kv9 : user == 10 ? kv10 : user == 11 ? kv11
                        : user == 12 ? kv12 : user == 13 ? kv13 : user == 14 ? kv14 : kv15;
const int t_lo = sp * CHUNK;
const int tile_keys = metal::clamp(count + GROUPS * GROUP - t_lo, 0, CHUNK);

threadgroup int sel[BK];
threadgroup atomic_int found;
if (tid == 0) atomic_store_explicit(&found, 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int j = int(tid); j < BK; j += 32 * PSG) {
  int s = -1;
  if (j < tile_keys) {
    const int t = t_lo + j;
    if (t < count) {
      s = (first + t) % cap;
    } else if (GROUPS > 0) {
      const int k = t - count, id = picks[qi * GROUPS + k / GROUP];
      if (id >= 0) s = id * GROUP + k % GROUP;
    }
  }
  sel[j] = s;
  if (s >= 0) atomic_store_explicit(&found, 1, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (atomic_load_explicit(&found, memory_order_relaxed) == 0) {
  for (int e = int(tid); e < 16 * LAT; e += 32 * PSG) pacc[((size_t(qi) * H + head0 + e / LAT) * S + sp) * LAT + e % LAT] = 0.0f;
  if (tid < 16) {
    const size_t at = (size_t(qi) * H + head0 + int(tid)) * S + sp;
    pm[at] = -INFINITY;
    pl[at] = 0.0f;
  }
  return;
}

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u;
threadgroup float red_max[4][16];
threadgroup float red_sum[4][16];
threadgroup half p_hi[BK / 16][32 * 8];
threadgroup half p_lo[BK / 16][32 * 8];
auto krow = [&](int s) -> const device bfloat* { return kv + size_t(metal::max(s, 0)) * WIDE; };

constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroup> qk_op;
constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_desc, execution_simdgroup> pv_op;

// Scores of key quarter sg: 16 heads x 32 keys.
auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto sc = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
const bool scorer = sg < 4u;
if (scorer && int(sg) * 32 < tile_keys) {
  const device bfloat* qr0 = q + (size_t(qi) * H + head0 + fm) * WIDE + fn;
  const device bfloat* qr1 = qr0 + 8 * WIDE;
  const device bfloat* kr[2][2];
  for (short tn = 0; tn < 2; ++tn)
    for (short i = 0; i < 2; ++i) kr[tn][i] = krow(sel[sg * 32 + tn * 16 + fm + i * 8]) + fn;
  _Pragma("clang loop unroll_count(4)")
  for (short kk = 0; kk < WIDE; kk += 16) {
    for (short j = 0; j < 4; ++j) {
      qa[j] = qr0[kk + j];
      qa[4 + j] = qr1[kk + j];
    }
    for (short tn = 0; tn < 2; ++tn)
      for (short i = 0; i < 2; ++i)
        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
    qk_op.run(qa, kb, sc);
  }
}
bool ok[2][4];
for (short tn = 0; tn < 2; ++tn)
  for (short j = 0; j < 4; ++j) ok[tn][j] = scorer && sel[sg * 32 + tn * 16 + fn + j] >= 0;

float pmx[2];
for (short i = 0; i < 2; ++i) {
  float m = -INFINITY;
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) m = ok[tn][j] ? metal::max(m, float(sc[tn * 8 + i * 4 + j])) : m;
  m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
  m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
  pmx[i] = m;
}
if (row_writer && scorer) {
  red_max[sg][fm] = pmx[0];
  red_max[sg][fm + 8] = pmx[1];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float mn[2];
for (short i = 0; i < 2; ++i) {
  const int r = fm + i * 8;
  mn[i] = metal::max(metal::max(red_max[0][r], red_max[1][r]), metal::max(red_max[2][r], red_max[3][r])) * SCALE;
}
float rs[2] = {0.0f, 0.0f};
if (scorer) for (short tn = 0; tn < 2; ++tn) {
  // A weight enters the sums as two fp16 pieces, 22 bits of it.
  vec<half, 8> hi, lo;
  for (short i = 0; i < 2; ++i)
    for (short j = 0; j < 4; ++j) {
      const float e = ok[tn][j] ? metal::fast::exp(float(sc[tn * 8 + i * 4 + j]) * SCALE - mn[i]) : 0.0f;
      const half eh = half(e);
      hi[i * 4 + j] = eh;
      lo[i * 4 + j] = half(e - float(eh));
      rs[i] += e;
    }
  const int ks = sg * 2 + tn;
  *(threadgroup vec<half, 8>*)(&p_hi[ks][lane * 8]) = hi;
  *(threadgroup vec<half, 8>*)(&p_lo[ks][lane * 8]) = lo;
}
for (short i = 0; i < 2; ++i) {
  rs[i] += simd_shuffle_xor(rs[i], ushort(1));
  rs[i] += simd_shuffle_xor(rs[i], ushort(8));
}
if (row_writer && scorer) {
  red_sum[sg][fm] = rs[0];
  red_sum[sg][fm + 8] = rs[1];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// The weighted sum of this simdgroup's columns over the split's keys.
auto pa = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto pb = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto vb = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
static_assert(NPQ == 1, "a simdgroup owns one tile of 32 columns");
auto acc = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
for (short ks = 0; ks < (tile_keys + 15) / 16; ++ks) {
  const vec<half, 8> hi = *(const threadgroup vec<half, 8>*)(&p_hi[ks][lane * 8]);
  const vec<half, 8> lo = *(const threadgroup vec<half, 8>*)(&p_lo[ks][lane * 8]);
  for (short e = 0; e < 8; ++e) {
    pa[e] = hi[e];
    pb[e] = lo[e];
  }
  const device bfloat* v0 = krow(sel[ks * 16 + fm]) + sg * 32 + fn;
  const device bfloat* v1 = krow(sel[ks * 16 + fm + 8]) + sg * 32 + fn;
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) {
      vb[tn * 8 + j] = v0[tn * 16 + j];
      vb[tn * 8 + 4 + j] = v1[tn * 16 + j];
    }
  pv_op.run(pa, vb, acc);
  pv_op.run(pb, vb, acc);
}
for (short i = 0; i < 2; ++i) {
  const int r = fm + i * 8;
  const size_t at = (size_t(qi) * H + head0 + r) * S + sp;
  device float* orow = pacc + at * LAT + sg * 32 + fn;
  for (short tn = 0; tn < 2; ++tn) {
    const short e = tn * 8 + i * 4;
    *(device float4*)(orow + tn * 16) = float4(acc[e], acc[e + 1], acc[e + 2], acc[e + 3]);
  }
  if (sg == 0 && row_writer) {
    pm[at] = mn[i];
    pl[at] = ((red_sum[0][r] + red_sum[1][r]) + red_sum[2][r]) + red_sum[3][r];
  }
}
