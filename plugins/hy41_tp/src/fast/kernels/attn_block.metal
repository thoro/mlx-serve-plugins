// attn_block: attn_read's sums for a drafter's blocks. The rows of a block all read the same `n` rows of their user, in order, and then the
// block's own up to themselves, so 4 rows x 16 heads share each load of a key. A threadgroup is one tile of 128 keys for them: four
// simdgroups score 32 keys each, all sixteen own 32 columns of the sums.
// meta, 8 ints for each 4 rows of a block: {user, the first one's row in the call, how many there are, how many of the block come before them,
// n, 0, 0, 0}.
// own are the blocks' KV rows; pacc, pm and pl are attn_read's, in BF16.
constexpr int LAT = 512, WIDE = 576, BK = 128, ROWS = 4;
constexpr float SCALE = 0.0625f;

const int four = int(threadgroup_position_in_grid.y), sp = int(threadgroup_position_in_grid.z);
if (four >= meta_shape[0]) return;
const int head0 = int(threadgroup_position_in_grid.x) * 16;
const int H = q_shape[1], S = int(threadgroups_per_grid.z);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const int user = meta[8 * four], q0 = meta[8 * four + 1], held = meta[8 * four + 2], place = meta[8 * four + 3], n = meta[8 * four + 4];
const device bfloat* kv = user == 0 ? kv0 : user == 1 ? kv1 : user == 2 ? kv2 : user == 3 ? kv3
                        : user == 4 ? kv4 : user == 5 ? kv5 : user == 6 ? kv6 : user == 7 ? kv7
                        : user == 8 ? kv8 : user == 9 ? kv9 : user == 10 ? kv10 : user == 11 ? kv11
                        : user == 12 ? kv12 : user == 13 ? kv13 : user == 14 ? kv14 : kv15;
const int keys = n + place + held, t_lo = sp * BK, tile_keys = metal::min(keys - t_lo, int(BK));
// Key t of the rows; past the last one, that one.
auto krow = [&](int t) -> const device bfloat* {
  const int k = metal::min(t, keys - 1);
  return k < n ? kv + size_t(k) * WIDE : own + size_t(q0 - place + k - n) * WIDE;
};

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u, scorer = sg < 4u;
threadgroup float red_max[ROWS][4][16];
threadgroup float red_sum[ROWS][4][16];
threadgroup half weights[ROWS][BK / 16][32 * 8];

constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroup> qk_op;
auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto s0 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto s1 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto s2 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto s3 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
for (short e = 0; e < 16; ++e) {
  s0[e] = 0.0f;
  s1[e] = 0.0f;
  s2[e] = 0.0f;
  s3[e] = 0.0f;
}
// Scores of 32 keys in every row: one load of the keys for the four.
const int at = t_lo + int(sg) * 32;
if (scorer && at < keys) {
  const device bfloat* kr[2][2];
  for (short tn = 0; tn < 2; ++tn)
    for (short i = 0; i < 2; ++i) kr[tn][i] = krow(at + tn * 16 + fm + i * 8) + fn;
  const device bfloat* qr = q + (size_t(q0) * H + head0 + fm) * WIDE + fn;
  for (short kk = 0; kk < WIDE; kk += 16) {
    for (short tn = 0; tn < 2; ++tn)
      for (short i = 0; i < 2; ++i)
        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
    _Pragma("clang loop unroll(full)")
    for (short p = 0; p < ROWS; ++p) {
      if (p >= held) break;
      const device bfloat* own_q = qr + size_t(p) * H * WIDE + kk;
      for (short j = 0; j < 4; ++j) {
        qa[j] = own_q[j];
        qa[4 + j] = own_q[8 * WIDE + j];
      }
      if (p == 0) qk_op.run(qa, kb, s0);
      else if (p == 1) qk_op.run(qa, kb, s1);
      else if (p == 2) qk_op.run(qa, kb, s2);
      else qk_op.run(qa, kb, s3);
    }
  }
}
float sc[ROWS][16];
for (short e = 0; e < 16; ++e) {
  sc[0][e] = float(s0[e]) * SCALE;
  sc[1][e] = float(s1[e]) * SCALE;
  sc[2][e] = float(s2[e]) * SCALE;
  sc[3][e] = float(s3[e]) * SCALE;
}
// Whether row p reads key `tn, j` of this thread.
auto ok = [&](short p, short tn, short j) -> bool { return scorer && p < held && at + tn * 16 + fn + j <= n + place + p; };

for (short p = 0; p < ROWS; ++p)
  for (short i = 0; i < 2; ++i) {
    float m = -INFINITY;
    for (short tn = 0; tn < 2; ++tn)
      for (short j = 0; j < 4; ++j) m = ok(p, tn, j) ? metal::max(m, sc[p][tn * 8 + i * 4 + j]) : m;
    m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
    m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
    if (row_writer && scorer) red_max[p][sg][fm + 8 * i] = m;
  }
threadgroup_barrier(mem_flags::mem_threadgroup);

float top[ROWS][2];
for (short p = 0; p < ROWS; ++p) {
  float rs[2] = {0.0f, 0.0f};
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    top[p][i] = metal::max(metal::max(red_max[p][0][r], red_max[p][1][r]), metal::max(red_max[p][2][r], red_max[p][3][r]));
  }
  if (scorer) for (short tn = 0; tn < 2; ++tn) {
    vec<half, 8> w;
    for (short i = 0; i < 2; ++i)
      for (short j = 0; j < 4; ++j) {
        const float e = ok(p, tn, j) ? metal::fast::exp(sc[p][tn * 8 + i * 4 + j] - top[p][i]) : 0.0f;
        w[i * 4 + j] = half(e);
        rs[i] += e;
      }
    *(threadgroup vec<half, 8>*)(&weights[p][sg * 2 + tn][lane * 8]) = w;
  }
  for (short i = 0; i < 2; ++i) {
    rs[i] += simd_shuffle_xor(rs[i], ushort(1));
    rs[i] += simd_shuffle_xor(rs[i], ushort(8));
    if (row_writer && scorer) red_sum[p][sg][fm + 8 * i] = rs[i];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// The weighted sums of this simdgroup's columns, in every row.
constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_desc, execution_simdgroup> pv_op;
auto pa = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto vb = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
auto o0 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
auto o1 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
auto o2 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
auto o3 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
for (short e = 0; e < 16; ++e) {
  o0[e] = 0.0f;
  o1[e] = 0.0f;
  o2[e] = 0.0f;
  o3[e] = 0.0f;
}
for (short ks = 0; ks < (tile_keys + 15) / 16; ++ks) {
  const device bfloat* v0 = krow(t_lo + ks * 16 + fm) + sg * 32 + fn;
  const device bfloat* v1 = krow(t_lo + ks * 16 + fm + 8) + sg * 32 + fn;
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) {
      vb[tn * 8 + j] = v0[tn * 16 + j];
      vb[tn * 8 + 4 + j] = v1[tn * 16 + j];
    }
  _Pragma("clang loop unroll(full)")
  for (short p = 0; p < ROWS; ++p) {
    if (p >= held) break;
    const vec<half, 8> w = *(const threadgroup vec<half, 8>*)(&weights[p][ks][lane * 8]);
    for (short e = 0; e < 8; ++e) pa[e] = w[e];
    if (p == 0) pv_op.run(pa, vb, o0);
    else if (p == 1) pv_op.run(pa, vb, o1);
    else if (p == 2) pv_op.run(pa, vb, o2);
    else pv_op.run(pa, vb, o3);
  }
}
for (short p = 0; p < ROWS; ++p) {
  if (p >= held) break;
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    const size_t to = (size_t(q0 + p) * H + head0 + r) * S + sp;
    device bfloat* y = pacc + to * LAT + sg * 32 + fn;
    for (short tn = 0; tn < 2; ++tn)
      for (short j = 0; j < 4; ++j) {
        const short e = tn * 8 + i * 4 + j;
        y[tn * 16 + j] = bfloat(p == 0 ? float(o0[e]) : p == 1 ? float(o1[e]) : p == 2 ? float(o2[e]) : float(o3[e]));
      }
    if (sg == 0 && row_writer) {
      pm[to] = top[p][i];
      pl[to] = ((red_sum[p][0][r] + red_sum[p][1][r]) + red_sum[p][2][r]) + red_sum[p][3][r];
    }
  }
}
