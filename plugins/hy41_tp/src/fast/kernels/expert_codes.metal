// expert_codes: one of the two products of a prompt's routed experts over their sorted slots, from a 4-bit bank that `inBlocks` laid out (32 rows
// of 64 inputs in 1 KB, their 32 scales and biases together). The matrix unit reads the packed codes itself: for every 64 inputs
// sum_k x_k (s c_k + b) = s (x . c) + b sum_k x_k. No weight is unpacked, no thread waits for another, and a slot's words hang on nothing but it.
// A SIMD group makes 16 slots of one expert by 64 numbers; the groups of a tile lie side by side, so they read the same codes together.
// GATED: slot s has the latent row rmap[s] of x [R, 1, K], w holds an expert's N gate rows and then its N up rows, and y [S, 1, N] takes
// silu(min(gate, l)) * clamp(up, -l, l). Else x [S, 1, K] holds a row a slot, and w N rows an expert.
// WORDS: scale and bias come from one word (expert_words.zig), or from the two arrays where that is 0, if any is (APART).
constexpr int GS = 64, KG = K / GS, WIDE = GATED ? 2 * N : N;
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
if (tile >= tile_count[0]) return;
const uint4 at = ((const device uint4*)tiles)[tile];  // first slot, expert, slots
const int column = int(threadgroup_position_in_grid.x) / DEEP;
const int r0 = 16 * (int(threadgroup_position_in_grid.x) % DEEP * TALL + int(simdgroup_index_in_threadgroup)), held = int(at.z) - r0;
if (held <= 0) return;
// The unit's tile: numbers 0 to 3 and 8 to 11 of a lane are slot fm's, the others slot fm + 8's.
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const int n0 = column * (GATED ? 32 : 64);
const size_t first = size_t(at.y) * WIDE + n0;
const device bfloat* xr[2];
for (int h = 0; h < 2; ++h) {
  const uint r = at.x + uint(r0 + min(int(fm) + 8 * h, held - 1));
  xr[h] = x + size_t(GATED ? rmap[r] : r) * K + fn;
}
constexpr auto how = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<how, execution_simdgroup> op;
float C[2][16];
for (int t = 0; t < 2; ++t) for (int e = 0; e < 16; ++e) C[t][e] = 0.0f;
for (int g = 0; g < KG; ++g) {
  vec<bfloat, 4> v[2][4];
  float sum[2];
#pragma clang loop unroll(full)
  for (int h = 0; h < 2; ++h) {
    float s4 = 0.0f;
#pragma clang loop unroll(full)
    for (int d = 0; d < 4; ++d) {
      v[h][d] = *(const device vec<bfloat, 4>*)(xr[h] + g * GS + 16 * d);
      const float4 f = float4(v[h][d]);
      s4 += (f.x + f.y) + (f.z + f.w);
    }
    // The four lanes of a slot add the same pairs, so all hold the same word.
    s4 += simd_shuffle_xor(s4, ushort(1));
    s4 += simd_shuffle_xor(s4, ushort(8));
    sum[h] = s4;
  }
#pragma clang loop unroll(full)
  for (int t = 0; t < 2; ++t) {
    const size_t w0 = first + t * (GATED ? N : 32);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> codes((device uchar*)w + w0 * (K / 2) + g * 1024, dextents<int32_t, 2>(GS, 32));
    auto b0 = codes.slice(0, 0);
    auto b1 = codes.slice(32, 0);
    auto a = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
    auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, decltype(b0), float>();
    P[0] = 0.0f; P[1] = 0.0f; P[2] = 0.0f; P[3] = 0.0f; P[4] = 0.0f; P[5] = 0.0f; P[6] = 0.0f; P[7] = 0.0f; P[8] = 0.0f; P[9] = 0.0f; P[10] = 0.0f; P[11] = 0.0f; P[12] = 0.0f; P[13] = 0.0f; P[14] = 0.0f; P[15] = 0.0f;
    a[0] = v[0][0][0];
    a[1] = v[0][0][1];
    a[2] = v[0][0][2];
    a[3] = v[0][0][3];
    a[4] = v[1][0][0];
    a[5] = v[1][0][1];
    a[6] = v[1][0][2];
    a[7] = v[1][0][3];
    a[8] = v[0][1][0];
    a[9] = v[0][1][1];
    a[10] = v[0][1][2];
    a[11] = v[0][1][3];
    a[12] = v[1][1][0];
    a[13] = v[1][1][1];
    a[14] = v[1][1][2];
    a[15] = v[1][1][3];
    op.run(a, b0, P);
    a[0] = v[0][2][0];
    a[1] = v[0][2][1];
    a[2] = v[0][2][2];
    a[3] = v[0][2][3];
    a[4] = v[1][2][0];
    a[5] = v[1][2][1];
    a[6] = v[1][2][2];
    a[7] = v[1][2][3];
    a[8] = v[0][3][0];
    a[9] = v[0][3][1];
    a[10] = v[0][3][2];
    a[11] = v[0][3][3];
    a[12] = v[1][3][0];
    a[13] = v[1][3][1];
    a[14] = v[1][3][2];
    a[15] = v[1][3][3];
    op.run(a, b1, P);
#pragma clang loop unroll(full)
    for (int f = 0; f < 2; ++f) {
      const size_t to = w0 * KG + g * 32 + fn + 16 * f;
      float4 sc, bi;
      if constexpr (WORDS) {
        const ushort4 word = *(const device ushort4*)(words + to);
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          bfloat scale, bias;
          if (APART && word[j] == 0) {
            scale = scales[to + j];
            bias = biases[to + j];
          } else hy41tp_pair(word[j], ushort(low[0] << 7), scale, bias);
          sc[j] = float(scale);
          bi[j] = float(bias);
        }
      } else {
        sc = float4(*(const device vec<bfloat, 4>*)(scales + to));
        bi = float4(*(const device vec<bfloat, 4>*)(biases + to));
      }
#pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h)
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          const int e = f * 8 + h * 4 + j;
          C[t][e] = fma(sc[j], P[e], fma(bi[j], sum[h], C[t][e]));
        }
    }
  }
}
#pragma clang loop unroll(full)
for (int h = 0; h < 2; ++h) {
  if (fm + 8 * h >= held) continue;
  device bfloat* yr = y + size_t(at.x + uint(r0 + fm + 8 * h)) * N + n0 + fn;
#pragma clang loop unroll(full)
  for (int f = 0; f < 2; ++f) {
    if constexpr (GATED) {
      vec<bfloat, 4> o;
#pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        bfloat a = bfloat(C[0][f * 8 + h * 4 + j]), u = bfloat(C[1][f * 8 + h * 4 + j]);
        a = a > bfloat(LIMIT) ? bfloat(LIMIT) : a;
        u = u < bfloat(-LIMIT) ? bfloat(-LIMIT) : u;
        u = u > bfloat(LIMIT) ? bfloat(LIMIT) : u;
        a = bfloat(a * sigtab[as_type<ushort>(a)]);
        o[j] = bfloat(a * u);
      }
      *(device vec<bfloat, 4>*)(yr + 16 * f) = o;
    } else {
#pragma clang loop unroll(full)
      for (int t = 0; t < 2; ++t) {
        vec<bfloat, 4> o;
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) o[j] = bfloat(C[t][f * 8 + h * 4 + j]);
        *(device vec<bfloat, 4>*)(yr + 32 * t + 16 * f) = o;
      }
    }
  }
}
