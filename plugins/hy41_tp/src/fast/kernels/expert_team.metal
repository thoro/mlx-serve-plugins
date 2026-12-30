// A prompt's sorted experts with few rows each: a tile of BM rows by 128 outputs a group, 64 inputs a step. Its rows are read once into threadgroup
// memory and the four SIMD groups beside one another take them from there; the kit's launch reads them again for every 32 outputs. Weights and rows of
// the next step are fetched before the products of this one. Order of the inputs and roundings are those of the kit's launch, so its words are.
// GATED: an expert's gate rows, then its up rows, the prompt's rows by `rmap`. Else the rows lie sorted.
using namespace omlx_gqmm;
constexpr int STEP = 64, COLS = 128, PITCH = STEP + 8, SIDE = COLS / 32, WIDE = GATED ? 2 * N : N;
using Q = AffineQ<bfloat, 64, 4>;
using G = Team<BM, COLS, STEP>;
threadgroup bfloat ws[COLS * PITCH];
threadgroup bfloat xs[BM * PITCH];
const uint wide = uint(WIDE / COLS);
const uint t = GX > 0 ? threadgroup_position_in_grid.y / wide * GX + threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const int column = int(GX > 0 ? threadgroup_position_in_grid.y % wide : threadgroup_position_in_grid.x) * COLS;
if (t >= tile_count[0]) return;
const uint4 tile = ((const device uint4*)tiles)[t];
const uint thread_at = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup;
const bool loads = thread_at < uint(G::kLT);
const int n0 = GATED ? column / 2 : column;
const size_t row0 = size_t(tile.y) * WIDE + n0;
Q gate{scales, biases}, up{scales, biases};
gate.advance(row0 * (K / 64));
const size_t row1 = GATED ? row0 + N : row0;
up.advance(row1 * (K / 64));
const device uchar* codes = (const device uchar*)w;
TileLoader<Q, G, GATED> loader(codes + row0 * (K / 2), codes + row1 * (K / 2), K, gate, up, loads ? thread_at : 0);

// This thread's 16 inputs of one of the tile's rows.
const uint row_at = thread_at / (STEP / 16), inputs_at = thread_at % (STEP / 16) * 16;
const bool holds = row_at < tile.z;
const uint slot_at = tile.x + min(row_at, tile.z - 1);
const device bfloat* row_from = x + size_t(GATED ? rmap[slot_at] : slot_at) * K + inputs_at;
threadgroup bfloat* row_to = xs + row_at * PITCH + inputs_at;
vec<bfloat, 4> row[4];

// This SIMD group's 32 rows by 32 outputs.
const int m0 = kSM * int(simdgroup_index_in_threadgroup / SIDE), n1 = kSN * int(simdgroup_index_in_threadgroup % SIDE);
const int held = min(int(kSM), int(tile.z) - m0);
NAXTile<float, kTM, kTN> sums;
sums.clear();
dispatch_bool(held > 16, [&](auto two) {
  if (loads) loader.fetch(0);
  if (holds) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 4; i++) row[i] = *(const device vec<bfloat, 4>*)(row_from + i * 4);
  }
  for (int k = 0; k < K; k += STEP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loads) loader.store(ws);
    if (holds) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) *(threadgroup vec<bfloat, 4>*)(row_to + i * 4) = row[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k + STEP < K) {
      if (loads) loader.fetch(k / STEP + 1);
      if (holds) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; i++) row[i] = *(const device vec<bfloat, 4>*)(row_from + k + STEP + i * 4);
      }
    }
    if (held <= 0) continue;
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < STEP; d += kSK) {
      const threadgroup bfloat* part = ws + n1 * PITCH + d;
      held_rows<PITCH>(sums.frag_at(0, 0), sums.frag_at(0, 1), xs + m0 * PITCH + d, part);
      if constexpr (decltype(two)::value) held_rows<PITCH>(sums.frag_at(1, 0), sums.frag_at(1, 1), xs + (m0 + 16) * PITCH + d, part);
    }
  }
});
if (held <= 0) return;
device bfloat* to = y + size_t(tile.x + m0) * N + n0;
if constexpr (GATED) {
  store_act<bfloat, LIMIT + 1, 0, false>(sums, to + n1 / 2, N, held, sigtab, sigtab, sigtab, tile.y);
} else if (held == kSM) {
  sums.store(to + n1, N);
} else {
  sums.store_safe(to + n1, N, short2(kSN, short(held)));
}
