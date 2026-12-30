#include <metal_tensor>
namespace omlx_gqmm {
// A tile of BM rows by BN outputs and BK inputs for the kit's weight loader, whose own `Geo` has 64 outputs.
template <int BM, int BN, int BK>
struct Team {
  STEEL_CONST int kBM = BM;
  STEEL_CONST int kBK = BK;
  STEEL_CONST int kThreads = BM / 32 * BN;
  STEEL_CONST int kLT = (kThreads & (kThreads - 1)) == 0 ? kThreads : 256;
  STEEL_CONST int kVPT = BN * BK / kLT;
  STEEL_CONST int kTPR = BK / kVPT;
  static_assert(kTPR >= 1 && kTPR * kVPT == BK, "loader split");
};

// 32 inputs of 16 rows times 32 rows of an unpacked weight tile, both in threadgroup memory, PITCH numbers apart, added to `c0` and `c1`: one call with
// the inputs in the order that two calls of 16 have.
template <int PITCH>
METAL_FUNC void held_rows(thread metal::vec<float, 8>& c0, thread metal::vec<float, 8>& c1, const threadgroup bfloat* rows, const threadgroup bfloat* part) {
  using Two = metal::dextents<int, 2>;
  using Held = tensor<threadgroup bfloat, Two, metal::tensor_inline>;
  constexpr auto how = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<how, metal::execution_simdgroup> op;
  Held a_all((threadgroup bfloat*)rows, Two(32, 16), metal::array<int, 2>{1, PITCH});
  Held b_all((threadgroup bfloat*)part, Two(32, 32), metal::array<int, 2>{1, PITCH});
  auto a = a_all.template slice<32, 16>(0, 0);
  auto b = b_all.template slice<32, 32>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c[i] = c0[i]; c[8 + i] = c1[i]; }
  op.run(a, b, c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c0[i] = c[i]; c1[i] = c[8 + i]; }
}
} // namespace omlx_gqmm
