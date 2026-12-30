// expert_words: for each scale and bias the word that holds both, or 0 where none does. Read back by the text that the products use.
const uint i = thread_position_in_grid.x;
const bfloat s = scales[i], b = biases[i];
const ushort had = as_type<ushort>(b);
const int e = int((had >> 7) & 255) - low[0];
const float parts = metal::rint(-float(b) / float(s));
ushort v = 0;
if (e >= 1 && e <= 15 && parts >= 1.0f && parts <= 15.0f) v = ushort((had & 0x8000) | (e << 11) | ((had & 127) << 4) | int(parts));
if (v != 0) {
  bfloat s2, b2;
  hy41tp_pair(v, ushort(low[0] << 7), s2, b2);
  if (as_type<ushort>(s2) != as_type<ushort>(s) || as_type<ushort>(b2) != had) v = 0;
}
out[i] = v;
