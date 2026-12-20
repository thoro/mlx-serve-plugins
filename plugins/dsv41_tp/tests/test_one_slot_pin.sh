#!/bin/bash
# test_one_slot_pin.sh <kit dir> <mlx lib dir> [base rev] [new rev]
# One request at a time gives the same logits, byte for byte, at both revisions: 07234cb is the one whose tokens matched the
# server's own pair on 2026-12-20. Builds each in a temporary folder; needs an M5 or later. LENS: the prompt lengths.
# At 2 to 7 ids 07234cb itself can differ from run to run (its wo_a launches share an arrival counter). If only those lengths
# differ, run again.
set -eu
here=$(cd "$(dirname "$0")" && pwd) repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
kit=$1 mlxlib=$2 base=${3:-07234cb} new=${4:-HEAD}
lens=${LENS:-1, 7, 16, 40, 97, 700}
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
new_rev=$(git -C "$repo" rev-parse "$new")
for rev in "$(git -C "$repo" rev-parse "$base")" "$new_rev"; do
  w=$out/$rev; mkdir -p "$w/.kit"; ln -s "$kit" "$w/.kit/kit"
  git -C "$repo" archive "$rev" plugins/dsv41_tp | tar xf - -C "$w"
  p=$w/plugins/dsv41_tp
  git -C "$repo" show "$new_rev:plugins/dsv41_tp/src/deepseek_v4/fixture.zig" > "$p/src/deepseek_v4/fixture.zig"
  cp "$here/one_slot.zig" "$p/src/one_slot.zig"
  if grep -q '^fn run(m: \*Model, slot: u32' "$p/plugin.zig"; then call='run(m, 1, ids, pos, .last_row, null)'; else call='run(m, ids, pos, .last_row, null)'; fi
  cat >> "$p/plugin.zig" <<ZIG

fn oneSlot(m: *Model, ids: []const u32, pos: usize) !A {
    return $call;
}

test "one-slot digest" {
    const one = @import("src/one_slot.zig");
    try one.digest("small", fixture.v41Files, config, loadModel, unload, oneSlot, &dist, &.{ $lens });
    try one.digest("release", fixture.v41ReleaseFiles, config, loadModel, unload, oneSlot, &dist, &.{ $lens });
}
ZIG
  sed -i.bak 's/b.addTest(.{ .root_module = m })/b.addTest(.{ .root_module = m, .filters = \&.{"one-slot digest"} })/' "$p/build.zig"
  (cd "$p" && zig build gpu-test ${ZIGFLAGS:-} -Dmlx-lib="$mlxlib" 2>&1) | grep -E "ONE-SLOT|error|panic" > "$out/$rev.txt" || true
  echo "== $rev"; cat "$out/$rev.txt"
done
a=$out/$(git -C "$repo" rev-parse "$base").txt b=$out/$new_rev.txt
want=$((2 * 2 * $(echo "$lens" | tr ',' '\n' | wc -l)))
if [ "$(grep -c ONE-SLOT "$a")" = "$want" ] && cmp -s "$a" "$b"; then echo "ONE-SLOT SAME ($want digests)"; else echo "ONE-SLOT DIFFERENT"; exit 1; fi
