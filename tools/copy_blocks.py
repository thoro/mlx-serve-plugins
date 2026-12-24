"""Copies mlx-serve SDK files into a plugin's src/, each marked `copied_from`, its imports rewired to the kit
(`@import("mlx_serve").<name>`) or to another copy. An import that is neither is reported, never guessed.
argv: <mlx-serve checkout> <commit> <plugin dir> [--tree <dir>] <src path>... (paths relative to the checkout, e.g.
src/sdk/bases/decoder.zig). Files land flat in src/ by their base name; with `--tree`, a file under <dir> keeps its path
below <dir> (src/plugins/x/decode/a.zig with `--tree src/plugins/x` lands in src/decode/a.zig), so two files of one
name in different folders do not collide."""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from kitmap import kit_map

root, commit, plugin, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
tree = None
if paths[:1] == ["--tree"]:
    tree, paths = os.path.normpath(paths[1]), paths[2:]
kmap = kit_map(root)

def dest(p):
    p = os.path.normpath(p)
    if tree and p.startswith(tree + os.sep): return os.path.relpath(p, tree)
    return os.path.basename(p)

local = {os.path.normpath(p): dest(p) for p in paths}
unresolved = []
for p in paths:
    text = open(os.path.join(root, p)).read()
    here = os.path.dirname(local[os.path.normpath(p)])
    def sub(m):
        imp = m.group(1)
        if imp in ("std", "builtin") or not imp.endswith(".zig"): return m.group(0)
        tgt = os.path.normpath(os.path.join(os.path.dirname(p), imp))
        if tgt in local: return f'@import("{os.path.relpath(local[tgt], here or ".")}")'
        if tgt in kmap: return f'@import("mlx_serve").{kmap[tgt]}'
        unresolved.append((p, tgt)); return m.group(0)
    out = re.sub(r'@import\("([^"]+)"\)', sub, text)
    lines = out.split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("//!"): i += 1
    lines.insert(i, f"//! copied_from: mlx-serve {p} at {commit[:8]} (imports rewired to the plugin kit).")
    out_path = os.path.join(plugin, "src", local[os.path.normpath(p)])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w").write("\n".join(lines))
for p, t in unresolved: print(f"UNRESOLVED {p} -> {t}")
print(f"copied {len(paths)} files, {len(unresolved)} unresolved imports")
