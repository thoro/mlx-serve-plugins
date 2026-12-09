"""Copies mlx-serve SDK files into a plugin's src/, each marked `copied_from`, its imports rewired to the kit
(`@import("mlx_serve").<name>`) or to another copy. An import that is neither is reported, never guessed.
argv: <mlx-serve checkout> <commit> <plugin dir> <src path>... (paths relative to the checkout, e.g. src/sdk/bases/decoder.zig)"""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from kitmap import kit_map

root, commit, plugin, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
kmap = kit_map(root)
local = {os.path.normpath(p): os.path.basename(p) for p in paths}
os.makedirs(os.path.join(plugin, "src"), exist_ok=True)
unresolved = []
for p in paths:
    text = open(os.path.join(root, p)).read()
    def sub(m):
        imp = m.group(1)
        if imp in ("std", "builtin") or not imp.endswith(".zig"): return m.group(0)
        tgt = os.path.normpath(os.path.join(os.path.dirname(p), imp))
        if tgt in local: return f'@import("{local[tgt]}")'
        if tgt in kmap: return f'@import("mlx_serve").{kmap[tgt]}'
        unresolved.append((p, tgt)); return m.group(0)
    out = re.sub(r'@import\("([^"]+)"\)', sub, text)
    lines = out.split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("//!"): i += 1
    lines.insert(i, f"//! copied_from: mlx-serve {p} at {commit[:8]} (imports rewired to the plugin kit).")
    open(os.path.join(plugin, "src", local[os.path.normpath(p)]), "w").write("\n".join(lines))
for p, t in unresolved: print(f"UNRESOLVED {p} -> {t}")
print(f"copied {len(paths)} files, {len(unresolved)} unresolved imports")
