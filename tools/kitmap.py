"""Maps every file src/kit.zig exports to its expression under @import("mlx_serve") (e.g. kit.bases.blocks.linear)."""
import os, re, sys

def kit_map(kit_root):
    text = open(os.path.join(kit_root, "src/kit.zig")).read()
    out, stack = {}, []
    for line in text.split("\n"):
        s = line.strip()
        m = re.match(r'pub const (\w+) = struct \{', s)
        if m:
            stack.append(m.group(1)); continue
        m = re.match(r'pub const (\w+) = @import\("([^"]+)"\)(\.\w+)?;', s)
        if m:
            name, path, member = m.groups()
            if not member:
                out[os.path.normpath(os.path.join("src", path))] = ".".join(stack + [name])
            continue
        if s.startswith("};") and stack:
            stack.pop()
    return out

if __name__ == "__main__":
    for k, v in sorted(kit_map(sys.argv[1]).items()):
        print(f"{k:56s} kit.{v}")
