#!/usr/bin/env python3
"""Copy of the generated model with `probe!(name);` after every top-level `let name = ...;`
in each forward(), for conmamba-devtools/src/bin/backend_diff.rs.

usage: instrument_probes.py crates/conmamba/src/generated/conmamba.rs OUT.rs
"""
import re, sys
src, dst = sys.argv[1:3]
out, in_forward, pending, depth = [], False, None, 0
let_re = re.compile(r"^        let (\w+)\b")
for line in open(src).read().split("\n"):
    out.append(line)
    if re.match(r"^    pub fn forward\(", line):
        in_forward = True
        continue
    if in_forward and line == "    }":
        in_forward = False
        continue
    if not in_forward:
        continue
    if pending is None:
        m = let_re.match(line)
        if not m:
            continue
        pending, depth = m.group(1), 0
    depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
    if depth == 0 and line.rstrip().endswith(";"):
        out.append(f"        probe!({pending});")
        pending = None
open(dst, "w").write("\n".join(out))
print(sum(1 for l in out if "probe!(" in l), "probes")
