"""Aggregate protocol.py output: mean (SE over repeats) per data x mode x method x scoring."""
import json
import sys
from collections import defaultdict

import numpy as np

rows = []
for path in sys.argv[1:]:
    for line in open(path):
        line = line.strip()
        if line.startswith("{") and '"error"' not in line:
            rows.append(json.loads(line))
acc = defaultdict(list)
for r in rows:
    for meth in ("shrec", "pca", "null"):
        for sc, v in r[meth].items():
            acc[(r["tag"], r["data"], r["mode"], meth, sc)].append(v)
keys = sorted({k[:3] for k in acc})
print("| version | data | mode | n | method | zero | text (abs lag <= 0.3T) | repo | repo_r |")
print("|---|---|---|---|---|---|---|---|---|")
for tag, data, mode in keys:
    for meth in ("shrec", "pca", "null"):
        cells = []
        for sc in ("zero", "text", "repo", "repo_r"):
            v = np.array(acc[(tag, data, mode, meth, sc)])
            cells.append(f"{v.mean():.2f}" + (f" ± {v.std(ddof=1) / np.sqrt(len(v)):.2f}" if len(v) > 1 else ""))
        n = len(acc[(tag, data, mode, meth, 'zero')])
        print(f"| {tag} | {data} | {mode} | {n} | {meth} | " + " | ".join(cells) + " |")
