"""動的回路の待ち時間と、待ち時間を揃えた対照の F を並べる図。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = Path(sys.argv[1]); out = Path(sys.argv[2])
tim = json.loads((run / "timing.json").read_text())
pts = json.loads((run / "summary.json").read_text())["points"]
hold = {}
for t in tim:
    hold[(t["mode"], t["wait_dt"], t["n_swaps"])] = t["alice_hold_us"]

fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.0))
ns = sorted(n for (m, w, n) in hold if m == "dyn")
ax[0].plot(ns, [hold[("dyn", 0, n)] for n in ns], "s-", color="C3", label="dynamic circuit")
ax[0].axhline(hold[("post", 0, 1)], color="C0", ls="--", label="post-processing")
ax[0].set_xlabel("number of swaps n"); ax[0].set_ylabel("end-qubit hold time [µs]")
ax[0].set_title("How long the end qubits wait"); ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_ylim(0, None)

for n, c in ((1, "C0"), (8, "C1"), (24, "C2")):
    xs, ys, es = [], [], []
    for w in (0, 384, 1536):
        k = f"wait_{w}_{n}"
        if k in pts:
            xs.append(hold[("wait", w, n)]); ys.append(pts[k]["F"]); es.append(pts[k]["F_err"])
    ax[1].errorbar(xs, ys, yerr=es, fmt="^-", color=c, capsize=3, label=f"n={n}: wait control")
    d = pts.get(f"dyn_0_{n}")
    if d:
        ax[1].errorbar([hold[("dyn", 0, n)]], [d["F"]], yerr=[d["F_err"]], fmt="s", color=c, mec="k", ms=8,
                       capsize=3, label=f"n={n}: dynamic circuit")
    p = pts.get(f"post_0_{n}")
    if p:
        ax[1].errorbar([hold[("post", 0, n)]], [p["F"]], yerr=[p["F_err"]], fmt="o", color=c, mfc="white", ms=7,
                       capsize=3, label=f"n={n}: post-processing")
ax[1].set_xlabel("end-qubit hold time [µs]"); ax[1].set_ylabel("fidelity to |Φ+⟩")
ax[1].set_title("Same hold time, same fidelity?"); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
ax[1].set_ylim(0.3, 1.0)
fig.suptitle("ibm_kingston, raw values, 2000 shots/circuit")
fig.tight_layout(); fig.savefig(out, dpi=160)
print("saved", out)
