"""data/<run>/ の生データから、忠実度と CHSH の表・グラフを作る。

  python src/analyze.py data/fake_fez-20261201-140000

値はすべて読み出し誤りを補正していない生の値。エラーバーは統計誤差のみ。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swapchain import F_CHSH, F_ENT, analyze, correlators_from_bits, crossing, fit_correlators

STYLE = {"post": ("C0", "o", "post-processing"),
         "dyn": ("C3", "s", "dynamic circuit"),
         "wait": ("C2", "^", "post + delay")}


def load(run_dir: Path):
    info = json.loads((run_dir / "run.json").read_text())
    bits = np.load(run_dir / "bits.npz")
    table: dict[tuple, dict] = {}
    for i, m in enumerate(info["circuits"]):
        key = (m["mode"], m.get("wait_dt", 0), m["n_swaps"])
        ends = bits[f"{i}_ends"]
        mz = bits[f"{i}_mz"] if m["n_swaps"] else None
        mx = bits[f"{i}_mx"] if m["n_swaps"] else None
        table.setdefault(key, {})[m["setting"]] = correlators_from_bits(ends, mz, mx, m["mode"])
    return info, {k: analyze(v) for k, v in sorted(table.items())}


def series(res, mode, wait_dt=0):
    pts = sorted((n, r) for (m, w, n), r in res.items() if m == mode and w == wait_dt)
    if mode == "dyn":  # n=0 は補正が無いので post の点を使う
        p0 = res.get(("post", 0, 0))
        if p0 and all(n != 0 for n, _ in pts):
            pts = [(0, p0)] + pts
    return pts


def main() -> None:
    run_dir = Path(sys.argv[1])
    info, res = load(run_dir)
    print(f"backend={info['backend']} method={info.get('method')} shots={info['shots']}")
    print(f"chain={info['chain']}")
    hdr = f"{'mode':5} {'wait':>5} {'n':>3} {'F':>7} {'±':>6} {'S':>7} {'±':>6} {'S(ZZ,XX)':>9}  E_ZZ   E_XX   E_YY"
    print(hdr)
    for (mode, w, n), r in res.items():
        print(f"{mode:5} {w:5d} {n:3d} {r.get('F', np.nan):7.4f} {r.get('F_err', 0):6.4f} "
              f"{r.get('S', np.nan):7.4f} {r.get('S_err', 0):6.4f} {r.get('S_from_corr', np.nan):9.4f}  "
              f"{r.get('E_ZZ', 0):+.3f} {r.get('E_XX', 0):+.3f} {r.get('E_YY', 0):+.3f}")

    summary = {"fits": {}, "crossings": {}}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for mode in ("post", "dyn"):
        pts = series(res, mode)
        if len(pts) < 2:
            continue
        color, marker, label = STYLE[mode]
        ns = np.array([n for n, _ in pts], dtype=float)
        F = np.array([r["F"] for _, r in pts]); Fe = np.array([r["F_err"] for _, r in pts])
        axes[0].errorbar(ns, F, yerr=Fe, fmt=marker, color=color, label=label, capsize=3, ms=5)
        S = np.array([r.get("S", r["S_from_corr"]) for _, r in pts])
        Se = np.array([r.get("S_err", r["S_from_corr_err"]) for _, r in pts])
        measured = np.array(["S" in r for _, r in pts])
        axes[1].errorbar(ns[measured], S[measured], yerr=Se[measured], fmt=marker, color=color,
                         label=f"{label} (CHSH measured)", capsize=3, ms=5)
        if (~measured).any():
            axes[1].errorbar(ns[~measured], S[~measured], yerr=Se[~measured], fmt=marker, mfc="none",
                             color=color, label=f"{label} (√2(ZZ+XX))", capsize=3, ms=5)
        # 相関ごとのフィット（F の曲線は3本の和で描く）
        if len(ns) >= 3:
            E = {k: np.array([r[f"E_{k}"] for _, r in pts]) for k in ("ZZ", "XX", "YY")}
            Ee = {k: np.array([r[f"E_{k}_err"] for _, r in pts]) for k in ("ZZ", "XX", "YY")}
            fits = fit_correlators(ns, E, Ee)
            xx = np.linspace(0, ns.max(), 200)
            Fcurve = (1 + sum(a * r ** xx for a, r, *_ in fits.values())) / 4
            axes[0].plot(xx, Fcurve, "-", color=color, alpha=0.4)
            summary["fits"][mode] = {k: dict(zip(("a", "r", "a_err", "r_err", "chi2_dof"), v))
                                     for k, v in fits.items()}
            for k, v in fits.items():
                print(f"fit[{mode}] |E_{k}| = {v[0]:.4f} * {v[1]:.4f}^n  (r_err={v[3]:.4f}, chi2/dof={v[4]:.1f})")
        summary["crossings"][mode] = {
            "F<0.5": crossing(ns, F, F_ENT),
            "F<0.78": crossing(ns, F, F_CHSH),
            "S<2": crossing(ns, S, 2.0),
        }
        print(f"crossings[{mode}] (実測点の内挿):", summary["crossings"][mode])

    # wait（delay 対照）は n ごとに delay を横軸にした表として出す
    waits = sorted({(n, w) for (m, w, n) in res if m == "wait"})
    if waits:
        print("\nwait 対照: n, delay[dt], F")
        for n, w in waits:
            print(f"  {n:3d} {w:6d} {res[('wait', w, n)]['F']:.4f}")

    axes[0].axhline(F_ENT, color="gray", ls="--", lw=1)
    axes[0].text(0.3, F_ENT + 0.01, "F = 0.5: entanglement witness threshold", fontsize=8)
    axes[0].axhline(F_CHSH, color="gray", ls=":", lw=1)
    axes[0].text(0.3, F_CHSH + 0.01, "F ≈ 0.78: S = 2 for a Werner state", fontsize=8)
    axes[0].set_xlabel("number of swaps n"); axes[0].set_ylabel("fidelity to |Φ+⟩")
    axes[0].set_ylim(0.2, 1.02); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].axhline(2.0, color="gray", ls="--", lw=1)
    axes[1].text(0.3, 2.03, "S = 2: local hidden-variable bound", fontsize=8)
    axes[1].axhline(2 * np.sqrt(2), color="gray", ls=":", lw=1)
    axes[1].set_xlabel("number of swaps n"); axes[1].set_ylabel("CHSH S (fixed angles)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.suptitle(f"{info['backend']} ({info.get('method')}, {info['shots']} shots/circuit, raw values)")
    fig.tight_layout()
    fig.savefig(run_dir / "result.png", dpi=160)
    summary["points"] = {f"{m}_{w}_{n}": r for (m, w, n), r in res.items()}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("saved:", run_dir / "result.png")


if __name__ == "__main__":
    main()
