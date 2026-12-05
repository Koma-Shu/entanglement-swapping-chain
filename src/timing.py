"""実機の scheduler_timing から、各回路のタイムラインを読む。

行の形式: <block>,<instruction>,<channel>,<t0 [dt]>,<duration [dt]>,<kind>
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path


def parse(timing: str):
    rows = []
    for line in timing.strip().splitlines():
        p = line.split(",")
        if len(p) < 6:
            continue
        block, inst, ch, t0, dur, kind = p[0], p[1], p[2], int(p[3]), int(p[4]), p[5]
        rows.append((block, inst, ch, t0, dur, kind))
    return rows


def qubit_of(ch: str):
    m = re.search(r"(\d+)$", ch)
    return int(m.group(1)) if m else None


def summarize(rows, alice: int, bob: int, dt_ns: float = 4.0) -> dict:
    # INIT_ / FINI_ は回路の前後で行われる初期化・後処理の測定なので除く
    body = [r for r in rows if not r[1].startswith(("INIT_", "FINI_"))]
    caps = [(t0, dur, qubit_of(ch)) for _, inst, ch, t0, dur, kind in body
            if kind == "capture" and inst.startswith("measure")]
    end = max(t0 + dur for *_, t0, dur, _k in body)
    start = min(t0 for *_, t0, _d, kind in body if kind == "play")
    rows = body
    a_caps = [t0 for t0, _, q in caps if q == alice]
    b_caps = [t0 for t0, _, q in caps if q == bob]
    mid = [t0 + d for t0, d, q in caps if q not in (alice, bob)]
    a_meas = max(a_caps) if a_caps else None
    out = {"body_us": (end - start) * dt_ns / 1e3,
           "alice_final_measure_us": a_meas * dt_ns / 1e3 if a_meas is not None else None,
           "bob_final_measure_us": max(b_caps) * dt_ns / 1e3 if b_caps else None}
    if mid:
        out["bsm_capture_end_us"] = max(mid) * dt_ns / 1e3
        if a_meas is not None:
            out["alice_wait_after_bsm_us"] = (a_meas - max(mid)) * dt_ns / 1e3
    # Alice の最初のパルスから最終測定までの時間（もつれを保持している時間の目安）
    a_play = [t0 for _, _, ch, t0, _d, kind in rows if kind == "play" and qubit_of(ch) == alice and ch.startswith("Qubit")]
    if a_play and a_meas is not None:
        out["alice_hold_us"] = (a_meas - min(a_play)) * dt_ns / 1e3
    return out


def from_job(run_dir: Path):
    from qiskit_ibm_runtime import QiskitRuntimeService

    info = json.loads((run_dir / "run.json").read_text())
    res = QiskitRuntimeService().job(info["job_id"]).result()
    chain = info["chain"]
    out = []
    for pub, m in zip(res, info["circuits"]):
        comp = pub.metadata.get("compilation")
        if isinstance(comp, str):
            try:
                comp = ast.literal_eval(comp)
            except ValueError:
                comp = None
        t = (comp or {}).get("scheduler_timing", {}).get("timing")
        if not t:
            continue
        nq = 2 * (m["n_swaps"] + 1)
        s = summarize(parse(t), alice=chain[0], bob=chain[nq - 1])
        out.append({**{k: m[k] for k in ("n_swaps", "setting", "mode", "wait_dt")}, **s})
    (run_dir / "timing.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    rows = from_job(Path(sys.argv[1]))
    seen = set()
    for r in rows:
        k = (r["mode"], r["n_swaps"], r["wait_dt"])
        if k in seen:
            continue
        seen.add(k)
        print({kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in r.items() if kk != "setting"})
