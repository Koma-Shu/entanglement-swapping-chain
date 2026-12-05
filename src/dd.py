"""待っている間の位相の乱れを、ダイナミカルデカップリング（DD）で減らせるかを確かめる追加実験。

DD は Runtime のオプションではなく、回路に X / Y パルスを直接書く（動的回路でも同じことができる形にするため）。

P. Bell ペア（鎖の先頭2量子ビット q65–q66）を、どこも読み出さずに待たせる
   none          : 待たずにすぐ測る
   idle-<τ>      : τ だけ待つ
   xx-<τ>        : τ の間に X を2回（τ/4, τ/2, τ/4 の間隔）
   xy4-<τ>       : τ の間に X Y X Y（τ/8, τ/4, τ/4, τ/4, τ/8 の間隔）
A. 鎖 n=1（本番と同じ状況）。BSM を先に測り、その読み出しの間、両端は待つ
   post   : 一斉測定（基準）
   seq    : BSM の読み出し中、両端は何もしない
   seq-xx : BSM の読み出し中、両端に XX を入れる

例:
  python src/dd.py --backend fake_kingston
  python src/dd.py --backend ibm_kingston --submit
  python src/dd.py --analyze data/ibm_kingston-dd-...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.transpiler import generate_preset_pass_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import get_backend, preflight, save_bits, wait_usage  # noqa: E402
from swapchain import FIDELITY_SETTINGS, SETTINGS, _rotate_to_axis, analyze, build_chain, correlators_from_bits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRAN = 16  # delay の長さは 16dt の倍数にそろえる


def _r(x: float) -> int:
    return int(round(x / GRAN) * GRAN)


def dd_block(qc: QuantumCircuit, qubits, tau_dt: int, kind: str) -> None:
    """qubits に、合計 tau_dt の待ち（とパルス）を入れる。"""
    for qb in qubits:
        if kind == "idle":
            qc.delay(tau_dt, qb, unit="dt")
        elif kind == "xx":
            a = _r(tau_dt / 4); b = tau_dt - 2 * a - 2 * GRAN
            qc.delay(a, qb, unit="dt"); qc.x(qb); qc.delay(b, qb, unit="dt"); qc.x(qb); qc.delay(a, qb, unit="dt")
        elif kind == "xy4":
            a = _r(tau_dt / 8); b = _r(tau_dt / 4)
            c = tau_dt - 2 * a - 2 * b - 4 * GRAN
            qc.delay(a, qb, unit="dt"); qc.x(qb); qc.delay(b, qb, unit="dt"); qc.y(qb)
            qc.delay(c, qb, unit="dt"); qc.x(qb); qc.delay(b, qb, unit="dt"); qc.y(qb); qc.delay(a, qb, unit="dt")
        else:
            raise ValueError(kind)


def pair_circ(setting: str, kind: str, tau_dt: int) -> QuantumCircuit:
    q = QuantumRegister(2, "q"); ends = ClassicalRegister(2, "ends")
    qc = QuantumCircuit(q, ends, name=f"P_{kind}_{tau_dt}_{setting}")
    qc.h(q[0]); qc.cx(q[0], q[1]); qc.barrier()
    if kind != "none":
        dd_block(qc, [q[0], q[1]], tau_dt, kind)
    a_ax, b_ax = SETTINGS[setting]
    _rotate_to_axis(qc, q[0], a_ax); _rotate_to_axis(qc, q[1], b_ax)
    qc.measure(q[0], ends[0]); qc.measure(q[1], ends[1])
    return qc


def chain1_circ(setting: str, kind: str, tau_dt: int) -> QuantumCircuit:
    """鎖 n=1。BSM（q[1], q[2]）を測っている間、両端（q[0], q[3]）は kind の処理をする。"""
    q = QuantumRegister(4, "q")
    ends = ClassicalRegister(2, "ends"); mz = ClassicalRegister(1, "mz"); mx = ClassicalRegister(1, "mx")
    qc = QuantumCircuit(q, ends, mz, mx, name=f"A_{kind}_{setting}")
    qc.h(q[0]); qc.cx(q[0], q[1]); qc.h(q[2]); qc.cx(q[2], q[3]); qc.barrier()
    qc.cx(q[1], q[2]); qc.h(q[1])
    qc.barrier()
    qc.measure(q[1], mz[0]); qc.measure(q[2], mx[0])
    if kind != "idle":
        dd_block(qc, [q[0], q[3]], tau_dt, kind)
    qc.barrier()
    a_ax, b_ax = SETTINGS[setting]
    _rotate_to_axis(qc, q[0], a_ax); _rotate_to_axis(qc, q[3], b_ax)
    qc.measure(q[0], ends[0]); qc.measure(q[3], ends[1])
    return qc


def plan(args):
    taus = [int(x) for x in args.taus.split(",")]
    items = [("P", "none", 0)]
    for t in taus:
        items += [("P", "idle", t), ("P", "xx", t)]
    items += [("P", "xy4", taus[-1])]
    items += [("A", "post", 0), ("A", "idle", 0), ("A", "xx", args.meas_dt)]
    return items


def build(args, backend, chain):
    circuits, meta, pms = [], [], {}
    for test, kind, tau in plan(args):
        layout = chain[:2] if test == "P" else chain[:4]
        key = tuple(layout)
        if key not in pms:
            pms[key] = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=layout)
        for s in FIDELITY_SETTINGS:
            if test == "P":
                logical = pair_circ(s, kind, tau)
                n = 0
            elif kind == "post":
                logical = build_chain(1, s, "post"); n = 1
            else:
                logical = chain1_circ(s, kind, tau); n = 1
            c = pms[key].run(logical)
            meta.append({"test": test, "variant": kind, "tau_dt": tau, "n_swaps": n, "setting": s,
                         "layout": layout, "ops": dict(c.count_ops()), "depth": c.depth()})
            circuits.append(c)
    return circuits, meta


def save_timing(run_dir: Path, result, meta) -> None:
    import ast
    from timing import parse, summarize
    out = []
    for pub, m in zip(result, meta):
        comp = pub.metadata.get("compilation")
        if isinstance(comp, str):
            try:
                comp = ast.literal_eval(comp)
            except ValueError:
                comp = None
        t = comp.get("scheduler_timing", {}).get("timing") if isinstance(comp, dict) else None
        if not t:
            continue
        lay = m["layout"]
        s = summarize(parse(t), alice=lay[0], bob=lay[-1])
        out.append({k: m[k] for k in ("test", "variant", "tau_dt", "setting")} | s)
    if not out:
        print("警告: scheduler_timing が取れなかった")
    (run_dir / "timing.json").write_text(json.dumps(out, indent=1))


def analyze_run(run_dir: Path) -> None:
    info = json.loads((run_dir / "run.json").read_text())
    bits = np.load(run_dir / "bits.npz")
    groups: dict[tuple, dict] = {}
    for i, m in enumerate(info["circuits"]):
        mz = bits[f"{i}_mz"] if m["n_swaps"] else None
        mx = bits[f"{i}_mx"] if m["n_swaps"] else None
        groups.setdefault((m["test"], m["variant"], m["tau_dt"]), {})[m["setting"]] = \
            correlators_from_bits(bits[f"{i}_ends"], mz, mx, "post")
    hold: dict[tuple, list] = {}
    tp = run_dir / "timing.json"
    if tp.exists():
        for t in json.loads(tp.read_text()):
            hold.setdefault((t["test"], t["variant"], t["tau_dt"]), []).append(t.get("alice_hold_us"))
    rows = []
    print(f"{'test':4} {'variant':6} {'tau[dt]':>7} {'hold[us]':>8} {'F':>7} {'±':>6}  E_ZZ   E_XX   E_YY")
    for key, per in sorted(groups.items()):
        r = analyze(per)
        h = float(np.mean(hold[key])) if key in hold else float("nan")
        rows.append({"test": key[0], "variant": key[1], "tau_dt": key[2], "hold_us": h, **r})
        print(f"{key[0]:4} {key[1]:6} {key[2]:7d} {h:8.2f} {r['F']:7.4f} {r['F_err']:6.4f}  "
              f"{r['E_ZZ']:+.3f} {r['E_XX']:+.3f} {r['E_YY']:+.3f}")
    (run_dir / "summary.json").write_text(json.dumps(rows, indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="fake_kingston")
    ap.add_argument("--taus", default="544,2240", help="P の待ち時間（dt）。2.2µs と 9µs")
    ap.add_argument("--meas-dt", type=int, default=528, help="A で BSM の読み出し中に入れる DD の長さ（dt）")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--max-exec", type=int, default=60)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--analyze", default="")
    args = ap.parse_args()
    if args.analyze:
        analyze_run(Path(args.analyze)); return

    backend, props, is_real = get_backend(args.backend, "default")
    chain = json.loads((ROOT / "data" / "chain_ibm_kingston.json").read_text())["chain"]
    circuits, meta = build(args, props, chain)
    for c, m in zip(circuits, meta):  # トランスパイルでパルスが消えていないか
        if m["variant"] in ("xx", "xy4") and m["ops"].get("x", 0) < 2:
            raise RuntimeError(f"{c.name}: DD パルスが消えた {m['ops']}")
    pre = preflight(circuits, meta, props, None, args.shots, is_real)
    print("preflight:", pre)
    if is_real and not args.submit:
        print("実機です。--submit を付けると投入します。"); return

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "data" / f"{args.backend}-dd-{stamp}"
    out.mkdir(parents=True)
    info = {"backend": args.backend, "shots": args.shots, "chain": chain, "args": vars(args),
            "preflight": pre, "circuits": meta, "timestamp": stamp}
    t0 = time.time()
    if is_real:
        from qiskit_ibm_runtime import SamplerV2
        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.max_execution_time = args.max_exec
        o.dynamical_decoupling.enable = False
        o.twirling.enable_gates = False; o.twirling.enable_measure = False
        o.execution.init_qubits = True
        o.execution.rep_delay = backend.default_rep_delay
        o.execution.scheduler_timing = True
        o.environment.job_tags = ["qiita-swapchain", "dd"]
        job = sampler.run(circuits, shots=args.shots)
        info["job_id"] = job.job_id()
        (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
        print("job:", info["job_id"], "->", out)
        result = job.result()
        wait_usage(job, info)
    else:
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
        from qiskit_aer.primitives import SamplerV2
        pad = PassManager([ALAPScheduleAnalysis(target=props.target), PadDelay(target=props.target)])
        info["job_id"] = "local"
        result = SamplerV2.from_backend(backend).run([pad.run(c) for c in circuits], shots=args.shots).result()
    info["wall_seconds"] = time.time() - t0
    save_bits(out, result, meta)
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
    if is_real:
        save_timing(out, result, meta)
    analyze_run(out)
    print("saved:", out)


if __name__ == "__main__":
    main()
