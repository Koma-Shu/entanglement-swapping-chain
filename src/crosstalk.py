"""「隣の量子ビットの読み出しが、待っている端の量子ビットを乱すか」を確かめる追加実験。

保持時間をそろえ、その間に隣で読み出しをするか・しないかだけを変える。

A. 鎖（n=1, 8）
   seq  : BSM の量子ビットを先に測り、そのあと両端を測る（本番の wait delay 0 と同じ）
   idle : BSM の量子ビットは測らずに全量子ビットを delay で待たせ、最後に一斉に測る
          delay は、端の保持時間が seq と同じになる長さにする
   post : 本番と同じ一斉測定（同じジョブ内の基準）
   n=1 だけにする。n が大きいと idle で BSM 量子ビット自身の T1 の誤りが同じ大きさで混ざる。
B. Bell ペア1組（鎖の先頭2量子ビット）と、その隣の量子ビット（|0> のまま）
   meas : ペアを保持している間に、隣の量子ビットを測る
   idle : 隣は測らず、同じ時間だけペアを delay で待たせる
   none : 待たずにすぐ測る（基準）
B2. 本番の配置の再現。Alice（q65）と、q66 以外の隣とで Bell ペアを作り、
   q66 を |+>（0/1 が半々。本番の BSM 量子ビットと同じ）にして、保持中に測るか待つか。

例:
  python src/crosstalk.py --backend fake_kingston                     # 手元で確認
  python src/crosstalk.py --backend ibm_kingston --chain ... --submit  # 実機
  python src/crosstalk.py --analyze data/ibm_kingston-crosstalk-...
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
from run_experiment import get_backend, ints, preflight, save_bits, wait_usage  # noqa: E402
from swapchain import FIDELITY_SETTINGS, SETTINGS, _rotate_to_axis, analyze, build_chain, correlators_from_bits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def chain_circ(n: int, setting: str, variant: str, delay_dt: int) -> QuantumCircuit:
    nq = 2 * (n + 1)
    q = QuantumRegister(nq, "q")
    ends = ClassicalRegister(2, "ends")
    mz = ClassicalRegister(n, "mz")
    mx = ClassicalRegister(n, "mx")
    qc = QuantumCircuit(q, ends, mz, mx, name=f"A_{variant}_n{n}_{setting}")
    for k in range(n + 1):
        qc.h(q[2 * k]); qc.cx(q[2 * k], q[2 * k + 1])
    qc.barrier()
    for i in range(n):
        qc.cx(q[2 * i + 1], q[2 * i + 2]); qc.h(q[2 * i + 1])
    alice, bob = q[0], q[nq - 1]
    a_ax, b_ax = SETTINGS[setting]
    if variant == "seq":
        for i in range(n):
            qc.measure(q[2 * i + 1], mz[i]); qc.measure(q[2 * i + 2], mx[i])
        qc.barrier()
        _rotate_to_axis(qc, alice, a_ax); _rotate_to_axis(qc, bob, b_ax)
        qc.measure(alice, ends[0]); qc.measure(bob, ends[1])
    elif variant == "idle":
        qc.barrier()
        for qb in q:
            qc.delay(delay_dt, qb, unit="dt")
        _rotate_to_axis(qc, alice, a_ax); _rotate_to_axis(qc, bob, b_ax)
        qc.barrier()
        for i in range(n):
            qc.measure(q[2 * i + 1], mz[i]); qc.measure(q[2 * i + 2], mx[i])
        qc.measure(alice, ends[0]); qc.measure(bob, ends[1])
    else:
        raise ValueError(variant)
    return qc


def pair_circ(n_spec: int, setting: str, variant: str, delay_dt: int, spec_state: str = "0") -> QuantumCircuit:
    q = QuantumRegister(2 + n_spec, "q")
    ends = ClassicalRegister(2, "ends")
    spec = ClassicalRegister(n_spec, "spec")
    qc = QuantumCircuit(q, ends, spec, name=f"B_{variant}_{setting}")
    qc.h(q[0]); qc.cx(q[0], q[1])
    if spec_state == "+":
        for k in range(n_spec):
            qc.h(q[2 + k])
    qc.barrier()
    a_ax, b_ax = SETTINGS[setting]
    if variant == "meas":
        for k in range(n_spec):
            qc.measure(q[2 + k], spec[k])
        qc.barrier()
    elif variant == "idle":
        qc.delay(delay_dt, q[0], unit="dt"); qc.delay(delay_dt, q[1], unit="dt")
    elif variant != "none":
        raise ValueError(variant)
    _rotate_to_axis(qc, q[0], a_ax); _rotate_to_axis(qc, q[1], b_ax)
    qc.measure(q[0], ends[0]); qc.measure(q[1], ends[1])
    if variant != "meas":
        # 隣の量子ビットも最後に測る（命令の数をそろえる。ペアを測り終えた後なので影響しない）
        qc.barrier()
        for k in range(n_spec):
            qc.measure(q[2 + k], spec[k])
    return qc


def spectators(backend, pair: list[int], chain: list[int]) -> list[int]:
    cm = backend.coupling_map
    s = sorted({nb for p in pair for nb in cm.neighbors(p)} - set(pair))
    return s


def build(args, backend, chain):
    circuits, meta = [], []
    pms = {}

    def pm_for(layout):
        key = tuple(layout)
        if key not in pms:
            pms[key] = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                                    initial_layout=list(layout))
        return pms[key]

    for n in ints(args.chain_n):
        layout = chain[: 2 * (n + 1)]
        for variant in ("seq", "idle", "post"):
            for s in FIDELITY_SETTINGS:
                logical = (build_chain(n, s, "post") if variant == "post"
                           else chain_circ(n, s, variant, args.delay_dt))
                c = pm_for(layout).run(logical)
                circuits.append(c)
                meta.append({"test": "A", "variant": variant, "n_swaps": n, "setting": s,
                             "mode": "post", "wait_dt": args.delay_dt if variant == "idle" else 0,
                             "layout": layout, "ops": dict(c.count_ops()), "depth": c.depth()})
    pair = chain[:2]
    spec = spectators(backend, pair, chain)
    layout = pair + spec
    for variant in ("meas", "idle", "none"):
        for s in FIDELITY_SETTINGS:
            c = pm_for(layout).run(pair_circ(len(spec), s, variant, args.delay_dt))
            circuits.append(c)
            meta.append({"test": "B", "variant": variant, "n_swaps": 0, "setting": s, "mode": "post",
                         "wait_dt": args.delay_dt if variant == "idle" else 0, "layout": layout,
                         "spectators": spec, "ops": dict(c.count_ops()), "depth": c.depth()})
    # B2: Alice と q66 以外の隣でペアを作り、q66（|+>）を保持中に測るか待つか
    alice, q66 = chain[0], chain[1]
    tq = next(g for g in ("cz", "ecr", "cx") if g in backend.target.operation_names)

    def cz_err(a, b):
        p = backend.target[tq].get((a, b)) or backend.target[tq].get((b, a))
        return p.error if p and p.error is not None else 1.0
    partner = min((x for x in backend.coupling_map.neighbors(alice) if x not in (q66,)),
                  key=lambda x: cz_err(alice, x))
    layout2 = [alice, partner, q66]
    for variant in ("meas", "idle"):
        for s in FIDELITY_SETTINGS:
            c = pm_for(layout2).run(pair_circ(1, s, variant, args.delay_dt, spec_state="+"))
            circuits.append(c)
            meta.append({"test": "B2", "variant": variant, "n_swaps": 0, "setting": s, "mode": "post",
                         "wait_dt": args.delay_dt if variant == "idle" else 0, "layout": layout2,
                         "spectators": [q66], "ops": dict(c.count_ops()), "depth": c.depth()})
    return circuits, meta


def analyze_run(run_dir: Path) -> None:
    info = json.loads((run_dir / "run.json").read_text())
    bits = np.load(run_dir / "bits.npz")
    groups: dict[tuple, dict] = {}
    for i, m in enumerate(info["circuits"]):
        ends = bits[f"{i}_ends"]
        mz = bits[f"{i}_mz"] if m["n_swaps"] else None
        mx = bits[f"{i}_mx"] if m["n_swaps"] else None
        key = (m["test"], m["n_swaps"], m["variant"])
        groups.setdefault(key, {})[m["setting"]] = correlators_from_bits(ends, mz, mx, "post")
    hold = {}
    tpath = run_dir / "timing.json"
    if tpath.exists():
        for t in json.loads(tpath.read_text()):
            hold[(t["test"], t["n_swaps"], t["variant"])] = t.get("alice_hold_us")
    rows = []
    print(f"{'test':4} {'n':>2} {'variant':6} {'hold[us]':>8} {'F':>7} {'±':>6}  E_ZZ   E_XX   E_YY")
    for key, per in sorted(groups.items()):
        r = analyze(per)
        h = hold.get(key)
        rows.append({"test": key[0], "n": key[1], "variant": key[2], "hold_us": h, **r})
        print(f"{key[0]:4} {key[1]:2d} {key[2]:6} {h if h is not None else float('nan'):8.2f} "
              f"{r['F']:7.4f} {r['F_err']:6.4f}  {r['E_ZZ']:+.3f} {r['E_XX']:+.3f} {r['E_YY']:+.3f}")
    (run_dir / "summary.json").write_text(json.dumps(rows, indent=1, default=float))


def save_timing(run_dir: Path, result, info) -> None:
    from timing import parse, summarize

    out = []
    for pub, m in zip(result, info["circuits"]):
        comp = pub.metadata.get("compilation") if hasattr(pub, "metadata") else None
        if isinstance(comp, str):
            import ast
            try:
                comp = ast.literal_eval(comp)
            except ValueError:
                comp = None
        t = comp.get("scheduler_timing", {}).get("timing") if isinstance(comp, dict) else None
        if not t:
            continue
        lay = m["layout"]
        nq = 2 * (m["n_swaps"] + 1)
        bob = lay[nq - 1] if m["test"] == "A" else lay[1]
        s = summarize(parse(t), alice=lay[0], bob=bob)
        out.append({k: m[k] for k in ("test", "variant", "n_swaps", "setting")} | s)
    if not out:
        print("警告: scheduler_timing が取れなかった。保持時間を検証できない")
    (run_dir / "timing.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="fake_kingston")
    ap.add_argument("--chain", default="")
    ap.add_argument("--chain-n", default="1")
    ap.add_argument("--delay-dt", type=int, default=544, help="idle の delay（dt）。seq の保持時間に合わせる")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--max-exec", type=int, default=60)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--analyze", default="")
    args = ap.parse_args()
    if args.analyze:
        analyze_run(Path(args.analyze)); return

    backend, props, is_real = get_backend(args.backend, "default")
    from run_experiment import find_chain
    chain = (ints(args.chain) if args.chain
             else json.loads((ROOT / "data" / "chain_ibm_kingston.json").read_text())["chain"])
    assert len(chain) >= 2 * (max(ints(args.chain_n)) + 1)
    circuits, meta = build(args, props, chain)
    print("pair:", chain[:2], "spectators:", meta[-1]["spectators"])
    pre = preflight(circuits, meta, props, None, args.shots, is_real)
    print("preflight:", pre)
    if is_real and not args.submit:
        print("実機です。--submit を付けると投入します。"); return

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "data" / f"{args.backend}-crosstalk-{stamp}"
    out.mkdir(parents=True)
    info = {"backend": args.backend, "shots": args.shots, "chain": chain, "args": vars(args),
            "preflight": pre, "circuits": meta, "timestamp": stamp}
    # A-idle で BSM 量子ビットが待つ間の T1 によるビット反転の見積もり（交絡の大きさ）
    t_idle = args.delay_dt * props.dt
    info["t1_confound"] = {n: sum(t_idle / (2 * props.target.qubit_properties[q].t1)
                                  for q in chain[1:2 * n + 1]) for n in ints(args.chain_n)}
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
        o.environment.job_tags = ["qiita-swapchain", "crosstalk"]
        job = sampler.run(circuits, shots=args.shots)
        info["job_id"] = job.job_id()
        (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
        print("job:", info["job_id"], "->", out)
        result = job.result()
        wait_usage(job, info)
    else:
        from qiskit_aer.primitives import SamplerV2
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
        # Aer は明示した delay にしか緩和を掛けないので、空き時間を delay で埋める
        pad = PassManager([ALAPScheduleAnalysis(target=props.target), PadDelay(target=props.target)])
        info["job_id"] = "local"
        result = SamplerV2.from_backend(backend).run([pad.run(c) for c in circuits], shots=args.shots).result()
    info["wall_seconds"] = time.time() - t0
    save_bits(out, result, meta)
    np.savez_compressed(out / "spec.npz", **{str(i): pub.data.spec.to_bool_array(order="little")
                                             for i, (pub, m) in enumerate(zip(result, meta)) if m["test"] != "A"})
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
    if is_real:
        save_timing(out, result, info)
    analyze_run(out)
    print("saved:", out)


if __name__ == "__main__":
    main()
