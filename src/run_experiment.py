"""多段スワッピングの実験を実行して、生データを data/ に保存する。

例:
  # 手元のノイズ付きシミュレーション（大きい n は stabilizer で）
  python src/run_experiment.py --backend fake_kingston --swaps 0,1,2,4,8 --method auto
  # 実機（--submit を付けるまでは見積もりだけ表示して終わる）
  python src/run_experiment.py --backend ibm_kingston --swaps 0,1,2,4 --dyn-swaps 1,4 --shots 500
  python src/run_experiment.py --backend ibm_kingston ... --submit
  # 待機中に止まったジョブの結果を後から取る
  python src/run_experiment.py --fetch data/ibm_fez-xxxx
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager

from swapchain import CHSH_SETTINGS, FIDELITY_SETTINGS, build_chain

ROOT = Path(__file__).resolve().parent.parent
IF_ELSE_LIMIT = 2400  # IBM の動的回路: 1ビットずつのブロードキャストはジョブあたり 2400 回まで


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()] if s else []


# ---------------------------------------------------------------- backend

def get_backend(name: str, method: str):
    """戻り値: (実行先, 較正値を読む backend, 実機か)"""
    if name == "ideal":
        from qiskit_aer import AerSimulator
        return AerSimulator(method="stabilizer" if method == "stabilizer" else "automatic"), None, False
    if name.startswith("fake_"):
        import qiskit_ibm_runtime.fake_provider as fp
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel

        fake = getattr(fp, "Fake" + name[5:].capitalize())()
        if method == "stabilizer":
            # 熱緩和（kraus）を外したパウリ雑音。100量子ビット級でも速い
            nm = NoiseModel.from_backend(fake, thermal_relaxation=False)
            return AerSimulator(method="stabilizer", noise_model=nm), fake, False
        if method == "mps":
            return AerSimulator.from_backend(fake, method="matrix_product_state"), fake, False
        return AerSimulator.from_backend(fake), fake, False
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()
    backend = service.backend(name)
    return backend, backend, True


# ---------------------------------------------------------------- chain search

def _qubit_prop(target, qb: int, key: str):
    try:
        return getattr(target.qubit_properties[qb], key)
    except Exception:  # noqa: BLE001
        return None


def find_chain(backend, length: int, per_end: int = 100, max_ro: float = 0.08,
               max_cz: float = 0.03) -> tuple[list[int], float]:
    """結合マップ上で、誤りの合計が小さい直線経路を探す。

    コスト = 経路上の2量子ビットゲート誤り + 各量子ビットの読み出し誤り
    読み出し誤りが max_ro 以上、2量子ビットゲート誤りが max_cz 以上のものは使わない。
    探索は終点の量子ビットごとに上位 per_end 本を残す（袋小路で候補が尽きるのを防ぐ）。
    Alice（chain[0]）は全ての n で使うので、両向きのうち chain[0] の T2 が長い向きを選ぶ。
    """
    target = backend.target
    two_q = next(g for g in ("cz", "ecr", "cx") if g in target.operation_names)
    edge_err: dict[tuple[int, int], float] = {}
    for qargs, props in target[two_q].items():
        a, b = qargs
        e = props.error if props is not None and props.error is not None else 1.0
        key = (min(a, b), max(a, b))
        edge_err[key] = min(e, edge_err.get(key, 1.0))
    ro_err = {}
    for (qb,), props in target["measure"].items():
        ro_err[qb] = props.error if props is not None and props.error is not None else 1.0

    nbrs: dict[int, list[int]] = {}
    for (a, b), e in edge_err.items():
        if e >= max_cz or ro_err.get(a, 1) >= max_ro or ro_err.get(b, 1) >= max_ro:
            continue
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)

    paths = [([q], ro_err[q]) for q in nbrs]
    for _ in range(length - 1):
        by_end: dict[int, list] = {}
        for path, cost in paths:
            for nb in nbrs[path[-1]]:
                if nb in path:
                    continue
                c = cost + edge_err[(min(path[-1], nb), max(path[-1], nb))] + ro_err[nb]
                by_end.setdefault(nb, []).append((path + [nb], c))
        paths = []
        for lst in by_end.values():
            lst.sort(key=lambda t: t[1])
            paths.extend(lst[:per_end])
        if not paths:
            raise RuntimeError(
                f"長さ {length} の鎖が見つからない（読み出し誤り<{max_ro}, {two_q} 誤り<{max_cz}）")
    best, cost = min(paths, key=lambda t: t[1])
    t2_head = _qubit_prop(target, best[0], "t2") or 0
    t2_tail = _qubit_prop(target, best[-1], "t2") or 0
    if t2_tail > t2_head:
        best = best[::-1]
    return best, cost


def chain_report(backend, chain: list[int]) -> list[dict]:
    """鎖上の各量子ビットの較正値（記事の表と事後の検証用）。"""
    t = backend.target
    two_q = next(g for g in ("cz", "ecr", "cx") if g in t.operation_names)
    rows = []
    for k, qb in enumerate(chain):
        row = {"pos": k, "qubit": qb,
               "readout_error": t["measure"][(qb,)].error,
               "t1_us": (_qubit_prop(t, qb, "t1") or 0) * 1e6,
               "t2_us": (_qubit_prop(t, qb, "t2") or 0) * 1e6}
        if k + 1 < len(chain):
            nb = chain[k + 1]
            p = t[two_q].get((qb, nb)) or t[two_q].get((nb, qb))
            row[f"{two_q}_error_to_next"] = p.error if p else None
        rows.append(row)
    return rows


# ---------------------------------------------------------------- circuits

def build_all(args, backend, chain):
    plan = []  # (n, mode, setting, wait_dt)
    chsh = () if args.no_chsh else CHSH_SETTINGS
    for n in ints(args.swaps):
        for s in FIDELITY_SETTINGS + (chsh if n <= args.chsh_max else ()):
            plan.append((n, "post", s, 0))
    for n in ints(args.dyn_swaps):
        if n == 0:
            continue
        for s in FIDELITY_SETTINGS + (chsh if n <= args.chsh_max else ()):
            plan.append((n, "dyn", s, 0))
    for n in ints(args.wait_swaps):
        for w in ints(args.wait_dt):
            for s in FIDELITY_SETTINGS:
                plan.append((n, "wait", s, w))

    circuits, meta = [], []
    pms: dict[int, object] = {}
    for n, mode, s, w in plan:
        nq = 2 * (n + 1)
        if nq not in pms:
            pms[nq] = generate_preset_pass_manager(
                optimization_level=1, backend=backend,
                initial_layout=chain[:nq] if chain else None)
        isa = pms[nq].run(build_chain(n, s, mode, wait_dt=w))
        circuits.append(isa)
        ops = dict(isa.count_ops())
        meta.append({"n_swaps": n, "setting": s, "mode": mode, "wait_dt": w,
                     "depth": isa.depth(), "ops": ops})
    return circuits, meta


def preflight(circuits, meta, backend, chain, shots, is_real) -> dict:
    """投入前の検査と見積もり。問題があれば例外にする。"""
    n_if = sum(m["ops"].get("if_else", 0) for m in meta)
    if n_if >= IF_ELSE_LIMIT:
        raise RuntimeError(f"if_else が {n_if} 個（上限 {IF_ELSE_LIMIT}）")
    allowed = {"cz", "ecr", "rz", "sx", "x", "measure", "barrier", "if_else", "delay", "id"}
    for c, m in zip(circuits, meta):
        extra = set(m["ops"]) - allowed
        if chain and extra:  # 実機の命令セットに落としたときだけ検査する
            raise RuntimeError(f"{c.name}: 想定外の命令 {extra}")
        if chain:
            nq = 2 * (m["n_swaps"] + 1)
            used = {c.find_bit(q).index for inst in c.data for q in inst.qubits
                    if inst.operation.name != "barrier"}
            if not used <= set(chain[:nq]):
                raise RuntimeError(f"{c.name}: 鎖の外の量子ビットを使っている {used - set(chain[:nq])}")
    if is_real:
        from qiskit_ibm_runtime.utils.utils import is_isa_circuit
        for c in circuits:
            msg = is_isa_circuit(c, backend.target)
            if msg:
                raise RuntimeError(f"{c.name}: ISA ではない: {msg}")
            bad = backend.check_faulty(c) if hasattr(backend, "check_faulty") else None
            if bad:
                raise RuntimeError(f"{c.name}: 故障中の量子ビット・結合を使用 {bad}")
    executions = len(circuits) * shots
    rep_delay = getattr(backend, "default_rep_delay", None) or 250e-6
    est = 2 + (rep_delay + 5e-6) * executions
    est_simple = 2 + 0.00035 * executions
    return {"circuits": len(circuits), "executions": executions, "if_else_total": n_if,
            "rep_delay_s": rep_delay, "estimate_s": round(est, 1),
            "estimate_simple_s": round(est_simple, 1)}


# ---------------------------------------------------------------- save / fetch

def save_bits(out: Path, result, meta) -> None:
    arrays = {}
    for i, (pub, m) in enumerate(zip(result, meta)):
        arrays[f"{i}_ends"] = pub.data.ends.to_bool_array(order="little")
        if m["n_swaps"]:
            arrays[f"{i}_mz"] = pub.data.mz.to_bool_array(order="little")
            arrays[f"{i}_mx"] = pub.data.mx.to_bool_array(order="little")
    np.savez_compressed(out / "bits.npz", **arrays)
    try:
        md = result.metadata
        (out / "result_metadata.json").write_text(json.dumps(md, indent=2, default=str))
    except Exception:  # noqa: BLE001
        pass


def wait_usage(job, info: dict) -> None:
    for _ in range(12):
        try:
            m = job.metrics()
            if m.get("usage", {}).get("status", "pending") != "pending" or "seconds" in m.get("usage", {}):
                info["metrics"] = m
                info["usage_seconds"] = job.usage()
                return
        except Exception as e:  # noqa: BLE001
            info["metrics_error"] = repr(e)
        time.sleep(5)
    info["usage_seconds"] = job.usage()


def fetch(run_dir: Path) -> None:
    from qiskit_ibm_runtime import QiskitRuntimeService

    info = json.loads((run_dir / "run.json").read_text())
    job = QiskitRuntimeService().job(info["job_id"])
    print("status:", job.status())
    result = job.result()
    save_bits(run_dir, result, info["circuits"])
    wait_usage(job, info)
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, default=str))
    print("saved:", run_dir)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="fake_fez")
    ap.add_argument("--swaps", default="0,1,2,4", help="post で測る n の一覧")
    ap.add_argument("--dyn-swaps", default="", help="dyn で測る n の一覧")
    ap.add_argument("--wait-swaps", default="", help="wait（delay 対照）で測る n の一覧")
    ap.add_argument("--wait-dt", default="", help="wait の delay（dt 単位、16 の倍数）の一覧")
    ap.add_argument("--chsh-max", type=int, default=16, help="CHSH の4設定はこの n 以下だけ測る")
    ap.add_argument("--no-chsh", action="store_true")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--method", default="auto", choices=["auto", "stabilizer", "mps", "default"],
                    help="シミュレーションの方式。auto は 30 量子ビット超なら stabilizer")
    ap.add_argument("--chain", default="", help="鎖を明示する（カンマ区切りの物理量子ビット番号）")
    ap.add_argument("--max-ro", type=float, default=0.08)
    ap.add_argument("--max-cz", type=float, default=0.03)
    ap.add_argument("--max-exec", type=int, default=240, help="実機の max_execution_time（秒）")
    ap.add_argument("--timing", action="store_true", help="実機で scheduler_timing を取得する")
    ap.add_argument("--submit", action="store_true", help="実機に投げるときに必須")
    ap.add_argument("--fetch", default="", help="保存済みの run.json から結果を取り直す")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.fetch:
        fetch(Path(args.fetch))
        return

    all_n = ints(args.swaps) + ints(args.dyn_swaps) + ints(args.wait_swaps)
    n_max_qubits = 2 * (max(all_n) + 1)
    method = args.method
    is_sim = args.backend == "ideal" or args.backend.startswith("fake_")
    if not is_sim:
        method = "hardware"
    elif method == "auto":
        method = "stabilizer" if n_max_qubits > 30 else "default"
    if method == "stabilizer" and not args.no_chsh:
        print("stabilizer では CHSH の設定（非 Clifford）を回せないので外します。S は ZZ と XX から計算します。")
        args.no_chsh = True

    backend, props_backend, is_real = get_backend(args.backend, method)

    chain, chain_cost, report = None, None, None
    if props_backend is not None:
        if args.chain:
            chain = ints(args.chain)
            if len(chain) < n_max_qubits:
                raise SystemExit(f"--chain が短い（{len(chain)} < {n_max_qubits}）")
            chain = chain[:n_max_qubits]
        else:
            chain, chain_cost = find_chain(props_backend, n_max_qubits,
                                           max_ro=args.max_ro, max_cz=args.max_cz)
        report = chain_report(props_backend, chain)
        print(f"chain ({len(chain)} qubits, cost={chain_cost}): {chain}")
        print(f"Alice: q{chain[0]}  T2={report[0]['t2_us']:.0f}us  readout_err={report[0]['readout_error']:.4f}")

    # トランスパイルは常に機体の target で行う（stabilizer の AerSimulator は結合マップを持たない）
    circuits, meta = build_all(args, props_backend or backend, chain)
    pre = preflight(circuits, meta, props_backend or backend, chain, args.shots, is_real)
    print("preflight:", pre)

    if is_real and not args.submit:
        print("実機です。--submit を付けると投入します（無料枠を消費します）。")
        return

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "data" / f"{args.backend}{'-' + args.tag if args.tag else ''}-{stamp}"
    out.mkdir(parents=True)
    info = {"backend": args.backend, "method": method if not is_real else "hardware",
            "shots": args.shots, "chain": chain, "chain_cost": chain_cost, "timestamp": stamp,
            "args": vars(args), "preflight": pre, "chain_report": report, "circuits": meta}

    t0 = time.time()
    if is_real:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.max_execution_time = args.max_exec
        o.dynamical_decoupling.enable = False
        o.twirling.enable_gates = False
        o.twirling.enable_measure = False
        o.execution.init_qubits = True
        o.execution.rep_delay = backend.default_rep_delay
        if args.timing:
            o.execution.scheduler_timing = True
        o.environment.job_tags = ["qiita-swapchain", args.tag or "run"]
        info["options"] = str(o)
        try:
            u = QiskitRuntimeService().usage()
            # インスタンス ID（CRN）はアカウントを特定できるので保存しない
            info["usage_before"] = {k: u.get(k) for k in ("usage_consumed_seconds", "usage_remaining_seconds",
                                                          "usage_limit_seconds")}
        except Exception as e:  # noqa: BLE001
            info["usage_before_error"] = repr(e)
        job = sampler.run(circuits, shots=args.shots)
        info["job_id"] = job.job_id()
        try:
            info["usage_estimation"] = job.usage_estimation
        except Exception:  # noqa: BLE001
            pass
        # 結果を待つ前に保存する（途中で止まっても --fetch で取り直せる）
        (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
        print("job:", info["job_id"], "->", out)
        result = job.result()
        wait_usage(job, info)
    else:
        from qiskit_aer.primitives import SamplerV2

        sampler = SamplerV2.from_backend(backend)
        info["job_id"] = "local"
        result = sampler.run(circuits, shots=args.shots).result()

    info["wall_seconds"] = time.time() - t0
    save_bits(out, result, meta)
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str))
    print("saved:", out, f"({info['wall_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
