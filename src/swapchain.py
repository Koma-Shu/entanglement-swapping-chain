"""多段エンタングルメントスワッピングの回路生成と解析。

量子ビットを直線に 2(n+1) 個並べ、隣どうしで Bell ペアを n+1 組作る。
ペアの境目 n か所で Bell 測定（BSM）をすると、両端の量子ビットがもつれる。

  q0 == q1   q2 == q3   q4 == q5        (== は Bell ペア)
         \\__BSM__/  \\__BSM__/
  q0 ================================ q5  (スワップ2回後)

補正の方法は3通り。
  post : BSM の結果を記録するだけ。補正は測定後の集計で行う。
         回路の深さは n によらず一定で、全量子ビットを一斉に測る。
  dyn  : BSM の結果に応じて、実機上で X / Z ゲートを掛ける（動的回路）。
         端の量子ビットは BSM の結果が届くまで待たされる。
  wait : BSM を先に測り、両端を delay で待たせてから測る対照実験（補正は集計で）。
         dyn との差から「待ち時間」と「補正の経路」の影響を切り分ける。

補正は Alice（q0）に掛ける。|Φ+> では X⊗X と Z⊗Z が状態を変えないので、
どちらの端に掛けても同じ。q0 は n によらず同じ物理量子ビットなので、
待たされる量子ビットの個体差が n ごとに変わらない。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr

# 両端の測定設定。値は (Alice 側, Bob 側) の測定軸。
# 軸は Bloch 球の XZ 平面内の角度（Z 軸から X 軸方向へ）か、"Y"。
SETTINGS: dict[str, tuple[object, object]] = {
    "ZZ": (0.0, 0.0),
    "XX": (np.pi / 2, np.pi / 2),
    "YY": ("Y", "Y"),
    # CHSH: Alice は Z, X。Bob は (Z+X)/√2, (Z-X)/√2（|Φ+> に最適な角度に固定）
    "A0B0": (0.0, np.pi / 4),
    "A0B1": (0.0, -np.pi / 4),
    "A1B0": (np.pi / 2, np.pi / 4),
    "A1B1": (np.pi / 2, -np.pi / 4),
}
FIDELITY_SETTINGS = ("ZZ", "XX", "YY")
CHSH_SETTINGS = ("A0B0", "A0B1", "A1B0", "A1B1")
MODES = ("post", "dyn", "wait")

# 判定線
F_ENT = 0.5                          # これ以下では F によるもつれの証拠が無くなる
F_CHSH = (1 + 3 / np.sqrt(2)) / 4    # Werner 状態で S = 2 に当たる F（約 0.78）


def _rotate_to_axis(qc: QuantumCircuit, qubit, axis) -> None:
    """指定した軸の測定を Z 測定に置き換えるための回転を加える。"""
    if axis == "Y":
        qc.sdg(qubit)
        qc.h(qubit)
    else:
        # XZ 平面内で角度 axis の軸を Z 軸に倒す
        qc.ry(-float(axis), qubit)


def build_chain(n_swaps: int, setting: str, mode: str = "post", wait_dt: int = 0) -> QuantumCircuit:
    """スワップ n_swaps 回の回路を作る。

    古典レジスタ:
      ends[0], ends[1] : 両端（Alice, Bob）の測定結果
      mz[i], mx[i]     : i 番目の BSM の結果（Z 補正用、X 補正用）
    wait_dt: mode="wait" のとき Alice に入れる delay（単位 dt）
    """
    if mode not in MODES:
        raise ValueError(mode)
    n_qubits = 2 * (n_swaps + 1)
    q = QuantumRegister(n_qubits, "q")
    ends = ClassicalRegister(2, "ends")
    regs = [q, ends]
    if n_swaps:
        mz = ClassicalRegister(n_swaps, "mz")
        mx = ClassicalRegister(n_swaps, "mx")
        regs += [mz, mx]
    qc = QuantumCircuit(*regs, name=f"swap{n_swaps}_{setting}_{mode}")

    # Bell ペア |Φ+> を n+1 組
    for k in range(n_swaps + 1):
        qc.h(q[2 * k])
        qc.cx(q[2 * k], q[2 * k + 1])
    qc.barrier()

    # 境目で BSM
    for i in range(n_swaps):
        b, c = q[2 * i + 1], q[2 * i + 2]
        qc.cx(b, c)
        qc.h(b)

    alice, bob = q[0], q[n_qubits - 1]
    a_axis, b_axis = SETTINGS[setting]

    if mode == "dyn" and n_swaps:
        for i in range(n_swaps):
            qc.measure(q[2 * i + 1], mz[i])
            qc.measure(q[2 * i + 2], mx[i])
        # 補正に要るのはパリティだけなので、XOR でまとめて if を2個にする
        px = reduce(expr.bit_xor, [expr.lift(mx[i]) for i in range(n_swaps)])
        pz = reduce(expr.bit_xor, [expr.lift(mz[i]) for i in range(n_swaps)])
        with qc.if_test(px):
            qc.x(alice)
        with qc.if_test(pz):
            qc.z(alice)
        _rotate_to_axis(qc, alice, a_axis)
        _rotate_to_axis(qc, bob, b_axis)
        qc.measure(alice, ends[0])
        qc.measure(bob, ends[1])
        return qc

    if mode == "wait":
        # dyn と同じ順序（BSM を先に測り、両端はその後）で、補正の代わりに待つだけの対照。
        # 集計は post と同じく測定後に補正する。
        for i in range(n_swaps):
            qc.measure(q[2 * i + 1], mz[i])
            qc.measure(q[2 * i + 2], mx[i])
        qc.barrier()
        if wait_dt:
            qc.delay(int(wait_dt), alice, unit="dt")
            qc.delay(int(wait_dt), bob, unit="dt")
        _rotate_to_axis(qc, alice, a_axis)
        _rotate_to_axis(qc, bob, b_axis)
        qc.measure(alice, ends[0])
        qc.measure(bob, ends[1])
        return qc

    # post: 全量子ビットを一斉に測る
    _rotate_to_axis(qc, alice, a_axis)
    _rotate_to_axis(qc, bob, b_axis)
    qc.barrier()
    for i in range(n_swaps):
        qc.measure(q[2 * i + 1], mz[i])
        qc.measure(q[2 * i + 2], mx[i])
    qc.measure(alice, ends[0])
    qc.measure(bob, ends[1])
    return qc


@dataclass
class Correlator:
    value: float
    stderr: float
    shots: int


def correlators_from_bits(
    ends: np.ndarray, mz: np.ndarray | None, mx: np.ndarray | None, mode: str
) -> dict[str, np.ndarray]:
    """ショットごとの a, b（0/1）と、集計で掛けるべき補正のパリティを返す。

    ends: shape (shots, 2)  [alice, bob]
    mz, mx: shape (shots, n_swaps) か None
    dyn は実機上で補正済みなので、集計での補正は 0。
    """
    a = ends[:, 0].astype(int)
    b = ends[:, 1].astype(int)
    shots = len(a)
    if mode == "dyn" or mz is None or mz.shape[1] == 0:
        x_par = np.zeros(shots, dtype=int)
        z_par = np.zeros(shots, dtype=int)
    else:
        x_par = mx.sum(axis=1) % 2
        z_par = mz.sum(axis=1) % 2
    return {"a": a, "b": b, "x_par": x_par, "z_par": z_par}


def _flip(setting: str, x_par: np.ndarray, z_par: np.ndarray) -> np.ndarray:
    """残った補正 X^x Z^z が、ZZ / XX / YY の相関の符号を反転させるか。"""
    if setting == "ZZ":
        return x_par
    if setting == "XX":
        return z_par
    if setting == "YY":
        return x_par ^ z_par
    raise ValueError(setting)


def _mean_pm(prod: np.ndarray) -> Correlator:
    n = len(prod)
    val = float(prod.mean())
    # 相関が ±1 のとき誤差が 0 にならないよう、1/N の下限を入れる
    err = float(np.sqrt((max(1 - val * val, 0.0) + 1 / n) / n))
    return Correlator(val, err, n)


def analyze(per_setting: dict[str, dict[str, np.ndarray]]) -> dict[str, float]:
    """設定ごとのショットデータから、相関・忠実度・CHSH の S 値を計算する。

    per_setting[setting] = correlators_from_bits() の戻り値

    F は |Φ+> との忠実度で、F = (1 + <XX> - <YY> + <ZZ>) / 4。
    S は角度を固定した CHSH 値。CHSH の4設定が無いときは、
    この角度では S = √2 (<ZZ> + <XX>) になることを使って ZZ / XX から計算する（S_from_corr）。
    """
    out: dict[str, float] = {}
    c: dict[str, Correlator] = {}
    for s in FIDELITY_SETTINGS:
        if s not in per_setting:
            continue
        d = per_setting[s]
        b = d["b"] ^ _flip(s, d["x_par"], d["z_par"])
        c[s] = _mean_pm((1 - 2 * d["a"]) * (1 - 2 * b))
        out[f"E_{s}"] = c[s].value
        out[f"E_{s}_err"] = c[s].stderr
    if len(c) == 3:
        out["F"] = (1 + c["XX"].value - c["YY"].value + c["ZZ"].value) / 4
        out["F_err"] = float(np.sqrt(sum(v.stderr**2 for v in c.values())) / 4)
    if "ZZ" in c and "XX" in c:
        out["S_from_corr"] = np.sqrt(2) * (c["ZZ"].value + c["XX"].value)
        out["S_from_corr_err"] = float(np.sqrt(2 * (c["ZZ"].stderr**2 + c["XX"].stderr**2)))

    if all(s in per_setting for s in CHSH_SETTINGS):
        # post では、残った補正 X^xp Z^zp が Bob の軸を
        #   B_j = (Z + (-1)^j X)/√2  ->  (-1)^xp (Z + (-1)^(j+xp+zp) X)/√2
        # に変える。パリティごとにショットを分け、対応する相関へ足し戻す。
        acc = {(i, j): [] for i in (0, 1) for j in (0, 1)}
        for s in CHSH_SETTINGS:
            i, j = int(s[1]), int(s[3])
            d = per_setting[s]
            prod = (1 - 2 * d["a"]) * (1 - 2 * d["b"])
            for xp in (0, 1):
                for zp in (0, 1):
                    m = (d["x_par"] == xp) & (d["z_par"] == zp)
                    if not m.any():
                        continue
                    sign = -1 if xp else 1
                    acc[(i, (j + xp + zp) % 2)].append(sign * prod[m])
        E, var = {}, 0.0
        for k, chunks in acc.items():
            v = np.concatenate(chunks)
            E[k] = float(v.mean())
            var += (1 - E[k] ** 2 + 1 / len(v)) / len(v)
        out["S"] = E[(0, 0)] + E[(0, 1)] + E[(1, 0)] - E[(1, 1)]
        out["S_err"] = float(np.sqrt(var))
    return out


def exp_model(n: np.ndarray, a: float, r: float) -> np.ndarray:
    return a * np.power(r, n)


def fit_correlators(ns: np.ndarray, E: dict[str, np.ndarray], Eerr: dict[str, np.ndarray]):
    """|<ZZ>|, |<XX>|, |<YY>| をそれぞれ a·r^n でフィットする。

    理想的なスワップでは、Bell 対角状態の各相関がホップごとに掛け算になる。
    雑音が等方的でなければ軸ごとに r が違うので、F を1本の指数で表さない。
    戻り値: {軸: (a, r, a_err, r_err, chi2_dof)}
    """
    from scipy.optimize import curve_fit

    res = {}
    for k, y in E.items():
        y = np.abs(y)
        s = np.maximum(Eerr[k], 1e-4)
        popt, pcov = curve_fit(exp_model, ns, y, p0=(0.97, 0.97), sigma=s,
                               absolute_sigma=True, bounds=([0, 0], [1.2, 1.0]))
        chi2 = float(np.sum(((y - exp_model(ns, *popt)) / s) ** 2))
        dof = max(len(ns) - 2, 1)
        res[k] = (*popt, *np.sqrt(np.diag(pcov)), chi2 / dof)
    return res


def crossing(ns: np.ndarray, ys: np.ndarray, level: float) -> float | None:
    """実測点を線形内挿して、ys が level を初めて下回る n を返す。外挿はしない。"""
    for k in range(1, len(ns)):
        if ys[k - 1] >= level > ys[k]:
            t = (ys[k - 1] - level) / (ys[k - 1] - ys[k])
            return float(ns[k - 1] + t * (ns[k] - ns[k - 1]))
    return None
