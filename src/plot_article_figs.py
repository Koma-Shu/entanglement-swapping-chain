"""記事用の説明図を作る（概念図、チップ上の一本道、待ち時間）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Hiragino Sans"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)
TEAL, AMBER, INK, MUTED, RULE = "#0a6f6a", "#c2671b", "#1b2622", "#6b7a74", "#d5dcd7"


def heavy_hex_coords(n_rows: int = 8, row_len: int = 16) -> dict[int, tuple[float, float]]:
    """Heron r2（156量子ビット）の配置。16個の行が8本、行の間を4個の量子ビットがつなぐ。"""
    pos, q = {}, 0
    for r in range(n_rows):
        for c in range(row_len):
            pos[q] = (c, -2 * r); q += 1
        if r < n_rows - 1:
            cols = (3, 7, 11, 15) if r % 2 == 0 else (1, 5, 9, 13)
            for c in cols:
                pos[q] = (c, -2 * r - 1); q += 1
    return pos


def fig_chip() -> None:
    import qiskit_ibm_runtime.fake_provider as fp
    edges = {tuple(sorted(e)) for e in fp.FakeKingston().coupling_map.get_edges()}
    pos = heavy_hex_coords()
    bad = [e for e in edges if abs(pos[e[0]][0] - pos[e[1]][0]) + abs(pos[e[0]][1] - pos[e[1]][1]) != 1]
    assert not bad, bad[:5]
    chain = json.loads((ROOT / "data" / "chain_ibm_kingston.json").read_text())["chain"]
    fig, ax = plt.subplots(figsize=(9.6, 8.4))
    for a, b in edges:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=RULE, lw=2.5, zorder=1)
    xs, ys = zip(*[pos[q] for q in chain])
    ax.plot(xs, ys, color=TEAL, lw=5, zorder=2, solid_capstyle="round", solid_joinstyle="round")
    on = set(chain)
    for q, (x, y) in pos.items():
        if q in on:
            ax.scatter([x], [y], s=210, color=TEAL, zorder=3)
            ax.text(x, y, str(chain.index(q) + 1), color="white", fontsize=6.5, ha="center", va="center", zorder=4)
        else:
            ax.scatter([x], [y], s=120, color="white", edgecolor="#aab5b0", lw=1.2, zorder=3)
    for q, label, dy in ((chain[0], "Alice（1番目）", 0.75), (chain[-1], "Bob（98番目）", 0.75)):
        ax.scatter([pos[q][0]], [pos[q][1]], s=330, facecolor="none", edgecolor=AMBER, lw=2.5, zorder=5)
        ax.text(pos[q][0], pos[q][1] + dy, label, color=AMBER, fontsize=11, ha="center", va="bottom", fontweight="bold")
    ax.set_title("ibm_kingston の156量子ビットと、今回たどった98量子ビットの一本道", fontsize=13, color=INK, pad=14)
    ax.text(7.5, -15.4, "丸が量子ビット、線が隣どうしで操作できるつながり。緑の数字は一本道での順番。白丸は使わなかった58個。",
            fontsize=9.5, color=MUTED, ha="center", va="top")
    ax.set_xlim(-1, 16); ax.set_ylim(-16.2, 1.6); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "chip.png", dpi=170, facecolor="white"); plt.close(fig)


def _qubit(ax, x, y, label, color=INK, fill="white"):
    ax.scatter([x], [y], s=900, color=fill, edgecolor=color, lw=2.2, zorder=3)
    ax.text(x, y, label, ha="center", va="center", fontsize=13, color=color if fill == "white" else "white", zorder=4)


def fig_swap() -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 6.6))
    xs = [1, 3.4, 4.6, 7]
    titles = ["① もつれたペアを2組用意する", "② 中継点で B と B' をまとめて測る（結果は2ビット）",
              "③ 測定結果を端に届けると、A と C のもつれとして使える"]
    for k, ax in enumerate(axes):
        ax.set_xlim(0, 9.6); ax.set_ylim(-1.15, 1.25); ax.axis("off")
        ax.text(0.1, 1.05, titles[k], fontsize=12, color=INK, va="center", fontweight="bold")
        if k < 2:
            for a, b in ((xs[0], xs[1]), (xs[2], xs[3])):
                ax.plot([a, b], [0, 0], color=TEAL, lw=5, zorder=1)
                ax.text((a + b) / 2, 0.3, "もつれ", color=TEAL, fontsize=10, ha="center")
        if k == 0:
            for x, l in zip(xs, ["A", "B", "B'", "C"]):
                _qubit(ax, x, 0, l)
            ax.text(4.0, -0.85, "中継点", color=MUTED, fontsize=10, ha="center")
            ax.add_patch(FancyBboxPatch((2.85, -0.55), 2.3, 1.1, boxstyle="round,pad=0.05", fc="none", ec=RULE, lw=1.5, ls="--"))
        if k == 1:
            _qubit(ax, xs[0], 0, "A"); _qubit(ax, xs[3], 0, "C")
            _qubit(ax, xs[1], 0, "B", AMBER); _qubit(ax, xs[2], 0, "B'", AMBER)
            ax.add_patch(FancyBboxPatch((2.85, -0.55), 2.3, 1.1, boxstyle="round,pad=0.05", fc="none", ec=AMBER, lw=2))
            ax.text(4.0, -0.9, "まとめて測定  →  例: 「0, 1」", color=AMBER, fontsize=10.5, ha="center")
        if k == 2:
            ax.plot([xs[0], xs[3]], [0, 0], color=TEAL, lw=5, zorder=1)
            ax.text(4.0, 0.3, "A と C のもつれ（B と B' は測ったので消費済み）", color=TEAL, fontsize=10, ha="center")
            _qubit(ax, xs[0], 0, "A"); _qubit(ax, xs[3], 0, "C")
            ax.add_patch(FancyArrowPatch((4.0, -0.75), (xs[0] + 0.25, -0.38), arrowstyle="-|>", mutation_scale=16,
                                         color=AMBER, lw=1.8, connectionstyle="arc3,rad=-0.15"))
            ax.text(4.2, -0.8, "測定結果の2ビット（ふつうの通信で送る）→ 端（A か C）で補正", color=AMBER, fontsize=10.5, ha="left", va="center")
            ax.text(8.0, 0.0, "これを\nn 回くり返す", color=MUTED, fontsize=10, ha="center", va="center")
    fig.tight_layout(h_pad=0.6); fig.savefig(OUT / "swap.png", dpi=170, facecolor="white"); plt.close(fig)


def fig_wait() -> None:
    rows = [("後から補正", 0.75, TEAL, "0.75 マイクロ秒　　中継1回の F = 0.930"),
            ("待たせるだけ（対照実験）", 2.9, "#8a9690", "2.9 マイクロ秒　　F = 0.884"),
            ("その場で補正  中継1回", 3.6, AMBER, "3.6 マイクロ秒　　F = 0.879"),
            ("その場で補正  中継48回", 8.2, AMBER, "8.2 マイクロ秒")]
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    for i, (name, v, c, t) in enumerate(rows[::-1]):
        ax.barh(i, v, color=c, height=0.55)
        ax.text(v + 0.15, i, t, va="center", fontsize=10.5, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=11)
    ax.set_xlim(0, 13.5); ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("最後の操作から測定されるまでの時間（マイクロ秒）", fontsize=10.5, color=MUTED)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=RULE, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("端の量子ビットが待たされる時間", fontsize=13, color=INK, loc="left", pad=10)
    fig.tight_layout(); fig.savefig(OUT / "wait.png", dpi=170, facecolor="white"); plt.close(fig)


def fig_result() -> None:
    """結果のグラフ（日本語ラベル）。"""
    pts = json.loads((ROOT / "data" / "ibm_kingston-main-20261201-151326" / "summary.json").read_text())["points"]
    def series(mode):
        rows = sorted((int(k.split("_")[2]), v) for k, v in pts.items() if k.startswith(mode + "_0_"))
        if mode == "dyn":
            rows = [(0, pts["post_0_0"])] + rows
        return rows
    fig, ax = plt.subplots(2, 1, figsize=(8.4, 9.2))
    for mode, color, marker, label in (("post", TEAL, "o", "後から補正"), ("dyn", AMBER, "s", "その場で補正")):
        rows = series(mode)
        n = [r[0] for r in rows]
        ax[0].errorbar(n, [r[1]["F"] for r in rows], yerr=[r[1]["F_err"] for r in rows], fmt=marker + "-", color=color,
                       label=label, ms=5, lw=1.2, capsize=2)
        ax[1].errorbar(n, [r[1].get("S", r[1]["S_from_corr"]) for r in rows],
                       yerr=[r[1].get("S_err", r[1]["S_from_corr_err"]) for r in rows], fmt=marker + "-", color=color,
                       label=label, ms=5, lw=1.2, capsize=2)
    for y, t, x, ha in ((0.5, "0.5  もつれの合格ライン", 47.5, "right"), (0.25, "0.25  完全な雑音", 1.0, "left")):
        ax[0].axhline(y, color=MUTED, ls="--", lw=1); ax[0].text(x, y + 0.012, t, fontsize=11, color=MUTED, ha=ha)
    ax[1].axhline(2, color=MUTED, ls="--", lw=1); ax[1].text(47.5, 2.05, "2  事前の示し合わせで出せる上限", fontsize=11, color=MUTED, ha="right")
    ax[1].axhline(2 * 2 ** 0.5, color=MUTED, ls=":", lw=1); ax[1].text(47.5, 2.62, "2.83  理論上の最大", fontsize=11, color=MUTED, ha="right")
    ax[0].set_title("忠実度 F（品質スコア）", fontsize=14, loc="left"); ax[1].set_title("CHSH の S 値", fontsize=14, loc="left")
    ax[0].set_ylim(0.2, 1.0); ax[1].set_ylim(0, 3.0)
    for a in ax:
        a.set_xlabel("中継回数", fontsize=12); a.tick_params(labelsize=11); a.grid(color=RULE, lw=0.7); a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].legend(fontsize=12, frameon=False, loc="upper right")
    fig.suptitle("ibm_kingston、2026年12月1日、各回路2000回の測定", fontsize=10.5, color=MUTED, y=0.995)
    fig.tight_layout(); fig.savefig(OUT / "result_ja.png", dpi=170, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    fig_chip(); fig_swap(); fig_wait(); fig_result()
    print("saved to", OUT)
