"""第2章の数値実験。以下の条件は実行の前に書いて固定した（結果を見た後で変えない）。

(i) 逐次測定をまねる。z上向き |↑> を用意し、角 θ（方位角0）の向きで測り、続けて z で測る。
    確率は状態ベクトルへの射影から計算し、乱数で結果を選ぶ。
    θ = π/3, π/2, 2π/3。独立なシード 11, 22, 33。1条件あたり原子 N = 200000 個。
    比べる理論値：2段目の「+」の割合 cos^2(θ/2)、2段目が「+」の原子の3段目の↑の割合 cos^2(θ/2)、
    2段目が「-」の原子の3段目の↑の割合 sin^2(θ/2)。
    合格：どの割合も |頻度-理論値| <= 4×二項分布の標準誤差 sqrt(p(1-p)/m)（m はその割合の分母）。
    失敗条件：1つでも外れたら不合格（終了コード1）。
    負の対照：z と x の値 Z, X (±1) を各原子が最初から独立に確率1/2で持ち、測定は読むだけの模型で
    θ=π/2 の同じ手順をまねる。予想：2段目の割合は 1/2 で量子論と同じになるが、
    3段目の↑の割合は 1 になり、1/2 と 4 標準誤差を超えて違う。この予想どおりなら対照は成功。
(ii) ラビ振動。H=(ħ/2)(Δσ_z+Ωσ_x) を固有値分解して |↑> を時間発展させ、
    下向きの確率を閉じた式と比べる。Ω=1、Δ=0,1,2、t は [0,20] の2001点。合格：最大の差 < 1e-10。
    乱数は使わない。図 figs/ch02_rabi.pdf をこの計算値から描く。
"""
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SX = np.array([[0, 1], [1, 0]], complex)
SZ = np.diag([1, -1]).astype(complex)
UP = np.array([1, 0], complex)
N = 200_000
SEEDS = (11, 22, 33)
THETAS = (math.pi / 3, math.pi / 2, 2 * math.pi / 3)


def projectors(a):
    _, v = np.linalg.eigh(a)  # 昇順：-1, +1
    return np.outer(v[:, 1], v[:, 1].conj()), np.outer(v[:, 0], v[:, 0].conj())


def prob_and_post(P, psi):
    y = P @ psi
    p = float(np.vdot(y, y).real)
    return p, y / math.sqrt(p)


def check(label, freq, p, m):
    se = math.sqrt(p * (1 - p) / m)
    z = (freq - p) / se
    ok = abs(z) <= 4
    print(f"  {label}: freq={freq:.5f} theory={p:.5f} z={z:+.2f} {'ok' if ok else 'NG'}")
    return ok


def run_quantum():
    ok = True
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for th in THETAS:
            obs = math.sin(th) * SX + math.cos(th) * SZ
            Pn, Mn = projectors(obs)
            Pz, _ = projectors(SZ)
            p_plus, post_p = prob_and_post(Pn, UP)
            _, post_m = prob_and_post(Mn, UP)
            second = rng.random(N) < p_plus
            p_after = np.where(second, prob_and_post(Pz, post_p)[0], prob_and_post(Pz, post_m)[0])
            third = rng.random(N) < p_after
            m1 = int(second.sum())
            print(f"seed={seed} theta={th:.4f}")
            c, s = math.cos(th / 2) ** 2, math.sin(th / 2) ** 2
            ok &= check("stage2 +", m1 / N, c, N)
            ok &= check("stage3 up | +", third[second].mean(), c, m1)
            ok &= check("stage3 up | -", third[~second].mean(), s, N - m1)
    return ok


def run_control():
    ok = True
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        Z = rng.choice([1, -1], size=2 * N)
        X = rng.choice([1, -1], size=2 * N)
        keep = Z == 1
        x = X[keep]
        f2 = float((x == 1).mean())
        f3 = float((Z[keep][x == 1] == 1).mean())
        m3 = int((x == 1).sum())
        print(f"control seed={seed}: stage2={f2:.4f} (quantum 0.5), stage3 up={f3:.4f} (quantum 0.5)")
        ok &= abs(f2 - 0.5) <= 4 * math.sqrt(0.25 / keep.sum())
        ok &= abs(f3 - 0.5) > 4 * math.sqrt(0.25 / m3) and f3 == 1.0
    return ok


def run_rabi():
    t = np.linspace(0, 20, 2001)
    worst = 0.0
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    for D, style in zip((0.0, 1.0, 2.0), ("-", "--", ":")):
        w, v = np.linalg.eigh((D * SZ + SX) / 2)
        amp = np.exp(-1j * np.outer(t, w)) @ (v[1, :] * v[0, :].conj())
        P = np.abs(amp) ** 2
        exact = 1 / (1 + D * D) * np.sin(math.sqrt(1 + D * D) * t / 2) ** 2
        worst = max(worst, float(np.abs(P - exact).max()))
        ax.plot(t, P, style, lw=1.5, label=rf"$\Delta/\Omega={D:g}$")
    ax.set_xlabel(r"$\Omega t$")
    ax.set_ylabel(r"$P(t)$")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_rabi.pdf"
    fig.savefig(out)
    print(f"rabi max |numerical - formula| = {worst:.2e}")
    return worst < 1e-10


if __name__ == "__main__":
    results = [run_quantum(), run_control(), run_rabi()]
    print("PASS" if all(results) else "FAIL", results)
    sys.exit(0 if all(results) else 1)
