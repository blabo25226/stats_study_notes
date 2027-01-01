"""第10章の数値実験: 2次元イジング模型 (L x L, 周期境界, J = k_B = 1) の厳密な計算.

乱数は使わない. 1行目の向きを固定し、残りの行を1点ずつ足す転送行列で、
上向きの数ごとの重み (M の分布) を厳密に求める (浮動小数点の丸めを除く).

測る量 (N = L*L, M はスピンの和):
  chi'(T) = (<M^2> - <|M|>^2) / (N T)   (1点あたり. 有限の系で山をもつ)
  S_c     = <M^2>/N  を厳密な臨界温度 Tc = 2/log(1+sqrt 2) で
  U(T)    = 1 - <M^4>/(3 <M^2>^2)       (ビンダーのキュムラント)

実行の前に決めた合否の基準 (結果を見た後に変えない):
  (a) L = 4 で、全部の 2^16 配置を数えた値と、M の分布が相対誤差 1e-10 以内で合う.
  (b) chi' の山の高さから L = 8 と 10 で求めた指数 log(h10/h8)/log(10/8) が
      7/4 から 0.15 以内.
  (c) Tc での <M^2>/N から同じように求めた指数が 7/4 から 0.05 以内.
どれかが外れたら不合格と表示して非0で終了し、そのまま報告する.
大きさは L = 4, 6, 8, 10 に固定する.
"""
import math
import multiprocessing as mp
import pathlib
import sys

import numpy as np

SIZES = [4, 6, 8, 10]
TC = 2.0 / math.log(1.0 + math.sqrt(2.0))
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def rows_up_to_symmetry(L):
    """1行目の配置を、巡回、左右反転、スピンの反転でまとめる: (代表, 個数, 反転が別の組か)."""
    seen, out = set(), []
    mask = (1 << L) - 1
    for r in range(1 << L):
        if r in seen:
            continue
        orbit = set()
        for x in (r, int(format(r, f"0{L}b")[::-1], 2)):
            for k in range(L):
                orbit.add(((x << k) | (x >> (L - k))) & mask)
        flipped = {mask ^ x for x in orbit}
        seen |= orbit | flipped
        out.append((r, len(orbit), flipped != orbit))
    return out


def m_distribution(L, T):
    """P(上向きの数 = n), n = 0..L*L."""
    K, N, S = 1.0 / T, L * L, 1 << L
    bits = np.array([[(s >> j) & 1 for j in range(L)] for s in range(S)])
    spin = 2 * bits - 1
    total = np.zeros(N + 1)
    for r, mult, paired in rows_up_to_symmetry(L):
        V = np.zeros((S, N + 1))
        V[r, bits[r].sum()] = math.exp(K * float(np.dot(spin[r], np.roll(spin[r], 1))))
        for _row in range(1, L):
            for j in range(L):
                low = 1 << j
                A = V.reshape(S // (2 * low), 2, low, N + 1)
                B = np.zeros_like(A)
                lowspin = spin[:low]          # 下位 j ビット = この行で置き終えた点
                left = np.zeros(low)
                if j > 0:
                    left = left + lowspin[:, j - 1]
                if j == L - 1:
                    left = left + lowspin[:, 0]   # 横の周期境界
                for new in (0, 1):
                    s = 2 * new - 1
                    part = 0.0
                    for old in (0, 1):
                        w = np.exp(K * s * ((2 * old - 1) + left))
                        part = part + A[:, old, :, :] * w[None, :, None]
                    if new:
                        B[:, new, :, 1:] = part[:, :, :-1]
                    else:
                        B[:, new, :, :] = part
                V = B.reshape(S, N + 1)
        close = np.exp(K * (spin @ spin[r]))     # 最後の行と1行目
        d = close @ V
        if paired:                               # 全部反転した1行目の分 (M -> -M)
            d = d + d[::-1]
        total += mult * d
    return total / total.sum()


def quantities(args):
    L, T = args
    P = m_distribution(L, T)
    N = L * L
    M = 2 * np.arange(N + 1) - N
    m2 = float(P @ M.astype(float) ** 2)
    ab = float(P @ np.abs(M))
    m4 = float(P @ M.astype(float) ** 4)
    return (m2 - ab * ab) / (N * T), m2 / N, 1.0 - m4 / (3.0 * m2 * m2)


def brute_force_L4(T):
    K = 1.0 / T
    cfg = np.arange(1 << 16)
    s = np.array([2 * ((cfg >> k) & 1) - 1 for k in range(16)]).reshape(4, 4, -1)
    E = -(s * np.roll(s, 1, 0)).sum((0, 1)) - (s * np.roll(s, 1, 1)).sum((0, 1))
    n = ((s + 1) // 2).sum((0, 1))
    P = np.bincount(n, weights=np.exp(-K * E), minlength=17)
    return P / P.sum()


def main():
    ok = True
    for T in (1.5, TC, 3.5):
        a, b = m_distribution(4, T), brute_force_L4(T)
        err = float(np.max(np.abs(a / b - 1)))
        print(f"(a) L=4 T={T:.4f} 最大相対誤差 {err:.2e}")
        ok &= err <= 1e-10

    Ts = np.linspace(1.6, 3.4, 19)
    with mp.Pool() as pool:
        curve_args = [(L, float(T)) for L in SIZES for T in Ts]
        curves = pool.map(quantities, curve_args, chunksize=1)
        atc = pool.map(quantities, [(L, TC) for L in SIZES])
    chi = {L: [curves[i * len(Ts) + k][0] for k in range(len(Ts))] for i, L in enumerate(SIZES)}
    U = {L: [curves[i * len(Ts) + k][2] for k in range(len(Ts))] for i, L in enumerate(SIZES)}

    # chi' の山は放物線の頂点を、U の曲線の交点ははさみうち法を、まとめて3回詰める
    pairs = list(zip(SIZES, SIZES[1:]))
    brk = []
    for L1, L2 in pairs:
        d = np.array(U[L2]) - np.array(U[L1])
        n = next(n for n in range(len(Ts) - 1) if d[n] > 0 >= d[n + 1])
        brk.append([float(Ts[n]), float(d[n]), float(Ts[n + 1]), float(d[n + 1])])
    with mp.Pool() as pool:
        near = {}
        for L in SIZES:
            n = int(np.argmax(chi[L]))
            near[L] = {float(Ts[t]): chi[L][t] for t in (n - 1, n, n + 1)}
        for step in (0.04, 0.015, 0.006):
            jobs = []
            for L in SIZES:
                x = sorted(near[L], key=near[L].get)[-3:]
                c = np.polyfit(x, [near[L][t] for t in x], 2)
                v = float(-c[1] / (2 * c[0]))
                jobs += [(L, v - step), (L, v), (L, v + step)]
            xs = [a - fa * (b - a) / (fb - fa) for a, fa, b, fb in brk]
            cross = [(L, x) for (L1, L2), x in zip(pairs, xs) for L in (L1, L2)]
            # 大きい L から順に渡して、待ち時間を減らす
            every = sorted(jobs + cross, key=lambda job: -job[0])
            res = dict(zip(every, pool.map(quantities, every, chunksize=1)))
            for job in jobs:
                near[job[0]][job[1]] = res[job][0]
            for (L1, L2), x, b in zip(pairs, xs, brk):
                fx = res[(L2, x)][2] - res[(L1, x)][2]
                if fx > 0:
                    b[0], b[1], b[3] = x, fx, b[3] / 2
                else:
                    b[2], b[3], b[1] = x, fx, b[1] / 2
    peaks = [max(near[L].items(), key=lambda kv: kv[1]) for L in SIZES]

    def eff(v1, v2, L1, L2):
        return math.log(v2 / v1) / math.log(L2 / L1)

    rows = []
    for i, L in enumerate(SIZES):
        T, h = peaks[i]
        yh = yc = None
        if i:
            yh = eff(peaks[i - 1][1], h, SIZES[i - 1], L)
            yc = eff(atc[i - 1][1], atc[i][1], SIZES[i - 1], L)
        rows.append((L, T, h, yh, atc[i][1], yc, atc[i][2]))
        print(f"L={L:2d} 山の温度 {T:.3f} 高さ {h:.4f} 指数 {yh} | Tcの<M^2>/N {atc[i][1]:.4f} 指数 {yc} | U(Tc) {atc[i][2]:.4f}")

    yh, yc = rows[-1][3], rows[-1][5]
    print(f"(b) 山の高さの指数 {yh:.4f} (基準 1.75±0.15)")
    print(f"(c) Tc の指数 {yc:.4f} (基準 1.75±0.05)")
    ok &= abs(yh - 1.75) <= 0.15 and abs(yc - 1.75) <= 0.05

    for (L1, L2), (a, fa, b, fb) in zip(pairs, brk):
        print(f"U の交点 L={L1},{L2}: T={a - fa * (b - a) / (fb - fa):.4f} (Tc={TC:.4f})")

    FIGS.mkdir(exist_ok=True)
    with open(FIGS / "ch10_table.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{rrrrrrr}\n\\toprule\n")
        f.write("$L$ & 山の温度 & 山の高さ & 指数 & $T_c$の$\\langle M^2\\rangle/N$ & 指数 & $T_c$の$U_L$\\\\\n\\midrule\n")
        for L, T, h, y1, s, y2, u in rows:
            a = "---" if y1 is None else f"{y1:.3f}"
            b = "---" if y2 is None else f"{y2:.3f}"
            f.write(f"{L} & {T:.3f} & {h:.3f} & {a} & {s:.3f} & {b} & {u:.4f}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for L, ls in zip(SIZES, [":", "-.", "--", "-"]):
        ax[0].plot(Ts, chi[L], ls, label=f"L={L}")
        ax[1].plot(Ts, U[L], ls, label=f"L={L}")
    for a, lab in zip(ax, [r"$\chi'$", r"$U_L$"]):
        a.axvline(TC, color="gray", lw=0.7)
        a.set_xlabel(r"$k_BT/J$")
        a.set_ylabel(lab)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch10_sim.pdf")
    print("合格" if ok else "不合格")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
