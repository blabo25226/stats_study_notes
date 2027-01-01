"""第27章の数値実験（乱数を使わない）。結果を見る前に固定した合否の基準。

(1) H = -1/2 d^2/dx^2 + 1/2 x^2 を (-8, 8)（両端 0）で中心差分。内点数 N = 199, 399, 799。
    小さい方から 4 個の固有値（理論値 n + 1/2）の誤差が、刻みを半分にするごとに
    1/3.5 ～ 1/4.5 倍（2次の収束）。最も細かい格子の相対誤差が 1e-3 以下。
(2) (0, 1) の -d^2/dx^2。ディリクレは節点 x_j = j h（h = 1/M）、ノイマンは区間の中点
    x_j = (j - 1/2) h、周期は巡回行列。M = 100, 200, 400。
    0 でない小さい方の固有値（各境界条件で 3 個。周期は重複を数える）に (1) と同じ基準。
    ノイマンと周期の固有値 0 は絶対値 1e-6 以下。
(3) 基底で N = 5, 20, 80 に切った Q, P の行列で QP - PQ が
    i diag(1, ..., 1, 1 - N)（各成分の誤差 1e-10 以下）、トレースの絶対値 1e-10 以下。

不合格なら非 0 で終わる。表を ../figs/ch27_table.tex に書く。
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def tri(main, off):
    return np.diag(main) + np.diag(off, 1) + np.diag(off, -1)


def osc(N, L=8.0):
    h = 2 * L / (N + 1)
    x = -L + h * np.arange(1, N + 1)
    return np.linalg.eigvalsh(tri(1 / h**2 + 0.5 * x**2, -0.5 / h**2 * np.ones(N - 1)))


def box(kind, M):
    h = 1.0 / M
    if kind == "D":
        n = M - 1
        A = tri(2 * np.ones(n), -np.ones(n - 1))
    elif kind == "N":
        d = 2 * np.ones(M)
        d[0] = d[-1] = 1
        A = tri(d, -np.ones(M - 1))
    else:
        A = tri(2 * np.ones(M), -np.ones(M - 1))
        A[0, -1] = A[-1, 0] = -1
    return np.linalg.eigvalsh(A / h**2)


rows = []


def study(name, levels, spectrum, exact, skip):
    errs = []
    for lev in levels:
        ev = spectrum(lev)
        if skip:
            check(abs(ev[0]) <= 1e-6, f"{name}: zero eigenvalue {ev[0]}")
        errs.append(np.abs(ev[skip:skip + len(exact)] - exact))
    errs = np.array(errs)
    for k in range(len(exact)):
        for i in range(2):
            r = errs[i, k] / errs[i + 1, k]
            check(3.5 <= r <= 4.5, f"{name}: ratio {r:.3f} (eig {k})")
        check(errs[2, k] / exact[k] <= 1e-3, f"{name}: rel error {errs[2, k] / exact[k]:.2e}")
    return errs


e = study("oscillator", [199, 399, 799], osc, np.array([0.5, 1.5, 2.5, 3.5]), 0)
for k in (0, 3):
    rows.append((f"調和振動子 ${2 * k + 1}/2$", e[:, k]))
pi2 = np.pi**2
for kind, label, exact, skip in [
    ("D", r"ディリクレ $\pi^2$", np.array([1, 4, 9]) * pi2, 0),
    ("N", r"ノイマン $\pi^2$", np.array([1, 4, 9]) * pi2, 1),
    ("P", r"周期 $4\pi^2$", np.array([4, 4, 16]) * pi2, 1),
]:
    e = study(kind, [100, 200, 400], lambda M, kind=kind: box(kind, M), exact, skip)
    rows.append((label, e[:, 0]))

for N in (5, 20, 80):
    a = np.diag(np.sqrt(np.arange(1, N)), 1)
    Q = (a + a.T) / np.sqrt(2)
    P = (a - a.T) / (1j * np.sqrt(2))
    C = Q @ P - P @ Q
    d = np.ones(N)
    d[-1] = 1 - N
    check(np.max(np.abs(C - 1j * np.diag(d))) <= 1e-10, f"commutator N={N}")
    check(abs(np.trace(C)) <= 1e-10, f"trace N={N}")


def fmt(v):
    m, ex = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(ex)}}}$"


out = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
       r"固有値（理論値） & 粗い格子の誤差 & 中の格子の誤差 & 細かい格子の誤差 \\", r"\midrule"]
out += [name + " & " + " & ".join(fmt(v) for v in errs) + r" \\" for name, errs in rows]
out += [r"\bottomrule", r"\end{tabular}"]
(HERE.parent / "figs" / "ch27_table.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
for name, errs in rows:
    print(name.encode("unicode_escape").decode()[:40], errs)
# 図（合否の基準には使わない。結果の後で加えた）
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.size"] = 9
z = np.linspace(0, 1, 801)
# 凡例の日本語を表示するためのフォント（この図だけ）
matplotlib.rcParams["font.family"] = ["MS Gothic"]
matplotlib.rcParams["pdf.fonttype"] = 42
plt.figure(figsize=(5.6, 2.5))
plt.plot(z, 2 * np.sin(np.pi * z) ** 2, color="0.6", lw=2.5, label="ディリクレ（全 $t$）")
for tt, ls in ((0.05, "-"), (0.1, "--")):
    out = 2 * np.sqrt(2) / np.pi * np.ones_like(z, dtype=complex)
    for n in range(2, 201, 2):
        out += 4 / (np.pi * (1 - n**2)) * np.exp(-1j * tt * (n * np.pi) ** 2) * np.sqrt(2) * np.cos(n * np.pi * z)
    plt.plot(z, np.abs(out) ** 2, ls, lw=1.2, label=rf"ノイマン（$t={tt}$）")
plt.xlabel("$x$")
plt.ylabel(r"$|\psi(t,x)|^2$")
plt.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(HERE.parent / "figs" / "ch27_neumann.pdf", metadata={"CreationDate": None})
plt.close()

if fails:
    print("FAIL", fails)
    sys.exit(1)
print("all criteria passed")
