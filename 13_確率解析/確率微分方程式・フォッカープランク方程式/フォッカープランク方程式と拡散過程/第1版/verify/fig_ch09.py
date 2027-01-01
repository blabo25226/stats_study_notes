"""第9章の数値実験（相対エントロピーの減衰）と図・表の作成。

目的: OU過程 dX=-X dt+sqrt2 dW の H(t) を、解析解 (eq:09-KLgauss) と第15章の有限体積法で比べる。
乱数は使わない（統計誤差なし）。誤差は空間・時間の刻みと区間の打ち切り。
合格の基準（実行前に固定）:
  (1) N=400, dt=1e-3 で t=0.5,1,2 の相対誤差が 0.5% 以下（A, B とも）
  (2) t=1 の誤差が N=100,200,400 で次数 1.8 以上 2.2 以下（dt=2e-4 に固定）
  (3) 離散の H がどの時間刻みでも増えない（許容 1e-13）
失敗条件: どれか1つでも満たさなければ非0で終了。
"""
import pathlib
import sys
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fv_ch15 import operator
import scipy.sparse as sp
from scipy.sparse.linalg import splu

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
CASES = {"A": (2.0, 1.0), "B": (0.0, 0.25)}


def exact(t, m0, v0):
    m = m0 * np.exp(-t)
    v = 1 + (v0 - 1) * np.exp(-2 * t)
    return 0.5 * (m * m + v - 1 - np.log(v))


def run(N, dt, m0, v0, times):
    x, h, Q, _, _ = operator(lambda y: y * y / 2, lambda y: np.ones_like(y), -8.0, 8.0, N)
    pi = np.exp(-x * x / 2)
    pi /= pi.sum() * h
    P = np.exp(-(x - m0) ** 2 / (2 * v0))
    P /= P.sum() * h

    def ent(P):
        pos = P > 0
        return h * np.sum(P[pos] * np.log(P[pos] / pi[pos]))

    I = sp.identity(N, format="csc")
    A = splu((I - 0.5 * dt * Q).tocsc())
    R = (I + 0.5 * dt * Q).tocsr()
    marks = {int(round(t / dt)): t for t in times}
    out, prev, worst = {}, ent(P), -np.inf
    if 0 in marks:
        out[0.0] = prev
    for n in range(1, max(marks) + 1):
        P = A.solve(R @ P)
        cur = ent(P)
        worst = max(worst, cur - prev)
        prev = cur
        if n in marks:
            out[marks[n]] = cur
    return out, worst


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__, "python", sys.version.split()[0])
    ok = True
    times = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    res = {}
    for k, (m0, v0) in CASES.items():
        out, worst = run(400, 1e-3, m0, v0, times)
        res[k] = out
        for t in (0.5, 1.0, 2.0):
            rel = abs(out[t] - exact(t, m0, v0)) / exact(t, m0, v0)
            print(k, "t", t, "H", exact(t, m0, v0), "rel", rel)
            ok &= rel <= 0.005
        print(k, "max increase", worst)
        ok &= worst <= 1e-13
        errs = []
        for N in (100, 200, 400):
            o, w = run(N, 2e-4, m0, v0, [1.0])
            errs.append(abs(o[1.0] - exact(1.0, m0, v0)))
            ok &= w <= 1e-13
        orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
        print(k, "errors", errs, "orders", orders)
        ok &= all(1.8 <= r <= 2.2 for r in orders)

    FIGS.mkdir(exist_ok=True)
    rows = [r"\begin{tabular}{ccc}", r"\toprule", r"$t$ & A：$H(t)$ & B：$H(t)$ \\", r"\midrule"]
    for t in (0.0, 0.5, 1.0, 2.0):
        cells = []
        for k, (m0, v0) in CASES.items():
            e = exact(t, m0, v0)
            rel = abs(res[k][t] - e) / e
            s = f"{e:.4f}" if e >= 0.001 else f"{e:.2e}"
            if e < 0.001:
                mant, ex = s.split("e")
                s = rf"${mant}\times10^{{{int(ex)}}}$"
            r = f"{100 * rel:.4f}"
            cells.append(f"{s}（{r}\\%）")
        rows.append(f"{t:g} & {cells[0]} & {cells[1]} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (FIGS / "ch09_table.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm",
                         "font.family": ["Yu Mincho", "serif"], "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    tt = np.linspace(0, 2, 200)
    styles = {"A": ("-", "o"), "B": ("--", "s")}
    for k, (m0, v0) in CASES.items():
        ls, mk = styles[k]
        ax.semilogy(tt, exact(tt, m0, v0) / exact(0, m0, v0), "k" + ls, label=f"{k}：解析解")
        ax.semilogy(times, [res[k][t] / res[k][0.0] for t in times], "k" + mk,
                    mfc="none", label=f"{k}：有限体積法")
    ax.semilogy(tt, np.exp(-4 * tt), "k:", label=r"$e^{-4t}$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$H(t)/H(0)$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch09_decay.pdf", metadata={"CreationDate": None})
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
