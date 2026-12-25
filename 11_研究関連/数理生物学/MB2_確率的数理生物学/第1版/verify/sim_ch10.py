"""第10章の数値実験と図。

目的と比べる理論値（導出は本文の「直接の模擬と、和でしか分からない範囲」）:
  S1 SISモデル(R0=2, Omega=10,20,30, 各4000本)の n*=Omega/2 からの平均絶滅時間と、和の式の値
  S2 SISモデル(Omega=20, 4000本)を準定常分布から始め、T>1/theta の割合と exp(-1)
  S3 切り替えの例(Omega=25,50, 各2000本)の n_a から n_c への平均時間と、和の式の値
  S4 演習10.D1の模型(kappa=1, Omega=50, 2000本)の平均時間と、連立方程式の解（補助の確認）
合格の基準（実行の前に固定）: |推定値-理論値| <= 3 SE、かつ SE <= 0.03*理論値。
シード 20261225（SeedSequence で条件ごとに独立な流れ）。離散化はない（直接法）。
失敗条件: どれか1つでも基準を外れたら非0で終了する。シードを変えてやり直さない。
"""
import math
import pathlib
import sys
from multiprocessing import Pool

import matplotlib
import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261225
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs"
fp = lambda x: 0.1 + 2 * x**2 / (1 + x**2)
dF = lambda x: 4 * x / (1 + x**2) ** 2 - 1
A_, B_, C_ = (brentq(lambda x: fp(x) - x, l, u) for l, u in [(0.01, 0.3), (0.3, 0.8), (1.0, 3.0)])


def sim_bd(task):
    """1成分の直接法。各本が target に着くまでの時間。"""
    kind, Om, M, start, target, ss = task
    rng = np.random.default_rng(ss)
    n = np.array(start) if np.ndim(start) else np.full(M, start)
    t = np.zeros(M)
    alive = np.arange(M)
    while alive.size:
        m = n[alive]
        lam = 2 * m * (1 - m / Om) if kind == "sis" else Om * fp(m / Om)
        tot = lam + m
        t[alive] += rng.exponential(size=alive.size) / tot
        m = m + np.where(rng.random(alive.size) * tot < lam, 1, -1)
        n[alive] = m
        alive = alive[m != target]
    return t


def sim_gene(task):
    Om, M, start, target, ss = task
    rng = np.random.default_rng(ss)
    n = np.full(M, start); s = np.zeros(M, dtype=int); t = np.zeros(M)
    alive = np.arange(M)
    while alive.size:
        m, g = n[alive], s[alive]
        sw = Om * np.where(g == 0, (m / Om) ** 2, 1.0)
        prod = Om * np.where(g == 0, 0.1, 2.1)
        tot = sw + prod + m
        t[alive] += rng.exponential(size=alive.size) / tot
        u = rng.random(alive.size) * tot
        flip = u < sw
        s[alive] = np.where(flip, 1 - g, g)
        m = m + np.where(flip, 0, np.where(u < sw + prod, 1, -1))
        n[alive] = m
        alive = alive[m < target]
    return t


def sis_h(N, R0=2):
    D = 0.0
    Ds = []
    for k in range(N, 0, -1):
        D = 1 / k + (R0 * k * (1 - k / N) / k) * D
        Ds.append(D)
    return np.cumsum(Ds[::-1])


def switch_time(Om, na, nc):
    lw = np.concatenate([[0], np.cumsum([math.log(Om * fp((n - 1) / Om) / n) for n in range(1, nc)])])
    cum = np.logaddexp.accumulate(lw)
    k = np.arange(na, nc)
    v = cum[k] - lw[k] - np.log(Om * fp(k / Om))
    return float(np.logaddexp.reduce(v))


def gene_exact(Om, start, target):
    rows, cols, vals = [], [], []
    for n in range(target):
        for s in (0, 1):
            sw = Om * ((n / Om) ** 2 if s == 0 else 1.0)
            prod = Om * (0.1 if s == 0 else 2.1)
            i = 2 * n + s
            rows += [i, i]; cols += [i, 2 * n + 1 - s]; vals += [sw + prod + n, -sw]
            if n + 1 < target:
                rows.append(i); cols.append(i + 2); vals.append(-prod)
            if n > 0:
                rows.append(i); cols.append(i - 2); vals.append(-n)
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * target, 2 * target))
    return float(spsolve(A, np.ones(2 * target))[2 * start])


def qsd(N, R0=2):
    n = np.arange(1, N + 1)
    lam = R0 * n * (1 - n / N)
    Q = np.diag(-(lam + n)) + np.diag(lam[:-1], 1) + np.diag(n[1:] * 1.0, -1)
    ev, V = np.linalg.eig(Q.T)
    i = np.argmax(ev.real)
    v = V[:, i].real
    return -ev[i].real, v / v.sum()


def path(rng, rates, n0, T):
    t, n = 0.0, n0
    ts, ns = [0.0], [n0]
    while t < T and n >= 0:
        lam, mu = rates(n)
        if lam + mu == 0:
            break
        t += rng.exponential() / (lam + mu)
        n += 1 if rng.random() * (lam + mu) < lam else -1
        ts.append(min(t, T))
        ns.append(n)
    return ts, ns


def plot_paths(s1, s2):
    """説明のための道の図（合否の基準には使わない）。"""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ts, ns = path(np.random.default_rng(s1), lambda n: (40 * fp(n / 40), n), 5, 1500.0)
    ax[0].step(ts, ns, where="post", lw=0.4)
    for z in (A_, B_, C_):
        ax[0].axhline(40 * z, color="k", ls=":", lw=0.8)
    ax[0].set_xlabel("time"); ax[0].set_ylabel(r"$n$")
    for s in s2.spawn(4):
        ts, ns = path(np.random.default_rng(s), lambda n: (2 * n * (1 - n / 20), n), 10, 250.0)
        ax[1].step(ts, ns, where="post", lw=0.5)
    ax[1].set_xlabel("time"); ax[1].set_ylabel(r"$n$")
    fig.tight_layout()
    fig.savefig(FIG / "ch10_paths.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_qsd():
    N = 40
    th, nu = qsd(N)
    n = np.arange(1, N + 1)
    x = n / N
    S = np.full(N, np.nan)
    inner = x < 1
    xi = x[inner]
    # S(x) = int_{1/2}^x log(f_-/f_+) = -x log 2 + (1-x) log(1-x) + x + 定数
    S[inner] = -xi * math.log(2) + (1 - xi) * np.log(1 - xi) + xi
    S -= np.nanmin(S)
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.bar(n, nu, color="0.7", label="QSD")
    ax.plot(n[inner], nu.max() * np.exp(-N * S[inner]), "C0-", label=r"$e^{-\Omega S}$")
    ax.set_xlabel(r"$n$"); ax.set_ylabel("probability"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "ch10_qsd.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ss = np.random.SeedSequence(SEED).spawn(10)
    th, nu = qsd(20)
    start_q = np.random.default_rng(ss[9]).choice(np.arange(1, 21), size=4000, p=nu)
    tasks = [("sis", N, 4000, N // 2, 0, ss[i]) for i, N in enumerate([10, 20, 30])]
    tasks.append(("sis", 20, 4000, start_q, 0, ss[3]))
    sw = []
    for i, Om in enumerate([25, 50]):
        na, nc = int(round(A_ * Om)), int(round(C_ * Om))
        sw.append((Om, na, nc))
        tasks.append(("sw", Om, 2000, na, nc, ss[4 + i]))
    na50, nc50 = sw[1][1], sw[1][2]
    with Pool(6) as pool:
        gene_job = pool.apply_async(sim_gene, ((50, 2000, na50, nc50, ss[6]),))
        res = pool.map(sim_bd, tasks)
        gene = gene_job.get()
    rows, fails = [], 0

    def judge(name, sample, exact):
        nonlocal fails
        m = sample.mean(); se = sample.std(ddof=1) / math.sqrt(sample.size)
        good = abs(m - exact) <= 3 * se and se <= 0.03 * exact
        fails += not good
        print(f"{name}: est={m:.5g} SE={se:.3g} exact={exact:.5g} z={(m - exact) / se:.2f} {'OK' if good else 'NG'}")
        rows.append((name, m, se, exact))

    for i, N in enumerate([10, 20, 30]):
        judge(f"S1:{N}", res[i], float(sis_h(N)[N // 2 - 1]))
    judge("S2", (res[3] > 1 / th).astype(float), math.exp(-1))
    for i, (Om, na, nc) in enumerate(sw):
        judge(f"S3:{Om}", res[4 + i], math.exp(switch_time(Om, na, nc)))
    judge("S4", gene, gene_exact(50, na50, nc50))

    labels = {"S1:10": r"S1 SIS，$\Omega=10$，平均時間", "S1:20": r"S1 SIS，$\Omega=20$，平均時間",
              "S1:30": r"S1 SIS，$\Omega=30$，平均時間", "S2": r"S2 準定常分布から，$P(T>1/\theta)$",
              "S3:25": r"S3 切り替え，$\Omega=25$，平均時間", "S3:50": r"S3 切り替え，$\Omega=50$，平均時間"}
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"量 & 模擬の値 & $\SE$ & 厳密な値 \\", r"\midrule"]
    for name, m, se, ex in rows:
        if name in labels:
            d = 3 if ex < 1 else 1
            lines.append(f"{labels[name]} & ${m:.{d}f}$ & ${se:.{max(d, 2)}f}$ & ${ex:.{d}f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    FIG.mkdir(exist_ok=True)
    (FIG / "ch10_simtable.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    Oms = np.arange(20, 201, 2)
    exact = [switch_time(int(o), int(round(A_ * o)), int(round(C_ * o))) / math.log(10) for o in Oms]
    Da = 0.030560292
    pre = 2 * math.pi / math.sqrt(abs(dF(A_) * dF(B_))) * math.sqrt(fp(B_) / fp(A_))
    ax[0].plot(Oms, exact, "-", color="C0", label="exact sum")
    ax[0].plot(Oms, (math.log(pre) + Oms * Da) / math.log(10), "--", color="C1", label="Gaussian prefactor")
    ax[0].plot(Oms, Oms * Da / math.log(10), ":", color="C3", label=r"$e^{\Omega\Delta_a}$")
    ax[0].plot([25, 50], [math.log10(r[1]) for r in rows if r[0].startswith("S3")], "o", color="k", label="simulation")
    ax[0].set_xlabel(r"$\Omega$"); ax[0].set_ylabel(r"$\log_{10}$ mean time"); ax[0].legend(fontsize=7)
    T = res[3]
    ax[1].hist(T, bins=30, range=(0, 6 / th), density=True, color="0.7", label="simulation")
    tt = np.linspace(0, 6 / th, 200)
    ax[1].plot(tt, th * np.exp(-th * tt) / (1 - math.exp(-6)), "-", color="C0", label=r"Exp($\theta$)")
    ax[1].set_xlabel(r"extinction time $T$"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "ch10_times.pdf", metadata={"CreationDate": None})
    plot_paths(ss[7], ss[8])
    plot_qsd()
    if fails:
        sys.exit(1)
    print("sim_ch10: all criteria passed")


if __name__ == "__main__":
    main()
