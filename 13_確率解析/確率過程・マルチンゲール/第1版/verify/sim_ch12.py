"""PR3 第12章：[M] と <M> の比較、安定収束を分布収束に弱めた反例の数値実験と、図 fig:12-sim。

目的：定理 thm:12-jump と thm:second の [M]、<M> の関係、反例 cex:12-stud・cex:12-random の数値を
  モンテカルロで検査する（証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20261242。8 本の独立な系列（SeedSequence.spawn）、1本 5万、合計 N=40万。ProcessPoolExecutor で並列。
  実験1（連続な補償過程）：λ=2、t=5。N_t ~ Po(λt)。M=N-λt、[M]=N、<M>=λt。
  実験2（跳ぶ補償過程）：K=20 回の独立な試行、成功確率 p=0.3。M=Σ(η-p)、[M]=Σ(η-p)^2、<M>=Kp(1-p)、A=Kp。
  実験3（cex:12-stud）：V, V' は {1,4} を確率 1/2、Z~N(0,1)、独立。R=sqrt(V'/V) Z。
  実験4（cex:12-random）：W_1 ~ N(0,1)、M_1=(W_1^2-1)/2。
  実験5（enshu:12-D1）：n=5 人、T_i ~ Exp(1)、U_i ~ Exp(1/2)、独立、t=1、τ=max X_i。
    R=S^(t∧τ)/S(t∧τ)、I=∫_0^{t∧τ}(S^(s-)/S(s))^2 λ/Y_s ds（区間ごとに厳密に積分）、I0=∫_0^{t∧τ}λ/Y_s ds。
    独立検証の後に加えた。系列は spawn の 10 番目以降で、実験1〜4 の乱数は変わらない。

比べる量と理論値
  (i)   実験1：E[M^2]=λt=10、E[[M]]=10、E[M^2-[M]]=0。
  (ii)  実験2：E[M^2]=4.2、E[[M]]=4.2、E[M^2-[M]]=0。さらに E[M^2] は A の平均 6 と違うこと。
  (iii) 実験3：E[R^2]=25/16、P(|R|>1.96)=(P(|Z|>3.92)+2P(|Z|>1.96)+P(|Z|>0.98))/4（erfc で計算）。
  (iv)  実験4：E[M_1^2]=1/2、P(M_1<=-1)=0、P(M_1>=1)=P(W_1^2>=3)。
  (v)   実験5：E[R]=1、E[(R-1)^2-I]=0（I は分散の式の中身）。

合否の基準（結果を見る前に固定した）
  (i)〜(v) の推定値と理論値の差はどれも 4 SE 以内（SE は標本標準偏差/sqrt N）。P(M_1<=-1) は厳密に 0。
  失敗条件の確認：
    (F1) 実験2の E[M^2] は A=6 から 4 SE を超えて離れる。
    (F2) 実験3の E[R^2] は 1 から 4 SE を超えて離れる。
    (F3) 実験5で、I の代わりに I0（(S^(s-)/S(s))^2 を落とした式）を使うと、平均の差が 4 SE を超える。

図 ../figs/ch12_sim.pdf：左は λ=2、[0,5] の 1本の道（[M]=N と <M>=λt）。右は実験2の 1本の道（20回）。
  図の道は別の系列（spawn の9番目）で作り、合否の判定には使わない。
使い方: python sim_ch12.py
"""
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED, NSEQ, PER = 20261242, 8, 50_000
N = NSEQ * PER
LAM, T, K, P = 2.0, 5.0, 20, 0.3
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch12_sim.pdf"


def two_sided(x):
    return math.erfc(x / math.sqrt(2))


def one(ss):
    rng = np.random.default_rng(ss)
    n = rng.poisson(LAM * T, PER).astype(float)
    m1 = n - LAM * T
    eta = (rng.random((PER, K)) < P).astype(float)
    m2 = (eta - P).sum(1)
    qv2 = ((eta - P) ** 2).sum(1)
    v = np.where(rng.random(PER) < 0.5, 1.0, 4.0)
    vp = np.where(rng.random(PER) < 0.5, 1.0, 4.0)
    r = np.sqrt(vp / v) * rng.standard_normal(PER)
    w = rng.standard_normal(PER)
    x = (w**2 - 1) / 2
    cols = [m1**2, n, m1**2 - n,
            m2**2, qv2, m2**2 - qv2,
            r**2, (np.abs(r) > 1.96).astype(float),
            x**2, (x <= -1).astype(float), (x >= 1).astype(float)]
    return np.array([[c.sum(), (c**2).sum()] for c in cols])


def km(ss, n=5, t=1.0):
    """実験5：(R, (R-1)^2-I, (R-1)^2-I0, I) の和と2乗和"""
    rng = np.random.default_rng(ss)
    life = rng.exponential(1.0, (PER, n))
    cens = rng.exponential(2.0, (PER, n))
    x = np.minimum(life, cens)
    order = np.argsort(x, axis=1)
    x = np.take_along_axis(x, order, 1)
    d = np.take_along_axis(life <= cens, order, 1)
    surv = np.ones(PER)
    a = np.zeros(PER)
    i1, i0 = np.zeros(PER), np.zeros(PER)
    for k in range(n):
        y = n - k                       # 区間 (X_(k), X_(k+1)] でのリスク数
        b = np.minimum(x[:, k], t)
        i1 += surv**2 * (np.exp(2 * b) - np.exp(2 * a)) / (2 * y)
        i0 += (b - a) / y
        surv = np.where(d[:, k] & (x[:, k] <= t), surv * (1 - 1 / y), surv)
        a = b
    r = surv * np.exp(a)                # a = t∧τ
    cols = [r, (r - 1) ** 2 - i1, (r - 1) ** 2 - i0, i1]
    return np.array([[c.sum(), (c**2).sum()] for c in cols])


def figure(ss):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(ss)
    times = []
    s = rng.exponential(1 / LAM)
    while s <= T:
        times.append(s)
        s += rng.exponential(1 / LAM)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7), constrained_layout=True)
    grid = np.concatenate([[0.0], times, [T]])
    jumps = np.arange(len(times) + 1)
    a.step(grid, np.concatenate([jumps, [jumps[-1]]]), where="post", color="C0", label=r"$[M]_t=N_t$")
    a.plot([0, T], [0, LAM * T], "--", color="C3", label=r"$\langle M\rangle_t=\lambda t$")
    a.set_title("連続な補償過程（ポアソン過程）")
    eta = (rng.random(K) < P).astype(float)
    k = np.arange(K + 1)
    qv = np.concatenate([[0], np.cumsum((eta - P) ** 2)])
    b.step(k, qv, where="post", color="C0", label=r"$[M]$")
    b.step(k, P * (1 - P) * k, where="post", color="C3", linestyle="--", label=r"$\langle M\rangle$")
    b.step(k, P * k, where="post", color="0.5", linestyle=":", label=r"$A$")
    b.set_title("跳ぶ補償過程（整数時刻の試行）")
    for ax in (a, b):
        ax.set_xlabel("$t$")
        ax.legend(frameon=False, loc="upper left", fontsize=8)
        ax.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, seed={SEED}, N={N}")
    seqs = np.random.SeedSequence(SEED).spawn(2 * NSEQ + 1)
    with ProcessPoolExecutor() as ex:
        acc = sum(ex.map(one, seqs[:NSEQ]))
        acc5 = sum(ex.map(km, seqs[NSEQ + 1:]))
    mean = acc[:, 0] / N
    se = np.sqrt(np.maximum(acc[:, 1] / N - mean**2, 0) / N)
    ptail = (two_sided(3.92) + 2 * two_sided(1.96) + two_sided(0.98)) / 4
    theory = [LAM * T, LAM * T, 0, K * P * (1 - P), K * P * (1 - P), 0, 25 / 16, ptail,
              0.5, 0, two_sided(math.sqrt(3))]
    names = ["E M^2 (Po)", "E [M] (Po)", "E M^2-[M] (Po)", "E M^2 (jump)", "E [M] (jump)",
             "E M^2-[M] (jump)", "E R^2", "P(|R|>1.96)", "E M1^2", "P(M1<=-1)", "P(M1>=1)"]
    ok = True
    for name, m, s, th in zip(names, mean, se, theory):
        good = abs(m - th) <= 4 * s + 1e-12
        ok &= good
        print(f"{name:18s} est={m:.5f} theory={th:.5f} se={s:.5f} {'OK' if good else 'NG'}")
    mean5 = acc5[:, 0] / N
    se5 = np.sqrt(np.maximum(acc5[:, 1] / N - mean5**2, 0) / N)
    for name, m, s, th in zip(["E R (KM)", "E (R-1)^2-I (KM)"], mean5, se5, [1, 0]):
        good = abs(m - th) <= 4 * s
        ok &= good
        print(f"{name:18s} est={m:.5f} theory={th:.5f} se={s:.5f} {'OK' if good else 'NG'}")
    print(f"E I (KM) = {mean5[3]:.5f}（参考）")
    f3 = abs(mean5[2]) > 4 * se5[2]
    f1 = abs(mean[3] - K * P) > 4 * se[3]
    f2 = abs(mean[6] - 1) > 4 * se[6]
    print(f"F1 {f1}  F2 {f2}  F3 {f3}")
    figure(seqs[NSEQ])
    if not (ok and f1 and f2 and f3):
        raise SystemExit("NG")
    print("all criteria passed")


if __name__ == "__main__":
    main()
