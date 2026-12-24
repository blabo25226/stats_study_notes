"""PR3 第6章：可予測な被積分過程と間引き法の数値実験、図 fig:06-sim、表 tab:06-qv。

目的：式 eq:06-NdM（∫N_{s-}dM の平均は 0、∫N_s dM の平均は λt）と、例 ex:lewis（間引き法で作った点が
  強度関数 λ(t) の非斉次ポアソン過程になること）、[X] と <X> の平均が等しく、道ごとには違うことを検査する
  （証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20261231。実験ごとに 8 本の独立な系列（SeedSequence.spawn）、1本 5万、合計 N=40万本の道。並列に計算する。
  実験1：λ=2、指数分布の間隔の和で跳ぶ時刻を作り、t=0.25,0.5,...,2 の 8 時点で
         ∫_0^t N_{s-}dM_s = Σ_{T_n<=t}(n-1) - λ∫_0^t N_s ds、∫_0^t N_s dM_s = Σ_{T_n<=t} n - λ∫_0^t N_s ds を計算する。
         ∫_0^t N_s ds = Σ_{T_n<=t}(t-T_n)。間隔は 1本の道につき 30 個作る（t=2 までに 30 回以上跳ぶ確率は 1e-16 未満）。
  実験2：λ(t)=6 sin^2(πt)、0<=t<=2、上界 λ*=6。K~Po(12) 個の点を長方形に一様に置き、曲線より下の点を残す。

比べる量
  (i)  実験1の 2 x 8 個の平均と、理論値 0、λt。
  (ii) t=2 での ∫N_{s-}dM の2乗の平均と λ^2t^2/2+λ^3t^3/3（cor:unbounded の後の値）。
  (iii) 実験2の、幅 0.1 の 20 区間の回数の平均と ∫λ。
  (iv) [0,1/2] と (1/2,1] の回数の積の平均と、平均の積（独立増分の検査）。全区間 [0,2] の回数の分散と平均 6 の比較。
  (v)  （独立検証の後に追加。(i)〜(iv) の結果は見た後だが、(v) の量と基準は計算する前に決めた）
       実験1の同じ道で t=2 とし、M と X=∫N_-dM について、道ごとの差 M^2-[M]、M^2-<M>、X^2-[X]、X^2-<X> の平均と 0、
       ([X]-<X>)^2 の平均と λ∫_0^t E[N_s^4]ds = 11192/15。ここで [M]=N、<M>=λt、
       [X]=∫N_-^2 dN=Σ(n-1)^2、<X>=λ∫N_s^2 ds=λΣ(2n-1)(t-T_n)（和は T_n<=t）。

合否の基準（結果を見る前に固定した）
  16 + 1 + 20 + 2 + 5 = 44 個の比較のどれも |推定値-理論値| <= 4 SE（SE は標本標準偏差/sqrt N）。
  分解能：(i) の SE は 0.012 以下、(iii) の SE は 0.002 以下。
  失敗条件の確認：
    (F1) ∫N_s dM の平均を 0 と比べると、8 時点すべてで 4 SE を超えること（可予測でない場合を見分けられる）。
    (F2) 上界を λ*=4（最大値 6 より小さい）にした間引き法では、全区間の回数の平均が 6 より 4 SE 以上小さいこと。
    (F3) 可予測でない Y=∫N dM では、Y^2-λ∫N_s^2 ds の平均が 0 から 4 SE を超えて離れること（2乗の平均の公式が使えない）。

出力：標準出力の表と、図 ../figs/ch06_sim.pdf。
使い方: python sim_ch06.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED, NSEQ, PER = 20261231, 8, 50_000
N = NSEQ * PER
LAM, NGAP = 2.0, 30
TS = np.arange(1, 9) * 0.25
PEAK, END, NBIN = 6.0, 2.0, 20
QV4 = 11192 / 15  # λ∫_0^2 E[N_s^4] ds（λ=2）
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch06_sim.pdf"


def rate(s):
    return PEAK * np.sin(np.pi * s) ** 2


def cum(t):
    return PEAK * (t / 2 - np.sin(2 * np.pi * t) / (4 * np.pi))


def exp1(ss):
    """各道・各時点の (∫N_-dM, ∫N dM) の和と2乗和"""
    rng = np.random.default_rng(ss)
    T = np.cumsum(rng.exponential(1 / LAM, (PER, NGAP)), axis=1)
    assert (T[:, -1] > TS[-1]).all()
    k = np.arange(1, NGAP + 1)
    out = []
    for t in TS:
        on = T <= t
        area = np.where(on, t - T, 0).sum(1)
        x = (on * (k - 1)).sum(1) - LAM * area
        y = (on * k).sum(1) - LAM * area
        out.append([x.sum(), (x**2).sum(), y.sum(), (y**2).sum()])
    # t=2（最後の時点）での二次変分と可予測二次変分
    n = on.sum(1)
    m, qv, pv = n - LAM * t, (on * (k - 1) ** 2).sum(1), LAM * (np.where(on, t - T, 0) * (2 * k - 1)).sum(1)
    d = [m**2 - n, m**2 - LAM * t, x**2 - qv, x**2 - pv, (qv - pv) ** 2 - QV4, y**2 - pv]
    lev = [v.astype(float) for v in (m**2, n, np.full(PER, LAM * t), x**2, qv, pv, (n - LAM * t) ** 2, (qv - pv) ** 2)]
    return (np.array(out), (x**2).sum(), (x**4).sum(),
            np.array([[v.sum(), (v**2).sum()] for v in d]), np.array([[v.sum(), (v**2).sum()] for v in lev]))


def thin(arg):
    """間引き法。区間ごとの回数の配列 (PER, NBIN)"""
    ss, star = arg
    rng = np.random.default_rng(ss)
    K = rng.poisson(star * END, PER)
    who = np.repeat(np.arange(PER), K)
    s, u = rng.random(K.sum()) * END, rng.random(K.sum()) * star
    keep = u <= rate(s)
    b = np.minimum((s[keep] / END * NBIN).astype(int), NBIN - 1)
    c = np.bincount(who[keep] * NBIN + b, minlength=PER * NBIN)
    return c.reshape(PER, NBIN).astype(np.int16)


def stat(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, seed={SEED}, N={N}")
    seeds = np.random.SeedSequence(SEED).spawn(3 * NSEQ)
    with ProcessPoolExecutor() as ex:
        r1 = ex.map(exp1, seeds[:NSEQ])
        r2 = ex.map(thin, [(s, PEAK) for s in seeds[NSEQ:2 * NSEQ]])
        r3 = ex.map(thin, [(s, 4.0) for s in seeds[2 * NSEQ:]])
        r1, C, D = list(r1), np.concatenate(list(r2)), np.concatenate(list(r3))
    S = sum(r[0] for r in r1)
    z, ok = [], True
    mx, my = S[:, 0] / N, S[:, 2] / N
    sx = np.sqrt((S[:, 1] / N - mx**2) / (N - 1))
    sy = np.sqrt((S[:, 3] / N - my**2) / (N - 1))
    print("t     mean(N_-dM) SE       z    | mean(N dM) theory  SE       z")
    for i, t in enumerate(TS):
        a, b = abs(mx[i]) / sx[i], abs(my[i] - LAM * t) / sy[i]
        z += [a, b]
        print(f"{t:.2f}  {mx[i]:+.5f}   {sx[i]:.5f}  {a:.2f} | {my[i]:.5f}   {LAM * t:.2f}   {sy[i]:.5f}  {b:.2f}")
    m2, m4 = sum(r[1] for r in r1) / N, sum(r[2] for r in r1) / N
    th2 = LAM**2 * 4 / 2 + LAM**3 * 8 / 3
    se2 = np.sqrt((m4 - m2**2) / (N - 1))
    z.append(abs(m2 - th2) / se2)
    print(f"E[X_2^2]={m2:.4f} theory={th2:.4f} SE={se2:.4f} z={z[-1]:.2f}")
    Q = sum(r[3] for r in r1)
    qm = Q[:, 0] / N
    qs = np.sqrt((Q[:, 1] / N - qm**2) / (N - 1))
    zq = np.abs(qm) / qs
    z += list(zq[:5])
    for nm, a, b, c in zip(("M^2-[M]", "M^2-<M>", "X^2-[X]", "X^2-<X>", "([X]-<X>)^2-11192/15", "Y^2-lam*int N^2"), qm, qs, zq):
        print(f"{nm}: mean={a:+.4f} SE={b:.4f} z={c:.2f}")
    L2 = sum(r[4] for r in r1) / N
    lv, ls = L2[:, 0], np.sqrt(np.maximum(L2[:, 1] - L2[:, 0] ** 2, 0) / (N - 1))
    print("means at t=2: M^2, [M], <M>, X^2, [X], <X> =", np.round(lv[:6], 4),
          " rms([M]-<M>), rms([X]-<X>) =", np.round(np.sqrt(lv[6:]), 4), f"theory 2, {np.sqrt(QV4):.4f}")
    print("  SE of these means =", np.round(ls[:6], 4))
    f3 = bool(zq[5] > 4)
    e = np.linspace(0, END, NBIN + 1)
    q = np.diff(cum(e))
    cm, cs = C.mean(0), C.std(0, ddof=1) / np.sqrt(N)
    zb = np.abs(cm - q) / cs
    z += list(zb)
    for j in range(NBIN):
        print(f"({e[j]:.1f},{e[j + 1]:.1f}] mean={cm[j]:.5f} int={q[j]:.5f} SE={cs[j]:.5f} z={zb[j]:.2f}")
    p, sp = stat((C[:, :5].sum(1) * C[:, 5:10].sum(1)).astype(float))
    pt = cum(0.5) * (cum(1.0) - cum(0.5))
    tot = C.sum(1).astype(float)
    v, sv = stat((tot - 6) ** 2)
    z += [abs(p - pt) / sp, abs(v - 6) / sv]
    print(f"product mean={p:.4f} theory={pt:.4f} z={z[-2]:.2f} | E[(N_2-6)^2]={v:.4f} theory=6 z={z[-1]:.2f}")
    f1 = bool((my / sy > 4).all())
    d, sd = stat(D.sum(1).astype(float))
    f2 = (6 - d) / sd > 4
    print(f"F1 (nonpredictable detected at all t): {f1}; F2 (lambda*=4: mean={d:.4f}, SE={sd:.4f}): {f2}; F3: {f3}")
    print(f"resolution: max SE (i)={max(sx.max(), sy.max()):.5f}, (iii)={cs.max():.5f}")
    print(f"max |diff|/SE = {max(z):.2f} ({len(z)} comparisons)")
    ok = max(z) <= 4 and len(z) == 44 and max(sx.max(), sy.max()) <= 0.012 and cs.max() <= 0.002 and f1 and f2 and f3
    draw(mx, my, cm, e, q)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch06: ok")


def draw(mx, my, cm, e, q):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
    a, b = ax
    a.plot([0, 2], [0, 4], color="#B35C00", lw=1.2)
    a.plot([0, 2], [0, 0], color="#1F4E79", lw=1.2)
    a.plot(TS, my, "o", color="#B35C00", ms=4)
    a.plot(TS, mx, "s", color="#1F4E79", ms=4)
    a.text(0.98, 2.9, r"$\int_0^t N_s\,dM_s$", color="#B35C00", ha="right")
    a.text(1.05, 0.55, r"$\int_0^t N_{s-}\,dM_s$", color="#1F4E79")
    a.set(xlabel="$t$", ylabel="平均", xlim=(0, 2.1), ylim=(-0.5, 4.4), title="可予測な場合と、そうでない場合")
    w = END / NBIN
    b.bar(e[:-1] + w / 2, cm, width=w, color="#C9D8E8", edgecolor="#1F4E79", lw=0.5, label="間引き法")
    b.plot(e[:-1] + w / 2, q, "o", color="#B35C00", ms=3.5, label=r"$\int\;\lambda(s)\,ds$")
    b.set(xlabel="$t$", ylabel="区間ごとの回数の平均", xlim=(0, 2), ylim=(0, 0.8), title=r"$\lambda(t)=6\sin^2(\pi t)$")
    b.legend(frameon=False, ncol=2, loc="upper center", fontsize=8)
    for v in ax:
        v.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
