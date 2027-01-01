"""第2章の数値実験。以下の設定と合否の基準は、結果を見る前に固定した。

A. OU過程 dX = -theta X dt + dW の3つの場合。厳密な遷移、刻み 0.01、反復 4000。
   推定量は閉形式 (T + x0^2 - X_T^2) / (2 S)、S は X^2 の台形和。
   A1: theta=1, x0=0, T=50。  基準: T Var(hat)/(2 theta) が [0.9, 1.25]。
   A2: theta=0, x0=0, T=50。  基準: P(hat>0) が 0.6827 から 4 モンテカルロSE 以内
       （hat>0 と W_T^2<T は同じ事象なので、すべての T で厳密）。
   A3: theta=-0.5, x0=0, T=12。基準: P(|e^{aT}(hat+a)/(2a)|<1), a=0.5, が 0.5 から 4SE+0.01 以内。
   A4: theta=1, X0 は定常分布, T=50。基準: 偏りの標本平均が 2/T=0.04 から 4SE+0.01 以内。
B. 引き戻し theta=1 と平均 mu=0.5、sigma=0.7、X0 は定常分布。厳密な遷移、刻み 0.01、
   T=50, 200（同じ経路の先頭部分）、反復 4000。(a, theta) の最尤推定量と
   95% 信頼区間 hat_j +- 1.96 sqrt((G^{-1})_jj)。
   基準: T=200 で2つの母数の被覆率がともに [0.935, 0.965]（T=50 は報告だけ）。
   基準: T=200 で T Var(mu_hat)/(sigma^2/theta^2) が [0.9, 1.15]。
C. 双安定 dX = (eta + th1 X - th2 X^3) dt + sigma dW、th1=th2=1、真の eta=0、sigma=0.35、x0=1、
   T=50。Euler-Maruyama。刻み 0.005 と、同じ増分を2つずつ足した 0.01。反復 2000。
   G は左端点の和、c は伊藤和。モデル M2 は f=(x, -x^3)、M3 は f=(1, x, -x^3)。
   「渡らない経路」は、X が -0.5 を下回らなかった経路。
   基準: M2 の T Var(th1_hat) / (I^{-1})_11 が [0.8, 1.5]。(I^{-1})_11 = 1.478。
   基準: M3 の渡らない経路で、T Var(th1_hat) が全体の情報量から出る値 1.48 の 3 倍以上。
   基準（離散化）: 2つの刻みの th1_hat の標本平均の差の絶対値が、平均の標準誤差以下（M2, M3）。
D. A の3つの場合の誤差の分布の図（図を後で足すときに、以下の基準を分位点の計算の前に固定した）。
   theta=1 は Z=sqrt(T/2)(hat-1)、theta=0 は Z=T hat、theta=-0.5 は Z=e^{aT}(hat+a)/(2a)。
   theta=0 の参照は極限 (1-B_1^2)/(2 int_0^1 B^2) の標本 10^5 個（1000 分割、実験番号 4）。
   基準: theta=1 で P(|Z|<=1.96) が [0.92, 0.98]（有限の T の偏りがあるので幅を持たせる）。
   基準: theta=0 で、参照の四分位点以下の割合が 0.25, 0.5, 0.75 から 4SE+0.01 以内。
   基準: theta=-0.5 で、P(Z<=-1), P(Z<=0), P(Z<=1) が 0.25, 0.5, 0.75 から 4SE+0.01 以内。
乱数は numpy.random.default_rng([20261231, 実験番号, ブロック番号])、ブロックは 500 本。
基準を満たさないものがあれば非0で終わる。
"""
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

SEED, BLOCK = 20261231, 500
HERE = pathlib.Path(__file__).resolve().parent


def ou_block(args):
    """厳密な遷移。Ts の各時刻で (x0, X_T, S1, S2) を返す（S は台形和）。"""
    exp_id, k, theta, mu, sigma, stationary, Ts, h = args
    rng = np.random.default_rng([SEED, exp_id, k])
    if theta == 0:
        phi, sd = 1.0, sigma * np.sqrt(h)
    else:
        phi = np.exp(-theta * h)
        sd = sigma * np.sqrt((1 - phi**2) / (2 * theta))
    if stationary:
        x = mu + rng.standard_normal(BLOCK) * sigma / np.sqrt(2 * theta)
    else:
        x = np.zeros(BLOCK)
    x0 = x.copy()
    s1, s2 = np.zeros(BLOCK), np.zeros(BLOCK)
    out, done = [], 0
    for T in Ts:
        n = round(T / h)
        while done < n:
            y = mu + phi * (x - mu) + sd * rng.standard_normal(BLOCK)
            s1 += 0.5 * h * (x + y)
            s2 += 0.5 * h * (x * x + y * y)
            x = y
            done += 1
        out.append(np.array([x0, x, s1, s2]))
    return out


def limit_block(args):
    """theta=0 の極限 (1-B_1^2)/(2 int_0^1 B^2) の標本。"""
    k, = args
    rng = np.random.default_rng([SEED, 4, k])
    n = 1000
    b, s2 = np.zeros(BLOCK), np.zeros(BLOCK)
    for _ in range(n):
        y = b + rng.standard_normal(BLOCK) / np.sqrt(n)
        s2 += 0.5 * (b * b + y * y) / n
        b = y
    return (1 - b * b) / (2 * s2)


def se_var(x):
    """標本分散のモンテカルロ標準誤差。"""
    d = x - x.mean()
    return np.sqrt((np.mean(d**4) - np.mean(d**2) ** 2) / x.size)


def dw_block(args):
    k, = args
    rng = np.random.default_rng([SEED, 3, k])
    sigma, T, h = 0.35, 50.0, 0.005
    n = round(T / h)
    xs = {1: np.ones(BLOCK), 2: np.ones(BLOCK)}  # 1: 刻み h, 2: 刻み 2h
    G = {j: np.zeros((BLOCK, 3, 3)) for j in (1, 2)}
    c = {j: np.zeros((BLOCK, 3)) for j in (1, 2)}
    xmin = {j: np.ones(BLOCK) for j in (1, 2)}
    pending = np.zeros(BLOCK)

    def step(j, dt, dW):
        x = xs[j]
        f = np.stack([np.ones_like(x), x, -x**3], axis=1)
        new = x + (x - x**3) * dt + sigma * dW
        G[j] += f[:, :, None] * f[:, None, :] * (dt / sigma**2)
        c[j] += f * ((new - x) / sigma**2)[:, None]
        xs[j] = new
        xmin[j] = np.minimum(xmin[j], new)

    for i in range(n):
        dW = np.sqrt(h) * rng.standard_normal(BLOCK)
        step(1, h, dW)
        pending += dW
        if i % 2 == 1:
            step(2, 2 * h, pending)
            pending = np.zeros(BLOCK)
    res = {}
    for j in (1, 2):
        m2 = np.linalg.solve(G[j][:, 1:, 1:], c[j][:, 1:, None])[:, :, 0]
        m3 = np.linalg.solve(G[j], c[j][:, :, None])[:, :, 0]
        res[j] = (m2[:, 0], m3[:, 1], xmin[j])
    return res


def main():
    fails, out = [], {}

    def check(name, cond):
        print(("OK " if cond else "NG ") + name)
        if not cond:
            fails.append(name)

    with Pool() as pool:
        def ou(exp_id, theta, mu, sigma, stat, Ts, nblock=8):
            rs = pool.map(ou_block, [(exp_id, k, theta, mu, sigma, stat, Ts, 0.01) for k in range(nblock)])
            return [np.concatenate([r[i] for r in rs], axis=1) for i in range(len(Ts))]

        # A
        for tag, eid, theta, stat, T in (("A1", 10, 1.0, False, 50), ("A2", 11, 0.0, False, 50),
                                         ("A3", 12, -0.5, False, 12), ("A4", 13, 1.0, True, 50)):
            x0, xT, _, s2 = ou(eid, theta, 0.0, 1.0, stat, (T,))[0]
            hat = (T + x0**2 - xT**2) / (2 * s2)
            N = hat.size
            if tag == "A1":
                v = T * hat.var(ddof=1) / 2
                out[tag] = v
                out["A1_se"] = T * se_var(hat) / 2
                z3 = [np.sqrt(T / 2) * (hat - 1)]
                check(f"A1 T Var/(2 theta) = {v:.3f}", 0.9 <= v <= 1.25)
            elif tag == "A2":
                p = (hat > 0).mean()
                se = np.sqrt(p * (1 - p) / N)
                out[tag] = (p, se)
                z3.append(T * hat)
                check(f"A2 P(hat>0) = {p:.4f} (SE {se:.4f})", abs(p - 0.6827) <= 4 * se)
            elif tag == "A3":
                a = 0.5
                p = (np.abs(np.exp(a * T) * (hat + a) / (2 * a)) < 1).mean()
                se = np.sqrt(p * (1 - p) / N)
                out[tag] = (p, se)
                z3.append(np.exp(a * T) * (hat + a) / (2 * a))
                check(f"A3 P(|Z|<1) = {p:.4f} (SE {se:.4f})", abs(p - 0.5) <= 4 * se + 0.01)
            else:
                b = hat.mean() - 1
                se = hat.std(ddof=1) / np.sqrt(N)
                out[tag] = (b, se)
                check(f"A4 bias = {b:.4f} (SE {se:.4f})", abs(b - 0.04) <= 4 * se + 0.01)

        # D: 3つの場合の分布
        ref = np.concatenate(pool.map(limit_block, [(k,) for k in range(200)]))
        N = z3[0].size
        cover = (np.abs(z3[0]) <= 1.96).mean()
        out["D1"] = cover
        check(f"D1 P(|Z|<=1.96) = {cover:.4f}", 0.92 <= cover <= 0.98)
        for name, z, qs in (("D2", z3[1], np.quantile(ref, [0.25, 0.5, 0.75])), ("D3", z3[2], (-1, 0, 1))):
            ps = [(z <= q).mean() for q in qs]
            out[name] = ps
            ok = all(abs(p - k) <= 4 * np.sqrt(k * (1 - k) * (1 / N + (name == "D2") / ref.size)) + 0.01
                     for p, k in zip(ps, (0.25, 0.5, 0.75)))
            check(f"{name} = {np.round(ps, 4).tolist()}", ok)

        # B
        theta, mu, sigma = 1.0, 0.5, 0.7
        res = ou(20, theta, mu, sigma, True, (50, 200))
        for T, (x0, xT, s1, s2) in zip((50, 200), res):
            N = x0.size
            G = np.empty((N, 2, 2))
            G[:, 0, 0] = T
            G[:, 0, 1] = G[:, 1, 0] = -s1
            G[:, 1, 1] = s2
            G /= sigma**2
            c = np.stack([xT - x0, -(xT**2 - x0**2 - sigma**2 * T) / 2], axis=1) / sigma**2
            hat = np.linalg.solve(G, c[:, :, None])[:, :, 0]
            se = np.sqrt(np.diagonal(np.linalg.inv(G), axis1=1, axis2=2))
            cov = (np.abs(hat - [theta * mu, theta]) <= 1.96 * se).mean(axis=0)
            muhat = hat[:, 0] / hat[:, 1]
            vr = T * muhat.var(ddof=1) / (sigma**2 / theta**2)
            out[f"B{T}"] = (cov.tolist(), vr, int((hat[:, 1] <= 0).sum()))
            out[f"B{T}_se"] = (np.sqrt(cov * (1 - cov) / N).tolist(), T * se_var(muhat) / (sigma**2 / theta**2))
            print(f"B T={T}: coverage a={cov[0]:.4f} theta={cov[1]:.4f}  var ratio mu={vr:.3f}")
            if T == 200:
                check("B coverage", all(0.935 <= q <= 0.965 for q in cov))
                check("B var ratio mu", 0.9 <= vr <= 1.15)

        # C
        rs = pool.map(dw_block, [(k,) for k in range(4)])
    T = 50
    data = {j: [np.concatenate([r[j][i] for r in rs]) for i in range(3)] for j in (1, 2)}
    m2, m3, xmin = data[1]
    stay = xmin >= -0.5
    N = m2.size
    out["C_cross"] = 1 - stay.mean()
    r2 = T * m2.var(ddof=1) / 1.478
    v3s = T * m3[stay].var(ddof=1)
    out["C_M2_ratio"] = r2
    out["C_M2_TVar_se"] = T * se_var(m2)
    out["C_M3_stay_se"] = T * se_var(m3[stay])
    out["C_M3_stay0"] = (T * m3[xmin >= 0].var(ddof=1), int((xmin >= 0).sum()))
    out["C_outside"] = [int((np.abs(np.sqrt(T) * (est - 1)) > 12).sum()) for est in (m2, m3)]
    out["C_M3_stay"] = v3s
    out["C_M3_all"] = T * m3.var(ddof=1)
    out["C_M2_stay"] = T * m2[stay].var(ddof=1)
    out["C_mean"] = (m2.mean(), m3.mean(), m3[stay].mean())
    print(f"C crossing fraction {1 - stay.mean():.3f}; T Var all M2 {T * m2.var(ddof=1):.3f} "
          f"M3 {T * m3.var(ddof=1):.3f}; stay M2 {out['C_M2_stay']:.3f} M3 {v3s:.3f}")
    check(f"C M2 ratio = {r2:.3f}", 0.8 <= r2 <= 1.5)
    check(f"C M3 non-crossing T Var = {v3s:.2f}", v3s >= 3 * 1.48)
    for i, name in ((0, "M2"), (1, "M3")):
        d = data[1][i].mean() - data[2][i].mean()
        se = data[1][i].std(ddof=1) / np.sqrt(N)
        out[f"C_disc_{name}"] = (d, se)
        check(f"C discretization {name}: diff {d:.4f}, SE {se:.4f}", abs(d) <= se)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True, sharey=True)
    grid = np.linspace(-12, 12, 400)
    sd = np.sqrt(1.478)
    bins = np.linspace(-12, 12, 61)
    for ax, est, title in ((axes[0], m2, r"$f=(x,-x^3)$"), (axes[1], m3, r"$f=(1,x,-x^3)$")):
        z = np.sqrt(T) * (est - 1)
        # 範囲外を除いて規格化し直さず、全部の本数を分母にする
        ax.hist(z, bins=bins, weights=np.full(z.size, 1 / (z.size * (bins[1] - bins[0]))), color="#8aa6c8")
        ax.plot(grid, np.exp(-grid**2 / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi)), color="#a03030", lw=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$\sqrt{T}\,(\hat\theta_1-\theta_1)$")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch02_well.pdf")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    out["D_outside"] = []
    panels = ((z3[0], -4, 4, r"$\theta=1$"), (z3[1], -6, 12, r"$\theta=0$"), (z3[2], -6, 6, r"$\theta=-0.5$"))
    for i, (ax, (z, lo, hi, title)) in enumerate(zip(axes, panels)):
        bins = np.linspace(lo, hi, 49)
        width = bins[1] - bins[0]
        ax.hist(z, bins=bins, weights=np.full(z.size, 1 / (z.size * width)), color="#8aa6c8")
        out["D_outside"].append(int(((z < lo) | (z > hi)).sum()))
        y = np.linspace(lo, hi, 400)
        if i == 0:
            ax.plot(y, np.exp(-y**2 / 2) / np.sqrt(2 * np.pi), color="#a03030", lw=1.2)
        elif i == 1:
            ax.hist(ref, bins=bins, weights=np.full(ref.size, 1 / (ref.size * width)), histtype="step",
                    color="#a03030", lw=1.0)
        else:
            ax.plot(y, 1 / (np.pi * (1 + y**2)), color="#a03030", lw=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(lo, hi)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch02_three.pdf")
    print("se", {k: out[k] for k in ("A1_se", "B200_se", "C_M2_TVar_se", "C_M3_stay_se")})
    print("stay0", out["C_M3_stay0"], "outside", out["C_outside"], out["D_outside"])
    (HERE / "sim_ch02_result.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    if fails:
        print("failed:", fails)
        sys.exit(1)


if __name__ == "__main__":
    main()
