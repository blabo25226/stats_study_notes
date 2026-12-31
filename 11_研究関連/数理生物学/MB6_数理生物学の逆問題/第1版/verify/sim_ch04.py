"""第4章の数値実験。下の設定と合否の基準は、実行の前に書いて固定した。

シード：20260401, 20260402, 20260403（それぞれ独立に判定）。

実験1（内在的なゆらぎ）：出生死滅過程 k=5, delta=0.5, 間隔は遷移の厳密な分布（二項＋ポアソン）。
  (1a) 定常な開始、Delta=1, n=200, 4000回。区間 Ybar±1.96 sqrt(Ybar/n) の被覆率。
       合格：理論の近似 2Phi(1.96/sqrt(R_n))-1 との差が 3 標準誤差以内。
       相関を入れた区間（rhoは真の値）の被覆率が 0.93〜0.97。
  (1b) N_0=0, Delta=0.5, n=20, 4000回。(k/delta)(1-exp(-delta t)) を最小二乗で当てはめ、
       独立誤差の95%区間（delta）の被覆率。合格：0.85 未満（本文の「大きく下回る」）。
       収束しない標本は被覆しないと数え、割合も出す（合格：1%以下）。
実験2（多点初期値）：omega0=1.2, 誤差 N(0,0.3^2), t=1..n, n=20,50,100,200, 各500回。
  初期値は (0,pi) の一様乱数1個。振幅と位相の初期値は、その振動数での最小二乗。後戻り付きガウス・ニュートン法。
  成功：|omega_hat - omega0| < pi/n。合格：どのシードでも成功率が n について狭義に減る。

実行後の記録（上の基準は変えていない）：1b の「収束しない割合が1%以下」は3シードとも不合格（2.9〜3.1%）。
被覆率の基準と 1a、2 は合格。収束しない標本が出るのは、データが直線に近いと delta を 0 に近づけるほど
残差が下がり、有限の最小点がない場合があるためで、刻み幅の問題ではない（道は遷移の厳密な分布で作る）。
割合の上限 1% には理論上の根拠がなかった。

不合格の後の手順（執筆規約 7.4）。次の設定は、再実行の前に固定した。
  新しいシード 20261231、繰り返し 16000回（4倍）で 1b を1回だけ再実行する。
  元の基準（収束しない割合が1%以下）の結果は、そのまま記録する。
  取り直した基準（上の3シードの結果を見た後に決めた）：収束しない標本を、すべて被覆しないと数えても、
  すべて被覆したと数えても、被覆率が 0.85 未満。
このスクリプトの終了コードは、1a、2、1b の被覆率の基準と、取り直した基準で決める。
元の基準の不合格は「記録した不合格」として表示する。
収束しない標本は、delta の格子（log delta を -6〜6）で最小点の場所を調べて、内訳を表示する。
再実行の結果：被覆率 0.6641、収束しない割合 2.93%（元の基準は不合格のまま）、内訳は delta の下端 372、
delta>8 が 2、その他 95。取り直した基準は合格。
"""
import math
import platform
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

SEEDS = [20260401, 20260402, 20260403]
K, DL, W0 = 5.0, 0.5, 1.2
R = 4000
NEW_SEED, NEW_R = 20261231, 16000


def step(rng, n, d):
    s = math.exp(-DL * d)
    return rng.binomial(n, s) + rng.poisson(K / DL * (1 - s), size=n.shape)


def exp1a(seed):
    rng = np.random.default_rng([seed, 1])
    n, mbar, rho = 200, K / DL, math.exp(-DL)
    x = rng.poisson(mbar, size=R)
    tot = np.zeros(R)
    for _ in range(n):
        x = step(rng, x, 1.0)
        tot += x
    yb = tot / n
    Rn = (1 + rho) / (1 - rho) - 2 * rho * (1 - rho ** n) / (n * (1 - rho) ** 2)
    naive = np.mean(np.abs(yb - mbar) <= 1.96 * np.sqrt(yb / n))
    fixed = np.mean(np.abs(yb - mbar) <= 1.96 * np.sqrt(yb * (1 + rho) / (1 - rho) / n))
    return naive, fixed, 2 * norm.cdf(1.96 / math.sqrt(Rn)) - 1


def exp1b(seed, R=R):
    rng = np.random.default_rng([seed, 2])
    n, d = 20, 0.5
    t = d * np.arange(1, n + 1)
    x = np.zeros(R, dtype=int)
    Y = np.empty((R, n))
    for i in range(n):
        x = step(rng, x, d)
        Y[:, i] = x
    th = np.tile([math.log(K / DL), math.log(DL)], (R, 1))  # (log A, log delta)、真値から開始

    def model(th):
        A, dl = np.exp(th[:, 0:1]), np.exp(th[:, 1:2])
        e = np.exp(-dl * t)
        m = A * (1 - e)
        X = np.stack([m, A * dl * t * e], 2)
        return m, X

    for _ in range(60):
        m, X = model(th)
        r = Y - m
        XtX = np.einsum("rni,rnj->rij", X, X) + 1e-9 * np.eye(2)
        step_ = np.linalg.solve(XtX, np.einsum("rni,rn->ri", X, r)[..., None])[..., 0]
        step_ = np.clip(step_, -1, 1)
        sse = (r ** 2).sum(1)
        a = np.ones(R)
        for _ in range(12):
            new = np.clip(th + a[:, None] * step_, -6, 6)
            worse = ((Y - model(new)[0]) ** 2).sum(1) > sse
            a[worse] *= 0.5
        th = np.clip(th + a[:, None] * step_, -6, 6)
    m, X = model(th)
    r = Y - m
    XtX = np.einsum("rni,rnj->rij", X, X) + 1e-12 * np.eye(2)
    grad = np.einsum("rni,rn->ri", X, r)
    dec = np.einsum("ri,ri->r", grad, np.linalg.solve(XtX, grad[..., None])[..., 0])
    conv = (dec < 1e-6 * (r ** 2).sum(1) + 1e-8) & (np.abs(th) < 5.9).all(1)
    s2 = (r ** 2).sum(1) / (n - 2)
    cov = s2[:, None, None] * np.linalg.inv(XtX)
    se = np.sqrt(cov[:, 1, 1])
    cover = conv & (np.abs(th[:, 1] - math.log(DL)) <= 1.96 * se)
    # 収束しない標本の内訳：delta の格子で、A を消した残差平方和が最小の場所を見る
    grid = np.exp(np.linspace(-6, 6, 2401))
    W = 1 - np.exp(-np.outer(grid, t))
    Yb = Y[~conv]
    prof = (Yb ** 2).sum(1)[:, None] - (Yb @ W.T) ** 2 / (W ** 2).sum(1)
    i = prof.argmin(1)
    low = int((i == 0).sum())
    high = int(((i > 0) & (grid[i] > 8)).sum())
    return cover.mean(), 1 - conv.mean(), (low, high, len(i) - low - high)


def exp2(args):
    seed, n = args
    rng = np.random.default_rng([seed, 3, n])
    Rr = 500
    t = np.arange(1, n + 1)
    Y = np.cos(W0 * t) + rng.normal(0, 0.3, (Rr, n))
    w = rng.uniform(1e-3, math.pi - 1e-3, Rr)

    def basis(w):
        ph = w[:, None] * t
        return np.cos(ph), np.sin(ph)

    c, s = basis(w)
    B = np.stack([c, s], 2)
    ab = np.linalg.solve(np.einsum("rni,rnj->rij", B, B) + 1e-9 * np.eye(2),
                         np.einsum("rni,rn->ri", B, Y)[..., None])[..., 0]
    th = np.column_stack([ab, w])

    def model(th):
        c, s = basis(th[:, 2])
        a, b = th[:, 0:1], th[:, 1:2]
        m = a * c + b * s
        X = np.stack([c, s, t * (-a * s + b * c)], 2)
        return m, X

    for _ in range(100):
        m, X = model(th)
        r = Y - m
        XtX = np.einsum("rni,rnj->rij", X, X)
        XtX += 1e-8 * np.eye(3)
        d = np.linalg.solve(XtX, np.einsum("rni,rn->ri", X, r)[..., None])[..., 0]
        sse = (r ** 2).sum(1)
        al = np.ones(Rr)
        for _ in range(30):
            worse = ((Y - model(th + al[:, None] * d)[0]) ** 2).sum(1) > sse
            al[worse] *= 0.5
        worse = ((Y - model(th + al[:, None] * d)[0]) ** 2).sum(1) > sse
        al[worse] = 0.0
        th = th + al[:, None] * d
    what = th[:, 2] % (2 * math.pi)
    what = np.minimum(what, 2 * math.pi - what)
    return float(np.mean(np.abs(what - W0) < math.pi / n))


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    fails = []
    recorded = []
    ns = [20, 50, 100, 200]
    with ProcessPoolExecutor() as ex:
        a = list(ex.map(exp1a, SEEDS))
        b = list(ex.map(exp1b, SEEDS))
        c = list(ex.map(exp2, [(s, n) for s in SEEDS for n in ns]))
    for i, s in enumerate(SEEDS):
        naive, fixed, th = a[i]
        se = math.sqrt(th * (1 - th) / R)
        print(f"seed {s} 1a naive {naive:.4f} (theory {th:.4f}, se {se:.4f}) fixed {fixed:.4f}")
        if abs(naive - th) > 3 * se or not 0.93 <= fixed <= 0.97:
            fails.append(("1a", s))
        cov, bad, (low, high, inner) = b[i]
        print(f"seed {s} 1b cover {cov:.4f} (se {math.sqrt(cov*(1-cov)/R):.4f}) nonconv {bad:.4f}"
              f" [delta下端 {low}, delta>8 {high}, その他 {inner}]")
        if not cov < 0.85:
            fails.append(("1b", s))
        if bad > 0.01:
            recorded.append(("1b nonconv", s))
        row = c[4 * i:4 * i + 4]
        print(f"seed {s} 2 success " + " ".join(f"n={n}:{v:.3f}(se {math.sqrt(v*(1-v)/500):.3f})" for n, v in zip(ns, row)))
        if not all(x > y for x, y in zip(row, row[1:])):
            fails.append(("2", s))
    cov, bad, (low, high, inner) = exp1b(NEW_SEED, NEW_R)
    print(f"seed {NEW_SEED} 1b (N={NEW_R}) cover {cov:.4f} (se {math.sqrt(cov*(1-cov)/NEW_R):.4f})"
          f" nonconv {bad:.4f} cover_if_all_covered {cov + bad:.4f} [delta下端 {low}, delta>8 {high}, その他 {inner}]")
    if not (cov < 0.85 and cov + bad < 0.85):
        fails.append(("1b revised", NEW_SEED))
    if bad > 0.01:
        recorded.append(("1b nonconv", NEW_SEED))
    print("記録した不合格（元の基準）:", recorded)
    print("FAIL" if fails else "PASS", fails)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
