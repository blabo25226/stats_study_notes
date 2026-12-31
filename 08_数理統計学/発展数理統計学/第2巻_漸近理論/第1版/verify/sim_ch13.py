"""第13章の数値実験（計算機を使う）。

基準の経緯: いまの合否の基準は、最初の実行の結果を見た後に査読の指摘で改めたもので、
事前に決めたとは言えない。その基準を固定し、新しいシード 20270102 で1回だけ動かし直した
（初回のシードは 20261225）。結果が基準に合わなくても、基準もシードも変えない。

シード 20270102（実験と分割ごとに SeedSequence で分ける）。
実験1：2標本ポアソンの等質性検定。lambda0=3、n=20000（和は直接ポアソン乱数で作る）、
  lambda_j=lambda0+h_j/sqrt(n)、h=(0, sqrt(24))、非心度 4。反復 200000。
  尤度比とワルドの棄却割合（水準5%）を、n=20000 の棄却確率の理論値と比べる。比べる値（有限標本の理論値の数値計算）は2つの和の
  ポアソン確率の直接の和で、各和を平均±10標準偏差の範囲で足す（捨てる確率は実行時に表示）。
実験2：正規分布（真の平均0）、生データの平均を推定した適合度検定。
  階級の境界 {-1,0,1}。n=1000、反復 100000。chi2_{2,0.05}=5.9915 を超える割合と X^2 の平均。
  平均は有限の n の理論値の数値計算と比べる（標本平均で条件をつけ、度数の2次の積率を積分する）。
  割合の有限の n の値は計算していないので、極限値 chi2_2 + lambda Z^2 と比べる。
実験3：同じく境界 {0}。chi2_{1,0.05}=3.8415 を超える割合（lambda=1-2/pi、極限は lambda Z^2）。
  有限の n の理論値の数値計算と比べる（階級の度数で条件をつけ、標本平均の分布を特性関数の反転で求める）。
合否（品質基準の 7.3 節の形）：|割合や平均 - 比べる値| <= z*SE。比べる量は5つなので、
  z は両側確率 0.005/5 の点 3.2905。分解能は SE <= r*|比べる値|、r=0.02。実験3だけは r=0.1
  （確率が約0.001で、chi2_1 の 0.05 と区別できれば目的を果たすため）。
  有限の n の値と極限値の差は、判定に使わず別に表示する。実験2の棄却率は有限の n の値を計算しておらず、
差は評価していない。

結果（シード 20270102、1回。すべて基準内、終了コード0）:
  実験1 LR と Wald の棄却率 0.51201（比べる値 0.51372、SE 0.00112）
  実験2 棄却率 0.05285（極限値 0.05323、SE 0.00071）、X^2 の平均 2.11960（2.11816、SE 0.0063）
  実験3 棄却率 0.00104（0.00115、SE 0.00011）
  数値誤差の見積もり: 実験1は捨てた確率 3.7e-23 以下。実験2の平均はメーラー展開を6項から10項、
  求積点を100から200にして差 2.7e-15。実験3の反転積分は、上限0.5を固定して刻みを半分にすると
  差 1.1e-16、刻みを固定して上限を1.0に延ばすと差は表示上0（この2つの比較は後で分けた。
  乱数の部分は変えていない）。切った二項分布の裾 1.3e-24。

追記（査読の後の変更）: 初回の版の合否は「極限値との差 <= 4*SE + 定数」だった。上の形に改めた
のは、初回の結果を知った後である。反復数と分割は変えていない。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import ndtri, wofz
from scipy.stats import binom, norm, poisson

SEED = 20270102
C1, C2 = 3.841459, 5.991465
Z = 3.2905


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def exact_exp1(n=20000, l0=3.0):
    """実験1の有限の n の棄却確率（尤度比、ワルド）と、捨てた確率。"""
    mu = [n * l0, n * (l0 + math.sqrt(24) / math.sqrt(n))]
    grid = [np.arange(int(m - 10 * math.sqrt(m)), int(m + 10 * math.sqrt(m)) + 1) for m in mu]
    px, py = (poisson.pmf(g, m) for g, m in zip(grid, mu))
    y = grid[1].astype(float)
    lr = w = 0.0
    for x, p in zip(grid[0].astype(float), px):
        m = (x + y) / 2
        lr += p * py[2 * (x * np.log(x / m) + y * np.log(y / m)) > C1].sum()
        w += p * py[(x - y) ** 2 / (x + y) > C1].sum()
    lost = sum(poisson.cdf(g[0] - 1, m) + poisson.sf(g[-1], m) for g, m in zip(grid, mu))
    return float(lr), float(w), float(lost)


def exact_exp2_mean(n=1000, terms=6, deg=100):
    """実験2の X^2 の有限の n の平均。標本平均 m と残差は独立で、m ~ N(0,1/n)。"""
    s = math.sqrt(1 - 1 / n)
    rho = -1 / (n - 1)
    nodes, weights = np.polynomial.hermite_e.hermegauss(deg)
    weights = weights / weights.sum()
    total = 0.0
    edges = [-np.inf, -1.0, 0.0, 1.0, np.inf]
    for z, wt in zip(nodes, weights):
        m = z / math.sqrt(n)
        for a, b in zip(edges[:-1], edges[1:]):
            p = norm.cdf(b - m) - norm.cdf(a - m)
            al, be = (a - m) / s, (b - m) / s
            q = norm.cdf(be) - norm.cdf(al)
            # 2観測が同じ階級に入る確率 - q^2 を、相関 rho の展開（メーラーの公式）で出す
            cov = 0.0
            for r in range(1, terms + 1):
                coef = [0] * (r - 1) + [1]
                fa = 0.0 if not np.isfinite(al) else np.polynomial.hermite_e.hermeval(al, coef) * norm.pdf(al)
                fb = 0.0 if not np.isfinite(be) else np.polynomial.hermite_e.hermeval(be, coef) * norm.pdf(be)
                cov += rho**r / math.factorial(r) * (fa - fb) ** 2
            second = n * q * (1 - q) + n * (n - 1) * cov + (n * q - n * p) ** 2
            total += wt * second / (n * p)
    return float(total)


def exact_exp3(n=1000, points=20000, tmax=0.5):
    """実験3の有限の n の棄却確率。0以下の個数 k で条件をつけると、和は半正規の和の差。"""
    dt = tmax / points
    t = (np.arange(points) + 0.5) * dt
    logphi = np.log(wofz(t / math.sqrt(2)))  # |Z| の特性関数の対数
    total = 0.0
    for k in range(n // 2 - 160, n // 2 + 161):
        pk = binom.pmf(k, n, 0.5)
        cf = np.exp((n - k) * logphi + k * np.conj(logphi))  # S = (n-k個の和) - (k個の和)

        def cdf(x):
            return 0.5 - float(np.sum(np.imag(np.exp(-1j * t * x) * cf) / t)) * dt / math.pi

        # (k - n u)^2 = C1 n u(1-u)、u = P(X<=0) の当てはめ値 = Phi(-標本平均)
        a2, a1, a0 = n * n + C1 * n, -(2 * k * n + C1 * n), k * k
        d = math.sqrt(a1 * a1 - 4 * a2 * a0)
        u_lo, u_hi = (-a1 - d) / (2 * a2), (-a1 + d) / (2 * a2)
        rej = cdf(-n * ndtri(u_hi)) + 1 - cdf(-n * ndtri(u_lo))
        total += pk * rej
    # 切った二項分布の裾は cdf と sf で直接足す
    lost = binom.cdf(n // 2 - 161, n, 0.5) + binom.sf(n // 2 + 160, n, 0.5)
    return float(total), float(lost)


def pois(args):
    key, reps = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, key]))
    n, l0 = 20000, 3.0
    l2 = l0 + math.sqrt(24) / math.sqrt(n)
    sx = rng.poisson(n * l0, reps).astype(float)
    sy = rng.poisson(n * l2, reps).astype(float)
    m = (sx + sy) / 2
    lr = 2 * (sx * np.log(sx / m) + sy * np.log(sy / m))
    w = (sx - sy) ** 2 / (sx + sy)
    return int((lr > C1).sum()), int((w > C1).sum())


def gof(args):
    key, reps, cuts, crit, exp_id = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, exp_id, key]))
    n = 1000
    x = rng.standard_normal((reps, n))
    xb = x.mean(axis=1)
    edges = [-np.inf, *cuts, np.inf]
    below = [np.zeros(reps)] + [(x <= c).sum(axis=1) for c in cuts] + [np.full(reps, n)]
    erf = np.vectorize(math.erf, otypes=[float])
    cdf = [np.zeros(reps)] + [0.5 * (1 + erf((c - xb) / math.sqrt(2))) for c in cuts] + [np.ones(reps)]
    x2 = np.zeros(reps)
    for j in range(len(edges) - 1):
        obs = below[j + 1] - below[j]
        ex = n * (cdf[j + 1] - cdf[j])
        x2 += (obs - ex) ** 2 / ex
    return int((x2 > crit).sum()), float(x2.sum()), float((x2**2).sum())


def main():
    bad = []

    def judge(name, got, ref, se, limit, r=0.02):
        # limit が None なら、有限の n と極限の差は評価していない
        ok = abs(got - ref) <= Z * se and se <= r * abs(ref)
        print(f"{name}: sim={got:.5f} ref={ref:.5f} se={se:.6f} z={(got - ref) / se:+.2f} "
              f"se/ref={se / abs(ref):.4f} "
              f"{'finite-n difference not evaluated' if limit is None else f'ref-limit={ref - limit:+.2e}'} "
              f"{'OK' if ok else 'NG'}")
        if not ok:
            bad.append(name)

    with ProcessPoolExecutor(max_workers=2) as ex:
        R = 200000
        res = list(ex.map(pois, [(k, R // 4) for k in range(4)]))
        limit = Phi(2 - math.sqrt(C1)) + Phi(-2 - math.sqrt(C1))
        ex_lr, ex_w, lost = exact_exp1()
        print(f"exp1 numeric: LR={ex_lr:.6f} Wald={ex_w:.6f} limit={limit:.6f} discarded<={lost:.1e}")
        for i, (nm, ref) in enumerate((("exp1 LR power", ex_lr), ("exp1 Wald power", ex_w))):
            p = sum(r[i] for r in res) / R
            judge(nm, p, ref, math.sqrt(ref * (1 - ref) / R), limit)

        R = 100000
        phi0 = 1 / math.sqrt(2 * math.pi)
        phi1 = phi0 * math.exp(-0.5)
        p1, p2 = Phi(-1), 0.5 - Phi(-1)
        lam = 1 - 2 * (phi1**2 / p1 + (phi0 - phi1) ** 2 / p2)
        z = np.linspace(-10, 10, 200001)
        g = np.where(C2 - lam * z**2 > 0, np.exp(-(C2 - lam * z**2) / 2), 1.0)
        tail = float(np.sum(g * np.exp(-z**2 / 2)) * (z[1] - z[0]) / math.sqrt(2 * math.pi))
        res = list(ex.map(gof, [(k, 2500, (-1.0, 0.0, 1.0), C2, 2) for k in range(R // 2500)]))
        rate = sum(r[0] for r in res) / R
        mean = sum(r[1] for r in res) / R
        var = sum(r[2] for r in res) / R - mean**2
        judge("exp2 rejection (vs limit)", rate, tail, math.sqrt(tail * (1 - tail) / R), None)
        m2 = exact_exp2_mean()
        print(f"exp2 mean numeric error estimate: {abs(exact_exp2_mean(terms=10, deg=200) - m2):.1e}")
        judge("exp2 mean", mean, m2, math.sqrt(var / R), 2 + lam)

        lam2 = 1 - 2 / math.pi
        th = 2 * (1 - Phi(math.sqrt(C1 / lam2)))
        ref, lost = exact_exp3()
        # 刻みの誤差と積分の打ち切りの誤差を別々に見る
        half_step = exact_exp3(points=40000, tmax=0.5)[0]   # 上限は固定、刻みを半分
        longer = exact_exp3(points=40000, tmax=1.0)[0]      # 刻みは固定、上限を2倍
        print(f"exp3 numeric error (step halved, tmax=0.5 fixed): {abs(half_step - ref):.1e}")
        print(f"exp3 numeric error (tmax 0.5->1.0, step fixed): {abs(longer - ref):.1e}")
        print(f"exp3 numeric: {ref:.6f} limit={th:.6f} discarded<={lost:.1e}")
        res = list(ex.map(gof, [(k, 2500, (0.0,), C1, 3) for k in range(R // 2500)]))
        judge("exp3 rejection", sum(r[0] for r in res) / R, ref, math.sqrt(ref * (1 - ref) / R), th, r=0.1)

    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
