"""第5章の数値実験。下の設定と合否の基準は、実行の前に書いて固定した。

模型：移入死滅過程（合成の率 k=10、分解の率 delta=1、初期値 0）。細胞の数 M=200。期間 [0,2]。
データの取り方（どれも細胞の数は200）：
  (A) 完全観測：各細胞の [0,2] の道の全部。
  (B) 離散観測：各細胞を時刻 0.5, 1, 1.5, 2 に測る（同じ細胞を追う）。尤度は遷移確率の積。
  (C) スナップショット：100個を時刻0.5に、別の100個を時刻2に測る（1個は1回だけ）。尤度は周辺分布の積。
  (D) (B) のデータを、同じ細胞であることを無視して周辺分布の積で当てはめる。
繰り返し：R=1000回。独立なシード 20260501, 20260502, 20260503（それぞれ独立に判定）。
理論値：(A)(B)(C) は、1回の実験の情報行列の逆行列の対角の平方根。(D) はサンドイッチ型の分散
  J^{-1} K J^{-1}（J は誤った尤度の情報行列、K は同じ細胞の相関を入れたスコアの分散）。
  情報行列は遷移確率とポアソン分布から数値で計算する（乱数は使わない）。
合否（シードごと）：
  (1) (A)(B)(C)(D) の k と delta で、推定値の標準偏差 / 理論値 が 0.93〜1.07
      （標準偏差のモンテカルロ誤差は相対で約 1/sqrt(2R)=0.022、その約3倍）。
  (2) k と delta の両方で、標準偏差が (A) < (B) < (C)。
  (3) 推定値が有限にならない繰り返しの割合が 1% 以下（出たら数えて除く）。
失敗の条件：どれか1つでも外れたら非0で終わり、そのまま記録する。
"""
import math
import platform
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import poisson

K0, D0, M, T = 10.0, 1.0, 200, 2.0
TIMES = np.array([0.5, 1.0, 1.5, 2.0])
R = 1000
SEEDS = [20260501, 20260502, 20260503]
NS = 70  # 状態の打ち切り（平均は高々10なので、それより大きい値は実質起こらない）


def mean_t(k, d, t):
    return k / d * (1 - np.exp(-d * t))


def trans_table(k, d, dt, xmax):
    """p(y|x)：Bin(x,s) と Po(mu) の和。x を1つ増やすごとに分子1個分を畳み込む。"""
    s = math.exp(-d * dt)
    mu = k / d * (1 - s)
    P = np.empty((xmax + 1, NS))
    P[0] = poisson.pmf(np.arange(NS), mu)
    for x in range(1, xmax + 1):
        P[x] = (1 - s) * P[x - 1]
        P[x, 1:] += s * P[x - 1, :-1]
    return P


# ---- 理論値 ----
def theory():
    h = 1e-5
    th = np.array([K0, D0])
    E = np.eye(2)
    # (A)
    intm = K0 / D0 * (T - (1 - math.exp(-D0 * T)) / D0)
    se_a = np.sqrt([K0 / (M * T), D0 / (M * intm)])
    # (B)
    Pc = trans_table(K0, D0, 0.5, NS - 1)
    dP = [(trans_table(*(th + h * E[i]), 0.5, NS - 1) - trans_table(*(th - h * E[i]), 0.5, NS - 1)) / (2 * h)
          for i in range(2)]
    info_x = np.zeros((NS, 2, 2))
    mask = Pc > 1e-250
    for i in range(2):
        for j in range(2):
            info_x[:, i, j] = np.where(mask, dP[i] * dP[j] / np.where(mask, Pc, 1), 0).sum(1)
    I = np.zeros((2, 2))
    for t_prev in (0.0, 0.5, 1.0, 1.5):
        px = poisson.pmf(np.arange(NS), mean_t(K0, D0, t_prev))
        I += M * np.einsum("x,xij->ij", px, info_x)
    se_b = np.sqrt(np.diag(np.linalg.inv(I)))

    # (C)
    def grad_m(t):
        return np.array([(mean_t(*(th + h * E[i]), t) - mean_t(*(th - h * E[i]), t)) / (2 * h) for i in range(2)])

    I = sum(M / 2 * np.outer(grad_m(t), grad_m(t)) / mean_t(K0, D0, t) for t in (0.5, 2.0))
    se_c = np.sqrt(np.diag(np.linalg.inv(I)))
    # (D): 1細胞のスコア sum_t (Y_t/m_t - 1) grad m_t、Cov(Y_s,Y_t)=m_s exp(-d(t-s))
    G = np.array([grad_m(t) / mean_t(K0, D0, t) for t in TIMES])
    C = np.array([[mean_t(K0, D0, min(s, t)) * math.exp(-D0 * abs(t - s)) for t in TIMES] for s in TIMES])
    J = sum(np.outer(grad_m(t), grad_m(t)) / mean_t(K0, D0, t) for t in TIMES) * M
    Kv = M * G.T @ C @ G
    Ji = np.linalg.inv(J)
    se_d = np.sqrt(np.diag(Ji @ Kv @ Ji))
    naive = np.sqrt(np.diag(Ji))
    return [se_a, se_b, se_c, se_d], naive


# ---- 推定 ----
def simulate_cells(rng):
    nb = rng.poisson(K0 * T, M)
    n = nb.sum()
    cell = np.repeat(np.arange(M), nb)
    arr = rng.uniform(0, T, n)
    life = rng.exponential(1 / D0, n)
    end = arr + life
    nd = (end < T).sum()
    H = np.minimum(life, T - arr).sum()
    Y = np.zeros((M, len(TIMES) + 1), int)
    for i, t in enumerate(TIMES):
        Y[:, i + 1] = np.bincount(cell[(arr <= t) & (end > t)], minlength=M)
    return n, nd, H, Y


def fit_discrete(Y, start):
    x = Y[:, :-1].ravel()
    y = Y[:, 1:].ravel()
    C = np.zeros((x.max() + 1, NS))
    np.add.at(C, (x, y), 1)
    ix = C.nonzero()
    w = C[ix]

    def nll(p):
        k, d = np.exp(p)
        P = trans_table(k, d, 0.5, C.shape[0] - 1)
        return -(w * np.log(P[ix] + 1e-300)).sum()

    r = minimize(nll, np.log(start), method="BFGS", options={"gtol": 1e-4})
    return np.exp(r.x)


def fit_marginal(times, sums, counts, start):
    def nll(p):
        k, d = np.exp(p)
        m = mean_t(k, d, times)
        return -(sums * np.log(m) - counts * m).sum()

    r = minimize(nll, np.log(start), method="BFGS", options={"gtol": 1e-6})
    return np.exp(r.x)


def fit_two(m1, m2):
    """2時点の平均から。解があるのは 1 < m2/m1 < 4 のときだけ。"""
    if m1 <= 0 or not 1 < m2 / m1 < 4:
        return np.array([np.nan, np.nan])
    r = m2 / m1
    lo, hi = 0.0, 1.0
    for _ in range(60):
        a = (lo + hi) / 2
        if 1 + a + a * a + a ** 3 < r:
            lo = a
        else:
            hi = a
    d = -2 * math.log(a)
    return np.array([m1 / (1 - a) * d, d])


def one_seed(seed):
    rng = np.random.default_rng(seed)
    out = np.empty((4, R, 2))
    start = [K0, D0]
    for r in range(R):
        nb, nd, H, Y = simulate_cells(rng)
        out[0, r] = nb / (M * T), nd / H
        out[1, r] = fit_discrete(Y, start)
        y1 = rng.poisson(mean_t(K0, D0, 0.5), M // 2)
        y2 = rng.poisson(mean_t(K0, D0, 2.0), M // 2)
        out[2, r] = fit_two(y1.mean(), y2.mean())
        out[3, r] = fit_marginal(TIMES, Y[:, 1:].sum(0), np.full(4, M), start)
    return seed, out


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    se, naive = theory()
    names = ["A 完全", "B 離散", "C スナップ", "D 時系列を無視"]
    for n, s in zip(names, se):
        print(f"理論の標準偏差 {n}: k {s[0]:.4f}  delta {s[1]:.4f}")
    print(f"D の独立とみなした標準誤差: k {naive[0]:.4f}  delta {naive[1]:.4f}")
    ok = True
    with ProcessPoolExecutor(3) as ex:
        for seed, out in ex.map(one_seed, SEEDS):
            print(f"--- シード {seed}")
            sds = []
            for i, n in enumerate(names):
                v = out[i][np.isfinite(out[i]).all(1)]
                fail = 1 - len(v) / R
                sd = v.std(0, ddof=1)
                sds.append(sd)
                ratio = sd / se[i]
                good = bool(((ratio >= 0.93) & (ratio <= 1.07)).all()) and fail <= 0.01
                ok &= good
                print(f"{n}: 平均 {v.mean(0)[0]:.3f} {v.mean(0)[1]:.4f}  SD {sd[0]:.4f} {sd[1]:.4f}  "
                      f"比 {ratio[0]:.3f} {ratio[1]:.3f}  解なし {fail:.3f}  {'合格' if good else '不合格'}")
            order = bool((sds[0] < sds[1]).all() and (sds[1] < sds[2]).all())
            ok &= order
            print("順序 A<B<C:", "合格" if order else "不合格")
    print("総合:", "合格" if ok else "不合格")
    raise SystemExit(0 if ok else 1)
