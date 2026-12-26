"""第12章の数値実験（5つの課題）。NumPy と SciPy だけを使う。

実行前に決めた合否の基準（結果を見た後で変えない）
  * 比較は1シードあたり15個、シード3個で45個。|推定値 - 理論値| <= z * SE、z = norm.isf(0.005 / (2*45))
    （45個のどれかが偶然に外れる確率を約0.5%以下にする）。
  * SE の上限: 分散・拡散係数・平均到達時刻は理論値の2%、重みつき推定は3%、段分けは5%、
    2方向の推定の偏りは 0.02 (k_BT)。
  * 2方向の推定は、400回の繰り返しの標準偏差と、1回ごとに式から出す標準誤差の平均の比が 1±0.15。
失敗の条件: どれか1つでも外れれば、非0で終了する。
期待する出力: 各行に 名前、推定値、SE、理論値、合否。最後に「全部合格」。
理論値の欄は、連続の時間の値ではなく、刻み h の計算そのものが持つ厳密な値（閉じた式か、
乱数を使わない格子の計算）である。刻みの誤差は check_ch12.py が別に確かめる。
シード: 20261301, 20261302, 20261303
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

SEEDS = [20261301, 20261302, 20261303]
NCOMP = 45
Z = norm.isf(0.005 / (2 * NCOMP))


# [code:trap]
def trap(h, n, M, rng, midpoint=False):  # theta = D = 1
    x = np.zeros(M)
    e = rng.standard_normal(M)
    s = np.sqrt(2 * h)
    for _ in range(n):
        f = rng.standard_normal(M)
        noise = (e + f) / 2 if midpoint else e
        x += -h * x + s * noise
        e = f
    return x
# [end]


def quartic(h, n, M, rng, midpoint=False):  # U = x^4/4, D = 1
    x = np.zeros(M)
    e = rng.standard_normal(M)
    for _ in range(n):
        f = rng.standard_normal(M)
        x += -h * x**3 + np.sqrt(2 * h) * ((e + f) / 2 if midpoint else e)
        e = f
    return x


# [code:inertia]
def baoab(x, v, h, g, w2, rng):  # g = gamma/m, w2 = kappa/m, kT/m = 1
    v = v - 0.5 * h * w2 * x
    x = x + 0.5 * h * v
    e = np.exp(-g * h)
    v = e * v + np.sqrt(1 - e * e) * rng.standard_normal(x.size)
    x = x + 0.5 * h * v
    v = v - 0.5 * h * w2 * x
    return x, v


def euler(x, v, h, g, w2, rng):
    xn = x + h * v
    v = v - h * (w2 * x + g * v) + np.sqrt(2 * g * h) * rng.standard_normal(x.size)
    return xn, v
# [end]


# [code:barrier]
def first_passage(h, M, rng, bridge, dU=4.0):  # D = 1, start -1, absorb x >= 0
    x = -np.ones(M)
    t = np.zeros(M)
    alive = np.arange(M)
    n = 0
    while alive.size:
        n += 1
        y = x[alive]
        z = y - h * 4 * dU * y * (y * y - 1) + np.sqrt(2 * h) * rng.standard_normal(y.size)
        hit = z >= 0
        if bridge:
            p = np.exp(-np.maximum(-y, 0) * np.maximum(-z, 0) / h)
            hit |= rng.random(y.size) < p
        t[alive[hit]] = (n - 0.5) * h if bridge else n * h
        x[alive] = z
        alive = alive[~hit]
    return t
# [end]


# [code:work]
def works(n, rng, v=3.0, tf=1.5, K=150, reverse=False):  # kT = gamma = kappa = 1
    dt = tf / K
    a = np.exp(-dt)
    s = np.sqrt(1 - a * a)
    lam = v * dt * np.arange(K + 1)
    if reverse:
        lam = lam[::-1]
    x = lam[0] + rng.standard_normal(n)
    W = np.zeros(n)
    for k in range(K):
        if reverse:  # 逆: 先に緩和してから中心を動かす
            x = lam[k] + a * (x - lam[k]) + s * rng.standard_normal(n)
        W += 0.5 * ((x - lam[k + 1]) ** 2 - (x - lam[k]) ** 2)
        if not reverse:
            x = lam[k + 1] + a * (x - lam[k + 1]) + s * rng.standard_normal(n)
    return W


def jarzynski(W):  # beta = 1
    m = W.min()
    return m - np.log(np.mean(np.exp(-(W - m))))


def bar(WF, WR):  # beta = 1
    nF, nR = len(WF), len(WR)
    off = np.log(nF / nR)
    g = lambda c: np.sum(expit(-(WF - c + off))) - np.sum(expit(-WR - c + off))
    lo = min(WF.min(), (-WR).min()) - 40
    hi = max(WF.max(), (-WR).max()) + 40
    c = brentq(g, lo, hi, xtol=1e-12)
    pF = expit(WF - c + off)
    pR = expit(-WR - c + off)
    var_g = nF * np.var(1 - pF) + nR * np.var(pR)
    slope = np.sum(pF * (1 - pF)) + np.sum(pR * (1 - pR))
    return c, np.sqrt(var_g) / slope
# [end]


# [code:rare]
def rare_ou(a, T, h, M, rng):  # P(X_T >= a), dX = -X dt + sqrt(2) dW, X_0 = 0
    N = round(T / h)
    c = (1 - h) ** np.arange(N)[::-1]
    u = a * c / (h * np.sum(c**2))
    x = np.zeros(M)
    logw = np.zeros(M)
    for n in range(N):
        eta = rng.standard_normal(M)
        m = u[n] * np.sqrt(h / 2)
        x += h * (-x + u[n]) + np.sqrt(2 * h) * eta
        logw += -m * eta - 0.5 * m * m
    w = np.exp(logw) * (x >= a)
    return w.mean(), w.std(ddof=1) / np.sqrt(M)


def splitting(h, N, levels, x0, c, rng, dU=8.0):  # D = 1, c へ戻る前に levels[-1] へ
    states = np.full(N, x0)
    p = 1.0
    for a in levels:
        x = states.copy()
        ok = x >= a  # 始めから次の段を越えている点は、そのまま成功
        alive = np.flatnonzero(~ok)
        while alive.size:
            y = x[alive]
            y = y - h * 4 * dU * y * (y * y - 1) + np.sqrt(2 * h) * rng.standard_normal(y.size)
            x[alive] = y
            ok[alive[y >= a]] = True
            alive = alive[(y < a) & (y > c)]
        n = ok.sum()
        if n == 0:
            return 0.0
        p *= n / N
        states = rng.choice(x[ok], N)
    return p
# [end]


LEVELS = [-0.65, -0.55, -0.4, -0.2, 0.8]

# 理論値（刻み h の計算がもつ厳密な値。check_ch12.py で独立に確かめる）
TH = {
    "trap_em": 4 / 3, "trap_lm": 1.0, "trap_mid": 1.0,
    "quart_em": 0.686878, "quart_lm": 0.674905,
    "bao_x": 1.0, "bao_v": 0.9375, "eul_x": 40 / 27, "eul_v": 64 / 27,
    "free_D": None,
    "mfpt_grid": 9.702689, "mfpt_br": 8.184254,
    "rare": None,
    "split": 2.339943e-4,
}


def free_theory(g, h, n):
    """自由な粒の BAOAB を n 歩したときの Var(x_n - x_0)/(2 n h) を D=1/g で割った値。"""
    e = np.exp(-g * h)
    idx = np.arange(n + 1)
    C = e ** np.abs(idx[:, None] - idx[None, :])
    w = np.full(n + 1, 2.0)
    w[0] = w[-1] = 1.0
    return (h * h / 4) * (w @ C @ w) / (2 * n * h) * g


def rare_theory(a=4.0, T=2.0, h=0.01):
    s2 = 2 * h * np.sum((1 - h) ** (2 * np.arange(round(T / h))))
    return norm.sf(a / np.sqrt(s2))


def mean_var(x):
    """平均0と分かっている量の2次の積率と、その標準誤差。"""
    y = x * x
    return y.mean(), y.std(ddof=1) / np.sqrt(y.size)


def run(seed):
    rs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(12)]
    out = {}
    M = 40000
    out["trap_em"] = mean_var(trap(0.5, 60, M, rs[0]))
    out["trap_lm"] = mean_var(trap(0.5, 60, M, rs[1], midpoint=True))
    # オイラー・丸山法の隣り合う2点の中点
    y = trap(0.5, 60, M, rs[2])
    y2 = y - 0.5 * y + rs[2].standard_normal(M)
    out["trap_mid"] = mean_var((y + y2) / 2)
    out["quart_em"] = mean_var(quartic(0.1, 200, M, rs[3]))
    out["quart_lm"] = mean_var(quartic(0.1, 200, M, rs[4], midpoint=True))
    for name, step in (("bao", baoab), ("eul", euler)):
        x, v = np.zeros(M), np.zeros(M)
        for _ in range(200):
            x, v = step(x, v, 0.5, 2.0, 1.0, rs[5])
        out[name + "_x"] = mean_var(x)
        out[name + "_v"] = mean_var(v)
    x, v = np.zeros(M), rs[6].standard_normal(M)
    for _ in range(200):
        x, v = baoab(x, v, 1.0, 4.0, 0.0, rs[6])
    m, se = mean_var(x)
    out["free_D"] = (m / (2 * 200 * 1.0) * 4.0, se / (2 * 200 * 1.0) * 4.0)
    for name, br in (("mfpt_grid", False), ("mfpt_br", True)):
        t = first_passage(0.005, 20000, rs[7 if br else 8], br)
        out[name] = (t.mean(), t.std(ddof=1) / np.sqrt(t.size))
    R, n = 400, 1000
    WF = works(R * n, rs[9]).reshape(R, n)
    WR = works(R * n, rs[9], reverse=True).reshape(R, n)
    res = np.array([bar(WF[i], WR[i]) for i in range(R)])
    jz = np.array([jarzynski(WF[i]) for i in range(R)])
    out["bar_mean"] = (res[:, 0].mean(), res[:, 0].std(ddof=1) / np.sqrt(R))
    out["bar_ratio"] = res[:, 0].std(ddof=1) / res[:, 1].mean()
    out["bar_sd"] = res[:, 0].std(ddof=1)
    out["jz"] = (jz.mean(), jz.std(ddof=1) / np.sqrt(R), jz.std(ddof=1))
    out["rare"] = rare_ou(4.0, 2.0, 0.01, 40000, rs[10])
    ps = np.array([splitting(0.002, 1000, LEVELS, -0.8, -1.0, rs[11]) for _ in range(100)])
    out["split"] = (ps.mean(), ps.std(ddof=1) / np.sqrt(ps.size))
    out["split_sd"] = ps.std(ddof=1) / ps.mean()
    return out


def main():
    TH["free_D"] = free_theory(4.0, 1.0, 200)
    TH["rare"] = rare_theory()
    with ProcessPoolExecutor(3) as ex:
        results = list(ex.map(run, SEEDS))
    ok = True
    limit = {k: 0.02 * abs(v) for k, v in TH.items()}
    limit["rare"] = 0.03 * TH["rare"]
    limit["split"] = 0.05 * TH["split"]
    print("z =", round(Z, 3), "numpy", np.__version__, "python", sys.version.split()[0])
    count = 0
    for seed, out in zip(SEEDS, results):
        print("seed", seed)
        for k in list(TH) + ["bar_mean"]:
            est, se = out[k]
            th = TH.get(k, 0.0)
            lim = limit.get(k, 0.02)
            good = abs(est - th) <= Z * se and se <= lim
            count += 1
            ok &= bool(good)
            print(f"  {k:10s} {est:.6g} SE {se:.3g} 理論 {th:.6g} {'合格' if good else '不合格'}")
        r = out["bar_ratio"]
        good = abs(r - 1) <= 0.15
        ok &= bool(good)
        print(f"  bar_ratio  {r:.3f} (bar_sd {out['bar_sd']:.4f}) {'合格' if good else '不合格'}")
        print("  jarzynski mean %.4f SE %.4f sd %.4f" % out["jz"], " split の1回の相対標準偏差 %.3f" % out["split_sd"])
    assert count == NCOMP, count
    print("全部合格" if ok else "不合格あり")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
