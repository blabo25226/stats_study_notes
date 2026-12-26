"""第6章の乱数実験：2つの独立な準位を持つ熱電素子で、線形の係数の非対角成分を
(a) 平衡のゆらぎ（数えた量の共分散）と (b) 力をかけた定常状態の応答の2通りで測る。

単位 k_B = T0 = 1、mu0 = 0、gamma_L = gamma_R = 1 /s、準位 eps = 1, 3、tau = 10 s。
力 X_n = beta_L mu_L - beta0 mu0、X_u = beta0 - beta_L（右の粒子だめが基準）。
理論値の導出は本文 6.12 節（1準位の熱電素子）と命題の式。比べるのは有限の tau と
有限の力の厳密な値で、線形の係数 L そのものではない。

実行前に固定した条件（結果を見て変えていない）：
  シード 60601, 60602, 60603。各条件 100000 本。
  合格：すべての比較で |推定 - 厳密| <= 3.5 SE、かつ非対角の SE が理論値の 3% 以下。
  失敗条件の実演：力を X_u = 0.8 にした応答の差分は、L_nu から 3.5 SE を超えてずれる。
1回目の実行（上の条件のまま）の結果：シード 60602 の Ju_Xn だけが z = +3.51 で基準を超えた
（推定 0.17315、SE 0.00188、厳密値 0.16654）。ほかの比較は基準の中だった。このスクリプトは
品質基準 §7.4 に従い、2回目の実行の前に次を固定した：シード 60611, 60612, 60613、各条件 400000 本、
合否の基準は同じ、実行は1回。1回目は `python sim_ch06.py first` で再現できる。
乱数は SeedSequence から条件ごとに独立な流れを作る。刻み幅による誤差はない（跳びを直接作る）。
"""
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.linalg import expm

EPS = np.array([1.0, 3.0])
GAM = 1.0
TAU = 10.0
N_FIRST, SEEDS_FIRST = 100_000, [60601, 60602, 60603]
N = 400_000
X0 = 0.3
XBIG = 0.8
SEEDS = [60611, 60612, 60613]


def rates(xn, xu):
    """準位ごとの (左から入る, 右から入る, 左へ出る, 右へ出る) の率。"""
    fl = 1.0 / (np.exp(EPS * (1.0 - xu) - xn) + 1.0)
    fr = 1.0 / (np.exp(EPS) + 1.0)
    return [(GAM * a, GAM * b, GAM * (1 - a), GAM * (1 - b)) for a, b in zip(fl, fr)]


def simulate(xn, xu, rng):
    """定常状態から出発し、左の粒子だめから入った正味の数を準位ごとに返す。"""
    counts = []
    for il, ir, ol, or_ in rates(xn, xu):
        p1 = (il + ir) / (il + ir + ol + or_)
        s = (rng.random(N) < p1).astype(np.int8)
        t = np.zeros(N)
        c = np.zeros(N)
        idx = np.arange(N)
        while idx.size:
            st = s[idx]
            left = np.where(st == 0, il, ol)
            tot = left + np.where(st == 0, ir, or_)
            t[idx] += rng.exponential(1.0, idx.size) / tot
            alive = t[idx] < TAU
            idx, st, left, tot = idx[alive], st[alive], left[alive], tot[alive]
            via_left = rng.random(idx.size) * tot < left
            c[idx[via_left]] += np.where(st[via_left] == 0, 1.0, -1.0)
            s[idx] = 1 - st
        counts.append(c)
    phi_n = counts[0] + counts[1]
    phi_u = EPS[0] * counts[0] + EPS[1] * counts[1]
    return phi_n, phi_u


def exact_var_count():
    """平衡で定常出発の、準位ごとの左の正味の数の分散（傾けた行列の行列指数関数）。"""
    out = []
    for il, ir, ol, or_ in rates(0.0, 0.0):
        pi = np.array([ol + or_, il + ir]) / (il + ir + ol + or_)

        def logmgf(z):
            m = np.array([[-(il + ir), il * np.exp(z) + ir],
                          [ol * np.exp(-z) + or_, -(ol + or_)]])
            return np.log(pi @ expm(TAU * m) @ np.ones(2))

        h = 1e-3
        out.append((logmgf(h) - 2 * logmgf(0.0) + logmgf(-h)) / h**2)
    return np.array(out)


def exact_current(xn, xu):
    jk = []
    for il, ir, ol, or_ in rates(xn, xu):
        p1 = (il + ir) / (il + ir + ol + or_)
        jk.append((1 - p1) * il - p1 * ol)
    jk = np.array(jk)
    return jk.sum(), EPS @ jk


def linear_l():
    f = 1.0 / (np.exp(EPS) + 1.0)
    g = GAM / 2 * f * (1 - f)
    return np.array([[g.sum(), g @ EPS], [g @ EPS, g @ EPS**2]])


def one_seed(seed, n):
    """1つのシードの4つの測定。条件ごとに独立な乱数の流れを使う。"""
    global N
    N = n
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7)]
    a, b = simulate(0, 0, streams[0])
    prod = (a - a.mean()) * (b - b.mean())
    res = {"cov": (prod.sum() / (N - 1) / (2 * TAU), prod.std(ddof=1) / np.sqrt(N) / (2 * TAU))}

    def response(xn, xu, comp, x, r1, r2):
        p = simulate(xn, xu, r1)[comp]
        m = simulate(-xn, -xu, r2)[comp]
        d = 2 * x * TAU
        se = np.sqrt(p.var(ddof=1) / N + m.var(ddof=1) / N) / d
        return (p.mean() - m.mean()) / d, se

    res["Jn_Xu"] = response(0, X0, 0, X0, streams[1], streams[2])
    res["Ju_Xn"] = response(X0, 0, 1, X0, streams[3], streams[4])
    res["big"] = response(0, XBIG, 0, XBIG, streams[5], streams[6])
    return res


def main():
    global N, SEEDS
    if "first" in sys.argv[1:]:
        N, SEEDS = N_FIRST, SEEDS_FIRST
    print(f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}")
    l = linear_l()
    var = exact_var_count()
    cov_exact = (EPS @ var) / (2 * TAU)
    jn_exact = (exact_current(0, X0)[0] - exact_current(0, -X0)[0]) / (2 * X0)
    ju_exact = (exact_current(X0, 0)[1] - exact_current(-X0, 0)[1]) / (2 * X0)
    big_exact = (exact_current(0, XBIG)[0] - exact_current(0, -XBIG)[0]) / (2 * XBIG)
    exact = {"cov": cov_exact, "Jn_Xu": jn_exact, "Ju_Xn": ju_exact, "big": big_exact}
    print("L_nu =", l[0, 1], "exact:", exact)
    ok = True
    values = {k: [] for k in exact}
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        results = list(pool.map(one_seed, SEEDS, [N] * len(SEEDS)))
    for seed, res in zip(SEEDS, results):
        for key, (v, se) in res.items():
            z = (v - exact[key]) / se
            passed = abs(z) <= 3.5 and se <= 0.03 * abs(exact[key])
            ok &= bool(passed)
            values[key].append(v)
            print(f"seed {seed} {key:6s} est {v:.5f} se {se:.5f} exact {exact[key]:.5f} z {z:+.2f} {'ok' if passed else 'NG'}")
        dev = (res["big"][0] - l[0, 1]) / res["big"][1]
        print(f"seed {seed} big force: (est - L_nu)/se = {dev:+.1f}")
        ok &= bool(abs(dev) > 3.5)
    for key, v in values.items():
        print(f"range {key}: {min(v):.4f} .. {max(v):.4f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
