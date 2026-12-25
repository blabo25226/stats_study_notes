"""第6章の乱数実験：二重井戸 U = x^4/4 - x^2/2 の粒が山を越えるまでの時間と、緩和の速さ。

無次元の設定。U の障壁の高さは 1/4、kT = 1/(4 βΔU)。

基準（実行前に固定。結果を見て変えない）:
  A 過減衰 dX = -U'(X) dt + sqrt(2 kT) dW。x=-1 から出て、x=1 と x=0 に初めて着く時刻を記録する。
    オイラー・丸山法、刻み h=0.01、着いたかどうかは離散の時刻でだけ判定する。
    βΔU = 2, 5, 8、各 4000 本を独立なシード3個で繰り返す。
    組1・2・3のシードは βΔU=2 が 601, 621, 631、5 が 602, 622, 632、8 が 603, 623, 633。
    A1（x=1）: |平均 - 厳密値| <= 3 SE + 0.01*厳密値、かつ SE <= 0.02*厳密値。
    A2（x=0）: 離散判定は境界を 0.5826*sqrt(2 kT h) だけ奥にずらした問題に近いと予想し、
              |平均 - 厳密値(ずらした境界)| <= 3 SE + 0.01*その値。
  B 刻みの依存。βΔU=5、x=0 に着く時刻、h = 0.04, 0.0025、各 4000 本。
    シードは h=0.04 が 604, 624, 634、h=0.0025 が 605, 625, 635。
    合格は A2 と同じ式。
  C 低減衰 dX = V dt, dV = (-U'(X) - zeta V) dt + sqrt(2 zeta kT) dW（m=1、βΔU=5）。
    BAOAB 法、刻み 0.05。左の井戸（x<0）に制限した平衡分布から 40000 本を出し、
    x<0 にいる割合 f(t) から lambda = log((2f(t1)-1)/(2f(t2)-1))/(t2-t1) を推定する。
    zeta=1（t1=50, t2=450、シード 611, 641, 651）、
    zeta=0.02（t1=300, t2=1500、シード 612, 642, 652）。
    比較する値は、固有値の数値計算の lambda_1（check_ch06.py の値）。
    合格: |推定 - lambda_1| <= 3 SE + 0.02*lambda_1（SE は二項分布の分散からの伝播）。
組2・3のシードと合否の式は実行の前に書いた（組1は前の版の実行と同じシード）。
どれか1つでも不合格なら終了コード 1。引数に 1, 2, 3 を与えるとその組だけ実行する（引数なしは3組全部）。
乱数は numba の中の np.random（各道に SeedSequence(seed).generate_state で別のシードを与える）。
"""
import sys
import time

import numba
import numpy as np
from numba import njit, prange

print("python", sys.version.split()[0], "numpy", np.__version__, "numba", numba.__version__)
ok = True


def judge(name, est, pred, se, extra):
    global ok
    passed = abs(est - pred) <= 3 * se + extra
    ok &= bool(passed)
    print(f"{name}: est={est:.6g} pred={pred:.6g} SE={se:.3g} z={(est - pred) / se:+.2f} {'PASS' if passed else 'FAIL'}")


def tau_exact(x0, b, kT):
    y = np.linspace(-2.5, b, 600001)
    h = y[1] - y[0]
    U = y**4 / 4 - y**2 / 2 + 0.25
    f = np.exp(-U / kT)
    inner = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2)]) * h
    g = np.exp(U / kT) * inner
    G = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2)]) * h
    return (G[-1] - np.interp(x0, y, G)) / kT


@njit(parallel=True, cache=False)
def passage(seeds, kT, h):
    n = seeds.size
    t0 = np.empty(n)
    t1 = np.empty(n)
    s = np.sqrt(2 * kT * h)
    for i in prange(n):
        np.random.seed(seeds[i])
        x = -1.0
        k = 0
        first0 = -1
        while x < 1.0:
            x += -(x * x * x - x) * h + s * np.random.standard_normal()
            k += 1
            if first0 < 0 and x >= 0.0:
                first0 = k
        t0[i] = first0 * h
        t1[i] = k * h
    return t0, t1


@njit(parallel=True, cache=False)
def passage0(seeds, kT, h):
    n = seeds.size
    t0 = np.empty(n)
    s = np.sqrt(2 * kT * h)
    for i in prange(n):
        np.random.seed(seeds[i])
        x = -1.0
        k = 0
        while x < 0.0:
            x += -(x * x * x - x) * h + s * np.random.standard_normal()
            k += 1
        t0[i] = k * h
    return t0


@njit(parallel=True, cache=False)
def baoab(seeds, x0, zeta, kT, h, n1, n2):
    n = seeds.size
    left1 = np.zeros(n)
    left2 = np.zeros(n)
    c = np.exp(-zeta * h)
    s = np.sqrt(kT * (1 - c * c))
    for i in prange(n):
        np.random.seed(seeds[i])
        x = x0[i]
        v = np.sqrt(kT) * np.random.standard_normal()
        for k in range(1, n2 + 1):
            v -= 0.5 * h * (x * x * x - x)
            x += 0.5 * h * v
            v = c * v + s * np.random.standard_normal()
            x += 0.5 * h * v
            v -= 0.5 * h * (x * x * x - x)
            if k == n1:
                left1[i] = x < 0
        left2[i] = x < 0
    return left1, left2


def seeds_of(seed, n):
    return np.random.SeedSequence(seed).generate_state(n).astype(np.int64)


def report(name, t, pred, extra_rel=0.01):
    se = t.std(ddof=1) / np.sqrt(t.size)
    judge(name, t.mean(), pred, se, extra_rel * pred)
    return se


start = time.time()
h = 0.01
SETS = [int(a) - 1 for a in sys.argv[1:]] or [0, 1, 2]
for bd, seed in [(bd, SEEDS[k]) for k in SETS for bd, SEEDS in ((2, (601, 621, 631)), (5, (602, 622, 632)), (8, (603, 623, 633)))]:
    print(f"seed {seed}")
    kT = 1 / (4 * bd)
    t0, t1 = passage(seeds_of(seed, 4000), kT, h)
    ex1, ex0 = tau_exact(-1, 1, kT), tau_exact(-1, 0, kT)
    se = report(f"A1 bd={bd} to x=1", t1, ex1)
    ok &= bool(se <= 0.02 * ex1)
    print(f"   SE/exact={se/ex1:.4f} std/mean={t1.std()/t1.mean():.3f} "
          f"P(T>mean)={np.mean(t1 > t1.mean()):.3f} kramers={2*np.pi/np.sqrt(2)*np.exp(bd):.6g}")
    b_eff = 0.5826 * np.sqrt(2 * kT * h)
    report(f"A2 bd={bd} to x=0 (shifted)", t0, tau_exact(-1, b_eff, kT))
    print(f"   unshifted exact={ex0:.6g} sim/unshifted={t0.mean()/ex0:.4f}")
    print("   elapsed", round(time.time() - start, 1), flush=True)

kT = 0.05
for hh, seed in [(hh, SEEDS[k]) for k in SETS for hh, SEEDS in ((0.04, (604, 624, 634)), (0.0025, (605, 625, 635)))]:
    print(f"seed {seed}")
    t0 = passage0(seeds_of(seed, 4000), kT, hh)
    b_eff = 0.5826 * np.sqrt(2 * kT * hh)
    report(f"B h={hh} to x=0 (shifted)", t0, tau_exact(-1, b_eff, kT))
    print(f"   sim/unshifted={t0.mean()/tau_exact(-1, 0, kT):.4f}", flush=True)


def left_equilibrium(rng, n):
    y = np.linspace(-2.5, 0, 200001)
    w = np.exp(-(y**4 / 4 - y**2 / 2 + 0.25) / kT)
    F = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)])
    return np.interp(rng.random(n), F / F[-1], y)


N = 40000
for zeta, t1, t2, seed, lam in [(z, a, b, SEEDS[k], l) for k in SETS for z, a, b, SEEDS, l in
                                ((1.0, 50.0, 450.0, (611, 641, 651), 0.00178535), (0.02, 300.0, 1500.0, (612, 642, 652), 0.000447254))]:
    print(f"seed {seed}")
    dt = 0.05
    ss = np.random.SeedSequence(seed).spawn(2)
    x0 = left_equilibrium(np.random.default_rng(ss[0]), N)
    l1, l2 = baoab(ss[1].generate_state(N).astype(np.int64), x0, zeta, kT, dt, int(round(t1 / dt)), int(round(t2 / dt)))
    f1, f2 = l1.mean(), l2.mean()
    est = np.log((2 * f1 - 1) / (2 * f2 - 1)) / (t2 - t1)
    var = 4 * f1 * (1 - f1) / N / (2 * f1 - 1) ** 2 + 4 * f2 * (1 - f2) / N / (2 * f2 - 1) ** 2
    se = np.sqrt(var) / (t2 - t1)
    judge(f"C zeta={zeta} (f1={f1:.4f}, f2={f2:.4f})", est, lam, se, 0.02 * lam)
    print("   elapsed", round(time.time() - start, 1), flush=True)

print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
