"""MB1 第1章の数値実験（確率を使わないので乱数のシードはない）。

実験1：母数の違うロジスティックの集団を、元の式のまま数値的に解き、
       (rt, N/K) の目盛りで重なるかを見る。時間刻みは t で共通の h（r ごとに rh が違う）。
実験2：連鎖 A→B→C の無次元の式で、遅い時間・速い時間の近似の誤差が、
       小さい母数 eps の1乗で減るかを見る。

合否の基準（実行の前に固定。変えない）
 1a  初期値の比 u0 が同じ4集団の N/K の、集団間の差の最大値が 1e-8 以下
 1b  各集団の N/K と厳密解の差の最大値が 1e-8 以下
 1c  失敗条件：u0 だけを 0.05 から 0.2 に変えた集団は、差の最大値が 0.1 以上になる
 2a  数値解と厳密解の差が 1e-8 以下。刻みを半分にしても誤差の指標の変化が 1e-8 以下
 2b  eps を半分にするごとに、E_slow（T∈[0.5,5]）と E_fast（tau∈[0,3]）の比が [1.7, 2.3]
 2c  接合近似の誤差の最大値が eps 以下
 2d  失敗条件：遅い時間の近似を T=0 から測ると、どの eps でも誤差が 0.99 以上で減らない
"""
import sys

import numpy as np

print("python", sys.version.split()[0], "numpy", np.__version__)


def rk4(f, y0, h, n):
    out = np.empty((n + 1,) + np.shape(y0))
    y = np.array(y0, dtype=float)
    out[0] = y
    for i in range(n):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i + 1] = y
    return out


def U(tau, u0):
    return u0 / (u0 + (1 - u0) * np.exp(-tau))


# ---------- 実験1 ----------
pops = [(0.5, 100.0, 5.0), (1.0, 300.0, 15.0), (2.0, 50.0, 2.5), (0.25, 1000.0, 50.0)]
taus = np.arange(0, 12.01, 0.5)


def scaled_values(r, K, N0, h=0.01):
    n = int(round(taus[-1] / r / h))
    sol = rk4(lambda N: r * N * (1 - N / K), N0, h, n)
    idx = np.rint(taus / r / h).astype(int)
    assert np.allclose(idx * h * r, taus)
    return sol[idx] / K


vals = np.array([scaled_values(*p) for p in pops])
spread = float((vals.max(axis=0) - vals.min(axis=0)).max())
exact_err = float(np.abs(vals - U(taus, 0.05)).max())
other = scaled_values(1.0, 300.0, 60.0)
gap = float(np.abs(other - vals[1]).max())
print(f"exp1 spread={spread:.2e} exact_err={exact_err:.2e} gap_other_u0={gap:.3f}")
res = {"1a": spread <= 1e-8, "1b": exact_err <= 1e-8, "1c": gap >= 0.1}


# ---------- 実験2 ----------
def chain(eps, div):
    h = eps / div
    n = int(round(5 / h))
    sol = rk4(lambda y: np.array([-y[0], (y[0] - y[1]) / eps]), [1.0, 0.0], h, n)
    T = h * np.arange(n + 1)
    a, b = sol[:, 0], sol[:, 1]
    tau = T / eps
    exact = (np.exp(-T) - np.exp(-tau)) / (1 - eps)
    slow = np.exp(-T)
    fast = 1 - np.exp(-tau)
    d = dict(
        num=float(np.abs(b - exact).max()),
        slow=float(np.abs(b - slow)[T >= 0.5 - 1e-12].max()),
        fast=float(np.abs(b - fast)[tau <= 3 + 1e-9].max()),
        comp=float(np.abs(b - (slow + fast - 1)).max()),
        slow0=float(np.abs(b - slow).max()),
    )
    return d


epss = [0.1 / 2**k for k in range(5)]
tab = [chain(e, 100) for e in epss]
tab2 = [chain(e, 200) for e in epss]
for e, d in zip(epss, tab):
    print(f"eps={e:.5f} slow={d['slow']:.5f} fast={d['fast']:.5f} comp={d['comp']:.5f} slow0={d['slow0']:.4f} num={d['num']:.1e}")
ratios = {k: [tab[i][k] / tab[i + 1][k] for i in range(4)] for k in ("slow", "fast")}
print("ratios", {k: [round(x, 3) for x in v] for k, v in ratios.items()})
step = max(abs(x[k] - y[k]) for x, y in zip(tab, tab2) for k in ("slow", "fast", "comp", "slow0"))
print(f"step halving change={step:.1e}")
# 追加の診断（結果を見た後に足した。合否には使わない）：差の出所を分ける
for k in ("slow", "fast", "comp", "slow0"):
    print(f"  halving change {k}={max(abs(x[k] - y[k]) for x, y in zip(tab, tab2)):.1e}")
print(f"  |rk4-exact| with h=eps/200: {max(d['num'] for d in tab2):.1e}")


# 追加の診断（結果を見た後に足した。合否には使わない）：厳密解だけで2つの格子の最大値を比べる
def slow_exact(eps, div):
    h = eps / div
    T = h * np.arange(int(round(5 / h)) + 1)
    exact = (np.exp(-T) - np.exp(-T / eps)) / (1 - eps)
    return float(np.abs(exact - np.exp(-T))[T >= 0.5 - 1e-12].max())


only_exact = max(abs(slow_exact(e, 100) - slow_exact(e, 200)) for e in epss)
print(f"  exact-only grid change slow={only_exact:.2e}")
print("  E_slow (unrounded)", [f"{d['slow']:.10f}" for d in tab])
print("  E_fast (unrounded)", [f"{d['fast']:.10f}" for d in tab])
res["2a"] = max(d["num"] for d in tab) <= 1e-8 and step <= 1e-8
res["2b"] = all(1.7 <= x <= 2.3 for v in ratios.values() for x in v)
res["2c"] = all(d["comp"] <= e for e, d in zip(epss, tab))
res["2d"] = all(d["slow0"] >= 0.99 for d in tab)
print(res)
print("2a は基準に合わなかった。本文にそのとおり書く。" if not res["2a"] else "")
sys.exit(0 if all(res.values()) else 1)
