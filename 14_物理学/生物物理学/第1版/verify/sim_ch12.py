"""第12章の乱数の実験。

実行の前に決めた内容：
  シード 1201, 1202, 1203。
  (a) dX=(X-X^3)dt+sqrt(2D)dW（伊藤型）, D=0.25(1+qX^2), q=1,3。オイラー・丸山法、T=15、
      刻み 0.01 と 0.005、各シード 10000 本（出発点は0）。量は P(|X|<0.5)。
      理論値は定常密度の数値積分。標準誤差は3シードを合わせた2項分布の標準誤差。
      合格：刻み0.005で |平均-理論| <= 3.3 SE かつ SE <= 0.005。
  (b) 2状態の分裂する細胞の直接法。切り替え 1,1、分裂の速さ A:1.5 B:0.5（死なし）。
      100個（半々）から全体が20000個になるまで。各シード20回。量は最後のAの割合。
      理論値 (sqrt5-1)/2。合格：|平均-理論| <= 3.3 SE かつ SE <= 0.005。
  (c) 回る系 theta=1, omega=2, D=1。定常の初期値からオイラー・丸山法（刻み0.002）で t=1 まで、
      各シード 40000 本。量は E[X2(1)X1(0)]。理論値 e^{-1} sin 2。
      合格：|平均-理論| <= 3.3 SE かつ SE <= 0.005。
  失敗条件：刻みが粗い、定常に達していない、本数が足りないと基準を満たさない。
"""
import math

import numpy as np
from scipy.integrate import quad

SEEDS = [1201, 1202, 1203]
D0 = 0.25


def theory_prob(q):
    lp = lambda x: ((1 + q) / (2 * D0 * q**2) - 1) * math.log1p(q * x**2) - x**2 / (2 * D0 * q)
    f = lambda x: math.exp(lp(x))
    return quad(f, -0.5, 0.5)[0] / quad(f, -np.inf, np.inf)[0]


def em(q, dt, seed, n=10000, T=15.0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for _ in range(int(round(T / dt))):
        x += (x - x**3) * dt + np.sqrt(2 * D0 * (1 + q * x**2) * dt) * rng.standard_normal(n)
    return np.mean(np.abs(x) < 0.5)


def growth(seed, reps=20):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        na, nb = 50, 50
        u = rng.random(200000).tolist()
        i = 0
        while na + nb < 20000:
            if i == len(u):
                u = rng.random(200000).tolist()
                i = 0
            # 速さ: A->B na, B->A nb, A分裂 1.5na, B分裂 0.5nb
            r = u[i] * (2.5 * na + 1.5 * nb)
            i += 1
            if r < na:
                na -= 1
                nb += 1
            elif r < na + nb:
                nb -= 1
                na += 1
            elif r < 2.5 * na + nb:
                na += 1
            else:
                nb += 1
        out.append(na / (na + nb))
    return out


def rot(seed, n=40000, dt=0.002, T=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, n))
    x0 = x[0].copy()
    for _ in range(int(round(T / dt))):
        drift = np.stack([-x[0] - 2 * x[1], -x[1] + 2 * x[0]])
        x = x + drift * dt + math.sqrt(2 * dt) * rng.standard_normal((2, n))
    return x[1] * x0


def verdict(name, mean, th, se):
    ok = abs(mean - th) <= 3.3 * se and se <= 0.005
    print(f"{name}: 理論 {th:.4f} 実験 {mean:.4f} SE {se:.4f} z={(mean - th) / se:+.2f} {'合格' if ok else '不合格'}")
    return ok


if __name__ == "__main__":
    ok = []
    for q in [1, 3]:
        th = theory_prob(q)
        for dt in [0.01, 0.005]:
            vals = [em(q, dt, s) for s in SEEDS]
            m = float(np.mean(vals))
            res = verdict(f"(a) q={q} dt={dt}", m, th, math.sqrt(th * (1 - th) / 30000))
            if dt == 0.005:
                ok.append(res)
    f = np.array([v for s in SEEDS for v in growth(s)])
    ok.append(verdict("(b) 割合", f.mean(), (5**0.5 - 1) / 2, f.std(ddof=1) / math.sqrt(len(f))))
    y = np.concatenate([rot(s) for s in SEEDS])
    ok.append(verdict("(c) 回る相関", y.mean(), math.exp(-1) * math.sin(2), y.std(ddof=1) / math.sqrt(len(y))))
    if not all(ok):
        raise SystemExit("不合格あり")
