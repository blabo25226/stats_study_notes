"""MB1 第5章 演習 enshu:05-D1 の数値実験の一例（乱数を使う）。

目的: 時間経過 P(t_i) に正規の測定誤差を加えた人工データに、標準準定常状態近似 (sQ) と
      全準定常状態近似 (tQ) の式を最小二乗法で当てはめ、K_M と k2 の推定値の偏りを eps ごとに調べる。
真の値: k1=1, k_{-1}=k2=0.5 (K_M=1)。初期の基質 S0 は 1 と 4 の2本。E0=2*eps（E0 は既知とする）。
      eps = E0/(1+K_M)（S0=1 の曲線で定めた値）。
データ: 各曲線で 20 時刻（S0=1 の曲線の遅い時間 T=0.15, 0.30, ..., 3.0 と、同じ時刻を S0=4 にも使う）。
      誤差は独立な N(0, 0.01^2)。真の P は完全系を高精度（LSODA, rtol=1e-10）で解いた値。
乱数: numpy.random.SeedSequence(20260505) を eps の個数に spawn する。反復は各 eps で 200。
当てはめ: レーベンバーグ・マルカート法、母数は (log k2, log K_M)、初期値は (0.5, 1.0) の対数。
      （最初の実装は scipy.optimize.least_squares で1本ずつ当てはめ、10分で eps=1 が終わらなかった。
        データの作り方、乱数、下の合否の基準は変えず、まとめて解く形に書き換えた。）
出力: 推定値の平均と標準誤差（sd/sqrt(200)）。偏りの大きさに合否はつけない。
計算の合否の基準（実行の前に固定）:
  (1) eps=0.01 で、誤差なしのデータへの当てはめが、sQ, tQ とも K_M と k2 を 5% 以内で再現する。
  (2) tQ の積分の刻み数を2倍にしたときの、誤差なしのデータの推定値の変化が、すべての eps で 0.5% 以内。
不合格なら非 0 で終わる。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.integrate import solve_ivp

K1, KM1, K2 = 1.0, 0.5, 0.5
KM = (KM1 + K2) / K1
S0S = np.array([1.0, 4.0])
EPS = [0.01, 0.1, 0.3, 1.0]
REPS = 200
NOISE = 0.01
SEED = 20260505


def times(E0):
    T = 0.15 * np.arange(1, 21)
    return T * (1.0 + KM) / (K2 * E0)


def true_p(E0, t):
    out = []
    for S0 in S0S:
        def f(_, y):
            S, C = y
            v = K1 * (E0 - C) * S
            return [-v + KM1 * C, v - (KM1 + K2) * C]
        sol = solve_ivp(f, (0, t[-1]), [S0, 0.0], method="LSODA", t_eval=t, rtol=1e-10, atol=1e-12)
        out.append(S0 - sol.y[0] - sol.y[1])
    return np.concatenate(out)


def model(theta, E0, t, kind, sub):
    """theta は (本数, 2) の (log k2, log K_M)。遅い変数 X（sQ は S、tQ は全基質）を RK4 で解き、
    P = S0 - X を (本数, 40) で返す。"""
    k2 = np.exp(theta[:, :1])
    km = np.exp(theta[:, 1:])

    def f(X):
        if kind == "sQ":
            return -k2 * E0 * X / (km + X)
        b = E0 + km + X
        return -k2 * 2 * E0 * X / (b + np.sqrt(np.maximum(b * b - 4 * E0 * X, 0.0)))

    X = np.tile(S0S, (theta.shape[0], 1))
    out = np.empty((theta.shape[0], 2, t.size))
    prev = 0.0
    for i, ti in enumerate(t):
        h = (ti - prev) / sub
        for _ in range(sub):
            a = f(X)
            b = f(X + h / 2 * a)
            c = f(X + h / 2 * b)
            d = f(X + h * c)
            X = X + h / 6 * (a + 2 * b + 2 * c + d)
        out[:, :, i] = S0S - X
        prev = ti
    return out.reshape(theta.shape[0], -1)


def fit(Y, E0, t, kind, sub=8):
    """Y の各行を別々に、レーベンバーグ・マルカート法でまとめて当てはめる。収束しない行があれば例外。"""
    Y = np.atleast_2d(Y)
    n = Y.shape[0]
    th = np.tile(np.log([0.5, 1.0]), (n, 1))
    lam = np.full(n, 1e-2)
    r = model(th, E0, t, kind, sub) - Y
    cost = (r * r).sum(axis=1)
    for _ in range(100):
        base = r + Y
        J = np.stack([(model(th + 1e-6 * np.eye(2)[j], E0, t, kind, sub) - base) / 1e-6 for j in range(2)], axis=2)
        g = np.einsum("nij,ni->nj", J, r)
        H = np.einsum("nij,nik->njk", J, J)
        D = H + lam[:, None, None] * H * np.eye(2)
        step = -np.linalg.solve(D, g[:, :, None])[:, :, 0]
        step = np.clip(step, -1.0, 1.0)
        new = np.clip(th + step, np.log(1e-3), np.log(1e3))
        rn = model(new, E0, t, kind, sub) - Y
        cn = (rn * rn).sum(axis=1)
        acc = cn <= cost
        small = np.abs(step).max(axis=1) < 1e-7
        th[acc], r[acc], cost[acc] = new[acc], rn[acc], cn[acc]
        lam = np.where(acc, lam / 3, lam * 5)
        if small.all():
            return np.exp(th)
    raise RuntimeError(f"not converged: {int((~small).sum())} rows ({kind})")


def one(args):
    eps, ss = args
    E0 = eps * (1.0 + KM)
    t = times(E0)
    p = true_p(E0, t)
    rng = np.random.default_rng(ss)
    res = {}
    clean = {k: fit(p, E0, t, k)[0] for k in ("sQ", "tQ")}
    refine = np.max(np.abs(fit(p, E0, t, "tQ", 16)[0] / clean["tQ"] - 1))
    data = p + NOISE * rng.standard_normal((REPS, p.size))
    for k in ("sQ", "tQ"):
        est = fit(data, E0, t, k)
        res[k] = (est.mean(axis=0), est.std(axis=0, ddof=1) / np.sqrt(REPS))
    return eps, clean, refine, res


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    seeds = np.random.SeedSequence(SEED).spawn(len(EPS))
    ok = True
    with ProcessPoolExecutor() as ex:
        for eps, clean, refine, res in ex.map(one, zip(EPS, seeds)):
            print(f"eps={eps}: refine={refine:.2e}")
            for k in ("sQ", "tQ"):
                m, se = res[k]
                print(f"  {k} clean k2={clean[k][0]:.4f} KM={clean[k][1]:.4f} | "
                      f"mean k2={m[0]:.4f}({se[0]:.4f}) KM={m[1]:.4f}({se[1]:.4f})")
                if eps == 0.01:
                    ok &= abs(clean[k][0] / K2 - 1) <= 0.05 and abs(clean[k][1] / KM - 1) <= 0.05
            ok &= refine <= 0.005
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
