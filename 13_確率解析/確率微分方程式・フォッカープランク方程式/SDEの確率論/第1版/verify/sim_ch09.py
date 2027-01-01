"""第9章の数値実験。以下の設定と合否の基準は、実行の前に決めた（実行後に変えない）。

実験1（コルモゴロフの例の共分散）
  dX = V dt, dV = dW, X_0 = V_0 = 0, t = 1。刻み数 n = 100 のオイラー法。
  比べる値: 離散の鎖の Var X, Cov(X,V), Var V（厳密な有限和）。連続の値は 1/3, 1/2, 1。
  離散の値と連続の値の差は離散化誤差として別に表示し、合否には使わない。
実験2（感度の推定）
  dX = -X dt + dW, x = 0, t = 1, n = 100 のオイラー法。d/dx E f(X_t^x) を推定する。
  f1(y) = 1{y > 0.5}: 重みの方法（BEL）、共通の雑音の中心差分 h = 0.2, 0.05, 0.01。
    独立な雑音の中心差分 h = 0.05 は参考（分散の比較だけ。合否の対象外）。
  f2(y) = y: 重みの方法と共通の雑音の中心差分。中心差分は各道で a^n に一致するはず（分散0）。
  比べる値: オイラー法の鎖について厳密に計算した値。
    BEL は a^n phi(0.5/s)/s、差分は {P(X^{x+h}>0.5) - P(X^{x-h}>0.5)}/(2h)。
    オイラー法の値と連続の値の差（離散化誤差）と、差分の偏りは別に表示する。
共通
  シード 20261209。SeedSequence で区画ごとに独立な流れを作る。
  標本数: 実験1は 200000、実験2は 1000000。
  合否（8個の比較: 実験1の3個、BEL の f1 と f2、差分の3個）:
    |推定値 - 厳密値| <= z * SE、z は両側確率 0.005/8 の点。かつ SE <= 0.02 |厳密値|。
  失敗条件: どれか1つでも満たさなければ非0で終了する。
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from math import erf, sqrt, pi, exp

import numpy as np
from scipy.stats import norm

SEED = 20261209
T, NSTEP, K = 1.0, 100, 0.5
DT = T / NSTEP
A = 1.0 - DT
N1, N2 = 200_000, 1_000_000
CHUNK = 25_000
HS = (0.2, 0.05, 0.01)
NCOMP = 8
Z = norm.isf(0.005 / NCOMP / 2)


def acc(x):
    """件数、和、2乗和。"""
    return np.array([x.size, x.sum(), np.square(x).sum()], dtype=float)


def chunk1(ss):
    rng = np.random.default_rng(ss)
    x = np.zeros(CHUNK)
    v = np.zeros(CHUNK)
    for _ in range(NSTEP):
        x += v * DT
        v += sqrt(DT) * rng.standard_normal(CHUNK)
    return np.array([acc(x * x), acc(x * v), acc(v * v)])


def chunk2(ss):
    rng = np.random.default_rng(ss)
    x = np.zeros(CHUNK)
    w = np.zeros(CHUNK)   # BEL の重み sum a^{k+1} dW_k / T
    y = np.zeros(CHUNK)   # 独立な雑音の鎖
    for k in range(NSTEP):
        dw = sqrt(DT) * rng.standard_normal(CHUNK)
        x = A * x + dw
        w += A ** (k + 1) * dw / T
        y = A * y + sqrt(DT) * rng.standard_normal(CHUNK)
    jn = A ** NSTEP
    f = (x > K).astype(float)
    out = [acc(f * w)]
    for h in HS:
        out.append(acc(((x + h * jn > K).astype(float) - (x - h * jn > K).astype(float)) / (2 * h)))
    h = 0.05
    out.append(acc(((x + h * jn > K).astype(float) - (y - h * jn > K).astype(float)) / (2 * h)))
    out.append(acc(x * w))
    out.append(acc(((x + h * jn) - (x - h * jn)) / (2 * h)))
    return np.array(out)


def stats(a):
    n, s, q = a
    m = s / n
    var = max(q / n - m * m, 0.0) * n / (n - 1)
    return m, sqrt(var / n), var


def Phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    ss1, ss2 = np.random.SeedSequence(SEED).spawn(2)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        r1 = sum(ex.map(chunk1, ss1.spawn(N1 // CHUNK)))
        r2 = sum(ex.map(chunk2, ss2.spawn(N2 // CHUNK)))
    ok = True

    def judge(name, a, exact):
        nonlocal ok
        m, se, var = stats(a)
        good = abs(m - exact) <= Z * se and se <= 0.02 * abs(exact)
        ok &= good
        print(f"{name}: est {m:.5f} SE {se:.5f} exact {exact:.5f} dev/SE {(m - exact) / se:+.2f} "
              f"var {var:.4f} {'PASS' if good else 'FAIL'}")

    print(f"z = {Z:.3f}")
    vv = NSTEP * DT
    cov = DT * DT * sum(k for k in range(NSTEP))
    vx = DT ** 3 * sum((NSTEP - 1 - j) ** 2 for j in range(NSTEP))
    for name, a, ex_, cont in zip(("VarX", "CovXV", "VarV"), r1, (vx, cov, vv), (1 / 3, 1 / 2, 1.0)):
        judge(name, a, ex_)
        print(f"   continuous {cont:.5f}, discretization error {ex_ - cont:+.5f}")

    jn = A ** NSTEP
    s = sqrt(DT * sum(A ** (2 * k) for k in range(NSTEP)))
    dens = lambda u, sd: exp(-u * u / (2 * sd * sd)) / (sqrt(2 * pi) * sd)
    exact_e = jn * dens(K, s)
    sc = sqrt((1 - exp(-2 * T)) / 2)
    cont = exp(-T) * dens(K, sc)
    print(f"continuous derivative {cont:.5f}, Euler {exact_e:.5f}, discretization error {exact_e - cont:+.5f}")
    judge("BEL f1", r2[0], exact_e)
    for i, h in enumerate(HS):
        fd = (Phi((h * jn - K) / s) - Phi((-h * jn - K) / s)) / (2 * h)
        judge(f"FD f1 h={h}", r2[1 + i], fd)
        print(f"   bias of difference {fd - exact_e:+.5f}")
    m, se, var = stats(r2[4])
    print(f"FD independent h=0.05 (reference): est {m:.5f} SE {se:.5f} var {var:.3f}")
    judge("BEL f2", r2[5], jn)
    m, se, var = stats(r2[6])
    print(f"FD common f2: est {m:.5f} var {var:.2e} a^n {jn:.5f}")
    assert abs(m - jn) < 1e-9 and var < 1e-12
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
