"""第5章の数値実験（測度の取り替えの重み）。

実行前に固定した設定と合否の基準（2026-12-25 に記入。結果を見てから変えない）:
  乱数は numpy の default_rng。SeedSequence(20260505) を spawn して実験に順に配る。
  E1  p = P(W_1 > 4) を、そのままの標本と、ドリフト theta=4 を加えた重点サンプリングで推定する。
      反復数 N = 1,000,000。離散化はない（W_1 を直接発生させる）。
      合格: |重点サンプリングの推定値 - p| <= 4 x 理論の標準誤差、
            かつ 標本の相対標準偏差が理論値の 10% 以内。そのままの標本は参考値。
  E2  dX = -X dt + dW, X_0=0, T=1。ブラウン運動の道に離散の重み Z^h を掛ける。
      刻み h = 1/4, 1/16, 1/64、反復数 N = 400,000。
      離散化の誤差 = Var_h - Var（Var_h は丸山近似の分散。どちらも式で計算）。
      統計誤差 = 推定値 - Var_h。
      合格: 各 h で |mean(Z^h) - 1| <= 4 SE、かつ |mean(Z^h W_T^2) - Var_h| <= 4 SE。
  E3  3次元ブラウン運動で E[r/|x+B_T|], r=1, T=1。反復数 N = 1,000,000。離散化はない。
      理論値 2 Phi(r/sqrt(T)) - 1。
      合格: |平均 - 理論値| <= 4 SE。

E4 の設定と基準（2026-12-26 に追加し、実行前に記入。E1-E3 は変えていない）:
  E4  dX = -kappa X dt + dW, kappa=1, X_0=0 の最尤推定量。正確な遷移で h=0.01, T=50、反復 20,000 本。
      積分は左端の和: N_h = -sum X_i (X_{i+1}-X_i), I_h = sum X_i^2 h, 推定値 N_h/I_h。
      厳密な期待値の検査: |mean(I_h) - E I_h| <= 4 SE、|mean(N_h) - E N_h| <= 4 SE。
      漸近近似の検査: |推定値の平均 - (kappa + 2/T)| <= 0.02、
                      推定値の標準偏差 / sqrt(2 kappa/T) が 0.85 以上 1.15 以下。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def phibar(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def e1(seed, n=1_000_000, c=4.0, theta=4.0):
    rng = np.random.default_rng(seed)
    p = phibar(c)
    w = rng.standard_normal(n)
    crude = float(np.mean(w > c))
    y = w + theta
    val = (y > c) * np.exp(-theta * y + theta**2 / 2)
    est = float(val.mean())
    second = math.exp(theta**2) * phibar(c + theta)
    se = math.sqrt((second - p * p) / n)
    rel_th = math.sqrt(second - p * p) / p
    rel_emp = float(val.std(ddof=1)) / p
    ok = abs(est - p) <= 4 * se and abs(rel_emp / rel_th - 1) <= 0.10
    lines = [
        f"E1 p={p:.6e} crude={crude:.3e} IS={est:.6e} SE(theory)={se:.2e}",
        f"E1 relSD theory={rel_th:.4f} sample={rel_emp:.4f} crude theory={math.sqrt((1-p)/p):.1f}",
    ]
    return ok, lines


def e2(seed, n=400_000):
    rng = np.random.default_rng(seed)
    exact = (1 - math.exp(-2.0)) / 2
    ok = True
    lines = []
    for steps in (4, 16, 64):
        h = 1.0 / steps
        w = np.zeros(n)
        logz = np.zeros(n)
        for _ in range(steps):
            dw = math.sqrt(h) * rng.standard_normal(n)
            logz += -w * dw - 0.5 * w * w * h
            w += dw
        z = np.exp(logz)
        varh = h * sum((1 - h) ** (2 * k) for k in range(steps))
        for name, v, target in (("Z", z, 1.0), ("ZW2", z * w * w, varh)):
            m = float(v.mean())
            se = float(v.std(ddof=1)) / math.sqrt(n)
            good = abs(m - target) <= 4 * se
            ok &= good
            lines.append(f"E2 h=1/{steps} {name}: mean={m:.5f} target={target:.5f} SE={se:.5f} ok={good}")
        lines.append(f"E2 h=1/{steps} Var_h={varh:.5f} exact={exact:.5f} disc.err={varh-exact:+.5f}")
    return ok, lines


def e3(seed, n=1_000_000):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((n, 3))
    b[:, 0] += 1.0
    v = 1.0 / np.sqrt((b * b).sum(axis=1))
    m = float(v.mean())
    se = float(v.std(ddof=1)) / math.sqrt(n)
    exact = 1 - 2 * phibar(1.0)
    return abs(m - exact) <= 4 * se, [f"E3 mean={m:.5f} exact={exact:.5f} SE={se:.5f}"]


def e4(seed, m=20_000, kappa=1.0, T=50.0, h=0.01):
    rng = np.random.default_rng(seed)
    steps = round(T / h)
    a = math.exp(-kappa * h)
    sd = math.sqrt((1 - a * a) / (2 * kappa))
    x = np.zeros(m)
    num = np.zeros(m)
    den = np.zeros(m)
    for _ in range(steps):
        new = a * x + sd * rng.standard_normal(m)
        num -= x * (new - x)
        den += x * x * h
        x = new
    v = (1 - np.exp(-2 * kappa * h * np.arange(steps))) / (2 * kappa)
    ok = True
    lines = []
    for name, arr, target in (("I", den, h * float(v.sum())), ("N", num, (1 - a) * float(v.sum()))):
        mean = float(arr.mean())
        se = float(arr.std(ddof=1)) / math.sqrt(m)
        good = abs(mean - target) <= 4 * se
        ok &= good
        lines.append(f"E4 {name}: mean={mean:.4f} target={target:.4f} SE={se:.4f} ok={good}")
    est = num / den
    mean = float(est.mean())
    std = float(est.std(ddof=1))
    ratio = std / math.sqrt(2 * kappa / T)
    good = abs(mean - (kappa + 2 / T)) <= 0.02 and 0.85 <= ratio <= 1.15
    ok &= good
    lines.append(f"E4 est: mean={mean:.4f} SE={std/math.sqrt(m):.4f} sd={std:.4f} "
                 f"asym.sd={math.sqrt(2*kappa/T):.4f} ratio={ratio:.3f} ok={good}")
    return ok, lines


if __name__ == "__main__":
    seeds = np.random.SeedSequence(20260505).spawn(4)
    with ProcessPoolExecutor(4) as ex:
        futs = [ex.submit(f, s) for f, s in zip((e1, e2, e3, e4), seeds)]
        res = [f.result() for f in futs]
    for ok, lines in res:
        print("\n".join(lines))
        print("PASS" if ok else "FAIL")
    sys.exit(0 if all(ok for ok, _ in res) else 1)
