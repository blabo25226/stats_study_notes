"""第2章 数値実験：2事象を結ぶ時間的な世界線の固有時は、まっすぐな世界線以下か

【実行前に固定した仕様・合格基準・失敗条件】
- 単位は c = 1。P = (t, x) = (0, 0)、Q = (T, 0)、T = 1。まっすぐな世界線の固有時は T。
- シードは SeedSequence(20270101).spawn(3) の独立な3系統。
- 系統ごとに
    (a) 折れ線 10 000 本（20区間、区間の速度は一様乱数から平均を引き、|v| の最大が 0.999 を超えれば縮める）
    (b) 滑らかな摂動 250 個 x = eps * f。f は sin(k pi t), k=1..5 の乱数級数で max|f'| = 1。
        eps in {0.01, 0.02, 0.04, 0.08}。積分は中点則 2000 点。
- 合格基準
    C1: すべての世界線で tau <= T + 1e-12（不足分 T - tau >= -1e-12）。
    C2: (b) の不足分の平均の、log-log の傾きが系統ごとに [1.95, 2.05]。
    C3: 負の対照。ユークリッドの長さ int sqrt(1 + v^2) dt は、すべて T - 1e-12 以上。
- C4（査読の指摘で後から追加。C1 は不足分を 0 以上の値の和、C3 はユークリッドの長さを
    区間ごとの 1 以上の値に幅を掛けた和として直接計算するので、どちらも作り方から成り立つ。
    基準は C4 を実行する前に固定した）：折れ線の頂点を、折れ線ごとに一様乱数で選んだ |beta| < 0.9 の
    ブーストで移し、座標の差から tau' = sum sqrt(dt'^2 - dx'^2) を計算する。
    すべての線で tau' <= sqrt(T'^2 - X'^2) + 1e-9（T', X' は移した P から Q への差）かつ |tau' - tau| <= 1e-9。
    乱数は (a)(b) の後に引くので、C1〜C3 の数値は変わらない。
- 失敗条件：|v| >= 1 の世界線が混ざる（根号が定義できない）、固有時の式の符号を誤って
  sqrt(1 + v^2) を使う（C1 が破れる）、摂動の大きさを max|f'| でそろえない（傾きは変わらないが上界の保証がない）。
NumPy のみを使う。
"""
import sys

import numpy as np

T = 1.0
EPS = np.array([0.01, 0.02, 0.04, 0.08])
N_POLY, N_SEG = 10_000, 20
N_SMOOTH, N_QUAD = 250, 2000


def run(seq):
    rng = np.random.default_rng(seq)
    # (a) 折れ線
    v = rng.uniform(-1, 1, size=(N_POLY, N_SEG))
    v -= v.mean(axis=1, keepdims=True)
    m = np.abs(v).max(axis=1, keepdims=True)
    v *= np.minimum(1.0, 0.999 / m)
    assert np.abs(v).max() < 1 and np.abs(v.sum(axis=1)).max() * T / N_SEG < 1e-12
    dt = T / N_SEG
    deficit_poly = (1 - np.sqrt(1 - v**2)).sum(axis=1) * dt
    euclid_poly = np.sqrt(1 + v**2).sum(axis=1) * dt
    # (b) 滑らかな摂動
    t = (np.arange(N_QUAD) + 0.5) * T / N_QUAD
    k = np.arange(1, 6)
    basis = (k * np.pi / T)[:, None] * np.cos(np.outer(k, np.pi * t / T))
    fp = rng.normal(size=(N_SMOOTH, 5)) @ basis
    fp /= np.abs(fp).max(axis=1, keepdims=True)
    h = T / N_QUAD
    w = EPS[:, None, None] * fp[None, :, :]
    deficit_s = (1 - np.sqrt(1 - w**2)).sum(axis=2) * h
    euclid_s = np.sqrt(1 + w**2).sum(axis=2) * h
    slope = np.polyfit(np.log(EPS), np.log(deficit_s.mean(axis=1)), 1)[0]
    violations = int((deficit_poly < -1e-12).sum() + (deficit_s < -1e-12).sum())
    euclid_bad = int((euclid_poly < T - 1e-12).sum() + (euclid_s < T - 1e-12).sum())
    count = deficit_poly.size + deficit_s.size
    # (C4) ブーストした座標で固有時を計算し直す
    beta = rng.uniform(-0.9, 0.9, size=(N_POLY, 1))
    gamma = 1 / np.sqrt(1 - beta**2)
    x = np.concatenate([np.zeros((N_POLY, 1)), np.cumsum(v * dt, axis=1)], axis=1)
    tt = np.linspace(0.0, T, N_SEG + 1)[None, :]
    tb = gamma * (tt - beta * x)
    xb = gamma * (x - beta * tt)
    tau_b = np.sqrt(np.diff(tb, axis=1) ** 2 - np.diff(xb, axis=1) ** 2).sum(axis=1)
    bound = np.sqrt((tb[:, -1] - tb[:, 0]) ** 2 - (xb[:, -1] - xb[:, 0]) ** 2)
    tau = T - deficit_poly
    c4_bad = int(((tau_b > bound + 1e-9) | ~(np.abs(tau_b - tau) <= 1e-9)).sum())
    return count, violations, slope, euclid_bad, c4_bad


def main():
    print("numpy", np.__version__)
    total = bad = ebad = bbad = 0
    ok = True
    for i, seq in enumerate(np.random.SeedSequence(20270101).spawn(3)):
        count, viol, slope, eb, c4 = run(seq)
        print(f"stream {i}: lines={count} violations={viol} slope={slope:.4f} euclid_below_T={eb} boosted_bad={c4}")
        total += count
        bad += viol
        ebad += eb
        bbad += c4
        ok &= viol == 0 and 1.95 <= slope <= 2.05 and eb == 0 and c4 == 0
    print(f"total lines={total} violations={bad} euclid_below_T={ebad} boosted_bad={bbad} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
