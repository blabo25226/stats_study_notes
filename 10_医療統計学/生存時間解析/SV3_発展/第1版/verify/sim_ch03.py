"""SV3 第3章の数値実験。理論値・基準・失敗の条件・シードは、実行の前にここに書いて固定した。

設定  セミマルコフ：状態0から λ01=0.4, λ02=0.1。病気後の死亡率は d<1 で 0.1、d>=1 で 0.8。
      マルコフ対照：同じ λ01, λ02、病気後の死亡率は定数 0.3。
      打ち切りなし。n=2000、反復はシードごとに R=40。評価は P11(1,3)。
      シードは 20261231, 20261232, 20261233。
理論  セミマルコフの真値 P11(1,3)=0.2857（数値積分）。AJ の極限は部分条件つき率の積で約 0.431。
      マルコフの真値は exp(-0.6)=0.5488。
基準  (S1) セミマルコフで、ランドマーク型の平均と 0.2857 の差が 3 MCSE 以内（3シードそれぞれ）。
      (S2) セミマルコフで、AJ の平均は真値より 0.08 以上大きい（偏りの向き）。
      (S3) マルコフで、AJ とランドマークの平均がともに exp(-0.6) と 3 MCSE 以内。
      (S4) 各平均の MCSE が 0.02 以下。
失敗  どれか1つでも外れたら非0で終わる。
"""
import math
import sys

import numpy as np

SEEDS = (20261231, 20261232, 20261233)
N, R = 2000, 40
TRUE_SEMI = 0.2857
TRUE_MARK = math.exp(-0.6)
A, B = 0.4, 0.1


def draw(rng, n, r, markov):
    u0 = rng.exponential(1.0 / (A + B), (r, n))
    ill = rng.random((r, n)) < (A / (A + B))
    if markov:
        dth = rng.exponential(1.0 / 0.3, (r, n))
    else:
        e1 = rng.exponential(1.0 / 0.1, (r, n))
        e2 = rng.exponential(1.0 / 0.8, (r, n))
        dth = np.where(e1 < 1.0, e1, 1.0 + e2)
    t_ill = np.where(ill, u0, np.inf)
    t_d0 = np.where(~ill, u0, np.inf)
    t_d1 = np.where(ill, t_ill + dth, np.inf)
    return t_ill, t_d0, t_d1


def estimators(t_ill, t_d0, t_d1):
    r, n = t_ill.shape
    in1_1 = (t_ill <= 1.0) & (t_d1 > 1.0)
    in1_3 = (t_ill <= 3.0) & (t_d1 > 3.0)
    # ランドマーク：時刻1に状態1の人の、時刻3での残存割合
    lm = np.empty(r)
    for k in range(r):
        m = in1_1[k]
        lm[k] = np.mean(in1_3[k, m]) if np.any(m) else np.nan
    # AJ：病気からの死亡について prod (1 - 1/Y)。連続なので同時刻はない
    aj = np.empty(r)
    for k in range(r):
        deaths = t_d1[k, np.isfinite(t_d1[k]) & (t_d1[k] > 1.0) & (t_d1[k] <= 3.0)]
        deaths.sort()
        p = 1.0
        for t in deaths:
            y = np.sum((t_ill[k] < t) & (t_d1[k] >= t))
            if y > 0:
                p *= 1.0 - 1.0 / y
        aj[k] = p
    return aj, lm


def mcse(x):
    return float(np.std(x, ddof=1) / math.sqrt(len(x)))


def main():
    print("numpy", np.__version__)
    fail = 0
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        aj, lm = estimators(*draw(rng, N, R, False))
        maj, mlm = float(np.mean(aj)), float(np.mean(lm))
        saj, slm = mcse(aj), mcse(lm)
        print(f"semi seed={seed} AJ={maj:.4f} MCSE={saj:.4f} LM={mlm:.4f} MCSE={slm:.4f}")
        if abs(mlm - TRUE_SEMI) > 3 * slm:
            print("  fail S1")
            fail += 1
        if maj - TRUE_SEMI < 0.08:
            print("  fail S2")
            fail += 1
        if saj > 0.02 or slm > 0.02:
            print("  fail S4 semi")
            fail += 1
        rng2 = np.random.default_rng(seed + 100)
        ajm, lmm = estimators(*draw(rng2, N, R, True))
        majm, mlmm = float(np.mean(ajm)), float(np.mean(lmm))
        print(f"mark seed={seed} AJ={majm:.4f} LM={mlmm:.4f} true={TRUE_MARK:.4f}")
        if abs(majm - TRUE_MARK) > 3 * mcse(ajm):
            print("  fail S3 AJ")
            fail += 1
        if abs(mlmm - TRUE_MARK) > 3 * mcse(lmm):
            print("  fail S3 LM")
            fail += 1
        if mcse(ajm) > 0.02 or mcse(lmm) > 0.02:
            print("  fail S4 mark")
            fail += 1
    if fail:
        print("FAIL", fail)
        sys.exit(1)
    print("sim_ch03: ok")


if __name__ == "__main__":
    main()
