"""第8章の数値実験：二重井戸と2状態模型の、駆動の周波数でのスペクトルの線と背景。

以下は実行の前に書いて固定した（結果を見て変えない）。

目的
  無次元の二重井戸 dX = (X - X^3 + A0 cos(Om t)) dt + sqrt(2D) dW と、
  2状態模型（x = ±1、率 k exp(±eps cos(Om t))、k はクラマースの式、eps = A0/D）で、
  線の振幅 A、背景（両側のスペクトル S_N(Om)）、信号対雑音比 R = A^2/(4 S_N) を測る。
比べる理論値
  二重井戸: フォッカープランク作用素を格子で離散化して解いた線形応答と、同じ作用素から出した
            有限の記録長 T の背景（check_ch08.py の fp_reference。クラマースの式を使わない）。
  2状態:    周期解の常微分方程式を解いた振幅と、定理の背景（有限の T の補正つき）。
母数
  Om = 0.1、A0 = 0.02、D = 0.08, 0.10, 0.125, 0.18, 0.25, 0.40（6つ）。
  慣らし 4 周期、測定 16 周期。刻みは周期の 1/1256（二重井戸、ホイン法）、1/628（2状態、
  区間の中点の率を固定した厳密な遷移確率）。経路はシードごとに 8000 本。
  シード 20261226, 20261227, 20261228（SeedSequence で条件ごとに独立な流れを作る）。
合格の基準（3シードをまとめた 24000 本で、D と観測量ごとに）
  振幅: |A_sim - A_ref| <= 3.5 SE かつ SE <= 0.05 A_ref。
  背景: |S_sim - S_ref| <= 3.5 SE + 0.02 S_ref（0.02 は刻みと打ち切りの偏りの許容）。
  観測量は、二重井戸の X、二重井戸の sign(X)、2状態の x。
失敗の条件
  上のどれか1つでも外れたら非0で終わる。
失敗する範囲の観察（合否に入れない）
  同じ比較をクラマースの率の2状態模型と二重井戸の sign(X) の間で行うと、D が大きいほど
  ずれることが予想される（障壁が低く、クラマースの式が使えない）。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy

from check_ch08 import fp_reference, two_state_reference

OM, A0 = 0.1, 0.02
DS = [0.08, 0.10, 0.125, 0.18, 0.25, 0.40]
SEEDS = [20261226, 20261227, 20261228]
M, NB, NM = 8000, 4, 16
PERIOD = 2 * np.pi / OM


def double_well(args):
    D, ss = args
    rng = np.random.default_rng(ss)
    n = 1256
    dt = PERIOD / n
    x = np.where(rng.random(M) < 0.5, 1.0, -1.0)
    cx = np.zeros(M, complex)
    cs = np.zeros(M, complex)
    s = np.sqrt(2 * D * dt)
    cosv = np.cos(OM * dt * np.arange(n + 1))
    for i in range(n * (NB + NM)):
        j = i % n
        if i >= n * NB:
            ph = np.exp(1j * OM * dt * j)
            cx += x * ph
            cs += np.sign(x) * ph
        dw = s * rng.standard_normal(M)
        f0 = x - x * x * x + A0 * cosv[j]
        xp = x + f0 * dt + dw
        x = x + 0.5 * dt * (f0 + xp - xp * xp * xp + A0 * cosv[j + 1]) + dw
    norm = 2.0 / (n * NM)
    return cx * norm, cs * norm


def two_state(args):
    D, ss = args
    rng = np.random.default_rng(ss)
    n = 628
    dt = PERIOD / n
    k = np.exp(-1 / (4 * D)) / (np.sqrt(2) * np.pi)
    eps = A0 / D
    x = np.where(rng.random(M) < 0.5, 1.0, -1.0)
    c = np.zeros(M, complex)
    u = eps * np.cos(OM * dt * (np.arange(n) + 0.5))
    up, down = k * np.exp(u), k * np.exp(-u)
    for i in range(n * (NB + NM)):
        j = i % n
        if i >= n * NB:
            c += x * np.exp(1j * OM * dt * j)
        tot = up[j] + down[j]
        move = -np.expm1(-tot * dt)
        rate_out = np.where(x > 0, down[j], up[j])
        x = np.where(rng.random(M) < move * rate_out / tot, -x, x)
    return c * 2.0 / (n * NM)


def summarize(c):
    T = NM * PERIOD
    m = c.mean()
    A = abs(m)
    proj = (c * np.conj(m) / A).real
    se_A = proj.std(ddof=1) / np.sqrt(c.size)
    q = np.abs(c - m) ** 2
    S = T * q.mean() / 4
    se_S = T * q.std(ddof=1) / 4 / np.sqrt(c.size)
    return A, se_A, S, se_S


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    children = np.random.SeedSequence
    jobs_dw, jobs_ts = [], []
    for seed in SEEDS:
        sub = children(seed).spawn(2 * len(DS))
        for i, D in enumerate(DS):
            jobs_dw.append((D, sub[2 * i]))
            jobs_ts.append((D, sub[2 * i + 1]))
    with ProcessPoolExecutor() as ex:
        res_dw = list(ex.map(double_well, jobs_dw))
        res_ts = list(ex.map(two_state, jobs_ts))
    T = NM * PERIOD
    fail = 0
    rows = []
    for i, D in enumerate(DS):
        cx = np.concatenate([res_dw[s * len(DS) + i][0] for s in range(3)])
        cs = np.concatenate([res_dw[s * len(DS) + i][1] for s in range(3)])
        ct = np.concatenate([res_ts[s * len(DS) + i] for s in range(3)])
        fp = fp_reference(D, OM, T)
        ts = two_state_reference(D, OM, A0, T)
        for name, c, Aref, Sref in [("X", cx, A0 * fp["chi_x"], fp["S_x_T"]),
                                    ("sign", cs, A0 * fp["chi_s"], fp["S_s_T"]),
                                    ("2state", ct, ts["A"], ts["S_T"])]:
            A, se_A, S, se_S = summarize(c)
            ok = (abs(A - Aref) <= 3.5 * se_A and se_A <= 0.05 * Aref
                  and abs(S - Sref) <= 3.5 * se_S + 0.02 * Sref)
            fail += not ok
            R = A * A / (4 * S)
            rows.append((D, name, A, se_A, Aref, S, se_S, Sref, R))
            print(f"D={D:5.3f} {name:6s} A={A:.5f}({se_A:.5f}) ref={Aref:.5f} z={(A-Aref)/se_A:+.1f} "
                  f"S={S:.3f}({se_S:.3f}) ref={Sref:.3f} d={S/Sref-1:+.3f} R={R:.3e} "
                  f"{'ok' if ok else 'NG'}")
    print("failures:", fail)
    return rows, fail


if __name__ == "__main__":
    _, fail = main()
    sys.exit(1 if fail else 0)
