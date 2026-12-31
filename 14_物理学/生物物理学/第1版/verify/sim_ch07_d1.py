"""第7章の演習D1の数値：通り道が有限個のHH模型で、しきい値の近くの発火の確率を調べる。

模型  Na の通り道 N 本（ゲート m3個とh1個）、K の通り道 0.3N 本（ゲート n4個）。
      どのゲートも独立な2状態のマルコフ連鎖（速さはそのときの V の式）。
      伝導度は「最大値 x 全部開いている通り道の割合」、漏れは決定的。
      静止の V で各ゲートを定常分布から抽選し、V を dV だけ上げる。
実行前に固定した内容
  時間の刻み 0.01 ms（刻みの中の移りは行列指数の確率で抽選、V は指数積分）、10 ms まで。
  「発火」は V が 0 mV を超えること。反復 2000、シード 21（N と dV ごとに分ける）。
  N = 1000, 4000, 16000, 64000、dV = 3.0 から 10.0 mV まで 0.25 mV 刻み。
  幅 w_N は発火の割合が 0.1 と 0.9 になる dV の差（隣の2点の直線補間）。
  刻みの確認として N=4000 を 0.005 ms でも計算する。合否の判定はしない（探索）。
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import comb

G = (120.0, 36.0, 0.3)
E = (50.0, -77.0, -54.387)
R = 2000
DVS = np.arange(3.0, 10.001, 0.25)


def rates(V):
    f = lambda u: np.where(np.abs(u) < 1e-9, 1.0, u / -np.expm1(-np.where(np.abs(u) < 1e-9, 1.0, u)))
    return (f((V + 40) / 10), 4 * np.exp(-(V + 65) / 18), 0.07 * np.exp(-(V + 65) / 20),
            1 / (1 + np.exp(-(V + 35) / 10)), 0.1 * f((V + 55) / 10), 0.125 * np.exp(-(V + 65) / 80))


def steady(V):
    am, bm, ah, bh, an, bn = rates(V)
    return am / (am + bm), ah / (ah + bh), an / (an + bn)


VR = brentq(lambda V: G[0] * steady(V)[0]**3 * steady(V)[1] * (V - E[0])
            + G[1] * steady(V)[2]**4 * (V - E[1]) + G[2] * (V - E[2]), -80, -50)


def transition(k, a, b, dt):
    """同じ速さの独立なゲート k 個の、開いている数の推移確率。形は (R, k+1, k+1)。"""
    e = np.exp(-(a + b) * dt)
    p11 = (a + b * e) / (a + b)  # 開 -> 開
    p01 = a * (1 - e) / (a + b)  # 閉 -> 開
    T = np.zeros((len(a), k + 1, k + 1))
    for i in range(k + 1):
        for s in range(i + 1):
            x = comb(i, s) * p11**s * (1 - p11)**(i - s)
            for u in range(k - i + 1):
                T[:, i, s + u] += x * comb(k - i, u) * p01**u * (1 - p01)**(k - i - u)
    return T


def fire_fraction(N, dv, rng, dt=0.01, T_end=10.0):
    NK = int(round(0.3 * N))
    m0, h0, n0 = steady(VR)
    bin_ = lambda k, p: np.array([comb(k, i) * p**i * (1 - p)**(k - i) for i in range(k + 1)])
    na = rng.multinomial(N, np.outer(bin_(3, m0), bin_(1, h0)).ravel(), size=R)  # (R, 8)
    ka = rng.multinomial(NK, bin_(4, n0), size=R)  # (R, 5)
    V = np.full(R, VR + dv)
    fired = V > 0
    for _ in range(int(round(T_end / dt))):
        am, bm, ah, bh, an, bn = rates(V)
        Tm, Th, Tn = transition(3, am, bm, dt), transition(1, ah, bh, dt), transition(4, an, bn, dt)
        P = (Tm[:, :, None, :, None] * Th[:, None, :, None, :]).reshape(R, 8, 8)
        na = rng.multinomial(na, P / P.sum(axis=2, keepdims=True)).sum(axis=1)
        ka = rng.multinomial(ka, Tn / Tn.sum(axis=2, keepdims=True)).sum(axis=1)
        gna = G[0] * na[:, 7] / N
        gk = G[1] * ka[:, 4] / NK
        g = gna + gk + G[2]
        Vinf = (gna * E[0] + gk * E[1] + G[2] * E[2]) / g
        V = Vinf + (V - Vinf) * np.exp(-g * dt)
        fired |= V > 0
    return fired.mean()


def crossing(dvs, ps, level):
    j = int(np.argmax(ps >= level))
    assert j > 0
    return dvs[j - 1] + (level - ps[j - 1]) / (ps[j] - ps[j - 1]) * (dvs[j] - dvs[j - 1])


def curve(N, dt=0.01):
    """割合が 0.02 未満から 0.98 超までの範囲だけを計算する。"""
    seeds = np.random.SeedSequence([21, N]).spawn(len(DVS))
    mid = int(np.argmin(np.abs(DVS - 6.5)))
    ps = {}
    for step in (-1, 1):
        j = mid
        while 0 <= j < len(DVS):
            if j not in ps:
                ps[j] = fire_fraction(N, DVS[j], np.random.default_rng(seeds[j]), dt)
            if (step < 0 and ps[j] < 0.02) or (step > 0 and ps[j] > 0.98):
                break
            j += step
    keys = sorted(ps)
    return DVS[keys], np.array([ps[j] for j in keys])


if __name__ == "__main__":
    import sys
    for N, dt in [(int(sys.argv[1]), float(sys.argv[2]))] if len(sys.argv) > 2 else \
            [(1000, 0.01), (4000, 0.01), (16000, 0.01), (64000, 0.01), (4000, 0.005)]:
        dvs, ps = curve(N, dt)
        print(f"N={N} dt={dt}: " + " ".join(f"{d:.2f}:{p:.3f}" for d, p in zip(dvs, ps)), flush=True)
        if ps[0] < 0.1:
            lo, mid, hi = (crossing(dvs, ps, q) for q in (0.1, 0.5, 0.9))
            print(f"  dV10={lo:.3f} dV50={mid:.3f} dV90={hi:.3f} width={hi - lo:.3f}", flush=True)
        else:
            print(f"  fraction at smallest dV is {ps[0]:.3f} (>=0.1)", flush=True)
