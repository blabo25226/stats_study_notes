"""SV3 第2章の数値実験：原因別コックスとファイン・グレイの係数の食い違い。

実行の前に固定した設定と合否の基準（結果を見てから変えない）
  2群（z=0,1、確率1/2）。原因別ハザードは定数で
      z=0: (lambda1, lambda2) = (0.1, 0.1)、z=1: (0.12, 0.4)。
  真の原因別の回帰係数は beta1 = log 1.2、beta2 = log 4。ファイン・グレイの比例性は成り立たない。
  打ち切りは2通り（どちらも群によらず、(T,J) と独立）
      A: C = 8（全員が8で打ち切り）   B: C = min(U, 8)、U は (0,10) の一様分布
  ファイン・グレイの理論値は、母集団のスコアの根 psi*（打ち切りの分布 G に依る）。数値積分で求める。
  n = 1000、反復 R = 2000、シード 20261231。
  合格の基準（1つでも外れれば失敗、終了コード1）
      C1: 原因1、原因2の原因別コックスの係数の平均と真値の差が 3 MCSE 以内（A、B とも）
      C2: ファイン・グレイの係数の平均と psi* の差が 3 MCSE 以内（A、B とも）
      C3: 原因1で、原因別の係数の平均は正、ファイン・グレイの係数の平均は負（ともに 3 MCSE を超える）
      C4: 打ち切り A と B で、ファイン・グレイの係数の平均の差が 3 MCSE を超える
  重み：Ghat は打ち切り時刻のカプラン・マイヤー推定量。w(t) = Ghat(t-)/Ghat(T-)。
"""
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

SEED = 20261231
N, R, TAU = 1000, 2000, 8.0
HAZ = [(0.1, 0.1), (0.12, 0.4)]
G = {"A": lambda t: 1.0, "B": lambda t: 1 - t / 10}


def psi_star(Gf):
    def F1(t, a, b):
        return a / (a + b) * (1 - np.exp(-(a + b) * t))

    def f1(t, a, b):
        return a * np.exp(-(a + b) * t)

    def U(p):
        e = np.exp(p)

        def h(t):
            Y0, Y1 = 1 - F1(t, *HAZ[0]), 1 - F1(t, *HAZ[1])
            tot = 0.5 * (f1(t, *HAZ[0]) + f1(t, *HAZ[1]))
            return Gf(t) * (0.5 * f1(t, *HAZ[1]) - Y1 * e / (Y0 + Y1 * e) * tot)

        return quad(h, 0, TAU, epsabs=1e-12)[0]

    return brentq(U, -3, 3)


def solve(z, r0, r1):
    """二値共変量の1次元の部分尤度。z はイベントの人の群、r0, r1 はその時点の群ごとのリスクの重みの和。"""
    b = 0.0
    for _ in range(30):
        e = np.exp(b)
        p = r1 * e / (r0 + r1 * e)
        step = (z - p).sum() / (p * (1 - p)).sum()
        b += step
        if abs(step) < 1e-10:
            return b
    raise RuntimeError("Newton did not converge")


def one(rng, scen):
    z = rng.integers(0, 2, N)
    l1 = np.where(z == 1, HAZ[1][0], HAZ[0][0])
    l2 = np.where(z == 1, HAZ[1][1], HAZ[0][1])
    T = rng.exponential(1.0, N) / (l1 + l2)
    J = np.where(rng.random(N) < l1 / (l1 + l2), 1, 2)
    C = np.full(N, TAU) if scen == "A" else np.minimum(rng.uniform(0, 10, N), TAU)
    X = np.minimum(T, C)
    eta = np.where(T <= C, J, 0)
    o = np.argsort(X, kind="stable")
    z, eta = z[o], eta[o]
    ind = np.arange(N)
    Y = N - ind                                   # 時刻の直前の人数（時刻は確率1で異なる。8 の同時刻は打ち切りだけ）
    Y1 = np.cumsum(z[::-1])[::-1]
    Y0 = Y - Y1
    fac = np.where(eta == 0, 1 - 1 / Y, 1.0)
    Gm = np.concatenate(([1.0], np.cumprod(fac)[:-1]))   # Ghat(t-)
    ev1, ev2 = eta == 1, eta == 2
    b1 = solve(z[ev1], Y0[ev1], Y1[ev1])
    b2 = solve(z[ev2], Y0[ev2], Y1[ev2])
    inv = np.where(ev2, 1 / np.where(Gm > 0, Gm, 1.0), 0.0)
    prev0 = np.concatenate(([0.0], np.cumsum(inv * (z == 0))[:-1]))
    prev1 = np.concatenate(([0.0], np.cumsum(inv * (z == 1))[:-1]))
    psi = solve(z[ev1], (Y0 + Gm * prev0)[ev1], (Y1 + Gm * prev1)[ev1])
    return b1, b2, psi


def main():
    ok = True
    means = {}
    seqs = dict(zip("AB", np.random.SeedSequence(SEED).spawn(2)))
    truth = (np.log(1.2), np.log(4.0))
    for scen in "AB":
        rngs = [np.random.default_rng(s) for s in seqs[scen].spawn(R)]
        res = np.array([one(g, scen) for g in rngs])
        m = res.mean(axis=0)
        se = res.std(axis=0, ddof=1) / np.sqrt(R)
        ps = psi_star(G[scen])
        means[scen] = (m[2], se[2])
        print(f"{scen}: beta1 {m[0]:.4f} ({se[0]:.4f}) true {truth[0]:.4f} | beta2 {m[1]:.4f} ({se[1]:.4f}) "
              f"true {truth[1]:.4f} | psi {m[2]:.4f} ({se[2]:.4f}) psi* {ps:.4f} exp {np.exp(ps):.4f}")
        k1 = abs(m[0] - truth[0]) <= 3 * se[0] and abs(m[1] - truth[1]) <= 3 * se[1]
        k2 = abs(m[2] - ps) <= 3 * se[2]
        k3 = m[0] > 3 * se[0] and m[2] < -3 * se[2]
        print(f"   C1 {k1} C2 {k2} C3 {k3}")
        ok = ok and k1 and k2 and k3
    d = means["A"][0] - means["B"][0]
    sd = np.hypot(means["A"][1], means["B"][1])
    k4 = abs(d) > 3 * sd
    print(f"psi(A)-psi(B) {d:.4f} ({sd:.4f}) C4 {k4}")
    ok = ok and k4
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
