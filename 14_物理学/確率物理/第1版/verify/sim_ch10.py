"""PH7 第10章の数値実験: 誤りのある測定とフィードバックのある2状態の系。

この冒頭の目的・理論値・合格の基準・失敗条件は、実行する前に書いて固定した。

模型（beta=1、時間の単位 1/nu）: 状態 x∈{0,1}。時刻0の前は2状態のエネルギーが等しく平衡（確率1/2ずつ）。
時刻0に x を測り、誤りの確率 eps で逆の結果 m を得る。直後に m でない状態のエネルギーを D へ急に上げ、
時間 tf で直線的に 0 へ戻す。跳びは、率1のポアソン時計が鳴るたびに、そのときのエネルギーの平衡分布から
状態を引き直す（これで x→x' の率が pi_x'(t) になり、詳細釣り合いが成り立つ。離散化の誤差はない）。
主の設定: eps=0.1, D=log 9, tf=2。測定誤りのない設定: eps=0, D=2, tf=2。

比べる量と理論値（常微分方程式を解く。本文の定理）
  ER     : E[exp(-W - I)]（主の設定）         理論 1
  EexpW  : E[exp(-W)]（主の設定。I を落とす）  理論 G（1でない）
  EW     : E[W]（主の設定）                    理論 ODE
  ER0    : E[exp(-W - I)]（eps=0）             理論 1 - chi
シード: 20261227, 20261228, 20261229（独立な3組）。各組の標本数 N=200000。
合格の基準: 4量×3組の12個すべてで、|推定値-理論値| <= 3.53*SE（両側確率 0.005/12）かつ SE <= 0.02*|理論値|。
失敗条件（不合格とする）: 上のどれかが破れる。または、EexpW が 1 と 3SE 以内で区別できない
（I を落とすと等式が壊れることを示せない）。
"""
import sys
import numpy as np
from scipy.integrate import solve_ivp

SEEDS = (20261227, 20261228, 20261229)
N = 200_000
TF = 2.0
MAIN = (0.1, float(np.log(9.0)))
NOERR = (0.0, 2.0)
Z = 3.53


def _solve(D, q0, reverse=False):
    """q=P(x≠m)。順は Delta(t)=D(1-t/TF)、逆は Delta=D s/TF。仕事の平均の傾きも積分。"""
    def f(t, y):
        Delta = D * t / TF if reverse else D * (1 - t / TF)
        dD = D / TF if reverse else -D / TF
        return [1 / (1 + np.exp(Delta)) - y[0], dD * y[0]]
    sol = solve_ivp(f, (0, TF), [q0, 0.0], rtol=1e-12, atol=1e-14)
    return sol.y[0, -1], sol.y[1, -1]


def theory():
    eps, D = MAIN
    _, wramp = _solve(D, eps)
    qR, _ = _solve(D, 0.5, reverse=True)
    G = 2 * ((1 - qR) * (1 - eps) + qR * eps)
    q0R, _ = _solve(NOERR[1], 0.5, reverse=True)
    return {"ER": 1.0, "EexpW": float(G), "EW": float(D * eps + wramp), "ER0": float(1 - q0R)}


def simulate(rng, eps, D, n=N):
    x = rng.integers(0, 2, n)
    err = rng.random(n) < eps
    m = np.where(err, 1 - x, x)
    other = (x != m)                  # 現在の状態が m でないか
    W = D * other.astype(float)       # 急な引き上げの仕事
    K = rng.poisson(TF, n)
    kmax = int(K.max())
    T = rng.random((n, kmax)) * TF
    T[np.arange(kmax)[None, :] >= K[:, None]] = TF
    T.sort(axis=1)
    prev = np.zeros(n)
    for k in range(kmax):
        t = T[:, k]
        W += other * (-D / TF) * (t - prev)
        pi_other = 1 / (1 + np.exp(D * (1 - t / TF)))
        new = rng.random(n) < pi_other
        other = np.where(k < K, new, other)
        prev = t
    W += other * (-D / TF) * (TF - prev)
    if eps > 0:
        I = np.where(err, np.log(2 * eps), np.log(2 * (1 - eps)))
    else:
        I = np.full(n, np.log(2.0))
    return W, I


def stats(a):
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))


def main():
    import scipy
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    th = theory()
    print({k: round(v, 6) for k, v in th.items()})
    ok = True
    for seed in SEEDS:
        a, b = np.random.SeedSequence(seed).spawn(2)
        W, I = simulate(np.random.default_rng(a), *MAIN)
        W0, I0 = simulate(np.random.default_rng(b), *NOERR)
        res = {"ER": stats(np.exp(-W - I)), "EexpW": stats(np.exp(-W)),
               "EW": stats(W), "ER0": stats(np.exp(-W0 - I0))}
        for k, (mean, se) in res.items():
            z = (mean - th[k]) / se
            good = abs(z) <= Z and se <= 0.02 * abs(th[k])
            ok &= good
            print(f"seed {seed} {k:6s} {mean:+.5f} SE {se:.5f} theory {th[k]:+.5f} z {z:+.2f} {'ok' if good else 'NG'}")
        mean, se = res["EexpW"]
        ok &= abs(mean - 1) > 3 * se
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
