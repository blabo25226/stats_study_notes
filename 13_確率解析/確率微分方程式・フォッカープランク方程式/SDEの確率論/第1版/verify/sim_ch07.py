"""第7章の乱数実験。以下の設定と合否の基準は、実行の前に書いて固定した。

実験1（幾何ブラウン運動の標本平均。離散化なし、対数正規分布から直接抽出する）
  mu=0.25, sigma=1, X0=1, t=36, 標本数 M=1000, 反復 R=400, seed=20261226
  量: 標本平均が E[X_t]/2 以上になった反復の割合 p_hat
  基準: p_hat <= B + 4*sqrt(B(1-B)/R)。B = M*P(Z>=sigma*sqrt(t)-2) + 2*P(Z<=-2)（本文の命題の上界）

実験2（回転の雑音で安定化する行列の系。角度の方程式をオイラー・丸山法で解く）
  dtheta = -2 sin(2 theta) dt + gamma dW, gamma=3, theta0=0, T=200, 道の数 200, seed=20261227
  刻み h = 0.02, 0.01, 0.005（同じブラウン運動を粗くして使う）
  量: lambda_hat(h) = (1/T) int (-1+2cos 2theta) ds の平均
  基準: |lambda_hat(0.005)-lambda| <= 4*SE + |lambda_hat(0.01)-lambda_hat(0.005)| + 2/T
        SE は道の間の標準偏差/sqrt(200)（統計誤差）、第2項は離散化の誤差の目安、
        第3項は初期値の影響。lambda は定常密度の数値積分で求める。

図（基準には使わない）: figs/ch07_paths.pdf, seed=20261228
"""
import pathlib
import sys

import numpy as np
from scipy.stats import norm

FIG = pathlib.Path(__file__).resolve().parents[1] / "figs"


def exp1():
    mu, sig, t, M, R = 0.25, 1.0, 36.0, 1000, 400
    rng = np.random.default_rng(20261226)
    W = np.sqrt(t) * rng.standard_normal((R, M))
    X = np.exp((mu - sig**2 / 2) * t + sig * W)
    p_hat = np.mean(X.mean(axis=1) >= 0.5 * np.exp(mu * t))
    B = M * norm.sf(sig * np.sqrt(t) - 2) + 2 * norm.cdf(-2)
    lim = B + 4 * np.sqrt(B * (1 - B) / R)
    med = np.median(X.mean(axis=1)) / np.exp(mu * t)
    print(f"exp1: p_hat={p_hat:.4f} bound={B:.4f} limit={lim:.4f} median(mean)/E={med:.3e}")
    return p_hat <= lim


def exp2():
    gam, T, n = 3.0, 200.0, 200
    h_f = 0.005
    N = int(round(T / h_f))
    rng = np.random.default_rng(20261227)
    hs = {0.02: 4, 0.01: 2, 0.005: 1}
    th = {h: np.zeros(n) for h in hs}
    acc = {h: np.zeros(n) for h in hs}
    block = 4
    for _ in range(N // block):
        dW = np.sqrt(h_f) * rng.standard_normal((block, n))
        for h, k in hs.items():
            for j in range(0, block, k):
                inc = dW[j:j + k].sum(axis=0)
                acc[h] += (-1 + 2 * np.cos(2 * th[h])) * h
                th[h] += -2 * np.sin(2 * th[h]) * h + gam * inc
    kap = 2 / gam**2
    phi = np.linspace(0, 2 * np.pi, 20001)[:-1]
    w = np.exp(kap * np.cos(phi))
    lam = -1 + 2 * np.sum(np.cos(phi) * w) / np.sum(w)
    est = {h: acc[h] / T for h in hs}
    for h in hs:
        print(f"exp2: h={h} lambda_hat={est[h].mean():.5f} SE={est[h].std(ddof=1)/np.sqrt(n):.5f}")
    se = est[0.005].std(ddof=1) / np.sqrt(n)
    err = abs(est[0.005].mean() - lam)
    tol = 4 * se + abs(est[0.01].mean() - est[0.005].mean()) + 2 / T
    print(f"exp2: lambda={lam:.5f} err={err:.5f} tol={tol:.5f}")
    return err <= tol


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mu, sig = 0.25, 1.0
    rng = np.random.default_rng(20261228)
    t = np.linspace(0, 30, 1501)
    dt = t[1] - t[0]

    def paths(k):
        dW = np.sqrt(dt) * rng.standard_normal((k, t.size - 1))
        W = np.concatenate([np.zeros((k, 1)), np.cumsum(dW, axis=1)], axis=1)
        return np.exp((mu - sig**2 / 2) * t + sig * W)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    X = paths(30)
    for x in X:
        ax[0].plot(t, x, lw=0.5, color="0.6")
    ax[0].plot(t, np.exp(mu * t), color="#A12A2A", lw=2, label=r"mean $e^{t/4}$")
    ax[0].plot(t, np.exp((mu - sig**2 / 2) * t), color="#1F4E79", lw=2, label=r"median $e^{-t/4}$")
    ax[0].set_yscale("log")
    ax[0].set_title("(a) 30 paths")
    ax[0].legend(fontsize=8)
    Y = paths(1000)
    ax[1].plot(t, np.exp(mu * t), color="#A12A2A", lw=2, label="mean (theory)")
    ax[1].plot(t, Y.mean(axis=0), color="black", lw=1, label="average of 1000 paths")
    ax[1].set_yscale("log")
    ax[1].set_title("(b) sample mean")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("t")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "ch07_paths.pdf")


if __name__ == "__main__":
    ok1 = exp1()
    ok2 = exp2()
    figure()
    print("PASS" if ok1 and ok2 else "FAIL", ok1, ok2)
    sys.exit(0 if ok1 and ok2 else 1)
