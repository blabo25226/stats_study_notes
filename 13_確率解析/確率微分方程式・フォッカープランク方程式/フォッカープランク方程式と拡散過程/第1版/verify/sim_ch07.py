"""第7章の数値実験：回転するOU過程 dX=(-X+w G X)dt+sqrt(2)dW の流れの場を、条件つき増分の平均から推定する。

次の設定と合格の基準は、このスクリプトを最初に実行する前に書いた（実行の後で変えない）。

設定
  w=2。定常分布 N(0,I)。刻み h = 0.02, 0.1, 0.5。
  各 h で、独立な3点の組 (X_{-h}, X_0, X_h) を N=1,000,000 組作る。
  推移は厳密な正規分布で生成するので、道の生成に離散化の誤差はない。
  シード：SeedSequence(20261226).spawn(3)。
  階級：[-2.5,2.5]^2 を一辺 wbin = 1.0 と 0.5 の正方形に分ける。
推定量（階級 B ごと）
  F = 平均 (X_h - X_0)/h                （前向きの増分。ドリフト b の推定）
  U = 平均 (X_h - X_{-h})/(2h)          （両側の増分。流れの速度 u の推定）
厳密な値（推定量の期待値。m(B) は B の中の X_0 の条件つき平均）
  E F = (e^{-h} R(wh) - I) m(B)/h,  E U = kappa(h) w G m(B),  kappa(h) = e^{-h} sin(wh)/(wh)
合格の基準
  (C1) 標本数が1000以上の階級のすべての成分で |推定値 - 厳密な値| <= 4.5 SE
  (C2) X_0 の2次モーメント3個が単位行列の値から 4.5 SE 以内
  (C3) 全体の回転の速さ w_hat = sum(D.GX_0)/sum|X_0|^2（D は両側の増分。本文の記号は delta_h X_0）が kappa(h) w から 4.5 SE 以内
"""
import pathlib
import sys
import numpy as np
from math import erf, exp, sin, cos, sqrt, pi

OMEGA = 2.0
N = 1_000_000
HS = [0.02, 0.1, 0.5]
WIDTHS = [1.0, 0.5]
Z = 4.5
G = np.array([[0.0, -1.0], [1.0, 0.0]])


def rot(t):
    return np.array([[cos(t), -sin(t)], [sin(t), cos(t)]])


def trunc_mean(lo, hi):
    """標準正規を [lo,hi] に切り取った平均"""
    phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    return (phi(lo) - phi(hi)) / (Phi(hi) - Phi(lo))


def binstats(x0, v, width):
    k = int(round(5.0 / width))
    idx = np.floor((x0 + 2.5) / width).astype(int)
    inside = np.all((idx >= 0) & (idx < k), axis=1)
    key = idx[inside, 0] * k + idx[inside, 1]
    w = v[inside]
    n = np.bincount(key, minlength=k * k).astype(float)
    mean = np.zeros((k * k, 2))
    se = np.zeros((k * k, 2))
    for j in range(2):
        s1 = np.bincount(key, weights=w[:, j], minlength=k * k)
        s2 = np.bincount(key, weights=w[:, j] ** 2, minlength=k * k)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[:, j] = s1 / n
            se[:, j] = np.sqrt(np.maximum(s2 / n - mean[:, j] ** 2, 0) / (n - 1))
    m1 = np.array([trunc_mean(-2.5 + i * width, -2.5 + (i + 1) * width) for i in range(k)])
    cent = -2.5 + (np.arange(k) + 0.5) * width
    mB = np.array([[m1[i], m1[j]] for i in range(k) for j in range(k)])
    cB = np.array([[cent[i], cent[j]] for i in range(k) for j in range(k)])
    return n, mean, se, mB, cB


def main():
    ok = True
    keep = {}
    for h, ss in zip(HS, np.random.SeedSequence(20261226).spawn(3)):
        rng = np.random.default_rng(ss)
        P = exp(-h) * rot(OMEGA * h)
        s = sqrt(1 - exp(-2 * h))
        xm = rng.standard_normal((N, 2))
        x0 = xm @ P.T + s * rng.standard_normal((N, 2))
        xp = x0 @ P.T + s * rng.standard_normal((N, 2))
        F = (xp - x0) / h
        D = (xp - xm) / (2 * h)
        kappa = exp(-h) * sin(OMEGA * h) / (OMEGA * h)
        MF = (P - np.eye(2)) / h
        MU = kappa * OMEGA * G
        # (C2)
        c2 = []
        for i, j in [(0, 0), (0, 1), (1, 1)]:
            prod = x0[:, i] * x0[:, j]
            c2.append(abs(prod.mean() - (i == j)) / (prod.std(ddof=1) / sqrt(N)))
        # (C3) 比の推定量。SE はデルタ法
        num = np.einsum("ij,ij->i", D, x0 @ G.T)
        den = np.einsum("ij,ij->i", x0, x0)
        what = num.sum() / den.sum()
        sew = (num - what * den).std(ddof=1) / sqrt(N) / den.mean()
        z3 = abs(what - kappa * OMEGA) / sew
        print(f"h={h}: kappa={kappa:.5f} w_hat={what:.4f} SE={sew:.4f} exact={kappa*OMEGA:.4f} |z|={z3:.2f}; C2 max|z|={max(c2):.2f}")
        ok &= max(c2) <= Z and z3 <= Z
        for width in WIDTHS:
            for name, v, M in [("F", F, MF), ("U", D, MU)]:
                n, mean, se, mB, cB = binstats(x0, v, width)
                use = n >= 1000
                exact = mB @ M.T
                z = np.abs(mean[use] - exact[use]) / se[use]
                # 偏りの内訳（U のみ）：刻み (kappa-1) と階級 (m(B)-中心)
                extra = ""
                if name == "U":
                    truth = cB[use] @ (OMEGA * G).T
                    bias_h = np.abs((kappa - 1) * mB[use] @ (OMEGA * G).T).max()
                    bias_w = np.abs((mB[use] - cB[use]) @ (OMEGA * G).T).max()
                    rms = sqrt(np.mean((mean[use] - truth) ** 2))
                    extra = f" bias_h_max={bias_h:.3f} bias_bin_max={bias_w:.3f} rms_err={rms:.3f}"
                    keep[(h, width)] = (cB[use], mean[use])
                print(f"   wbin={width} {name}: bins={use.sum()} median_SE={np.median(se[use]):.4f} max|z|={z.max():.2f}{extra}")
                ok &= z.max() <= Z
    print("PASS" if ok else "FAIL")
    figure(keep)
    return 0 if ok else 1


def figure(keep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    t = np.linspace(0, 2 * pi, 200)
    for ax, h in zip(axes, [0.1, 0.5]):
        c, u = keep[(h, 0.5)]
        for r in [0.5, 1.0, 1.5, 2.0, 2.5]:
            ax.plot(r * np.cos(t), r * np.sin(t), color="0.75", lw=0.6)
        truth = c @ (OMEGA * G).T
        ax.quiver(c[:, 0], c[:, 1], truth[:, 0], truth[:, 1], color="0.55", scale=45, width=0.006)
        ax.quiver(c[:, 0], c[:, 1], u[:, 0], u[:, 1], color="#A12A2A", scale=45, width=0.003)
        ax.set_title(f"h = {h}", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-2.8, 2.8)
        ax.set_ylim(-2.8, 2.8)
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch07_flux.pdf")


if __name__ == "__main__":
    sys.exit(main())
