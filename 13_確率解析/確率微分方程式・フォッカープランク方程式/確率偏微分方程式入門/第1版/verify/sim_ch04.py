"""第4章の数値実験と図4.1。

実行の前に固定した設定と合否基準。
変更の記録：独立の検証の後、(i) の許容幅を 4 SE から設計書の 3 SE に狭め、
(ii) に設計書にある3次元の計算を加えた（基準は相対 1%）。
(i) 定常分布から始めた N=4096 個の OU モード（dz_k = -k^2 z_k dt + dbeta_k）を厳密な推移で進める。
    中点 x=pi/2 の分散、空間の増分（delta=0.1、x=pi/2）、時間の増分（h=1e-3、x=pi/2）を調べる。
    比べる値はモードを N で切った理論和。理論式 pi/8, delta/2-delta^2/(2pi), sqrt(h/pi) との差は
    決定論的に別に出す。種は SeedSequence([20270102, 4, i]) (i=0,1,2)、各 20000 標本。
    合格: 各種で |平均 - 理論和| <= 3 SE かつ SE/理論和 <= 0.02。
    負の対照: (1/2)Delta の式の中点分散（pi/4）との差が 3 SE を超える。
    失敗条件: N^2 h >> 1（ここでは 100 以上を求める）でないと、切断した時間の増分が小さく出る。
(ii) 一辺 2pi の周期格子 h=2pi/n、dX=(Delta_h-1)X dt + h^{-d/2} dW の定常な点分散を和で計算する。
    合格: d=2 の n=256->512 の増分が log2/(4pi) と相対 1% 以内。
          d=1 の n=256->512 の増分の絶対値 < 1e-3 かつ n=512 の値が coth(pi)/4 と 1e-3 以内。
          d=3 の n=64->128 の増分が W/(2h)（h=2pi/64、W は立方格子のグリーン関数の原点の値
          0.25273）と相対 1% 以内。
不合格なら非0で終わる。
"""
import pathlib
import sys

import numpy as np
import matplotlib
from scipy import integrate, special

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
N, M, H, DELTA = 4096, 20000, 1e-3, 0.1
k = np.arange(1, N + 1, dtype=float)
E0 = np.sqrt(2 / np.pi) * np.sin(k * np.pi / 2)            # e_k(pi/2)
E1 = np.sqrt(2 / np.pi) * np.sin(k * (np.pi / 2 + DELTA))
var = 1 / (2 * k**2)


def theory():
    mid = np.sum(var * E0**2)
    space = np.sum(var * (E1 - E0) ** 2)
    time = np.sum((1 - np.exp(-k**2 * H)) / k**2 * E0**2)
    return np.array([mid, space, time])


FORMULA = np.array([np.pi / 8, DELTA / 2 - DELTA**2 / (2 * np.pi), np.sqrt(H / np.pi)])


def one_seed(i, chunk=1000):
    rng = np.random.default_rng(np.random.SeedSequence([20270102, 4, i]))
    a = np.exp(-k**2 * H)
    s1 = np.sqrt(var)
    s2 = np.sqrt((1 - a**2) * var)
    out = []
    for _ in range(M // chunk):
        z0 = rng.standard_normal((chunk, N)) * s1
        zh = a * z0 + rng.standard_normal((chunk, N)) * s2
        u0 = z0 @ E0
        out.append(np.stack([u0**2, (z0 @ E1 - u0) ** 2, (zh @ E0 - u0) ** 2]))
    x = np.concatenate(out, axis=1)
    return x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(x.shape[1])


def lattice(d, n):
    h = 2 * np.pi / n
    idx = np.fft.fftfreq(n, 1 / n)                     # -n/2 ... n/2-1
    mu1 = 4 / h**2 * np.sin(idx * h / 2) ** 2
    mu = mu1
    for _ in range(d - 1):
        mu = mu[..., None] + mu1
    return np.sum(1 / (2 * (1 + mu))) / (2 * np.pi) ** d


def figure():
    rng = np.random.default_rng(np.random.SeedSequence([20270102, 4, 99]))
    nk = 2000
    kk = np.arange(1, nk + 1, dtype=float)
    z = rng.standard_normal(nk) / (np.sqrt(2) * kk)
    x = np.linspace(0, np.pi, 1500)
    ux = np.sqrt(2 / np.pi) * np.sin(np.outer(x, kk)) @ z
    steps, T = 1000, 0.05
    dt = T / steps
    a = np.exp(-kk**2 * dt)
    s = np.sqrt((1 - a**2) / (2 * kk**2))
    ek = np.sqrt(2 / np.pi) * np.sin(kk * np.pi / 2)
    path = [ek @ z]
    zt = z.copy()
    for _ in range(steps):
        zt = a * zt + s * rng.standard_normal(nk)
        path.append(ek @ zt)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.6))
    ax[0].plot(x, ux, lw=0.7)
    ax[0].set_xlabel("$x$")
    ax[0].set_ylabel("$u(t,x)$")
    ax[1].plot(np.linspace(0, T, steps + 1), path, lw=0.7, color="C3")
    ax[1].set_xlabel("$t$")
    ax[1].set_ylabel(r"$u(t,\pi/2)$")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch04_path.pdf")


def main():
    ok = N**2 * H >= 100
    th = theory()
    print("theory(truncated)", th, "truncation error", FORMULA - th)
    for i in range(3):
        m, se = one_seed(i)
        dev = np.abs(m - th) / se
        rel = se / th
        passed = bool(np.all(dev <= 3) and np.all(rel <= 0.02))
        neg = abs(m[0] - np.pi / 4) > 3 * se[0]
        ok &= passed and bool(neg)
        print(f"seed{i} mean={m} se={se} dev={dev} rel={rel} pass={passed} neg={bool(neg)}")
    v2 = [lattice(2, n) for n in (128, 256, 512)]
    v1 = [lattice(1, n) for n in (128, 256, 512)]
    d2 = v2[2] - v2[1]
    d1 = v1[2] - v1[1]
    target = np.log(2) / (4 * np.pi)
    c2 = abs(d2 / target - 1) <= 0.01
    c1 = abs(d1) < 1e-3 and abs(v1[2] - 1 / np.tanh(np.pi) / 4) < 1e-3
    print("d=2", v2, "increments", v2[1] - v2[0], d2, "target", target, c2)
    print("d=1", v1, "increment", d1, "limit", 1 / np.tanh(np.pi) / 4, c1)
    v3 = [lattice(3, n) for n in (32, 64, 128)]
    d3 = v3[2] - v3[1]
    # 立方格子のグリーン関数の原点の値 W = int_0^inf (e^{-2t} I_0(2t))^3 dt
    W = integrate.quad(lambda t: special.i0e(2 * t) ** 3, 0, np.inf, limit=200)[0]
    target3 = W / (2 * (2 * np.pi / 64))
    c3 = abs(d3 / target3 - 1) <= 0.01
    print("d=3", v3, "increments", v3[1] - v3[0], d3, "W", W, "target", target3, c3)
    ok &= bool(c2 and c1 and c3)
    figure()
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
