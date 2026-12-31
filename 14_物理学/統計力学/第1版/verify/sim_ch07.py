"""第7章の数値実験（乱数は使わない。決定的な数値計算）。図 figs/ch07_sim.pdf を作る。

以下の理論値、合格の基準、失敗の条件は、最初の実行の前に書いた。結果を見てから変えない。

実験1（凝縮の割合。3次元の周期境界の立方体、スピンの縮退1、t = T/T_c = 0.5）
  設定：熱的な波長 λ を長さの単位にする。n λ^3 = ζ(3/2) t^(-3/2)、N = n V。
        各 N で <N> = N をみたすフガシティーを、格子の点の和を直接とって求める。
  理論値：<n_0>/N → 1 - t^(3/2)（定理の極限）。有限の大きさのずれは 1/L に比例し、
        N^(-1/3) で減ると予想する。
  合格の基準（N = 10^2, 10^3, 10^4, 10^5, 10^6）：
    (a) ずれ |<n_0>/N - (1 - t^(3/2))| が N とともに単調に減る
    (b) N = 10^5 でずれが 0.03 未満
    (c) log(ずれ) の log N に対する傾き（N = 10^4 と 10^6 の間）が -0.37 と -0.29 の間
  失敗の条件（期待どおりに失敗するはずの設定）：2次元の正方形で同じ計算をすると、
        <n_0>/N は 0 に向かう。N = 10^6 で 0.01 未満でなければ不合格。

実験2（ゾンマーフェルト展開の余り。H(ε) = √ε、μ = 1、k_B T = τ）
  理論値：余り R = ∫√ε f dε - (2/3) μ^(3/2) - (π²/12) τ² / √μ は τ^4 に比例し、
        R/τ^4 → (7π^4/360) H'''(μ) = (7π^4/360)(3/8)。
  合格の基準（τ = 0.01, 0.0141, 0.02, 0.0282, 0.04）：
    (a) log|R| の log τ に対する傾きが 3.9 と 4.1 の間
    (b) τ = 0.01 で R/τ^4 が理論値から 2% 以内
  失敗の条件：H(ε) = 1（ε>μ）, 0（ε≤μ）にすると余りは τ の1次になる。
        傾きが 0.99 と 1.01 の間でなければ不合格。

実行の記録：初回は、実験2の積分の区間の下端が負になるコードの誤り（√ε が非数）で止まった。
下端を 0 で切り、quad の許容誤差を 1e-14 にして実行し直した。合格の基準は変えていない。
"""
import pathlib
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, optimize

ZETA32 = 2.6123753486854883
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch07_sim.pdf"


def shell_counts(mmax2: int, dim: int) -> np.ndarray:
    """|m|^2 = j となる整数の組 m の数（j = 0..mmax2）。"""
    r1 = np.zeros(mmax2 + 1)
    k = np.arange(int(np.sqrt(mmax2)) + 1)
    r1[k * k] += 2
    r1[0] = 1
    r = r1.copy()
    for _ in range(dim - 1):
        size = 1 << int(np.ceil(np.log2(2 * mmax2 + 2)))
        r = np.fft.irfft(np.fft.rfft(r, size) * np.fft.rfft(r1, size), size)[: mmax2 + 1]
        r = np.rint(r)
    return r


def fraction(N: float, nlam: float, dim: int) -> float:
    """<N> = N をみたす最低の準位の占有の割合。長さの単位は λ。"""
    L = (N / nlam) ** (1 / dim)          # L/λ
    step = np.pi / L**2                  # β ε = step * |m|^2
    mmax2 = int(40 / step) + 1
    r = shell_counts(mmax2, dim)[1:]
    x = step * np.arange(1, mmax2 + 1)

    def excess(s):                       # s = -log ζ > 0 を対数で解く
        sig = np.exp(s)
        return 1 / np.expm1(sig) + np.sum(r / np.expm1(x + sig)) - N

    s = optimize.brentq(excess, np.log(1e-12), np.log(50.0), xtol=1e-13)
    return float(1 / np.expm1(np.exp(s)) / N)


def fermi_integral(H, mu, tau, brk):
    def integrand(e):
        return H(e) * 0.5 * (1 - np.tanh((e - mu) / (2 * tau)))
    pts = [0.0, max(0.0, mu - 40 * tau), mu, mu + 40 * tau]
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        total += integrate.quad(integrand, a, b, epsabs=1e-14, epsrel=1e-14, limit=400)[0]
    return total


def main() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and bool(cond)

    t = 0.5
    target = 1 - t**1.5
    Ns = np.array([1e2, 1e3, 1e4, 1e5, 1e6])
    frac3 = np.array([fraction(N, ZETA32 * t**-1.5, 3) for N in Ns])
    dev = np.abs(frac3 - target)
    nlam = ZETA32 * t**-1.5
    for N, f, d in zip(Ns, frac3, dev):
        L = (N / nlam) ** (1 / 3)
        print(f"N={N:.0e} L/λ={L:.2f} n0/N={f:.5f} dev={d:.5f} dev*nλ^3*L={d*nlam*L:.3f}")
    slope = np.log(dev[4] / dev[2]) / np.log(Ns[4] / Ns[2])
    print(f"limit={target:.5f} slope={slope:.4f}")
    check("1a monotone", np.all(np.diff(dev) < 0))
    check("1b dev(1e5)<0.03", dev[3] < 0.03)
    check("1c slope", -0.37 < slope < -0.29)
    frac2 = np.array([fraction(N, ZETA32 * t**-1.5, 2) for N in Ns])
    print("2D n0/N:", " ".join(f"{f:.5f}" for f in frac2))
    check("1d 2D vanishes", frac2[-1] < 0.01)

    taus = np.array([0.01, 0.0141, 0.02, 0.0282, 0.04])
    mu = 1.0
    res = np.array([fermi_integral(np.sqrt, mu, s, None) - 2 / 3 - np.pi**2 / 12 * s**2 for s in taus])
    coef = 7 * np.pi**4 / 360 * 3 / 8
    slope = np.polyfit(np.log(taus), np.log(np.abs(res)), 1)[0]
    print("R/τ^4:", " ".join(f"{v:.5f}" for v in res / taus**4), f"theory={coef:.5f} slope={slope:.4f}")
    check("2a slope 4", 3.9 < slope < 4.1)
    check("2b coefficient", abs(res[0] / taus[0]**4 / coef - 1) < 0.02)
    step = np.array([fermi_integral(lambda e: float(e > mu), mu, s, None) for s in taus])
    slope1 = np.polyfit(np.log(taus), np.log(step), 1)[0]
    print(f"step: I/τ={step[0]/taus[0]:.6f} slope={slope1:.4f}")
    check("2c step slope 1", 0.99 < slope1 < 1.01)

    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    ax[0].loglog(Ns, dev, "o-", label="3D: $|\\langle n_0\\rangle/N-(1-t^{3/2})|$")
    ax[0].loglog(Ns, frac2, "s--", label="2D: $\\langle n_0\\rangle/N$")
    ax[0].loglog(Ns, dev[2] * (Ns / Ns[2]) ** (-1 / 3), ":", color="gray", label="$\\propto N^{-1/3}$")
    ax[0].set_xlabel("$N$")
    ax[0].legend(fontsize=7)
    ax[1].loglog(taus, np.abs(res), "o", label="$H=\\sqrt{\\varepsilon}$")
    ax[1].loglog(taus, coef * taus**4, "-", color="gray", label="$(7\\pi^4/360)H'''\\tau^4$")
    ax[1].loglog(taus, step, "s--", label="step $H$")
    ax[1].set_xlabel("$\\tau=k_BT$ ($\\mu=1$)")
    ax[1].set_ylabel("remainder")
    ax[1].set_xticks([0.01, 0.02, 0.04], ["0.01", "0.02", "0.04"])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG, metadata={"CreationDate": None})
    print("wrote", FIG.name)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
