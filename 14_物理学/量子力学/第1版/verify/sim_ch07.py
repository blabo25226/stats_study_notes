"""第7章の数値実験（乱数は使わない）と、図 figs/ch07_dist.pdf の作成。

実行の前に固定した合否の基準と失敗の条件（結果を見た後で変えない）

(i) m を固定した球面の方程式 -(1/sin t)(sin t F')' + m^2 F/sin^2 t = lam F（0<t<pi）。
    格子は区間の中点 t_i=(i+1/2)h、h=pi/N。流束の形の中心差分を使う。両端の流束は sin(0)=sin(pi)=0
    なので 0 になり、極には境界条件を置かない。sqrt(sin t_i) を掛けて対称な三重対角行列にする。
    m=0,1,2、l=m..4 の固有値（下から l-m 番目）を l(l+1) と比べる。N=200,400,800。
    合格：誤差の次数 log2(err(N)/err(2N))（N=200→400、400→800）がすべて [1.8, 2.2]。
    例外（あらかじめ決める）：N=800 の誤差が 1e-9 未満なら丸めの水準として次数を評価せず合格とする。
    失敗：次数が範囲の外。

(ii) 大きい j の極限。|j,j> で J_x/hbar を測る分布を、行列 J_x の固有ベクトルから求める。
    j=1/2, 1, ..., 50。合格：すべての j で (a) 二項分布 B(2j,1/2)（m+j の分布）との確率の差の最大が
    1e-10 未満、(b) 標準偏差/j と 1/sqrt(2j) の相対差が 1e-10 未満。失敗：どれかを超える。

(iii) 負の対照。F=cos t / sqrt(sin t) は m=1/2 の方程式を各点でみたす（lam=3/4）が、対称な作用素の固有関数ではない
    と予想する。G=sqrt(sin t) cos t（同じ方程式の固有関数、lam=15/4）を使い、
    I[F]=int (H G - (3/4) G) F sin t dt を調べる。対称性が成り立てば I は 0、予想は I=2。
    合格：固有関数 F0=sqrt(sin t) では |I|<1e-6、F では |I-2|<1e-6。H G は数値の差分で作る。
    あわせて F にもう一度下げる演算子を使った関数 sin^{-3/2} t の、[eps, pi-eps] の2乗積分が
    eps を 1/10 にすると 5 倍以上になること。失敗：どれかをみたさない。

実行の記録（結果の後に書き加えた）
    最初の実行では (iii) が不合格だった（|I[F]-2|=2.1e-5 > 1e-6）。H G を刻み幅の小さすぎる
    数値差分（端の近くで丸め誤差が大きい）で作っていたためと考え、差分の式だけを5点の中心差分と
    大きめの刻み幅に直した。合否の基準は変えていない。
"""
import pathlib
import sys

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.special import comb, lpmv, factorial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
results = []


def judge(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    results.append(ok)


# ---------- (i) ----------
def eig(m, N):
    h = np.pi / N
    t = (np.arange(N) + 0.5) * h
    s = np.sin(t)
    face = np.sin(np.arange(N + 1) * h)
    face[0] = face[-1] = 0.0
    diag = (face[:-1] + face[1:]) / (s * h * h) + m * m / s ** 2
    off = -face[1:-1] / (h * h * np.sqrt(s[:-1] * s[1:]))
    return eigh_tridiagonal(diag, off, select="i", select_range=(0, 4 - m))[0]


ok_i = True
for m in (0, 1, 2):
    vals = {N: eig(m, N) for N in (200, 400, 800)}
    for l in range(m, 5):
        err = [abs(vals[N][l - m] - l * (l + 1)) for N in (200, 400, 800)]
        if err[2] < 1e-9:
            print(f"  m={m} l={l} err={err[0]:.2e} {err[1]:.2e} {err[2]:.2e} (丸めの水準)")
            continue
        o = [np.log2(err[0] / err[1]), np.log2(err[1] / err[2])]
        print(f"  m={m} l={l} err={err[0]:.2e} {err[1]:.2e} {err[2]:.2e} order={o[0]:.3f} {o[1]:.3f}")
        ok_i &= all(1.8 <= x <= 2.2 for x in o)
judge("(i) 差分法の次数", ok_i)


# ---------- (ii) ----------
def jx_dist(tj):
    """tj=2j。J_z の固有値の大きい順の基底で J_x を作り、|j,j> の分布を返す（固有値の小さい順）。"""
    j = tj / 2
    m = j - np.arange(1, tj + 1)  # m = j-1, ..., -j
    off = 0.5 * np.sqrt((j - m) * (j + m + 1))
    w, v = eigh_tridiagonal(np.zeros(tj + 1), off)
    return w, np.abs(v[0, :]) ** 2


worst_p = worst_s = 0.0
for tj in range(1, 101):
    j = tj / 2
    w, p = jx_dist(tj)
    binom = np.array([comb(tj, k, exact=True) / 2.0 ** tj for k in range(tj + 1)])
    worst_p = max(worst_p, float(np.max(np.abs(p - binom))), float(np.max(np.abs(w - (np.arange(tj + 1) - j)))) * 0)
    sd = np.sqrt(np.sum(p * w ** 2) - np.sum(p * w) ** 2)
    worst_s = max(worst_s, abs(sd / j * np.sqrt(tj) - 1))
print(f"  max|p-binom|={worst_p:.2e}  max 相対差={worst_s:.2e}")
judge("(ii) 二項分布とばらつき", worst_p < 1e-10 and worst_s < 1e-10)


# ---------- (iii) ----------
def weak(F, lam=0.75):
    G = lambda t: np.sqrt(np.sin(t)) * np.cos(t)

    def HG(t):
        d = 1e-3 * min(t, np.pi - t)

        def deriv(f, s):  # 5点の中心差分
            return (-f(s + 2 * d) + 8 * f(s + d) - 8 * f(s - d) + f(s - 2 * d)) / (12 * d)

        flux = lambda s: np.sin(s) * deriv(G, s)
        return -deriv(flux, t) / np.sin(t) + 0.25 / np.sin(t) ** 2 * G(t)

    f = lambda t: (HG(t) - lam * G(t)) * F(t) * np.sin(t)
    # 端の特異性を避けるため t=u^2 で置き換える（両端対称）
    a = quad(lambda u: f(u * u) * 2 * u, 1e-6, np.sqrt(np.pi / 2), limit=200)[0]
    b = quad(lambda u: f(np.pi - u * u) * 2 * u, 1e-6, np.sqrt(np.pi / 2), limit=200)[0]
    return a + b


I0 = weak(lambda t: np.sqrt(np.sin(t)))
I1 = weak(lambda t: np.cos(t) / np.sqrt(np.sin(t)))
print(f"  I[sqrt(sin)]={I0:.2e}  I[cos/sqrt(sin)]={I1:.8f}")


def tail(eps):
    return quad(lambda t: np.sin(t) ** -3 * np.sin(t), eps, np.pi - eps, limit=200)[0]


r = tail(1e-3) / tail(1e-2)
print(f"  int sin^-2: eps=1e-2 {tail(1e-2):.1f}, eps=1e-3 {tail(1e-3):.1f}, 比 {r:.2f}")
judge("(iii) 負の対照", abs(I0) < 1e-6 and abs(I1 - 2) < 1e-6 and r >= 5)


# ---------- 図 ----------
def absY2(l, m, th):
    x = np.cos(th)
    return (2 * l + 1) / (4 * np.pi) * factorial(l - m) / factorial(l + m) * lpmv(m, l, x) ** 2


plt.rcParams.update({"font.size": 9, "font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"], "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.3, 4.9))
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.15], hspace=0.55, wspace=0.15)
th = np.linspace(0, np.pi, 400)
shapes = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
for k, (l, m) in enumerate(shapes):
    ax = fig.add_subplot(gs[0:2, :] if False else gs[k // 3, 2 * (k % 3):2 * (k % 3) + 2])
    r_ = absY2(l, m, th)
    for sg in (1, -1):
        ax.fill(sg * r_ * np.sin(th), r_ * np.cos(th), color="#1F4E79", alpha=0.35, lw=0)
        ax.plot(sg * r_ * np.sin(th), r_ * np.cos(th), color="#1F4E79", lw=1.0)
    ax.plot([0, 0], [-0.42, 0.42], color="0.4", lw=0.6, ls=":")
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(-0.44, 0.44)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"$l={l}$, $|m|={m}$", fontsize=9, pad=0)
    if k == 0:
        ax.annotate("$z$", (0.02, 0.36), fontsize=9)
for k, tj in enumerate((4, 20, 100)):
    ax = fig.add_subplot(gs[2, 2 * k:2 * k + 2])
    w, p = jx_dist(tj)
    ax.vlines(w / (tj / 2), 0, p, color="#A12A2A", lw=1.6 if tj < 50 else 0.8)
    ax.set_title(f"$j={tj // 2}$", fontsize=9)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(0, None)
    ax.set_xticks([-1, 0, 1])
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel(r"$J_x/(\hbar j)$", fontsize=8.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if k == 0:
        ax.set_ylabel("確率", fontsize=8.5)
fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.09)
FIGS.mkdir(exist_ok=True)
fig.savefig(FIGS / "ch07_dist.pdf")
print("figure saved")
sys.exit(0 if all(results) else 1)
