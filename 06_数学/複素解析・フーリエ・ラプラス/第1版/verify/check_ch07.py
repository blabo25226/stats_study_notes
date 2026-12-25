"""第7章（フーリエ級数）の数値・恒等式の確認。乱数は使わない。

使い方: python check_ch07.py          # assert だけ
        python check_ch07.py figure   # 図 ch07_partial.pdf, ch07_error.pdf も作る

数値実験（図7.3）の理論値と合否の基準は、実行の前に次のように固定した。
  三角波 f(x)=|x|（-π<=x<=π）について
    部分和 S_n の最大誤差   2/(πn)、          両対数の傾き -1
    部分和 S_n の L2 誤差   sqrt(8/(3π)) n^-1.5、傾き -1.5
    フェイェール和の最大誤差 (2/(πN))(log N+γ+log 2+1)
    フェイェール和の L2 誤差 sqrt(2π)/N、       傾き -1
  合格: N=512 で理論値との比が 1±0.01、傾きが理論値 ±0.2（対数因子のある量は傾きを見ない）。
"""
import math
import pathlib
import sys

import numpy as np

pi = np.pi
FIGS = pathlib.Path(__file__).resolve().parents[1] / "figs"


def quad(fun, a, b, m=200, panels=200):
    """区間を panels 個に分けた m 点ガウス求積（複素数値でもよい）。"""
    z, w = np.polynomial.legendre.leggauss(m)
    edges = np.linspace(a, b, panels + 1)
    mid = (edges[1:] + edges[:-1]) / 2
    half = (edges[1:] - edges[:-1]) / 2
    x = mid[:, None] + half[:, None] * z[None, :]
    return np.sum(fun(x) * w[None, :] * half[:, None])


def coef(fun, k, a=-pi, b=pi):
    """[a,b] を1周期とする c_k。跳びは端点か中点にある関数だけに使う。"""
    T = b - a
    f = lambda x: fun(x) * np.exp(-2j * pi * k * x / T)
    mid = (a + b) / 2
    return (quad(f, a, mid, 20, 200) + quad(f, mid, b, 20, 200)) / T


# ---------- 例7.2 の係数 ----------
for k in [1, 2, 3, 4, 7, -5]:
    assert abs(coef(np.sign, k) - (2 / (1j * pi * k) if k % 2 else 0)) < 1e-10
    assert abs(coef(np.abs, k) - (-2 / (pi * k * k) if k % 2 else 0)) < 1e-10
    assert abs(coef(lambda x: x, k) - 1j * (-1) ** k / k) < 1e-10
assert abs(coef(np.abs, 0) - pi / 2) < 1e-10

# ---------- 核 ----------
t = np.linspace(-pi, pi, 4000)  # 偶数個なので t=0 を含まない
for n in [1, 5, 12]:
    D = 1 + 2 * sum(np.cos(k * t) for k in range(1, n + 1))
    assert np.allclose(D, np.sin((n + 0.5) * t) / np.sin(t / 2))
for N in [1, 4, 9]:
    F = sum(1 + 2 * sum(np.cos(k * t) for k in range(1, n + 1)) if n else np.ones_like(t)
            for n in range(N)) / N
    assert np.allclose(F, (np.sin(N * t / 2) / np.sin(t / 2)) ** 2 / N)
    assert F.min() > -1e-12
    d = 0.5
    assert F[np.abs(t) >= d].max() <= 1 / (N * np.sin(d / 2) ** 2) + 1e-12
# ジョルダンの判定法で使う一様な上界 |∫_a^b D_n| <= C <= 8（本文の上界）
for n in [1, 3, 10, 50, 200]:
    s = np.linspace(0, pi, 200001)
    s = (s[1:] + s[:-1]) / 2
    I = np.concatenate([[0], np.cumsum(np.sin((n + 0.5) * s) / np.sin(s / 2)) * (s[1] - s[0])])
    assert I.max() - I.min() <= 8
assert pi * pi ** 2 / 24 + 2 * pi <= 8
# ルベーグ定数の下界
for n in [1, 2, 8, 64, 512]:
    zeros = np.concatenate([[0], np.arange(1, n + 1) * pi / (n + 0.5), [pi]])
    Ln = sum(abs(quad(lambda x: np.sin((n + 0.5) * x) / np.sin(x / 2), a, b, 20, 1))
             for a, b in zip(zeros[:-1], zeros[1:])) / pi
    assert Ln >= 4 / pi ** 2 * np.log(n + 1)

# ---------- ギブス現象 ----------
Si = lambda y: quad(lambda u: np.sinc(u / pi), 0, y, 40, 8)
G = 2 / pi * Si(pi)
series = sum((-1) ** j * pi ** (2 * j + 1) / ((2 * j + 1) * math.factorial(2 * j + 1))
             for j in range(7))
print("Si(pi)", Si(pi), series)
assert abs(Si(pi) - 1.85194) < 5e-6 and abs(series - Si(pi)) < 2e-6
assert abs(G - 1.17898) < 5e-6 and abs((G - 1) / 2 - 0.08949) < 5e-6
assert abs(Si(pi) / pi - 0.5 - 0.0895) < 5e-5


def square_sum(x, m):
    j = 2 * np.arange(1, m + 1) - 1
    return 4 / pi * np.sum(np.sin(np.multiply.outer(x, j)) / j, axis=-1)


table = []
for m in [4, 16, 64, 256]:
    x = np.linspace(0, pi, 40 * m + 1)
    S = square_sum(x, m)
    peak = square_sum(pi / (2 * m), m)
    assert abs(S.max() - peak) < 1e-12 and peak >= G
    # 積分表示
    I = 2 / pi * quad(lambda u: np.sin(2 * m * u) / np.sin(u), 1e-300, 0.7, 40, 4 * m)
    assert abs(I - square_sum(0.7, m)) < 1e-9
    j = 2 * np.arange(1, 2_000_000) - 1.0
    l2 = np.sqrt(16 / pi * (np.sum(1 / j[m:] ** 2) + 1 / (4 * j.size)))
    assert l2 ** 2 < 4 / (pi * m)
    table.append((2 * m - 1, peak - 1, l2))
print("矩形波 (次数, max-1, L2誤差):", [(n, round(float(a), 5), round(float(b), 4)) for n, a, b in table])
assert abs(table[-1][1] - (G - 1)) < 1e-4
# 本文の 7.1節の値（次数 7, 31, 127, 511 の max-1）
assert [n for n, _, _ in table] == [7, 31, 127, 511]
assert np.allclose([v for _, v, _ in table], [0.1842, 0.1793, 0.1790, 0.1790], rtol=0, atol=5e-5)
# 図7.3の式で使う尾の和と奇数の逆数の和の漸近形
M_, N_ = 4096, 8192
j_ = 2 * np.arange(1, 2_000_001) - 1.0
assert abs(np.sum(j_[M_:] ** -2) * 2 * N_ - 1) < 1e-2
assert abs(np.sum(j_[M_:] ** -4) * 6 * N_ ** 3 - 1) < 1e-6
assert abs(np.sum(1 / j_[:M_]) - (np.log(N_) + np.euler_gamma + np.log(2)) / 2) < 1e-6
# フェイェール和は 1 を超えない
for N in [8, 32, 128]:
    x = np.linspace(0, pi, 4001)
    k = np.arange(1, N, 2)
    sig = 4 / pi * np.sum((1 - k / N) * np.sin(np.multiply.outer(x, k)) / k, axis=-1)
    assert sig.max() <= 1 + 1e-12 and sig.min() >= -1e-12

# ---------- 三角波の誤差（図7.3） ----------
M = 2_000_000
odd = 2 * np.arange(1, M + 1) - 1.0
tail2 = np.cumsum((odd ** -2.0)[::-1])[::-1] + 1 / (4 * M)
tail4 = np.cumsum((odd ** -4.0)[::-1])[::-1]
head1 = np.concatenate([[0], np.cumsum(1 / odd)])
head2 = np.concatenate([[0], np.cumsum(odd ** -2.0)])
Ns = 2 ** np.arange(3, 10)
h = Ns // 2  # N 未満の奇数の個数（N は偶数）
supS = 4 / pi * tail2[h]
l2S = np.sqrt(16 / pi * tail4[h])
supF = 4 / pi * (head1[h] / Ns + tail2[h])
l2F = np.sqrt(16 / pi * (head2[h] / Ns ** 2 + tail4[h]))
theory = [2 / (pi * Ns), np.sqrt(8 / (3 * pi)) * Ns ** -1.5,
          2 / (pi * Ns) * (np.log(Ns) + np.euler_gamma + np.log(2) + 1), np.sqrt(2 * pi) / Ns]
for val, th in zip([supS, l2S, supF, l2F], theory):
    assert abs(val[-1] / th[-1] - 1) < 0.01, val[-1] / th[-1]
slope = lambda v: np.polyfit(np.log(Ns), np.log(v), 1)[0]
for v, s in [(supS, -1), (l2S, -1.5), (l2F, -1)]:
    assert abs(slope(v) - s) < 0.2
print("傾き:", [round(float(slope(v)), 3) for v in [supS, l2S, supF, l2F]])
# 直接の和との照合（x=0 で最大）
x = np.linspace(-pi, pi, 4001)
for N in [8, 32]:
    k = np.arange(1, N, 2)
    sig = pi / 2 - 4 / pi * np.sum((1 - k / N) * np.cos(np.multiply.outer(x, k)) / k ** 2, axis=-1)
    i = int(np.log2(N)) - 3
    assert abs(np.abs(sig - np.abs(x)).max() - supF[i]) < 1e-6
    l2num = np.sqrt(np.trapz((sig - np.abs(x)) ** 2, x))
    assert abs(l2num / l2F[i] - 1) < 1e-4

# ---------- 本文の恒等式 ----------
K = np.arange(1, 2_000_001, dtype=float)
assert abs(np.sum(K ** -2) + 1 / K[-1] - pi ** 2 / 6) < 1e-9
assert abs(np.sum(K ** -4) - pi ** 4 / 90) < 1e-12
assert 2 * pi ** 3 / 3 > 2 * pi  # ヴィルティンガー: f=x
# 系: 一様誤差の上界 ||f'||/sqrt(pi n)、f=|x|
for n, e in zip(Ns, supS):
    assert e <= np.sqrt(2 * pi) / np.sqrt(pi * n)

# ---------- 演習 ----------
f2 = lambda x: x ** 2
assert abs(coef(f2, 0) - pi ** 2 / 3) < 1e-10
for k in [1, 2, 5]:
    assert abs(coef(f2, k) - 2 * (-1) ** k / k ** 2) < 1e-10  # A1
assert abs(np.sum((-1) ** (K + 1) / K ** 2) - pi ** 2 / 12) < 1e-9
# A2: 周期4、(0,2)で1、(-2,0)で0
step = lambda x: (x > 0).astype(float)
assert abs(coef(step, 0, -2, 2) - 0.5) < 1e-10
for k in [1, 2, 3, -3]:
    assert abs(coef(step, k, -2, 2) - (1 / (1j * pi * k) if k % 2 else 0)) < 1e-10
assert abs(0.25 + 2 * np.sum(1 / (pi * odd) ** 2) + 2 / (4 * M) / pi ** 2 - 0.5) < 1e-9
# B1: のこぎり波
for n in [50, 500, 5000]:
    k = np.arange(1, n + 1)
    val = np.sum(np.sin(k * pi / n) / k)
    assert abs(val - Si(pi)) < 2 / n
assert abs((Si(pi) - pi / 2) / pi - (G - 1) / 2) < 1e-12
assert abs(coef(lambda x: np.where(x > 0, (pi - x) / 2, (-pi - x) / 2), 3) - 1 / (2j * 3)) < 1e-10
# B3: 熱方程式の減衰（三角波を初期値にして直接確かめる）
ck = np.array([-2 / (pi * k * k) for k in odd[:2000]])
for tt in [0.1, 1.0, 3.0]:
    lhs = np.sum(2 * ck ** 2 * np.exp(-2 * odd[:2000] ** 2 * tt))
    assert lhs <= np.exp(-2 * tt) * np.sum(2 * ck ** 2) * (1 + 1e-12)
# B4: 一様分布（アルファ=sqrt2）
al = np.sqrt(2)
u = (np.arange(1, 200001) * al) % 1
assert abs(np.mean(np.cos(2 * pi * 3 * u))) < 1e-4 and abs(np.mean(u < 0.3) - 0.3) < 1e-4
# C1
assert abs(2 * pi * 2 * np.sum(4 / K[:100000] ** 4) + 2 * pi * (pi ** 2 / 3) ** 2 - 2 * pi ** 5 / 5) < 1e-9
# C2: 楕円（周長 2π に縮める）の面積は π 以下
th = np.linspace(0, 2 * pi, 200001)
for a, b in [(1.3, 0.7), (1.0, 1.0), (2.0, 0.2)]:
    ds = np.sqrt((a * np.sin(th)) ** 2 + (b * np.cos(th)) ** 2)
    L = np.trapz(ds, th)
    area = pi * a * b * (2 * pi / L) ** 2
    assert area <= pi + 1e-9
# C3: MISE の式を、離散分布で全数え上げして確かめる（n=2）
atoms, probs = np.array([0.3, 1.1, -2.0]), np.array([0.2, 0.5, 0.3])
phi = lambda k: np.sum(probs * np.exp(1j * k * atoms))
for k in [0, 1, 4]:
    ev = sum(pa * pb * abs((np.exp(-1j * k * a) + np.exp(-1j * k * b)) / (4 * pi) - phi(-k) / (2 * pi)) ** 2
             for a, pa in zip(atoms, probs) for b, pb in zip(atoms, probs))
    assert abs(ev - (1 - abs(phi(k)) ** 2) / (4 * pi ** 2 * 2)) < 1e-14
print("すべての assert を通過した")

if len(sys.argv) > 1 and sys.argv[1] == "figure":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    x = np.linspace(-0.3, pi, 3000)
    for a in ax:
        a.plot([-0.3, 0, 0, pi], [-1, -1, 1, 1], color="0.6", lw=1, label="$q$")
        a.axhline(G, color="0.4", ls=":", lw=1)
        a.set_xlabel("$x$")
    for n, st in [(7, "--"), (31, "-")]:
        ax[0].plot(x, square_sum(x, (n + 1) // 2), ls=st, lw=1.1, label=f"$S_{{{n}}}q$")
    for N, st in [(8, "--"), (32, "-")]:
        k = np.arange(1, N, 2)
        sig = 4 / pi * np.sum((1 - k / N) * np.sin(np.multiply.outer(x, k)) / k, axis=-1)
        ax[1].plot(x, sig, ls=st, lw=1.1, label=rf"$\sigma_{{{N}}}q$")
    ax[0].set_title("partial sums")
    ax[1].set_title("Fejér means")
    ax[0].set_ylim(-1.35, 1.35)
    for a in ax:
        a.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_partial.pdf", metadata={"CreationDate": None})

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
    for a, vals, ths, title in [(ax[0], (supS, supF), (theory[0], theory[2]), "sup error"),
                                (ax[1], (l2S, l2F), (theory[1], theory[3]), "$L^2$ error")]:
        for v, th_, mk, lab in zip(vals, ths, ["o", "s"], ["$S_N f$", r"$\sigma_N f$"]):
            a.loglog(Ns, v, mk, label=lab, mfc="none")
            a.loglog(Ns, th_, "k-", lw=0.8)
        a.set_title(title)
        a.set_xlabel("$N$")
        a.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_error.pdf", metadata={"CreationDate": None})
    print("figures written")
