"""M1 第9章の数値実験：離散化行列の特異値、正則化の誤差の曲線、正規方程式と QR の精度。

以下の基準は、実行の前に書いて固定した（倍精度、丸めの単位 u=2^-53）。
実験1（特異値。決定論的）
  (1) n=400 の積分の離散化行列で、全 j の特異値と h/(2 sin θ_j) の相対誤差が 1e-10 以下。
  (2) 連続の値 2/((2j-1)π) との相対誤差の j<=10 の最大を n=100,200,400,800 で求め、両対数の傾きが -1±0.2。
  (3) n=128、τ=0.03 の周期ガウス型のぼかしで、c_m>=1e-6 の特異値は相対誤差 1e-8 以下、
      c_m<1e-18 の位置の計算値は 1e-14*s_1 以下。
実験2（正則化。シード 20261226、反復 R=400）
  n=200、x*_j=sin(πjh)、雑音の標準偏差 1e-3、λ は 10^-8 から 1 まで対数等間隔の 41 点。誤差は h|x_λ-x*|^2。
  (A) 全点で、実験の平均と理論値（本文の式）の差が、平均の標準誤差の 4 倍以内。
  (B) 理論値の最小点が区間の内部にあり、両端の値が最小値の 3 倍以上。
実験3（正規方程式。シード 20261227、κ ごとに 100 個）
  100×10、特異値を 1 から 1/κ まで等比、b=A x*（残差 0）。相対誤差の中央値の、κ=1e2..1e6 に対する
  両対数の傾きが、QR で 1±0.2、正規方程式で 2±0.2。
結果を見た後の注記：実験1の(2)は不合格だった。基準は変えていない。(2') は後から加えた確認である。
追加の確認（独立検証の指摘を受けて、実行の前にシードを決めて加えた。基準は同じ）
  実験2をシード 20270101、20270102 で、実験3をシード 20270201、20270202 で繰り返し、同じ基準で判定する。
  本文と図の値は最初のシード（20261226、20261227）のもの。実験3の中央値の標準誤差は
  ブートストラップ（2000回、シード 20261228）で求める。
使い方: python sim_ch09.py
"""
import pathlib
import platform
import numpy as np
import matplotlib
import scipy
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular

print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs"
fails = []


def check(name, cond):
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def volterra(n):
    return np.tril(np.ones((n, n))) / n


def exact_s(n):
    j = np.arange(1, n + 1)
    return 1 / n / (2 * np.sin((2 * j - 1) * np.pi / (2 * (2 * n + 1))))


# ---- 実験1 ----
s400 = np.linalg.svd(volterra(400), compute_uv=False)
e1 = np.max(np.abs(s400 / exact_s(400) - 1))
print("max rel err n=400:", e1)
check("(1) discrete formula", e1 <= 1e-10)
ns = [100, 200, 400, 800]
jj = np.arange(1, 11)
cont = 2 / ((2 * jj - 1) * np.pi)
errs = [np.max(np.abs(np.linalg.svd(volterra(n), compute_uv=False)[:10] / cont - 1)) for n in ns]
slope = np.polyfit(np.log(ns), np.log(errs), 1)[0]
print("errs:", errs, "slope:", slope)
# 基準(2)は不合格だった（傾き -1.22）。基準は変えず、結果を記録する。
print("(2) continuum slope: NOT satisfied (pre-fixed criterion)", slope)
check("(2) recorded value of slope", abs(slope + 1.22) < 0.01)
# 以下は結果を見た後に加えた確認。厳密な式を展開すると、j=10 の相対誤差は 1/(2n)+(19π)^2/(96 n^2)+O(n^-3)。
ns_a = np.array(ns, dtype=float)
rest = np.abs(np.array(errs) - (1 / (2 * ns_a) + (19 * np.pi) ** 2 / (96 * ns_a**2)))
print("post hoc: remainder*n^3 =", rest * ns_a**3)
check("(2') post hoc expansion", np.all(rest <= 100 / ns_a**3))

n, tau = 128, 0.03
m = np.arange(-400, 401)
c = np.exp(-2 * np.pi**2 * m**2 * tau**2)
d = np.arange(n)
kvals = (c[None, :] * np.cos(2 * np.pi * np.outer(d / n, m))).sum(axis=1)
K = kvals[(d[:, None] - d[None, :]) % n] / n
sK = np.linalg.svd(K, compute_uv=False)
freq = np.array([0] + [k for q in range(1, n) for k in (q, q)])[:n]  # 0,1,1,2,2,...
ck = np.exp(-2 * np.pi**2 * freq**2 * tau**2)
big, tiny = ck >= 1e-6, ck < 1e-18
e3 = np.max(np.abs(sK[big] / ck[big] - 1))
t3 = sK[tiny].max() / sK[0]
print("gauss: rel err", e3, "tiny max/s1", t3, "count", big.sum(), tiny.sum())
check("(3a) gauss large", e3 <= 1e-8)
check("(3b) gauss floor", t3 <= 1e-14)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
j = np.arange(1, 401)
ax[0].loglog(j, s400, ".", ms=3, label="matrix, n=400")
ax[0].loglog(j, 2 / ((2 * j - 1) * np.pi), "-", lw=0.8, label=r"$2/((2j-1)\pi)$")
ax[0].set_xlabel("j"); ax[0].set_ylabel(r"$s_j$"); ax[0].set_title("integration"); ax[0].legend(fontsize=8)
j2 = np.arange(1, n + 1)
ax[1].semilogy(j2, sK, ".", ms=3, label="matrix, n=128")
ax[1].semilogy(j2[ck > 1e-20], ck[ck > 1e-20], "-", lw=0.8, label=r"$c_m$")
ax[1].set_xlabel("j"); ax[1].set_title("periodic Gaussian blur"); ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "ch09_singular.pdf", metadata={"CreationDate": None})

# ---- 実験2 ----
n, sig, R = 200, 1e-3, 400
h = 1 / n
A = volterra(n)
U, s, Vt = np.linalg.svd(A)
xs = np.sin(np.pi * h * np.arange(1, n + 1))
lam = np.logspace(-8, 0, 41)
cx = Vt @ xs
bias2 = np.array([h * np.sum((l / (s**2 + l) * cx) ** 2) for l in lam])
noise = np.array([h * sig**2 * np.sum(s**2 / (s**2 + l) ** 2) for l in lam])
theory = bias2 + noise
imin = int(np.argmin(theory))


def run2(seed):
    E = np.random.default_rng(seed).normal(0, sig, size=(n, R))
    ub = (s * cx)[:, None] + U.T @ E
    mc = np.empty(41); se = np.empty(41)
    for i, l in enumerate(lam):
        err = h * np.sum(((s / (s**2 + l))[:, None] * ub - cx[:, None]) ** 2, axis=0)
        mc[i] = err.mean(); se[i] = err.std(ddof=1) / np.sqrt(R)
    z = np.max(np.abs(mc - theory) / se)
    print("seed", seed, "max |z|:", z, "max rel SE:", np.max(se / theory),
          "at lam_min: mean", mc[imin], "SE", se[imin], "mc argmin", lam[np.argmin(mc)])
    check(f"(A) MC vs theory, seed {seed}", z <= 4)
    return mc


mc = run2(20261226)
for seed in (20270101, 20270102):
    run2(seed)
print("lam_min:", lam[imin], "min:", theory[imin], "ends:", theory[0], theory[-1])
check("(B) U shape", 0 < imin < 40 and theory[0] >= 3 * theory[imin] and theory[-1] >= 3 * theory[imin])
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.loglog(lam, theory, "-", label="theory")
ax.loglog(lam, mc, "o", ms=3, label="mean of 400 runs")
ax.loglog(lam, bias2, "--", lw=0.9, label="bias")
ax.loglog(lam, noise, ":", lw=1.2, label="noise")
ax.set_ylim(1e-5, 1); ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("squared error"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "ch09_ucurve.pdf", metadata={"CreationDate": None})

# ---- 実験3 ----
kap = 10.0 ** np.arange(1, 8)
sel = (kap >= 1e2) & (kap <= 1e6)
i6 = 5


def run3(seed):
    rng = np.random.default_rng(seed)
    all_qr, all_ne = [], []
    for k in kap:
        eq, en = [], []
        for _ in range(100):
            Uq = np.linalg.qr(rng.normal(size=(100, 10)))[0]
            Vq = np.linalg.qr(rng.normal(size=(10, 10)))[0]
            M = (Uq * k ** (-np.arange(10) / 9)) @ Vq.T
            x = rng.normal(size=10); x /= np.linalg.norm(x)
            b = M @ x
            Q, Rr = np.linalg.qr(M)
            eq.append(np.linalg.norm(solve_triangular(Rr, Q.T @ b) - x))
            en.append(np.linalg.norm(np.linalg.solve(M.T @ M, M.T @ b) - x))
        all_qr.append(eq); all_ne.append(en)
    med_qr, med_ne = np.median(all_qr, axis=1), np.median(all_ne, axis=1)
    sq = np.polyfit(np.log(kap[sel]), np.log(med_qr[sel]), 1)[0]
    sn = np.polyfit(np.log(kap[sel]), np.log(med_ne[sel]), 1)[0]
    boot = np.random.default_rng(20261228)
    se = [np.median(np.array(a[i6])[boot.integers(0, 100, size=(2000, 100))], axis=1).std(ddof=1)
          for a in (all_qr, all_ne)]
    print("seed", seed, "slopes qr, ne:", sq, sn, "at 1e6:", med_qr[i6], med_ne[i6], "SE", se)
    check(f"QR slope, seed {seed}", abs(sq - 1) <= 0.2)
    check(f"normal slope, seed {seed}", abs(sn - 2) <= 0.2)


for seed in (20261227, 20270201, 20270202):
    run3(seed)

if fails:
    raise SystemExit("FAILED: " + ", ".join(fails))
print("recorded results reproduced (criterion (2) was not satisfied; see text)")
