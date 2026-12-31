"""第4章の数値、反例、解答を検算する。`python check_ch04.py figure` で図も作る。"""
import pathlib
import sys

import mpmath as mp
import numpy as np
import sympy as sp

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
pi = np.pi


def winding(values):
    """閉曲線の点列が原点を回る回数（偏角の変化 / 2π）。"""
    ang = np.unwrap(np.angle(values))
    return (ang[-1] - ang[0]) / (2 * pi)


def circle(r, a=0, n=200001, turn=1):
    t = np.linspace(0, 2 * pi * turn, n)
    return a + r * np.exp(1j * t)


def near(x, y, tol):
    assert abs(x - y) < tol, (x, y, tol)


# ---- 偏角の原理：例、反例 ----
f = lambda z: (z - 0.5) * (z + 0.4j) / (z - 1.6)
near(winding(f(circle(1))), 2, 1e-9)
z = circle(1)
df = lambda z: 1 / (z - 0.5) + 1 / (z + 0.4j) - 1 / (z - 1.6)
near(np.trapz(df(z), z) / (2j * pi), 2, 1e-7)
near(winding(np.conj(circle(1))), -1, 1e-9)          # conj(z)
near(winding(circle(1)), 1, 1e-9)                     # 円環内の f=z
for eps in (1e-2, 1e-4, 1e-6):                        # f=z-1 の主値
    val = mp.quad(lambda t: 1j * mp.expj(t) / (mp.expj(t) - 1), [eps, mp.pi, 2 * mp.pi - eps])
    near(complex(val / (2j * mp.pi)), 0.5, eps)
# 半円の周の回転数
half = lambda R: np.concatenate([R * np.exp(1j * np.linspace(-pi / 2, pi / 2, 20001)),
                                 1j * np.linspace(R, -R, 20001)])
for b, want in [(1 + 1j, 1), (-1 + 0.2j, 0), (5, 0)]:
    near(winding(half(3) - b), want, 1e-9)

# ---- ルーシェ ----
inside = lambda coeffs, r: int(np.sum(np.abs(np.roots(coeffs)) < r))
p = [1, 0, 0, 0, 3, 1]
assert inside(p, 1) == 1 and inside(p, 2) == 5
assert np.all(np.abs(np.abs(np.roots(p)) - 1) > 1e-3)
assert inside([1, 0, -1], 1 - 1e-9) == 0 and inside([1, 0, 0], 1) == 2   # <= の反例
zz = circle(1)
assert np.max(np.abs(zz**2 - (zz**2 - 1)) - np.abs(zz**2)) < 1e-12
# A1, A2
q = [1, 0, 0, -6, 3]
assert inside(q, 1) == 1 and inside(q, 2) == 4
g = lambda z: z**2 * (z - 1) / ((z + 0.5) ** 3 * (z - 3))
near(winding(g(circle(2))), 0, 1e-9)
# B1
h = half(10)
near(winding(2 - h - np.exp(-h)), 1, 1e-9)
r = mp.findroot(lambda x: x - 2 + mp.exp(-x), 1.8)
assert 0 < r < 2
# B4: 指数関数の部分和の零点は遠ざかる
mins = [min(abs(np.roots([1 / float(mp.factorial(k)) for k in range(n, -1, -1)]))) for n in (5, 10, 20)]
assert mins[0] < mins[1] < mins[2]
# C1: ブラシュケ積で確かめる
B = lambda z: (z - 0.3) / (1 - 0.3 * z) * (z + 0.5j) / (1 - 0.5j * z)
assert np.max(np.abs(np.abs(B(circle(1))) - 1)) < 1e-12
for w in (0, 0.4, -0.2 + 0.7j):
    near(winding(B(circle(1)) - w), 2, 1e-9)

# ---- 局所的なふるまい、C3 ----
z, z0 = sp.symbols("z z0")
assert len(sp.solve(z**2 - sp.Rational(1, 100), z)) == 2
# m=3 の標準形: f = z^3 (1+z), g = z (1+z)^(1/3)
gg = z * (1 + z) ** sp.Rational(1, 3)
assert sp.simplify(gg**3 - z**3 * (1 + z)) == 0 and sp.diff(gg, z).subs(z, 0) == 1
sols = [s for s in np.roots([1, 1, 0, 0, -1e-6]) if abs(s) < 0.1]
assert len(sols) == 3 and min(abs(a - b) for i, a in enumerate(sols) for b in sols[i + 1:]) > 1e-3

# ---- 根の連続性と反例 ----
for t in (-1e-2, -1e-4):
    assert max(np.roots([t, 1, 1]).real) > 0.5 / abs(t)
assert abs(max(np.roots([1e-6, 1, 1]).real) + 1) < 1e-5

# ---- ナイキスト ----
def nyq_W(num, den):
    """(1/2πi)∫ iL'/(1+L) dω を ω=tan(u) で計算。"""
    w = sp.symbols("s")
    L = num(w) / den(w)
    dL = sp.lambdify(w, sp.diff(L, w), "numpy")
    Lf = sp.lambdify(w, L, "numpy")
    u = np.linspace(-pi / 2 + 1e-7, pi / 2 - 1e-7, 400001)
    om = np.tan(u)
    integrand = 1j * dL(1j * om) / (1 + Lf(1j * om)) / np.cos(u) ** 2
    return np.trapz(integrand, u) / (2j * pi)


for K, W in [(4, 0), (12, -2)]:
    near(nyq_W(lambda s: sp.Integer(K), lambda s: (s + 1) ** 3), W, 1e-3)
    rts = np.roots([1, 3, 3, 1 + K])
    assert int(np.sum(rts.real > 0)) == -W
rts = np.roots([1, 3, 3, 9])
assert np.min(np.abs(rts - 1j * np.sqrt(3))) < 1e-9
s, w = sp.symbols("s"), sp.symbols("w", real=True)
L3 = 1 / (1 + sp.I * w) ** 3
assert sp.simplify(sp.expand_complex((1 - sp.I * w) ** 3) - (1 - 3 * w**2 + sp.I * (w**3 - 3 * w))) == 0
assert sp.simplify(L3.subs(w, sp.sqrt(3))) == -sp.Rational(1, 8)
assert sp.diff(w**3 - 3 * w, w).subs(w, sp.sqrt(3)) == 6
# L=s：真にプロパーでないと 1/2
R = 1e4
om = np.tan(np.linspace(-np.arctan(R), np.arctan(R), 100001))
u = np.linspace(-np.arctan(R), np.arctan(R), 100001)
near(np.trapz(1j / (1 + 1j * om) / np.cos(u) ** 2, u) / (2j * pi), 0.5, 1e-3)
# 約分で見えなくなる極
K = sp.symbols("K", positive=True)
P0, C = 1 / (s - 1), K * (s - 1) / (s + 1)
assert sp.simplify(P0 / (1 + P0 * C) - (s + 1) / ((s - 1) * (s + 1 + K))) == 0
# B3
for Kv, W, Z in [(3, 0, 1), (8, 1, 0), (20, -1, 2)]:
    near(nyq_W(lambda s: sp.Integer(Kv), lambda s: (s - 1) * (s + 2) * (s + 3)), W, 1e-3)
    assert int(np.sum(np.roots([1, 4, 1, Kv - 6]).real > 0)) == Z
assert np.min(np.abs(np.roots([1, 4, 1, 0]))) < 1e-12
assert sp.expand((s + 4) * (s**2 + 1) - (s**3 + 4 * s**2 + s + 4)) == 0


# ---- 遅延方程式 ----
def lam_roots(c, K=40):
    """z + c e^{-z} = 0 の根 (z = W_k(-c))。"""
    return [complex(mp.lambertw(-c, k)) for k in range(-K, K + 1)]


def count_contour(c):
    R = c + 1.0
    path = np.concatenate([R * np.exp(1j * np.linspace(-pi / 2, pi / 2, 200001)),
                           1j * np.linspace(R, -R, 200001)])
    return winding(path + c * np.exp(-path))


for c, n in [(0.2, 0), (float(1 / np.e), 0), (1.0, 0), (1.4, 0), (2.0, 2), (5.0, 2), (7.5, 2), (8.0, 4), (15.0, 6)]:
    zs = lam_roots(c)
    assert sum(1 for x in zs if x.real > 1e-7) == n, (c, n)
    near(count_contour(c), n, 1e-6)
    for x in zs[38:43]:
        near(x + c * np.exp(-x), 0, 1e-9)
# 虚軸の根と実部の微分
for k in range(3):
    ck = pi / 2 + 2 * pi * k
    near(1j * ck + ck * np.exp(-1j * ck), 0, 1e-12)
    zf = lambda c: complex(mp.findroot(lambda z: z + c * mp.exp(-z), mp.mpc(0, ck)))
    d = (zf(ck + 1e-5) - zf(ck - 1e-5)) / 2e-5
    near(d, (ck + 1j) / (1 + ck**2), 1e-6)
# 本文の数値
near(lam_roots(1.0)[40], -0.318 + 1.337j, 1e-3)
near(lam_roots(2.0)[40], 0.173 + 1.674j, 1e-3)
# 最も右の根は 0<c<=1/e で実数
for c in (0.05, 0.2, 0.36, float(1 / np.e)):
    zs = lam_roots(c)
    top = max(zs, key=lambda x: x.real)
    assert abs(top.imag) < 1e-6 and -1 - 1e-6 <= top.real < 0, (c, top)
for c in (0.38, 1.0, 1.5):
    top = max(lam_roots(c), key=lambda x: x.real)
    assert abs(top.imag) > 0.05 and top.real < 0


def simulate(a, h, T):
    """x'=-a x(t-1), 初期関数 1。台形則（刻み h、1/h は整数）。"""
    m = round(1 / h)
    n = round(T / h)
    x = np.ones(n + m + 1)
    for i in range(m, n + m):
        x[i + 1] = x[i] - a * h * (x[i - m] + x[i + 1 - m]) / 2
    return x[m:]


def rate(a, h, T=60):
    x = simulate(a, h, T)
    t = np.arange(len(x)) * h
    mag = np.abs(x)
    pk = np.where((mag[1:-1] >= mag[:-2]) & (mag[1:-1] > mag[2:]))[0] + 1
    pk = pk[t[pk] > 20]
    return np.polyfit(t[pk], np.log(mag[pk]), 1)[0]


for a in (1.0, 1.4, 1.8, 2.0):
    true = max(lam_roots(a), key=lambda x: x.real).real
    for h in (0.02, 0.01, 0.005):
        near(rate(a, h), true, 4e-3)
    assert (true < 0) == (a < pi / 2)
x = simulate(0.2, 0.005, 60)
assert np.all(np.diff(x) <= 1e-15) and np.all(x > 0) and x[-1] < 1e-5   # 振動せず減る
ref = simulate(1.8, 0.000625, 10)[-1]
errs = [abs(simulate(1.8, h, 10)[-1] - ref) for h in (0.02, 0.01, 0.005)]
orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
assert np.all(np.abs(orders - 2) < 0.2), orders

# ---- D1 ----
gam, b = 1.0, 2.0
om = np.sqrt(b**2 - gam**2)
theta = np.arccos(-gam / b)
tau = lambda k: (theta + 2 * pi * k) / om
near(tau(0), 2 * pi / (3 * np.sqrt(3)), 1e-12)


def d1_roots(t):
    return [-gam + complex(mp.lambertw(-b * t * mp.exp(gam * t), k)) / t for k in range(-40, 41)]


for t, n in [(0.9 * tau(0), 0), (1.1 * tau(0), 2), (0.95 * tau(1), 2), (1.05 * tau(1), 4)]:
    assert sum(1 for x in d1_roots(t) if x.real > 1e-7) == n
for k in (0, 1):
    near(1j * om + gam + b * np.exp(-1j * om * tau(k)), 0, 1e-12)
    lam = lambda t: complex(mp.findroot(lambda l: l + gam + b * mp.exp(-l * t), mp.mpc(0, om)))
    d = (lam(tau(k) + 1e-5) - lam(tau(k) - 1e-5)) / 2e-5
    near(d, -(1j * om) * (1j * om + gam) / (1 + tau(k) * (1j * om + gam)), 1e-6)
    near(d.real, om**2 / abs(1 + tau(k) * (gam + 1j * om)) ** 2, 1e-6)


# ---- 境界そのものと前後の根の数（半円板の周で数える） ----
def half_path(R, shift=0.0, n=400001):
    """Re λ > shift の半円板の周（反時計回り）。"""
    return shift + np.concatenate([R * np.exp(1j * np.linspace(-pi / 2, pi / 2, n)),
                                   1j * np.linspace(R, -R, n)])


for n_pts in (200001, 400001):
    for k in range(4):
        ck = pi / 2 + 2 * pi * k
        for c, want in [(ck - 1e-3, 2 * k), (ck + 1e-3, 2 * k + 2)]:
            path = half_path(c + 1, n=n_pts)
            near(winding(path + c * np.exp(-path)), want, 1e-6)
        # 境界：虚軸の2根を除いて数える（直線を Re=1e-3 にずらす）
        path = half_path(ck + 1, 1e-3, n=n_pts)
        near(winding(path + ck * np.exp(-path)), 2 * k, 1e-6)
        zs = lam_roots(ck)
        assert sum(abs(x.real) < 1e-9 for x in zs) == 2
        assert sum(x.real > 1e-7 for x in zs) == 2 * k
        for t, want in [(tau(k) - 1e-3, 2 * k), (tau(k) + 1e-3, 2 * k + 2)]:
            path = half_path(gam + b + 1, n=n_pts)
            near(winding(path + gam + b * np.exp(-path * t)), want, 1e-6)
        path = half_path(gam + b + 1, 1e-3, n=n_pts)
        near(winding(path + gam + b * np.exp(-path * tau(k))), 2 * k, 1e-6)

# ---- c > 1/e の実でない根の存在 ----
g_c = lambda y: y / np.sin(y) * np.exp(-y / np.tan(y))
near(g_c(1e-6), 1 / np.e, 1e-6)
assert np.all(np.diff(g_c(np.linspace(1e-3, pi - 1e-2, 2000))) > 0)
for c in (0.4, 1.0, 2.0, 20.0):
    lo, hi = 1e-6, pi - 1e-9                     # g は増加するので二分法
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g_c(mid) < c else (lo, mid)
    y = lo
    z = -y / np.tan(y) + 1j * y
    near(z + c * np.exp(-z), 0, 1e-9)


# ---- D1(5)：非線形の方程式（ホインの方法） ----
def gene(t, m, T=300):
    h = t / m
    n = round(T / h)
    x = np.full(n + m + 1, 1.1)
    f = lambda y: 2 / (1 + y**4)
    for i in range(m, n + m):
        k1 = -x[i] + f(x[i - m])
        k2 = -(x[i] + h * k1) + f(x[i + 1 - m])
        x[i + 1] = x[i] + h * (k1 + k2) / 2
    x = x[m:]
    s = np.arange(len(x)) * h
    amp = np.abs(x[s >= 250] - 1).max()
    y, s2 = x[s > 200] - 1, s[s > 200]
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    cross = s2[i] - h * y[i] / (y[i + 1] - y[i])
    return amp, np.diff(cross).mean()


assert abs(2 / (1 + 1.0**4) - 1) < 1e-15
for m in (200, 400):
    amp, per = gene(0.9 * tau(0), m)
    assert amp < 2e-6 and abs(per - 3.35) < 0.01
    amp, per = gene(1.1 * tau(0), m)
    assert abs(amp - 0.27) < 0.01 and abs(per - 3.93) < 0.01
near(2 * pi / om, 3.63, 0.005)
print("check_ch04: ok")


# ---- 図 ----
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "mathtext.fontset": "cm"})

    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.9))
    c = circle(1, n=2001)
    ax[0].plot(c.real, c.imag, "k")
    ax[0].plot([0.5, 0], [0, -0.4], "o", color="C0")
    ax[0].plot([1.6], [0], "x", color="C3")
    ax[0].set_title(r"$C_1$, zeros ($\circ$), pole ($\times$)")
    im = f(c)
    ax[1].plot(im.real, im.imag, "C0")
    ax[1].plot([0], [0], "k+", ms=9)
    for i in (150, 650, 1150, 1650):
        ax[1].annotate("", xy=(im[i + 8].real, im[i + 8].imag), xytext=(im[i].real, im[i].imag),
                       arrowprops=dict(arrowstyle="->", color="C0"))
    ax[1].set_title(r"$f\circ C_1$")
    for a in ax:
        a.set_aspect("equal")
        a.axhline(0, lw=0.3, color="gray")
        a.axvline(0, lw=0.3, color="gray")
    fig.tight_layout()
    fig.savefig(FIGS / "ch04_image.pdf")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cs = np.concatenate([np.linspace(0.3, 1 / np.e - 1e-6, 100), np.linspace(1 / np.e + 1e-6, 9, 1200)])
    real = cs < 1 / np.e
    for k in (0, -1, 1, -2):
        zs = np.array([complex(mp.lambertw(-v, k)) for v in cs])
        ax.plot(zs[~real].real, zs[~real].imag, "C0", lw=1.1)
        if k in (0, -1):
            ax.plot(zs[real].real, zs[real].imag, "C1", lw=2)
    for ck in (pi / 2, 5 * pi / 2):
        for sg in (1, -1):
            ax.plot(0, sg * ck, "ko", ms=4)
        ax.text(-0.95, ck + 0.5, r"$c=\pi/2$" if ck < 2 else r"$c=5\pi/2$")
    ax.plot(-1, 0, "s", color="C3", ms=4)
    ax.text(-1.55, -1.7, r"$c=1/e$")
    ax.axvline(0, lw=0.8, color="k")
    ax.axhline(0, lw=0.3, color="gray")
    ax.set_xlim(-3.2, 1.6)
    ax.set_ylim(-11.5, 11.5)
    ax.set_xlabel(r"$\mathrm{Re}\,z$")
    ax.set_ylabel(r"$\mathrm{Im}\,z$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch04_delay.pdf")

    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    om = np.tan(np.linspace(-pi / 2 + 1e-4, pi / 2 - 1e-4, 4001))
    for K, col in ((4, "C0"), (8, "C2"), (12, "C3")):
        L = K / (1 + 1j * om) ** 3
        ax.plot(L.real, L.imag, col, label=f"$K={K}$", lw=1.1)
        ax.plot(K, 0, "o", color=col, ms=3)
        i = 1850
        ax.annotate("", xy=(L[i + 30].real, L[i + 30].imag), xytext=(L[i].real, L[i].imag),
                    arrowprops=dict(arrowstyle="->", color=col))
    ax.plot(-1, 0, "kx", ms=7)
    ax.axhline(0, lw=0.3, color="gray")
    ax.axvline(0, lw=0.3, color="gray")
    ax.set_aspect("equal")
    ax.set_xlim(-3.2, 12.6)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.85), frameon=False)
    ins = ax.inset_axes([1.30, 0.05, 0.55, 0.5])
    for K, col in ((4, "C0"), (8, "C2"), (12, "C3")):
        L = K / (1 + 1j * om) ** 3
        ins.plot(L.real, L.imag, col, lw=1.1)
    ins.plot(-1, 0, "kx", ms=7)
    ins.axhline(0, lw=0.3, color="gray")
    ins.set_xlim(-2, 0.3)
    ins.set_ylim(-0.9, 0.9)
    ins.set_title("near $-1$", fontsize=11)
    ax.set_xlabel(r"$\mathrm{Re}\,L(i\omega)$")
    ax.set_ylabel(r"$\mathrm{Im}\,L(i\omega)$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch04_nyquist.pdf", bbox_inches="tight")


if len(sys.argv) > 1 and sys.argv[1] == "figure":
    figures()
    print("figures written")
