"""第9章の数値・恒等式・反例・演習の答えの点検。乱数は使わない。不一致があれば非0で終了する。

`python check_ch09.py figure` で figs/ch09_scheme.pdf も作り直す。証明の代わりではない。

数値実験の合否の基準（実行して結果を見る前に決めた）:
  バーガース方程式、左の値1・右の値0.2（真の衝撃波の速さ0.6）、lambda=dt/dx=0.8、時刻0.8、
  dx=1/50, 1/100, 1/200。衝撃波の位置は、値が (1+0.2)/2 を横切る点（線形補間）。
  (a) ゴドゥノフ法: 位置の誤差は 2dx 以下。L1 誤差は刻みを半分にするごとに 1/1.7 以下。
  (b) 保存形でない風上差分: 3段階のすべてで位置の誤差が 0.02 以上。
      隣り合う刻みの位置の差は 2dx（粗い方）以下（刻みを細かくしても真の位置に近づかない）。
  (c) 左の値1・右の値0: 保存形でない差分は初期値のまま（厳密に一致）。
      ゴドゥノフ法の面積で定めた位置は s*t に丸め誤差（1e-10）で一致。
"""
import pathlib
import sys

import numpy as np
import sympy as sy
from scipy.integrate import quad
from scipy.special import log_ndtr


def close(a, b, tol=1e-7):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


R = sy.Rational
x, t, y = sy.symbols("x t y", real=True)
nu, c, L, h = sy.symbols("nu c L h", positive=True)


def burgers_viscous(u):
    return sy.diff(u, t) + u * sy.diff(u, x) - nu * sy.diff(u, x, 2)


# ---------- 交通の流れ ----------
def Q(r):
    return r * (1 - r)


def speed(f, a, b):
    return (f(b) - f(a)) / (b - a)


close(float(speed(Q, R(1, 5), 1)), -0.2)
assert speed(Q, R(1, 5), 1) * 60 == -12           # 最高速度60km/hなら -12km/h
assert speed(Q, R(3, 10), R(9, 10)) == R(-1, 5)    # 演習A1
assert 1 - 2 * R(3, 10) > 1 - 2 * R(9, 10)
assert speed(Q, R(3, 10), R(9, 10)) * 50 * R(3, 60) == R(-1, 2)
rho = sy.Function("rho")(x, t)
w = 1 - 2 * rho
lhs = sy.diff(w, t) + w * sy.diff(w, x)
assert sy.simplify(lhs + 2 * (sy.diff(rho, t) + sy.diff(Q(rho), x))) == 0

# 交通の流れのエントロピー対応: |w-k'|=2|rho-k|、w の q_{k'} は rho の q_k の2倍
for rv in [R(i, 8) for i in range(9)]:
    for kv in [R(i, 8) for i in range(9)]:
        wv, kw = 1 - 2 * rv, 1 - 2 * kv
        assert abs(wv - kw) == 2 * abs(rv - kv)
        assert sy.sign(wv - kw) * (wv**2 - kw**2) / 2 == 2 * sy.sign(rv - kv) * (Q(rv) - Q(kv))

# 演習B3(3): u=0 では q_k(0)=k|k|/2（k≠0 で 0 でない）
for kv in [R(i, 4) for i in range(-8, 9)]:
    assert sy.sign(-kv) * (0 - kv**2 / 2) == kv * abs(kv) / 2

# ---------- 保存の形 ----------
u = sy.Function("u")(x, t)
r = sy.diff(u, t) + u * sy.diff(u, x)
assert sy.simplify(sy.diff(u**2, t) + sy.diff(R(2, 3) * u**3, x) - 2 * u * r) == 0
assert sy.simplify(sy.diff(u**3, t) + sy.diff(R(3, 4) * u**4, x) - 3 * u**2 * r) == 0
assert speed(lambda v: v**2 * R(1, 2), 1, 0) == R(1, 2)
assert (R(2, 3) * 1) / 1 == R(2, 3)
a_, b_ = sy.symbols("a b")
assert sy.simplify((R(2, 3) * (a_**3 - b_**3)) / (a_**2 - b_**2)
                   - R(2, 3) * (a_**2 + a_ * b_ + b_**2) / (a_ + b_)) == 0
assert R(3, 4) * 1 == R(3, 4)                       # 演習A2

# ---------- 凸性を外した反例（4次の流束） ----------
fq = lambda k: k * (1 - k) * ((k - R(1, 2))**2 - R(1, 16))
k = sy.symbols("k")
assert fq(0) == 0 and fq(1) == 0
assert sy.diff(fq(k), k).subs(k, 0) == R(3, 16)
assert sy.diff(fq(k), k).subs(k, 1) == R(-3, 16)
assert fq(R(1, 2)) == R(-1, 64)
assert sy.diff(fq(k), k, 2).subs(k, R(1, 2)) > 0 and sy.diff(fq(k), k, 2).subs(k, 0) < 0


# クルシュコフの跳びの量 E_k
def E(f, ul, ur, kv):
    s = (f(ur) - f(ul)) / (ur - ul)
    sg = sy.sign
    q = lambda v: sg(v - kv) * (f(v) - f(kv))
    return s * (abs(ur - kv) - abs(ul - kv)) - (q(ur) - q(ul))


assert E(fq, 0, 1, R(1, 2)) < 0
for kk in [R(i, 8) for i in range(-8, 17)]:
    assert E(lambda v: v**2 * R(1, 2), 1, 0, kk) >= 0
    assert E(lambda v: v, 0, 1, kk) == 0            # f(u)=u は両向きで等号
assert E(lambda v: v**2 * R(1, 2), 0, 1, R(1, 2)) == R(-1, 4)
# 凹なエントロピーでは不等式が逆になる
s = R(1, 2)
assert s * (0 - (-R(1, 2))) - (0 - (-R(1, 3))) == R(-1, 12)
assert s * (0 - R(1, 2)) - (0 - R(1, 3)) == R(1, 12)

# ---------- コール・ホップ ----------
w_ = sy.Function("w")(x, t)
uu = -2 * nu * sy.diff(w_, x)
wt = nu * (sy.diff(w_, x, 2) + sy.diff(w_, x)**2)
expr = burgers_viscous(uu)
expr = expr.subs(sy.Derivative(w_, t, x), sy.diff(wt, x)).doit()
expr = expr.subs(sy.Derivative(w_, x, t), sy.diff(wt, x)).doit()
assert sy.simplify(expr) == 0
assert sy.simplify(burgers_viscous(-2 * nu / x)) == 0          # phi=x
assert sy.simplify(burgers_viscous(-x / (1 - t))) == 0         # u0=-x
# 演習A3
phi = 1 + sy.exp(-c * x / (2 * nu) + c**2 * t / (4 * nu))
assert sy.simplify(sy.diff(phi, t) - nu * sy.diff(phi, x, 2)) == 0
ua = sy.simplify(-2 * nu * sy.diff(phi, x) / phi)
ua2 = c / (1 + sy.exp(c * (x - c * t / 2) / (2 * nu)))
for vals in [(0.3, 1.1, 0.2, 1.5), (-0.7, 0.4, 0.05, 2.0)]:
    sub = dict(zip((x, t, nu, c), vals))
    close(float(ua.subs(sub)), float(ua2.subs(sub)))
# 進行波
ul, ur, xi = sy.symbols("ul ur xi", real=True)
am = (ul - ur) / 2
sm = (ul + ur) / 2
U = sm - am * sy.tanh(am * xi / (2 * nu))
assert sy.simplify(nu * sy.diff(U, xi) - (U - ul) * (U - ur) / 2) == 0
assert sy.simplify((ul - ur) / (-sy.diff(U, xi).subs(xi, 0)) - 8 * nu / (ul - ur)) == 0


# リーマン問題の公式（階段の初期値）を数値積分と比べ、nu を小さくする
def u_riemann(xv, tv, a, b, v):
    st = np.sqrt(2 * v * tv)
    Il = -a * (xv - a * tv / 2) / (2 * v) + log_ndtr(-(xv - a * tv) / st)
    Ir = -b * (xv - b * tv / 2) / (2 * v) + log_ndtr((xv - b * tv) / st)
    return b + (a - b) / (1 + np.exp(np.clip(Ir - Il, -700, 700)))


def u_quad(xv, tv, a, b, v):
    G = lambda s_: a * s_ if s_ < 0 else b * s_
    u0 = lambda s_: a if s_ < 0 else b
    W = lambda s_: np.exp(-(xv - s_)**2 / (4 * v * tv) - G(s_) / (2 * v))
    lo, hi = xv - 12, xv + 12
    num = sum(quad(lambda s_: u0(s_) * W(s_), p, q_, limit=200)[0] for p, q_ in ((lo, 0), (0, hi)))
    den = sum(quad(W, p, q_, limit=200)[0] for p, q_ in ((lo, 0), (0, hi)))
    return num / den


for a, b in [(1, 0), (0, 1), (2, -1)]:
    for xv in [-0.4, 0.3, 0.9]:
        close(u_riemann(xv, 1.0, a, b, 0.2), u_quad(xv, 1.0, a, b, 0.2), 1e-6)
close(u_riemann(0.5, 1.0, 1, 0, 0.001), 0.5)
close(u_riemann(0.3, 1.0, 1, 0, 0.001), 1.0, 1e-6)
close(u_riemann(0.7, 1.0, 1, 0, 0.001), 0.0, 1e-6)
close(u_riemann(0.3, 1.0, 0, 1, 1e-4), 0.3, 1e-3)    # 膨張波 x/t
close(u_riemann(0.8, 1.0, 0, 1, 1e-4), 0.8, 1e-3)

# ---------- 膨張波と衝撃波の衝突 ----------
sp = sy.sqrt(2 * L * h * t)
assert sy.simplify(sy.diff(sp, t) - sp / (2 * t)) == 0
ts = 2 * L / h
assert sy.simplify(sp.subs(t, ts) - 2 * L) == 0
assert sy.simplify(L + h * ts / 2 - 2 * L) == 0 and sy.simplify(h * ts - 2 * L) == 0
assert sy.simplify(sp * (sp / t) / 2 - L * h) == 0
assert sy.simplify(h * t * h / 2 + (L + h * t / 2 - h * t) * h - L * h) == 0

# ---------- 演習 B ----------
s1 = sy.sqrt(1 + t)                                  # B1 N波
assert sy.simplify(sy.diff(s1, t) - (s1 / (1 + t)) / 2) == 0
assert sy.simplify(sy.integrate(x / (1 + t), (x, 0, s1)) - R(1, 2)) == 0
# B3: w=min(|x|-t/2,0) の微分
assert speed(lambda v: v**2 * R(1, 2), 0, -1) == R(-1, 2)
assert speed(lambda v: v**2 * R(1, 2), 1, 0) == R(1, 2)
assert E(lambda v: v**2 * R(1, 2), -1, 1, 0) < 0
for kk in [R(i, 4) for i in range(-8, 9)]:
    assert E(lambda v: v**2 * R(1, 2), 0, -1, kk) >= 0 and E(lambda v: v**2 * R(1, 2), 1, 0, kk) >= 0

# ---------- 演習 C1 ----------
sc = t - 2 * sy.sqrt(L * t)
assert sy.simplify(sy.diff(sc, t) - (1 + sc / t) / 2) == 0
assert sy.simplify(sc.subs(t, L) + L) == 0 and sy.simplify(sc.subs(t, 4 * L)) == 0
rho_fan = (1 - x / t) / 2
mass = sy.integrate(rho_fan, (x, sc, t))
assert sy.simplify(mass - L) == 0
for Lv, tv in [(R(1), R(3)), (R(2), R(5))]:
    assert sy.simplify((rho_fan.subs(x, sc) - sy.sqrt(L / t)).subs({L: Lv, t: tv})) == 0
assert 4 * 200 / (60000 / 3600) == 48.0

# ---------- 演習 C2: u_x <= 1/t ----------
for a, b in [(1, 0), (0, 1), (2, -1)]:
    for v in [0.05, 0.3]:
        xs = np.linspace(-2, 3, 2001)
        uv = u_riemann(xs, 0.7, a, b, v)
        assert np.max(np.diff(uv) / np.diff(xs)) <= 1 / 0.7 + 1e-8
        assert uv.max() <= max(a, b) + 1e-12 and uv.min() >= min(a, b) - 1e-12


# ---------- 数値実験 ----------
def godunov_flux(a, b):
    """f(u)=u^2/2（凸、最小点0）のゴドゥノフ流束。"""
    return np.maximum(np.maximum(a, 0.0)**2, np.minimum(b, 0.0)**2) / 2


def run(kind, dx, ul_, ur_, lam=0.8, T=0.8):
    n = int(round(2.0 / dx))
    xc = -0.5 + (np.arange(n) + 0.5) * dx
    U = np.where(xc < 0, ul_, ur_).astype(float)
    steps = int(round(T / (lam * dx)))
    close(steps * lam * dx, T)
    for _ in range(steps):
        ext = np.concatenate(([ul_], U, [ur_]))
        if kind == "god":
            F = godunov_flux(ext[:-1], ext[1:])
            U = U - lam * (F[1:] - F[:-1])
        else:
            U = U - lam * U * (U - ext[:-2])
    return xc, U


def position(xc, U, mid):
    j = np.nonzero(U >= mid)[0][-1]
    return xc[j] + (U[j] - mid) / (U[j] - U[j + 1]) * (xc[j + 1] - xc[j])


rows = []
for dx in (1 / 50, 1 / 100, 1 / 200):
    row = [dx]
    for kind in ("non", "god"):
        xc, U = run(kind, dx, 1.0, 0.2)
        exact = np.where(xc < 0.48, 1.0, 0.2)
        row += [position(xc, U, 0.6), np.sum(np.abs(U - exact)) * dx]
    rows.append(row)
for row in rows:
    print("dx=%.4f non pos=%.4f L1=%.4f | god pos=%.4f L1=%.5f" % tuple(row))
for dx, pn, en, pg, eg in rows:
    assert abs(pg - 0.48) <= 2 * dx
    assert abs(pn - 0.48) >= 0.02
for a, b in zip(rows, rows[1:]):
    assert a[4] / b[4] >= 1.7
    assert abs(a[1] - b[1]) <= 2 * a[0]
# 本文の表の値
for row, shown in zip(rows, [(0.3454, 0.106, 0.4800, 0.0079),
                             (0.3511, 0.103, 0.4800, 0.0039),
                             (0.3539, 0.101, 0.4800, 0.0020)]):
    assert round(row[1], 4) == shown[0] and round(row[3], 4) == shown[2], row
    assert round(row[2], 3) == shown[1] and round(row[4], 4) == shown[3], row

for dx in (1 / 50, 1 / 100, 1 / 200):
    xc, U = run("non", dx, 1.0, 0.0)
    assert np.array_equal(U, np.where(xc < 0, 1.0, 0.0))
    xc, U = run("god", dx, 1.0, 0.0)
    close(-0.5 + np.sum(U) * dx, 0.5 * 0.8, 1e-10)

# ---------- 保存形だがエントロピー解に向かわない流束 ----------
roe = lambda a, b: (a**2 + b**2) / 4 - abs(a + b) / 4 * (b - a)
U = np.where(np.arange(-50, 50) < 0, -1.0, 1.0)
for _ in range(100):
    ext = np.concatenate(([-1.0], U, [1.0]))
    F = roe(ext[:-1], ext[1:])
    assert np.all(F == 0.5)
    U = U - 0.8 * (F[1:] - F[:-1])
assert np.array_equal(U, np.where(np.arange(-50, 50) < 0, -1.0, 1.0))

if len(sys.argv) > 1 and sys.argv[1] == "figure":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, dx in zip(axes, (1 / 50, 1 / 200)):
        ax.plot([0, 0.48, 0.48, 0.8], [1, 1, 0.2, 0.2], "k-", lw=1, label="exact")
        for kind, sty, lab in (("god", "C0o", "conservative"), ("non", "C3x", "non-conservative")):
            xc, U = run(kind, dx, 1.0, 0.2)
            m = (xc > 0.2) & (xc < 0.7)
            ax.plot(xc[m], U[m], sty, ms=3, label=lab)
        ax.set_xlim(0.2, 0.7)
        ax.set_title(r"$\Delta x=1/%d$" % round(1 / dx), fontsize=9)
        ax.set_xlabel("$x$")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("$u$")
    axes[0].legend(fontsize=7, frameon=False, loc="center left")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch09_scheme.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("saved", out.name)

print("check_ch09: OK")
