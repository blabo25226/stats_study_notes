"""第10章（非有界作用素）の本文と演習の解答の検算。

使い方:
    PYTHONIOENCODING=utf-8 python check_ch10.py    # 不一致なら非0で終了

乱数は使わない。有限個の格子・点での計算は、極限の主張の証明ではない。証明は本文にある。

数値実験（本文10.11節）の合否基準は、実行する前に次のように固定した。
  (1) N = 50, 100, 200, 400 で、正の固有値の小さい方から4つの相対誤差が、
      N を2倍にするごとに 1/4.5 倍から 1/3.5 倍になる（2次の収束）。
  (2) N = 400 の相対誤差は 1e-3 以下。
  (3) 最小固有値が0となるべき場合（ノイマン、周期）は絶対値 1e-8 以下。
  失敗する設定（先に決めたもの）：ノイマン条件を節点格子で離散化すると、誤差は h の1次
  （N を2倍にすると約 1/2）になる。
"""
import numpy as np
import scipy
from scipy.integrate import quad

PI = np.pi


def ok(name):
    print(f"ok  {name}")


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


# ---------- 冒頭の例、閉でない作用素 ----------
for n in (1, 3, 7):
    norm_ae = np.sqrt(quad(lambda x: abs(2 * PI * n * np.exp(2j * PI * n * x)) ** 2, 0, 1)[0])
    close(norm_ae, 2 * PI * n)
for n in (1, 10, 100):
    v = quad(lambda x: max(0.0, 1 - n * x) ** 2, 0, 1, points=[1 / n])[0]
    close(np.sqrt(v), (3 * n) ** -0.5)
ok("||A e_n|| と ||f_n||_2")

# ---------- H^1 の点の評価と、中間の導関数の不等式（いくつかの関数で） ----------
funcs = [
    (lambda x: np.sin(7 * x), lambda x: 7 * np.cos(7 * x), lambda x: -49 * np.sin(7 * x)),
    (lambda x: np.exp(3 * x), lambda x: 3 * np.exp(3 * x), lambda x: 9 * np.exp(3 * x)),
    (lambda x: x**2 - x, lambda x: 2 * x - 1, lambda x: 2.0 + 0 * x),
    (lambda x: x, lambda x: 1 + 0 * x, lambda x: 0 * x),
]
xs = np.linspace(0, 1, 201)
for u, du, ddu in funcs:
    nu = quad(lambda x: u(x) ** 2, 0, 1)[0]
    nd = quad(lambda x: du(x) ** 2, 0, 1)[0]
    ndd = quad(lambda x: ddu(x) ** 2, 0, 1)[0]
    assert np.max(np.abs(u(xs))) <= np.sqrt(nu) + np.sqrt(nd) + 1e-9
    assert nd <= 162 * nu + 2 * ndd + 1e-9
    assert np.max(np.abs(du(xs))) <= 9 * np.sqrt(nu) + np.sqrt(ndd) + 1e-9
ok("H^1 の点の評価、中間の導関数の不等式")


# ---------- 境界形式の等式 ----------
def ip(f, g):
    re = quad(lambda x: (f(x) * np.conj(g(x))).real, 0, 1)[0]
    im = quad(lambda x: (f(x) * np.conj(g(x))).imag, 0, 1)[0]
    return re + 1j * im


u = lambda x: (1 + 2j) * x**3 + x + 0.5
du = lambda x: 3 * (1 + 2j) * x**2 + 1
ddu = lambda x: 6 * (1 + 2j) * x
v = lambda x: np.exp(1j * x) + x**2
dv = lambda x: 1j * np.exp(1j * x) + 2 * x
ddv = lambda x: -np.exp(1j * x) + 2
lhs = ip(lambda x: -1j * du(x), v) - ip(u, lambda x: -1j * dv(x))
close(lhs, -1j * (u(1) * np.conj(v(1)) - u(0) * np.conj(v(0))))
lhs = ip(lambda x: -ddu(x), v) - ip(u, lambda x: -ddv(x))
br = lambda x: u(x) * np.conj(dv(x)) - du(x) * np.conj(v(x))
close(lhs, br(1) - br(0))
ok("境界形式（1階、2階）")

# C4: u(1)=c u(0), u'(1)=d u'(0) の代入式
for c, d in ((2 + 1j, 0.5 - 0.3j), (2.0, 0.5), (-1.0, -1.0), (1j, 1j)):
    u0, up0, v0, vp0 = 0.3 + 1j, -2.0, 1.1, 0.7j
    u1, up1, v1, vp1 = c * u0, d * up0, c * v0, d * vp0
    full = (u1 * np.conj(vp1) - up1 * np.conj(v1)) - (u0 * np.conj(vp0) - up0 * np.conj(v0))
    short = (c * np.conj(d) - 1) * u0 * np.conj(vp0) - (d * np.conj(c) - 1) * up0 * np.conj(v0)
    close(full, short)
    if abs(c * np.conj(d) - 1) < 1e-12:
        assert abs(full) < 1e-12
ok("演習C4の境界形式")

# ---------- 不足空間の指数関数 ----------
kp, km = (-1 + 1j) / np.sqrt(2), (-1 - 1j) / np.sqrt(2)
close(kp**2, -1j)
close(km**2, 1j)
# -u'' = i u (u = e^{kp x}), -u'' = -i u (u = e^{km x})
close(-kp**2, 1j)
close(-km**2, -1j)
assert kp.real < 0 and km.real < 0
ok("-d2/dx2 の不足空間の指数")

# C3: alpha(theta)
for th in (-3.0, -1.0, 0.0, 0.7, 2.5):
    a = (kp + np.exp(1j * th) * km) / (1 + np.exp(1j * th))
    close(a, (np.tan(th / 2) - 1) / np.sqrt(2))
    al = a.real
    close(2 * np.arctan(1 + np.sqrt(2) * al), th)
ok("演習C3の alpha(theta)")

# A3, A4, B8
close(quad(lambda x: np.exp(-6 * x), 0, np.inf)[0], 1 / 6)
n = np.arange(1, 1000)
close(1 / np.min(np.abs(n**2 * PI**2 - 1j)), 1 / np.sqrt(PI**4 + 1))
assert 1 / np.sqrt(PI**4 + 1) < 1
close(quad(lambda x: x**2, 0, 1)[0], 1 / 3)
close(quad(lambda x: x * 2 * x, 0, 1)[0], 2 / 3)
ok("演習A3, A4, B8 の数値")

# B6: P_theta のレゾルベントの公式
th, z = 1.3, 0.4 + 0.8j
f = lambda t: np.cos(3 * t) + 1j * t


def F(x):
    g = lambda t: np.exp(-1j * z * t) * f(t)
    return quad(lambda t: g(t).real, 0, x)[0] + 1j * quad(lambda t: g(t).imag, 0, x)[0]


u0 = 1j * np.exp(1j * z) * F(1) / (np.exp(1j * th) - np.exp(1j * z))
sol = lambda x: np.exp(1j * z * x) * (u0 + 1j * F(x))
close(sol(1), np.exp(1j * th) * sol(0))
for x in (0.2, 0.5, 0.8):
    h = 1e-5
    d = (sol(x + h) - sol(x - h)) / (2 * h)
    assert abs(-1j * d - z * sol(x) - f(x)) < 1e-6
ok("演習B6の解の公式")

# B3: Volterra の解（z が0でない複素数）
z = 2.0 - 1.5j
rz = np.sqrt(z)
s = lambda y: np.sin(rz * y) / rz


def uv(x):
    g = lambda t: s(x - t) * f(t)
    return -(quad(lambda t: g(t).real, 0, x)[0] + 1j * quad(lambda t: g(t).imag, 0, x)[0])


for x in (0.3, 0.6, 0.9):
    h = 1e-3
    d2 = (uv(x + h) - 2 * uv(x) + uv(x - h)) / h**2
    assert abs(-d2 - z * uv(x) - f(x)) < 1e-4
ok("演習B3の解の公式")

# C6(2)
f6 = lambda t: t**2 + 1


def w(x):
    return -quad(lambda t: np.sinh(x - t) * f6(t), 0, x)[0]


us = lambda x: w(x) - w(1) / np.sinh(1) * np.sinh(x)
close(us(0), 0)
close(us(1), 0)
for x in (0.25, 0.75):
    h = 1e-3
    d2 = (us(x + h) - 2 * us(x) + us(x - h)) / h**2
    assert abs(-d2 + us(x) - f6(x)) < 1e-4
ok("演習C6(2)の解")

# ジョルダン型の反例
for M, zz in ((1.0, 0.5), (10.0, 0.2 + 0.1j), (100.0, -1.0)):
    A = np.array([[0, 0], [M, 0]], dtype=complex)
    R = np.linalg.inv(A - zz * np.eye(2))
    close(np.abs(R - (-np.eye(2) / zz - A / zz**2)).max(), 0)
    assert np.linalg.norm(R, 2) > 1 / abs(zz)
    assert np.linalg.norm(R[:, 0]) >= np.sqrt(abs(zz) ** -2 + M**2 * abs(zz) ** -4) - 1e-9
ok("||R(z)|| > 1/dist の反例")

# 定義域が交わらない例の積分の上界
for q in (0.0, 0.3, 2.0):
    for R0 in (1.0, 4.0):
        val = quad(lambda x: abs(x - q) ** -0.5, -R0, R0, points=[q] if abs(q) < R0 else None)[0]
        assert val <= 4 * np.sqrt(R0) + 1e-7
ok("|x-q|^(-1/2) の積分の上界")


# ---------- 数値実験（基準は冒頭） ----------
def fd(kind, N):
    if kind in ("dirichlet", "neumann_node"):
        h = 1 / (N + 1)
    else:
        h = 1 / N
    T = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    if kind in ("neumann", "neumann_node"):
        T[0, 0] = T[-1, -1] = 1
    if kind == "periodic":
        T[0, -1] = T[-1, 0] = -1
    return np.linalg.eigvalsh(T / h**2), h


exact = {
    "dirichlet": np.array([(k * PI) ** 2 for k in (1, 2, 3, 4)]),
    "neumann": np.array([(k * PI) ** 2 for k in (1, 2, 3, 4)]),
    "periodic": np.array([(2 * PI * k) ** 2 for k in (1, 1, 2, 2)]),
    "neumann_node": np.array([(k * PI) ** 2 for k in (1, 2, 3, 4)]),
}
Ns = (50, 100, 200, 400)
for kind, ex in exact.items():
    errs = []
    for N in Ns:
        ev, h = fd(kind, N)
        if kind == "dirichlet":
            pos = ev[:4]
            closed = np.array([4 / h**2 * np.sin(k * PI * h / 2) ** 2 for k in (1, 2, 3, 4)])
        else:
            assert abs(ev[0]) <= 1e-8
            pos = ev[1:5]
            if kind == "neumann":
                closed = np.array([4 / h**2 * np.sin(k * PI * h / 2) ** 2 for k in (1, 2, 3, 4)])
            elif kind == "neumann_node":
                closed = np.array([4 / h**2 * np.sin(k * PI / (2 * N)) ** 2 for k in (1, 2, 3, 4)])
            else:
                closed = np.array([4 / h**2 * np.sin(PI * k * h) ** 2 for k in (1, 1, 2, 2)])
        assert np.allclose(pos, closed, rtol=1e-8)
        errs.append(np.abs(pos - ex) / ex)
    errs = np.array(errs)
    ratios = errs[:-1] / errs[1:]
    print(f"    {kind}: max rel err at N=400 = {errs[-1].max():.3e}, m=1 = {errs[-1][0]:.3e}, "
          f"ratios {ratios.min():.2f}..{ratios.max():.2f}")
    if kind != "neumann_node":
        assert np.all((ratios >= 3.5) & (ratios <= 4.5))
        assert errs[-1].max() <= 1e-3
    else:
        assert np.all((ratios > 1.8) & (ratios < 2.2))
        assert abs(errs[-1][0] - 0.005) < 0.001
ok("有限差分の固有値（基準(1)〜(3)と、失敗する設定）")

# D2: delta 型の境界条件で境界形式が消える
c = -2.0
u0, um = 1.0 + 2j, 0.3
v0, vm = 0.5j, -1.0
up, vp = um + c * u0, vm + c * v0
form = (u0 * np.conj(vm) - um * np.conj(v0)) - (u0 * np.conj(vp) - up * np.conj(v0))
close(form, 0)
close(quad(lambda x: np.exp(c * abs(x)), -np.inf, np.inf)[0], 2 / abs(c))
ok("演習D2の境界形式")

print(f"numpy {np.__version__}, scipy {scipy.__version__}")

# ---------- 例題の追加分 ----------
# 周期境界条件の解の公式（例題：判定法）
g = lambda t: np.cos(5 * t) + 2 * t
for sgn in (+1, -1):
    I = quad(lambda t: np.exp(-sgn * t) * g(t), 0, 1)[0]
    c0 = 1j * np.exp(sgn) * I / (1 - np.exp(sgn))
    s_ = lambda x: np.exp(sgn * x) * (c0 + 1j * quad(lambda t: np.exp(-sgn * t) * g(t), 0, x)[0])
    close(s_(1), s_(0))
    for x in (0.3, 0.7):
        h = 1e-5
        d = (s_(x + h) - s_(x - h)) / (2 * h)
        assert abs(-1j * d + sgn * 1j * s_(x) - g(x)) < 1e-6
# フォン・ノイマンの公式の例題
close((np.e**2 - 1) / 2, np.e**2 * (1 - np.e**-2) / 2)
for ph in np.linspace(0, 2 * PI, 13):
    r = (np.exp(-1) + np.exp(1j * ph)) / (1 + np.exp(-1) * np.exp(1j * ph))
    close(abs(r), 1)
# グリーン関数
mu = 1.7
G = lambda x, y: np.sinh(mu * min(x, y)) * np.sinh(mu * (1 - max(x, y))) / (mu * np.sinh(mu))
ug = lambda x: quad(lambda y: G(x, y) * g(y), 0, 1, points=[x], epsabs=1e-13)[0]
for x in (0.25, 0.6):
    h = 1e-3
    d2 = (ug(x + h) - 2 * ug(x) + ug(x - h)) / h**2
    assert abs(-d2 + mu**2 * ug(x) - g(x)) < 1e-4
k = np.arange(1, 200001)
series = np.sum(2 * np.sin(k * PI * 0.3) * np.sin(k * PI * 0.8) / ((k * PI) ** 2 + mu**2))
close(G(0.3, 0.8), float(series), 1e-5)
print("ok  追加の例題（周期、フォン・ノイマン、グリーン関数）")
print("ALL OK (追加分)")

# 系10.20 の後の例: 台形の関数 v_n の 2 つのノルム
from scipy.integrate import quad as _quad
for _n in (2, 5, 40):
    _v = lambda x: min(1.0, _n * x, _n * (1 - x))
    _e = _quad(lambda x: (_v(x) - 1) ** 2, 0, 1, points=[1 / _n, 1 - 1 / _n])[0]
    assert abs(_e - 2 / (3 * _n)) < 1e-10
    _d = _n ** 2 * (2 / _n)  # 傾き n の区間が長さ 1/n で 2 つ
    assert _d == 2 * _n
print("ok  台形の関数のノルム")

# 半直線の P_min で、ran(P_min - i) と ran(P_min + i) の違い（定理10.24 の後の例）
_xs = np.linspace(0, 6, 25)
_f = np.exp(-_xs)
_u, _du = 1j * _xs * np.exp(-_xs), 1j * (1 - _xs) * np.exp(-_xs)
assert np.allclose(-1j * _du - 1j * _u, _f)  # (P - i)u = f、u = i x e^{-x} は L^2 の元で u(0)=0
_u, _du = 1j * np.sinh(_xs), 1j * np.cosh(_xs)
assert np.allclose(-1j * _du + 1j * _u, _f)  # (P + i)u = f、u(0)=0 の解は i sinh x（無限大で発散）
# 境界値0の関数 h について、(P + i)h は e^{-x} に直交し、(P - i)h は直交しない
_h, _dh = (lambda x: x * np.exp(-2 * x)), (lambda x: (1 - 2 * x) * np.exp(-2 * x))
for _s, _zero in ((+1, True), (-1, False)):
    # <(P + s i)h, e^{-x}> = i * int(-h' + s h) e^{-x}
    _val = quad(lambda x: (-_dh(x) + _s * _h(x)) * np.exp(-x), 0, np.inf)[0]
    assert (abs(_val) < 1e-10) == _zero
print("ok  半直線の ran(P_min -+ i)")

# 演習C2(3) の例: c = d = e^{i theta} は C4 の条件 c conj(d) = 1 を満たし、共役をとると別の条件になる
for _th in (0.7, 2.0):
    _c = np.exp(1j * _th)
    close(_c * np.conj(_c), 1)
    assert abs(np.conj(_c) - _c) > 0.1
print("ok  演習C2(3) の境界条件の例")

# 演習D1: ロビン条件（alpha = 2）の2つの離散化の誤差の比（セル中心の格子、h = 1/N）
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal
_al = 2.0
_g = lambda k: (_al**2 - k**2) * np.sin(k) + 2 * _al * k * np.cos(k)
_ks = np.linspace(0.1, 9.0, 2000)
_roots = np.array([brentq(_g, a, b) for a, b in zip(_ks[:-1], _ks[1:]) if _g(a) * _g(b) < 0][:3]) ** 2
_rat = {}
for _kind in ("center", "onesided"):
    _err = []
    for _N in (50, 100, 200, 400):
        _hh = 1 / _N
        # 仮想点 u_0 = q u_1
        _q = (1 - _al * _hh / 2) / (1 + _al * _hh / 2) if _kind == "center" else 1 - _al * _hh
        _d = 2 * np.ones(_N)
        _d[0] = _d[-1] = 2 - _q
        _ev = eigh_tridiagonal(_d / _hh**2, -np.ones(_N - 1) / _hh**2,
                               eigvals_only=True, select="i", select_range=(0, 2))
        _err.append(np.abs(_ev - _roots))
    _err = np.array(_err)
    _rat[_kind] = _err[:-1] / _err[1:]
    print(f"    D1 {_kind}: ratios =", np.round(_rat[_kind], 3).tolist())
assert np.all(np.abs(_rat["center"] - 4) < 0.05)
assert abs(_rat["onesided"][0][2] - 1.1) < 0.05 and abs(_rat["onesided"][2][2] - 1.8) < 0.05
assert np.all(np.abs(_rat["onesided"][:, 0] - 2) < 0.05)
print("ok  演習D1 の誤差の比")
