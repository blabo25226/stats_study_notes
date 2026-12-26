"""第12章の本文と解答の数値・恒等式・反例の検算。不一致なら非0で終わる。"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import cumulative_trapezoid, quad
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import minimize

U = lambda x: x**4 / 4 - x**2 / 2
FAIL = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAIL.append(name)


def min_action(b, jac, x0, y, T, n):
    """折れ線の作用（a=単位行列、中点則）を直接最小化する。公式を使わない独立な確認。"""
    x0, y = np.atleast_1d(x0).astype(float), np.atleast_1d(y).astype(float)
    d, dt = x0.size, T / n

    def f(z):
        p = np.vstack([x0, z.reshape(n - 1, d), y])
        mid = (p[1:] + p[:-1]) / 2
        v = np.diff(p, axis=0) / dt - b(mid)
        val = 0.5 * dt * np.sum(v**2)
        jv = np.einsum("kij,ki->kj", jac(mid), v)
        gl = -v - 0.5 * dt * jv
        gr = v - 0.5 * dt * jv
        g = np.zeros_like(p)
        g[:-1] += gl
        g[1:] += gr
        return val, g[1:-1].ravel()

    s = np.linspace(0, 1, n + 1)[1:-1, None]
    r = minimize(f, (x0 + s * (y - x0)).ravel(), jac=True, method="L-BFGS-B",
                 options={"maxiter": 100000, "maxfun": 200000, "ftol": 1e-13, "gtol": 1e-9})
    return r.fun


# 例題12.2
for T, y in [(1.0, 1.0), (3.0, 0.7)]:
    v = min_action(lambda x: -x, lambda x: -np.ones((len(x), 1, 1)), 0.0, y, T, 300)
    check(f"OU finite-time action T={T}", abs(v - y**2 / (1 - np.exp(-2 * T))) < 2e-3)

# 式(12) 二重井戸の準ポテンシャル
bw = lambda x: x - x**3
jw = lambda x: (1 - 3 * x**2)[:, :, None]
for x, ref in [(-2.0, 4.5), (-0.5, 9 / 32), (-1.5, 25 / 32), (0.5, 0.5), (2.0, 5.0)]:
    v = min_action(bw, jw, -1.0, x, 16.0, 640)
    print("     V(-1,%g)=%.4f" % (x, v))
    check(f"double well V(-1,{x})", abs(v - ref) < 0.012 * max(1, ref))

# 例題12.3 回転系（c=2）
A = np.array([[-1.0, -2.0], [2.0, -1.0]])
S = solve_continuous_lyapunov(A, -np.eye(2))
check("rotation Sigma=I/2", np.allclose(S, np.eye(2) / 2))
v = min_action(lambda x: x @ A.T, lambda x: np.tile(A, (len(x), 1, 1)), [0, 0], [1, 0], 8.0, 400)
print("     rotation V=%.4f" % v)
check("rotation V(0,(1,0))=1", abs(v - 1) < 0.01)
s = np.linspace(-15, 0, 200001)
rev = np.exp(s) * np.vstack([np.cos(-2 * s), np.sin(-2 * s)])
M = np.array([[1.0, 2.0], [-2.0, 1.0]])
cost = 0.5 * np.trapz(np.sum((M @ rev - A @ rev) ** 2, axis=0), s)
check("reversed relaxation cost 1+c^2", abs(cost - 5) < 1e-4)
check("reversed path derivative", np.allclose(np.gradient(rev, s, axis=1)[:, 5:-5], (M @ rev)[:, 5:-5], atol=1e-4))

# 演習B2
A2 = np.array([[-1.0, 2.0], [0.0, -1.0]])
S2 = solve_continuous_lyapunov(A2, -np.eye(2))
check("B2 Sigma", np.allclose(S2, [[1.5, 0.5], [0.5, 0.5]]))
x1, x2 = sp.symbols("x1 x2")
V = (x1**2 - 2 * x1 * x2 + 3 * x2**2) / 2
bx = sp.Matrix([-x1 + 2 * x2, -x2])
gV = sp.Matrix([V.diff(x1), V.diff(x2)])
check("B2 HJ", sp.expand(bx.dot(gV) + gV.dot(gV) / 2) == 0)
check("B2 min on x1=1", sp.solve(V.subs(x1, 1).diff(x2), x2) == [sp.Rational(1, 3)] and V.subs({x1: 1, x2: sp.Rational(1, 3)}) == sp.Rational(1, 3))
v = min_action(lambda x: x @ A2.T, lambda x: np.tile(A2, (len(x), 1, 1)), [0, 0], [1, 1 / 3], 12.0, 400)
check("B2 V numeric", abs(v - 1 / 3) < 0.005)

# 反例: 解写像の不連続
for n in [10, 20]:
    t = np.linspace(0, 1, 2_000_001)
    g1 = (np.cos(n**2 * t) - 1) / n
    dg2 = n * np.cos(n**2 * t)
    x3 = np.trapz(g1 * dg2, t)
    check(f"area n={n}", abs(x3 - 0.5) < 2 / n**2 and np.max(np.hypot(g1, np.sin(n**2 * t) / n)) <= 2 / n + 1e-12)

# 演習A1
for k, (phi, dphi, ref) in enumerate([
        (lambda t: t, lambda t: 1.0, 7 / 6),
        (lambda t: np.exp(-t), lambda t: -np.exp(-t), 0.0),
        (lambda t: np.exp(t - 1), lambda t: np.exp(t - 1), 1 - np.exp(-2))]):
    check(f"A1({k+1})", abs(0.5 * quad(lambda t: (dphi(t) + phi(t)) ** 2, 0, 1)[0] - ref) < 1e-10)

# 演習B1
X = sp.symbols("X")
Phi = sp.log(1 + X**2)
check("B1 HJ", sp.simplify(-X * Phi.diff(X) + (1 + X**2) * Phi.diff(X) ** 2 / 2) == 0)
check("B1 values", abs(np.log(2) - 0.6931) < 5e-5 and np.log(2) < np.log(5))

# 演習C2
th = np.linspace(0, 2 * np.pi, 100001)
c, sn = np.cos(th), np.sin(th)
gU = np.vstack([c + c**3, sn])
R = np.array([[0, -1], [1, 0]])
bdotx = np.sum((-gU + R @ gU) * np.vstack([c, sn]), axis=0)
check("C2 inward", bdotx.max() <= -0.5)
check("C2 Vbar=1", abs(np.min(c**2 + sn**2 + c**4 / 2) - 1) < 1e-12)
g1, g2 = x1 + x1**3, x2
bb = sp.Matrix([-g1 - g2, -g2 + g1])
gP = sp.Matrix([2 * g1, 2 * g2])
check("C2 HJ", sp.expand(bb.dot(gP) + gP.dot(gP) / 2) == 0)

# 演習C3: OU の平均脱出時間
def ou_T(eps):
    x = np.linspace(0, 1, 400001)
    inner = cumulative_trapezoid(np.exp(-x**2 / eps), x, initial=0)
    return 2 / eps * np.trapz(np.exp(x**2 / eps) * inner, x)


vals = []
for eps in [0.1, 0.05, 0.02, 0.005]:
    T0 = ou_T(eps)
    d = 0.1
    check(f"C3 bounds eps={eps}", 2 / eps * d * np.exp((1 - d) ** 2 / eps) * np.sqrt(eps) / np.e <= T0 <= 2 / eps * np.exp(1 / eps))
    vals.append(eps * np.log(T0))
print("     C3 eps log T:", np.round(vals, 4))
check("C3 tends to 1", abs(vals[-1] - 1) < 0.02 and abs(vals[-1] - 1) < abs(vals[0] - 1))

# 例題12.4 と反例（井戸が2つ）
check("interval values", np.isclose(2 * (U(-1.5) - U(-1)), 25 / 32) and np.isclose(2 * (U(-0.5) - U(-1)), 9 / 32))
check("interval inward", -1.5 + 1.5**3 > 0 and -0.5 + 0.5**3 < 0)
check("two wells V", np.isclose(2 * (U(-2) - U(-1)), 4.5) and np.isclose(0.5 + 2 * (U(2) - U(1)), 5.0) and U(-1.9) > 1)
for eps in [0.3, 0.2, 0.1]:
    sp_ = lambda y: np.exp(2 * U(y) / eps)
    p = quad(sp_, -2, -1)[0] / (quad(sp_, -2, 0)[0] + quad(sp_, 0, 2)[0])
    print("     P_{-1}(exit at 2), eps=%g: %.6f" % (eps, p))
    check(f"two wells exit prob eps={eps}", abs(p - 0.5) < 0.01)

# 数値実験の節の見積もり
TK = np.sqrt(2) * np.pi * np.exp(1 / (2 * 0.025))
check("TK(0.025)", abs(TK / 2.2e9 - 1) < 0.03)
steps = TK / 0.005 * 4000
check("steps", abs(steps / 1.7e15 - 1) < 0.03 and 190 < steps / 1e8 / 86400 < 210)
check("prefactor", np.isclose(2 * np.pi / np.sqrt(2 * 1), np.sqrt(2) * np.pi))

# 例題：同じ端点を結ぶ2つの道
line = 0.5 * quad(lambda x: (1 - x + x**3) ** 2, -0.5, -0.25)[0]
print("     line cost %.4f, reversed flow %.4f" % (line, 2 * (U(-0.25) - U(-0.5))))
check("two paths", line > 0.20 and np.isclose(2 * (U(-0.25) - U(-0.5)), 81 / 512) and min(1 - x + x**3 for x in np.linspace(-0.5, -0.25, 1001)) >= 1.23)

# 命題（1次元の状態による雑音）：伊藤の公式の2階の項
y = sp.symbols("y")
sig = sp.sqrt(1 + y**2)
check("Lamperti correction", sp.simplify(sp.diff(1 / sig, y) * sig**2 / 2 + sig.diff(y) / 2) == 0)

# 系（定数の拡散行列）の恒等式
am = sp.Matrix([[2, 1], [1, 3]])
vv = sp.Matrix(sp.symbols("v1 v2"))
gg = sp.Matrix(sp.symbols("g1 g2"))
lhs = ((vv + am * gg).T * am.inv() * (vv + am * gg))[0]
rhs = ((vv - am * gg).T * am.inv() * (vv - am * gg))[0] + 4 * vv.dot(gg)
check("metric identity", sp.simplify(lhs - rhs) == 0)

# 脱出の確率を尺度関数で確かめる節
qs = []
for eps in [0.02, 0.01, 0.005, 0.0025]:
    f = lambda x: np.exp(2 * (U(x) - U(-0.5)) / eps)
    num = quad(f, -0.9, -0.8, epsabs=0, limit=200)[0]
    den = quad(f, -0.9, -0.5, epsabs=0, limit=200)[0]
    qs.append(eps * np.log(num / den))
lim = -2 * (U(-0.5) - U(-0.8))
print("     eps log q:", np.round(qs, 4), "limit", round(lim, 4))
check("scale-function exit exponent", abs(qs[-1] - lim) < 0.005 and abs(lim + 0.2164) < 5e-4)
check("values", abs(U(-0.5) + 0.1094) < 5e-5 and abs(U(-0.8) + 0.2176) < 5e-5 and abs(2 * (U(-0.8) - U(-1)) - 0.065) < 5e-4)

# 本文の U の差（12.7.8節）
check("U difference", abs((U(-0.5) - U(-0.8)) - 0.108) < 5e-4)


# 数値実験の節の厳密な値：eps log T、T/T_K、傾き
def exact_T(eps):
    z = np.linspace(-4.0, 1.0, 500001)
    u = U(z)
    inner = cumulative_trapezoid(np.exp(-2 * u / eps), z, initial=0.0)
    m = z >= -1.0
    return 2 / eps * np.trapz(np.exp(2 * u[m] / eps) * inner[m], z[m])


es = np.array([0.25, 0.2, 0.16, 0.125])
Ts = np.array([exact_T(e) for e in es])
ratio = Ts / (np.sqrt(2) * np.pi * np.exp(1 / (2 * es)))
check("eps log T", np.allclose(es * np.log(Ts), [0.929, 0.839, 0.766, 0.703], atol=5e-4, rtol=0))
check("T/TK range", abs(ratio[0] - 1.25) < 5e-3 and abs(ratio[-1] - 1.14) < 5e-3)
check("exact slope", abs(np.polyfit(1 / es, np.log(Ts), 1)[0] - 0.477) < 5e-4)

# 例題の直線の道の下界
check("line lower bound", line >= 0.1875 > 2 * (U(-0.25) - U(-0.5)))


# 演習D1：x=-0.2 から -1 より先に 1 に着く確率
def direct(eps):
    f = lambda y: np.exp(2 * U(y) / eps)
    a = quad(f, -1, -0.2, limit=200)[0]
    return a / (a + quad(f, -0.2, 1, limit=200)[0])


ps = [direct(e) for e in [0.25, 0.125, 0.02, 0.01]]
print("     direct exit prob:", np.round(ps, 4))
check("D1 direct exit", abs(ps[0] - 0.31) < 5e-3 and abs(ps[1] - 0.23) < 5e-3 and ps[3] < 0.005)

print("FAILED:" if FAIL else "all passed", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
