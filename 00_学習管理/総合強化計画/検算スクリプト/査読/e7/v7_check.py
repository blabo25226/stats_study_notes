# 第三者検証 E7: 修正箇所の独立検算（seed 700801）
import numpy as np, sympy as sp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.integrate import quad

rng = np.random.default_rng(700801)

print("== 1 出生死滅過程 lam=1.5*2^n, mu=2^n ==")
for K in (22, 28):
    n = np.arange(K)
    lam = 1.5 * 2.0**n
    mu = 2.0**n; mu[0] = 0
    Q = np.diag(-(lam + mu)) + np.diag(lam[:-1], 1) + np.diag(mu[1:], -1)
    pi = 0.25 * 0.75**n
    r = pi @ Q
    out = [float(pi @ expm(Q * t) @ np.ones(K)) for t in (1.0, 5.0)]
    print(K, "residual(rel) max", np.max(np.abs(r[:-1]) / (pi * (lam + mu))[:-1]), "mass t=1,5:", out)
# Reuter: sum_n (1/(lam_n pi_n)) sum_{k<=n} pi_k
n = np.arange(60)
pi = 0.25 * 0.75**n
print("Reuter R =", np.sum(np.cumsum(pi) / (1.5 * 2.0**n * pi)))

print("== 2 純出生: 後退方程式 u'=Qu の非零解 u_i(t)=P_i(zeta<=t) ==")
K = 400
lam = np.arange(1, K + 1.0) ** 2
# zeta の分布: u_1(t) = 1 - 2 sum (-1)^{k+1} e^{-k^2 t} (lam=n^2, 1から)
u1 = lambda t: 1 - 2 * sum((-1) ** (k + 1) * np.exp(-k * k * t) for k in range(1, 400))
print("u_1(0.5), u_1(3):", u1(0.5), u1(3.0), "1-u:", 1 - u1(0.5), 1 - u1(3.0))

print("== 3 [M] の恒等式（A が跳ぶ場合） ==")
M = 200000; steps = 6
N = np.zeros(M); A = np.zeros(M); br = np.zeros(M); ang = np.zeros(M); f = np.zeros(M)
for k in range(steps):
    p = np.where(N % 2 == 0, 0.3, 0.6)
    d = (rng.random(M) < p) * 1.0
    br += (d - p) ** 2
    f += d - 2 * p * d + p**2
    ang += (1 - p) * p
    N += d; A += p
print("max|[M]-formula|", np.max(np.abs(br - f)), "E[M]br", br.mean(), "E<M>", ang.mean(),
      "E M^2", ((N - A) ** 2).mean(), "E N", N.mean())

print("== 4 退化ノイズの定常Gauss ==")
A_ = np.diag([1.0, -1.0]); s = np.array([[0.0], [1.0]]); S = np.diag([0, 0.5])
print("Lyapunov residual", np.abs(A_ @ S + S @ A_.T + s @ s.T).max())

print("== 5 反射境界: J.n と d_n p ==")
x = sp.symbols('x'); p = sp.Function('p')(x); a = sp.Function('a')(x)
J = sp.diff(a, x) / 2 * p - sp.diff(a * p, x) / 2
print("b=a'/2 -> J =", sp.simplify(J))
a11, a12, a22, p1, p2, p0, d1, d2, b1, b2 = sp.symbols('a11 a12 a22 p1 p2 p0 d1 d2 b1 b2')
# n=(1,0), an=lambda n <=> a12=0, d=div a
Jn = b1 * p0 - sp.Rational(1, 2) * (d1 * p0 + a11 * p1 + a12 * p2)
print("J.n (a12=0, b1=d1/2) =", sp.simplify(Jn.subs({a12: 0, b1: d1 / 2})), " / a12 残す:", sp.simplify(Jn.subs(b1, d1 / 2)))

print("== 6 陽解法 Scharfetter-Gummel / 中心差分 ==")
B = lambda z: np.where(np.abs(z) < 1e-10, 1 - z / 2, z / np.expm1(np.where(np.abs(z) < 1e-10, 1, z)))
def gen(Phi, D, h, kind="SG"):
    m = len(Phi); G = np.zeros((m, m)); dP = np.diff(Phi)
    for i in range(m - 1):
        if kind == "SG":
            cl, cr = D / h * B(dP[i]), -D / h * B(-dP[i])
        else:  # J=-D(dp + p dPhi), 中心
            cl, cr = D / h * (1 - dP[i] / 2), -D / h * (1 + dP[i] / 2)
        G[i, i] -= cl / h; G[i, i + 1] -= cr / h
        G[i + 1, i] += cl / h; G[i + 1, i + 1] += cr / h
    return G
for D in (0.05, 0.02):
    xg = np.linspace(-2.4, 2.4, 41); h = xg[1] - xg[0]
    Phi = (xg**4 / 4 - xg**2 / 2) / D; G = gen(Phi, D, h); dP = np.diff(Phi)
    d = np.zeros(len(xg)); d[:-1] += B(dP); d[1:] += B(-dP)
    for name, dt in (("h^2/a", h * h / (2 * D)), ("new", h * h / (D * d.max()))):
        T = np.eye(len(xg)) + dt * G
        print(D, "max|dPhi|", round(abs(dP).max(), 2), name, "rho", round(max(abs(np.linalg.eigvals(T))), 4),
              "min entry", round(T.min(), 6), "colsum err", abs(T.sum(0) - 1).max())
    pe = np.exp(-(Phi - Phi.min())); pe /= pe.sum()
    print("   equilibrium residual SG", abs(G @ pe).max(), "central", abs(gen(Phi, D, h, "C") @ pe).max())

print("== 7 準ポテンシャル(1D, -1 から) V=2*int (U')_+ ==")
U = lambda y: y**4 / 4 - y**2 / 2
dU = lambda y: y**3 - y
for xe in (-0.3, 0.0, 0.5, 1.0, 2.0):
    v = 2 * quad(lambda y: max(dU(y), 0), -1, xe, points=[0.0] if xe > 0 else None, limit=200)[0]
    print(xe, "V", round(v, 6), " 2(U(x)-U(-1))", round(2 * (U(xe) - U(-1)), 6))

print("== 8 CIR 2kt<s^2: s(0+)有限, m 有限, 反射で定常 ==")
k, th, sg = 1.0, 0.3, 1.0
al = 2 * k * th / sg**2; be = 2 * k / sg**2
print("s(1)-s(0+)", quad(lambda y: y ** (-al) * np.exp(be * y), 0, 1)[0],
      " m((0,inf))", quad(lambda y: 2 / sg**2 * y ** (al - 1) * np.exp(-be * y), 0, 1)[0]
      + quad(lambda y: 2 / sg**2 * y ** (al - 1) * np.exp(-be * y), 1, np.inf)[0])

print("== 9 加法的ノイズの強次数 dX=sin(X)dt+dW ==")
Mp, Lf = 20000, 12
dWf = rng.normal(0, np.sqrt(2.0**-Lf), (2**Lf, Mp)) if Mp * 2**Lf < 1e8 else None
def em(dW, h):
    y = np.zeros(dW.shape[1]) + 0.5
    for w in dW: y = y + np.sin(y) * h + w
    return y
ref = em(dWf, 2.0**-Lf); hs = []; er = []
for l in (4, 5, 6, 7):
    c = 2 ** (Lf - l); dW = dWf.reshape(2**l, c, Mp).sum(1)
    hs.append(2.0**-l); er.append(np.sqrt(np.mean((em(dW, 2.0**-l) - ref) ** 2)))
print("err", er, "slope", np.polyfit(np.log(hs), np.log(er), 1)[0])
