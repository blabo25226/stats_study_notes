"""第9章の検算。本文と解答の恒等式・数値・反例を、別の方法（記号計算、差分、数値積分）で確かめる。
乱数は固定シードで、場を作るためだけに使う。不一致なら assert で非0終了する。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, dblquad

eps0 = 8.8541878128e-12
mu0 = 4e-7 * np.pi
x, y, z, t, c, k, a, b, s = sp.symbols("x y z t c k a b s")
X = (x, y, z)


def curl(F):
    return [sp.diff(F[2], y) - sp.diff(F[1], z), sp.diff(F[0], z) - sp.diff(F[2], x),
            sp.diff(F[1], x) - sp.diff(F[0], y)]


def div(F):
    return sum(sp.diff(F[i], X[i]) for i in range(3))


def cross(a_, b_):
    return [a_[1] * b_[2] - a_[2] * b_[1], a_[2] * b_[0] - a_[0] * b_[2], a_[0] * b_[1] - a_[1] * b_[0]]


def dot(a_, b_):
    return sum(p * q for p, q in zip(a_, b_))


# --- 1. ポインティング、運動量、角運動量の恒等式（任意の関数、c=1/sqrt(mu0 eps0)） ---
e0, m0 = sp.symbols("e0 m0", positive=True)
E = [sp.Function(f"E{i}")(x, y, z, t) for i in range(3)]
B = [sp.Function(f"B{i}")(x, y, z, t) for i in range(3)]
rho = e0 * div(E)
J = [curl(B)[i] / m0 - e0 * sp.diff(E[i], t) for i in range(3)]
u = e0 * dot(E, E) / 2 + dot(B, B) / (2 * m0)
S = [v / m0 for v in cross(E, B)]
g = [e0 * v for v in cross(E, B)]
T = sp.Matrix(3, 3, lambda i, j: e0 * (E[i] * E[j] - int(i == j) * dot(E, E) / 2)
              + (B[i] * B[j] - int(i == j) * dot(B, B) / 2) / m0)
# ファラデーと div B=0 を代入する
rep = {sp.diff(B[i], t): -curl(E)[i] for i in range(3)}
dBz = {sp.diff(B[2], z): -sp.diff(B[0], x) - sp.diff(B[1], y)}


def red(ex):
    return sp.simplify(sp.expand(ex.doit().subs(rep).doit().subs(dBz).doit()))


assert red(sp.diff(u, t) + div(S) + dot(J, E)) == 0
f = [rho * E[i] + cross(J, B)[i] for i in range(3)]
divT = [sum(sp.diff(T[i, j], X[j]) for j in range(3)) for i in range(3)]
for i in range(3):
    assert red(f[i] + sp.diff(g[i], t) - divT[i]) == 0
M = [[sum(sp.LeviCivita(i, j, kk) * X[j] * T[kk, l] for j in range(3) for kk in range(3)) for l in range(3)]
     for i in range(3)]
for i in range(3):
    lhs = cross(X, f)[i] + sp.diff(cross(X, g)[i], t)
    assert red(lhs - sum(sp.diff(M[i][l], X[l]) for l in range(3))) == 0
print("identities ok")

# --- 2. 反例 ---
# div B=0 を外す
Bc = [b * x, 0, 0]
Tc = sp.Matrix(3, 3, lambda i, j: (Bc[i] * Bc[j] - int(i == j) * dot(Bc, Bc) / 2) / m0)
assert [sp.simplify(sum(sp.diff(Tc[i, j], X[j]) for j in range(3))) for i in range(3)] == [b**2 * x / m0, 0, 0]
# 変位電流を外す（エネルギー）
Ec = [a * x * t, 0, 0]
assert sp.diff(e0 * dot(Ec, Ec) / 2, t) == e0 * a**2 * x**2 * t
# 解の存在: div E0=0 を外すと波動方程式の解はマクスウェルの式をみたさない
Ew = x**2 + c**2 * t**2
assert sp.diff(Ew, t, 2) - c**2 * sp.diff(Ew, x, 2) == 0 and sp.diff(Ew, t) == 2 * c**2 * t
# kappa の分散関係（円偏波 B=(cos,..), curl B = lam B）
lam, kap, om = sp.symbols("lam kap omega")
Bp = [0, sp.exp(sp.I * (k * x - om * t)), sp.I * sp.exp(sp.I * (k * x - om * t))]
cB = curl(Bp)
assert all(sp.simplify(cB[i] - k * Bp[i]) == 0 for i in range(3))
res = [sp.diff(Bp[i], t, 2) - c**2 * sum(sp.diff(Bp[i], v, 2) for v in X) + c**2 * kap * curl([sp.diff(q, t) for q in Bp])[i]
       for i in range(3)]
assert sp.simplify(res[1] / Bp[1] + (om**2 + sp.I * c**2 * kap * k * om - c**2 * k**2)) == 0
print("counterexamples ok")

# --- 3. キルヒホッフの公式の場が4本の式をみたす（球面の数値積分と差分） ---
rng = np.random.default_rng(9)
ks = rng.normal(size=(3, 3)) * 0.8
amp = [np.cross(q, rng.normal(size=3)) for q in ks]      # k に直交 → 発散0
amp2 = [np.cross(q, rng.normal(size=3)) for q in ks]
E0 = lambda p: sum(A * np.cos(p @ q + 0.3 * i)[..., None] for i, (q, A) in enumerate(zip(ks, amp)))
B0 = lambda p: sum(A * np.sin(p @ q - 0.5 * i)[..., None] for i, (q, A) in enumerate(zip(ks, amp2)))


def numcurl(F, p, h=1e-4):
    d = [(F(p + h * e) - F(p - h * e)) / (2 * h) for e in np.eye(3)]
    return np.stack([d[1][..., 2] - d[2][..., 1], d[2][..., 0] - d[0][..., 2], d[0][..., 1] - d[1][..., 0]], -1)


cc = 1.3
mu_n, mu_w = np.polynomial.legendre.leggauss(24)
phi = np.linspace(0, 2 * np.pi, 48, endpoint=False)
om_ = np.array([[np.sqrt(1 - m * m) * np.cos(p), np.sqrt(1 - m * m) * np.sin(p), m] for m in mu_n for p in phi])
wt = np.repeat(mu_w, len(phi)) * (2 * np.pi / len(phi))


def W(F, r, tt):
    return tt / (4 * np.pi) * np.tensordot(wt, F(r + cc * tt * om_), axes=1)


def sol(r, tt, h=1e-4):
    Ee = (W(E0, r, tt + h) - W(E0, r, tt - h)) / (2 * h) + W(lambda p: cc**2 * numcurl(B0, p), r, tt)
    Bb = (W(B0, r, tt + h) - W(B0, r, tt - h)) / (2 * h) - W(lambda p: numcurl(E0, p), r, tt)
    return Ee, Bb


r0, t0, h = np.array([0.2, -0.3, 0.4]), 0.7, 2e-3
dt_ = [(sol(r0, t0 + h)[i] - sol(r0, t0 - h)[i]) / (2 * h) for i in range(2)]
d = [[(sol(r0 + h * e, t0)[i] - sol(r0 - h * e, t0)[i]) / (2 * h) for e in np.eye(3)] for i in range(2)]
cu = [np.array([q[1][2] - q[2][1], q[2][0] - q[0][2], q[0][1] - q[1][0]]) for q in d]
assert np.abs(dt_[0] - cc**2 * cu[1]).max() < 1e-4, np.abs(dt_[0] - cc**2 * cu[1]).max()
assert np.abs(dt_[1] + cu[0]).max() < 1e-4
assert all(abs(sum(d[i][j][j] for j in range(3))) < 1e-4 for i in range(2))
assert np.abs(dt_[0]).max() > 0.1
print("kirchhoff ok")

# --- 4. 円錐のエネルギー（右へ進む波と左へ進む波の重ね合わせ、1次元の断面で積分） ---
# E_y = F(x-t)+G(x+t), B_z = F(x-t)-G(x+t) (c=1)。球 |r|<1-t のエネルギーを数値積分
F_ = lambda q: np.exp(-3 * q * q)
G_ = lambda q: np.sin(2 * q) + 0.4


def cone_energy(tt):
    R = 1 - tt
    return quad(lambda q: (F_(q - tt)**2 + G_(q + tt)**2) * np.pi * (R * R - q * q), -R, R)[0]


vals = [cone_energy(q) for q in np.linspace(0, 1, 41)]
assert all(vals[i + 1] <= vals[i] + 1e-12 for i in range(40))
print("cone ok")

# --- 5. 渦のない変位電流: 観測点中心の球殻で0、原点中心の球では a x r*4pi/3 ---
obs = np.array([0.3, 0.2, -0.1])
gradw = lambda p: -2 * p * np.exp(-np.sum(p * p, -1))[..., None]
rr, rw = np.polynomial.legendre.leggauss(200)
for lo, hi in [(0.05, 0.5), (0.5, 3.0)]:
    radii = (hi - lo) / 2 * rr + (hi + lo) / 2
    tot = sum((hi - lo) / 2 * w_ * R**2 * np.tensordot(wt, np.cross(gradw(obs + R * om_), -om_ / R**2), axes=1)
              for R, w_ in zip(radii, rw))
    assert np.abs(tot).max() < 1e-10, tot
# 原点中心の球の中の xi/xi^3 の積分 = 4 pi r/3（z軸上の観測点で2重積分）
zz, Rb = 0.4, 1.0
val = dblquad(lambda mu, q: 2 * np.pi * q * q * (zz - q * mu) / (q * q + zz * zz - 2 * q * zz * mu)**1.5,
              0, Rb, -1, 1, epsabs=1e-9)[0]
assert abs(val - 4 * np.pi * zz / 3) < 1e-5, val
print("biot-savart ok")

# --- 6. 定理9.x: 端に電荷のたまる線分の電流で curl B_J = mu0 eps0 dE/dt ---
I, L = 2.0, 0.7


def Bseg(p):
    nodes, w = np.polynomial.legendre.leggauss(200)
    zs = L * nodes
    out = 0
    for zi, wi in zip(zs, L * w):
        xi = p - np.array([0, 0, zi])
        out = out + wi * np.cross([0, 0, I], xi) / np.linalg.norm(xi)**3
    return mu0 / (4 * np.pi) * out


p0 = np.array([0.5, 0.2, 0.15])
lhs = numcurl(lambda p: Bseg(p), p0, 1e-5)
xp, xm = p0 - np.array([0, 0, L]), p0 + np.array([0, 0, L])
dEdt = I / (4 * np.pi * eps0) * (xp / np.linalg.norm(xp)**3 - xm / np.linalg.norm(xm)**3)
assert np.allclose(lhs, mu0 * eps0 * dEdt, rtol=1e-6)
print("quasi-static ok")

# --- 7. コンデンサー、導線、同軸線 ---
aa, II = 0.1, 1.0
Bgap = lambda q: mu0 * II * q / (2 * np.pi * aa**2)
assert np.isclose(Bgap(0.05), 1e-6) and np.isclose(Bgap(0.1), 2e-6)
for q in (0.02, 0.07):
    K = II * (1 - q**2 / aa**2) / (2 * np.pi * q)
    assert np.isclose(mu0 * II / (2 * np.pi * q) - Bgap(q), mu0 * K)
sig, aw = 5.96e7, 5e-4
R = 1.0 / (sig * np.pi * aw**2)
Bs = mu0 / (2 * np.pi * aw)
Sw = R * Bs / mu0
assert round(R, 4) == 0.0214 and np.isclose(Bs, 4e-4) and round(Sw, 1) == 6.8
assert np.isclose(Sw * 2 * np.pi * aw, R)
aco, bco = 0.3, 1.7
assert np.isclose(quad(lambda q: 1 / (2 * np.pi * q * q * np.log(bco / aco)) * 2 * np.pi * q, aco, bco)[0], 1)
print("wire/coax ok")

# --- 8. 応力: 2電荷、半球、導体 ---
q_, hh = 1.0, 0.8
for sign in (1, -1):
    def Ttot(sr):
        p = np.array([sr, 0, 0.0])
        Ev = sum(qq * (p - np.array([0, 0, zz_])) / np.linalg.norm(p - np.array([0, 0, zz_]))**3
                 for qq, zz_ in ((q_, hh), (sign * q_, -hh))) / (4 * np.pi)
        return Ev[2]**2 - 0.5 * Ev @ Ev
    Fz = -quad(lambda sr: Ttot(sr) * 2 * np.pi * sr, 0, np.inf)[0]
    assert np.isclose(Fz, sign * q_**2 / (4 * np.pi * (2 * hh)**2))
Q, Rr = 1.0, 1.0
ER = Q / (4 * np.pi * Rr**2)
cap = quad(lambda th: ER**2 / 2 * np.cos(th) * 2 * np.pi * Rr**2 * np.sin(th), 0, np.pi / 2)[0]
disk = quad(lambda q: (ER * q / Rr)**2 / 2 * 2 * np.pi * q, 0, Rr)[0]
vol = dblquad(lambda th, r: 3 * Q / (4 * np.pi) * Q * r / (4 * np.pi) * np.cos(th) * 2 * np.pi * r * r * np.sin(th),
              0, 1, 0, np.pi / 2)[0]
assert np.isclose(cap + disk, 3 / (64 * np.pi)) and np.isclose(vol, 3 / (64 * np.pi))
print("stress ok")

# --- 9. 放電の運動量: 平面全体の Ez の積分（点電荷2個を数値積分） ---
dd = 0.3
for zz_, expect in ((0.1, 1.0), (0.5, 0.0), (-0.2, 0.0)):
    fz = lambda q: ((zz_) / (q * q + zz_**2)**1.5 - (zz_ - dd) / (q * q + (zz_ - dd)**2)**1.5) / (4 * np.pi) * 2 * np.pi * q
    assert abs(quad(fz, 0, np.inf)[0] - expect) < 1e-7
print("kick ok")

# --- 10. 円筒の角運動量 ---
Qc, B0c, ac, bc, l = 1e-6, 1.0, 0.05, 0.10, 2.0
Lz = quad(lambda q: q * (-eps0 * Qc / (2 * np.pi * eps0 * l * q) * B0c) * 2 * np.pi * q * l, ac, bc)[0]
assert np.isclose(Lz, -3.75e-9)
mech = quad(lambda B_: Qc * ac * (-ac / 2) - Qc * bc * (-bc / 2), B0c, 0)[0]
assert np.isclose(mech, Lz)
print("cylinder ok")

# --- 11. 演習 ---
assert round(2.0 / (8.85e-12 * np.pi * 0.04) / 1e12, 1) == 1.8
assert np.isclose(mu0 * 2 * 0.10 / (2 * np.pi * 0.2**2), 1e-6) and np.isclose(mu0 * 2 / (2 * np.pi * 0.4), 1e-6)
assert 3.5e1 < 8.85e-12 * 9e12 / 2 < 4.5e1 and 3.5e5 < 1 / (2 * mu0) < 4.5e5
assert round(1.4e3 / 3e8 * 1e6, 1) == 4.7
# C1
It = sp.Function("I")(t)
Qt = sp.Function("Q")(t)
mu, d_ = sp.symbols("mu d", positive=True)
Ez = Qt / (e0 * sp.pi * a**2) + mu * It.diff(t) / (4 * sp.pi) * (s**2 / a**2 - sp.Rational(1, 2))
Bph = mu * It * s / (2 * sp.pi * a**2)
assert sp.simplify(-sp.diff(Ez, s) + sp.diff(Bph, t)) == 0
assert sp.simplify(sp.integrate(e0 * Ez * 2 * sp.pi * s, (s, 0, a)) - Qt) == 0
UB = sp.integrate(Bph**2 / (2 * mu) * 2 * sp.pi * s, (s, 0, a)) * d_
UE = Qt**2 * d_ / (2 * e0 * sp.pi * a**2)
flux = Ez.subs(s, a) * It * d_
assert sp.simplify(flux - (UE + UB).diff(t).subs(Qt.diff(t), It)) == 0
dE = mu * It.diff(t) / (4 * sp.pi) * (s**2 / a**2 - sp.Rational(1, 2))
assert sp.integrate(dE * s, (s, 0, a)) == 0
# B1, B2
V0, Rp, I_ = sp.symbols("V0 Rp I")
assert sp.simplify(-sp.diff((V0 - Rp * I_ * z) * I_, z) - Rp * I_**2) == 0
Bt = sp.Function("B")(t)
ell = sp.symbols("ell")
infl = -(-a * Bt.diff(t) / 2) * Bt / mu * 2 * sp.pi * a * ell
assert sp.simplify(infl - (Bt**2 * sp.pi * a**2 * ell / (2 * mu)).diff(t)) == 0
# B3
E3 = [0, sp.cos(k * (x - c * t)), 0]
B3 = [0, 0, sp.cos(k * (x - c * t)) / c]
assert all(sp.simplify(curl(E3)[i] + sp.diff(B3[i], t)) == 0 for i in range(3))
assert all(sp.simplify(curl(B3)[i] - sp.diff(E3[i], t) / c**2) == 0 for i in range(3))

# --- 12. D1(1): eps0 ∫E1×curl A2 = ∫rho1 A2 をフーリエ空間で（FFT、クーロンゲージの A） ---
N, Lb = 64, 16.0
xs = (np.arange(N) - N / 2) * Lb / N
P = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"))
kk = 2 * np.pi * np.fft.fftfreq(N, Lb / N)
K3 = np.stack(np.meshgrid(kk, kk, kk, indexing="ij"))
K2 = np.sum(K3**2, 0)
K2[0, 0, 0] = 1
rho1 = np.exp(-np.sum(P**2, 0))
rho1h = np.fft.fftn(rho1)
phih = rho1h / K2
phih[0, 0, 0] = 0
Ef = np.real(np.fft.ifftn(-1j * K3 * phih, axes=(1, 2, 3)))
src = np.stack([np.exp(-((P[0] - 1)**2 + P[1]**2 + P[2]**2)) * q for q in (0.3, 1.0, -0.5)])
srch = np.fft.fftn(src, axes=(1, 2, 3))
Ah = (srch - K3 * np.sum(K3 * srch, 0) / K2) / K2
Ah[:, 0, 0, 0] = 0
Af = np.real(np.fft.ifftn(Ah, axes=(1, 2, 3)))
Bf = np.real(np.fft.ifftn(np.cross(1j * K3, Ah, axis=0), axes=(1, 2, 3)))
lhs = np.sum(np.cross(Ef, Bf, axis=0), axis=(1, 2, 3))
rhs = np.sum(rho1 * Af, axis=(1, 2, 3))
assert np.allclose(lhs, rhs, rtol=1e-8, atol=1e-10), (lhs, rhs)
print("exercises ok")
# --- 13. 定理9.3の後の例と反例: J = chi(r) r ---
chi = sp.exp(-(x**2 + y**2 + z**2))           # コンパクト台の代わりに急減少の球対称関数で恒等式を確かめる
Jr = [chi * q for q in X]
assert all(sp.simplify(q) == 0 for q in curl(Jr))            # 勾配の形
assert div(Jr).subs({x: 0, y: 0, z: 0}) == 3
assert sp.simplify(sp.diff(-t * div(Jr), t) + div(Jr)) == 0  # 連続の式
assert sp.simplify(div([-t * q / e0 for q in Jr]) - (-t * div(Jr)) / e0) == 0

# --- 14. 円錐の両端の cu+S.n、命題9.2の反例の半球 ---
eps_s = sp.symbols("eps", positive=True)
Ey_w = sp.Function("f")(x - c * t)
Bz_w = Ey_w / c
mu_s = 1 / (eps_s * c**2)
u_w = eps_s * Ey_w**2 / 2 + Bz_w**2 / (2 * mu_s)
Sx_w = cross([0, Ey_w, 0], [0, 0, Bz_w])[0] / mu_s
for sign_n, expect in ((-1, 0), (1, 2)):      # n = -x, +x の面の c u + S.n
    assert sp.simplify(c * u_w + sign_n * Sx_w - expect * c * u_w) == 0
j_, R_ = 1.7, 0.9
for side, expect in ((1, 2 * np.pi * j_ * R_**3 / 3), (-1, -2 * np.pi * j_ * R_**3 / 3)):
    # S2 (x>0) は外向き、S1 (x<0) は内向き（= 外向きの逆）
    th0, th1 = (0, np.pi / 2) if side == 1 else (np.pi / 2, np.pi)
    val = quad(lambda th: side * j_ * R_ * np.cos(th)**2 * 2 * np.pi * R_**2 * np.sin(th), th0, th1)[0]
    assert np.isclose(val, expect), (val, expect)

# --- 15. 円偏波の例、C1(4) の高次の比、B3 の吸収体 ---
for sg in (1, -1):
    Bh_ = [sp.cos(k * z), -sg * sp.sin(k * z), 0]
    assert all(sp.simplify(curl(Bh_)[i] - sg * k * Bh_[i]) == 0 for i in range(3))
assert sp.integrate((s**2 / a**2 - sp.Rational(1, 2))**2 * 2 * sp.pi * s, (s, 0, a)) == sp.pi * a**2 / 12
w_, Q0, d2 = sp.symbols("w Q0 d", positive=True)
diffE = e0 * (mu * (w_**2 * Q0) / (4 * sp.pi))**2 / 2 * sp.pi * a**2 / 12 * d2
UEmax = Q0**2 * d2 / (2 * e0 * sp.pi * a**2)
assert sp.simplify(diffE / UEmax - (e0 * mu * w_**2 * a**2)**2 / 192) == 0

# --- 16. D1(2): ベクトルポテンシャルと運動量の打ち消し ---
q2s, m = sp.symbols("q2 m")
v2s = sp.symbols("v1:4")
Rn = sp.sqrt(x**2 + y**2 + z**2)
vR = dot(v2s, X)
Apt = [m * q2s / (8 * sp.pi) * (v2s[i] / Rn + vR * X[i] / Rn**3) for i in range(3)]
assert sp.simplify(div(Apt)) == 0
bs = cross(v2s, X)
assert all(sp.simplify(curl(Apt)[i] - m * q2s * bs[i] / (4 * sp.pi * Rn**3)) == 0 for i in range(3))


def Afun(r, v, q):
    n = np.linalg.norm(r)
    return q / (8 * np.pi * n) * (v + (v @ r) * r / n**2)      # mu0 = 1


def numgrad(f, p, h=1e-5):
    return np.array([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in np.eye(3)])


for _ in range(5):
    r1, r2, v1, v2, a1, a2 = rng.normal(size=(6, 3))
    qa, qb = 0.7, -1.3
    e0n = 1.0

    def force(ri, vi, qi, rj, vj, aj, qj, h=1e-5):
        d_ = ri - rj
        coul = qi * qj * d_ / (4 * np.pi * e0n * np.linalg.norm(d_)**3)
        dAdt = (Afun(ri - (rj + vj * h), vj + aj * h, qj) - Afun(ri - (rj - vj * h), vj - aj * h, qj)) / (2 * h)
        J_ = np.array([(Afun(d_ + h * e, vj, qj) - Afun(d_ - h * e, vj, qj)) / (2 * h) for e in np.eye(3)])
        cA = np.array([J_[1, 2] - J_[2, 1], J_[2, 0] - J_[0, 2], J_[0, 1] - J_[1, 0]])
        return coul + qi * (-dAdt + np.cross(vi, cA))

    def Pf(tau):
        x1, x2 = r1 + v1 * tau + a1 * tau**2 / 2, r2 + v2 * tau + a2 * tau**2 / 2
        u1, u2 = v1 + a1 * tau, v2 + a2 * tau
        return qa * Afun(x1 - x2, u2, qb) + qb * Afun(x2 - x1, u1, qa)

    dP = (Pf(1e-5) - Pf(-1e-5)) / 2e-5
    res_ = force(r1, v1, qa, r2, v2, a2, qb) + force(r2, v2, qb, r1, v1, a1, qa) + dP
    assert np.abs(res_).max() < 1e-6, res_
print("review additions ok")
print("ALL OK")
