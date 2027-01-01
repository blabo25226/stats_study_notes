"""第7章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。
本文の式をそのまま写すのでなく、微分方程式の数値解、行列の指数関数、数値積分、差分化した FP 方程式で突き合わせる。"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eig, expm

n_ok = 0


def check(name, a, b, tol=1e-8, rel=False):
    global n_ok
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
    err = np.max(np.abs(a - b))
    if rel:
        err /= max(np.max(np.abs(b)), 1e-300)
    if not err <= tol:
        raise SystemExit(f"NG {name}: err={err:.3e} > {tol}\n{a}\n{b}")
    n_ok += 1


rng = np.random.default_rng(12345)
n = 4
beta = 1.7
E = rng.normal(size=n)
A = rng.normal(size=n)
B = rng.normal(size=n)
K = rng.uniform(0.3, 2, size=(n, n))
K = (K + K.T) / 2
THETA = 0.8


def rates(f, E=E, B=B, K=K):
    """詳細釣り合い。theta で率の作り方を非対称にする。"""
    n = len(E)
    q = np.zeros((n, n))
    for x in range(n):
        for y in range(n):
            if x != y:
                dE = E[y] - E[x]
                th = THETA if x < y else 1 - THETA
                q[x, y] = K[x, y] * np.exp(-beta * dE / 2) * np.exp(beta * f * th * (B[y] - B[x]))
    return q - np.diag(q.sum(1))


def canon(f=0.0):
    p = np.exp(-beta * (E - f * B))
    return p / p.sum()


pi = canon()
Q = rates(0)
h = 1e-5
Q1 = (rates(h) - rates(-h)) / (2 * h)
dA, dB = A - pi @ A, B - pi @ B
for f in (-0.4, 0.3):
    check("M3", canon(f) @ rates(f), 0, 1e-10)
# 補題
check("lem key", pi @ Q1, -beta * (pi * dB) @ Q, 1e-8)
check("lem key DB", pi @ Q1, -beta * pi * (Q @ B), 1e-8)


def C(u, X=dA, Y=dB):
    return pi @ (Y * (expm(u * Q) @ X))


def phi(u):
    return pi @ Q1 @ expm(u * Q) @ A


for u in (0.1, 0.7, 2.0):
    check("Kubo", phi(u), -beta * (C(u + h) - C(u - h)) / (2 * h), 1e-7)
# 時間とともに変わる力：ODE の解と畳み込み、誤差の上界
K1 = max(np.abs((rates(f + h) - rates(f - h)) / (2 * h)).sum(1).max() for f in np.linspace(-0.2, 0.2, 21))
K2 = max(np.abs((rates(f + 1e-4) - 2 * rates(f) + rates(f - 1e-4)) / 1e-8).sum(1).max() for f in np.linspace(-0.2, 0.2, 21))
errs = []
for f1 in (0.1, 0.05):
    force = lambda s: f1 * np.sin(3 * s + 0.4)
    T = 1.5
    sol = solve_ivp(lambda s, p: p @ rates(force(s)), (0, T), pi, rtol=1e-11, atol=1e-13)
    lhs = sol.y[:, -1] @ A - pi @ A
    conv = quad(lambda s: phi(T - s) * force(s), 0, T, limit=200)[0]
    R = abs(lhs - conv)
    check("bound", R <= np.abs(A).max() * (K2 * T / 2 + K1**2 * T**2 / 2) * f1**2, True)
    errs.append(R)
check("O(f^2)", errs[0] / errs[1], 4.0, 0.4)
# 静的な値
integ = quad(phi, 0, 80, limit=400)[0]
check("static", integ, beta * (pi @ (dA * dB)), 1e-7)
check("static canon", integ, (canon(h) @ A - canon(-h) @ A) / (2 * h), 1e-6)
# 切る応答
for f in (0.02, 0.01):
    t = 0.6
    err = abs(canon(f) @ expm(t * Q) @ dA - beta * f * C(t))
    check("off", err < 3 * f**2, True)
# (M4) だけを外す反例
q3 = np.array([[-1.0, 1, 0], [1, -1, 0], [0, 0, 0]])
u3 = np.ones(3) / 3
a3 = np.array([0.0, 0, 1])
d3 = a3 - 1 / 3
check("frozen C", [u3 @ (d3 * (expm(t * q3) @ d3)) for t in (0, 1, 10)], 2 / 9, 1e-12)
# 一般の定常状態（詳細釣り合いなし）
M0, M1 = rng.uniform(0.2, 2, (n, n)), rng.uniform(-1, 1, (n, n))


def qgen(f):
    q = M0 * np.exp(f * M1)
    np.fill_diagonal(q, 0)
    return q - np.diag(q.sum(1))


def stat(q):
    M = q.copy()
    M[:, -1] = 1
    return np.linalg.solve(M.T, np.eye(len(q))[-1])


p0 = stat(qgen(0))
Bs = (np.log(stat(qgen(h))) - np.log(stat(qgen(-h)))) / (2 * h)
G1 = (qgen(h) - qgen(-h)) / (2 * h)
dAn = A - p0 @ A
corr = lambda u: p0 @ (Bs * (expm(u * qgen(0)) @ dAn))
for u in (0.2, 1.0):
    check("Agarwal", p0 @ G1 @ expm(u * qgen(0)) @ A, -(corr(u + h) - corr(u - h)) / (2 * h), 1e-7)


# 感受率、KK、FDT（詳細釣り合いの4状態）
def chi(w, X=A):
    return quad(lambda u: (pi @ Q1 @ expm(u * Q) @ X).real * np.cos(w * u), 0, 60, limit=400)[0] + 1j * quad(
        lambda u: pi @ Q1 @ expm(u * Q) @ X * np.sin(w * u), 0, 60, limit=400)[0]


vals, vecs = eig(Q)
vinv = np.linalg.inv(vecs)


def chi_eig(w, X=A):
    coef = (pi @ Q1 @ vecs) * (vinv @ X)
    return sum(c / (-l - 1j * w) for c, l in zip(coef, vals) if abs(l) > 1e-9)


for w in (0.3, 1.0, 4.0):
    check("chi eig", chi(w), chi_eig(w), 1e-6)
w0 = 1.3
L = 4000.0
kk = (2 / np.pi) * (quad(lambda w: w * chi_eig(w).imag / (w + w0), 0, 4 * w0, weight="cauchy", wvar=w0, limit=400)[0]
                    + quad(lambda w: w * chi_eig(w).imag / (w**2 - w0**2), 4 * w0, L, limit=800)[0])
tail = (2 / np.pi) * chi_eig(L).imag  # chi2 ~ c/w
check("KK", kk + tail, chi_eig(w0).real, 1e-4)
sr = (2 / np.pi) * quad(lambda w: chi_eig(w).imag / w if w > 0 else 0.0, 0, np.inf, limit=400)[0]
check("sum rule", sr, chi_eig(0).real, 1e-6)
for w in (0.4, 2.0):
    S_AB = quad(lambda t: (C(abs(t), dA, dB) if t >= 0 else pi @ (dA * (expm(-t * Q) @ dB))) * np.cos(w * t), -60, 60,
                points=[0], limit=600)[0]
    check("FDT cross", S_AB, 2 / beta / w * chi(w).imag, 1e-6)
    S_AA = 2 * quad(lambda t: C(t, dA, dA) * np.cos(w * t), 0, 60, limit=600)[0]
    coef = (pi * (dA * beta)) @ (-Q)
    check("FDT auto2", S_AA, 2 / beta / w * quad(lambda u: coef @ expm(u * Q) @ A * np.sin(w * u), 0, 60, limit=600)[0], 1e-6)

# ばねと慣性のある粒
m, g, kap, kT = 0.7, 0.9, 2.0, 1.3
M = np.array([[0.0, 1], [-kap / m, -g / m]])
vphi = lambda t: expm(M * t)[0, 0]
for w in (0.5, 1.7, 3.0):
    Sx = 2 * kT / kap * quad(lambda t: vphi(t) * np.cos(w * t), 0, 80, limit=800)[0]
    chix = 1 / (kap - m * w**2 - 1j * g * w)
    check("osc FDT", Sx, 2 * kT / w * chix.imag, 1e-7)
    check("osc S", Sx, 2 * g * kT / ((kap - m * w**2) ** 2 + g**2 * w**2), 1e-7)
    # 反例: S_vx は純虚数で、chi''_vx との式は成り立たない
    Cvx = lambda t: kT / kap * (expm(M * abs(t))[1, 0]) * np.sign(t)
    Svx = 1j * 2 * quad(lambda t: Cvx(t) * np.sin(w * t), 0, 80, limit=800)[0]
    check("Svx", Svx, -1j * w * Sx, 1e-6)
    check("Svx differs", abs(Svx - 2 * kT / w * (-1j * w * chix).imag) > 1e-3, True)
    # 自由な粒の速度
    Sv = 2 * quad(lambda t: kT / m * np.exp(-g * t / m) * np.cos(w * t), 0, 100, limit=800)[0]
    check("free v", Sv, 2 * kT * (1 / (g - 1j * m * w)).real, 1e-7)
# B1: G = -beta dC/dt
for t in (0.3, 1.0, 2.5):
    G = expm(M * t)[0, 1] / m
    check("B1 G", -(vphi(t + h) - vphi(t - h)) / (2 * h) / kap, G, 1e-8)
check("B1 int", quad(lambda t: expm(M * t)[0, 1] / m, 0, 80, limit=600)[0], 1 / kap, 1e-7)

# 過減衰ランジュバン：非線形の U を差分化した FP 方程式（中心差分。詳細釣り合いを保つ作りではない）で解く
mu, kTl = 0.8, 0.9
Dl = mu * kTl
N, Lb = 401, 7.0
x = np.linspace(-Lb, Lb, N)
dx = x[1] - x[0]
Up = x + 0.6 * np.tanh(x)
Bp = 1 + 0.4 * np.cos(x)
Bf = x + 0.4 * np.sin(x)
Af = np.tanh(x - 0.3)


def fp(f):
    drift = mu * (-Up + f * Bp)
    Lm = np.zeros((N, N))
    for i in range(N - 1):  # 面 i+1/2 の流れ J = v (p_i+p_{i+1})/2 - D (p_{i+1}-p_i)/dx
        v = (drift[i] + drift[i + 1]) / 2
        ci, cj = v / 2 + Dl / dx, v / 2 - Dl / dx
        Lm[i, i] -= ci / dx
        Lm[i, i + 1] -= cj / dx
        Lm[i + 1, i] += ci / dx
        Lm[i + 1, i + 1] += cj / dx
    return Lm


L0 = fp(0.0)
U = x**2 / 2 + 0.6 * np.log(np.cosh(x))
ps = np.exp(-U / kTl)
ps /= ps.sum()
f = 1e-3
dBf = Bf - ps @ Bf
t = 0.8
Pp, Pm, P0 = expm(t * fp(f)), expm(t * fp(-f)), expm(t * L0)
# f=0 の差分の定常分布を使う
w_, v_ = np.linalg.eig(L0)
ps_d = np.real(v_[:, np.argmin(np.abs(w_))])
ps_d /= ps_d.sum()
resp = (Af @ (Pp @ ps_d) - Af @ (Pm @ ps_d)) / (2 * f)
dBf = Bf - ps_d @ Bf
dAf = Af - ps_d @ Af
corr = lambda tt: dAf @ (expm(tt * L0) @ (ps_d * dBf))
pred = (corr(0) - corr(t)) / kTl
check("Langevin Kubo", resp, pred, 2e-3, rel=True)

# グリーン・久保
tau, v0, t = 0.7, 1.4, 3.0
Cv = lambda u: v0**2 * np.exp(-abs(u) / tau)
msd = quad(lambda s: quad(lambda r: Cv(r - s), 0, t, points=[s])[0], 0, t)[0]
check("MSD", msd, 2 * v0**2 * tau * (t - tau * (1 - np.exp(-t / tau))), 1e-8)
check("MSD thm", msd, 2 * quad(lambda u: (t - u) * Cv(u), 0, t)[0], 1e-8)
# 輪の上の移動度と拡散係数
Ns, a, k, bta, F = 5, 0.4, 1.3, 2.0, 1e-4


def ring(z, F):
    M = np.zeros((Ns, Ns), complex)
    for i in range(Ns):
        for s in (1, -1):
            r = k * np.exp(s * bta * F * a / 2)
            M[i, (i + s) % Ns] += r * np.exp(z * s)
            M[i, i] -= r
    return M


psi = lambda z: max(np.linalg.eigvals(ring(z, 0)), key=lambda v: v.real).real
hh = 1e-3
var_rate = (psi(hh) - 2 * psi(0) + psi(-hh)) / hh**2
D = a**2 * var_rate / 2
vel = lambda F: a * ((psi_f(hh, F) - psi_f(-hh, F)) / (2 * hh))
psi_f = lambda z, F: max(np.linalg.eigvals(ring(z, F)), key=lambda v: v.real).real
check("Einstein", vel(F) / F, bta * D, 1e-5, rel=True)
# 水中の粒
gam = 6 * np.pi * 1e-3 * 5e-7
kT3 = 1.381e-23 * 300
check("gamma", gam, 9.42e-9, 0.01e-9)
check("D", kT3 / gam, 4.40e-13, 0.005e-13)
check("speed", 1e-12 / gam, 1.06e-4, 0.005e-4)
# チャネルのデバイ緩和
qg, p, lam = 4 * 1.602e-19, 0.2, 1000.0
chi0 = qg**2 * p * (1 - p) / kT3
check("chi0", chi0, 1.59e-17, 0.005e-17)
check("dp", chi0 * 1e-3 / qg, 0.0247, 5e-5)
check("bqV", qg * 1e-3 / kT3, 0.155, 5e-4)
check("charge", chi0 * 1e-3, 1.59e-20, 0.005e-20)
check("peak f", lam / 2 / np.pi, 159, 0.5)
# ナイキスト
S1 = 4 * 1.381e-23 * 300 * 1e4
check("S1", S1, 1.66e-16, 0.005e-16)
check("rms", np.sqrt(1.66e-12), 1.29e-6, 0.005e-6)
R, Cc = 1e6, 1e-11
check("A2 S1", 4 * kT3 * R, 1.657e-14, 0.001e-14)
check("A2 rms", np.sqrt(kT3 / Cc), 2.035e-5, 0.003e-5)
check("A2 f", 1 / (2 * np.pi * R * Cc), 1.592e4, 10)
check("int spec", quad(lambda u: 1 / (1 + u * u), 0, np.inf)[0] * 4 * kT3 * R / (2 * np.pi * R * Cc), kT3 / Cc, 1e-9, rel=True)
# OU の定常分散（Lyapunov）と抵抗の雑音
se = np.sqrt(2 * kT3 * R)
check("OU var", (se / R) ** 2 / (2 / (R * Cc)), Cc * kT3, 1e-9, rel=True)
# chi_qq から同じスペクトル
w = 2 * np.pi * 3e4
chiq = Cc / (1 - 1j * w * R * Cc)
check("circuit FDT", 2 * (2 * kT3 * chiq.imag / w) / Cc**2, 4 * kT3 * R / (1 + (w * R * Cc) ** 2), 1e-9, rel=True)
check("kT/h", kT3 / 6.626e-34, 6.25e12, 0.005e12)
# B2: 時間平均の分散
th, tau = 1.0, 500.0
var = 4 / tau**2 * quad(lambda u: (tau - u) * np.exp(-2 * u / th), 0, tau, limit=400, points=[5])[0]
check("B2", var, 2 * th / tau, 2e-3, rel=True)
check("B2 tau", 2 * 1e-6 / 1e-6, 2.0, 1e-12)
# B3
k = 1.0
for theta in (0.0, 0.3, 1.0):
    for x_ in (1e-2,):
        def p1(x, t=0.7):
            w01, w10 = k * np.exp(theta * x), k * np.exp(-(1 - theta) * x)
            return solve_ivp(lambda s, y: [w01 * (1 - y[0]) - w10 * y[0]], (0, t), [0.5], rtol=1e-12, atol=1e-14).y[0, -1]
        second = (p1(x_) + p1(-x_) - 1) / (2 * x_**2)
        check("B3 2nd", second, (2 * theta - 1) * k * 0.7 * np.exp(-1.4) / 4, 1e-4)
        check("B3 1st", (p1(x_) - p1(-x_)) / (2 * x_), (1 - np.exp(-1.4)) / 4, 1e-4)
# B4: 流れがあるがカノニカル
Eb, Bb = np.array([0.2, -0.3, 0.5]), np.array([1.0, 0.3, -0.2])
cp, cm = 0.9, 0.2


def qb(f, Eb=Eb, cp=cp, cm=cm):
    p = np.exp(-beta * (Eb - f * Bb))
    p /= p.sum()
    q = np.zeros((3, 3))
    for i in range(3):
        q[i, (i + 1) % 3] = cp / p[i]
        q[i, (i - 1) % 3] = cm / p[i]
    return q - np.diag(q.sum(1)), p


q0, p_ = qb(0)
q1 = (qb(h)[0] - qb(-h)[0]) / (2 * h)
Ab = np.array([0.4, 1.0, -0.5])
dAb, dBb = Ab - p_ @ Ab, Bb - p_ @ Bb
cc = lambda u: p_ @ (dBb * (expm(u * q0) @ dAb))
check("B4 Kubo", p_ @ q1 @ expm(0.4 * q0) @ Ab, -beta * (cc(0.4 + h) - cc(0.4 - h)) / (2 * h), 1e-6)
ringQ = np.array([[-1.0, 1, 0], [0, -1, 1], [1, 0, -1]])
P = expm(0.5 * ringQ)
check("B4 asym", abs(P[1, 0] - P[0, 1]) > 0.05, True)
# 駆動した輪
kp, km = 10.0, 1.0


def qr(f, theta=0.5):
    B = np.array([1.0, 0, 0])
    q = np.zeros((3, 3))
    for i in range(3):
        for j, r in (((i + 1) % 3, kp), ((i - 1) % 3, km)):
            q[i, j] = r * np.exp(beta * f * (theta * B[j] - (1 - theta) * B[i]))
    return q - np.diag(q.sum(1))


u3 = np.ones(3) / 3
e0 = np.array([1.0, 0, 0])
a_, b_ = 1.5 * (kp + km), np.sqrt(3) / 2 * (kp - km)
for u in (0.02, 0.1, 0.3):
    qq = (qr(h) - qr(-h)) / (2 * h)
    check("ring phi", u3 @ qq @ expm(u * qr(0)) @ e0, beta / 3 * (kp + km) * np.exp(-a_ * u) * np.cos(b_ * u), 1e-7)
    check("ring C", u3 @ (e0 * (expm(u * qr(0)) @ e0)) - 1 / 9, 2 / 9 * np.exp(-a_ * u) * np.cos(b_ * u), 1e-10)
    # 実際の応答を ODE で（段階的な力）
ft = 1e-4
step = lambda f: solve_ivp(lambda s, p: p @ qr(f), (0, 3), u3, rtol=1e-12, atol=1e-14).y[0, -1]
static = (step(ft) - step(-ft)) / (2 * ft)
check("ring static", static, 2 * beta / 9 * a_**2 / (a_**2 + b_**2), 1e-6)
check("ring ratio", a_**2 / (a_**2 + b_**2), 0.818, 5e-4)
q_th0 = u3 @ (qr(h, 0.2) - qr(-h, 0.2)) / (2 * h)
q_th1 = u3 @ (qr(h, 0.8) - qr(-h, 0.8)) / (2 * h)
check("theta matters", np.abs(q_th0 - q_th1).max() > 0.5, True)
# C1: 一様な上界（M, gamma0 は数値で求めた値）
ts = np.linspace(0, 15, 1501)
gap = min(-v.real for v in np.linalg.eigvals(Q) if abs(v) > 1e-9)
g0 = 0.9 * gap
Z = np.eye(n)[:-1] - np.eye(n)[-1]
Mc = max(1.0, max(np.abs(z @ expm(t * Q)).sum() * np.exp(g0 * t) / np.abs(z).sum() for t in ts for z in
                  [np.eye(n)[i] - np.eye(n)[j] for i in range(n) for j in range(n) if i != j]))
f1 = 0.1
force = lambda s: f1 * np.sign(np.sin(0.9 * s))
sol = solve_ivp(lambda s, y: np.r_[y[:n] @ rates(force(s)), y[n:] @ Q + force(s) * (pi @ Q1)], (0, 20),
                np.r_[pi, np.zeros(n)], rtol=1e-10, atol=1e-13, max_step=0.05)
Rrem = np.abs((sol.y[:n] - pi[:, None] - sol.y[n:]).T @ A).max()
check("C1", Rrem <= np.abs(A).max() * Mc / g0 * (K2 / 2 + Mc * K1**2 / g0) * f1**2, True)
# C2: 輪の上の拡散を差分の跳びで解く
Lr, F, mu, kTc = 2.0, 1.5, 0.7, 1.1
D = mu * kTc
kk_ = 2 * np.pi / Lr
Ng = 300
xx = np.arange(Ng) * Lr / Ng
dx = Lr / Ng
Lg = np.zeros((Ng, Ng))
Lp = np.zeros((Ng, Ng))
for i in range(Ng):
    ip, im = (i + 1) % Ng, (i - 1) % Ng
    for j, s in ((ip, 1), (im, -1)):
        Lg[i, j] += D / dx**2 + s * mu * F / (2 * dx)
        Lp[i, j] += s * mu * (-kk_ * np.sin(kk_ * xx[i])) / (2 * dx)
    Lg[i, i] -= 2 * D / dx**2
u = 0.3
Ac = np.cos(kk_ * xx)
resp = np.ones(Ng) / Ng @ Lp @ expm(u * Lg) @ Ac
phi_ex = mu * kk_**2 / 2 * np.exp(-D * kk_**2 * u) * np.cos(kk_ * mu * F * u)
check("C2 phi", resp, phi_ex, 1e-3, rel=True)
Cr = lambda u: np.mean(Ac * (expm(u * Lg) @ Ac))
diff = -(Cr(u + h) - Cr(u - h)) / (2 * h) / kTc - resp
check("C2 diff", diff, kk_ * mu * F / (2 * kTc) * np.exp(-D * kk_**2 * u) * np.sin(kk_ * mu * F * u), 2e-3, rel=True)
# C3
QA = -beta * (pi * dA) @ Q
chiA = lambda w: sum(c / (-l - 1j * w) for c, l in zip((QA @ vecs) * (vinv @ A), vals) if abs(l) > 1e-9)
check("C3 sum", quad(lambda w: chiA(w).imag / w if w > 0 else 0, 0, np.inf, limit=400)[0], np.pi / 2 * beta * (pi @ dA**2), 1e-6)
check("C3 pos", min(chiA(w).imag for w in (0.01, 0.3, 2, 20)) > 0, True)
# B5
s0, tau = 2.0, 0.3
for w in (0.5, 4.0):
    sig = s0 / (1 - 1j * w * tau)
    reg = 1j * sig / w - 1j * s0 / w
    check("B5", reg, -s0 * tau / (1 - 1j * w * tau), 1e-12)
    g = lambda t: -s0 * np.exp(-t / tau)
    tr = quad(lambda t: g(t) * np.cos(w * t), 0, 60)[0] + 1j * quad(lambda t: g(t) * np.sin(w * t), 0, 60)[0]
    check("B5 causal", reg, tr, 1e-7)
# A3
check("A3 D", (30e-6) ** 2 * 1.0, 9e-10, 1e-15)

# D1: 差の全振動数の積分
for kp_, km_ in ((10.0, 1.0), (2.0, 1.5), (5.0, 1e-9)):
    a2, b2 = 1.5 * (kp_ + km_), np.sqrt(3) / 2 * (kp_ - km_)
    Sf = lambda w: 2 / 9 * (a2 / (a2**2 + (w - b2) ** 2) + a2 / (a2**2 + (w + b2) ** 2))
    X2 = lambda w: a2 / 9 * ((w + b2) / (a2**2 + (w + b2) ** 2) + (w - b2) / (a2**2 + (w - b2) ** 2))
    D1 = quad(lambda w: Sf(w) - 2 * X2(w) / w, 0, np.inf, limit=800)[0] / np.pi
    check("D1", D1, 2 / 9 * b2**2 / (a2**2 + b2**2), 1e-7)

# D1: 一般の theta（qr の theta は本文の率の作り方）
for kp, km in ((10.0, 1.0), (2.0, 5.0), (1.0, 1e-9), (3.0, 1.0)):
    K_, d_ = kp + km, kp - km
    a_, b_ = 1.5 * K_, np.sqrt(3) / 2 * d_
    for th in (0.0, 0.3, 0.5, 1.0):
        q1_ = u3 @ (qr(h, th) - qr(-h, th)) / (2 * h) / beta
        check("D1 piQ1", q1_, np.array([K_, -(1 - th) * kp - th * km, -th * kp - (1 - th) * km]) / 3, 1e-6)
        ph = lambda u: q1_ @ expm(u * qr(0)) @ e0
        check("D1 phi", ph(0.13), 2 / 9 * np.exp(-a_ * 0.13) * (a_ * np.cos(b_ * 0.13) + (1 - 2 * th) * b_ * np.sin(b_ * 0.13)), 1e-6)
        chi0_ = quad(ph, 0, 40 / a_, limit=400)[0]
        check("D1 int", 2 / 9 - chi0_, 4 * th * d_**2 / (9 * (3 * K_**2 + d_**2)), 1e-6)
# 跳びの過程のグリーン・久保：2経路の4状態
ng = 4
pig = rng.uniform(0.5, 2, ng)
pig /= pig.sum()
w0g, dg = np.zeros((2, ng, ng)), np.zeros((2, 2, ng, ng))
for l in range(2):
    S_ = rng.uniform(0.2, 1.5, (ng, ng))
    w0g[l] = (S_ + S_.T) / 2 / pig[:, None]
    np.fill_diagonal(w0g[l], 0)
    for i in range(2):
        D_ = rng.uniform(-1, 1, (ng, ng))
        dg[i, l] = D_ - D_.T


def gen_g(X):
    w = sum(w0g[l] * np.exp((X[0] * dg[0, l] + X[1] * dg[1, l]) / 2) for l in range(2))
    return w - np.diag(w.sum(1))


def flux(X):
    q = gen_g(X)
    M_ = q.copy()
    M_[:, -1] = 1
    p = np.linalg.solve(M_.T, np.eye(ng)[-1])
    return np.array([sum((p[:, None] * w0g[l] * np.exp((X[0] * dg[0, l] + X[1] * dg[1, l]) / 2) * dg[i, l]).sum()
                         for l in range(2)) for i in range(2)])


Qg = gen_g((0, 0))
vg = [sum((w0g[l] * dg[i, l]).sum(1) for l in range(2)) for i in range(2)]
proj = np.outer(np.ones(ng), pig)
for i in range(2):
    for j in range(2):
        Mij = sum((pig[:, None] * w0g[l] * dg[i, l] * dg[j, l]).sum() for l in range(2))
        integ = (pig * vg[i]) @ np.linalg.solve(proj - Qg, vg[j])
        e_ = np.eye(2)[j] * h
        check("GK L", (flux(e_)[i] - flux(-e_)[i]) / (2 * h), Mij / 2 - integ, 1e-7)

print(f"all {n_ok} checks passed")
