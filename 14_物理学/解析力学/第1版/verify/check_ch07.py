"""第7章の本文・解答の式と数値を、本文の導き方とは別の方法で確かめる。不一致なら非0で終わる。"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize_scalar

X = np.array([1.0, 0, 0])
Y = np.array([0, 1.0, 0])
Z = np.array([0, 0, 1.0])


def hat(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def vee(A):
    return np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]]) / 2


def Rz(a):
    return expm(a * hat(Z))


def Rx(a):
    return expm(a * hat(X))


def Reul(q):
    return Rz(q[0]) @ Rx(q[1]) @ Rz(q[2])


def close(a, b, tol=1e-8):
    assert np.allclose(a, b, rtol=tol, atol=tol), (a, b)


def ivp(f, T, y0, **kw):
    s = solve_ivp(f, (0, T), y0, method="DOP853", rtol=1e-11, atol=1e-12, **kw)
    assert s.success
    return s


# ---- オイラー角の角速度（差分で R^T dR/dt を作る） ----
rng = np.random.default_rng(7)
for _ in range(5):
    q = rng.uniform(0.3, 2.5, 3)
    v = rng.uniform(-1, 1, 3)
    h = 1e-5
    W = vee(Reul(q).T @ (Reul(q + h * v) - Reul(q - h * v)) / (2 * h))
    ph, th, ps = q
    want = [v[0] * np.sin(th) * np.sin(ps) + v[1] * np.cos(ps),
            v[0] * np.sin(th) * np.cos(ps) - v[1] * np.sin(ps),
            v[0] * np.cos(th) + v[2]]
    close(W, want, 1e-7)
    close(Reul(q).T @ Z, [np.sin(th) * np.sin(ps), np.sin(th) * np.cos(ps), np.cos(th)])

# 非可換と、ループ積分（R を実際にたどって角速度を足し上げる）
close(Rz(np.pi / 2) @ Rx(np.pi / 2) @ Y, Z)
close(Rx(np.pi / 2) @ Rz(np.pi / 2) @ Y, -X)


def loop_integral(a, t1, t2, n=400):
    pts = [(0, t1), (a, t1), (a, t2), (0, t2), (0, t1)]
    tot = 0.0
    for p, q in zip(pts, pts[1:]):
        for k in range(n):
            s0, s1 = k / n, (k + 1) / n
            R0 = Reul((*(np.array(p) + s0 * (np.array(q) - p)), 0))
            R1 = Reul((*(np.array(p) + s1 * (np.array(q) - p)), 0))
            A = R0.T @ R1
            ang = np.arccos(np.clip((np.trace(A) - 1) / 2, -1, 1))
            w = vee(A)
            nw = np.linalg.norm(w)
            if nw > 0:
                tot += ang * w[2] / nw
    return tot


close(loop_integral(np.pi / 2, np.pi / 3, np.pi / 2), np.pi / 4, 1e-4)
close(loop_integral(np.pi, np.pi / 3, np.pi / 2), np.pi / 2, 1e-4)
I123 = np.array([1.0, 2.0, 3.0])
close(-np.cross([1, 1, 0], I123 * [1, 1, 0]), [0, 0, -1])

# ---- 作用の停留：重力の中の非対称な剛体の解に、任意の変分を加える ----
Is = np.array([1.0, 1.7, 2.4])
chi = np.array([0.3, -0.2, 0.8])  # 支点から重心への向き（mgl を含む）


def rhs_body(t, y):
    R = y[:9].reshape(3, 3)
    W = y[9:]
    g = R.T @ Z
    N = np.cross(g, chi)  # N は dU(R exp(e a)) = -N.a から
    dW = (N - np.cross(W, Is * W)) / Is
    return np.concatenate([(R @ hat(W)).ravel(), dW])


T = 2.0
sol = ivp(rhs_body, T, np.concatenate([Rx(0.5).ravel(), [0.4, -0.3, 1.1]]), dense_output=True)


def action(eps):
    ts, ws = np.polynomial.legendre.leggauss(80)
    ts = (ts + 1) * T / 2
    ws = ws * T / 2
    tot = 0
    for t, w in zip(ts, ws):
        def R(s):
            y = sol.sol(s)
            eta = np.sin(np.pi * s / T) * np.array([1.0, -2.0, 0.5])
            return y[:9].reshape(3, 3) @ expm(eps * hat(eta))
        h = 1e-5
        W = vee(R(t).T @ (R(t + h) - R(t - h)) / (2 * h))
        tot += w * (0.5 * W @ (Is * W) - chi @ R(t).T @ Z)
    return tot


dS = (action(1e-4) - action(-1e-4)) / 2e-4
assert abs(dS) < 2e-5, dS
# 負の対照：Ω×IΩ を落とすと停留しない
sol_ok = sol


def rhs_bad(t, y):
    R = y[:9].reshape(3, 3)
    return np.concatenate([(R @ hat(y[9:])).ravel(), np.cross(R.T @ Z, chi) / Is])


sol = ivp(rhs_bad, T, np.concatenate([Rx(0.5).ravel(), [0.4, -0.3, 1.1]]), dense_output=True)
assert abs((action(1e-4) - action(-1e-4)) / 2e-4) > 1e-2
sol = sol_ok

# ---- 裏返りの解の形が3本のオイラー方程式をみたす（記号計算） ----
I1, I2, I3, A, B, c = sp.symbols("I1 I2 I3 A B c", positive=True)
a1 = sp.sqrt(I2 * (I3 - I2) / (I1 * (I3 - I1)))
a3 = sp.sqrt(I2 * (I2 - I1) / (I3 * (I3 - I1)))
mu = sp.sqrt((I3 - I2) * (I2 - I1) / (I1 * I3))
x = sp.symbols("x")
root = sp.sqrt(B - A * sp.sin(x)**2)
W = [a1 * sp.sqrt(A) * sp.cos(x), sp.sqrt(A) * sp.sin(x), a3 * root]
xdot = mu * root
Iv = [I1, I2, I3]
vals = {I1: 1.3, I2: 2.1, I3: 3.7, A: 0.7, B: 1.9, x: 0.83}
for k in range(3):
    i, j = (k + 1) % 3, (k + 2) % 3
    r = Iv[k] * sp.diff(W[k], x) * xdot - (Iv[i] - Iv[j]) * W[i] * W[j]
    assert abs(float(r.subs(vals))) < 1e-12, k

# ---- 摩擦のモデル：上界 ----
c_, M0 = 0.7, np.array([0.5, 0.3, 1.0])
m0sq = M0 @ M0
K0 = 0.5 * (M0**2 / I123).sum()
assert 2 * K0 < m0sq / I123[1]
s = ivp(lambda t, M: np.cross(M, M / I123) + c_ * np.cross(M, np.cross(M, M / I123)), 40, M0,
        t_eval=np.linspace(0, 40, 400))
V = 0.5 * (s.y**2 / I123[:, None]).sum(0) - m0sq / (2 * I123[2])
bound = V[0] * np.exp(-2 * c_ * (m0sq / I123[1] - 2 * K0) * s.t)
assert np.all(V <= bound + 1e-10)
close(s.y[:, -1], [0, 0, np.sqrt(m0sq)], 1e-5)

# ---- 慣性モーメント（中点則の体積積分）と、本・箱の数値 ----


def box(m, a, b, c, n=60):
    g = [(np.arange(n) + 0.5) / n * L - L / 2 for L in (a, b, c)]
    x2, y2, z2 = [(v**2).mean() for v in g]
    return np.array([m * (y2 + z2), m * (x2 + z2), m * (x2 + y2)])


book = box(0.50, 0.21, 0.15, 0.03)
close(book, [9.75e-4, 1.875e-3, 2.775e-3], 1e-3)
mu2 = (2.775 - 1.875) * (1.875 - 0.975) / (0.975 * 2.775)
lam = np.sqrt(mu2) * 4 * np.pi
assert abs(np.sqrt(mu2) - 0.547) < 5e-4 and abs(lam - 6.88) < 5e-3
assert abs(np.exp(lam) / 970 - 1) < 0.02
J = np.zeros((3, 3))
w = np.array([0, 4 * np.pi, 0])
for k in range(3):
    e = np.eye(3)[k] * 1e-6
    f = lambda W: -np.cross(W, book * W) / book
    J[:, k] = (f(w + e) - f(w - e)) / 2e-6
close(max(np.linalg.eigvals(J).real), lam, 1e-2)
bx = box(0.20, 0.16, 0.08, 0.01)
close(bx, [1.083e-4, 4.283e-4, 5.333e-4], 1e-3)
muA = np.sqrt((bx[2] - bx[1]) * (bx[1] - bx[0]) / (bx[0] * bx[2]))
assert abs(muA - 0.763) < 1e-3 and abs(muA * 6 * np.pi - 14.4) < 0.05

# ---- こま：直立の線形化（5変数の系を数値微分） ----


def top5(y, M3):
    W1, W2, g1, g2, W3 = y
    g3 = np.sqrt(1 - g1**2 - g2**2)
    Iv = np.array([1.0, 1.0, 0.5])
    Wv, g = np.array([W1, W2, W3]), np.array([g1, g2, g3])
    dW = (np.cross(g, Z) - np.cross(Wv, Iv * Wv)) / Iv
    dg = np.cross(g, Wv)
    return np.array([dW[0], dW[1], dg[0], dg[1], dW[2]])


for M3, unstable in ((1.9, True), (2.1, False), (2.6, False)):
    y0 = np.array([0, 0, 0, 0, M3 / 0.5])
    J = np.array([(top5(y0 + e, M3) - top5(y0 - e, M3)) / 2e-6 for e in 1e-6 * np.eye(5)]).T
    assert (max(np.linalg.eigvals(J).real) > 1e-3) == unstable, M3
# 境目 M3=2：一般の向きの小さい乱れ（M_z が M3 と違う）でも小さいまま
for amp in (1e-2, 1e-3, 1e-4):
    y0 = np.array([amp, -0.5 * amp, 0.7 * amp, 0.3 * amp, 4.0 + amp])
    s = ivp(lambda t, y: top5(y, 2), 300, y0, t_eval=np.linspace(0, 300, 3000))
    x_ = 1 - np.sqrt(1 - s.y[2]**2 - s.y[3]**2)
    assert x_.max() < 12 * amp, (amp, x_.max())  # x は amp の程度（傾きは sqrt(amp)）
# 空間の軸の線形化 I z'' - i M3 z' - mgl z = 0 を、元の方程式と比べる
eps = 1e-5
for M3 in (1.9, 2.1):
    def full(t, y):
        R = y[:9].reshape(3, 3)
        W = y[9:]
        Iv = np.array([1.0, 1.0, 0.5])
        dW = (np.cross(R.T @ Z, Z) - np.cross(W, Iv * W)) / Iv
        return np.concatenate([(R @ hat(W)).ravel(), dW])
    R0 = Rx(-eps)
    s = ivp(full, 5, np.concatenate([R0.ravel(), [0, 0, M3 / 0.5]]))
    e3 = s.y[:9, -1].reshape(3, 3)[:, 2]
    zeta0 = complex((R0 @ Z)[0], (R0 @ Z)[1])
    lin = ivp(lambda t, z: [z[1], (1j * M3 * z[1] + z[0])], 5, np.array([zeta0, 0j]))
    assert abs(complex(e3[0], e3[1]) - lin.y[0, -1]) < 1e-3 * eps + 1e-9
# 有効ポテンシャルの級数
th, M3s = sp.symbols("th M3")
U = M3s**2 / 2 * sp.tan(th / 2)**2 + sp.cos(th)
ser = sp.series(U, th, 0, 6).removeO()
assert sp.simplify(ser.coeff(th, 2) - (M3s**2 - 4) / 8) == 0
assert sp.simplify(ser.coeff(th, 4).subs(M3s, 2) - sp.Rational(1, 8)) == 0
assert sp.simplify((M3s - M3s * sp.cos(th))**2 / (2 * sp.sin(th)**2) - M3s**2 / 2 * sp.tan(th / 2)**2).subs(
    {th: 0.7, M3s: 1.3}).evalf() < 1e-12
# 静かに放したときの3次式の因数分解
u, u0, M3_, I_, k = sp.symbols("u u0 M3 I k", positive=True)  # k=mgl
beta = 2 * k / I_
f = (1 - u**2) * (beta * u0 - beta * u) - (M3_ * u0 - M3_ * u)**2 / I_**2
Lam = M3_**2 / (2 * I_ * k)
assert sp.simplify(f - beta * (u0 - u) * (1 - u**2 - Lam * (u0 - u))) == 0

# C2：境目の傾きの極限
for L_, x0 in ((3.0, 1e-7), (2.0, 1e-8), (1.5, 1e-9)):
    u1 = (L_ - np.sqrt(L_**2 - 4 * L_ * (1 - x0) + 4)) / 2
    th_max, th0 = np.arccos(u1), np.arccos(1 - x0)
    want = {3.0: th0 * np.sqrt(3), 2.0: np.sqrt(2 * th0), 1.5: np.arccos(0.5)}[L_]
    assert abs(th_max / want - 1) < 1e-3, (L_, th_max, want)

# 例題7.2
m, a, l, g = 0.10, 0.03, 0.03, 9.8
i3, i1 = m * a**2 / 2, m * a**2 / 4 + m * l**2
k = m * g * l
close([i3, i1, k], [4.5e-5, 1.125e-4, 0.0294])
assert abs(np.sqrt(4 * k * i1) / i3 - 80.8) < 0.05 and abs(80.83 / (2 * np.pi) - 12.9) < 0.05
M3v = i3 * 2 * np.pi * 30
ep = i1 * k / M3v**2
assert abs(ep - 0.046) < 5e-4 and abs(k / M3v - 3.47) < 0.005 and abs(2 * np.pi / (k / M3v) - 1.8) < 0.02


def top_phys(t, y):
    th, ph, dth = y
    uc = np.cos(th)
    dph = M3v * (np.cos(np.pi / 6) - uc) / (i1 * np.sin(th)**2)
    ddth = (i1 * dph**2 * np.sin(th) * uc - M3v * dph * np.sin(th) + k * np.sin(th)) / i1
    return [dth, dph, ddth]


s = ivp(top_phys, 10, [np.pi / 6, 0, 0], t_eval=np.linspace(0, 10, 20001))
width = s.y[0].max() - s.y[0].min()
L_ = M3v**2 / (2 * i1 * k)
u1 = (L_ - np.sqrt(L_**2 - 4 * L_ * np.cos(np.pi / 6) + 4)) / 2
assert abs(L_ - 10.9) < 0.05 and abs(u1 - 0.839) < 5e-4
assert abs((np.cos(np.pi / 6) - u1) / np.sin(np.pi / 6) - 0.054) < 1e-3
assert abs(np.degrees(width) - 3) < 0.1, width
ev_ = lambda t, y: y[2]
ev_.direction = 1
s = ivp(top_phys, 10, [np.pi / 6, 0, 0], events=ev_)
te, ye = s.t_events[0], s.y_events[0]
mean_rate = (ye[-1][1] - ye[0][1]) / (te[-1] - te[0])
assert abs(mean_rate - 3.6) < 0.05, mean_rate
# 遅い歳差の展開
for ep in (1e-2, 5e-3):
    M3t, thv = 1 / np.sqrt(ep), 0.6
    p = (M3t - np.sqrt(M3t**2 - 4 * np.cos(thv))) / (2 * np.cos(thv))
    assert abs(p - (1 / M3t) * (1 + ep * np.cos(thv))) < 5 * ep**2 / M3t

# ---- 回る座標系 ----
Om = np.array([0, 0, 0.9])


def U_(r):
    return 0.5 * (r @ np.diag([2.0, 3.0, 1.0]) @ r)


def rot(t, y):
    r, v = y[:3], y[3:]
    acc = -np.array([2.0, 3.0, 1.0]) * r - 2 * np.cross(Om, v) - np.cross(Om, np.cross(Om, r))
    return np.concatenate([v, acc])


s = ivp(rot, 20, np.array([1.0, 0.2, 0.1, 0.1, -0.3, 0.2]), t_eval=np.linspace(0, 20, 200))
H, E = [], []
for y in s.y.T:
    r, v = y[:3], y[3:]
    p = v + np.cross(Om, r)
    H.append(p @ p / 2 - Om @ np.cross(r, p) + U_(r))
    E.append(p @ p / 2 + U_(r))
assert np.ptp(H) < 1e-8 and np.ptp(E) > 0.1

# ---- 回る輪の上の玉 ----


def W_(th, a, w, g=9.8):
    return -g * a * np.cos(th) - 0.5 * a**2 * w**2 * np.sin(th)**2


r = minimize_scalar(lambda t: W_(t, 0.1, 14), bounds=(0.1, 2.5), method="bounded", options={"xatol": 1e-10})
close(r.x, np.pi / 3, 1e-6)


def period(th_eq, w, amp=1e-3):
    f = lambda t, y: [y[1], np.sin(y[0]) * (w**2 * np.cos(y[0]) - 9.8 / 0.1)]
    ev = lambda t, y: y[1]
    ev.direction = -1
    s = ivp(f, 5, [th_eq - amp, 0], events=ev)
    te = s.t_events[0]
    te = te[te > 1e-3]
    return 2 * np.pi / np.mean(np.diff(te))


close(period(np.pi / 3, 14), np.sqrt(147), 1e-4)
close(period(0.0, 7), 7.0, 1e-4)
assert abs(np.sqrt(147) - 12.1) < 0.03
for w in (7.0, 14.0):
    assert (W_(1e-3, 0.1, w) > W_(0, 0.1, w)) == (w**2 < 98)

# ---- 演習 ----
# A2：差分
p_, s_, th0 = 0.7, -1.3, 1.1
t, h = 0.4, 1e-5
W = vee(Reul((p_ * t, th0, s_ * t)).T @ (Reul((p_ * (t + h), th0, s_ * (t + h)))
                                         - Reul((p_ * (t - h), th0, s_ * (t - h)))) / (2 * h))
close(W, [p_ * np.sin(th0) * np.sin(s_ * t), p_ * np.sin(th0) * np.cos(s_ * t), p_ * np.cos(th0) + s_], 1e-7)
close(W @ W, p_**2 + s_**2 + 2 * p_ * s_ * np.cos(th0), 1e-7)

# B3：薄い円板の歳差（向きを数値積分して軸の回る速さを測る）
Id = np.array([1.0, 1.0, 2.0])
theta = 0.05
Mv = np.array([np.sin(theta), 0, np.cos(theta)])


def freerhs(Iv):
    def f(t, y):
        R = y[:9].reshape(3, 3)
        W = y[9:]
        return np.concatenate([(R @ hat(W)).ravel(), -np.cross(W, Iv * W) / Iv])
    return f


s = ivp(freerhs(Id), 2.0, np.concatenate([np.eye(3).ravel(), Mv / Id]), t_eval=np.linspace(0, 2, 400))
m_hat = Mv / np.linalg.norm(Mv)
e1_ = np.cross(m_hat, Y)
e2_ = np.cross(m_hat, e1_)
ang = np.unwrap([np.arctan2(y[:9].reshape(3, 3)[:, 2] @ e2_, y[:9].reshape(3, 3)[:, 2] @ e1_) for y in s.y.T])
rate = abs(ang[-1] - ang[0]) / 2
close(rate, 2 * (Mv[2] / 2) / np.cos(theta), 1e-6)

# C1：tanh の解と時間
w = 2.0
mu_ = 1 / np.sqrt(3)
m = 2 * w
K_ = m**2 / (2 * 2)
O1 = np.sqrt(2 * (3 - 2) / (1 * (3 - 1))) * w
O3 = np.sqrt(2 * (2 - 1) / (3 * (3 - 1))) * w
ev = lambda t, y: y[1] - 0.99 * w
s = ivp(lambda t, W: -np.cross(W, I123 * W) / I123, 4, np.array([O1, 0.0, O3]), events=ev)
close(s.t_events[0][0], np.log(199) / (2 * mu_ * w), 1e-6)
assert abs(s.t_events[0][0] - 2.29) < 5e-3

# D1：モンゴメリの公式（1周期ぶんの回転角）
for W0 in ([0.2, 0.3, 1.0], [1.0, 0.3, 0.2], [0.2, -0.3, -1.0]):
    W0 = np.array(W0)
    def ev(t, y, w2=W0[1]):
        return y[10] - w2
    ev.direction = np.sign(-np.cross(W0, I123 * W0)[1] / 2)
    s = ivp(freerhs(I123), 100, np.concatenate([np.eye(3).ravel(), W0]), events=ev, dense_output=True)
    axis = 2 if abs(W0[2]) > abs(W0[0]) else 0
    T = None
    for te in s.t_events[0]:
        y = s.sol(te)
        if te > 1e-2 and np.allclose(y[9:], W0, atol=1e-7):
            T = te
            break
    assert T is not None
    M = I123 * W0
    mn = np.linalg.norm(M)
    n = M / mn
    Q = s.sol(T)[:9].reshape(3, 3)
    v = np.cross(n, [0.0, 1.0, 0.0])
    v /= np.linalg.norm(v)
    delta = np.arctan2(np.cross(v, Q @ v) @ n, v @ (Q @ v))
    K_ = 0.5 * W0 @ M
    # 立体角（軌道が回る主軸の側の cap、向きつき）
    e = np.eye(3)[axis] * np.sign(M[axis])
    f1 = np.eye(3)[(axis + 1) % 3]
    f2 = np.cross(e, f1)
    ts = np.linspace(0, T, 40001)
    P = (I123[:, None] * s.sol(ts)[9:]) / mn
    ph_ = np.unwrap(np.arctan2(f2 @ P, f1 @ P))
    cz = e @ P
    S = np.sum((1 - 0.5 * (cz[1:] + cz[:-1])) * np.diff(ph_))
    d = (delta - (2 * K_ * T / mn - S) + np.pi) % (2 * np.pi) - np.pi
    assert abs(d) < 1e-5, (W0, d)
print("check_ch07: OK")
