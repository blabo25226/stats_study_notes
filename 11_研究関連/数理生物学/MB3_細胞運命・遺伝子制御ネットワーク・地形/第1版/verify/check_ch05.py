"""第5章の数値・有限の反例・恒等式の検算。不一致なら assert で非0終了。乱数は固定シードの検査用にだけ使う。"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.integrate import quad, cumulative_trapezoid
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar


def close(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b} (tol {tol})"


# ---------------- 5.3 状態による雑音 ----------------
def argmax_density(b, sig, x0, lo, hi, eps=1.0, jac=lambda x: 0.0):
    """流れのない密度 sigma^-2 exp(int 2b/(eps sigma^2)) を求積で作り、最大点を数値で探す。"""
    def neg(x):
        I = quad(lambda y: 2 * b(y) / (eps * sig(y) ** 2), x0, x, limit=200)[0]
        return -(I - 2 * np.log(sig(x)) - jac(x))
    return minimize_scalar(neg, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}).x


b3 = lambda x: 1 - x
s3 = lambda x: 0.8 * x
close(argmax_density(b3, s3, 1, 0.1, 3), 1 / 1.64, 1e-6, "Ito peak")
close(argmax_density(lambda x: 1 - x + 0.32 * x, s3, 1, 0.1, 3), 1 / 1.32, 1e-6, "Strat peak")
# log x 座標の密度は p(x)*x
close(argmax_density(b3, s3, 1, 0.1, 3, jac=lambda x: -np.log(x)), 1 / 1.32, 1e-6, "log-coordinate peak")
# 演習 A1
for eps in (0.3, 1.0, 2.0):
    bb, ss = (lambda x: 2 - x), (lambda x: x)
    close(argmax_density(bb, ss, 1, 0.05, 5, eps), 2 / (1 + eps), 1e-6, "A1 Ito")
    close(argmax_density(lambda x: 2 - x + eps * x / 2, ss, 1, 0.05, 8, eps), 2 / (1 + eps / 2), 1e-6, "A1 Strat")
    close(argmax_density(bb, ss, 1, 0.05, 8, eps, jac=lambda x: -np.log(x)), 2 / (1 + eps / 2), 1e-6, "A1 log")


# 雑音が作る二峰性: 密度を格子で作り、峰を数える
def peaks(logp, x):
    i = np.where((logp[1:-1] > logp[:-2]) & (logp[1:-1] > logp[2:]))[0] + 1
    return x[i]


x = np.linspace(1e-3, 1 - 1e-3, 200001)
for eps, n in ((1.0, 1), (1.9, 1), (2.5, 2), (6.0, 2)):
    drift = 2 * (0.5 - x) / (eps * (x * (1 - x)) ** 2)
    lp = cumulative_trapezoid(drift, x, initial=0) - 2 * np.log(x * (1 - x))
    pk = peaks(lp, x)
    assert len(pk) == n, ("genetic peaks", eps, pk)
    if n == 2:
        close(pk[1], 0.5 + np.sqrt(0.25 - 1 / (2 * eps)), 1e-3, "genetic peak location")

# 反例 b=-x^3: ずれは eps^{1/3}
from scipy.optimize import brentq
for eps in (1e-3, 1e-6, 1e-9):
    xs = brentq(lambda z: -z ** 3 - eps * (2 + np.tanh(z)) / np.cosh(z) ** 2, -1, 0, xtol=1e-15)
    close(xs / (-(2 * eps) ** (1 / 3)), 1.0, 3 * eps ** (1 / 3), "cubic shift")

# 演習 B1
x = np.linspace(-4, 4, 160001)
for eps, n in ((0.5, 1), (0.9, 1), (3.0, 2)):
    s2 = 1 + 1 / (1 + x ** 2)
    lp = cumulative_trapezoid(-2 * x / (eps * s2), x, initial=0) - np.log(s2)
    pk = peaks(lp, x)
    assert len(pk) == n, ("B1", eps, pk)
    if n == 2:
        close(pk[1], np.sqrt(np.sqrt(eps) - 1), 1e-3, "B1 location")

# ---------------- 5.4 クラマース ----------------
U = lambda z: z ** 4 / 4 - z ** 2 / 2


def mfpt_quad(Uf, a, r, eps, lo, n=400001):
    z = np.linspace(lo, r, n)
    mn = Uf(z).min()
    m = cumulative_trapezoid(np.exp(-2 * (Uf(z) - mn) / eps), z, initial=0)
    i = np.searchsorted(z, a)
    f = np.exp(2 * (Uf(z[i:]) - mn) / eps) * m[i:]
    return 2 / eps * np.trapz(f, z[i:])


def mfpt_fd(Uf, a, r, eps, lo, n=4000):
    """別法: 生成作用素の境界値問題 L T=-1 を差分で解く（左端は反射）。"""
    h = (r - lo) / n
    z = lo + h * (np.arange(n) + 0.5)
    mid = z[:-1] + h / 2
    up = eps / 2 / h ** 2 * np.exp(-(Uf(mid) - Uf(z[:-1])) * 2 / eps)
    dn = eps / 2 / h ** 2 * np.exp(-(Uf(mid) - Uf(z[1:])) * 2 / eps)
    d = np.zeros(n)
    d[:-1] += up
    d[1:] += dn
    d[-1] += eps / 2 / (h ** 2 / 2) * np.exp(-(Uf(r - h / 4) - Uf(z[-1])) * 2 / eps)
    A = sp.diags([d, -up, -dn], [0, 1, -1]).tocsc()
    T = sla.spsolve(A, np.ones(n))
    return np.interp(a, z, T)


table = {2: (1.250, 0.561), 5: (1.107, 0.549), 8: (1.057, 0.528), 25 / 3: (1.054, 0.527), 12.5: (1.034, 0.517), 20: (1.020, 0.510)}
for L, (r1, r0) in table.items():
    eps = 0.5 / L
    TK = np.sqrt(2) * np.pi * np.exp(L)
    t1 = mfpt_quad(U, -1, 1, eps, -2.6)
    t0 = mfpt_quad(U, -1, 0, eps, -2.6)
    close(t1 / TK, r1, 6e-4, f"table T1 {L}")
    close(t0 / TK, r0, 6e-4, f"table T0 {L}")
    close(mfpt_fd(U, -1, 1, eps, -2.6) / t1, 1.0, 5e-3, f"FD vs quad {L}")

# 非対称: lambda_1/(k_AB+k_BA)
U2 = lambda z: z ** 4 / 4 - z ** 3 / 12 - z ** 2 / 2 + z / 4


def lam1(Uf, eps, lo=-2.2, hi=2.2, n=3000):
    z = np.linspace(lo, hi, n)
    h = z[1] - z[0]
    w = np.exp(-2 * Uf(z) / eps)
    wm = np.exp(-2 * Uf((z[1:] + z[:-1]) / 2) / eps)
    c = eps / 2 * wm / h ** 2
    d = np.zeros(n)
    d[:-1] += c
    d[1:] += c
    off = -c / np.sqrt(w[1:] * w[:-1])
    S = sp.diags([d / w, off, off], [0, 1, -1]).tocsc()
    return np.sort(sla.eigsh(S, k=2, sigma=-1e-9)[0])[1]


for eps, val in ((0.2, 1.18), (0.1, 1.07), (0.05, 1.01), (0.04, 1.004)):
    kab = 1 / mfpt_quad(U2, -1, 1, eps, -2.6)
    kba = 1 / mfpt_quad(lambda z: U2(-z), -1, 1, eps, -2.6)
    close(lam1(U2, eps) / (kab + kba), val, 6e-3, f"eigen ratio {eps}")
# 定常の重みの比
for eps in (0.05, 0.02):
    mA = quad(lambda z: np.exp(-2 * (U2(z) - U2(-1)) / eps), -3, 0.25, points=[-1])[0]
    mB = quad(lambda z: np.exp(-2 * (U2(z) - U2(-1)) / eps), 0.25, 3, points=[1])[0]
    ratio = mfpt_quad(U2, -1, 1, eps, -2.6) / mfpt_quad(lambda z: U2(-z), -1, 1, eps, -2.6)  # k_BA/k_AB
    close(mA / mB / ratio, 1.0, 2 * eps, f"mass ratio {eps}")
# 演習 A3
close(np.sqrt(2) * np.pi * 22026 / 1e4, 9.79, 0.01, "A3")


# ---------------- 5.5 2次元 ----------------
K = lambda z: 1 + 3 * (1 - z * z) ** 2 / (1 + z ** 4)
close(K(0), 4, 1e-12, "K0")
close(K(1), 1, 1e-12, "K1")


def V2(X, Y, Kf):
    return U(X) + Kf(X) * Y * Y / 2


def grid_ops(eps, Kf, xl, xr, nx, ny):
    """2次元の可逆な差分連鎖。x の端は中心点を境界にする。"""
    D = eps / 2
    xs = np.linspace(xl, xr, nx)
    hx = xs[1] - xs[0]
    ys = np.linspace(-6 * np.sqrt(D), 6 * np.sqrt(D), ny)
    hy = ys[1] - ys[0]
    return D, xs, hx, ys, hy


def mean2d(eps, Kf, nx=201, ny=121):
    D, xs, hx, ys, hy = grid_ops(eps, Kf, -2.2, 1.0, nx, ny)
    nxi = nx - 1
    X, Y = np.meshgrid(xs[:-1], ys, indexing="ij")
    idx = np.arange(nxi * ny).reshape(nxi, ny)
    V0 = V2(X, Y, Kf)
    rows, cols, vals = [], [], []
    diag = np.zeros(nxi * ny)
    for di, dj, h in ((1, 0, hx), (-1, 0, hx), (0, 1, hy), (0, -1, hy)):
        I = slice(max(0, -di), nxi - max(0, di))
        J = slice(max(0, -dj), ny - max(0, dj))
        rate = D / h ** 2 * np.exp(-(V2(X[I, J] + di * h, Y[I, J] + dj * h, Kf) - V0[I, J]) / (2 * D))
        src = idx[I, J].ravel()
        rows.append(src)
        cols.append((idx[I, J] + di * ny + dj).ravel())
        vals.append(rate.ravel())
        diag[src] += rate.ravel()
    diag[idx[-1, :]] += D / hx ** 2 * np.exp(-(V2(xs[-1], ys, Kf) - V0[-1, :]) / (2 * D))
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nxi * ny,) * 2)
    w = sla.spsolve((sp.diags(diag) - A).tocsc(), np.ones(nxi * ny))
    return w[idx[np.argmin(abs(xs + 1)), ny // 2]]


one = lambda z: 1 + 0 * z
for eps, val in ((0.2, 1.58), (0.1, 1.77), (0.07, 1.84), (0.05, 1.89)):
    t1 = mfpt_quad(U, -1, 1, eps, -2.6)
    close(mean2d(eps, K) / t1, val, 0.012, f"2D ratio {eps}")
    close(mean2d(eps, one) / t1, 1.0, 0.003, f"2D K=1 {eps}")


def capacity(eps, Kf, nx=201, ny=161):
    """容量を2次元の committor を解いて求める（定理の式とは別の計算）。"""
    D = eps / 2
    xs = np.linspace(-1, 1, nx)
    hx = xs[1] - xs[0]
    ys = np.linspace(-6 * np.sqrt(D), 6 * np.sqrt(D), ny)
    hy = ys[1] - ys[0]
    n = nx * ny
    idx = np.arange(n).reshape(nx, ny)
    ex = D * np.exp(-V2((xs[:-1] + hx / 2)[:, None], ys[None, :], Kf) / D) * hy / hx
    ey = D * np.exp(-V2(xs[:, None], (ys[:-1] + hy / 2)[None, :], Kf) / D) * hx / hy
    ey[0, :] *= 0.5
    ey[-1, :] *= 0.5
    a = np.concatenate([idx[:-1, :].ravel(), idx[:, :-1].ravel()])
    b = np.concatenate([idx[1:, :].ravel(), idx[:, 1:].ravel()])
    c = np.concatenate([ex.ravel(), ey.ravel()])
    G = sp.csr_matrix((c, (a, b)), shape=(n, n))
    G = G + G.T
    Lp = sp.diags(np.asarray(G.sum(1)).ravel()) - G
    fixed = np.zeros(n, bool)
    fixed[idx[0]] = fixed[idx[-1]] = True
    h = np.zeros(n)
    h[idx[0]] = 1
    free = ~fixed
    Lp = Lp.tocsr()
    h[free] = sla.spsolve(Lp[free][:, free].tocsc(), -(Lp[free][:, fixed] @ h[fixed]))
    return float(h @ (Lp @ h))


errs = []
for eps in (0.1, 0.05, 0.025):
    pred = eps / 2 * np.sqrt(1 / K(0)) * np.exp(-2 * U(0) / eps)
    errs.append(abs(capacity(eps, K) / pred - 1))
assert errs[0] > errs[1] > errs[2] and errs[2] < 0.05, ("capacity", errs)

# ---------------- 5.6 非勾配 ----------------
c = 0.5
Phi = lambda z: 2 * U(z[0]) + z[1] ** 2
gP = lambda z: np.array([2 * (z[0] ** 3 - z[0]), 2 * z[1]])
G = np.array([[0.0, -1], [1, 0]])
bf = lambda z: -0.5 * gP(z) + c * (G @ gP(z))
rng = np.random.default_rng(1)
eps = 0.3
for _ in range(20):
    z = rng.uniform(-1.3, 1.3, 2)
    h = 1e-5

    def J(w):
        p = np.exp(-Phi(w) / eps)
        gp = np.array([(np.exp(-Phi(w + e) / eps) - np.exp(-Phi(w - e) / eps)) / (2 * h) for e in np.eye(2) * h])
        return bf(w) * p - eps / 2 * gp

    div = sum((J(z + e)[i] - J(z - e)[i]) / (2 * h) for i, e in enumerate(np.eye(2) * h))
    close(div, 0, 1e-4 * (1 + np.exp(-Phi(z) / eps) / eps), "div J")
    g = gP(z)
    det = np.linalg.det(np.column_stack([bf(z), bf(z) + g]))
    close(det / (g @ g), -c, 1e-9, "tangent determinant")


def action_min(z_end, T=8.0, N=120):
    """離散化した作用を直接最小化する（準ポテンシャルの式とは独立）。"""
    A = np.array([-1.0, 0])
    dt = T / N

    def S(flat):
        P = np.vstack([A, flat.reshape(N - 1, 2), z_end])
        mid = (P[1:] + P[:-1]) / 2
        xx, yy = mid[:, 0], mid[:, 1]
        gx, gy = 2 * (xx ** 3 - xx), 2 * yy
        bx, by = -0.5 * gx - c * gy, -0.5 * gy + c * gx
        wx = np.diff(P[:, 0]) / dt - bx
        wy = np.diff(P[:, 1]) / dt - by
        val = 0.5 * dt * np.sum(wx ** 2 + wy ** 2)
        dbx_dx = -0.5 * (6 * xx ** 2 - 2)
        dbx_dy = -c * 2 * np.ones_like(xx)
        dby_dx = c * (6 * xx ** 2 - 2)
        dby_dy = -np.ones_like(xx)
        gm_x = -dt * (wx * dbx_dx + wy * dby_dx) / 2
        gm_y = -dt * (wx * dbx_dy + wy * dby_dy) / 2
        grad = np.zeros_like(P)
        grad[1:, 0] += wx + gm_x
        grad[:-1, 0] += -wx + gm_x
        grad[1:, 1] += wy + gm_y
        grad[:-1, 1] += -wy + gm_y
        return val, grad[1:-1].ravel()

    init = np.array([A + (z_end - A) * s for s in np.linspace(0, 1, N + 1)[1:-1]]).ravel()
    res = minimize(S, init, jac=True, method="L-BFGS-B", options={"maxiter": 20000, "ftol": 1e-13, "gtol": 1e-9})
    return res.fun


for z in (np.array([-0.5, -0.2]), np.array([-0.4, 0.3])):
    target = Phi(z) - Phi(np.array([-1.0, 0]))
    close(action_min(z), target, 0.01, "quasi-potential by direct minimisation")

# 演習 C1 の固有値
for cc in (0.0, 0.5, 1.3):
    H = np.diag([-2.0, 4.0])
    ev = np.linalg.eigvals(-0.5 * H + cc * G @ H)
    close(max(ev.real), (-1 + np.sqrt(9 + 32 * cc ** 2)) / 2, 1e-10, "C1 eigenvalue")
    H = np.diag([-2.0, 2.0])
    close(max(np.linalg.eigvals(-0.5 * H + cc * G @ H).real), np.sqrt(1 + 4 * cc ** 2), 1e-10, "D1 eigenvalue")

# ---------------- 5.7 切り替えの過程 ----------------
cc, s = 0.5, 4.0
V = lambda y: -cc * np.log(y * (1 - y)) + s * y * (1 - y)
l0 = lambda y: cc + s * y * y
l1 = lambda y: cc + s * (1 - y) ** 2
xA = (1 - np.sqrt(0.5)) / 2
xB = 1 - xA
close(V(0.5) - V(xA), 0.5 * (1 - np.log(2)), 1e-12, "Delta V")
h = 1e-4
close((V(xA + h) - 2 * V(xA) + V(xA - h)) / h ** 2, 16, 1e-4, "V'' A")
close((V(0.5 + h) - 2 * V(0.5) + V(0.5 - h)) / h ** 2, -4, 1e-4, "V'' S")


def T_formula(k, start, r, cc=0.5, s=4.0, n=400001):
    """定理の積分式。W は V(x_A) からの差の指数と対数の積算で作り、桁あふれを避ける。"""
    y = np.linspace(0, r, n)[1:]
    Vf = lambda z: -cc * np.log(z * (1 - z)) + s * z * (1 - z)
    V0 = Vf(start)
    logq = -np.log(y * (1 - y)) - k * (Vf(y) - V0)
    inc = np.logaddexp(logq[1:], logq[:-1]) + np.log((y[1] - y[0]) / 2)
    first = -np.log(k * cc) - k * (Vf(y[0]) - V0)  # y->0 で W->1/(k cc)
    W = np.exp(k * (Vf(y) - V0) + np.logaddexp.accumulate(np.concatenate([[first], inc])))
    f = (1 + k * (cc + s * (1 - y) ** 2) * W) / (1 - y)
    ya = np.concatenate([[start], y[y > start]])
    fa = np.interp(ya, y, f)
    T1 = np.sum((fa[1:] + fa[:-1]) * np.diff(ya)) / 2
    return T1 + np.interp(start, y, W), T1


def T_bvp(k, start, r, n=20000):
    """別法: 風上差分で後退方程式を解く。"""
    hh = r / n
    y = np.linspace(0, r, n + 1)
    N = n + 1
    A = sp.lil_matrix((2 * N, 2 * N))
    rhs = np.ones(2 * N)
    for i in range(N):
        a0, a1 = k * l0(y[i]), k * l1(y[i])
        # g=0: 流れは下向き
        A[2 * i, 2 * i] = a0
        A[2 * i, 2 * i + 1] = -a0
        if i > 0:
            v = y[i] / hh
            A[2 * i, 2 * i] += v
            A[2 * i, 2 * i - 2] -= v
        # g=1: 流れは上向き、y=r で吸収
        if i == n:
            A[2 * i + 1, 2 * i + 1] = 1
            rhs[2 * i + 1] = 0
        else:
            v = (1 - y[i]) / hh
            A[2 * i + 1, 2 * i + 1] = a1 + v
            A[2 * i + 1, 2 * i] = -a1
            A[2 * i + 1, 2 * i + 3] = -v
    T = sla.spsolve(A.tocsc(), rhs)
    return np.interp(start, y, T[0::2])


for k in (3, 6, 10):
    close(T_bvp(k, xA, xB) / T_formula(k, xA, xB)[0], 1.0, 4e-3, f"BVP vs formula {k}")
for k, val in ((10, 1.21), (20, 1.15), (40, 1.07), (80, 1.03), (160, 1.01)):
    T1 = T_formula(k, xA, xB)[1]
    close(T1 / (6 * np.pi * np.exp(k * 0.5 * (1 - np.log(2)))), val, 6e-3, f"prefactor {k}")

dVD = quad(lambda y: -(l0(y) / (l0(y) + l1(y)) - y) * (l0(y) + l1(y)) ** 3 / (l0(y) * l1(y)), xA, 0.5)[0]
# V_D' = -Fbar (l0+l1)/(pi0 pi1 Delta^2), pi0 pi1 = l0 l1/(l0+l1)^2, Delta=1
close(dVD, 0.1652, 5e-5, "Delta V_D")
dV = 0.5 * (1 - np.log(2))
close(np.exp(100 * (dVD - dV)), 3.3, 0.1, "factor at 100")
close(np.exp(500 * (dVD - dV)), 360, 5, "factor at 500")

# 演習 B3
cc3, s3_ = 1.0, 16 / 3
V3 = lambda y: -np.log(y * (1 - y)) + s3_ * y * (1 - y)
dV3 = V3(0.5) - V3(0.25)
close(dV3, 1 / 3 - np.log(4 / 3), 1e-12, "B3 DeltaV")
pref = 2 * np.pi * (14 / 3) * (16 / 3) / np.sqrt(64 / 9 * 8 / 3)
close(pref, 28 * np.pi / np.sqrt(6), 1e-10, "B3 prefactor")
T1 = T_formula(800, 0.25, 0.75, cc3, s3_)[1]
close(T1 / (pref * np.exp(800 * dV3)), 1.0, 0.03, "B3 asymptotic vs integral")

# 反例: ell0(0)=0 では切り替わらない確率が正
for k, sc, y0 in ((2.0, 4.0, 0.5), (5.0, 1.0, 0.3)):
    pr = np.exp(-quad(lambda t: k * sc * (y0 * np.exp(-t)) ** 2, 0, np.inf)[0])
    close(pr, np.exp(-k * sc * y0 ** 2 / 2), 1e-10, "no switch prob")

# ---------------- 5.8 有限連鎖 ----------------
def four(a):
    Q = np.zeros((4, 4))
    for i, j, r in ((0, 1, a), (1, 2, 1), (2, 3, a)):
        Q[i, j] = Q[j, i] = r
    Q -= np.diag(Q.sum(1))
    return Q


for a, val in ((10, 0.950), (1, 0.586), (0.1, 0.095)):
    lam = np.sort(-np.linalg.eigvalsh(four(a)))[1]
    close(lam, val, 6e-4, "four-state lambda1")
    close(lam, a + 1 - np.sqrt(a * a + 1), 1e-10, "four-state formula")
    f = np.array([1, 1, -1, -1]) / 2
    sq = np.sqrt(a * a + 1)
    for tau in (0.01, 0.7, 5.0):
        rho = f @ expm(tau * four(a)) @ f / (f @ f)
        form = (sq + a) / (2 * sq) * np.exp(-(a + 1 - sq) * tau) + (sq - a) / (2 * sq) * np.exp(-(a + 1 + sq) * tau)
        close(rho, form, 1e-10, "B5 rho")

# ランダムな可逆連鎖で定理の不等式
for trial in range(300):
    n = rng.integers(3, 7)
    pi = rng.dirichlet(np.ones(n))
    W = np.triu(rng.exponential(size=(n, n)), 1)
    W = W + W.T
    Q = W / pi[:, None]
    np.fill_diagonal(Q, 0)
    Q -= np.diag(Q.sum(1))
    I = np.zeros(n, bool)
    I[: rng.integers(1, n)] = True
    kIJ = (pi[I, None] * Q[I][:, ~I]).sum() / pi[I].sum()
    kJI = (pi[~I, None] * Q[~I][:, I]).sum() / pi[~I].sum()
    S = np.diag(np.sqrt(pi)) @ Q @ np.diag(1 / np.sqrt(pi))
    lam = np.sort(-np.linalg.eigvalsh((S + S.T) / 2))[1]
    assert lam <= kIJ + kJI + 1e-9, "lambda1 bound"
    f = I - pi[I].sum()
    rates = []
    for tau in (1e-4 / np.abs(np.diag(Q)).max(), 0.1, 0.5, 2.0):
        rho = (pi * f) @ expm(tau * Q) @ f / ((pi * f) @ f)
        if rho > 1e-10:
            rates.append(-np.log(rho) / tau)
    assert all(r >= lam - 1e-6 for r in rates), "implied rate lower bound"
    assert all(x >= y - 1e-6 for x, y in zip(rates, rates[1:])), "monotone"
    close(rates[0] / (kIJ + kJI), 1.0, 2e-3, "tau->0 limit")

# まとめの反例
M = np.array([[-1.0, 1], [1, -2]])
start = np.array([0.0, 1])
close(start @ M @ np.ones(2), -1, 1e-12, "S'(0)")
close(start @ M @ M @ np.ones(2), 2, 1e-12, "S''(0)")
# 厳密な条件をみたす例では expm の関係が成り立つ
Q = np.array([[-3.0, 1, 2], [1, -3, 2], [1.5, 0.5, -2]])
C = np.array([[1, 0], [1, 0], [0, 1]])
Qh = np.array([[-2.0, 2], [2, -2]])
assert np.allclose(Q @ C, C @ Qh) and np.allclose(expm(0.7 * Q) @ C, C @ expm(0.7 * Qh))

# 演習 C2
for al, be in ((1.0, 3.0), (2.0, 50.0)):
    Q = np.array([[-al, al, 0], [be, -2 * be, be], [0, al, -al]])
    TAB = np.linalg.solve(-Q[:2, :2], np.ones(2))[0]
    close(TAB, 2 / al + 1 / be, 1e-10, "C2 TAB")
    ev = np.sort(-np.linalg.eigvals(Q).real)
    close(ev[1], al, 1e-9, "C2 lambda1")
    close(ev[2], al + 2 * be, 1e-9, "C2 lambda2")
# 演習 A2, B2 の定数
close(2 * 0.6931, 1.386, 1e-3, "A2")
# 変動係数（同じ率の n 段の直列は 1/sqrt(n)）
for n in (1, 2, 5):
    mean, var = n / 0.7, n / 0.7 ** 2
    close(np.sqrt(var) / mean, 1 / np.sqrt(n), 1e-12, "CV of series")
# まとめの反例: 定常分布から出しても I の滞在は状態2から始まる（3 から I に出る率は 3->2 だけ）
Qc = np.array([[-1.0, 1, 0], [1, -2, 1], [0, 1, -1]])
assert Qc[2, 0] == 0 and Qc[2, 1] == 1
# 回転する二重井戸の E2 で使う不等式: -x_h<=x<0 では Phi_0>=h
for hh in (0.05, 0.3, 0.49):
    xh = np.sqrt(1 - np.sqrt(2 * hh))
    xx = np.linspace(-xh, 0, 1001)
    assert np.all(2 * U(xx) + 0.5 >= hh - 1e-12)
# 化学ランジュバン方程式の峰（求積で密度を作る）と、ポアソン分布の最頻値
for Om, k, d in ((10, 2.0, 1.0), (7, 1.3, 0.8)):
    bb = lambda x: k - d * x
    ss = lambda x: np.sqrt(k + d * x)
    xs = argmax_density(bb, ss, k / d, -k / d + 1e-3, 3 * k / d, eps=1 / Om)
    close(xs, k / d - 1 / (2 * Om), 1e-6, "CLE peak")
    lam = Om * k / d
    pm = np.cumprod(lam / np.arange(1, 200))
    mode = int(np.argmax(np.concatenate([[1], pm])))
    assert abs(mode - (lam - 0.5)) <= 0.5 + 1e-9, "Poisson mode"
# コミッター（差分で後退方程式を解く）と極限
from scipy.linalg import solve_banded


def committor(Up, lo, hi, x, eps, n=40000):
    z = np.linspace(lo, hi, n + 1)
    h = z[1] - z[0]
    zi = z[1:-1]
    a = eps / 2 / h ** 2 + Up(zi) / (2 * h)
    c_ = eps / 2 / h ** 2 - Up(zi) / (2 * h)
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = c_[:-1]
    ab[1, :] = -eps / h ** 2
    ab[2, :-1] = a[1:]
    rhs = np.zeros(n - 1)
    rhs[-1] = -c_[-1]
    q = np.concatenate([[0], solve_banded((1, 1), ab, rhs), [1]])
    return np.interp(x, z, q)


from scipy.stats import norm
Up2 = lambda z: (z * z - 1) * (z - 0.25)
curv = abs(2 * 0.25 * (0.25 - 0.25) + (0.25 ** 2 - 1))
for zz in (-0.7, 0.0, 0.9):
    errs_ = [abs(committor(Up2, -1, 1, 0.25 + zz * np.sqrt(e_), e_) - norm.cdf(zz * np.sqrt(2 * curv))) for e_ in (0.01, 0.0025, 0.000625)]
    assert errs_[0] > errs_[1] > errs_[2] and errs_[2] < 0.02, ("committor", zz, errs_)
kink = lambda z: np.where(z < 0, -1.0 * z, -4.0 * z)
close(committor(kink, -1, 1, 0.0, 0.01), 2 / 3, 1e-3, "kink committor")
# 待ち時間の変動係数
for al, be in ((2.0, 2.0), (0.3, 5.0)):
    a_, b_ = 1 / al, 1 / be
    close((a_ ** 2 + b_ ** 2) / (a_ + b_) ** 2, (al ** 2 + be ** 2) / (al + be) ** 2, 1e-12, "series CV")
for w_, al, be in ((0.5, 2.5, 0.625), (0.2, 1.0, 7.0)):
    f0 = lambda t, p: t ** p * (w_ * al * np.exp(-al * t) + (1 - w_) * be * np.exp(-be * t))
    m1 = quad(f0, 0, np.inf, args=(1,))[0]
    m2 = quad(f0, 0, np.inf, args=(2,))[0]
    close((m2 - m1 ** 2) / m1 ** 2, 1 + 2 * w_ * (1 - w_) * (1 / al - 1 / be) ** 2 / m1 ** 2, 1e-8, "mixture CV")
close(np.sqrt(0.5), 0.71, 5e-3, "fig CV series")
close(np.sqrt(1 + 0.5 * (0.4 - 1.6) ** 2), 1.31, 5e-3, "fig CV mix")
av = np.array([1.0, 2 + np.sqrt(3)])
close((6 * np.mean(av ** 2) - (2 * np.mean(av)) ** 2) / (2 * np.mean(av)) ** 2, 1.0, 1e-12, "CV one, not exponential")
# 時間差の表
for tau, val in ((0.1, 0.953), (0.5, 0.821), (1, 0.734), (3, 0.639), (10, 0.602)):
    f = np.array([1, 1, -1, -1]) / 2
    close(-np.log(f @ expm(tau * four(1)) @ f / (f @ f)) / tau, val, 6e-4, f"lag {tau}")
# 回転する二重井戸の平均到達時間（中心差分の後退方程式、x>=1/2 で吸収）
def T2(cc_, eps, nx=271, ny=321, xl=-2.2, xr=0.5, Ym=1.6):
    xs = np.linspace(xl, xr, nx)[:-1]
    ys = np.linspace(-Ym, Ym, ny)
    hx, hy = (xr - xl) / (nx - 1), ys[1] - ys[0]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    bx = X - X ** 3 - 2 * cc_ * Y
    by = -Y + 2 * cc_ * (X ** 3 - X)
    m, N = xs.size, X.size
    idx = np.arange(N).reshape(m, ny)
    rows, cols, vals, diag = [], [], [], np.zeros(N)
    for di, dj, h, bb in ((1, 0, hx, bx), (-1, 0, hx, -bx), (0, 1, hy, by), (0, -1, hy, -by)):
        rate = eps / 2 / h ** 2 + bb / (2 * h)
        rate = np.where(rate < 0, eps / 2 / h ** 2 + np.maximum(bb, 0) / h, rate)  # 負なら風上差分
        inside = np.ones((m, ny), bool)
        absorb = np.zeros((m, ny), bool)
        if di == 1:
            inside[-1, :] = False
            absorb[-1, :] = True
        if di == -1:
            inside[0, :] = False
        if dj == 1:
            inside[:, -1] = False
        if dj == -1:
            inside[:, 0] = False
        rows.append(idx[inside])
        cols.append((idx + di * ny + dj)[inside])
        vals.append(rate[inside])
        diag += np.where(inside | absorb, rate, 0).ravel()
    A = sp.diags(diag) - sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    w = sla.spsolve(A.tocsc(), np.ones(N))
    return w[idx[np.argmin(abs(xs + 1)), ny // 2]]


for eps, r05, r1 in ((0.2, 0.708, 0.454), (0.1, 0.700, 0.440)):
    t0 = T2(0.0, eps)
    close(T2(0.5, eps) / t0, r05, 6e-4, f"rotation 0.5 {eps}")
    close(T2(1.0, eps) / t0, r1, 6e-4, f"rotation 1 {eps}")
close(1 / np.sqrt(2), 0.707, 2e-4, "BR 0.5")
close(1 / np.sqrt(5), 0.447, 3e-4, "BR 1")
# 表05-rot の残りの列と、格子を半分にしたときの変化（本文は「最大で3%ほど」）
for eps, r05, r1 in ((0.07, 0.698, 0.439), (0.05, 0.695, 0.439)):
    t0 = T2(0.0, eps)
    close(T2(0.5, eps) / t0, r05, 6e-4, f"rotation 0.5 {eps}")
    close(T2(1.0, eps) / t0, r1, 6e-4, f"rotation 1 {eps}")
half = []
for eps in (0.2, 0.1, 0.07, 0.05):
    fine = [T2(cc_, eps) for cc_ in (0.0, 0.5, 1.0)]
    coarse = [T2(cc_, eps, nx=136, ny=161) for cc_ in (0.0, 0.5, 1.0)]
    dT = [abs(g / f - 1) for f, g in zip(fine, coarse)]
    dr = [abs((coarse[i] / coarse[0]) / (fine[i] / fine[0]) - 1) for i in (1, 2)]
    print("half grid", eps, "T", [round(x, 4) for x in dT], "ratio", [round(x, 4) for x in dr])
    half += dr
assert 0.02 < max(half) < 0.035, max(half)
# c=0 は1次元の二重積分と一致する（差分法の確認）
close(T2(0.0, 0.2) / mfpt_quad(U, -1, 0.5, 0.2, -2.6), 1.0, 0.01, "c=0 vs 1d")
print("check_ch05: all assertions passed")
