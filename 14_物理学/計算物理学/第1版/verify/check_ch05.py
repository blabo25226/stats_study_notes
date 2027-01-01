"""第5章の本文・例題・解答の式と数値を、本文の式を写すのとは別の方法で確かめる。

方法：差分の行列を作って固有値・特異値・解を直接計算する、時間を進めて比べる、
有理数で線形方程式を解く。許容誤差は各行に書く。不一致なら非0で終わる。乱数は使わない。
"""
import math
import platform
import sys

import numpy as np
import scipy
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl

bad = []


def ok(name, cond, detail=""):
    if not cond:
        bad.append(name)
    print(("ok  " if cond else "NG  ") + name, detail)


def circ(J, coeffs):
    """(CU)_j = sum_m coeffs[m] U_{j+m}（周期）"""
    C = np.zeros((J, J))
    for j in range(J):
        for m, b in coeffs.items():
            C[j, (j + m) % J] += b
    return C


def ftcs(J, r):
    return circ(J, {-1: r, 0: 1 - 2 * r, 1: r})


def central(J, c):
    return circ(J, {-1: c / 2, 0: 1, 1: -c / 2})


def upw(J, c):
    return circ(J, {-1: c, 0: 1 - c})


def lw(J, c):
    return circ(J, {-1: c / 2 + c * c / 2, 0: 1 - c * c, 1: -c / 2 + c * c / 2})


def theta_m(J, r, w):
    A = circ(J, {-1: -1, 0: 2, 1: -1})
    I = np.eye(J)
    return np.linalg.solve(I + w * r * A, I - (1 - w) * r * A)


th = lambda J: 2 * np.pi * np.arange(J) / J

# ---- 節「最初の問い」 ----
J = 50
u0 = np.where((np.arange(J) >= 17) & (np.arange(J) <= 33), 100.0, 0.0)
amp = abs(np.fft.fft(u0)[25]) / J
ok("first: highest wave amplitude 2 C", abs(amp - 2) < 1e-12, amp)
u = np.linalg.matrix_power(ftcs(J, 0.52), 60) @ u0
ok("first: r=.52 highest wave 2*1.08^60", abs(abs(np.fft.fft(u)[25]) / J - 2 * 1.08 ** 60) < 1e-6,
   2 * 1.08 ** 60)
ok("first: dt_max=0.5 s, halved dx 0.125 s", abs(0.01 ** 2 / 2e-4 - 0.5) < 1e-12 and abs(0.005 ** 2 / 2e-4 - 0.125) < 1e-12)
ok("first: dt=.48, dx=.005 gives r=1.92", abs(1e-4 * 0.48 / 0.005 ** 2 - 1.92) < 1e-12)

# ---- フォン・ノイマン：||C^n|| = max|G|^n（特異値で） ----
for name, C in [("ftcs", ftcs(12, 0.7)), ("central", central(12, 0.8)), ("upw", upw(11, 1.3)), ("lw", lw(12, 0.6))]:
    g = np.abs(np.linalg.eigvals(C)).max()
    nrm = np.linalg.norm(np.linalg.matrix_power(C, 7), 2)
    ok(f"norm {name}", abs(nrm - g ** 7) < 1e-9 * g ** 7, f"{nrm:.6g}")

# ---- 増幅率の絶対値の2乗：行列の固有値と比べる ----
J = 64
t = th(J)
s = np.sin(t / 2) ** 2


def eig_sorted(C):
    # 巡回行列の固有値は第1行の離散フーリエ変換
    return np.fft.ifft(C[0]) * len(C)


for c in (0.3, 0.8, 1.3):
    for nm, C, f in [("central", central(J, c), 1 + c * c * np.sin(t) ** 2),
                     ("upw", upw(J, c), 1 - 2 * c * (1 - c) * (1 - np.cos(t))),
                     ("lw", lw(J, c), 1 - 4 * c * c * (1 - c * c) * s ** 2)]:
        lam = eig_sorted(C)
        ok(f"|G|^2 {nm} c={c}", np.allclose(np.abs(lam) ** 2, f, atol=1e-12))
for J3 in (3, 5, 6, 7, 64):
    ok(f"central max sin^2>=3/4 J={J3}", np.max(np.sin(th(J3)) ** 2) >= 0.75 - 1e-12)
# dt = mu dx^2 の道筋では中心差分の |G|^n が有界
a, mu, T = 1.0, 0.5, 1.0
vals = []
for J in (32, 64, 128):
    dx = 1 / J
    dt = mu * dx * dx
    n = int(T / dt)
    c = a * dt / dx
    vals.append((1 + c * c) ** (n / 2))
ok("central on dt=mu dx^2 bounded by e^{a^2 mu T/2}", max(vals) <= math.exp(a * a * mu * T / 2) + 1e-12, vals)
# 固定した波なら c を固定しても |G|^n -> 1
vals = [(1 + 0.5 ** 2 * math.sin(2 * math.pi / J) ** 2) ** (J / 0.5 / 2) for J in (100, 1000, 10000)]
ok("central single mode converges", vals[0] > vals[1] > vals[2] and vals[2] - 1 < 0.005, vals)

# ---- 拡散：θ法 ----
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    for r in (0.3, 0.5, 0.9, 1.1, 5.0, 100.0):
        rho = np.abs(np.linalg.eigvals(theta_m(32, r, w))).max()
        pred = w >= 0.5 or r <= 1 / (2 * (1 - 2 * w)) + 1e-12
        ok(f"theta stab w={w} r={r}", (rho <= 1 + 1e-9) == pred)
        if 2 * r * (1 - w) <= 1:
            ok(f"theta nonneg w={w} r={r}", theta_m(32, r, w).min() >= -1e-12)
for r in (0.5, 0.5001):
    ok(f"ftcs nonneg r={r}", (ftcs(8, r).min() >= 0) == (r <= 0.5))


# ---- クランク・ニコルソン法の非負性の境目 ----
def cn_dir(N, r):
    A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    I = np.eye(N)
    return np.linalg.solve(I + r / 2 * A, I - r / 2 * A)


def threshold(f):
    lo, hi = 0.5, 10.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m).min() >= -1e-13 else (lo, m)
    return lo


t1 = threshold(lambda r: cn_dir(1, r))
t200 = threshold(lambda r: cn_dir(60, r))
tper = threshold(lambda r: theta_m(40, r, 0.5))
ok("CN threshold 1 interior point = 1", abs(t1 - 1) < 1e-9, t1)
ok("CN threshold long Dirichlet = 4-2sqrt2", abs(t200 - (4 - 2 * math.sqrt(2))) < 1e-6, t200)
ok("CN threshold long periodic = 3/2", abs(tper - 1.5) < 1e-6, tper)
e = np.zeros(40)
e[0] = 1
v = theta_m(40, 4.0, 0.5) @ e
ok("CN r=4 delta -> -1/3", abs(v[0] + 1 / 3) < 1e-6, v[0])
ok("CN G r=50 = -99/101", abs((1 - 100) / (1 + 100) + 0.980198) < 1e-6)
# pi^2*50 の厳密な倍率は事実上 0
ok("exact factor r=50 tiny", math.exp(-math.pi ** 2 * 50) < 1e-200)


# ---- 打ち切り誤差の次数 ----
def tau_ftcs(J, r, D=1.0):
    dx = 1 / J
    dt = r * dx * dx / D
    x = np.arange(J) * dx
    k = 2 * np.pi
    u0 = np.sin(k * x)
    # expm1 で桁落ちを避ける
    lhs = np.expm1(-D * k * k * dt) * u0 / dt
    rhs = -D * 4 * math.sin(k * dx / 2) ** 2 / dx ** 2 * u0
    chk = D * (np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1)) / dx ** 2
    assert np.allclose(chk, rhs, atol=1e-8)
    return np.abs(lhs - rhs).max()


for r, p in [(0.4, 2), (1 / 6, 4), (0.5, 2)]:
    o = math.log2(tau_ftcs(16, r) / tau_ftcs(32, r))
    ok(f"tau order r={r:.3f}", abs(o - p) < 0.1, o)
k = 2 * np.pi
dx = 1 / 64
r = 0.4
lead = dx * dx / 2 * (r - 1 / 6) * k ** 4
ok("tau leading coefficient", abs(tau_ftcs(64, r) / lead - 1) < 0.01)

# ---- CFL：初期値を依存域の外で変えても数値解は同じ ----
J = 200
x = np.arange(J) / J
dx = 1 / J
c, n = 1.5, 40  # 風上、右端の点 j=150
base = np.sin(2 * np.pi * x)
x0 = (150 - c * n) * dx  # 厳密な解が来る点
bump = np.where(np.abs(((x - x0 + 0.5) % 1) - 0.5) < 0.03, 1.0, 0.0)
U = np.linalg.matrix_power(upw(J, c), n)
ok("CFL identical numerics", abs((U @ (base + bump))[150] - (U @ base)[150]) <= 1e-12 * np.abs(U @ base).max(),
   (x0, (150 - n) * dx))
ok("CFL exact values differ", bump[int(round(x0 * J)) % J] == 1.0)

# ---- 移流拡散：|G|<=1 と c^2<=2r<=1 を総当たりで ----
t = np.linspace(0, 2 * np.pi, 4001)
mism = 0
for c in np.linspace(0, 1.5, 61):
    for r in np.linspace(0.005, 0.7, 70):
        if abs(c * c - 2 * r) < 2e-3 or abs(r - 0.5) < 2e-3:
            continue
        lam = 1 - r * (2 - np.exp(1j * t) - np.exp(-1j * t)) - c / 2 * (np.exp(1j * t) - np.exp(-1j * t))
        mism += (np.abs(lam).max() <= 1 + 1e-12) != (c * c <= 2 * r <= 1)
ok("adv-diff region", mism == 0, mism)


def steady(J, P, ul=0.0, ur=1.0, up=False):
    A = np.zeros((J - 1, J - 1))
    b = np.zeros(J - 1)
    for i in range(J - 1):
        lo, di, hi = (-(1 + P), 2 + P, -1.0) if up else (-(1 + P / 2), 2.0, -(1 - P / 2))
        A[i, i] = di
        if i > 0:
            A[i, i - 1] = lo
        else:
            b[i] -= lo * ul
        if i < J - 2:
            A[i, i + 1] = hi
        else:
            b[i] -= hi * ur
    return np.concatenate([[ul], np.linalg.solve(A, b), [ur]])


for J in (2, 5, 10, 21):
    for P in (0.5, 1.9, 2.0, 2.1, 5.0):
        d = np.diff(steady(J, P))
        mono = (d >= -1e-12).all() or (d <= 1e-12).all()
        ok(f"steady monotone J={J} P={P}", mono == (P <= 2))
    ok(f"steady upwind monotone J={J}", (np.diff(steady(J, 50.0, up=True)) >= -1e-12).all())
u = steady(10, 5.0)
z = (1 + 2.5) / (1 - 2.5)
ok("steady formula", np.allclose(u, (z ** np.arange(11) - 1) / (z ** 10 - 1)))
# 安定だが振動：c=0.2, r=0.04（P=5）を時間発展
c, r = 0.2, 0.04
v = np.zeros(11)
v[-1] = 1
for _ in range(20000):
    v[1:-1] = v[1:-1] - c / 2 * (v[2:] - v[:-2]) + r * (v[2:] - 2 * v[1:-1] + v[:-2])
ok("time march -> oscillating steady", np.allclose(v, steady(10, 5.0), atol=1e-8), np.round(v[-4:], 4))
ok("c^2<=2r<=1", c * c <= 2 * r <= 1)

# ---- 修正方程式 ----
for sch, c in [("up", 0.8), ("up", 0.25), ("lw", 0.8)]:
    errs, errm = [], []
    for J in (80, 160):
        dx = 1 / J
        x = np.arange(J) * dx
        dt = c * dx
        n = round(1 / dt)
        assert abs(n * dt - 1) < 1e-12
        M = upw(J, c) if sch == "up" else lw(J, c)
        u = np.linalg.matrix_power(M, n) @ np.sin(2 * np.pi * x)
        kk = 2 * np.pi
        if sch == "up":
            nu = dx * (1 - c) / 2
            w = math.exp(-nu * kk * kk) * np.sin(kk * (x - 1))
        else:
            omega = kk * (1 - (kk * dx) ** 2 * (1 - c * c) / 6)
            w = np.sin(kk * x - omega)
        errs.append(np.abs(u - np.sin(kk * (x - 1))).max())
        errm.append(np.abs(u - w).max())
    o0, o1 = math.log2(errs[0] / errs[1]), math.log2(errm[0] / errm[1])
    want = (1, 2) if sch == "up" else (2, 3)
    ok(f"modified eq {sch} c={c}", abs(o0 - want[0]) < 0.1 and abs(o1 - want[1]) < 0.2, (o0, o1))
for c in (0.3, 0.8):
    q = 0.02
    for nm, g, coef in [("up", 1 - c + c * np.exp(-1j * q), (1 - c) * (1 - 2 * c) / 6),
                        ("lw", 1 - 1j * c * np.sin(q) - 2 * c * c * np.sin(q / 2) ** 2, (1 - c * c) / 6)]:
        ratio = -np.angle(g) / (c * q)
        ok(f"phase {nm} c={c}", abs((1 - ratio) / q ** 2 - coef) < 1e-4, (1 - ratio) / q ** 2)


# ---- 波の方程式 ----
def wave_max(C, J, n, dirichlet=False, mode=None):
    m = J - 1 if mode is None else mode
    if dirichlet:
        x = np.arange(J + 1)
        u0 = np.sin(np.pi * m * x / J)
    else:
        u0 = np.cos(2 * np.pi * m * np.arange(J) / J)

    def lap(v):
        if dirichlet:
            out = np.zeros_like(v)
            out[1:-1] = v[2:] - 2 * v[1:-1] + v[:-2]
            return out
        return np.roll(v, -1) - 2 * v + np.roll(v, 1)

    prev, cur = u0, u0 + C * C / 2 * lap(u0)
    mx = np.abs(cur).max()
    for _ in range(n):
        prev, cur = cur, 2 * cur - prev + C * C * lap(cur)
        mx = max(mx, np.abs(cur).max())
    return mx


ok("wave C=.99 bounded", wave_max(0.99, 40, 4000, mode=20) < 1.001)
ok("wave C=1.01 grows", wave_max(1.01, 40, 200, mode=20) > 1e10)
# C=1, theta=pi：二重根 -1。(-1)^n n の形の解
J = 40
alt = (-1.0) ** np.arange(J)
prev, cur = 0 * alt, 0.01 * alt
for _ in range(1000):
    prev, cur = cur, 2 * cur - prev + (np.roll(cur, -1) - 2 * cur + np.roll(cur, 1))
ok("wave C=1 linear growth", abs(np.abs(cur).max() - 10.01) < 1e-8, np.abs(cur).max())

# ---- ポアソン方程式 ----
for Jp in (8, 16):
    h = 1 / Jp
    N = Jp - 1
    T = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h ** 2
    A = np.kron(T, np.eye(N)) + np.kron(np.eye(N), T)
    lam = np.linalg.eigvalsh(A)
    ok(f"poisson min/max J={Jp}", abs(lam[0] - 8 / h ** 2 * math.sin(math.pi * h / 2) ** 2) < 1e-8
       and abs(lam[-1] - 8 / h ** 2 * math.cos(math.pi * h / 2) ** 2) < 1e-6 and lam[0] >= 8)
    ok(f"cond J={Jp}", abs(lam[-1] / lam[0] - 1 / math.tan(math.pi * h / 2) ** 2) < 1e-8)
    R = np.eye(N * N) - h * h / 4 * A
    ok(f"jacobi radius J={Jp}", abs(np.abs(np.linalg.eigvalsh(R)).max() - math.cos(math.pi * h)) < 1e-12)

# 反復回数（h=1/50、f=1、0 から出発し、誤差の2ノルムが初めの 1e-6 倍以下になる回数）
Jp = 50
h = 1 / Jp
N = Jp - 1
T = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(N, N))
A = ((sp.kron(T, sp.eye(N)) + sp.kron(sp.eye(N), T)) / h ** 2).tocsc()
f = np.ones(N * N)
ue = spl.spsolve(A, f)
target = 1e-6 * np.linalg.norm(ue)
D = sp.diags(A.diagonal())
L = sp.tril(A, -1)
U = sp.triu(A, 1)


def count(M, Nm):
    # M は下三角行列。並べ替えなしの LU 分解を使い回して、M u_new = Nm u + f を解く
    lu = spl.splu(M.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0)
    Nm = Nm.tocsr()
    u = np.zeros(N * N)
    for k in range(1, 100000):
        u = lu.solve(Nm @ u + f)
        if np.linalg.norm(u - ue) <= target:
            return k


nJ = count(D, -(L + U))
nGS = count(D + L, -U)
w = 2 / (1 + math.sin(math.pi * h))
nSOR = count(D / w + L, (1 / w - 1) * D - U)


def cg():
    u = np.zeros(N * N)
    r = f.copy()
    p = r.copy()
    for k in range(1, 10000):
        Ap = A @ p
        al = r @ r / (p @ Ap)
        u += al * p
        rn = r - al * Ap
        if np.linalg.norm(u - ue) <= target:
            return k
        p = rn + rn @ rn / (r @ r) * p
        r = rn


nCG = cg()
L6 = math.log(1e6)
est = (2 * L6 / (math.pi * h) ** 2, L6 / (math.pi * h) ** 2, L6 / (2 * math.pi * h), math.log(2e6) / (math.pi * h))
print("   iterations J/GS/SOR/CG:", nJ, nGS, nSOR, nCG, "estimates:", [round(e) for e in est])
ok("iter Jacobi about 2x GS", 1.9 < nJ / nGS < 2.1)
ok("iter Jacobi near estimate", abs(nJ / est[0] - 1) < 0.05)
ok("CG below its bound", nCG <= est[3])
ITER = (nJ, nGS, nSOR, nCG)

# ---- 非正規の例（ディリクレの風上差分） ----
N, c, n = 40, 1.6, 20
C = (1 - c) * np.eye(N) + c * np.eye(N, k=-1)
ok("nonnormal eig", np.allclose(np.linalg.eigvals(C), 1 - c))
v = (-1.0) ** np.arange(1, N + 1)
w = np.linalg.matrix_power(C, n) @ v
lb = (2 * c - 1) ** n * math.sqrt((N - n) / N)
ok("nonnormal lower bound", np.linalg.norm(w) / np.linalg.norm(v) >= lb * (1 - 1e-12), (lb, np.linalg.norm(w) / np.linalg.norm(v)))
peak = max(np.linalg.norm(np.linalg.matrix_power(C, m), 2) for m in range(1, 201))
late = np.linalg.norm(np.linalg.matrix_power(C, 400), 2)
ok("nonnormal transient then decay", peak > lb and late < 1e-10, f"peak={peak:.3g} late={late:.3g} lb={lb:.3g}")

# ---- 演習 ----
D = 1e-4
ok("A1", abs(0.02 ** 2 / (2 * D) - 2) < 1e-12 and 600 / 2 == 300 and abs(0.01 ** 2 / (2 * D) - 0.5) < 1e-12)
ok("A2", abs(0.3 * 0.1 / 0.05 - 0.6) < 1e-12 and abs(0.3 * 0.05 * 0.4 / 2 - 0.003) < 1e-12)
ok("A3", abs(0.01 / 240 - 4.1667e-5) < 1e-9 and 2 * 240 / 0.01 == 48000)
# B2 CTCS：2段の同伴行列の固有値
for c in (0.5, 0.99, 1.2):
    mx = 0
    for q in np.linspace(0, 2 * np.pi, 801):
        M = np.array([[-2j * c * math.sin(q), 1], [1, 0]])
        mx = max(mx, np.abs(np.linalg.eigvals(M)).max())
    ok(f"B2 leapfrog c={c}", (mx <= 1 + 1e-7) == (c <= 1), mx)
M = np.array([[-2j, 1], [1, 0]])
ok("B2 double root at c=1", abs(np.linalg.norm(np.linalg.matrix_power(M, 400), 2) / 400 - 2) < 0.02,
   np.linalg.norm(np.linalg.matrix_power(M, 400), 2))
# B3 ラックス・フリードリヒス
for c in (0.5, 1.0, 1.2):
    lam = eig_sorted(circ(64, {-1: 0.5 + c / 2, 1: 0.5 - c / 2}))
    ok(f"B3 LF c={c}", (np.abs(lam).max() <= 1 + 1e-12) == (c <= 1))
    J, k = 400, 2 * np.pi
    dx = 1 / J
    dt = c * dx
    g = 0.5 * (np.exp(1j * k * dx) * (1 - c) + np.exp(-1j * k * dx) * (1 + c))
    nu = -math.log(abs(g)) / dt / k ** 2
    ok(f"B3 numerical diffusion c={c}", abs(nu - dx * dx / (2 * dt) * (1 - c * c)) < 0.01 * dx * dx / (2 * dt))
# B4
kap = 0.5
for dt, st, nn in [(0.39, True, True), (0.43, True, False), (0.46, False, False)]:
    C = circ(50, {-1: dt, 0: 1 - 2 * dt - kap * dt, 1: dt})
    ok(f"B4 dt={dt}", (np.abs(np.linalg.eigvalsh(C)).max() <= 1 + 1e-12) == st and (C.min() >= 0) == nn)
ok("B4 limits", abs(2 / 4.5 - 0.4444444) < 1e-6 and abs(1 / 2.5 - 0.4) < 1e-12)


# C1 後退オイラー、中心差分
def be_ad(N, c, r):
    return (1 + 2 * r) * np.eye(N) + (c / 2 - r) * np.eye(N, k=1) - (r + c / 2) * np.eye(N, k=-1)


for c in (0.1, 0.5, 2.0, 5.0):
    for r in (0.1, 0.4, 1.0, 3.0):
        if abs(c) <= 2 * r:
            ok(f"C1 nonneg c={c} r={r}", np.linalg.inv(be_ad(12, c, r)).min() >= -1e-14)
        else:
            ok(f"C1 negative c={c} r={r}", np.linalg.inv(be_ad(2, c, r))[0, 1] < 0)
        lam = 1 + 4 * r * s + 1j * c * np.sin(th(64))
        ok(f"C1 |G|<=1 c={c} r={r}", np.abs(1 / lam).max() <= 1 + 1e-12)
# C2 2次元
for Jp in (6, 10):
    h = 1 / Jp
    N = Jp - 1
    T = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))
    K = np.kron(T, np.eye(N)) + np.kron(np.eye(N), T)  # h^2 A
    rad = lambda r: np.abs(np.linalg.eigvalsh(np.eye(N * N) - r * K)).max()
    rs = np.linspace(0.2, 0.3, 101)
    ok(f"C2 best r=1/4 J={Jp}", abs(rs[np.argmin([rad(r) for r in rs])] - 0.25) < 1e-9)
    rc = 1 / (4 * math.cos(math.pi * h / 2) ** 2)
    ok(f"C2 boundary J={Jp}", rad(rc * 0.999) < 1 < rad(rc * 1.001))
for r in (0.25, 0.2501):
    q = th(64)
    S = np.sin(q / 2) ** 2
    g = 1 - 4 * r * (S[:, None] + S[None, :])
    ok(f"C2 von Neumann r={r}", (np.abs(g).max() <= 1 + 1e-12) == (r <= 0.25))

# ---- 端の扱いの反例（切り詰めた半直線で、端の影響が届く範囲を比べる） ----
r, N, n = 0.4, 80, 20
j = np.arange(N + 1)
u = 0.5 ** j.astype(float)
for _ in range(n):
    v = u.copy()
    v[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
    v[0] = 3 * v[1] - 2 * v[2]
    u = v
ok("boundary cex growth (1+r/2)^n", np.allclose(u[:40] / 0.5 ** j[:40], (1 + r / 2) ** n, rtol=1e-9), u[0])

# ---- 移流のスキームの打ち切り誤差の次数 ----
for sch, want in (("up", 1), ("lw", 2)):
    es = []
    for J in (64, 128):
        dx = 1 / J
        dt = 0.8 * dx
        x = np.arange(J) * dx
        M = upw(J, 0.8) if sch == "up" else lw(J, 0.8)
        es.append(np.abs(np.sin(2 * np.pi * (x - dt)) - M @ np.sin(2 * np.pi * x)).max() / dt)
    ok(f"adv tau order {sch}", abs(math.log2(es[0] / es[1]) - want) < 0.1, es)

# ---- 演習 A4, C3 ----
ok("A4", abs(2 * 0.10 / 2.0 - 0.10) < 1e-12)
for J in (50, 100, 200):
    h = 1 / J
    for cmax in (0.6, 1.0):
        lam = cmax / 1.5
        dt = lam * h
        cj = lam * (1 + 0.5 * np.sin(2 * np.pi * np.arange(J) * h))
        K = circ(J, {1: 0.5, -1: -0.5})
        Lm = circ(J, {-1: -1, 0: 2, 1: -1})
        C = np.eye(J) - np.diag(cj) @ K - np.diag(cj ** 2) @ Lm / 2
        Q = (1 + 15 * math.pi * dt) * np.eye(J) - Lm.T @ np.diag(cj ** 2 * (1 - cj ** 2) / 4) @ Lm - C.T @ C
        ok(f"C3 energy inequality J={J} cmax={cmax}", np.linalg.eigvalsh((Q + Q.T) / 2)[0] >= -1e-10)
        M, peak = np.eye(J), 1.0
        for m in range(1, int(1 / dt) + 1):
            M = C @ M
            if m % 10 == 0:
                peak = max(peak, np.linalg.norm(M, 2))
        ok(f"C3 norm bounded J={J} cmax={cmax}", peak < 2, peak)

# ---- SOR 法：最適な omega で固有値 omega-1 が対角化できないこと（小さい J）と k rho^k の形（J=50） ----
def sor2d(J, w):
    n = J - 1
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A = np.kron(T, np.eye(n)) + np.kron(np.eye(n), T)
    D = np.diag(np.diag(A))
    return np.linalg.solve(D + w * np.tril(A, -1), (1 - w) * D - w * np.triu(A, 1)), A


for J in (3, 4, 6):
    M, _ = sor2d(J, 2 / (1 + math.sin(math.pi / J)))
    N = M - (2 / (1 + math.sin(math.pi / J)) - 1) * np.eye(len(M))
    nul = []
    for p in (1, 2):
        sv = np.linalg.svd(np.linalg.matrix_power(N, p), compute_uv=False)
        nul.append(int((sv < 1e-9 * sv[0]).sum()))
    ok(f"SOR not diagonalizable J={J}", nul == [1, 2], nul)

w = 2 / (1 + math.sin(math.pi / 50))
M, A = sor2d(50, w)
e = -np.linalg.solve(A, np.full(len(A), 1 / 50 ** 2))
e0 = np.linalg.norm(e)
ratios = []
for k in range(1, 301):
    e = M @ e
    if k >= 60:
        ratios.append(np.linalg.norm(e) / (e0 * k * (w - 1) ** k))
ok("SOR error / (k rho^k) nearly constant", 0.25 < min(ratios) and max(ratios) < 0.4, (min(ratios), max(ratios)))

print("iterations", ITER)
print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
print("failed:", bad)
sys.exit(1 if bad else 0)
