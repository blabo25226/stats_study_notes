"""第27章の数値・恒等式・有限の反例の確認。不一致なら非0で終わる。

本文の式を写すだけにせず、数値積分・差分・固有値計算など別の方法で同じ値になることを見る。
"""
import sys

import numpy as np

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


def trap(y, x):
    return np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2


# --- 調和振動子: エルミート関数を3項漸化式で作り、差分の H を当てる ---
x = np.linspace(-14, 14, 14001)
h = x[1] - x[0]
phi = [np.pi**-0.25 * np.exp(-x**2 / 2)]
phi.append(np.sqrt(2) * x * phi[0])
for n in range(1, 40):
    phi.append(np.sqrt(2 / (n + 1)) * x * phi[n] - np.sqrt(n / (n + 1)) * phi[n - 1])
for n in range(6):
    u = phi[n]
    d2 = (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2
    res = -0.5 * d2 + 0.5 * x[1:-1] ** 2 * u[1:-1] - (n + 0.5) * u[1:-1]
    check(np.sqrt(np.sum(res**2) * h) < 1e-4, f"H phi_{n}")
    for m in range(6):
        check(abs(trap(u * phi[m], x) - (n == m)) < 1e-10, f"ortho {n},{m}")
check(np.allclose(phi[2], (2 * x**2 - 1) * phi[0] / np.sqrt(2)), "phi2")
# (H2) を外した例 u = exp(x^2/2): H u = -u/2
xs = np.linspace(-2, 2, 4001)
hs = xs[1] - xs[0]
w = np.exp(xs**2 / 2)
r = -0.5 * (w[2:] - 2 * w[1:-1] + w[:-2]) / hs**2 + 0.5 * xs[1:-1] ** 2 * w[1:-1] + 0.5 * w[1:-1]
check(np.max(np.abs(r)) < 1e-4, "exp(x^2/2)")
# 行列要素と ΔQ, ΔP（微分は数値微分）
for n in range(5):
    du = np.gradient(phi[n], h, edge_order=2)
    dq2 = trap(x**2 * phi[n] ** 2, x)
    dp2 = trap(du**2, x)
    check(abs(dq2 - (n + 0.5)) < 1e-8 and abs(dp2 - (n + 0.5)) < 1e-4, f"DQ DP {n}")
for t in (0.0, 0.7, 2.0):
    psi = (np.exp(-0.5j * t) * phi[0] + np.exp(-1.5j * t) * phi[1]) / np.sqrt(2)
    check(abs(trap(x * abs(psi) ** 2, x) - np.cos(t) / np.sqrt(2)) < 1e-9, "B3 mean")
# メーラーの核
for t in (0.6, 1.3):
    for a, b in ((0.0, 0.0), (0.5, -1.0), (1.2, 0.8)):
        ia, ib = np.argmin(abs(x - a)), np.argmin(abs(x - b))
        a_, b_ = x[ia], x[ib]
        series = sum(np.exp(-t * (n + 0.5)) * phi[n][ia] * phi[n][ib] for n in range(40))
        kernel = (2 * np.pi * np.sinh(t)) ** -0.5 * np.exp(
            -((a_**2 + b_**2) * np.cosh(t) - 2 * a_ * b_) / (2 * np.sinh(t)))
        check(abs(series - kernel) < 1e-8, f"Mehler {t},{a},{b}")

# --- 不確定性: ガウス型で等号、ほかの関数で不等号 ---
def spreads(u):
    u = u / np.sqrt(trap(abs(u) ** 2, x))
    q = trap(x * abs(u) ** 2, x)
    du = np.gradient(u, h, edge_order=2)
    p = trap((np.conj(u) * (-1j) * du), x).real
    dQ = np.sqrt(trap((x - q) ** 2 * abs(u) ** 2, x))
    dP = np.sqrt(trap(abs(-1j * du - p * u) ** 2, x))
    return dQ, dP


s, q0, p0 = 0.8, 0.3, 1.7
dQ, dP = spreads(np.exp(-(x - q0) ** 2 / (4 * s**2) + 1j * p0 * x))
check(abs(dQ - s) < 1e-6 and abs(dP - 1 / (2 * s)) < 1e-5, "Gaussian")
dQ, dP = spreads(np.exp(-np.abs(x)) + 0j)
check(dQ * dP > 0.5 + 0.1, "non-Gaussian")

# --- 区間の反例: <P_max(x psi), psi> - <x psi, P0 psi> = -i ---
y = np.linspace(0, 1, 200001)
for n in (-2, 0, 1, 3):
    psi = np.exp(2j * np.pi * n * y)
    dxpsi = np.gradient(y * psi, y[1] - y[0], edge_order=2)
    lhs = trap(-1j * dxpsi * np.conj(psi), y)
    rhs = trap(y * psi * np.conj(2 * np.pi * n * psi), y)
    check(abs(lhs - rhs + 1j) < 1e-5, f"boundary term n={n}")
# ワイルの関係が [0,1] の周期の組で破れる
u = lambda z: np.exp(np.cos(2 * np.pi * z))
s, t = 0.3, 1.0
z = np.linspace(0, 1, 1001)[:-1]
wrap = (z + s) % 1
left = np.exp(1j * t * wrap) * u(wrap)
right = np.exp(1j * s * t) * np.exp(1j * t * z) * u(wrap)
bad = z + s >= 1
check(np.allclose(left[~bad], right[~bad]), "Weyl inside")
check(np.allclose(left[bad], np.exp(-1j * t) * right[bad]) and not np.allclose(left, right), "Weyl broken")

# --- 切った行列（A3） ---
a = np.array([[0, 1, 0], [0, 0, np.sqrt(2)], [0, 0, 0]])
Q = (a + a.T) / np.sqrt(2)
P = (a - a.T) / (1j * np.sqrt(2))
check(np.allclose(Q @ P - P @ Q, 1j * np.diag([1, 1, -2])), "A3")

# --- 2準位（A1） ---
A = np.array([[0, 1], [1, 0]])
for t in (0.0, 0.4, 2.5):
    w_ = 1.3
    psi = np.array([1, np.exp(-1j * w_ * t)]) / np.sqrt(2)
    val, vec = np.linalg.eigh(A)
    prob = abs(vec[:, 1].conj() @ psi) ** 2
    check(abs(prob - (1 + np.cos(w_ * t)) / 2) < 1e-12, "A1 prob")
    check(abs((psi.conj() @ A @ psi) - np.cos(w_ * t)) < 1e-12, "A1 mean")

# --- クーロン: e^{-Zr/2} のレイリー商と、動径の差分の最低固有値 ---
for Z in (1.0, 2.0, 3.0):
    r = np.linspace(1e-9, 80 / Z, 400001)
    u0 = np.exp(-Z * r / 2)
    du0 = np.gradient(u0, r[1] - r[0], edge_order=2)
    norm2 = trap(4 * np.pi * r**2 * u0**2, r)
    energy = trap(4 * np.pi * r**2 * du0**2, r) - Z * trap(4 * np.pi * r * u0**2, r)
    check(abs(norm2 - 8 * np.pi / Z**3) < 1e-5 * norm2, "norm u0")
    check(abs(energy / norm2 + Z**2 / 4) < 1e-5, f"Rayleigh Z={Z}")
# 半直線の -u'' - Z u / r（別の方法）。最低値は -Z^2/4
R, N = 40.0, 3999
hh = R / (N + 1)
rr = hh * np.arange(1, N + 1)
M = np.diag(2 / hh**2 - 1 / rr) - np.eye(N, k=1) / hh**2 - np.eye(N, k=-1) / hh**2
ev = np.linalg.eigvalsh(M)[:3]
check(abs(ev[0] + 0.25) < 1e-4, f"radial ground {ev[0]}")
check(abs(ev[1] + 1 / 16) < 1e-4, f"radial second {ev[1]}")
# フーリエ変換 F(e^{-a r}) = (2π)^{-3/2} 8πa/(a^2+k^2)^2
for a_ in (0.5, 1.5):
    r = np.linspace(0, 60 / a_, 600001)
    for k in (0.3, 2.0):
        num = (2 * np.pi) ** -1.5 * 4 * np.pi / k * trap(r * np.exp(-a_ * r) * np.sin(k * r), r)
        check(abs(num - (2 * np.pi) ** -1.5 * 8 * np.pi * a_ / (a_**2 + k**2) ** 2) < 1e-7, "Fourier")
# 定数: (2π)^{-3} ∫ (1+|ξ|^2)^{-2} = 1/(8π)、2√π/√(8π) = 1/√2
th = np.linspace(0, np.pi / 2, 100001)  # r = tan θ
val = 4 * np.pi * trap(np.sin(th) ** 2, th) / (2 * np.pi) ** 3
check(abs(val - 1 / (8 * np.pi)) < 1e-10, "Sobolev constant")
check(abs(2 * np.sqrt(np.pi) / np.sqrt(8 * np.pi) - 2**-0.5) < 1e-14, "constant")
# (i) の不等式を球対称な関数で試す: ||Z u/r|| <= (Z/√2)√λ ||Δu|| + Z(λ^{-3/2}/√2+1)||u||
r = np.linspace(1e-6, 40, 400001)
dr = r[1] - r[0]
L2 = lambda f: np.sqrt(trap(4 * np.pi * r**2 * f**2, r))
for f, lap in [
    (np.exp(-r**2), (4 * r**2 - 6) * np.exp(-r**2)),
    (np.exp(-9 * r**2), (324 * r**2 - 54) * np.exp(-9 * r**2)),
    ((1 + r) * np.exp(-r), (r - 3) * np.exp(-r)),
]:
    for lam in (0.01, 0.3, 1.0, 10.0):
        lhs = L2(f / r)
        rhs = lam**0.5 / 2**0.5 * L2(lap) + (lam**-1.5 / 2**0.5 + 1) * L2(f)
        check(lhs <= rhs, f"relative bound lam={lam}")
# 基底状態変換の平方完成（非球対称でない試行関数でも下限）: h[u] >= -Z^2/4 ||u||^2
for c in (0.2, 0.7, 1.5, 4.0):
    f = np.exp(-c * r**2)
    df = -2 * c * r * f
    hZ = trap(4 * np.pi * r**2 * df**2, r) - 2 * trap(4 * np.pi * r * f**2, r)
    check(hZ >= -1.0 * L2(f) ** 2, f"lower bound c={c}")
# 2中心（B4）の重み
for Z1, Z2 in ((1, 1), (1, 3), (2.5, 0.5)):
    w1 = np.linspace(1e-3, 1 - 1e-3, 99999)
    g = Z1**2 / w1 + Z2**2 / (1 - w1)
    check(abs(g.min() - (Z1 + Z2) ** 2) < 1e-4, "B4 weights")
# -c/|x|^2 の尺度変換: ||u/r^2||, ||Δu|| はともに λ^{1/2} 倍
f = lambda z: np.where((z > 1) & (z < 2), np.exp(-1 / np.clip((z - 1) * (2 - z), 1e-12, None)), 0.0)
ratios = []
for lam in (1.0, 4.0):
    rr = np.linspace(1e-3, 3, 300001) / lam
    v = f(lam * rr)
    ratios.append(np.sqrt(trap(4 * np.pi * rr**2 * (v / rr**2) ** 2, rr)))
check(abs(ratios[1] / ratios[0] - 2.0) < 1e-6, "scaling")

# --- 周期と twisted の固有値（B2）: 差分で最小固有値 ---
for theta in (0.5, np.pi, 5.0):
    M_ = 400
    hh = 1 / M_
    Mat = (np.diag(2 * np.ones(M_)) - np.eye(M_, k=1) - np.eye(M_, k=-1)).astype(complex)
    Mat[M_ - 1, 0] = -np.exp(1j * theta)
    Mat[0, M_ - 1] = -np.exp(-1j * theta)
    ev = np.linalg.eigvalsh(Mat / hh**2)[:2]
    exact = sorted((theta + 2 * np.pi * n) ** 2 for n in range(-3, 4))[:2]
    check(np.allclose(ev, exact, rtol=1e-3), f"B2 theta={theta}: {ev} {exact}")

# --- 本文の追加の例 ---
# e^{-|x|}: ΔQ^2 = 1/2, ΔP^2 = 1
r = np.linspace(0, 60, 600001)
check(abs(2 * trap(r**2 * np.exp(-2 * r), r) - 0.5) < 1e-8, "exp dQ")
check(abs(2 * trap(np.exp(-2 * r), r) - 1) < 1e-8, "exp norm")
# ノイマン展開の係数と、ノルム・時間変化
z = np.linspace(0, 1, 20001)
psi0 = np.sqrt(2) * np.sin(np.pi * z)
c0 = trap(psi0, z)
check(abs(c0 - 2 * np.sqrt(2) / np.pi) < 1e-8, "c0")
tot = c0**2
for n in range(1, 61):
    cn = trap(psi0 * np.sqrt(2) * np.cos(n * np.pi * z), z)
    ref = 0 if n % 2 else 4 / (np.pi * (1 - n**2))
    check(abs(cn - ref) < 1e-6, f"c{n}")
    tot += cn**2
check(abs(tot - 1) < 1e-5, "parseval")
def evolve(t):
    out = c0 * np.ones_like(z, dtype=complex)
    for n in range(2, 61, 2):
        out = out + 4 / (np.pi * (1 - n**2)) * np.exp(-1j * t * (n * np.pi) ** 2) * np.sqrt(2) * np.cos(n * np.pi * z)
    return abs(out) ** 2
check(np.max(np.abs(evolve(0.1) - evolve(0.0))) > 0.1, "Neumann evolution moves")
# 右シフト: 有限に切らずに S*S - SS* の作用を1本ずつ確かめる
for k in range(5):
    e_k = np.zeros(8); e_k[k] = 1
    S = np.eye(9, 8, k=-1)          # ℓ^2 の先頭 8 次元から 9 次元へ
    left_part = S.T @ (S @ e_k)     # S*S e_k
    right_part = np.eye(8, 8, k=-1) @ (np.eye(8, 8, k=1) @ e_k)  # SS* e_k
    check(np.allclose(left_part - right_part, e_k if k == 0 else 0 * e_k), f"shift {k}")
# 混合と重ね合わせ
A = np.array([[0, 1], [1, 0]]); rho = np.eye(2) / 2; v = np.ones(2) / np.sqrt(2)
check(abs(np.trace(rho @ A)) < 1e-14 and abs(v @ A @ v - 1) < 1e-14, "mixed")
# ワイル列: ||(ξ^2-k^2) g_n|| <= (2|k|+1)/n
for k in (0.0, 1.5):
    for n in (2, 10, 50):
        xi = np.linspace(k - 1 / n, k + 1 / n, 20001)[1:-1]
        g = np.exp(-1 / (1 - (n * (xi - k)) ** 2))
        g /= np.sqrt(trap(g**2, xi))
        check(np.sqrt(trap((xi**2 - k**2) ** 2 * g**2, xi)) <= (2 * abs(k) + 1) / n, f"Weyl {k},{n}")

# 2s の固有値（動径の式を数値微分で確かめる）
for Z in (1.0, 2.5):
    a_ = Z / 4
    r = np.linspace(0.5, 30, 300001)
    u1 = (1 - a_ * r) * np.exp(-a_ * r)
    d1 = np.gradient(u1, r[1] - r[0], edge_order=2)
    d2 = np.gradient(d1, r[1] - r[0], edge_order=2)
    res = -d2 - 2 * d1 / r - Z / r * u1 + a_**2 * u1
    check(np.max(np.abs(res[10:-10])) < 1e-5, f"2s Z={Z}")
    r = np.linspace(0, 120 / Z, 300001)
    overlap = trap(r**2 * (1 - a_ * r) * np.exp(-a_ * r) * np.exp(-Z * r / 2), r)
    check(abs(overlap) < 1e-8, "orthogonal")
# 調和振動子の平均の運動（有限個の固有関数）
coef = np.array([0.6, 0.5 + 0.3j, 0.2 - 0.4j]); coef /= np.linalg.norm(coef)
def psi_t(t):
    return sum(c_ * np.exp(-1j * (n + 0.5) * t) * phi[n] for n, c_ in enumerate(coef))
def mean_q(u):
    return trap(x * abs(u) ** 2, x)
def mean_p(u):
    return trap(np.conj(u) * (-1j) * np.gradient(u, h, edge_order=2), x).real
q0, p0 = mean_q(psi_t(0)), mean_p(psi_t(0))
for t in (0.4, 2.2):
    check(abs(mean_q(psi_t(t)) - (q0 * np.cos(t) + p0 * np.sin(t))) < 1e-4, "Ehrenfest q")
    check(abs(mean_p(psi_t(t)) - (p0 * np.cos(t) - q0 * np.sin(t))) < 1e-4, "Ehrenfest p")
check(np.allclose(psi_t(2 * np.pi), -psi_t(0)), "period")
# e^{-tH} の大きい t
f = np.exp(-(x - 1) ** 2)
cn = [trap(f * phi[n], x) for n in range(30)]
for t, tol in ((20.0, 0.1), (200.0, 0.01)):
    val = sum(np.exp(-t * (n + 0.5)) * cn[n] ** 2 for n in range(30))
    check(abs(-np.log(val) / t - 0.5) < tol, f"ground t={t}")

# ビリアル関係
for Z in (1.0, 3.0):
    r = np.linspace(1e-9, 80 / Z, 400001)
    u0 = np.exp(-Z * r / 2)
    du0 = np.gradient(u0, r[1] - r[0], edge_order=2)
    n2 = trap(r**2 * u0**2, r)
    kin = trap(r**2 * du0**2, r) / n2
    pot = -Z * trap(r * u0**2, r) / n2
    check(abs(kin - Z**2 / 4) < 1e-5 and abs(pot + Z**2 / 2) < 1e-5, "virial")

# ロバートソン型の不等式を、複素エルミート行列と固定したベクトルで確かめる
Am = np.array([[1, 2 - 1j, 0], [2 + 1j, 0, 1j], [0, -1j, -1]])
Bm = np.array([[0, 1j, 1], [-1j, 2, 0], [1, 0, 1]])
for v in ([1, 0, 0], [1, 1j, -1], [0.3, 0.5 - 0.2j, 0.9j]):
    v = np.array(v, dtype=complex); v /= np.linalg.norm(v)
    da = np.linalg.norm(Am @ v - (v.conj() @ Am @ v) * v)
    db = np.linalg.norm(Bm @ v - (v.conj() @ Bm @ v) * v)
    rhs = 0.5 * abs(np.vdot(Bm @ v, Am @ v) - np.vdot(Am @ v, Bm @ v))
    check(da * db >= rhs - 1e-12, "Robertson")

if fails:
    print("FAIL", fails)
    sys.exit(1)
print(f"all {count} checks passed")
