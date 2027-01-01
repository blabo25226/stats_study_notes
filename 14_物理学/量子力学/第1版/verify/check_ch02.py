"""第2章の本文と解答の式・数値を、行列の直接計算（対角化、数値積分、総当たり）で確かめる。

本文の閉じた式は右辺にだけ使い、左辺は別の計算で作る。不一致があれば assert で非0終了する。
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(20270101)
I2 = np.eye(2)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1, -1]).astype(complex)
PAULI = [SX, SY, SZ]
HBAR = 6.62607015e-34 / (2 * math.pi)
GAMMA_E = 1.76085962784e11  # CODATA 2022（大きさ）
GAMMA_P = 2.6752218708e8    # CODATA 2022
GAMMA_Q = 2.675e8           # 演習の問題文で与える丸めた値
TOL = 1e-9


def close(a, b, tol=TOL):
    assert np.allclose(a, b, atol=tol, rtol=0), (a, b)


def dag(m):
    return m.conj().T


def unit(n):
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    return v / np.linalg.norm(v)


def herm(n, vals=None):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    if vals is None:
        m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        return (m + dag(m)) / 2
    return q @ np.diag(vals) @ dag(q)


def projectors(a, digits=7):
    w, v = np.linalg.eigh(a)
    out = {}
    for x, col in zip(w, v.T):
        key = round(float(x), digits) + 0.0
        out[key] = out.get(key, 0) + np.outer(col, col.conj())
    return out


def ev(m, psi):
    return np.vdot(psi, m @ psi)


def expm_h(h, t):
    w, v = np.linalg.eigh(h)
    return v @ np.diag(np.exp(-1j * w * t)) @ dag(v)


def sd(a, psi):
    return math.sqrt(max(ev(a @ a, psi).real - ev(a, psi).real ** 2, 0.0))


# ---- (1) ボルン則、(2) 時間発展、(6) 不確定性 ----
for trial in range(300):
    n = int(rng.integers(2, 6))
    vals = rng.integers(-2, 3, size=n).astype(float) if trial % 2 else None  # 縮退を含める
    A, B, psi = herm(n, vals), herm(n), unit(n)
    P = projectors(A)
    p = {a: np.linalg.norm(Pa @ psi) ** 2 for a, Pa in P.items()}
    close(sum(p.values()), 1)
    mean = sum(a * q for a, q in p.items())
    close(mean, ev(A, psi).real, 1e-6)
    close(sum((a - mean) ** 2 * q for a, q in p.items()), sd(A, psi) ** 2, 1e-6)
    ph = np.exp(1j * rng.uniform(0, 6))
    for a, Pa in P.items():
        close(np.linalg.norm(Pa @ (ph * psi)) ** 2, p[a])
        if p[a] > 1e-8:
            post = Pa @ psi / math.sqrt(p[a])
            close(np.linalg.norm(Pa @ post) ** 2, 1)
    # 時間発展：ルンゲ・クッタ法で iψ'=Hψ を解いて指数関数と比べる（ħ=1）
    if trial < 40:
        H, t, m = B, 0.7, 700
        y, h = psi.copy(), t / m
        f = lambda z: -1j * (H @ z)
        for _ in range(m):
            k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        U = expm_h(H, t)
        close(y, U @ psi, 1e-6)
        close(dag(U) @ U, np.eye(n))
        d = 1e-5
        num = (ev(A, expm_h(H, t + d) @ psi) - ev(A, expm_h(H, t - d) @ psi)) / (2 * d)
        close(num, 1j * ev(H @ A - A @ H, U @ psi), 1e-5)
    lhs = (sd(A, psi) * sd(B, psi)) ** 2
    dA, dB = A - ev(A, psi).real * np.eye(n), B - ev(B, psi).real * np.eye(n)
    cov = ev(dA @ dB + dB @ dA, psi).real / 2
    com = abs(ev(A @ B - B @ A, psi)) / 2
    assert lhs >= cov ** 2 + com ** 2 - 1e-8
    if n == 2:
        close(lhs, cov ** 2 + com ** 2, 1e-7)  # C^2 では強い形が等号

# ---- (7) 同時対角化：可換な組（縮退あり）と、順序に依らないこと ----
for _ in range(200):
    n = int(rng.integers(2, 6))
    q, _r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    A = q @ np.diag(rng.integers(0, 2, n)) @ dag(q)
    B = q @ np.diag(rng.integers(0, 3, n)) @ dag(q)
    psi = unit(n)
    PA, QB = projectors(A), projectors(B)
    close(A @ B, B @ A)
    tot = 0.0
    for (a, P), (b, Q) in itertools.product(PA.items(), QB.items()):
        x = np.linalg.norm(Q @ P @ psi) ** 2
        close(x, np.linalg.norm(P @ Q @ psi) ** 2)
        tot += x
    close(tot, 1)
    # A の縮退した固有空間内で B を対角化して作った基底が共通固有基底になる
    basis = []
    for a, P in PA.items():
        w, v = np.linalg.eigh(P)
        V = v[:, w > 0.5]
        _, u = np.linalg.eigh(dag(V) @ B @ V)
        basis.append(V @ u)
    W = np.hstack(basis)
    close(dag(W) @ W, np.eye(n))
    for M in (A, B):
        D = dag(W) @ M @ W
        close(D, np.diag(np.diag(D)), 1e-8)

# ---- ボルン則の反例（非エルミート）と縮退の例 ----
N = np.array([[1, 1], [0, -1]], float)
w, v = np.linalg.eig(N)
e2 = np.array([0.0, 1.0])
tot = sum(abs(np.vdot(v[:, i] / np.linalg.norm(v[:, i]), e2)) ** 2 for i in range(2))
close(sorted(w.real), [-1, 1]); close(tot, 4 / 5)
A = np.diag([1.0, 1.0, -1.0]); B = np.zeros((3, 3)); B[0, 1] = B[1, 0] = 1
psi = np.ones(3) / math.sqrt(3)
P1 = projectors(A)[1.0]
post = P1 @ psi / np.linalg.norm(P1 @ psi)
close(np.linalg.norm(P1 @ psi) ** 2, 2 / 3)
close(np.linalg.norm(projectors(B)[1.0] @ post) ** 2, 1)
close(sum(0.5 * np.linalg.norm(projectors(B)[1.0] @ e) ** 2 for e in np.eye(3)[:2]), 0.5)

# ---- (3) パウリ行列、ブロッホ球、最初の問い ----
eps = np.zeros((3, 3, 3))
for i, j, k in itertools.permutations(range(3)):
    eps[i, j, k] = np.linalg.det(np.eye(3)[[i, j, k]])
for j, k in itertools.product(range(3), repeat=2):
    close(PAULI[j] @ PAULI[k], (j == k) * I2 + 1j * sum(eps[j, k, l] * PAULI[l] for l in range(3)))
up, down = np.array([1, 0], complex), np.array([0, 1], complex)


def nvec(th, ph):
    return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def ndot(n):
    return sum(x * s for x, s in zip(n, PAULI))


for _ in range(200):
    th, ph = math.acos(rng.uniform(-1, 1)), rng.uniform(0, 2 * math.pi)
    n = nvec(th, ph)
    w, v = np.linalg.eigh(ndot(n))
    close(w, [-1, 1])
    close(abs(np.vdot(v[:, 1], up)) ** 2, math.cos(th / 2) ** 2)
    plus = np.array([math.cos(th / 2), np.exp(1j * ph) * math.sin(th / 2)])
    minus = np.array([-math.sin(th / 2), np.exp(1j * ph) * math.cos(th / 2)])
    close(ndot(n) @ plus, plus); close(ndot(n) @ minus, -minus)
    psi = unit(2)
    m = np.array([ev(s, psi).real for s in PAULI])
    close(np.linalg.norm(m), 1)
    close(ndot(m) @ psi, psi)
Px, Pz = projectors(SX), projectors(SZ)
close(np.linalg.norm(Px[1.0] @ up) ** 2, 0.5)
xp = Px[1.0] @ up / np.linalg.norm(Px[1.0] @ up)
close(np.linalg.norm(Pz[1.0] @ xp) ** 2, 0.5)
close(np.linalg.norm(Pz[-1.0] @ xp) ** 2, 0.5)
close(np.linalg.norm(Pz[-1.0] @ Px[1.0] @ up) ** 2, 0.25)

# ---- (4) ラーモア歳差（向き、角振動数、2πで -1 倍） ----
for gamma in (-1.3, 0.8):
    Bf = 1.7
    H = -gamma * Bf * SZ / 2  # ħ=1
    psi0 = unit(2)
    m0 = np.array([ev(s, psi0).real for s in PAULI])
    for t in (0.2, 1.1, 3.0):
        psi = expm_h(H, t) @ psi0
        m = np.array([ev(s, psi).real for s in PAULI])
        # 古典の dm/dt = γ m×B を数値積分して比べる
        y, k = m0.copy(), 2000
        f = lambda z: gamma * np.cross(z, [0, 0, Bf])
        h = t / k
        for _ in range(k):
            k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        close(m, y, 1e-9)
    T = 2 * math.pi / (abs(gamma) * Bf)
    close(expm_h(H, T) @ psi0, -psi0)
nu_e = GAMMA_E / (2 * math.pi); nu_p = GAMMA_P / (2 * math.pi)
print(f"1 T: electron {nu_e/1e9:.3f} GHz, proton {nu_p/1e6:.3f} MHz")
close(round(nu_e / 1e9, 2), 28.02); close(round(nu_p / 1e6, 2), 42.58)
dE = HBAR * GAMMA_E / 1.602176634e-19
kT = 1.380649e-23 * 300 / 1.602176634e-19
print(f"hbar*gamma_e*1T = {dE:.4e} eV, kT(300K)={kT:.4f} eV")
close(dE, 1.159e-4, 1e-7); close(kT, 0.02585, 1e-5)

# ---- (5) ラビ振動と回転波近似 ----
for D, O in [(0, 1), (1, 1), (2, 1), (0.7, -1.3)]:
    H = (D * SZ + O * SX) / 2
    for t in np.linspace(0, 12, 61):
        x = abs(np.vdot(down, expm_h(H, t) @ up)) ** 2
        close(x, O * O / (O * O + D * D) * math.sin(math.sqrt(O * O + D * D) * t / 2) ** 2)
    close(H @ H, (D * D + O * O) / 4 * I2)


def lab_error(ratio):
    """Δ=0、ω0=1、Ω=ratio。回転しない座標の式を RK4 で解き、回転波近似の P との最大の差を返す。"""
    w0, O = 1.0, ratio
    T = 2 * math.pi / O
    m = int(T / 0.02) + 1
    h = T / m
    y = up.copy(); t = 0.0; err = 0.0
    f = lambda t, z: -1j * ((w0 * SZ / 2 + O * math.cos(w0 * t) * SX) @ z)
    for _ in range(m):
        k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1); k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
        err = max(err, abs(abs(y[1]) ** 2 - math.sin(O * t / 2) ** 2))
    return err


e_small, e_big = lab_error(0.01), lab_error(0.5)
print(f"RWA max error: ratio 0.01 -> {e_small:.4f}, ratio 0.5 -> {e_big:.3f}")
close(e_small, 0.0025, 1e-4); close(e_big, 0.125, 1e-3)  # 本文の数値

# ---- (6) 反例と例 ----
Sp = np.array([[0, 1], [0, 0]], complex)
close(ev(Sp @ Sp, up) - ev(Sp, up) ** 2, 0)
close(abs(ev(Sp @ dag(Sp) - dag(Sp) @ Sp, up)) / 2, 0.5)
n45 = nvec(math.pi / 2, math.pi / 4)
psi = np.linalg.eigh(ndot(n45))[1][:, 1]
close(sd(SX / 2, psi), 1 / (2 * math.sqrt(2))); close(sd(SY / 2, psi), 1 / (2 * math.sqrt(2)))
close(ev(SZ, psi), 0)
cov = ev(SX @ SY + SY @ SX, psi).real / 2 - ev(SX, psi).real * ev(SY, psi).real
close(cov, -0.5)
# (6) 非エルミートで可換でも共通の固有基底がない
w, v = np.linalg.eig(Sp)
assert np.linalg.matrix_rank(v, tol=1e-6) == 1

# ---- (8) トレース ----
for _ in range(50):
    n = int(rng.integers(1, 7))
    a, b = herm(n), herm(n)
    close(np.trace(a @ b - b @ a), 0)

# ---- (9) 順序、(10) 値の割り当て（総当たり） ----


def seq(psi, first, second):
    out = {}
    for (a, P), (b, Q) in itertools.product(projectors(first).items(), projectors(second).items()):
        out[(a, b)] = np.linalg.norm(Q @ P @ psi) ** 2
    return out


zx, xz = seq(up, SZ, SX), seq(up, SX, SZ)
close([zx[(1, 1)], zx[(1, -1)], zx[(-1, 1)], zx[(-1, -1)]], [0.5, 0.5, 0, 0])
close(list(xz.values()), [0.25] * 4)
close(xz[(1, 1)] + xz[(-1, 1)], 0.5)
A3 = (SX + SZ) / math.sqrt(2)
close(np.linalg.eigvalsh(A3), [-1, 1])
assert not any(abs((x + z) / math.sqrt(2) - s) < 1e-9 for x, z, s in itertools.product([-1, 1], repeat=3))

# ---- (11) 合成系 ----
singlet = (np.kron(up, down) - np.kron(down, up)) / math.sqrt(2)
for _ in range(200):
    a = nvec(math.acos(rng.uniform(-1, 1)), rng.uniform(0, 6.3))
    b = nvec(math.acos(rng.uniform(-1, 1)), rng.uniform(0, 6.3))
    close(ev(np.kron(ndot(a), ndot(b)), singlet), -a @ b)
    for s, t in itertools.product([1, -1], repeat=2):
        P = np.kron((I2 + s * ndot(a)) / 2, (I2 + t * ndot(b)) / 2)
        close(np.linalg.norm(P @ singlet) ** 2, (1 - s * t * (a @ b)) / 4)
    close(np.linalg.norm(np.kron((I2 + ndot(a)) / 2, I2) @ singlet) ** 2, 0.5)
    prod = np.kron(unit(2), unit(2))
    close(np.linalg.det(prod.reshape(2, 2)), 0)
    C = unit(4).reshape(2, 2)
    s = np.linalg.svd(C, compute_uv=False)
    close(abs(np.linalg.det(C)), s[0] * s[1])
close(np.linalg.det(singlet.reshape(2, 2)), 0.5)

# ---- 演習 ----
# A1
psi = np.array([math.sqrt(3), 1j]) / 2
close(np.linalg.norm(Pz[1.0] @ psi) ** 2, 0.75)
close(ev(SZ, psi), 0.5); close(1 - ev(SZ, psi).real ** 2, 0.75)
close(np.linalg.norm(projectors(SY)[1.0] @ psi) ** 2, (2 + math.sqrt(3)) / 4)
close([ev(s, psi).real for s in PAULI], [0, math.sqrt(3) / 2, 0.5])
# A2
A = np.diag([2.0, 2.0, 5.0]); B = np.zeros((3, 3), complex); B[0, 1] = -1j; B[1, 0] = 1j
psi = np.array([1, 2j, 2]) / 3
PA, QB = projectors(A), projectors(B)
close(np.linalg.norm(PA[2.0] @ psi) ** 2, 5 / 9)
post = PA[2.0] @ psi / math.sqrt(5 / 9)
close(np.linalg.norm(QB[1.0] @ post) ** 2, 0.9); close(np.linalg.norm(QB[-1.0] @ post) ** 2, 0.1)
close(np.linalg.norm(QB[1.0] @ PA[2.0] @ psi) ** 2, 0.5)
close(np.linalg.norm(PA[2.0] @ QB[1.0] @ psi) ** 2, 0.5)
close(A @ B, B @ A)
# A3
for th in np.linspace(0.1, 3.0, 13):
    psi = np.array([math.cos(th / 2), math.sin(th / 2)], complex)
    close(sd(SX / 2, psi), abs(math.cos(th)) / 2, 1e-7); close(sd(SZ / 2, psi), abs(math.sin(th)) / 2, 1e-7)
    close(ev(SX @ SZ - SZ @ SX, psi), 0)
    c = ev(SX @ SZ + SZ @ SX, psi).real / 2 - ev(SX, psi).real * ev(SZ, psi).real
    close(c ** 2 / 16, sd(SX / 2, psi) ** 2 * sd(SZ / 2, psi) ** 2)
# B1（陽子 1.5 T）
Bf = 1.5
nu = GAMMA_Q * Bf / (2 * math.pi)
print(f"B1: nu={nu/1e6:.2f} MHz, T={1/nu*1e9:.3f} ns, t_quarter={0.25/nu*1e9:.3f} ns")
close(round(nu / 1e6, 2), 63.86, 0.001); close(round(1e9 / nu, 2), 15.66, 0.011)
close(round(0.25e9 / nu, 2), 3.91, 0.011)
H = -GAMMA_P * Bf * SZ / 2
xs = np.array([1, 1]) / math.sqrt(2)
for t in np.linspace(0, 2 / nu, 17):
    y = expm_h(H, t) @ xs
    close(ev(SX, y).real, math.cos(GAMMA_P * Bf * t), 1e-7)
    close(ev(SY, y).real, -math.sin(GAMMA_P * Bf * t), 1e-7)
    close(abs(np.vdot(xs, y)) ** 2, math.cos(GAMMA_P * Bf * t / 2) ** 2, 1e-7)
# B2：格子で (Ω, Δ) を総当たりし、最大値0.36、最初の最大が2.0 μs
OR = math.pi / 2.0
O, D = 0.6 * OR, 0.8 * OR
ts = np.linspace(0, 4, 4001)
H = (D * SZ + O * SX) / 2
w, v = np.linalg.eigh(H)
P = np.abs(np.exp(-1j * np.outer(ts, w)) @ (v[1, :] * v[0, :].conj())) ** 2
close(P.max(), 0.36, 1e-6); close(ts[P.argmax()], 2.0, 2e-3); close(P[-1], 0, 1e-9)
print(f"B2: Omega={O*1e6:.4g} s^-1, |Delta|={D*1e6:.4g} s^-1")
close(round(O, 3), 0.942); close(round(D, 3), 1.257)
# B3
for t, det0 in [(1, True), (-1, False), (0.3j, False)]:
    c = np.array([1, 1, 1, t], complex) / math.sqrt(3 + abs(t) ** 2)
    assert (abs(np.linalg.det(c.reshape(2, 2))) < 1e-12) == det0
c = np.array([1, 1, 1, -1]) / 2
for M, val in [(np.kron(SZ, SX), 1), (np.kron(SX, SZ), 1), (np.kron(SZ, SZ), 0)]:
    close(ev(M, c), val)
close(np.kron(SZ, SX) @ c, c)
for s in PAULI:
    close(ev(np.kron(s, I2), c), 0)
# C1：N 回の測定で全部 +
for Nm in (1, 2, 3, 10, 100, 1000):
    psi = up.copy(); prob = 1.0
    for k in range(1, Nm + 1):
        th = k * math.pi / Nm
        P = (I2 + ndot(nvec(th, 0))) / 2
        y = P @ psi; q = np.linalg.norm(y) ** 2
        prob *= q; psi = y / math.sqrt(q) if q > 1e-30 else y
    close(prob, math.cos(math.pi / (2 * Nm)) ** (2 * Nm))
    assert prob >= 1 - math.pi ** 2 / (4 * Nm) - 1e-12
print("C1 N=10,100:", [round(math.cos(math.pi / (2 * k)) ** (2 * k), 4) for k in (10, 100)])
close(round(math.cos(math.pi / 20) ** 20, 3), 0.781); close(round(math.cos(math.pi / 200) ** 200, 3), 0.976)
for th in (0.4, 1.2, 2.5):
    P = (I2 + ndot(nvec(th, 0))) / 2; Q = I2 - P
    tot = sum(np.linalg.norm(Pz[1.0] @ R @ up) ** 2 for R in (P, Q))
    close(tot, (1 + math.cos(th) ** 2) / 2)
# C2：C^3 では強い形も真の不等式になりうる
A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], complex)
B = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], complex)
e1 = np.array([1, 0, 0], complex)
close(sd(A, e1), 1); close(sd(B, e1), 1)
close(ev(A @ B + B @ A, e1), 0); close(ev(A @ B - B @ A, e1), 0)
for _ in range(300):
    psi = unit(2)
    m = [ev(s, psi).real for s in PAULI]
    lhs = (sd(SX / 2, psi) * sd(SY / 2, psi)) ** 2
    close(lhs - (abs(m[2]) / 4) ** 2, (m[0] * m[1]) ** 2 / 16)
# D1：乱す模型の確率 P(m·n >= λ)=(1+m·n)/2
lam = (np.arange(200000) + 0.5) / 100000 - 1
for c in (-0.9, 0.0, 0.5, 1.0):
    close(np.mean(c >= lam), (1 + c) / 2, 1e-4)
# A4
for om in (0.7, 2.3):
    H = om * SX / 2
    for t in (0.3, 1.9):
        y = expm_h(H, t) @ up
        close(y, [math.cos(om * t / 2), -1j * math.sin(om * t / 2)], 1e-7)
        close(ev(SZ, y), math.cos(om * t), 1e-7); close(ev(SY, y), -math.sin(om * t), 1e-7)
        close(1j * om / 2 * ev(SX @ SZ - SZ @ SX, y), -om * math.sin(om * t), 1e-7)
# B4
A = np.diag([1, 1, -1]).astype(complex)
B = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 2]], complex)
close(A @ B, B @ A)
psi = np.array([1, 0, 1]) / math.sqrt(2)
for u, a, b, p in [((1, 1, 0), 1, 1, 0.25), ((1, -1, 0), 1, -1, 0.25), ((0, 0, 1), -1, 2, 0.5)]:
    u = np.array(u) / np.linalg.norm(u)
    close(A @ u, a * u); close(B @ u, b * u); close(abs(np.vdot(u, psi)) ** 2, p)
# B5（hbar = 1）
for om in (0.8, -1.7):
    H = om * SZ / 2
    t, h = 0.9, 1e-6
    xp = np.array([1, 1]) / math.sqrt(2)
    y = lambda s: np.linalg.eigh(H)[1] @ (np.exp(-1j * np.linalg.eigh(H)[0] * s) * (dag(np.linalg.eigh(H)[1]) @ xp))
    rate = (ev(SX, y(t + h)) - ev(SX, y(t - h))).real / (2 * h)
    sH = math.sqrt((ev(H @ H, y(t)) - ev(H, y(t)) ** 2).real)
    sA = math.sqrt((1 - ev(SX, y(t)) ** 2).real)
    close(sH * sA / abs(rate), 0.5, 1e-6)
# C3：PQ=QP と順序の非依存、(3) の例
for _ in range(200):
    u, w = unit(3), unit(3)
    P, Q = np.outer(u, u.conj()), np.outer(w, w.conj())
    assert not np.allclose(P @ Q @ P, Q @ P @ Q)
A = np.diag([1, -1, 2]).astype(complex)
B = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 3]], complex)
assert not np.allclose(A @ B, B @ A)
e3 = np.array([0, 0, 1], complex)
close((A @ B)[0, 1], 1); close((B @ A)[0, 1], -1)
close(A @ e3, 2 * e3); close(B @ e3, 3 * e3)
# 2.5 の H_lab の係数
g, Bz, B1 = -1.3, 0.7, 0.2
for c in (1.0, -0.4):
    close(-g * (Bz * SZ + B1 * c * SX) / 2, ((-g * Bz) * SZ + 2 * (-g * B1 / 2) * c * SX) / 2)
print("all checks passed")
