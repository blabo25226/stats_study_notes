"""第5章の数値・反例・恒等式の検算。乱数は使わない。不一致なら AssertionError で非0終了。
    python check_ch05.py          # 検算
    python check_ch05.py figure   # 検算のあと図（../figs/ch05_mathieu.pdf）を作り直す

数値実験の合否の基準（実行の前に決めた。本文 5.5 節）:
  (1) 第1不安定領域の幅 w(q) と 1次の摂動の幅 2q の差は q^3 の大きさ。
      q=0.05,0.1,0.2,0.4 の両対数の傾きが 3±0.2。
  (2) 4次のルンゲ・クッタ法の判別式の誤差は、刻み数 40,80,160 で傾きが 4±0.2。
"""
import pathlib
import sys

import numpy as np

pi = np.pi


def close(x, y, tol=1e-9):
    assert np.allclose(x, y, rtol=0, atol=tol), (x, y)


def rk4(f, x, t0, t1, n):
    h = (t1 - t0) / n
    t = t0
    for _ in range(n):
        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return x


def monodromy(A, T, n=4000):
    m = len(A(0.0))
    return rk4(lambda t, X: A(t) @ X, np.eye(m), 0.0, T, n)


def expm(M, K=60):
    s = max(0, int(np.ceil(np.log2(max(np.linalg.norm(M, 2), 1) * 2))))
    N = M / 2**s
    S = np.eye(len(M), dtype=N.dtype)
    P = S.copy()
    for k in range(1, K):
        P = P @ N / k
        S = S + P
    for _ in range(s):
        S = S @ S
    return S


# ---------- マーカス・山辺と、その一般化（演習C1） ----------
def my(alpha):
    def A(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[-1 + alpha * c * c, 1 - alpha * s * c],
                         [-1 - alpha * s * c, -1 + alpha * s * s]])
    return A


def R(t):
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


for t in np.linspace(0, 7, 29):
    A = my(1.5)(t)
    close(np.trace(A), -0.5)
    close(np.linalg.det(A), 0.5)
    for x, dx in [
        (lambda u: np.exp(u / 2) * np.array([-np.cos(u), np.sin(u)]),
         lambda u: np.exp(u / 2) * np.array([-np.cos(u) / 2 + np.sin(u), np.sin(u) / 2 + np.cos(u)])),
        (lambda u: np.exp(-u) * np.array([np.sin(u), np.cos(u)]),
         lambda u: np.exp(-u) * np.array([-np.sin(u) + np.cos(u), -np.cos(u) - np.sin(u)])),
    ]:
        close(dx(t), A @ x(t))
    close(my(1.5)(t + pi), A)
M = monodromy(my(1.5), pi)
close(M, np.diag([-np.exp(pi / 2), -np.exp(-pi)]), 1e-7)
close(np.linalg.det(M), np.exp(-pi / 2))
B = np.diag([0.5, -1.0])
for t in [0.3, 2.0, 5.0]:
    close(monodromy(my(1.5), t), R(t) @ expm(t * B), 1e-7)
for al in [-1.0, 0.5, 1.0, 1.5, 2.5]:
    M = monodromy(my(al), pi)
    close(M, np.diag([-np.exp((al - 1) * pi), -np.exp(-pi)]), 1e-6)
    close(np.linalg.det(my(al)(0.7)), 2 - al)
    close(np.trace(my(al)(0.7)), al - 2)

# ---------- 対数（定理5.2, 5.3）と演習B1 ----------
def log_by_projection(M, lams, mults):
    n = len(M)
    I = np.eye(n)
    Bm = np.zeros((n, n), complex)
    # 広義固有空間の基底から射影を作る
    bases = []
    for lam, m in zip(lams, mults):
        K = np.linalg.matrix_power(M - lam * I, n)
        _, _, Vh = np.linalg.svd(K)
        bases.append(Vh.conj().T[:, n - m:])
    S = np.hstack(bases)
    Si = np.linalg.inv(S)
    start = 0
    for lam, m in zip(lams, mults):
        E = S[:, start:start + m] @ Si[start:start + m, :]
        X = (M - lam * I) / lam
        L = sum((-1) ** (j + 1) * np.linalg.matrix_power(X, j) / j for j in range(1, n))
        Bm += (np.log(complex(lam)) * I + L) @ E
        start += m
    return Bm


S = np.array([[1, 1, 0, 2], [0, 1, 1, 0], [1, 0, 1, 1], [0, 0, 1, 1.0]])
J = np.array([[-2, 1, 0, 0], [0, -2, 1, 0], [0, 0, -2, 0], [0, 0, 0, 3.0]])
M = S @ J @ np.linalg.inv(S)
B0 = log_by_projection(M, [-2, 3], [3, 1])
close(expm(B0), M, 1e-6)
close(expm(2 * B0.real), M @ M, 1e-5)
close(B0 @ B0.conj(), B0.conj() @ B0, 1e-6)
N = np.array([[0, 1], [0, 0.0]])
M = -np.eye(2) + N
close(expm(1j * pi * np.eye(2) - N), M)
close(M @ M, np.array([[1, -2], [0, 1]]))
close(expm(np.array([[0, -2], [0, 0.0]])), M @ M)

# ---------- 安定性の例 ----------
close(expm(3 * N), [[1, 3], [0, 1]])
# 演習A1
M = monodromy(lambda t: np.array([[-1 + np.cos(t), 1], [0, np.sin(t)]]), 2 * pi)
close(np.sort(np.linalg.eigvals(M).real), [np.exp(-2 * pi), 1], 1e-7)

# 命題5.11の後の反例: x' = -x + 2cos t の周期解 cos t + sin t（非自律系は乗数1をもたなくてよい）
for t in [0.0, 1.0, 4.0]:
    x = np.cos(t) + np.sin(t)
    close(-np.sin(t) + np.cos(t), -x + 2 * np.cos(t))
close(rk4(lambda t, x: -x + 2 * np.cos(t), 1.0, 0, 2 * pi, 2000), 1.0)
# 演習B2: (I-M)^{-1} の公式
A0, T = -0.7, 2 * pi
Mm = np.exp(A0 * T)
u = np.linspace(0, T, 200001)
integ = np.trapz(np.exp(A0 * (T - u)) * np.sin(u), u)
xs = integ / (1 - Mm)
close(rk4(lambda t, x: A0 * x + np.sin(t), xs, 0, T, 4000), xs, 1e-8)

# 演習B3（q=0）
for a in [1.0, 4.0]:
    M = monodromy(lambda t, a=a: np.array([[0, 1], [-a, 0.0]]), pi)
    close(M, (-1) ** int(round(np.sqrt(a))) * np.eye(2), 1e-8)
close(monodromy(lambda t: np.array([[0, 1], [0, 0.0]]), pi), [[1, pi], [0, 1]])
close(np.trace(monodromy(lambda t: np.array([[0, 1], [1.0, 0]]), pi)), 2 * np.cosh(pi), 1e-7)

# 反例: det M != 1 では |tr M|<2 でも不安定（x''-0.2x'+x=0, T=pi/2）
M = monodromy(lambda t: np.array([[0, 1], [-1, 0.2]]), pi / 2)
assert abs(np.trace(M)) < 2 and np.all(np.abs(np.linalg.eigvals(M)) > 1)
close(np.linalg.det(M), np.exp(0.1 * pi))
close(np.trace(M), 2 * np.exp(0.05 * pi) * np.cos(np.sqrt(0.99) * pi / 2))
print("反例の tr M =", np.trace(M))

# ---------- 周期軌道 ----------
def radial(c):
    def f(t, z):
        x, y = z
        r2 = x * x + y * y
        g = 1 - r2
        w = 1 + c * (r2 - 1)
        return np.array([x * g - y * w, y * g + x * w])
    return f


# 発散の積分と乗数
for c in [0.0, 0.7]:
    f = radial(c)
    h = 1e-5
    p = np.array([1.0, 0.0])
    D = np.column_stack([(rk4(f, p + h * e, 0, 2 * pi, 4000) - rk4(f, p - h * e, 0, 2 * pi, 4000)) / (2 * h)
                         for e in np.eye(2)])
    close(np.sort(np.linalg.eigvals(D).real), [np.exp(-4 * pi), 1], 1e-6)
    # ポアンカレ写像（切断は正の x 軸）の閉じた式 c=0
    if c == 0:
        for r0 in [0.4, 1.0, 2.0]:
            P = (1 + (r0**-2 - 1) * np.exp(-4 * pi)) ** -0.5
            close(rk4(f, np.array([r0, 0.0]), 0, 2 * pi, 8000), [P, 0], 1e-8)
# 漸近位相 theta0 + c ln r0
c = 0.7
for r0, th0 in [(0.3, 0.2), (2.0, 1.5)]:
    T = 15.0
    z = rk4(radial(c), r0 * np.array([np.cos(th0), np.sin(th0)]), 0, T, 4000)
    Th = th0 + c * np.log(r0)
    close(z, [np.cos(T + Th), np.sin(T + Th)], 1e-6)
# 感度 Z と随伴方程式
for th in np.linspace(0, 6, 13):
    cs, sn = np.cos(th), np.sin(th)
    Z = np.array([c * cs - sn, c * sn + cs])
    dZ = np.array([-c * sn - cs, c * cs - sn])
    Df = np.array([[-2 * cs * cs - 2 * c * cs * sn, -1 - 2 * cs * sn - 2 * c * sn * sn],
                   [1 - 2 * cs * sn + 2 * c * cs * cs, -2 * sn * sn + 2 * c * cs * sn]])
    close(dZ, -Df.T @ Z)
    close(Z @ np.array([-sn, cs]), 1)
    h = 1e-6
    p = np.array([cs, sn])
    num = np.column_stack([(radial(c)(0, p + h * e) - radial(c)(0, p - h * e)) / (2 * h) for e in np.eye(2)])
    close(num, Df, 1e-8)

# 反例: 乗数1が重なると、漸近安定でも漸近位相がない
for d0 in [0.5, -0.5]:
    t = 7.0
    d = rk4(lambda s, d: -d**3, d0, 0, t, 4000)
    close(d, d0 / np.sqrt(1 + 2 * d0**2 * t))
    th = rk4(lambda s, th: 1 + d0**2 / (1 + 2 * d0**2 * s), 0.0, 0, t, 4000)
    close(th, t + 0.5 * np.log(1 + 2 * d0**2 * t))

# 演習A2
close(8 * pi, pi * (16 - 8))
h = 1e-6
close(((2 + h) * (4 - (2 + h) ** 2) - (2 - h) * (4 - (2 - h) ** 2)) / (2 * h), -8, 1e-6)

# 演習C2: 3次元の周期軌道
def f3(t, v):
    x, y, z = v
    xy = radial(0.7)(t, (x, y))
    return np.array([xy[0], xy[1], -z + x])


p = np.array([1.0, 0.0, 0.5])
close(rk4(f3, p, 0, 2 * pi, 4000), p)
h = 1e-5
D = np.column_stack([(rk4(f3, p + h * e, 0, 2 * pi, 4000) - rk4(f3, p - h * e, 0, 2 * pi, 4000)) / (2 * h)
                     for e in np.eye(3)])
close(np.sort(np.linalg.eigvals(D).real), [np.exp(-4 * pi), np.exp(-2 * pi), 1], 1e-6)

# 演習C2(1): 時刻をずらした解もすべて周期 2pi の解
for al in [0.0, 1.0, 2.5, 4.0]:
    g = lambda s: np.array([np.cos(s), np.sin(s), (np.cos(s) + np.sin(s)) / 2])
    close(rk4(f3, g(al), 0, 1.3, 2000), g(al + 1.3))
    close(rk4(f3, g(al), 0, 2 * pi, 4000), g(al))


# ---------- マシュー方程式 ----------
def disc(a, q, n):
    """x'' + (a - 2q cos 2t) x = 0 の周期 pi のモノドロミー行列のトレースと行列式（a, q は配列でよい）"""
    a, q = np.broadcast_arrays(np.asarray(a, float), np.asarray(q, float))
    X = np.zeros((2, 2) + a.shape)
    X[0, 0] = X[1, 1] = 1

    def f(t, X):
        k = a - 2 * q * np.cos(2 * t)
        return np.stack([X[1], -k * X[0]])

    X = rk4(f, X, 0.0, pi, n)
    return X[0, 0] + X[1, 1], X[0, 0] * X[1, 1] - X[0, 1] * X[1, 0]


close(disc(2.0, 0.0, 400)[0], 2 * np.cos(pi * np.sqrt(2)), 1e-7)
close(disc(2.0, 1.0, 400)[1], 1, 1e-7)


def bisect(q, lo, hi, n=400):
    lo, hi = lo.copy(), hi.copy()
    flo = disc(lo, q, n)[0] + 2
    for _ in range(44):
        m = (lo + hi) / 2
        fm = disc(m, q, n)[0] + 2
        same = (fm > 0) == (flo > 0)
        lo, flo, hi = np.where(same, m, lo), np.where(same, fm, flo), np.where(same, hi, m)
    return (lo + hi) / 2


qs = np.array([0.05, 0.1, 0.2, 0.4])
one = np.ones_like(qs)
ams = bisect(qs, 1 - 1.5 * qs, one)
aps = bisect(qs, one, 1 + 1.5 * qs)
rows = []
for q, am, ap in zip(qs, ams, aps):
    rows.append((q, am, ap, ap - am, abs(ap - am - 2 * q)))
    print("q=%.2f a-=%.6f a+=%.6f width=%.6f |width-2q|=%.3e" % rows[-1])
slope = np.polyfit(np.log(qs), np.log([r[4] for r in rows]), 1)[0]
print("width slope", slope)
assert abs(slope - 3) < 0.2
for q, am, ap, w, d in rows[:3]:
    close(ap, 1 + q - q**2 / 8 - q**3 / 64, q**4)
    close(am, 1 - q - q**2 / 8 + q**3 / 64, q**4)
ref = disc(2.0, 1.0, 5120)[0]
err = [abs(disc(2.0, 1.0, n)[0] - ref) for n in (40, 80, 160)]
order = -np.polyfit(np.log([40, 80, 160]), np.log(err), 1)[0]
print("rk4 errors", err, "order", order)
assert abs(order - 4) < 0.2
# 1次の行列 K（定理5.9 の証明）
de, q = 0.3, 0.11
u = np.linspace(0, pi, 20001)
g = de - 2 * q * np.cos(2 * u)
c, s = np.cos(u), np.sin(u)
K = np.array([[np.trapz(g * s * c, u), np.trapz(g * s * s, u)],
              [-np.trapz(g * c * c, u), -np.trapz(g * c * s, u)]])
close(K, [[0, pi * (de + q) / 2], [-pi * (de - q) / 2, 0]], 1e-7)
for eps in [0.02, 0.01]:
    tr = disc(1 + 0.5 * eps, eps, 2000)[0]
    assert abs(tr - (-2 + pi**2 / 4 * (0.25 - 1) * eps**2)) < 5 * eps**3

# 演習B4: nu = w0(1+sigma h) で |sigma|<1/4 は不安定（Delta<-2）、>1/4 は安定
for h in [0.05, 0.02]:
    for sig in [-1.0, -0.3, -0.2, 0.0, 0.2, 0.3, 1.0]:
        a = (1 + sig * h) ** -2
        tr = disc(a, -a * h / 2, 2000)[0]
        assert (tr < -2) if abs(sig) < 0.25 else (abs(tr) < 2), (h, sig, tr)

if "figure" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aa = np.linspace(-1, 5, 601)
    qq = np.linspace(0, 2, 301)
    Ag, Qg = np.meshgrid(aa, qq)
    tr, det = disc(Ag, Qg, 120)
    assert np.max(np.abs(det - 1)) < 1e-3
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.contourf(Ag, Qg, (np.abs(tr) > 2).astype(float), levels=[0.5, 1.5], colors=["0.75"])
    ax.contour(Ag, Qg, np.abs(tr), levels=[2], colors="k", linewidths=0.8)
    q1 = np.linspace(0, 0.8, 2)
    ax.plot(1 + q1, q1, "r--", lw=1.4)
    ax.plot(1 - q1, q1, "r--", lw=1.4)
    ax.set_xlabel("$a$")
    ax.set_ylabel("$q$")
    ax.set_xticks([-1, 0, 1, 2, 3, 4, 5])
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_mathieu.pdf")

print("check_ch05: OK")
