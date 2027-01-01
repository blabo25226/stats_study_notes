"""第12章の数値・恒等式・反例の検算（乱数は使わない）。不一致なら非0で終わる。"""
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import airy, gamma, jv

g, pi = 9.8, np.pi


def close(a, b, rel=1e-6, ab=0.0):
    assert abs(a - b) <= max(rel * abs(b), ab), (a, b)


def fft_grid(L=400.0, N=2**14):
    x = (np.arange(N) - N // 2) * (L / N)
    return x, 2 * pi * np.fft.fftfreq(N, d=L / N), L / N


x, q, dx = fft_grid()


def evolve(f, w, t):
    return np.fft.ifft(np.fft.fft(f) * np.exp(-1j * w * t))


def stats(u):
    p = np.abs(u) ** 2
    n = p.sum() * dx
    m = (x * p).sum() * dx / n
    return n, m, np.sqrt(((x - m) ** 2 * p).sum() * dx / n)


def packet(l, q0=0.0, b=0.0):
    return (2 * pi * l**2) ** -0.25 * np.exp(-x**2 / (4 * l**2) + 1j * (b * x**2 / 2 + q0 * x))


# ガウス波束の公式（命題）と包絡線の誤差（定理）
l, q0, V, Om, B, t = 3.0, 2.0, 0.7, 1.1, 0.8, 12.0
w = Om + V * (q - q0) + B / 2 * (q - q0) ** 2
u = evolve(packet(l, q0), w, t)
A, X = l**2 + 1j * B * t / 2, x - V * t
exact = np.exp(1j * (q0 * x - Om * t)) * (2 * pi * l**2) ** -0.25 * l / np.sqrt(A) * np.exp(-X**2 / (4 * A))
assert np.max(np.abs(u - exact)) < 1e-9
close(stats(u)[2] ** 2, l**2 + (B * t / (2 * l)) ** 2)
a = np.exp(-x**2 / (4 * l**2))
for tt in [0.5, 2.0, 8.0]:
    u = evolve(a * np.exp(1j * q0 * x), w, tt)
    R = np.abs(u * np.exp(-1j * (q0 * x - Om * tt)) - np.exp(-(x - V * tt) ** 2 / (4 * l**2)))
    assert R.max() <= B * tt / (4 * l**2) + 1e-9
# 3次の誤差の上界
M3 = 0.3
w3 = w + M3 / 6 * (q - q0) ** 3
t = 5.0
diff = np.abs(evolve(packet(l, q0), w3, t) - evolve(packet(l, q0), w, t)).max()
assert diff <= (2 * pi * l**2) ** -0.25 * M3 * t / (6 * np.sqrt(pi) * l**3) + 1e-9
close(quad(lambda p: p**2 * 2 * l * np.sqrt(pi) * np.exp(-l**2 * p**2), -np.inf, np.inf)[0], pi / l**2)
# うなりの恒等式
for X_, T_ in [(0.3, 1.0), (5.0, 2.0)]:
    close(np.cos(2.1 * X_ - 3.3 * T_) + np.cos(1.9 * X_ - 2.7 * T_),
          2 * np.cos(0.1 * X_ - 0.3 * T_) * np.cos(2.0 * X_ - 3.0 * T_), 1e-12)

# 重心と幅（C1：初めに位相の曲がった波束）
l, b, B = 2.0, -0.2, 1.0
f = packet(l, 0, b)
for t in [0.0, 1.0, 3.0]:
    n, m, s = stats(evolve(f, B * q**2 / 2, t))
    close(n, 1)
    close(s**2, l**2 + 2 * B * b * l**2 * t + B**2 * t**2 * (1 / (4 * l**2) + b**2 * l**2))
ts = -4 * b * l**4 / (B * (1 + 4 * b**2 * l**4))
close(stats(evolve(f, B * q**2 / 2, ts))[2] ** 2, l**2 / (1 + 4 * b**2 * l**4))
assert ts > 0 and stats(evolve(f, B * q**2 / 2, ts))[2] < l
F = np.abs(np.fft.fft(f)) ** 2
close(np.sqrt((q**2 * F).sum() / F.sum()), np.sqrt(1 / (4 * l**2) + b**2 * l**2))
# 共役にして搬送波を保つと縮む（本文の作り方）
B, l, q0, T0 = 0.8, 2.0, 1.5, 6.0
w = B * (q - q0) ** 2 / 2
uT = evolve(packet(l, q0), w, T0)
h = np.conj(uT) * np.exp(2j * q0 * x)
close(stats(evolve(h, w, T0))[2], l, 1e-5)
assert stats(h)[2] > l

# C2
l, B, v, t = 1.0, 1.0, 0.8, 4000.0
A = l**2 + 1j * B * t / 2
ex = l / (np.sqrt(2 * pi) * abs(A)) * np.exp(-v**2 * t**2 * l**2 / (2 * abs(A) ** 2))
lead = np.sqrt(2 / pi) * l / (B * t) * np.exp(-2 * l**2 * v**2 / B**2)
close(ex, lead, 1e-3)

# エアリー型
close(1 / (3 ** (2 / 3) * gamma(2 / 3)), airy(0)[0], 1e-12)
close(airy(0)[0], 0.355, 1e-3)
bump = lambda s: np.exp(1 - 1 / (1 - s**2)) if abs(s) < 1 else 0.0
vals = []
for t in [1e3, 8e3]:
    qq = np.linspace(-1, 1, 2000001)[1:-1]
    fh = np.exp(1 - 1 / (1 - qq**2))
    u0 = (fh * np.exp(-1j * t * qq**3 / 3)).sum() * (qq[1] - qq[0]) / (2 * pi)
    vals.append(u0.real * t ** (1 / 3))
assert abs(vals[1] - airy(0)[0]) < abs(vals[0] - airy(0)[0]) + 1e-9 and abs(vals[1] - airy(0)[0]) < 0.01, vals

# クライン・ゴルドン型
T, rho, kap = 100.0, 0.010, 4.0e3
c, wc = np.sqrt(T / rho), np.sqrt(kap / rho)
close(c, 100)
close(wc, 632, 1e-3)
qv, Am = 5.0, 0.3
om = np.sqrt(c**2 * qv**2 + wc**2)
ph = np.linspace(0, 2 * pi, 1000, endpoint=False)
ut, ux, uu = Am * om * np.sin(ph), -Am * qv * np.sin(ph), Am * np.cos(ph)
e = 0.5 * rho * ut**2 + 0.5 * T * ux**2 + 0.5 * kap * uu**2
S = -T * ut * ux
close(S.mean() / e.mean(), c**2 * qv / om)

# 鎖の流れ（C3）と分散
k, m, a_, th, Am = 2.0, 0.5, 1.0, 1.3, 0.2
om = 2 * np.sqrt(k / m) * np.sin(th / 2)
ph = np.linspace(0, 2 * pi, 1000, endpoint=False)
uj, up, um = [Am * np.cos(ph + s * th) for s in (0, 1, -1)]
vj, vp, vm = [Am * om * np.sin(ph + s * th) for s in (0, 1, -1)]
P = -k / 2 * (up - uj) * (vp + vj)
e = 0.5 * m * vj**2 + k / 4 * ((up - uj) ** 2 + (uj - um) ** 2)
close(a_ * P.mean() / e.mean(), a_ * np.sqrt(k / m) * np.cos(th / 2))
# 流れの収支の恒等式（任意の値）
u_ = np.array([0.3, -0.7, 1.1])
v_ = np.array([0.5, 0.2, -0.4])
dp, dm = u_[2] - u_[1], u_[1] - u_[0]
de = k * v_[1] * (dp - dm) + k / 2 * (dp * (v_[2] - v_[1]) + dm * (v_[1] - v_[0]))
close(de, k / 2 * dp * (v_[2] + v_[1]) - k / 2 * dm * (v_[1] + v_[0]), 1e-12)

# 水の波の数値
close(np.tanh(pi), 0.9963, 1e-4)
sig, r = 0.072, 1000.0
lc = np.sqrt(sig / (r * g))
close(lc, 2.71e-3, 3e-3)
close(2 * pi * lc, 1.7e-2, 5e-3)
close((4 * g * sig / r) ** 0.25, 0.2305, 2e-3)
close(2 * pi / g, 0.641, 2e-3)
T_ = 20.0
close(g * T_ / (4 * pi), 15.6, 2e-3)
close(5e6 / (g * T_ / (4 * pi)) / 86400, 3.7, 2e-2)
# 干渉・回折
close(500e-9 * 1.0 / 2e-4, 2.5e-3)
close((2e-4) ** 2 / 500e-9, 0.08)
close(343 / 1000 / 0.9, 0.38, 5e-3)
close(np.degrees(np.arcsin(0.381)), 22.4, 5e-3)
close(0.343 / 500e-9 / 1e5, 6.86, 1e-3)
close(1 / (4 * pi * 0.01), 8.0, 1e-2)

# KdV の孤立波（差分で残差を見る）
cc = 2.0
sol = lambda X_, t_: cc / 2 / np.cosh(np.sqrt(cc) / 2 * (X_ - cc * t_)) ** 2
h = 1e-3
for X_ in [-1.0, 0.2, 1.7]:
    ut = (sol(X_, h) - sol(X_, -h)) / (2 * h)
    ux = (sol(X_ + h, 0) - sol(X_ - h, 0)) / (2 * h)
    uxxx = (sol(X_ + 2 * h, 0) - 2 * sol(X_ + h, 0) + 2 * sol(X_ - h, 0) - sol(X_ - 2 * h, 0)) / (2 * h**3)
    assert abs(ut + 6 * sol(X_, 0) * ux + uxxx) < 1e-4

# 演習
close(np.sqrt(g * 4000), 198, 1e-3)
close(1.7e7 / np.sqrt(g * 4000) / 3600, 23.85, 1e-3)
close(np.sqrt(g * 10), 9.9, 2e-3)
om = 2 * pi / 10
q0 = om**2 / g
close(q0, 0.0403, 2e-3)
close(2 * pi / q0, 156, 2e-3)
close(om / q0, 15.6, 2e-3)
close(1500 / (om / q0 / 2), 192, 3e-3)
close(np.sqrt((1 + 100 * 1.3e-5) / (1 + 1.3e-5)) - 1, 6.4e-4, 1e-2)
B = -np.sqrt(g) / 4 * q0**-1.5
close(B, -97, 5e-3)
l = 100.0
t2 = 2 * np.sqrt(3) * l**2 / abs(B)
close(t2, 358, 3e-3)
close(t2 * om / q0 / 2, 2.8e3, 5e-3)
s = 1 / (2 * l)
qq = np.linspace(q0 - 7.9 * s, q0 + 9 * s, 200001)
wt = np.exp(-((qq - q0) ** 2) / (2 * s**2))
wt /= wt.sum()
vv = 0.5 * np.sqrt(g / qq)
width = np.sqrt(l**2 + t2**2 * ((vv - (vv * wt).sum()) ** 2 * wt).sum())
print("B3 exact width / 2l =", width / (2 * l))
assert 0.03 < width / (2 * l) - 1 < 0.07
# B4
r_ = 0.1
s_ = lambda qn: r_ - (qn**2 - 1) ** 2
close(np.sqrt(1 - np.sqrt(r_)), 0.827, 1e-3)
close(np.sqrt(1 + np.sqrt(r_)), 1.147, 1e-3)
assert all(s_(2 * pi * n / 10) < 0 for n in range(50))
assert [n for n in range(50) if s_(2 * pi * n / 13) > 0] == [2]
close(s_(2 * pi * 2 / 13), 0.096, 1e-2)
close(s_(2 * pi / 10), -0.27, 2e-2)
close(s_(4 * pi / 10), -0.2354, 0.0, 1e-4)
# B5
slope = 0.020 / (48 * 3600)
X_ = g / (4 * pi * slope)
close(X_, 6.7e6, 1e-2)
close(0.050 / slope / 3600, 120, 1e-9)
# D1：J_{2j}(2t) が鎖の方程式（m=k=1）をみたす
h = 1e-4
for j, t in [(0, 1.3), (3, 4.0), (7, 9.0)]:
    v = lambda jj, tt: jv(2 * jj, 2 * tt)
    lhs = (v(j, t + h) - 2 * v(j, t) + v(j, t - h)) / h**2
    close(lhs, v(j + 1, t) - 2 * v(j, t) + v(j - 1, t), 1e-5, 1e-6)
# D1：速度の先頭は t^{-1/3}、内側（j/t=1/2）の包絡線は t^{-1/2}、変位は v0/(2ω0) に近づく
def slope(ts_, vals_):
    return np.polyfit(np.log(ts_), np.log(vals_), 1)[0]


ts_ = np.array([50.0, 100.0, 200.0, 400.0, 800.0])
front = [np.abs(jv(2 * np.arange(int(0.8 * t), int(1.05 * t) + 1), 2 * t)).max() for t in ts_]
close(slope(ts_, front), -1 / 3, 0.0, 0.03)
inner = [max(abs(jv(2 * int(round(tt / 2)), 2 * tt)) for tt in np.arange(t, t + 30, 0.05)) for t in ts_]
close(slope(ts_, inner), -0.5, 0.0, 0.05)
for j in [0, 5]:
    disp = [quad(lambda s: jv(2 * j, 2 * s), 0, T1, limit=2000)[0] for T1 in (400.0, 400.0 + pi / 4, 400.0 + pi / 2)]
    assert max(abs(d_ - 0.5) for d_ in disp) < 0.02, disp
# C2：|u|^2 の厳密値と主要項の比の式
l, B, v, t = 1.0, 1.0, 0.8, 7.0
tau, qs = B * t / (2 * l**2), v / B
A = l**2 + 1j * B * t / 2
ex = l / (np.sqrt(2 * pi) * abs(A)) * np.exp(-v**2 * t**2 * l**2 / (2 * abs(A) ** 2))
lead = np.sqrt(2 / pi) * l / (B * t) * np.exp(-2 * l**2 * v**2 / B**2)
close(ex / lead, (1 + tau**-2) ** -0.5 * np.exp(2 * (l * qs) ** 2 / (1 + tau**2)), 1e-12)
print("check_ch12: all assertions passed")
sys.exit(0)
