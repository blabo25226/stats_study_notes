"""第14章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。"""
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from scipy.stats import norm

n_check = 0


def ok(cond, msg):
    global n_check
    n_check += 1
    if not cond:
        print("NG:", msg)
        sys.exit(1)


def close(a, b, msg, tol=1e-8):
    ok(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), f"{msg}: {a} vs {b}")


# 例14.10：OU型の共分散とスペクトル密度（両向き）
v, th = 1.3, 0.7
for w in [0.0, 0.5, 2.0]:
    s = 2 * quad(lambda t: v * np.exp(-th * t) * np.cos(w * t), 0, 80)[0]
    close(s, 2 * th * v / (th**2 + w**2), "OU S", 1e-7)
for tau in [0.5, 2.0]:
    r = quad(lambda w: 2 * th * v / (th**2 + w**2), 0, np.inf, weight="cos", wvar=tau)[0] / np.pi
    close(r, v * np.exp(-th * tau), "OU inversion", 1e-6)

# 定理14.11：時間平均の分散の式、演習14.5
for T in [1.0, 10.0, 100.0]:
    th, v = 1.0, 1.0
    num = 2 / T * quad(lambda t: (1 - t / T) * v * np.exp(-th * t), 0, T)[0]
    close(num, 2 * v / (th * T) - 2 * v * (1 - np.exp(-th * T)) / (th * T) ** 2, "Var mean", 1e-9)
close(2 / 100 - 2 / 100**2, 0.0198, "B2 value")
close(round(1 / 0.0198, 1), 50.5, "B2 count")

# 命題14.16(b)：共分散が0、分散 v(1-a^2)
th, v, s_, t_ = 0.8, 1.7, 1.2, 2.5
a = np.exp(-th * (t_ - s_))
K = lambda x, y: v * np.exp(-th * abs(x - y))
for u in [0.0, 0.3, s_]:
    close(K(t_, u) - a * K(s_, u), 0, "OU markov cov")
close(K(t_, t_) - 2 * a * K(t_, s_) + a * a * K(s_, s_), v * (1 - a * a), "OU cond var")

# 反例14.14、14.18、演習14.4
lam = 1.3
for h in [0.1, 1.0]:
    p_odd = sum(np.exp(-lam * h) * (lam * h) ** k / gamma(k + 1) for k in range(1, 40, 2))
    close(p_odd, (1 - np.exp(-2 * lam * h)) / 2, "P(odd)")
    close(1 - 2 * p_odd, np.exp(-2 * lam * h), "telegraph R")
    close(16 * p_odd, 8 * (1 - np.exp(-2 * lam * h)), "B1 telegraph m4")
    close(3 * (2 * (1 - np.exp(-2 * lam * h))) ** 2, 12 * (1 - np.exp(-2 * lam * h)) ** 2, "B1 OU m4")
for r in [lambda t: np.exp(-2 * t) + 4 * np.exp(-4 * t), lambda t: np.exp(-t) + np.exp(-2 * t)]:
    ok(abs(r(2) / r(0) - (r(1) / r(0)) ** 2) > 1e-3, "not exponential")

# 定理14.9、演習14.1、14.6
f = lambda l: 1.25 + np.cos(l)
close([f(0), f(np.pi)], [2.25, 0.25], "A1")
th, v, D = 0.6, 1.4, 0.9
a = np.exp(-th * D)
sig2 = 2 * th * v
m = np.arange(-200000, 200001)
for l in [0.0, 1.0, 3.0]:
    closed = v * (1 - a * a) / (1 - 2 * a * np.cos(l) + a * a)
    k = np.arange(1, 400)
    close(v * (1 + 2 * np.sum(a**k * np.cos(k * l))), closed, "sampled series")
    alias = np.sum(sig2 / (th**2 + ((l + 2 * np.pi * m) / D) ** 2)) / D
    close(alias, closed, "aliasing", 1e-5)

# 演習14.2（付表の値）
close(2 * 0.3679, 0.7358, "A2 mean")
close(1 - 0.1353, 0.8647, "A2 var")
close(round(np.sqrt(0.8647), 4), 0.9299, "A2 sd")
close(round((1 - 0.7358) / 0.9299, 3), 0.284, "A2 z")
close(round(norm.cdf(0.28), 4), 0.6103, "A2 table")
exact = norm.sf((1 - 2 * np.exp(-1)) / np.sqrt(1 - np.exp(-2)))
ok(abs(exact - 0.39) < 0.005, f"A2 answer {exact}")

# 演習14.7
for tau in [0.0, 0.7, 3.0]:
    r = quad(lambda w: np.exp(-w) * np.cos(w * tau), 0, np.inf)[0]
    close(r, 1 / (1 + tau**2), "B4")

# 命題14.26：三角形の共分散のスペクトル、演習14.9
for h, w in [(0.5, 1.0), (2.0, 3.0)]:
    s = 2 * quad(lambda t: (h - t) / h**2 * np.cos(w * t), 0, h)[0]
    close(s, (np.sin(w * h / 2) / (w * h / 2)) ** 2, "white S_h")
    close(a_ := 2 * quad(lambda t: (1 - t / h) * np.cos(w * t), 0, h)[0],
          h * (np.sin(w * h / 2) / (w * h / 2)) ** 2, "C1 S")

# 定理14.28：正定値性の積分表示、共分散行列、増分の相関
for H in [0.2, 0.5, 0.8]:
    # c_H の閉じた式（独立な確認用）：int_R (1-cos u)/|u|^{1+2H} du = pi / (Gamma(1+2H) sin(pi H))
    c = np.pi / (gamma(1 + 2 * H) * np.sin(np.pi * H))
    head = quad(lambda u: (1 - np.cos(u)) / u ** (1 + 2 * H), 0, 1)[0]
    tail = 1 / (2 * H) - quad(lambda u: u ** (-1 - 2 * H), 1, np.inf, weight="cos", wvar=1)[0]
    close(2 * (head + tail), c, "c_H", 1e-6)
    t = np.linspace(0.05, 3, 40)
    Kh = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - np.abs(t[:, None] - t[None, :]) ** (2 * H))
    ok(np.linalg.eigvalsh(Kh).min() > -1e-10, "K_H psd")
    R = lambda k: 0.5 * (abs(k + 1) ** (2 * H) - 2 * abs(k) ** (2 * H) + abs(k - 1) ** (2 * H))
    close(R(1), 2 ** (2 * H - 1) - 1, "R_H(1)")
    k = 1000.0
    ok(abs(k ** (2 - 2 * H) * R(k) - H * (2 * H - 1)) < 1e-3, "R_H asymptotic")
    n = 50
    cov = np.array([[R(i - j) for j in range(n)] for i in range(n)])
    close(cov.sum(), n ** (2 * H), "Var B_n", 1e-6)
close(10000 ** (0.5 - 0.75), 0.1, "B5 ratio")

# 反例14.25(1)
lam, A, B = 0.9, 0.3, -1.7
n = np.arange(2000000)
close(np.mean((A * np.cos(lam * n) + B * np.sin(lam * n)) ** 2), (A * A + B * B) / 2, "cex gerg", 1e-5)

# 表14.4の理論値
a = np.exp(-0.5)
close(round((1 - a * a) / (1 - 2 * a * np.cos(np.pi / 4) + a * a), 3), 1.239, "f(pi/4)")

print(f"check_ch14: {n_check} assertions passed")
