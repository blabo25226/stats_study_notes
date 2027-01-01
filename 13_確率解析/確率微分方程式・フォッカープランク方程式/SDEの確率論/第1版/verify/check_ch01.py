"""第1章の数値、有限の反例、恒等式の検算。不一致なら非0で終わる。"""
import math
import sys

import numpy as np

rng = np.random.default_rng(101)


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def trap(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


# 1. 山田・渡辺の関数列：h(u)=sqrt(u) の a_n と積分の値
for n in range(1, 6):
    a, a_prev = math.exp(-n * (n + 1) / 2), math.exp(-n * (n - 1) / 2)
    close(math.log(a_prev / a), n, 1e-12)          # int du/u = n
# 演習 B1：h(u)^2 = u log(1/u)、a_n = exp(-e^{n(n+1)/2})
for n in range(1, 4):
    L = lambda m: math.exp(m * (m + 1) / 2)          # log(1/a_m)
    close(math.log(L(n)) - math.log(L(n - 1)), n, 1e-12)
    u = np.exp(-np.linspace(L(n - 1), L(n), 200001))  # u を対数目盛りで
    y = 1.0 / (u * np.log(1 / u))
    close(trap(y[::-1], u[::-1]), n, 1e-4)

# 2. rho_n の構成（2/(n h^2) を超えず積分 1）と phi_n の性質
for gamma in (0.5, 0.75):
    for n in (1, 2, 3):
        p = 1 - 2 * gamma
        if p == 0:
            a_prev, a = math.exp(-n * (n - 1) / 2), math.exp(-n * (n + 1) / 2)
        else:   # int_{a}^{b} u^{-2g} du = (b^p - a^p)/p = n、p<0
            a_prev = 1.0
            for m in range(1, n + 1):
                a = (a_prev ** p - m * p) ** (1 / p)
                if m < n:
                    a_prev = a
        u = np.exp(np.linspace(math.log(a), math.log(a_prev), 400001))
        h2 = u ** (2 * gamma)
        d = (a_prev - a) * 1e-4
        chi = np.clip(np.minimum(u - a, a_prev - u) / d, 0, 1)
        I = trap(chi / h2, u)
        assert I >= n / 2
        rho = chi / (h2 * I)
        assert np.all(rho <= 2 / (n * h2) * (1 + 1e-12))
        close(trap(rho, u), 1.0, 1e-9)
        d1 = np.concatenate([[0], np.cumsum((rho[1:] + rho[:-1]) * np.diff(u) / 2)])
        assert d1.max() <= 1 + 1e-9
        phi = np.concatenate([[0], np.cumsum((d1[1:] + d1[:-1]) * np.diff(u) / 2)])
        assert np.all(phi <= u + 1e-12)
        assert u[-1] - phi[-1] <= a_prev + 1e-12


# 3. 有限の反例と恒等式（離散版）
def sg(x):
    return np.where(x >= 0, 1.0, -1.0)


B = np.concatenate([[0], np.cumsum(rng.standard_normal(5000) * math.sqrt(1 / 5000))])
dX = np.diff(B)
W1 = sg(B[:-1]) * dX
W2 = sg(-B[:-1]) * (-dX)
close(float(W2[0] - W1[0]), float(-2 * dX[0]), 1e-12)          # 違うのは 0 から出る1歩だけ
assert np.allclose(W1[1:], W2[1:])
x = np.zeros(5001)                                            # sg のオイラー法は X を復元する
for k in range(5000):
    x[k + 1] = x[k] + (1 if x[k] >= 0 else -1) * W1[k]
assert np.allclose(x, B)
# sgn(0)=0 にすると X=0 が解
assert np.all(np.sign(0.0) * W1 == 0)
# x'=sg x の2つの解、x'=-sg x に x=0 は解でない
for t in (0.3, 1.0):
    assert sg(np.array(t)) == 1 and sg(np.array(-t)) == -1
assert -sg(np.array(0.0)) != 0

# 4. ライト・フィッシャー・CIR・指数の 1/2 次ヘルダー不等式
pts = np.concatenate([rng.uniform(-2, 3, 20000), [0.0, 1.0, 0.5]])
qts = rng.permutation(pts)
g = lambda z: np.sqrt(np.maximum(z * (1 - z), 0))
for f in (g, lambda z: np.sqrt(np.maximum(z, 0)), lambda z: np.sqrt(np.abs(z)), lambda z: np.sqrt(1 + np.abs(z))):
    assert np.all(np.abs(f(pts) - f(qts)) <= np.sqrt(np.abs(pts - qts)) + 1e-12)
for gam in (0.5, 0.7, 1.0):
    assert np.all(np.abs(np.abs(pts) ** gam - np.abs(qts) ** gam) <= np.abs(pts - qts) ** gam + 1e-12)

# 5. 命題（有界ドリフト）：s' のリプシッツ性と s の下からの評価
Bd, N = 1.0, 2.0
grid = np.linspace(-N, N, 200001)
for b in (sg(grid), np.where(np.sin(7 * grid) > 0, 1.0, -1.0)):
    I = np.concatenate([[0], np.cumsum((b[1:] + b[:-1]) * np.diff(grid) / 2)])
    I -= I[len(grid) // 2]
    sp = np.exp(-2 * I)
    s = np.concatenate([[0], np.cumsum((sp[1:] + sp[:-1]) * np.diff(grid) / 2)])
    i, j = rng.integers(0, len(grid), 20000), rng.integers(0, len(grid), 20000)
    dx = np.abs(grid[i] - grid[j])
    assert np.all(np.abs(sp[i] - sp[j]) <= 2 * Bd * math.exp(2 * Bd * N) * dx + 1e-9)
    assert np.all(np.abs(s[i] - s[j]) >= math.exp(-2 * Bd * N) * dx - 1e-9)

# 6. 例題の数値
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
close(round(Phi(1), 4), 0.8413)
close(2 * 0.8413 - 1, 0.6826)
close(round(math.sqrt(2 / math.pi), 3), 0.798)
close(round(Phi(1.96), 4), 0.9750)
close(2 * (1 - 0.9750), 0.050)

# 7. 演習 B2：CIR の平均の差
for _ in range(100):
    k, c, x0, y0, t = rng.uniform(0.1, 3, 5)
    m = lambda z: c + (z - c) * math.exp(-k * t)
    close(m(x0) - m(y0), (x0 - y0) * math.exp(-k * t), 1e-10)

# 8. 演習 C2：拡散係数の差の評価（rho <= 2/(n h^2), h >= h(a_n)）
for _ in range(10000):
    n = int(rng.integers(1, 5))
    han = rng.uniform(0.01, 1)
    hy = han + rng.uniform(0, 2)
    eps = rng.uniform(0, 1)
    lhs = 0.5 * (2 / (n * hy ** 2)) * (hy + eps) ** 2
    assert lhs <= 2 / n + 2 * eps ** 2 / (n * han ** 2) + 1e-12

# 9. 離散版の田中の方程式（図と例）
def discrete(S):
    W = [0]
    for k in range(len(S) - 1):
        W.append(W[-1] + (1 if S[k] >= 0 else -1) * (S[k + 1] - S[k]))
    return W


S = [0, -1, 0, 1, 0, -1, -2, -1, 0, -1, -2]
assert discrete(S) == [0, -1, -2, -1, -2, -3, -2, -3, -4, -5, -4]
assert discrete([0, -1, 0, 1, 0]) == [0, -1, -2, -1, -2]
for _ in range(2000):
    xi = rng.choice([-1, 1], size=30)
    S = [0] + list(np.cumsum(xi))
    W = discrete(S)
    for n in range(31):
        down = sum(1 for k in range(n) if S[k] == 0 and xi[k] == -1)
        assert abs(S[n]) == W[n] + 2 * down

# 10. sg のドリフトのズボンキン変換、付表の指数
s = lambda x: np.sign(x) * (1 - np.exp(-2 * np.abs(x))) / 2
x = np.linspace(-3, 3, 1001)
assert np.allclose(np.exp(-2 * np.abs(x)), 1 - 2 * np.abs(s(x)))
for v, table in ((1, 0.3679), (3, 0.0498), (6, 0.0025)):
    close(round(math.exp(-v), 4), table)

# 11. 脱出確率の例題と、非負性の関数 psi
sx = lambda v: math.copysign((1 - math.exp(-2 * abs(v))) / 2, v)
close(round(1 / (1 + 0.3679), 4), 0.7310, 2e-4)
close(round(0.5 + sx(0.5) / (2 * sx(1.0)), 3), 0.866)
z = np.linspace(-2, 2, 4001)
psi1 = -3 * np.maximum(-z, 0) ** 2
psi2 = 6 * np.maximum(-z, 0)
assert np.all(psi1 * np.sqrt(np.maximum(z, 0)) == 0) and np.all(psi2 * np.maximum(z, 0) == 0)
# 12. 時計の取り替え：E|Z|^{-2a} が有限なのは a<1/2
for a_ in (0.1, 0.3, 0.45):
    # z = u^{1/(1-2a)} で原点の特異性を消す：E|Z|^{-2a} = 2/(1-2a) int_0^inf phi(u^{1/(1-2a)}) du
    p_ = 1 / (1 - 2 * a_)
    u = np.linspace(0, 12 ** (1 / p_), 400001)
    num = 2 * p_ * trap(np.exp(-u ** (2 * p_) / 2) / math.sqrt(2 * math.pi), u)
    close(num, 2 ** (-a_) * math.gamma(0.5 - a_) / math.sqrt(math.pi), 1e-6)
# a = 1/2 では int_eps^1 phi(z)/z dz が log(1/eps) の速さで増える（発散）
v = [trap(np.exp(-np.exp(2 * s_) / 2) / math.sqrt(2 * math.pi), s_)
     for s_ in (np.linspace(math.log(e), 0, 200001) for e in (1e-4, 1e-8))]
close(v[1] - v[0], math.log(1e4) / math.sqrt(2 * math.pi), 1e-6)

# 13. OU の F の部分積分の式：滑らかな w で常微分方程式の解と一致
tt = np.linspace(0, 2, 200001)
w = np.sin(3 * tt)
dw = 3 * np.cos(3 * tt)
direct = np.exp(-2) * 0.7 + trap(np.exp(-(2 - tt)) * dw, tt)
parts_ = np.exp(-2) * 0.7 + w[-1] - trap(np.exp(-(2 - tt)) * w, tt)
close(direct, parts_, 1e-6)

print("check_ch01: all assertions passed", file=sys.stdout)
