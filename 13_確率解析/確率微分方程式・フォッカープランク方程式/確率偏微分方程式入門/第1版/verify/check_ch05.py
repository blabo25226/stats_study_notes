"""第5章の式と数値の検算。失敗すると非0で終わる。

本文の式を写し直すのではなく、別の道（数値積分、常微分方程式の数値解、
数値微分、部分和）で同じ量を作って比べる。雑音は、道ごとの恒等式なので、
滑らかな代わりの道 b_k(t) に置き換えて確かめる（確率的な性質の検査ではない）。
"""
import numpy as np
from scipy.integrate import quad, solve_ivp

PI = np.pi
K = 5
T = 1.3
k = np.arange(1, K + 1)
lam = k.astype(float) ** 2
q = k ** -2.0
x0 = 1.0 / k ** 1.5


def b(t):          # 代わりの雑音の道（b(0)=0）
    return np.sin(k * t) + 0.3 * t * np.cos(k)


def db(t):
    return k * np.cos(k * t) + 0.3 * np.cos(k)


def mild(t):
    """定数変化の式を数値積分で作る。"""
    out = []
    for i in range(K):
        v, _ = quad(lambda s: np.exp(-lam[i] * (t - s)) * np.sqrt(q[i]) * db(s)[i],
                    0, t, epsabs=1e-13, epsrel=1e-13, limit=200)
        out.append(np.exp(-lam[i] * t) * x0[i] + v)
    return np.array(out)


def ode(rhs, t):
    sol = solve_ivp(rhs, (0, t), x0, rtol=1e-11, atol=1e-13, method="DOP853")
    return sol.y[:, -1]


# 1. 座標の方程式の数値解 = mild の式
for t in (0.4, T):
    assert np.allclose(ode(lambda s, x: -lam * x + np.sqrt(q) * db(s), t), mild(t), atol=1e-8)

# 2. 試験関数 x(pi-x) と対にした式（係数は数値積分で作る）
def e(j, x):
    return np.sqrt(2 / PI) * np.sin(j * x)


zeta = np.array([quad(lambda x: x * (PI - x) * e(j, x), 0, PI)[0] for j in k])
Azeta = np.array([quad(lambda x: -2.0 * e(j, x), 0, PI)[0] for j in k])   # (x(pi-x))'' = -2
assert np.allclose(Azeta, -lam * zeta, atol=1e-10)
nodes, weights = np.polynomial.legendre.leggauss(60)
s_nodes = (nodes + 1) * T / 2
path = np.array([mild(s) for s in s_nodes])
integral = (weights * T / 2) @ (path @ Azeta)
lhs = mild(T) @ zeta
rhs = x0 @ zeta + integral + (np.sqrt(q) * b(T)) @ zeta
assert abs(lhs - rhs) < 1e-8

# 本文の ||zeta||^2 = pi^5/30
assert abs(quad(lambda x: (x * (PI - x)) ** 2, 0, PI)[0] - PI ** 5 / 30) < 1e-10

# 3. 有界な摂動 B をもつ場合（演習C1）：ODE の解が、f=BX を入れた定数変化の式をみたす
B = 0.4 * np.array([[np.sin(i + 2 * j) for j in range(K)] for i in range(K)])
sol = solve_ivp(lambda s, x: -lam * x + B @ x + np.sqrt(q) * db(s), (0, T), x0,
                rtol=1e-11, atol=1e-13, method="DOP853", dense_output=True)
conv = np.zeros(K)
for i in range(K):
    conv[i] = quad(lambda s: np.exp(-lam[i] * (T - s)) * (B @ sol.sol(s))[i], 0, T,
                   epsabs=1e-11, epsrel=1e-11, limit=200)[0]
assert np.allclose(sol.y[:, -1], mild(T) + conv, atol=1e-7)
# 弱い式（試験関数は同じ zeta）
full = sol.sol(s_nodes).T
weak = x0 @ zeta + (weights * T / 2) @ (full @ Azeta + full @ B.T @ zeta) + (np.sqrt(q) * b(T)) @ zeta
assert abs(sol.y[:, -1] @ zeta - weak) < 1e-7

# 4. 変分解の条件：閉じた式と、分散の数値積分の一致
for j in (1, 3, 10):
    v = lambda t: quad(lambda r: np.exp(-2 * j * j * r), 0, t)[0]
    num = j * j * quad(v, 0, T)[0]
    y = 2 * j * j * T
    assert abs(num - T / 2 * (1 - (1 - np.exp(-y)) / y)) < 1e-9
    # 下限（y>=2T で増加する）
    assert 1 - (1 - np.exp(-y)) / y >= 1 - (1 - np.exp(-2 * T)) / (2 * T) - 1e-12


# 5. 強解・変分解の和（部分和の伸び方で収束と発散を分ける）
def E_AW(p, N, t=1.0):
    j = np.arange(1, N + 1, dtype=float)
    return np.sum(j ** 4 * j ** -p * (1 - np.exp(-2 * j * j * t)) / (2 * j * j))


def E_V(p, N, t=1.0):
    j = np.arange(1, N + 1, dtype=float)
    return np.sum(j ** 2 * j ** -p * (1 - np.exp(-2 * j * j * t)) / (2 * j * j))


N1, N2 = 10 ** 5, 10 ** 6
assert E_AW(4, N2) - E_AW(4, N1) < 1e-4            # p=4: 収束（強解）
assert E_AW(2, N2) / E_AW(2, N1) > 9.9             # p=2: N に比例して発散
assert E_V(2, N2) - E_V(2, N1) < 1e-4              # p=2: 変分解の条件は収束
assert E_V(1, N2) - E_V(1, N1) > 1.1               # p=1: log N で発散

# 6. 初期値の反例：x0 = sum j^{-1} e_{2^j}（lambda=4^j）
def norm_AS(s, J=40):
    j = np.arange(1, J + 1, dtype=float)
    return np.sqrt(np.sum((4.0 ** j / j * np.exp(-4.0 ** j * s)) ** 2))


total = 0.0
for j in range(1, 15):
    piece = quad(norm_AS, 4.0 ** -(j + 1), 4.0 ** -j, limit=200)[0]
    assert piece >= 3 / (4 * np.e * j)             # 区間ごとの下からの評価
    total += piece
assert total >= 3 / (4 * np.e) * sum(1 / j for j in range(1, 15))

# 7. 演習B3：||AS(s)x0|| の s→0 の伸びは s^{-(5-2r)/4}（r=0.75, 1.5）
for r in (0.75, 1.5):
    j = np.arange(1, 200001, dtype=float)
    f = lambda s: np.sqrt(np.sum(j ** (4 - 2 * r) * np.exp(-2 * j * j * s)))
    slope = (np.log(f(1e-6)) - np.log(f(1e-5))) / np.log(10.0)
    assert abs(slope - (5 - 2 * r) / 4) < 0.02
    assert slope < 1                                # 可積分

# 8. 演習A3・田中の構成：beta = sum sg(B) dB から B = sum sg(B) d beta に戻る
rng = np.random.default_rng(5)
n = 200000
dB = rng.standard_normal(n) * np.sqrt(1.0 / n)
Bp = np.concatenate([[0.0], np.cumsum(dB)])
sg = np.where(Bp[:-1] >= 0, 1.0, -1.0)
dbeta = sg * dB
assert np.allclose(np.cumsum(sg * dbeta), Bp[1:], atol=1e-10)
# 符号を反転した道も同じ beta で式をみたす（ずれは B=0 の出発の1歩だけ）
sg_m = np.where(-Bp[:-1] >= 0, 1.0, -1.0)
err = np.abs(np.cumsum(sg_m * dbeta) + Bp[1:]).max()
assert abs(err - 2 * abs(dB[0])) < 1e-9

print("check_ch05: all assertions passed")
