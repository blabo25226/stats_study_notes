"""第3章の数値実験。numpy と scipy だけを使う。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）

(i) 等方テンソル。シード 1, 2, 3 の各100個の乱数回転 Q で、
    残差 = max |Q Q Q Q C - C| を測る。
    合格: 3項の形 alpha dd + beta dd + gamma dd では全回転で残差 <= 1e-12。
    合格: C_1111 にだけ 1 を足したものでは、各シードの残差の最大値 >= 0.1。
    どちらかが破れたら不合格。
(ii) 急に動かした板（nu = U = 1、0 < y < 10、t = 1、陽的差分）。
    合格: r = nu dt/dy^2 = 0.4、N = 100, 200, 400 の最大誤差が単調に減り、
          隣り合う次数が [1.8, 2.2]、N = 400 の誤差 < 1e-3。
    合格（壊れることの確認）: r を約 0.55（ステップ数を整数に切り上げる）にすると
          N = 100 で max|u| > 1e2。
    どれかが破れたら不合格。
乱数は (i) の回転だけに使う。
"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import erfc

ok = True


def judge(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{name}: {'合格' if cond else '不合格'}")


def rotate(C, Q):
    return np.einsum("ip,jq,kr,ls,pqrs->ijkl", Q, Q, Q, Q, C, optimize=True)


d = np.eye(3)
alpha, beta, gamma = 0.7, 1.3, -0.4
C3 = (alpha * np.einsum("ij,kl->ijkl", d, d) + beta * np.einsum("ik,jl->ijkl", d, d)
      + gamma * np.einsum("il,jk->ijkl", d, d))
Cp = C3.copy()
Cp[0, 0, 0, 0] += 1.0
for seed in (1, 2, 3):
    Qs = Rotation.random(100, random_state=np.random.default_rng(seed)).as_matrix()
    r3 = max(np.abs(rotate(C3, Q) - C3).max() for Q in Qs)
    rp = max(np.abs(rotate(Cp, Q) - Cp).max() for Q in Qs)
    print(f"seed {seed}: 3項 {r3:.2e}  摂動 {rp:.3f}")
    judge(f"(i) seed {seed}", r3 <= 1e-12 and rp >= 0.1)


def explicit(N, r, L=10.0, T=1.0):
    dy = L / N
    steps = int(np.ceil(T / (r * dy**2) - 1e-9))
    dt = T / steps
    y = np.linspace(0, L, N + 1)
    u = np.zeros(N + 1)
    u[0] = 1.0
    lam = dt / dy**2
    for _ in range(steps):
        u[1:-1] = u[1:-1] + lam * (u[2:] - 2 * u[1:-1] + u[:-2])
    return y, u, lam


errs = []
for N in (100, 200, 400):
    y, u, lam = explicit(N, 0.4)
    errs.append(np.abs(u - erfc(y / 2)).max())
    print(f"N={N} r={lam:.3f} err={errs[-1]:.3e}")
orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
print("次数", [round(float(o), 3) for o in orders])
judge("(ii) 収束", errs[0] > errs[1] > errs[2] and all(1.8 <= o <= 2.2 for o in orders) and errs[2] < 1e-3)
y, u, lam = explicit(100, 0.55)
print(f"r={lam:.4f} max|u|={np.abs(u).max():.3e}")
judge("(ii) 不安定", np.abs(u).max() > 1e2)
sys.exit(0 if ok else 1)
