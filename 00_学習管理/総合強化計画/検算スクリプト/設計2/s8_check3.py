# -*- coding: utf-8 -*-
"""設計書 S8（SPDE）の検算 3: 確率Allen-Cahn方程式の準安定遷移（Neumann条件、(0,L)、L<pi）。

du=(u_xx+u-u^3)dt+sqrt(2D)dW。u=-1 から u=+1 の近傍への平均到達時間を、
Nモードに切断したKramers公式
  E tau ~ 2pi {(1/2) prod_{k=1}^{N-1} (lam_k-1)/(lam_k+2)}^{1/2} exp(L/(4D)),  lam_k=(k pi/L)^2
と比べる（N→∞ の積は sqrt2 sin L/sinh(sqrt2 L)）。
D18の規約（sqrt(eps)dW）では eps=2D、準ポテンシャル V=2dE=L/2。
公式は D→0 の漸近式なので、比が1に近づく傾向だけを見る。
有限のDでの値は、速いモード(k>=1)を消去した有効1次元拡散の求積とも比べる。
使い方: python s8_check3.py D [R] [dt] [N]   （R=0 なら求積だけ）
"""
import sys
import numpy as np

pi = np.pi
L, J = 1.0, 24
D = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0625
R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0025
N = int(sys.argv[4]) if len(sys.argv) > 4 else 8
rng = np.random.default_rng([20261224, int(round(10000 * D))])
k = np.arange(N)
x = (np.arange(J) + 0.5) * L / J
E = np.sqrt(2 / L) * np.cos(np.outer(k, x) * pi / L)
E[0] = 1 / np.sqrt(L)
nu = (k * pi / L) ** 2
lam = nu + 2.0                            # 井戸での線形化を陰に含める: u-u^3 = -2u + (3u-u^3)
e = np.exp(-lam * dt)
ph = -np.expm1(-lam * dt) / lam
s = np.sqrt(2 * D) * np.sqrt(-np.expm1(-2 * lam * dt) / (2 * lam))
back = E.T * (ph * L / J)
X = np.zeros((R, N))
X[:, 0] = -np.sqrt(L)
tau = np.full(R, np.nan)
alive = np.arange(R)
t = 0.0
while R and len(alive) and t < 5000:
    u = X @ E
    X = e * X + (u * (3 - u * u)) @ back + s * rng.standard_normal(X.shape)
    t += dt
    hit = X[:, 0] / np.sqrt(L) > 0.8       # 空間平均が0.8を超えたら到達
    if hit.any():
        tau[alive[hit]] = t
        alive, X = alive[~hit], X[~hit]
assert not np.isnan(tau).any()
pre = 2 * pi * np.sqrt(0.5 * np.prod((nu[1:] - 1) / (nu[1:] + 2)))
pinf = 2 * pi * np.sqrt(np.sin(L) / (np.sqrt(2) * np.sinh(np.sqrt(2) * L)))
kf = pre * np.exp(L / (4 * D))
# 有効1次元拡散: F(m)=L V(m)+(D/2)sum ln(nu_k-1+3m^2)+(3/4)L s2(m)^2、拡散係数 D/L（1次の摂動まで）
g = np.linspace(-3, 3, 24001)
dg = g[1] - g[0]
q = (nu[1:, None] - 1 + 3 * g ** 2) if N > 1 else np.ones((1, len(g)))
s2 = D / L * np.sum(1 / q, 0) if N > 1 else 0 * g
F = (L * (g ** 4 / 4 - g ** 2 / 2) + 0.75 * L * s2 ** 2) / D + 0.5 * np.sum(np.log(q), 0)
F -= F.min()
inner = np.cumsum(np.exp(-F)) * dg
a, b = np.searchsorted(g, [-1.0, 0.8])
eff = L / D * np.sum(np.exp(F[a:b]) * inner[a:b]) * dg
if R == 0:                                 # 乱数なし: 求積と漸近公式の比だけ
    print(f"D={D}, N={N}: 有効1次元の求積/漸近公式 = {eff/kf:.4f}")
    sys.exit(0)
m, se = tau.mean(), tau.std(ddof=1) / np.sqrt(R)
print(f"D={D}, dt={dt}, R={R}: 有効1次元の求積 {eff:.2f}、シミュレーションとの比 {m/eff:.3f}±{se/eff:.3f}")
print(f"  前因子 N={N}: {pre:.4f}, N=∞: {pinf:.4f}")
print(f"  平均到達時間 {m:.2f}±{se:.2f}  公式 {kf:.2f}  比 {m/kf:.3f}±{se/kf:.3f}  sd/mean={tau.std()/m:.3f}")
