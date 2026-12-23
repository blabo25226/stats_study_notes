# -*- coding: utf-8 -*-
# 査読E1: MC を使わない決定論的検算（ゆらぎの定理の離散化の偏り、例3.3 の緩和）＋軽い MC
import sys
import numpy as np
from scipy.linalg import solve_banded, expm
sys.stdout.reconfigure(encoding="utf-8")
I2 = np.eye(2); R = np.array([[0, -1.], [1, 0]])

print("=== 1. 積分型ゆらぎの定理: E[exp(-c ds)] をガウス積分の漸化式で厳密計算（MC なし）===")
# 確率積分は中点則。遷移は Euler または厳密。u_k(x)=C exp(-x'Px/2)


def ft(om, T, n, scheme, c=1.):
    h = T/n; B = -(I2 + om*R)
    if scheme == "Euler": A, q = I2 + h*B, 2*h
    else: A, q = expm(B*h), 1 - np.exp(-2*h)
    Bs, Ba = c*(B + B.T)/2, c*(B.T - B)/2   # 指数は -c/2 (x+Y)'B'(Y-x)
    P, logC = c*I2, 0.
    for _ in range(n):
        M = P + Bs + I2/q
        if np.linalg.eigvalsh(M).min() <= 0: return np.inf
        G = Ba + A/q
        logC += -np.log(q) - .5*np.log(np.linalg.det(M))
        P = A.T @ A/q - Bs - G.T @ np.linalg.solve(M, G); P = (P + P.T)/2
    P0 = P + (1 - c)*I2           # 初期の exp(+c|x|^2/2) と N(0,I)
    if np.linalg.eigvalsh(P0).min() <= 0: return np.inf
    return np.exp(logC - .5*np.log(np.linalg.det(P0)))


for T in (.5, 5.):
    for sch in ("Euler", "厳密遷移"):
        for n in (int(T/2e-3), int(T/1e-3), int(T/2.5e-4)):
            m1, m2 = ft(.7, T, n, sch), ft(.7, T, n, sch, 2.)
            print(f"T={T} {sch} h={T/n:.2e}: E[e^-ds]={m1:.5f}  E[e^-2ds]={m2:.4g}  40万標本の標準誤差={np.sqrt(max(m2-m1**2,0)/4e5) if np.isfinite(m2) else np.inf:.4f}")

print("=== 2. 例3.3: E_{x=1}[X_t^2], E[X_t] を後退方程式で計算（y=log x）===")
for s in (.8, 1.2):
    y = np.linspace(-25, 2.5, 5501); d = y[1] - y[0]; D = s*s/2
    pot = lambda q: -((1 - D)*q - np.exp(2*q)/2)    # ドリフト=-pot'
    ym = (y[1:] + y[:-1])/2
    up = np.zeros_like(y); dn = np.zeros_like(y)
    up[:-1] = D/d**2*np.exp(-(pot(ym) - pot(y[:-1]))/D); dn[1:] = D/d**2*np.exp(-(pot(ym) - pot(y[1:]))/D)
    dt = 5e-3; A = np.zeros((3, y.size)); A[1] = 1 + dt/2*(up + dn); A[0, 1:] = -dt/2*up[:-1]; A[2, :-1] = -dt/2*dn[1:]
    Lap = lambda u: np.concatenate([(up[:-1]*(u[1:] - u[:-1])), [0]]) + np.concatenate([[0], dn[1:]*(u[:-1] - u[1:])])
    U = np.stack([np.exp(y), np.exp(2*y)], 1); i0 = np.argmin(abs(y)); out = {}; acc = np.zeros(2); cnt = 0
    for k in range(1, 8001):
        rhs = U + dt/2*np.stack([Lap(U[:, 0]), Lap(U[:, 1])], 1)
        if k <= 4: U = solve_banded((1, 1), np.vstack([2*A[0], 2*A[1] - 1, 2*A[2]]), U)   # 陰的Eulerで開始
        else: U = solve_banded((1, 1), A, rhs)
        t = k*dt
        if 8 < t <= 20: acc += U[i0]; cnt += 1
        if k in (800, 1600, 4000, 8000): out[t] = np.round(U[i0], 4)
    print(f"s={s}: (E X, E X^2) t={ {a: tuple(b) for a, b in out.items()} }  8<t<=20 の時間平均={np.round(acc/cnt, 4)}  定常 E X^2={1-s*s/2:.4f}")

print("=== 3. OU: 漸近分散と最尤推定量（軽い MC）===")
rng = np.random.default_rng(424242)
th, sg, T, h, M = 1.3, .8, 200., .04, 8000
s2 = sg*sg/2/th; e = np.exp(-th*h); sd = np.sqrt(s2*(1 - e*e))
X = np.sqrt(s2)*rng.standard_normal(M); X0 = X.copy(); A1 = np.zeros(M); A2 = np.zeros(M)
for _ in range(int(T/h)):
    Y = e*X + sd*rng.standard_normal(M); A1 += h*(X + Y)/2; A2 += h*(X*X + Y*Y)/2; X = Y
hat = -(X**2 - X0**2 - sg**2*T)/2/A2
print(f"f=x  : {A1.var()/T:.4f}  有限T厳密 {sg**2/th**2*(1 - (1 - np.exp(-th*T))/th/T):.4f} 極限 {sg**2/th**2:.4f}")
print(f"f=x^2: {A2.var()/T:.4f}  有限T厳密 {sg**4/2/th**3*(1 - 1/(2*th*T)):.4f} 極限 {sg**4/2/th**3:.4f}")
print(f"T Var(MLE)={T*hat.var():.3f}±{2*th*np.sqrt(2/M):.3f}  理論 {2*th}")

print("=== 4. 非可逆性: 非定常・非等方・変係数でなくても定理11.2 を多変量OUの別式と照合 ===")
from scipy.linalg import solve_continuous_lyapunov as lyap
for _ in range(3):
    G = rng.normal(size=(2, 2)); Dm = G @ G.T + .3*I2; A = rng.normal(size=(2, 2)) - 2.2*I2
    S = lyap(A, -Dm); Q = -(A @ S + Dm/2)
    v1 = 2*np.trace(A.T @ np.linalg.inv(Dm) @ A @ S) + np.trace(A)         # カタログの式
    Z = rng.multivariate_normal([0, 0], S, 400000)
    v = Z @ (A + Dm @ np.linalg.inv(S)/2).T                               # J/pi = b + a S^{-1}x/2
    v2 = 2*np.einsum('ij,jk,ik->i', v, np.linalg.inv(Dm), v).mean()        # 接続 定理11.2
    print(f"カタログ {v1:.4f}  接続ノート定理11.2（標本平均）{v2:.4f}")
