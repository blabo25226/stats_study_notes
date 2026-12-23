# -*- coding: utf-8 -*-
# 査読E1: スペクトル・初到達時刻・爆発・多項式収束・準定常分布・Harris
import sys
import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded, eigh
from scipy.integrate import quad
from scipy.special import erf, gamma as Gm
from scipy.stats import norm
sys.stdout.reconfigure(encoding="utf-8")


def spec(U, D, lo, hi, n, k=3, kill=(False, False)):
    """Lf = D f'' - U'f' の有限体積近似（詳細釣り合いを保つ）。kill=True の端は吸収。"""
    X = np.linspace(lo, hi, n); h = X[1] - X[0]; Xm = (X[1:] + X[:-1])/2
    u, um = U(X), U(Xm)
    up = D/h**2*np.exp(-(um - u[:-1])/D); dn = D/h**2*np.exp(-(um - u[1:])/D)
    d = np.zeros(n); d[:-1] += up; d[1:] += dn
    if not kill[0]: pass
    else: d[0] += D/h**2*np.exp(-(U(lo - h/2) - u[0])/D)
    if kill[1]: d[-1] += D/h**2*np.exp(-(U(hi + h/2) - u[-1])/D)
    return eigh_tridiagonal(d, -np.sqrt(up*dn), select='i', select_range=(0, k - 1))[0]


U = lambda q: q**4/4 - q**2/2
print("=== 1. 二重井戸の表（接続§9.3、エルゴード§6.5）: Richardson 外挿 ===")
for D in (.1, .05, .035, .03, .025, .015):
    lo, hi = -2.6, 2.6
    e1 = spec(U, D, lo, hi, 6001); e2 = spec(U, D, lo, hi, 12001)
    e = (4*e2 - e1)/3
    kk = np.sqrt(2)/(2*np.pi)*np.exp(-.25/D)
    # T(-1->0): 台形則の累積（細格子）
    y = np.linspace(-3.2, 0, 400001); hh = y[1] - y[0]
    w = np.exp(-(U(y) + .25)/D); cum = np.concatenate([[0], np.cumsum((w[1:] + w[:-1])/2)*hh])
    g = np.exp((U(y) + .25)/D)*cum; i = np.searchsorted(y, -1 - 1e-12)
    T0 = ((g[i:-1] + g[i+1:])/2).sum()*hh/D
    # -1 -> +1
    y2 = np.linspace(-3.2, 1, 500001); h2 = y2[1] - y2[0]
    w = np.exp(-(U(y2) + .25)/D); c2 = np.concatenate([[0], np.cumsum((w[1:] + w[:-1])/2)*h2])
    g2 = np.exp((U(y2) + .25)/D)*c2; j = np.searchsorted(y2, -1 - 1e-12)
    T1 = ((g2[j:-1] + g2[j+1:])/2).sum()*h2/D
    r = e[1]/(2*kk)
    print(f"D={D:.3f} lam1={e[1]:.4e} 1/T(-1,0)={1/T0:.4e} 2k={2*kk:.4e} lam1/2k={r:.4f} (1-r)/D={(1-r)/D:.2f} lam2={e[2]:.3f} k*T(-1->1)={kk*T1:.4f}")

print("=== 2. 非対称井戸 U+0.1x, D=0.025 ===")
Ua = lambda q: U(q) + .1*q
mL, sd, mR = np.sort(np.roots([1, 0, -1, .1]).real); upp = lambda q: 3*q*q - 1
for D in (.05, .025):
    e = spec(Ua, D, -2.6, 2.6, 12001)
    ks = sum(np.sqrt(upp(q)*-upp(sd))/(2*np.pi)*np.exp(-(Ua(sd) - Ua(q))/D) for q in (mL, mR))
    print(f"D={D}: lam1/(k1+k2) = {e[1]/ks:.4f}")

print("=== 3. Holley-Stroock（エルゴード§6.4） ===")
for A in (.5, 1, 2):
    print(A, round(spec(lambda q: q*q/2 + A*np.sin(3*q), 1., -9, 9, 8001)[1], 4), round(np.exp(-2*A), 4))

print("=== 4. 準定常: 井戸の脱出率（吸収端が鞍点 / 鞍点の先）と Kramers 率 k（エルゴード§9.4の未検算事項）===")
for D in (.05, .03, .02, .015):
    kk = np.sqrt(2)/(2*np.pi)*np.exp(-.25/D); out = []
    for c in (0., .5, .8):
        n = 12001; e = spec(U, D, -2.6, c - (c + 2.6)/n, n, 1, (False, True)); out.append(e[0]/kk)
    print(f"D={D}: lam_D/k  鞍点0: {out[0]:.4f}  c=0.5: {out[1]:.4f}  c=0.8: {out[2]:.4f}")

print("=== 5. Brown運動の準定常分布 pi^2/(2a^2) ===")
a = 1.7; n = 4000; h = a/n
print(eigh_tridiagonal(np.full(n-1, 1/h**2), np.full(n-2, -.5/h**2), select='i', select_range=(0, 0))[0][0], np.pi**2/2/a**2)

print("=== 6. dX=X^3dt+dW の生存確率（後退方程式, 0 出発）===")
for Lb, n in ((8., 8001), (16., 16001)):
    X = np.linspace(-Lb, Lb, n); h = X[1] - X[0]; dt = 1e-3
    b = X**3
    # 指数型の風上（Scharfetter-Gummel相当）: 遷移率を尺度関数で決める
    up = .5/h**2*np.exp(np.clip(b*h, -30, 30)); dn = .5/h**2*np.exp(np.clip(-b*h, -30, 30))
    A = np.zeros((3, n)); A[1] = 1 + dt*(up + dn)/1.; A[0, 1:] = -dt*up[:-1]; A[2, :-1] = -dt*dn[1:]
    u = np.ones(n); out = {}
    for s in range(1, 4001):
        u = solve_banded((1, 1), A, u)
        if s in (1000, 2000, 4000): out[s] = u[n//2]
    print(f"L={Lb}: ", {k/1000: round(v, 4) for k, v in out.items()}, " 文書: 0.68, 0.27, 0.04")

print("=== 7. 多項式収束（エルゴード例4.4）: 全変動の対数傾き ===")


def tv(kap, times, n=1601, um=11.):
    X = np.sinh(np.linspace(-um, um, n)); xm = (X[1:] + X[:-1])/2; dx = np.diff(X)
    m = np.zeros(n); m[1:-1] = (X[2:] - X[:-2])/2; m[0], m[-1] = dx[0]/2, dx[-1]/2
    m = m*(1 + X*X)**(-kap/2); c = (1 + xm*xm)**(-kap/2)/dx
    d = np.zeros(n); d[:-1] += c; d[1:] += c; d = d/m
    S = np.diag(d) - np.diag(c/np.sqrt(m[1:]*m[:-1]), 1) - np.diag(c/np.sqrt(m[1:]*m[:-1]), -1)
    lam, Q = eigh(S); lam = lam.clip(0); i = n//2; ph = m/m.sum()
    return np.array([np.abs((Q[i]/np.sqrt(m[i])*np.exp(-lam*s)) @ Q.T*np.sqrt(m) - ph).sum() for s in times])


ts = np.array([300., 1000, 3000, 10000])
for kap in (2., 3., 5.):
    q = tv(kap, ts); print(kap, np.round(np.diff(np.log(q))/np.diff(np.log(ts)), 3), "理論", -(kap - 1)/2)

print("=== 8. Harris の定理（文書と同じ連鎖を別実装）===")
N = 60; P = np.diag(np.full(N, .2), 1) + np.diag(np.full(N, .6), -1) + np.diag(np.full(N + 1, .2)); P[0, 0], P[N, N] = .8, .4
Pn = np.linalg.matrix_power(P, 10); V = 3**(np.arange(N + 1)/2); gam = (.2 + 2*np.sqrt(.12))**10
K = (Pn @ V - gam*V).max(); Rr = 3*K/(1 - gam); Cc = V <= Rr; al = Pn[Cc].min(0).sum(); a0 = al/2; g0 = (gam + 2*K/Rr + 1)/2; be = a0/K
bar = max(1 - al + a0, (2 + Rr*be*g0)/(2 + Rr*be)); W = 1 + be*V
act = max((np.abs(Pn[i] - Pn[j]) @ W)/(W[i] + W[j]) for i in range(N + 1) for j in range(i))
print(f"bar alpha={bar:.4f}, 実際の縮小率={act:.4f}, 重み確認 min PV-..={(gam*V + K - Pn@V).min():.2e}")

print("=== 9. 正規分布の全変動・反射カップリング・Bessel逆数・例3.3のモーメント ===")
dd, sg = 1.7, .9
print(quad(lambda z: abs(norm.pdf(z, 0, sg) - norm.pdf(z, dd, sg)), -12, 14, limit=300, points=[dd/2])[0], 2*(2*norm.cdf(dd/2/sg) - 1))
for t in (.5, 1, 4): print(t, round(erf(1/np.sqrt(2*t)), 4), end=" ")
print()
for s in (.8, 1.2):
    al = 1/s**2 - .5
    print(f"s={s}: E[X]={s*Gm(al+.5)/Gm(al):.4f}, E[X^2]={s*s*al:.4f}")
