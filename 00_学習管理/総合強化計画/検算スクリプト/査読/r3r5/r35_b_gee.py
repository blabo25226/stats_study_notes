"""R3 第2章: 一般行列の GEE から KC/MD/FG を直接計算し、閉じた式と比べる。続けて第1種過誤の表。"""
import numpy as np
from scipy import stats
rng = np.random.default_rng(777); m = 20
def sqrtm_inv(M):  # (I-H)^{-1/2}: 非対称なので固有分解
    w, U = np.linalg.eig(M); return (U@np.diag(w**-.5)@np.linalg.inv(U)).real
def general(yb, k, cell, rho=.05):
    arm = np.r_[np.zeros(k), np.ones(k)]; ph = [yb[:k].mean(), yb[k:].mean()]
    Vi, D, e = [], [], []
    for i, g in enumerate(arm):
        q = ph[int(g)]; x = [1-g, g] if cell else [1., g]
        Vi.append(np.linalg.inv(q*(1-q)*((1-rho)*np.eye(m)+rho))); D.append(q*(1-q)*np.tile(x, (m, 1)))
        s = round(yb[i]*m); e.append(np.r_[np.ones(s), np.zeros(m-s)]-q)
    B = np.linalg.inv(sum(d.T@v@d for d, v in zip(D, Vi))); c = np.array([-1., 1.]) if cell else np.array([0, 1.])
    out = {}
    for nm in ("naive", "KC", "MD", "FG"):
        M = np.zeros((2, 2))
        for d, v, r in zip(D, Vi, e):
            H = d@B@d.T@v; I = np.eye(m)
            rr = {"KC": lambda: sqrtm_inv(I-H)@r, "MD": lambda: np.linalg.solve(I-H, r)}.get(nm, lambda: r)()
            u = d.T@v@rr
            if nm == "FG": u = u/np.sqrt(1-np.minimum(.75, np.diag(d.T@v@d@B)))
            M += np.outer(u, u)
        out[nm] = float(c@B@M@B@c)
    return out
k = 5; yb = np.r_[rng.binomial(m, .3, k), rng.binomial(m, .4, k)]/m
ph = [yb[:k].mean(), yb[k:].mean()]
cf = sum(((yb[a*k:(a+1)*k]-ph[a])**2).sum()/(k**2*(ph[a]*(1-ph[a]))**2) for a in (0, 1))
print("closed form", cf, "x5/4", cf*1.25, "x(5/4)^2", cf*1.25**2)
print("cell means ", general(yb, k, True)); print("intercept+trt", general(yb, k, False))
print("SE<=.0011 (4万回)")
for K in (6, 10, 20, 40):
    k = K//2; R = 40000; a, b = .3*19, .7*19
    y = rng.binomial(m, rng.beta(a, b, (2, R, k)))/m; ph = y.mean(2)
    V = (((y-ph[..., None])**2).sum(2)/(k*ph*(1-ph))**2).sum(0); d = np.abs(np.log(ph/(1-ph))[1]-np.log(ph/(1-ph))[0])
    f = k/(k-1); z, t = stats.norm.ppf(.975), stats.t.ppf(.975, K-2)
    print(K, [round(float((d > q*np.sqrt(V*g)).mean()), 4) for g in (1, f, f*f) for q in (z, t)], "V=0:", int((V == 0).sum()))
