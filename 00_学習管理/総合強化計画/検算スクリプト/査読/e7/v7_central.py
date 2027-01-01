# s2_check_num.py の B 節（中心差分の負の密度）だけを再現し、dt 依存も見る
import numpy as np
def B(z):
    z = np.asarray(z, float); out = np.ones_like(z); nz = np.abs(z) > 1e-12
    out[nz] = z[nz] / np.expm1(z[nz]); return out
xg = np.linspace(-3, 3, 61); h = xg[1] - xg[0]
Phi = (xg**4 / 4 - xg**2 / 2) / 0.1; dP = np.diff(Phi); b = -dP / h
Bm = np.max(B(-np.abs(dP)))
dt0 = 0.2 * h**2 / (max(1.0, Bm) * Bm)
m = len(xg)
G = np.zeros((m, m))
for i in range(m - 1):
    cl, cr = b[i] / 2 + 1 / h, b[i] / 2 - 1 / h
    G[i, i] -= cl / h; G[i, i + 1] -= cr / h; G[i + 1, i] += cl / h; G[i + 1, i + 1] += cr / h
print("max|dPhi|", abs(dP).max(), "dt0", dt0)
for f in (1.0, 0.1):
    dt = dt0 * f; T = np.eye(m) + dt * G
    p = np.zeros(m); p[45] = 1 / h; mn = 0
    for _ in range(int(20000 / f)):
        p = T @ p; mn = min(mn, p.min())
    print("dt factor", f, "min over run", mn, "final min", p.min(), "mass", p.sum() * h,
          "rho", max(abs(np.linalg.eigvals(T))))
w, v = np.linalg.eig(G); k = np.argmin(abs(w)); s = np.real(v[:, k]); s /= s.sum() * h
print("discrete stationary min (central)", s.min())
