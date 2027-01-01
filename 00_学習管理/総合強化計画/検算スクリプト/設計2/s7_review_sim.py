# -*- coding: utf-8 -*-
"""設計書S7の査読用の検算（参照に0があるSchrödinger橋の反例と、D23の独立な再計算）。実行: python -u s7_review_sim.py"""
import sys, time
import numpy as np
from math import *
sys.stdout.reconfigure(encoding="utf-8")
print("[SB with a zero in the reference] R=[[1,1],[0,1]], marginals (1/2,1/2)")
R = np.array([[1., 1.], [0., 1.]]); a = b = np.array([.5, .5]); g = np.ones(2)
for it in range(1, 200001):
    f = a / (R @ g); g = b / (R.T @ f)
    if it in (10, 1000, 200000): print("   it=%d pi=" % it, np.round(f[:, None] * R * g, 6).tolist(), "f=", f / f[0], "g=", g / g[0])

def bsde(rng, M, n, xi, f, deg):
    h = 1 / n; dW = sqrt(h) * rng.standard_normal((n, M)); W = np.cumsum(dW, 0); Y = xi(W[-1])
    for i in range(n - 1, 0, -1):
        w = W[i - 1] / sqrt(i * h); B = np.stack([np.ones(M), w, w * w - 1][:deg + 1])
        G = B @ B.T
        Z = np.linalg.solve(G, B @ (Y * dW[i] / h)) @ B
        Y = np.linalg.solve(G, B @ (Y + h * f(Y, Z))) @ B
    z = (Y * dW[0]).mean() / h
    return (Y + h * f(Y, z)).mean(), z
t = time.time(); rng = np.random.default_rng(987654321)
r = np.array([bsde(rng, 10000, 20, lambda w: w, lambda y, z: .3 * y + .7 * z + .5, 1) for _ in range(60)])
m, se = r.mean(0), r.std(0, ddof=1) / sqrt(60); print("[D23 linear] Y0 %.5f (%.5f) z=%.2f | Z0 %.5f (%.5f) z=%.2f" % (m[0], se[0], (m[0] - 1.50696) / se[0], m[1], se[1], (m[1] - 1.34686) / se[1]))
r = np.array([bsde(rng, 40000, 40, lambda w: .25 * w * w, lambda y, z: .5 * z * z, 2)[0] for _ in range(40)])
m, se = r.mean(), r.std(ddof=1) / sqrt(40); print("[D23 quad .25] Y0 %.5f (%.5f) minus theory %.5f ; bias-corrected z=%.2f" % (m, se, m - .341246, (m - .341246 - 2.2e-4) / se), "time %.0f" % (time.time() - t))
