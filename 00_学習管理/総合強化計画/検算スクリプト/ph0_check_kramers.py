# -*- coding: utf-8 -*-
"""PH0 roadmap: Kramers rate vs exact mean first-passage time (overdamped, 1D).

gamma dX = -U'(X) dt + sqrt(2 gamma kT) dW,  U = x^4/4 - x^2/2, gamma = 1.
MFPT from x0 to absorbing point c (reflecting at -infinity):
    tau(x0 -> c) = (1/D) int_{x0}^{c} dy exp(U(y)/kT) int_{-inf}^{y} dz exp(-U(z)/kT)
Kramers: k = sqrt(U''(a) |U''(b)|) / (2 pi gamma) * exp(-dU/kT)
"""
import numpy as np
from scipy import integrate


def U(x):
    return x**4 / 4 - x**2 / 2


def mfpt(x0, c, kT, gamma=1.0):
    D = kT / gamma
    zs = np.linspace(-6.0, c, 400001)
    w = np.exp(-(U(zs) - U(-1.0)) / kT)
    inner = integrate.cumulative_trapezoid(w, zs, initial=0.0)
    mask = zs >= x0
    outer = np.exp((U(zs[mask]) - U(-1.0)) / kT) * inner[mask]
    return integrate.trapezoid(outer, zs[mask]) / D


for kT in (0.1, 0.05, 0.025):
    k_kr = np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-0.25 / kT)
    t_top = mfpt(-1.0, 0.0, kT)
    t_far = mfpt(-1.0, 1.0, kT)
    print(f"kT={kT}: 1/k_Kramers={1/k_kr:.4e}, MFPT(-1->0)={t_top:.4e}, MFPT(-1->+1)={t_far:.4e}, "
          f"ratio far*k={t_far*k_kr:.4f}, top*2k={t_top*2*k_kr:.4f}")
