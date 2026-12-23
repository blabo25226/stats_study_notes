# -*- coding: utf-8 -*-
"""設計書S7の査読用の検算（決定論的な計算）。執筆者のスクリプトとは別の方法を使う。

実行: python -u s7_review_det.py 設計書S7のパス
"""
import sys, re
import numpy as np
from math import *
from scipy import integrate, linalg, special, optimize
from scipy.stats import norm, beta as Beta
sys.stdout.reconfigure(encoding="utf-8")
q = lambda f, a, b, **k: integrate.quad(f, a, b, limit=500, **k)[0]

print("[tables] pages / exercises")
p = sys.argv[1] if len(sys.argv) > 1 else __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '設計書', '設計書_S7_特殊・発展的SDE.md')
s = open(p, encoding="utf-8").read()
rows = re.findall(r"^\| (I{1,2}-(?:\d+|序)) \| ([^|]+) \| (\d+) \| ([\d/—]+) \| (今書く|保留|—) \| ([^|]*)\|", s, re.M)
tot = {}
for r in rows:
    vol = "I" if r[0].startswith("I-") else "II"
    ex = sum(map(int, r[3].split("/"))) if "/" in r[3] else 0
    tot.setdefault((vol, r[4]), [0, 0, 0]); t = tot[(vol, r[4])]
    t[0] += 1; t[1] += int(r[2]); t[2] += ex
    # compare with chapter section text
    m = re.search(r"\*\*%s [^\n]*（(\d+)頁" % re.escape(r[0]), s)
    e = None
    if m:
        body = s[m.end():]; body = body[:body.find("\n**I") if "\n**I" in body else None]
        k = re.search(r"\(e\) (\d+)問", body) or re.search(r"演習(\d+)問", body)
        e = int(k.group(1)) if k else None
    flag = "" if (m and int(m.group(1)) == int(r[2]) and (e is None or e == ex)) else "  <-- check"
    print("  ", r[0], r[2], ex, "| section:", m.group(1) if m else None, e, flag)
print("  ", tot)

print("[D18] discrete variance by independent Cholesky-free double sum, and 1/2 Gamma(2H+1)")
for H in (.3, .5, .7):
    h, n = .025, 512
    a = (1 - h) ** np.arange(n)           # weight of increment lag j
    r = lambda k: .5 * (abs(k + 1.) ** (2 * H) - 2 * abs(k * 1.) ** (2 * H) + abs(k - 1.) ** (2 * H))
    # sum over lag differences
    v = sum((2 if k else 1) * r(k) * np.dot(a[:n - k], a[k:]) for k in range(n)) * h ** (2 * H)
    cont = q(lambda x: x ** (1 - 2 * H) / (1 + x * x), 0, np.inf) * gamma(2 * H + 1) * sin(pi * H) / pi
    print("   H=%.1f disc %.5f cont(spectral) %.4f formula %.4f" % (H, v, cont, gamma(2 * H + 1) / 2))

print("[D19] discrete variance via impulse response sum; growth for b tau=1.7")
def imp(L, h, n):
    g = np.zeros(n + L + 1); g[L] = 1.0   # g[L+k] = response at step k
    for k in range(n - 1):
        g[L + k + 1] = g[L + k] - h * g[k]
    return g[L:L + n]
for tau in (.5, 1., 1.2):
    L = round(tau / .01); g = imp(L, .01, 60000)
    print("   tau=%.1f Var %.5f  K(tau) %.5f cont %.4f small-delay %s" % (tau, .01 * (g ** 2).sum(), .01 * (g[:-L] * g[L:]).sum(), (1 + sin(tau)) / 2 / cos(tau), 1 / (2 * (1 - tau)) if tau < 1 else None))
g = imp(170, .01, 9000); c = .01 * np.cumsum(g ** 2)
print("   b tau=1.7: E X^2 at 20,40,80 =", c[1999], c[3999], c[7999])

print("[D20]")
pc = lambda x: 1 / (pi * (1 - x * x + x ** 4)); a7 = 1 / sqrt(2)
Z = q(lambda x: exp(-x ** 4 / 4), -8, 8); pb = lambda x: exp(-x ** 4 / 4) / Z
for nm, d in (("Cauchy", pc), ("Boltzmann", pb)):
    U = 8 if nm == "Boltzmann" else np.inf
    ec = lambda w: 2 * (q(lambda x: d(x) * cos(w * x), 0, 8) if U == 8 else integrate.quad(d, 0, np.inf, weight="cos", wvar=w)[0])
    print("   %-9s near0 %.5f near7 %.5f P>1 %.5f Ecos %.5f Ecos2 %.5f" % (nm, 2 * q(d, 0, .1), 2 * q(d, a7 - .05, a7 + .05), 1 - 2 * q(d, 0, 1), ec(1), ec(2)))

print("[D21] peaks of the switching density (Beta * Gauss)")
xs = np.linspace(-1.5, 5.5, 1401)
u, w = np.polynomial.legendre.leggauss(400)
for kon, koff in ((.05, .1), (.3, .6), (3, 6)):
    # substitution through quantiles
    U = np.linspace(0, 1, 40001)[1:-1]; y = 4 * Beta.ppf(U, kon, koff)
    d = np.array([norm.pdf(x, y, sqrt(.125)).mean() for x in xs])
    pk = [round(xs[i], 2) for i in range(1, len(xs) - 1) if d[i] > d[i - 1] and d[i] > d[i + 1]]
    K = kon + koff; P = kon / K
    print("   ", (kon, koff), "mean %.5f var %.5f white %.4f peaks" % (4 * P, .125 + 16 * P * (1 - P) / (1 + K), .125 + 16 * P * (1 - P) / K), pk)

print("[D22] finite N by repeated convolution (independent of the Hubbard–Stratonovich route)")
def finN(sg, N):
    b = 2 / sg ** 2; dx = .05
    x = np.arange(-60, 61) * dx; f = np.exp(-b * x ** 4 / 4); f /= f.sum()
    k = int(log2(N)); assert 2 ** k == N
    for _ in range(k):
        f = np.convolve(f, f)
    S = (np.arange(len(f)) - len(f) // 2) * dx
    lw = np.where(f > 0, np.log(np.where(f > 0, f, 1)), -np.inf) + b * S ** 2 / (2 * N)
    w = np.exp(lw - lw.max()); return (w * S ** 2).sum() / w.sum() / N ** 2
sc = 2 * sqrt(2) * gamma(.75) / gamma(.25)
for sg in (.7, sc, 1.3):
    v0 = sqrt(2) * sg * gamma(.75) / gamma(.25)
    print("   sigma=%.5f E mean^2=%.5f, v0/N=%.5f, 2 v0/sg^2=%.4f" % (sg, finN(sg, 64), v0 / 64, 2 * v0 / sg ** 2))

print("[D23]")
for n in (20,):
    A, B, h = 1., 0., 1 / n
    for _ in range(n):
        A, B = A * (1 + .3 * h), B + h * (.3 * B + .7 * A + .5)
    print("   linear disc Y0 %.5f Z0 %.5f cont %.5f" % (B, A, .7 * exp(.3) + .5 * (exp(.3) - 1) / .3), "without z:", .5 * (exp(.3) - 1) / .3)
def quad_bsde(lam, n, M=None):
    A, B, h, bias = lam, 0., 1 / n, 0.
    try:
        for i in range(n, 0, -1):
            t = i * h
            if M and i > 1: bias += 3 * (3 * A * A * t * t + 2 * A * B * t + B * B) / (2 * M)
            A, B = A + 2 * h * A * A, B + h * A
    except OverflowError: return float("inf"), bias
    return B, bias
for lam, n in ((.1, 40), (.25, 40), (.45, 40), (.6, 40), (.6, 160)):
    print("   quad lam=%.2f n=%d disc %.6g bias %.2e cont %s" % (lam, n, *quad_bsde(lam, n, 40000), -.5 * log(1 - 2 * lam) if lam < .5 else "inf"))

print("[D24]")
for h in (.04, .01, .0025):
    n = round(1 / h); k = np.arange(1, n + 1); print("   h=%g %.5f diff %.4f" % (h, sqrt(h / 2 / pi) * (1 / np.sqrt(k)).sum(), sqrt(h / 2 / pi) * (1 / np.sqrt(k)).sum() - sqrt(2 / pi)))
print("[D25] Lyapunov iteration for the joint (error, innovation) recursion")
for K in (1., 2., .5):
    P = .5
    for _ in range(20000): P = (1 + .01 * (-1 - 2 * K)) ** 2 * P + .01 + K * K * .5 * .01
    ch = .02; cov = ch * ((1 + .01 * (-1 - 2 * K)) * ch * P - K * .5 * .01)
    print("   K=%.1f MSE %.5f cont %.5f corr %.5f" % (K, P, (1 + .5 * K * K) / (2 * (2 * K + 1)), cov / (ch * ch * P + .005)))

print("[others]")
print("   CLE cost", q(lambda x: 2 * (1 - x) / (1 + x), 0, 1), " exact", q(lambda x: -log(x), 0, 1))
print("   ruin", exp(-20 / 6) / 1.2, exp(-4), "u=0:", 1 / 1.2, "vs 1;  crossover u where approx<exact: ", optimize.brentq(lambda u: exp(-u / 6) / 1.2 - exp(-.2 * u), .1, 50))
for m in (2, 3, 4, 10, 100):
    # critical gain from characteristic polynomial via direct root search
    def re(c):
        # lambda(1+lambda/m)^m + c = 0 ; companion of chain
        M = np.zeros((m + 1, m + 1)); M[0, m] = -c
        for i in range(1, m + 1): M[i, i - 1] = m; M[i, i] = -m
        return linalg.eigvals(M).real.max()
    print("   Erlang m=%d  formula %.4f  root %.4f" % (m, m * tan(pi / 2 / m) / cos(pi / 2 / m) ** m, optimize.brentq(re, 1.2, 6)))
for sg in (.5, 1.):
    x = np.linspace(-4, 4, 80001); w = np.exp(-2 / sg ** 2 * (x ** 4 / 4 - x * x / 2)); w /= w.sum()
    print("   sync lambda", ((1 - 3 * x * x) * w).sum())
r = np.sqrt(4 * .49 + .8 ** 4) / 2 - .32
f = lambda c: -c / .64 - .5 * log(1 - c * c / .49)   # KL up to const: E|x-y|^2/(2 s^2) + MI
print("   SB cov formula %.6f minimiser %.6f" % (r, optimize.minimize_scalar(f, bounds=(0, .69), method="bounded", options=dict(xatol=1e-10)).x))
z = optimize.brentq(lambda z: z / 2 - 1 + exp(-z), .5, 3); print("   reset z* %.5f min %.4f" % (z, (exp(z) - 1) / z ** 2))
k = lambda t: exp(-t) + exp(-2 * t); C = lambda s, t: q(lambda x: k(s - x) * k(t - x), 0, s)
print("   Volterra Markov test %.4f %.4f" % (C(1, 3) * C(2, 2), C(1, 2) * C(2, 3)))
# Lyapunov exponent of switched system by the angular stationary problem: projective PDMP, finite-volume Markov chain
def lyap(k, K=4., n=4000):
    # r=v2/v1>0 use angle th in (0,pi/2); state0: v1'=K v2 ; state1: v2'=K v1 (after removing -1)
    th = (np.arange(n) + .5) * (pi / 2) / n; e = np.arange(n + 1) * (pi / 2) / n; dt = (pi / 2) / n
    F0 = -K * np.sin(e) ** 2; F1 = K * np.cos(e) ** 2
    # upwind: state0 moves down, state1 moves up. steady state via null vector, use sparse
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    A = lil_matrix((2 * n, 2 * n))
    for i in range(n):
        out0 = -F0[i] / dt; out1 = F1[i + 1] / dt
        A[i, i] -= k + (out0 if i > 0 else 0)
        if i > 0: A[i - 1, i] += out0
        A[n + i, i] += k
        A[n + i, n + i] -= k + (out1 if i < n - 1 else 0)
        if i < n - 1: A[n + i + 1, n + i] += out1
        A[i, n + i] += k
    A[0, :] = 1; rhs = np.zeros(2 * n); rhs[0] = 1
    p = spsolve(A.tocsc(), rhs)
    return -1 + K * ((p[:n] + p[n:]) * np.sin(th) * np.cos(th)).sum()
for k_ in (.05, .5, 5., 100.):
    a, b = lyap(k_, n=2000), lyap(k_, n=4000); print("   switched Lyapunov k=%g: %.4f (Richardson %.4f)" % (k_, b, 2 * b - a))
