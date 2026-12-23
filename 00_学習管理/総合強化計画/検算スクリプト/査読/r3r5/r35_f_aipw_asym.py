"""R3 §3.2 の表の漸近標準偏差（n=1000）を2次元求積で計算。影響関数からスコアへの射影を引く。"""
import numpy as np
g1 = np.linspace(-9, 9, 721); g2 = np.linspace(-26, 26, 2081)   # x2 は裾が重いので広く
W = np.outer(np.exp(-g1**2/2), np.exp(-g2**2/2))/(2*np.pi)*(g1[1]-g1[0])*(g2[1]-g2[0]); a, b = np.meshgrid(g1, g2, indexing="ij")
eta = .25+.7*a-.2*b*b; e = 1/(1+np.exp(-eta)); q = 1/(1+np.exp(eta)); I = lambda f: float((W*f).sum()); n = 1000
G = np.stack([np.ones_like(a), a, b*b]); B = np.stack([np.ones_like(a), a, b]); base = a+b*b; print("mass", I(1+0*a))
def ols(w): M = np.array([[I(w*x*y) for y in B] for x in B]); return np.tensordot(np.linalg.solve(M, [I(w*x*base) for x in B]), B, 1)
Info = np.array([[I(e*q*x*y) for y in G] for x in G])
def sd(m0b, m1b):
    # 影響関数 A(Y-m1b)/e-(1-A)(Y-m0b)/q + m1b-m0b - 1。r1=mu1-m1b, r0=mu0-m0b
    r1, r0 = 1+base-m1b, base-m0b
    Ecx = r1-r0+m1b-m0b-1                            # E[phi|X] = 0
    v = I((1+r1**2)/e+(1+r0**2)/q-(r1-r0)**2+Ecx**2)
    c = np.array([I(((r1/e+m1b-m0b-1)-(-r0/q+m1b-m0b-1))*e*q*x) for x in G]) # Cov(phi, (A-e)G)
    return np.sqrt(v/n), np.sqrt((v-c@np.linalg.solve(Info, c))/n), v
z = 0*a
s = sd(z, z); print("HT 真e", s[0], "HT 推定e", s[1])
s = sd(ols(q), 1+ols(e)); print("AIPW e正 mu誤: phiの標本分散ベース", s[0], "実際", s[1], "被覆率", end=" ")
from math import erf; r = 1.96*s[0]/s[1]; print(erf(r/2**.5))
s = sd(base, 1+base); print("AIPW 両方正", s[0], s[1])
r = base-ols(e); print("4次モーメント型の打切り積分 E[e^{.8x^2}..] (|x2|<8,12,16):", [float((W*(abs(b) < L)*(1+r**2)**2/e**3).sum()) for L in (8, 12, 16)])
