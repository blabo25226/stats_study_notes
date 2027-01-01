"""A5 独立検証（監査担当の a5_check.py とは別に書いた検算）"""
import sympy as sp, numpy as np
from fractions import Fraction as F
from itertools import product
from math import comb, exp

# --- A5-1: KM を定義 R(t)={Y>=t} から計算し、曲線下面積を場合分け ---
def km_steps(data):
    s, steps = F(1), [(F(0), F(1))]
    for t in sorted({u for u, d in data if d}):
        n = sum(u >= t for u, _ in data); k = sum(u == t and d == 1 for u, d in data)
        s *= 1 - F(k, n); steps.append((F(t), s))
    return steps
def area(steps, a, b):
    tot = F(0)
    for i, (t, s) in enumerate(steps):
        e = steps[i+1][0] if i+1 < len(steps) else F(10**6)
        lo, hi = max(t, a), min(e, b)
        if hi > lo: tot += s*(hi-lo)
    return tot
D = [(6,1),(9,0),(12,1),(15,1),(18,0)]
st = km_steps(D)
print("A5-1 KM", [(str(t), str(s)) for t, s in st])
print("  area[0,18]=", area(st, F(0), F(18)), " area[0,20] carry-forward=", area(st, F(0), F(20)), float(area(st, F(0), F(20))))
# 代替データ: 最長観測だけ 18+ -> 20+ または 23+
for last in (20, 23):
    D2 = D[:-1]+[(last,0)]; s2 = km_steps(D2)
    print("  last", last, "sum t", sum(u for u,_ in D2), "lam", F(3, sum(u for u,_ in D2)), "area20", area(s2, F(0), F(20)))
# 原題データ 10,13,18+,19,23+
s0 = km_steps([(10,1),(13,1),(18,0),(19,1),(23,0)])
print("  original KM", [(str(t), str(s)) for t, s in s0], "area20", area(s0,F(0),F(20)))
# 識別不能性の例: S1 は (18,20] で一定, S2 は 18 直後に 0 へ。真の面積差
print("  gap =", F(4,15)*2)

# --- A5-2: n=2, T~Exp(1), 打ち切り C~Exp(c) の E[NA(t)] を記号的に ---
u, t, c = sp.symbols('u t c', positive=True)
for n in (1, 2, 3):
    p = sp.exp(-(1+c)*u)            # P(個体が u で at risk)
    # E[int J/Y dN] = int P(Y>0) lam du （導出どおりか独立に確かめる: イベント強度 E[Y * J/Y] = P(Y>0)）
    val = sp.integrate(sp.expand(1-(1-p)**n), (u, 0, t))
    print("A5-2 n", n, "E[NA(1)] formula c=1/2:", float(val.subs({c: sp.Rational(1,2), t: 1})))
rng = np.random.default_rng(20261224)
for n in (1, 2, 3):
    N = 400000
    T = rng.exponential(1, (N, n)); C = rng.exponential(2, (N, n))
    est = np.zeros(N)
    for i in range(n):
        Y = np.minimum(T, C)
        r = (Y >= Y[:, [i]]).sum(1)
        est += np.where((T[:, i] <= C[:, i]) & (T[:, i] <= 1), 1/r, 0)
    print("     MC", est.mean(), "+-", est.std()/N**.5, " Lambda(1)=1")
# 予測可能変動 int J lam/Y du と Var(NA - Lambda*) の一致 (n=2, c=1/2, t=1)
n=2; N=400000
T = rng.exponential(1,(N,n)); C = rng.exponential(2,(N,n)); Y = np.minimum(T,C); d = T<=C
o = np.argsort(Y,1); Ys=np.take_along_axis(Y,o,1); ds=np.take_along_axis(d,o,1)
na = (ds[:,0]&(Ys[:,0]<=1))/2 + (ds[:,1]&(Ys[:,1]<=1))*1.0
Ls = np.minimum(Ys[:,1],1)
pv = np.minimum(Ys[:,0],1)/2 + (np.minimum(Ys[:,1],1)-np.minimum(Ys[:,0],1))
print("  E[NA-L*]", (na-Ls).mean(), "Var", (na-Ls).var(), "E<.>", pv.mean())

# --- A5-3: 期待情報量。ランダム打ち切りと TypeII ---
lam, y, g = sp.symbols('lambda y gamma', positive=True)
# 1個体: delta=1 密度 lam e^{-lam y} e^{-g y}; delta=0 密度 g e^{-g y} e^{-lam y}
Ed = sp.integrate(lam*sp.exp(-(lam+g)*y), (y, 0, sp.oo))
varscore = sp.integrate((1/lam-y)**2*lam*sp.exp(-(lam+g)*y), (y,0,sp.oo)) + sp.integrate(y**2*g*sp.exp(-(lam+g)*y), (y,0,sp.oo))
print("A5-3 E[delta]/lam^2 =", sp.simplify(Ed/lam**2), " Var score =", sp.simplify(varscore), " diff", sp.simplify(varscore-Ed/lam**2))

# --- A5-5: 同時刻の打ち切りを含める/外す ---
D5 = [(2,1),(3,0),(4,1),(4,0),(6,1),(8,0)]
print("A5-5 n(4) with >= :", sum(a>=4 for a,_ in D5), " excluding tied censored:", sum(a>4 or (a==4 and d) for a,d in D5))
print("     KM(4) correct", km_steps(D5)[2], " wrong", F(5,6)*F(2,3))

# --- A5-6: 3箱 Monty Hall を全列挙 ---
def monty(nbox, w):
    # 参加者は箱1、司会者は箱nbox を開けた。当たりが箱1なら確率 w、他の未選択箱なら等確率で外れを開ける
    like = {1: w}
    for j in range(2, nbox+1):
        like[j] = F(0) if j == nbox else F(1, nbox-2)
    tot = sum(like.values()); return {j: v/tot for j, v in like.items()}
for w in (F(0), F(1,3), F(1,2), F(1)):
    print("A5-6 w", w, "3box", {j:str(v) for j,v in monty(3,w).items()}, "4box", {j:str(v) for j,v in monty(4,w).items()})
