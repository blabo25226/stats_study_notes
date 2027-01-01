"""R5 F17: 左右の2次係数 -+1, 誤差SD .5, 三角カーネル, X~N(0,1), 跳び1。
目安規則 h=2.58 s n^(-1/5) と、MSE を最小にする h（条件つき MSE を X の標本で平均して最小化）で被覆率を比べる。"""
import numpy as np
from scipy import stats
rng = np.random.default_rng(99); z = stats.norm.ppf(.975); sg = .5
def side(r, h):  # 右側: 局所線形の切片の重み
    u = r[(r >= 0) & (r <= h)]; w = 1-u/h; s0, s1, s2 = w.sum(), (w*u).sum(), (w*u*u).sum(); return u, w*(s2-s1*u)/(s0*s2-s1**2)
def bias_var(r, h):
    b = v = 0
    for s in (r, -r): u, l = side(s, h); b += (l*u*u).sum(); v += sg**2*(l*l).sum()
    return b, v  # 右 +u^2, 左 -u^2 なので差の偏りは和
def cover(n, rule, R):
    c = 0; ratio = []
    for _ in range(R):
        r = rng.normal(size=n); h = rule(r, n); b, v = bias_var(r, h); ratio.append(b/v**.5)
        c += stats.norm.cdf(z-b/v**.5)-stats.norm.cdf(-z-b/v**.5)  # 真の分散を使う条件つき被覆率（MC誤差なし）
    return round(c/R, 4), round(float(np.mean(ratio)), 3)
for n in (500, 5000, 50000):
    R = 400 if n < 50000 else 60; S = [rng.normal(size=n) for _ in range(40)]; hs = np.linspace(.15, 1.6, 59) if n < 50000 else np.linspace(.08, .8, 49)
    mse = [np.mean([b*b+v for b, v in (bias_var(r, h) for r in S)]) for h in hs]; ho = hs[int(np.argmin(mse))]
    rot = lambda r, n: 2.58*min(r.std(ddof=1), np.subtract(*np.percentile(r, [75, 25]))/1.349)*n**-.2
    print(n, "目安 h=%.3f" % (2.58*n**-.2), cover(n, rot, R), "| MSE最小 h=%.3f" % ho, cover(n, lambda r, n: ho, R))
print("漸近 |bias|/se=1/2 のとき", stats.norm.cdf(z-.5)-stats.norm.cdf(-z-.5))
