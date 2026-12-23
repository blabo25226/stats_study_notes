"""F17 差し替え案の再確認: 分散も推定する通常の95%区間のモンテカルロ被覆率。r35_e（真の分散・条件つき計算）とは別法。"""
import numpy as np
rng = np.random.default_rng(2718)
def fit(r, y, h):
    k = abs(r) <= h; r, y = r[k], y[k]; w = 1-abs(r)/h; d = (r >= 0)*1.; X = np.c_[np.ones_like(r), d, r, d*r]
    A = np.linalg.inv(X.T@(X*w[:, None])); b = A@(X.T@(w*y)); u = (w*(y-X@b))[:, None]*X; return b[1], np.sqrt((A@(u.T@u)@A)[1, 1]*len(r)/(len(r)-4))
for n, h, R in ((500, .600, 8000), (500, .750, 8000), (5000, .375, 6000), (5000, .470, 6000)):
    c = 0
    for _ in range(R):
        r = rng.normal(size=n); y = (r >= 0)+r+np.sign(r)*r*r+.5*rng.normal(size=n); t, s = fit(r, y, h); c += abs(t-1) <= 1.959964*s
    print(n, h, round(c/R, 4), "MC SE", round((c/R*(1-c/R)/R)**.5, 4), flush=True)
