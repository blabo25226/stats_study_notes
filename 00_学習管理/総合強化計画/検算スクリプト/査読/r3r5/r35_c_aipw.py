"""R3 §3.2 の表と TMLE。シード・実装は元の検算と別。引数: シード"""
import sys, numpy as np
from scipy.special import expit
rng = np.random.default_rng(int(sys.argv[1])); n, R = 1000, 3000
def lg(X, a, w=None):
    b = np.zeros(X.shape[1])
    for _ in range(30):
        p = expit(X@b); s = np.linalg.solve(X.T@(X*(p*(1-p))[:, None]), X.T@(a-p)); b += s
        if abs(s).max() < 1e-10: break
    return b
est = {k: [] for k in ("HT真", "HT推定", "gg", "g_mu誤", "mu正_e誤", "bb", "TMLE")}; cov = {k: 0 for k in ("gg", "g_mu誤", "mu正_e誤", "bb")}; clip = 0; res = 0
for _ in range(R):
    x = rng.normal(size=(n, 2)); e = expit(.25+.7*x[:, 0]-.2*x[:, 1]**2); A = (rng.random(n) < e)*1.; Y = A+x[:, 0]+x[:, 1]**2+rng.normal(size=n)
    o = np.ones(n); G = np.c_[o, x[:, 0], x[:, 1]**2]; B = np.c_[o, x]
    eg, eb = (expit(D@lg(D, A)) for D in (G, B)); clip += ((eg < .005) | (eg > .995)).sum(); eg, eb = (np.clip(v, .005, .995) for v in (eg, eb))
    mu = lambda D: [D@np.linalg.lstsq(D[A == a], Y[A == a], rcond=None)[0] for a in (0, 1)]
    mg, mb = mu(G), mu(B)
    est["HT真"].append((A*Y/e-(1-A)*Y/(1-e)).mean()); est["HT推定"].append((A*Y/eg-(1-A)*Y/(1-eg)).mean())
    for k, ee, (m0, m1) in (("gg", eg, mg), ("g_mu誤", eg, mb), ("mu正_e誤", eb, mg), ("bb", eb, mb)):
        f = A/ee*(Y-m1)-(1-A)/(1-ee)*(Y-m0)+m1-m0; est[k].append(f.mean()); cov[k] += abs(f.mean()-1) < 1.96*f.std(ddof=1)/n**.5
    lo, hi = Y.min(), Y.max(); y = (Y-lo)/(hi-lo); q = [np.clip((v-lo)/(hi-lo), 1e-3, 1-1e-3) for v in mb]; H = A/eg-(1-A)/(1-eg); ep = 0.
    off = np.log(np.where(A == 1, q[1], q[0])/(1-np.where(A == 1, q[1], q[0])))
    for _ in range(50):
        p = expit(off+ep*H); d = (H*(y-p)).sum()/(H*H*p*(1-p)).sum(); ep += d
        if abs(d) < 1e-12: break
    q1 = expit(np.log(q[1]/(1-q[1]))+ep/eg); q0 = expit(np.log(q[0]/(1-q[0]))-ep/(1-eg)); psi = (q1-q0).mean(); est["TMLE"].append(psi*(hi-lo))
    res = max(res, abs((A/eg*(y-q1)-(1-A)/(1-eg)*(y-q0)+q1-q0-psi).mean()))
for k, v in est.items(): print(f"{k:8s} bias {np.mean(v)-1:+.4f} (se {np.std(v)/R**.5:.4f}) sd {np.std(v):.4f} cover {cov.get(k, 0)/R:.4f}")
print("切り詰め件数", clip, "TMLE後の |P_n phi| 最大", res)
