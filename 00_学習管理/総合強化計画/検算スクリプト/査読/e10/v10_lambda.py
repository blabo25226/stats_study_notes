import numpy as np
def lam_odd(beta, N=20001):
    Lx = 3.0 if beta <= 40 else 2.2
    xs = np.linspace(0, Lx, N); dx = xs[1]-xs[0]
    u = xs**4/4-xs**2/2
    um = u.min(); e_m = np.exp(-beta*(u-um)); e_p = np.exp(beta*(u-um))
    D_ = 1/beta
    f_ = np.tanh(5*xs)
    lam = 0
    for _ in range(60):
        g = e_m*f_
        tail = np.concatenate([np.cumsum(((g[1:]+g[:-1])/2*dx)[::-1])[::-1], [0]])  # 桁落ちを避けて右から積算
        h = e_p*tail/D_
        F_ = np.concatenate([[0], np.cumsum((h[1:]+h[:-1])/2*dx)])
        lam_new = (e_m*f_*f_).sum()/(e_m*f_*F_).sum()
        f_ = F_/F_.max()
        if abs(lam_new-lam) < 1e-13*lam_new: break
        lam = lam_new
    return lam_new
for bd in (2, 4, 8, 10, 15, 20, 30, 40):
    beta = 4*bd
    kK = np.sqrt(2*1)/(2*np.pi)*np.exp(-bd)
    print(f" beta dU={bd}: lambda1/(2k)={lam_odd(beta)/(2*kK):.4f}  (1-ratio)*betaDU={(1-lam_odd(beta)/(2*kK))*bd:.3f}")

