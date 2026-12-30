"""第15章の数値実験F6：1次元の非線形ポアソン・ボルツマン方程式をニュートン法で解く（乱数は使わない）。

無次元の形（長さは lambda_D、電位は k_BT/e が単位、1:1の電解質）:
    psi'' = sinh(psi)  (0<x<L),  psi(L)=0,  L=20
比べる理論値（本文の定理）:
    グイ・チャップマン解 tanh(psi/4) = tanh(psi0/4) exp(-x)
    グラハムの式  -psi'(0) = 2 sinh(psi0/2)

以下は結果を見る前に決めた。
(S1) ディリクレ条件 psi(0)=psi0, psi0 in {0.5,1,2,4,8}。格子幅 h in {0.01,0.005,0.0025}。
     合格: 最大誤差から推定した収束次数が 2±0.2、かつ h=0.0025 の最大誤差が 1e-3 未満。
(S2) h=0.0025 の解の境界の傾き（2次の片側差分）とグラハムの式の相対差が 1e-2 未満。
(S3) ノイマン条件 -psi'(0)=s, s in {1,5,20,100,800}, h=0.001。収束は max|修正量|<1e-9。
     A: 線形化の解 s exp(-x) を初期値にした減速なしのニュートン法（50回まで）。
     B: 0 を初期値にし、各点の修正量を [-2,2] に切り詰めるニュートン法（200回まで）。
     予想: A は s>=100 で失敗する（回数の上限か桁あふれ）。
     合格: B がすべての s で収束し、境界の値が 2 asinh(s/2) と相対差 1e-2 未満。
失敗条件の再現は (S3) の A。不合格なら非0で終了する。
"""
import sys
import numpy as np
import scipy
from scipy.linalg import solve_banded

L = 20.0
ok = True


def check(name, cond):
    global ok
    print(("合格 " if cond else "不合格 ") + name)
    ok = ok and bool(cond)


def gc(x, psi0):
    return 4 * np.arctanh(np.tanh(psi0 / 4) * np.exp(-x))


def newton(psi, h, psi0=None, s=None, cap=None, maxit=50, tol=1e-9):
    """内部の点と（ノイマンなら）x=0 の点を未知数にする。psi は全格子の値。"""
    n = len(psi) - 1
    first = 1 if s is None else 0
    for it in range(1, maxit + 1):
        u = psi[first:n]
        m = len(u)
        with np.errstate(over="ignore", invalid="ignore"):
            sh, ch = np.sinh(u), np.cosh(u)
        res = np.empty(m)
        if s is None:
            res[:] = (psi[0:n - 1] - 2 * psi[1:n] + psi[2:n + 1]) / h**2 - sh
        else:
            res[0] = (2 * psi[1] - 2 * psi[0] + 2 * h * s) / h**2 - sh[0]
            res[1:] = (psi[0:n - 1] - 2 * psi[1:n] + psi[2:n + 1]) / h**2 - sh[1:]
        if not (np.all(np.isfinite(res)) and np.all(np.isfinite(ch))):
            return psi, it, "overflow"
        ab = np.zeros((3, m))
        ab[0, 1:] = 1 / h**2
        ab[1, :] = -2 / h**2 - ch
        ab[2, :-1] = 1 / h**2
        if s is not None:
            ab[0, 1] = 2 / h**2
        d = solve_banded((1, 1), ab, -res)
        if cap is not None:
            d = np.clip(d, -cap, cap)
        psi = psi.copy()
        psi[first:n] += d
        if np.max(np.abs(d)) < tol:
            return psi, it, "ok"
    return psi, maxit, "maxit"


def grid(h):
    n = int(round(L / h))
    return np.linspace(0, L, n + 1)


print("numpy", np.__version__, "scipy", scipy.__version__)

print("--- S1, S2")
for psi0 in [0.5, 1, 2, 4, 8]:
    errs = []
    for h in [0.01, 0.005, 0.0025]:
        x = grid(h)
        init = psi0 * np.exp(-x)
        init[-1] = 0.0
        sol, it, st = newton(init, h, psi0=psi0)
        assert st == "ok"
        errs.append(np.max(np.abs(sol - gc(x, psi0))))
    order = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    slope = -(-3 * sol[0] + 4 * sol[1] - sol[2]) / (2 * h)
    gr = 2 * np.sinh(psi0 / 2)
    print(f"psi0={psi0}: err={errs[0]:.2e},{errs[1]:.2e},{errs[2]:.2e} order={order[0]:.3f},{order[1]:.3f} "
          f"it={it} slope={slope:.6g} grahame={gr:.6g}")
    check(f"S1 psi0={psi0}", all(abs(o - 2) < 0.2 for o in order) and errs[2] < 1e-3)
    check(f"S2 psi0={psi0}", abs(slope / gr - 1) < 1e-2)

print("--- 線形化との比較（解析解どうし）")
x = grid(0.001)
for psi0 in [0.5, 1, 2, 4, 8]:
    lin = psi0 * np.exp(-x)
    ex = gc(x, psi0)
    q = (psi0 / 2) / np.sinh(psi0 / 2)
    i1 = 1000
    print(f"psi0={psi0}: max|lin-gc|/psi0={np.max(np.abs(lin-ex))/psi0:.4f} "
          f"x=1: lin/gc-1={lin[i1]/ex[i1]-1:.4f} charge_lin/true={q:.4f}")

print("--- S3")
h = 0.001
x = grid(h)
for s in [1, 5, 20, 100, 800]:
    exact0 = 2 * np.arcsinh(s / 2)
    a0 = s * np.exp(-x)
    a0[-1] = 0.0
    solA, itA, stA = newton(a0, h, s=s, maxit=50)
    solB, itB, stB = newton(np.zeros_like(x), h, s=s, cap=2.0, maxit=200)
    print(f"s={s}: exact psi(0)={exact0:.4f} | A: {stA} it={itA} psi0={solA[0]:.4g} | "
          f"B: {stB} it={itB} psi0={solB[0]:.4f} rel={solB[0]/exact0-1:.2e}")
    check(f"S3 B s={s}", stB == "ok" and abs(solB[0] / exact0 - 1) < 1e-2)
    if s >= 100:
        print(f"   予想（Aの失敗） s={s}: {'当たった' if stA != 'ok' else '外れた'}")

print("--- 追加（S3の結果を見た後に足した確認。合否には使わない）: s=800 の誤差と格子幅")
for hh in [0.001, 0.0005, 0.00025]:
    x = grid(hh)
    solB, itB, stB = newton(np.zeros_like(x), hh, s=800, cap=2.0, maxit=200)
    print(f"h={hh}: {stB} rel={solB[0]/(2*np.arcsinh(400))-1:.2e}")

sys.exit(0 if ok else 1)
