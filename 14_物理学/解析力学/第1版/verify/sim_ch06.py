"""PH4 第6章の数値実験（乱数は使わない）。

目的
  (i)   2種類の質点の有限の鎖の固有値を行列で求め、本文の「有限の鎖の命題」と比べる。
  (ii)  eta'' + g J eta' - kappa eta = 0 の有界と発散の切り替わり（境目 g^2 = 4 kappa）と、
        摩擦を加えたときの育つ速さを、数値積分で確かめる。3次の復元力がある場合も解く。
  (iii) 負の対照：g = 0、摩擦なしでは、指数 sqrt(kappa) で離れる。

合格の基準と失敗の条件（実行の前に決めた。結果を見た後で変えない）
  (i) m1=2, m2=1, k=1。両端を固定した N=40 と N=41。
      - 固有値 x=omega^2 の全部が、命題の式と 1e-10 以内で一致する。
      - すき間 (2k/m1, 2k/m2) = (1, 2) の内側（境目から 1e-9 より内側）に固有値がない。
        局在した状態は、両端を固定した鎖では現れないと先に計算で分かっているので、
        1個でも内側にあれば不合格とする。
      - 仮定を外した設定：N=40 で、軽い質点を1番に置き、左端のばねを外す（左端は自由）。
        半無限の鎖の計算では x = 1/m1+1/m2 = 1.5 に端へ局在した状態が1つ現れる。
        合格：すき間の内側の固有値がちょうど1個で、1.5 との差が 1e-8 以内、
        かつ固有ベクトルの1周期（2個先）の比の大きさが 0.5 と 1e-6 以内で一致する。
  (ii) kappa=1, eta(0)=(eps,0), eta'(0)=0。時間は 200 まで。相対許容誤差 1e-11。
      - 3次の力なし, eps=0.01：
          g=2.1 は max|eta| <= eps*g/sqrt(g^2-4) （相対 1e-6 の余裕）で、その 0.99 倍以上にも届く。
          g=2.0 は |eta(200)| が eps*sqrt(1+200^2) と相対 1e-6 以内で一致する。
          g=1.9 は t∈[30,60] の log|eta| の傾きが sqrt(4-g^2)/2 と相対 1e-3 以内で一致する。
      - 3次の力 -beta|eta|^2 eta（beta=1）あり, eps=0.001：
          g=2.1 は max|eta| <= 2*eps*g/sqrt(g^2-4)（小さいままである）。
          g=2.0 は max|eta| が 2^(1/4)*sqrt(eps) と相対 2% 以内で一致する。
          g=1.9 は max|eta| が 0.1 より大きく 0.45 より小さい（離れるが、無限には大きくならない）。
      - 摩擦 gamma=0.05, g=2.5, 3次の力なし：t∈[150,300] の log|eta| の傾きが、
          特性方程式の根の実部の最大値と相対 1e-3 以内で一致し、その値は正。
  (iii) g=0, gamma=0, kappa=1：t∈[10,20] の log|eta| の傾きが 1 と相対 1e-6 以内で一致する。
  1つでも外れたら非0で終了する。
"""
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
failed = []


def judge(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + "  " + detail)
    if not ok:
        failed.append(name)


# ---------------- (i) 2種類の質点の鎖 ----------------
m1, m2, k = 2.0, 1.0, 1.0


def chain(masses, left_wall=True):
    n = len(masses)
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] = 2 * k
        if i + 1 < n:
            K[i, i + 1] = K[i + 1, i] = -k
    if not left_wall:
        K[0, 0] = k
    d = 1 / np.sqrt(masses)
    val, vec = np.linalg.eigh(d[:, None] * K * d[None, :])
    return val, d[:, None] * vec


def formula(n, first):
    out = []
    s = 1 / m1 + 1 / m2
    for r in range(1, n // 2 + 1):
        th = r * np.pi / (n + 1)
        root = np.sqrt(s**2 - 4 * np.sin(th) ** 2 / (m1 * m2))
        out += [k * (s - root), k * (s + root)]
    if n % 2 == 1:
        out.append(2 * k / first)
    return np.sort(out)


lo, hi = 2 * k / m1, 2 * k / m2
for N in (40, 41):
    masses = np.array([m1 if i % 2 == 0 else m2 for i in range(N)])
    val, _ = chain(masses)
    err = np.max(np.abs(val - formula(N, masses[0])))
    inside = int(np.sum((val > lo + 1e-9) & (val < hi - 1e-9)))
    judge(f"(i) fixed N={N}", err < 1e-10 and inside == 0, f"maxerr={err:.2e} in_gap={inside}")

masses = np.array([m2 if i % 2 == 0 else m1 for i in range(40)])
val, vec = chain(masses, left_wall=False)
idx = np.where((val > lo + 1e-9) & (val < hi - 1e-9))[0]
if len(idx) == 1:
    v = vec[:, idx[0]]
    diff = abs(val[idx[0]] - (1 / m1 + 1 / m2))
    ratios = [abs(v[i + 2] / v[i]) for i in range(0, 8)]
    ok = diff < 1e-8 and max(abs(r - 0.5) for r in ratios) < 1e-6
    judge("(i) free light end", ok, f"x={val[idx[0]]:.10f} ratio={ratios[0]:.8f}")
else:
    judge("(i) free light end", False, f"in_gap={len(idx)}")


# ---------------- (ii)(iii) 回転による安定化 ----------------
def run(g, eps, T, gamma=0.0, beta=0.0, kappa=1.0):
    def f(t, y):
        x, z, u, v = y
        r2 = x * x + z * z
        # eta'' = -g J eta' + kappa eta - gamma eta' - beta |eta|^2 eta,  J(a,b) = (-b,a)
        au = g * v + kappa * x - gamma * u - beta * r2 * x
        av = -g * u + kappa * z - gamma * v - beta * r2 * z
        return [u, v, au, av]

    t = np.linspace(0, T, int(T * 20) + 1)
    sol = solve_ivp(f, (0, T), [eps, 0, 0, 0], method="DOP853", rtol=1e-11, atol=1e-15, t_eval=t)
    assert sol.success
    return sol.t, np.hypot(sol.y[0], sol.y[1])


def slope(t, r, a, b):
    sel = (t >= a) & (t <= b)
    return np.polyfit(t[sel], np.log(r[sel]), 1)[0]


eps = 0.01
t, r = run(2.1, eps, 200)
bound = eps * 2.1 / np.sqrt(2.1**2 - 4)
judge("(ii) g=2.1 linear", 0.99 * bound <= r.max() <= bound * (1 + 1e-6), f"max={r.max():.6f} bound={bound:.6f}")
t, r = run(2.0, eps, 200)
exact = eps * np.sqrt(1 + 200.0**2)
judge("(ii) g=2.0 linear", abs(r[-1] / exact - 1) < 1e-6, f"r(200)={r[-1]:.6f} exact={exact:.6f}")
t, r = run(1.9, eps, 60)
s, th = slope(t, r, 30, 60), np.sqrt(4 - 1.9**2) / 2
judge("(ii) g=1.9 linear", abs(s / th - 1) < 1e-3, f"slope={s:.6f} theory={th:.6f}")

eps = 0.001
t, r = run(2.1, eps, 200, beta=1.0)
judge("(ii) g=2.1 cubic", r.max() <= 2 * eps * 2.1 / np.sqrt(2.1**2 - 4), f"max={r.max():.6f}")
t, r = run(2.0, eps, 200, beta=1.0)
pred = 2**0.25 * np.sqrt(eps)
judge("(ii) g=2.0 cubic", abs(r.max() / pred - 1) < 0.02, f"max={r.max():.6f} pred={pred:.6f}")
t, r = run(1.9, eps, 200, beta=1.0)
judge("(ii) g=1.9 cubic", 0.1 < r.max() < 0.45, f"max={r.max():.6f}")

gamma, g = 0.05, 2.5
t, r = run(g, 0.01, 300, gamma=gamma)
s = slope(t, r, 150, 300)
th = max(np.roots([1, gamma + 1j * g, -1]).real)
judge("(ii) friction", th > 0 and abs(s / th - 1) < 1e-3, f"slope={s:.7f} root={th:.7f}")

t, r = run(0.0, 0.01, 20)
s = slope(t, r, 10, 20)
judge("(iii) g=0", abs(s - 1) < 1e-6, f"slope={s:.9f}")

if failed:
    sys.exit("failed: " + ", ".join(failed))
print("all passed")
