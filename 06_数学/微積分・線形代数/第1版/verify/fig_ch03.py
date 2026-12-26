"""第3章の図と数値表を作る。乱数は使わない（決定論的な反復）。

縮小写像: f(x,y)=(x+y^2/2, y+x^2/4), w=(0.08,0.04), K=閉球 radius 0.2, q=0.2, x_0=0, x_{n+1}=x_n+w-f(x_n).
ニュートン法: x_{n+1}=x_n - Df(x_n)^{-1}(f(x_n)-w).
合格の基準（実行前に決めた）:
  (1) 縮小写像の各 n で |x_{n+1}-x*|/|x_n-x*| <= q。
  (2) 縮小写像の各 n で |x_n-x*| <= q^n/(1-q)|x_1-x_0|（(K3) の誤差評価）。
  (3) 基準 (1), (2) が不合格なら非0で終わる。
"""
import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT.mkdir(exist_ok=True)

def f(p):
    x, y = p
    return np.array([x + y*y/2, y + x*x/4])

def Df(p):
    x, y = p
    return np.array([[1.0, y], [x/2, 1.0]])

w = np.array([0.08, 0.04]); q = 0.2; r = 0.2
# 参照解: ニュートン法を60回
xs = np.zeros(2)
for _ in range(60):
    xs = xs - np.linalg.solve(Df(xs), f(xs) - w)
assert np.linalg.norm(f(xs) - w) < 1e-14
# 縮小写像の反復
xc = np.zeros(2); ec = [np.linalg.norm(xc - xs)]
x1 = xc + w - f(xc)
for n in range(8):
    xc = xc + w - f(xc); ec.append(np.linalg.norm(xc - xs))
# ニュートン法
xn = np.zeros(2); en = [np.linalg.norm(xn - xs)]
for n in range(5):
    xn = xn - np.linalg.solve(Df(xn), f(xn) - w); en.append(np.linalg.norm(xn - xs))
ec = np.array(ec); en = np.array(en)
x1norm = np.linalg.norm(x1)
ok = True
for n in range(1, len(ec)):
    if ec[n-1] > 1e-13 and ec[n] / ec[n-1] > q + 1e-12:
        ok = False; print("criterion 1 fails at n", n)
    if ec[n] > q**n/(1-q)*x1norm + 1e-13:
        ok = False; print("criterion 2 fails at n", n)
print("x* =", xs, " |w| =", np.linalg.norm(w), " |x1| =", x1norm)
print("n  contraction_err  ratio  newton_err")
for n in range(len(ec)):
    ratio = ec[n]/ec[n-1] if n > 0 and ec[n-1] > 0 else float('nan')
    ne = en[n] if n < len(en) else float('nan')
    print(f"{n}  {ec[n]:.3e}  {ratio:.3f}  {ne:.3e}")

fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.semilogy(range(len(ec)), ec, "o-", color="black", label="contraction")
ax.semilogy(range(len(en)), np.maximum(en, 1e-17), "s--", color="crimson", label="Newton")
ax.set_xlabel("iteration $n$"); ax.set_ylabel("error $|x_n-x^*|$")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "ch03_contraction.pdf")
print("wrote", OUT / "ch03_contraction.pdf")

# 不連続な導関数の図
xx = np.linspace(-0.1, 0.1, 40001)
xx = xx[xx != 0]
fx = xx/2 + xx**2*np.sin(1/xx)
dfx = 0.5 + 2*xx*np.sin(1/xx) - np.cos(1/xx)
fig, axs = plt.subplots(2, 1, figsize=(5.2, 5.0), sharex=True)
axs[0].plot(xx, fx, color="black", lw=0.6); axs[0].set_ylabel("$f(x)$")
axs[1].plot(xx, dfx, color="crimson", lw=0.4); axs[1].set_ylabel("$f'(x)$")
axs[1].set_xlabel("$x$"); axs[1].axhline(0, color="gray", lw=0.6)
for a in axs: a.grid(alpha=0.3)
axs[1].xaxis.set_major_locator(plt.MaxNLocator(5))
fig.tight_layout(); fig.savefig(OUT / "ch03_nondiff.pdf")
print("wrote", OUT / "ch03_nondiff.pdf")
print("criteria ok:", ok)
sys.exit(0 if ok else 1)
