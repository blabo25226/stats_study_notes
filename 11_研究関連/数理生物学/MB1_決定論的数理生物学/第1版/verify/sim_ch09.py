"""MB1 第9章の数値実験（決定論の計算。乱数は使わないのでシードはない）。

モデル: v' = v - v^3/3 - w + I, w' = eps (v + a - b w)。積分は刻み一定の4次のルンゲ・クッタ法。
合否の基準（実行の前に固定し、後で変えない）:
  (A) 周期 P(eps)（a=b=I=0、eps = 0.1, 0.05, 0.02, 0.01, 0.005、刻み 0.01）
    A1 eps*P - (3-2 log 2) が正で、eps を小さくするほど小さい。
    A2 eps = 0.01, 0.005 で |P - (3-2 log 2)/eps - 3*alpha*eps^(-1/3)| / P <= 0.01（alpha = -(Ai の第1零点)）。
    A3 刻みを半分にしたときの P の相対変化 <= 1e-4。
  (B) 山の高さ M(s) = max v（a=0.7, b=0.8, I=0、静止点から v を s だけ上げる。eps = 0.08, 0.06, 0.04、
      t は 0 から 4/eps まで、刻み 0.01）。Delta = s(M=1.5) - s(M=0)。
    B1 s の格子（0 から 1、401点）の上で M(s) が単調非減少（差の下限 -1e-9）。
    B2 Delta が eps とともに狭くなり、Delta(0.04) <= Delta(0.08)/10。
    B3 刻みを半分にしたときの Delta の相対変化 <= 0.01。
  (C) カナール（b=0, I=0, eps=0.05、t は 0 から 3000、刻み 0.02、後半 1000 の間の振幅 A = max v - min v）。
      a(A) は振幅が A になる a。
    C1 a(1.0) - a(3.0) <= 1e-3。
    C2 |a(2.0) - (1 - eps/8 - 3 eps^2/32)| <= 1e-3。
    C3 刻みを半分にしたときの a(2.0) の変化 <= 1e-5。
失敗条件: 基準を1つでも外れたら FAIL と表示し、非0で終わる。
図 figs/ch09_sim.pdf と figs/ch09_intro.pdf を作る（intro の図は基準を置かない例示）。
計算の核は numba でコンパイルする。
"""
import pathlib
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import ai_zeros

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t_start = time.time()
ALPHA = -ai_zeros(1)[0][0]
results = []


def judge(name, cond, detail):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + "  " + detail)


@njit(cache=False)
def step(v, w, h, eps, a, b, I):
    k1, l1 = v - v * v * v / 3 - w + I, eps * (v + a - b * w)
    v2, w2 = v + h / 2 * k1, w + h / 2 * l1
    k2, l2 = v2 - v2 * v2 * v2 / 3 - w2 + I, eps * (v2 + a - b * w2)
    v3, w3 = v + h / 2 * k2, w + h / 2 * l2
    k3, l3 = v3 - v3 * v3 * v3 / 3 - w3 + I, eps * (v3 + a - b * w3)
    v4, w4 = v + h * k3, w + h * l3
    k4, l4 = v4 - v4 * v4 * v4 / 3 - w4 + I, eps * (v4 + a - b * w4)
    return v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), w + h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)


@njit
def max_from(v0, w0, n, h, eps, a, b):
    out = np.empty_like(v0)
    for j in range(v0.size):
        v, w = v0[j], w0
        m = v
        for _ in range(n):
            v, w = step(v, w, h, eps, a, b, 0.0)
            if v > m:
                m = v
        out[j] = m
    return out


@njit
def amp_loop(av, n, n0, h, eps):
    out = np.empty_like(av)
    for j in range(av.size):
        a = av[j]
        v, w = -a + 1.5, -a + a ** 3 / 3
        hi, lo = -10.0, 10.0
        for i in range(n):
            v, w = step(v, w, h, eps, a, 0.0, 0.0)
            if i >= n0:
                if v > hi:
                    hi = v
                if v < lo:
                    lo = v
        out[j] = hi - lo
    return out


@njit
def period(eps, h):
    v, w, t = 2.0, 0.0, 0.0
    ups = np.zeros(4)
    k = 0
    while k < 4:
        v1, w1 = step(v, w, h, eps, 0.0, 0.0, 0.0)
        if v < 0 <= v1:
            ups[k] = t + h * (-v) / (v1 - v)
            k += 1
        v, w, t = v1, w1, t + h
    return ups[3] - ups[2]


# ---------- (A) 周期 ----------
eps_list = [0.1, 0.05, 0.02, 0.01, 0.005]
T0c = 3 - 2 * np.log(2)
P = [period(e, 0.01) for e in eps_list]
P2 = [period(e, 0.005) for e in eps_list]
gap = [e * p - T0c for e, p in zip(eps_list, P)]
for e, p, g in zip(eps_list, P, gap):
    two = T0c / e + 3 * ALPHA * e ** (-1 / 3)
    print(f"  eps={e}: P={p:.3f} eps*P={e*p:.4f} two-term={two:.3f} rel={(p-two)/p:+.4f}")
judge("A1", all(g > 0 for g in gap) and all(np.diff(gap) < 0), "gap=" + " ".join(f"{g:.4f}" for g in gap))
rel = [abs(P[i] - T0c / eps_list[i] - 3 * ALPHA * eps_list[i] ** (-1 / 3)) / P[i] for i in (3, 4)]
judge("A2", max(rel) <= 0.01, f"rel={rel[0]:.2e},{rel[1]:.2e}")
ch = max(abs(p - q) / p for p, q in zip(P, P2))
judge("A3", ch <= 1e-4, f"max rel change={ch:.1e}")

# ---------- (B) 山の高さ ----------
a, b = 0.7, 0.8
vs = brentq(lambda v: v + a - b * (v - v ** 3 / 3), -2, -1, xtol=1e-15)
ws = vs - vs ** 3 / 3
vm = (-vs - np.sqrt(12 - 3 * vs ** 2)) / 2
print(f"  v*={vs:.4f} w*={ws:.4f} v_m={vm:.4f} s0={vm-vs:.4f}")


def peak(s, eps, h):
    v0 = vs + np.atleast_1d(np.asarray(s, float))
    return max_from(v0, ws, int(round(4 / eps / h)), h, eps, a, b)


def solve_s(level, eps, h):
    lo, hi = 0.0, 1.0
    for _ in range(8):
        g = np.linspace(lo, hi, 65)
        m = peak(g, eps, h)
        k = int(np.argmax(m >= level))
        assert k > 0, "level not bracketed"
        lo, hi = g[k - 1], g[k]
        if hi - lo < 1e-14:
            break
    return (lo + hi) / 2


sgrid = np.linspace(0, 1, 401)
delta, delta2, curves, mono = [], [], [], []
for e in (0.08, 0.06, 0.04):
    m = peak(sgrid, e, 0.01)
    curves.append((e, m))
    mono.append(np.min(np.diff(m)))
    s_a, s_b = solve_s(0.0, e, 0.01), solve_s(1.5, e, 0.01)
    delta.append(s_b - s_a)
    delta2.append(solve_s(1.5, e, 0.005) - solve_s(0.0, e, 0.005))
    print(f"  eps={e}: s(0)={s_a:.10f} s(1.5)={s_b:.10f} Delta={delta[-1]:.3e} half-step {delta2[-1]:.3e}")
judge("B1", min(mono) >= -1e-9, f"min diff={min(mono):.1e}")
judge("B2", delta[0] > delta[1] > delta[2] and delta[2] <= delta[0] / 10,
      "Delta=" + " ".join(f"{d:.2e}" for d in delta))
ch = max(abs(d - d2) / abs(d) for d, d2 in zip(delta, delta2))
judge("B3", ch <= 0.01, f"max rel change={ch:.1e}")


# ---------- (C) カナール ----------
def amplitude(avals, eps, h):
    return amp_loop(np.asarray(avals, float), int(round(3000 / h)), int(round(2000 / h)), h, eps)


def solve_a(levels, eps, h, lo, hi, rounds=4, n=17):
    """振幅は a の減少関数。各水準を同時に挟み撃ちする。"""
    lo = np.full(len(levels), lo)
    hi = np.full(len(levels), hi)
    for _ in range(rounds):
        grid = np.array([np.linspace(l, u, n) for l, u in zip(lo, hi)])
        A = amplitude(grid.ravel(), eps, h).reshape(grid.shape)
        for j, lev in enumerate(levels):
            k = int(np.argmax(A[j] < lev))
            assert k > 0, "amplitude not bracketed"
            lo[j], hi[j] = grid[j, k - 1], grid[j, k]
    return (lo + hi) / 2


eps = 0.05
a_grid = np.concatenate([np.linspace(0.985, 0.9925, 6), np.linspace(0.993, 0.9945, 31), np.linspace(0.995, 1.001, 13)])
A_grid = amplitude(a_grid, eps, 0.02)
a1, a2, a3 = solve_a([1.0, 2.0, 3.0], eps, 0.02, 0.985, 0.999, rounds=5)
a2h = solve_a([2.0], eps, 0.01, a2 - 2e-4, a2 + 2e-4, rounds=3)[0]
ac = 1 - eps / 8 - 3 * eps ** 2 / 32
print(f"  a(1)={a1:.8f} a(2)={a2:.8f} a(3)={a3:.8f} series={ac:.8f}")
judge("C1", a1 - a3 <= 1e-3, f"a(1)-a(3)={a1-a3:.2e}")
judge("C2", abs(a2 - ac) <= 1e-3, f"diff={a2-ac:+.2e}")
judge("C3", abs(a2 - a2h) <= 1e-5, f"change={a2-a2h:+.1e}")

# ---------- 図 ----------
def path(s0, n=10000, h=0.01, eps=0.08):
    v, w = vs + s0, ws
    V, W = [v], [w]
    for _ in range(n):
        v, w = step(v, w, h, eps, a, b, 0.0)
        V.append(v)
        W.append(w)
    return np.array(V), np.array(W)


fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2))
for s0, col in ((0.5, "C2"), (0.6, "C3")):
    V, W = path(s0)
    ax[0].plot(np.arange(V.size) * 0.01, V, color=col, label=f"$s={s0}$")
    ax[1].plot(V, W, color=col)
x = np.linspace(-2.3, 2.3, 300)
ax[1].plot(x, x - x ** 3 / 3, color="gray", lw=0.8)
ax[1].plot(x, (x + a) / b, color="gray", lw=0.8, ls="--")
ax[1].plot([vs], [ws], "ko", ms=4)
ax[1].set_ylim(-1.1, 1.5)
ax[0].set_xlabel("$t$")
ax[0].set_ylabel("$v$")
ax[0].legend(fontsize=8)
ax[1].set_xlabel("$v$")
ax[1].set_ylabel("$w$")
fig.tight_layout()
fig.savefig(pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch09_intro.pdf")

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
for (e, m), st in zip(curves, ["-", "--", ":"]):
    ax[0].plot(sgrid, m, st, label=rf"$\varepsilon={e}$")
ax[0].axvline(vm - vs, color="gray", lw=0.6)
ax[0].set_xlabel(r"stimulus $s$")
ax[0].set_ylabel(r"peak $M(s)$")
ax[0].legend(fontsize=8)
x = np.array(eps_list)
ax[1].plot(x ** (2 / 3), x * np.array(P), "o", label=r"$\varepsilon P$ (RK4)")
xx = np.linspace(0, 0.1 ** (2 / 3), 50)
ax[1].plot(xx, T0c + 3 * ALPHA * xx, "-", label="two terms")
ax[1].axhline(T0c, color="gray", lw=0.6)
ax[1].set_xlabel(r"$\varepsilon^{2/3}$")
ax[1].set_ylabel(r"$\varepsilon P$")
ax[1].legend(fontsize=8)
ax[2].plot(a_grid, A_grid, ".-")
ax[2].axvline(ac, color="gray", lw=0.6)
ax[2].set_xlabel(r"$a$")
ax[2].set_ylabel(r"amplitude $A$")
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch09_sim.pdf"
fig.savefig(out)
print(f"elapsed {time.time()-t_start:.0f}s; {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
