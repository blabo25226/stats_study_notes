"""図 figs/ch02_swap.pdf を作る（第2章、c と delta の入れ替え）。乱数は使わない。"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_swap.pdf"


def rhs(t, s, beta, delta, c):
    P, Q, V = s
    return [-beta * P * V, beta * P * V - delta * Q, Q - c * V]


def solve(beta, delta, c, P0, Q0, V0, t):
    sol = solve_ivp(rhs, (t[0], t[-1]), [P0, Q0, V0], t_eval=t,
                    args=(beta, delta, c), rtol=1e-11, atol=1e-13)
    assert sol.success
    return sol.y


t = np.linspace(0, 8, 400)
a = solve(0.5, 3.0, 1.0, 4.0, 1.0, 1.0, t)  # beta, delta, c
b = solve(0.5, 1.0, 3.0, 4.0, 3.0, 1.0, t)
assert np.max(np.abs(a[2] - b[2])) < 1e-7

plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
ax[0].plot(t, a[2], color="#1F4E79", lw=2.5, label=r"$(\delta,c,Q_0)=(3,1,1)$")
ax[0].plot(t, b[2], color="#B35C00", ls="--", lw=1.5, label=r"$(\delta,c,Q_0)=(1,3,3)$")
ax[0].set_xlabel("t")
ax[0].set_ylabel("V")
ax[0].legend(fontsize=8)
ax[1].plot(t, a[1], color="#1F4E79", lw=2.5)
ax[1].plot(t, b[1], color="#B35C00", ls="--", lw=1.5)
ax[1].set_xlabel("t")
ax[1].set_ylabel("Q = pI")
fig.tight_layout()
FIG.parent.mkdir(exist_ok=True)
fig.savefig(FIG)
print("wrote", FIG.name)
