"""第15章の計算で作る図。figs/ch15_gc.pdf（帯電面の電位とイオンの濃度）と ch15_iv.pdf（膜の電流と電圧）。"""
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.size": 9})

x = np.linspace(0, 4, 400)


def gc(x, p0):
    return 4 * np.arctanh(np.tanh(p0 / 4) * np.exp(-x))


jp = matplotlib.rc_context({"font.family": "Yu Gothic", "pdf.fonttype": 42, "axes.unicode_minus": False})
jp.__enter__()
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.5))
for p0, col in [(1, "C0"), (4, "C3")]:
    a.plot(x, gc(x, p0), color=col, label=rf"$\psi_0={p0}$（非線形）")
    a.plot(x, p0 * np.exp(-x), "--", color=col, label=rf"$\psi_0={p0}$（線形化）")
a.set_xlabel(r"$\kappa x$")
a.set_ylabel(r"$\psi=e\phi/k_BT$")
a.legend(frameon=False, fontsize=7.5)
p = gc(x, 4)
b.semilogy(x, np.exp(-p), color="C0", label="co-ion $n_+/n^\\infty$")
b.semilogy(x, np.exp(p), color="C3", label="対イオン $n_-/n^\\infty$")
b.axhline(1, color="gray", lw=0.6)
b.set_xlabel(r"$\kappa x$")
b.set_ylabel(r"$n/n^\infty$  ($\psi_0=4$)")
b.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(FIGS / "ch15_gc.pdf")
plt.close(fig)
jp.__exit__(None, None, None)

VT = 26.73  # mV (37 C)
ions = [(1, 140, 5, 1.0, "K$^+$"), (1, 12, 145, 0.05, "Na$^+$"), (-1, 10, 110, 0.45, "Cl$^-$")]


def B(u):
    u = np.where(np.abs(u) < 1e-9, 1e-9, u)
    return u / np.expm1(u)


V = np.linspace(-120, 80, 401)
U = V / VT
tot = np.zeros_like(V)
fig, ax = plt.subplots(figsize=(4.4, 2.7))
for z, ni, no, P, name in ions:
    I = z * P * (ni * B(-z * U) - no * B(z * U))  # 電流（外向きが正）、単位 e*P*mmol/L
    tot += I
    ax.plot(V, I, label=name, lw=1)
ax.plot(V, tot, "k", label="total", lw=1.6)
ax.axhline(0, color="gray", lw=0.6)
i = np.argmin(np.abs(tot))
ax.plot([V[i]], [0], "ko")
ax.annotate("zero total current", (V[i], 0), (-95, 230), arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=8)
ax.set_xlabel(r"$V=\phi_{\rm in}-\phi_{\rm out}$ (mV)")
ax.set_ylabel(r"outward current $/eP_{\rm K}$ (mmol/L)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(FIGS / "ch15_iv.pdf")
print("saved", V[i])
