"""第7章の図の座標を計算し、parts/ch07.tex の %<名前> と %</名前> の間に書き込む。

使い方: python fig_ch07.py
座標は本文の式（HH方程式、ケーブル方程式、フィッツヒュー・南雲の模型）の数値解。
照合は check_ch07.py が別の解法で行う。
"""
import pathlib
import re

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

TEX = pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch07.tex"
G = np.array([120.0, 36.0, 0.3])
E = np.array([50.0, -77.0, -54.387])


def f(u):
    u = np.where(np.abs(u) < 1e-9, 1e-9, u)
    return u / -np.expm1(-u)


def rates(V):
    return (f((V + 40) / 10), 4 * np.exp(-(V + 65) / 18),
            0.07 * np.exp(-(V + 65) / 20), 1 / (1 + np.exp(-(V + 35) / 10)),
            0.1 * f((V + 55) / 10), 0.125 * np.exp(-(V + 65) / 80))


def steady(V):
    am, bm, ah, bh, an, bn = rates(V)
    return am / (am + bm), ah / (ah + bh), an / (an + bn)


def ionic(V, m, h, n):
    return G[0] * m**3 * h * (V - E[0]) + G[1] * n**4 * (V - E[1]) + G[2] * (V - E[2])


VREST = brentq(lambda V: ionic(V, *steady(V)), -80, -50)
YREST = np.array([VREST, *steady(VREST)])


def rhs(t, y):
    V, m, h, n = y
    am, bm, ah, bh, an, bn = rates(V)
    return [-ionic(V, m, h, n), am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n]


def spike(dv, t):
    y0 = YREST + np.array([dv, 0, 0, 0])
    return solve_ivp(rhs, (0, t[-1]), y0, t_eval=t, method="LSODA", rtol=1e-9, atol=1e-11, max_step=0.05).y


def wave(dx=0.02, dt=0.005, times=(2.0, 3.0)):
    """18.5 度、r0=238 um、rho=35.4 ohm cm。拡散は陰的、ゲートは指数積分。"""
    phi = 3 ** ((18.5 - 6.3) / 10)
    N = int(round(8.0 / dx)) + 1
    D = 0.0238 / (2 * 35.4 * 1e-6) / 1000  # cm^2/ms
    V = np.full(N, VREST)
    V[: int(round(0.3 / dx))] += 40
    gates = [np.full(N, v) for v in steady(VREST)]
    r = dt * D / dx**2
    ab = np.zeros((3, N))
    out = {}
    for s in range(1, int(round(max(times) / dt)) + 1):
        q = [phi * a for a in rates(V)]
        for k, x in enumerate(gates):
            al, be = q[2 * k], q[2 * k + 1]
            x[:] = al / (al + be) + (x - al / (al + be)) * np.exp(-(al + be) * dt)
        m, h, n = gates
        g = [G[0] * m**3 * h, G[1] * n**4, G[2]]
        diag = 1 + 2 * r + dt * sum(g)
        diag[0] -= r
        diag[-1] -= r
        ab[0, 1:] = -r
        ab[1] = diag
        ab[2, :-1] = -r
        V = solve_banded((1, 1), ab, V + dt * sum(gi * e for gi, e in zip(g, E)))
        for T in times:
            if s == int(round(T / dt)):
                out[T] = V.copy()
    return np.arange(N) * dx, out


FA, FB, FEPS = 0.7, 0.8, 0.08
FV = brentq(lambda v: v - v**3 / 3 - (v + FA) / FB, -3, 3)


def fhn(dv, t):
    rhs_ = lambda s, y: [y[0] - y[0]**3 / 3 - y[1], FEPS * (y[0] + FA - FB * y[1])]
    return solve_ivp(rhs_, (0, t[-1]), [FV + dv, (FV + FA) / FB], t_eval=t, rtol=1e-9, atol=1e-11).y


def plot(x, y, style, legend=None):
    pts = " ".join(f"({a:.3f},{b:.3f})" for a, b in zip(x, y))
    s = f"\\addplot[{style}] coordinates {{{pts}}};"
    return s + (f"\n\\addlegendentry{{{legend}}}" if legend else "")


def blocks():
    t = np.linspace(0, 20, 101)
    curves = {dv: spike(dv, t) for dv in (6, 7, 15)}
    b = {}
    b["spikeV"] = [plot(t, curves[6][0], "thick,bkgray,dashed", r"$\Delta V=6\,\mathrm{mV}$"),
                   plot(t, curves[7][0], "thick,bkred", "$7$"),
                   plot(t, curves[15][0], "thick,bkblue", "$15$")]
    y = curves[15]
    b["gates"] = [plot(t, y[1], "thick,bkblue", "$m$"), plot(t, y[2], "thick,bkred,dashed", "$h$"),
                  plot(t, y[3], "thick,bkgreen,densely dotted", "$n$")]
    x, out = wave()
    step = 5
    b["wave"] = [plot(x[::step], out[2.0][::step], "thick,bkblue", "$t=2\\,\\mathrm{ms}$"),
                 plot(x[::step], out[3.0][::step], "thick,bkred,dashed", "$t=3\\,\\mathrm{ms}$")]
    v = np.linspace(-2.3, 2.2, 61)
    line = np.array([-1.6, 0.5])
    t2 = np.linspace(0, 60, 241)
    y1, y2 = fhn(0.5, t2), fhn(0.6, t2)
    b["fhn"] = [plot(v, v - v**3 / 3, "bkgray,thick", r"$\dot v=0$"),
                plot(line, (line + FA) / FB, "bkgray,dashed,thick", r"$\dot w=0$"),
                plot(y1[0], y1[1], "bkgreen,very thick", "上げ幅$0.5$"),
                plot(y2[0], y2[1], "bkred,thick", "上げ幅$0.6$")]
    u = np.linspace(-90, 40, 53)
    am, bm, ah, bh, an, bn = rates(u)
    styles = ("thick,bkblue", "thick,bkred,dashed", "thick,bkgreen,densely dotted")
    pairs = ((am, bm), (ah, bh), (an, bn))
    b["xinf"] = [plot(u, a / (a + c), s, f"${x}$") for (a, c), s, x in zip(pairs, styles, "mhn")]
    b["taux"] = [plot(u, 1 / (a + c), s) for (a, c), s in zip(pairs, styles)]
    return {k: "\n".join(v) for k, v in b.items()}


def main():
    text = TEX.read_text(encoding="utf-8")
    for name, body in blocks().items():
        pat = re.compile(rf"(%<{name}>\n).*?(%</{name}>)", re.S)
        text, n = pat.subn(lambda m: m.group(1) + body + "\n" + m.group(2), text)
        assert n == 1, name
    TEX.write_text(text, encoding="utf-8")
    print("wrote figure coordinates")


if __name__ == "__main__":
    main()
