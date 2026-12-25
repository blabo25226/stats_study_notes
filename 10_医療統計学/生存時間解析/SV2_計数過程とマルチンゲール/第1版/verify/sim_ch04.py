"""第4章の数値実験と、信頼帯の棄却点の数値計算。

合否の基準は、実行して結果を見る前に下のとおり決めた。

実験A（タイのある離散時間）: T は成功確率 p=0.2 の幾何分布、C は q=0.1 の幾何分布（独立、値は 1,2,...）、
  delta = 1(T <= C)、n = 50、t = 5、反復 R = 200000、シード 20261401。
  比較（4個）: E X = 0、E X^2 = E<X>、E sigma_A^2 = 厳密値、E sigma_B^2 = 厳密値
  （X = Lambda_hat - Lambda*、sigma_A^2 = sum d/Y^2、sigma_B^2 = sum d(Y-d)/Y^3、厳密値は Y ~ Bin の期待値）。
  合格: |推定 - 厳密値| <= z*SE（z は両側確率 0.005/4 の点）。厳密値が 0 でない3個は SE <= 0.02*厳密値。
実験A2（タイのない連続時間。実験Aと比べる）: T ~ Ex(1)、C ~ Ex(0.5)（独立）、n = 50、t = 1、反復 R = 200000、
  シード 20261404。比較（4個）: E X = 0、E X^2 = int E[J/Y] ds、E sigma_A^2 = 同じ値、
  E sigma_B^2 = int E[J(Y-1)/Y^2] ds（Y(s) ~ Bin(n, exp(-1.5 s))）。合格の基準は実験Aと同じ。
実験B（同時信頼帯の被覆率）: T ~ Ex(1)、C ~ Ex(0.5)、tau = 1.2、反復 R = 10000、シード 20261402。
  帯: (a) HW（棄却点 c(kappa_hat)）、(b) HW（c(1)=1.358）、(c) EP（a=0.1, b=0.7）、(d) t=1 の各時点の区間（z=1.96）。
  n = 400 で合格: (a),(c),(d) の被覆率が [0.925, 0.975]、(b) が 0.940 以上。
  失敗するはずの条件: n = 30。(c) の被覆率が 0.925 を下回ると予想する（外れても記録するだけ）。
不合格が出たら記録し、4倍の反復で新しいシードを先に決めて1回だけやり直す。
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.stats import binom, norm

HERE = Path(__file__).resolve().parent


# ---------- 棄却点（Crank-Nicolson 法） ----------
def _survive(c, t0, t1, drift, diff, p0, nx=401, nt=800):
    """|X|=c を吸収壁にした前進方程式 p_t = -(drift(t) x p)_x + diff/2 p_xx を解き、残る確率を返す。"""
    x = np.linspace(-c, c, nx)
    h = x[1] - x[0]
    xi = x[1:-1]
    p = p0(xi)
    dt = (t1 - t0) / nt
    for k in range(nt):
        a = drift(t0 + (k + 0.5) * dt)
        lower = diff / (2 * h * h) + a * x[:-2] / (2 * h)
        upper = diff / (2 * h * h) - a * x[2:] / (2 * h)
        main = -diff / (h * h) * np.ones_like(xi)
        rhs = p + 0.5 * dt * main * p
        rhs[1:] += 0.5 * dt * lower[1:] * p[:-1]
        rhs[:-1] += 0.5 * dt * upper[:-1] * p[1:]
        ab = np.zeros((3, xi.size))
        ab[0, 1:] = -0.5 * dt * upper[:-1]
        ab[1] = 1 - 0.5 * dt * main
        ab[2, :-1] = -0.5 * dt * lower[1:]
        p = solve_banded((1, 1), ab, rhs)
    return float(p.sum() * h)


def F_hw(c, kappa, **kw):
    """P(sup_{u<=kappa} |B0(u)| <= c)。kappa=1 は級数。"""
    if kappa >= 1:
        k = np.arange(1, 101)
        return float(1 - 2 * np.sum((-1.0) ** (k - 1) * np.exp(-2 * k**2 * c**2)))
    u0 = min(0.002, kappa / 4)
    s2 = u0 * (1 - u0)
    p0 = lambda x: np.exp(-x * x / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    return _survive(c, u0, kappa, lambda u: -1 / (1 - u), 1.0, p0, **kw)


def F_ep(c, a, b, **kw):
    """P(sup_{a<=u<=b} |B0(u)|/sqrt(u(1-u)) <= c)。定常 OU 過程に直して解く。"""
    T = 0.5 * np.log(b * (1 - a) / (a * (1 - b)))
    return _survive(c, 0.0, T, lambda s: -1.0, 2.0, norm.pdf, **kw)


def c_hw(kappa, alpha=0.05):
    return brentq(lambda c: F_hw(c, kappa) - (1 - alpha), 0.3, 2.5, xtol=1e-6)


def c_ep(a, b, alpha=0.05):
    return brentq(lambda c: F_ep(c, a, b) - (1 - alpha), 2.0, 4.5, xtol=1e-6)


# ---------- 実験A ----------
MU = 0.5
P, Q, NA, TA = 0.2, 0.1, 50, 5


def exact_A():
    j = np.arange(1, TA + 1)
    y = ((1 - P) * (1 - Q)) ** (j - 1)
    k = np.arange(1, NA + 1)
    w = binom.pmf(k[None, :], NA, y[:, None])
    e1 = (w / k).sum(1)              # E[J/Y]
    e2 = (w * (k - 1) / k**2).sum(1)  # E[J(Y-1)/Y^2]
    qv = P * (1 - P) * e1.sum()
    return {"EX": 0.0, "EX2": qv, "EsA": P * e1.sum(), "EsB": P * (1 - P) * e2.sum()}


def sim_A(R=200000, seed=20261401):
    rng = np.random.default_rng(seed)
    T = rng.geometric(P, (R, NA))
    C = rng.geometric(Q, (R, NA))
    Tt = np.minimum(T, C)
    D = T <= C
    X = np.zeros(R)
    sA = np.zeros(R)
    sB = np.zeros(R)
    for j in range(1, TA + 1):
        Y = (Tt >= j).sum(1)
        d = ((Tt == j) & D).sum(1)
        J = Y > 0
        Ys = np.where(J, Y, 1)
        X += np.where(J, d / Ys - P, 0.0)
        sA += d / Ys**2
        sB += d * (Ys - d) / Ys**3
    ex = exact_A()
    vals = {"EX": X, "EX2": X**2, "EsA": sA, "EsB": sB}
    return judge(vals, ex, R)


# ---------- 実験A2（タイなし） ----------
NA2, TA2 = 50, 1.0


def exact_A2():
    k = np.arange(1, NA2 + 1)

    def integral(weight):
        return quad(lambda s: float((binom.pmf(k, NA2, np.exp(-1.5 * s)) * weight).sum()), 0, TA2)[0]

    qv = integral(1 / k)
    return {"EX": 0.0, "EX2": qv, "EsA": qv, "EsB": integral((k - 1) / k**2)}


def sim_A2(R=200000, seed=20261404):
    rng = np.random.default_rng(seed)
    T = rng.exponential(1.0, (R, NA2))
    C = rng.exponential(1 / MU, (R, NA2))
    Tt = np.minimum(T, C)
    order = np.argsort(Tt, axis=1)
    Tt = np.take_along_axis(Tt, order, 1)
    D = np.take_along_axis(T <= C, order, 1)
    Y = NA2 - np.arange(NA2)
    ev = D & (Tt <= TA2)
    X = (ev / Y).sum(1) - np.minimum(Tt[:, -1], TA2)  # Lambda* = min(t, 最後の時刻)
    vals = {"EX": X, "EX2": X**2, "EsA": (ev / Y**2).sum(1), "EsB": (ev * (Y - 1) / Y**3).sum(1)}
    return judge(vals, exact_A2(), R)


def judge(vals, ex, R):
    z = norm.ppf(1 - 0.005 / 4 / 2)
    out = {}
    for name, v in vals.items():
        m, se, t = v.mean(), v.std(ddof=1) / np.sqrt(R), ex[name]
        ok = abs(m - t) <= z * se and (t == 0 or se <= 0.02 * t)
        out[name] = {"exact": float(t), "mean": float(m), "se": float(se), "ok": bool(ok)}
    return out


# ---------- 実験B ----------
TAU, EPA, EPB = 1.2, 0.1, 0.7


def one_batch(args):
    n, R, seed, kgrid, cgrid, cep = args
    rng = np.random.default_rng(seed)
    T = rng.exponential(1.0, (R, n))
    C = rng.exponential(1 / MU, (R, n))
    Tt = np.minimum(T, C)
    order = np.argsort(Tt, axis=1)
    Tt = np.take_along_axis(Tt, order, 1)
    D = np.take_along_axis(T <= C, order, 1)
    Y = n - np.arange(n)
    inc = np.where(D & (Tt <= TAU), 1.0 / Y, 0.0)
    L = np.cumsum(inc, 1)          # 跳んだ直後の値
    V = n * np.cumsum(inc**2, 1)   # n * sigma_hat^2
    Lb = L - inc                   # 跳ぶ直前の値
    Vb = V - n * inc**2
    Tc = np.minimum(Tt, TAU)
    # 区間 [前の時刻, この時刻) では L=Lb, V=Vb。Lambda(t)=t は増加なので両端で調べる
    prev = np.concatenate([np.zeros((R, 1)), Tc[:, :-1]], axis=1)
    # 最後の区間 [最後の時刻, tau]
    Tl = Tc[:, -1:]
    left = np.concatenate([prev, Tl], 1)
    right = np.concatenate([Tc, np.full((R, 1), TAU)], 1)
    lev = np.concatenate([Lb, L[:, -1:]], 1)
    var = np.concatenate([Vb, V[:, -1:]], 1)
    nonempty = right > left
    dev = np.sqrt(n) * np.maximum(np.abs(lev - left), np.abs(lev - right))
    S1 = np.where(nonempty, dev / (1 + var), 0).max(1)
    kap = V[:, -1] / (1 + V[:, -1])
    hw_hat = S1 <= np.interp(kap, kgrid, cgrid)
    hw_one = S1 <= 1.3581
    K = var / (1 + var)
    mask = nonempty & (K >= EPA) & (K <= EPB)
    S2 = np.where(mask, dev / np.sqrt(np.where(var > 0, var, 1)), 0).max(1)
    ep = S2 <= cep
    idx = (Tt <= 1.0).sum(1)
    pad = np.zeros((R, 1))
    L1 = np.take_along_axis(np.concatenate([pad, L], 1), idx[:, None], 1)[:, 0]
    V1 = np.take_along_axis(np.concatenate([pad, V], 1), idx[:, None], 1)[:, 0]
    pt = np.sqrt(n) * np.abs(L1 - 1.0) <= 1.959964 * np.sqrt(V1)
    return np.array([hw_hat.sum(), hw_one.sum(), ep.sum(), pt.sum()]), R


def sim_B(R=10000, seed=20261402):
    kgrid = np.linspace(0.3, 0.95, 27)
    with ProcessPoolExecutor(8) as ex:
        cgrid = np.array(list(ex.map(c_hw, kgrid)))
        cep = c_ep(EPA, EPB)
        out = {"c_ep_a.1_b.7": cep}
        for n, ss in zip((400, 30), np.random.SeedSequence(seed).spawn(2)):
            jobs = [(n, R // 10, s, kgrid, cgrid, cep) for s in ss.spawn(10)]
            res = list(ex.map(one_batch, jobs))
            cov = sum(r[0] for r in res) / sum(r[1] for r in res)
            out[str(n)] = {k: float(v) for k, v in zip(("hw_hat", "hw_one", "ep", "point"), cov)}
    c = out["400"]
    out["ok400"] = bool(all(0.925 <= c[k] <= 0.975 for k in ("hw_hat", "ep", "point")) and c["hw_one"] >= 0.94)
    out["se_at_95"] = float(np.sqrt(0.95 * 0.05 / R))
    return out


# ---------- 図 ----------
def figure(cep):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(20261403)
    n = 100
    T = rng.exponential(1.0, n)
    C = rng.exponential(1 / MU, n)
    Tt = np.minimum(T, C)
    o = np.argsort(Tt)
    Tt, D = Tt[o], (T <= C)[o]
    Y = n - np.arange(n)
    keep = D & (Tt <= TAU)
    t = np.concatenate([[0], Tt[keep], [TAU]])
    L = np.concatenate([[0], np.cumsum(1 / Y[keep])])
    v = np.concatenate([[0], np.cumsum(1 / Y[keep] ** 2)])
    L = np.append(L, L[-1])
    v = np.append(v, v[-1])
    V = n * v
    c = c_hw(V[-1] / (1 + V[-1]))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.step(t, L, where="post", color="black", lw=1.4, label=r"$\hat\Lambda$")
    ax.plot([0, TAU], [0, TAU], color="#A12A2A", lw=1.2, label=r"$\Lambda(t)=t$")
    pw = 1.96 * np.sqrt(v)
    hw = c / np.sqrt(n) * (1 + V)
    for half, col, ls, lab in ((pw, "#555555", ":", "pointwise"), (hw, "#1F4E79", "--", "Hall-Wellner")):
        ax.step(t, L - half, where="post", color=col, ls=ls, lw=1, label=lab)
        ax.step(t, L + half, where="post", color=col, ls=ls, lw=1)
    K = V / (1 + V)
    m = (K >= EPA) & (K <= EPB)
    ep = cep * np.sqrt(v)
    ax.step(t[m], (L - ep)[m], where="post", color="#2E6B30", lw=1, label="equal precision")
    ax.step(t[m], (L + ep)[m], where="post", color="#2E6B30", lw=1)
    ax.set_xlabel("t")
    ax.set_xlim(0, TAU)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch04_band.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    import sys, scipy

    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    res = {"A": sim_A(), "A2": sim_A2(), "B": sim_B()}
    figure(res["B"]["c_ep_a.1_b.7"])
    (HERE / "sim_ch04_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    bad = [(g, k) for g in ("A", "A2") for k, v in res[g].items() if not v["ok"]]
    sys.exit(0 if not bad and res["B"]["ok400"] else 1)
