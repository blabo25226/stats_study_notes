"""第8章の数値実験と図。

対象はシュレーグル型の系（説明用の値 kappa = (8, 14, 7, 1)、固定点 1, 2, 4）。
    0 <-> A : 傾向関数 Om*k1,  k2*x
    2A <-> 3A : k3*x(x-1)/Om,  k4*x(x-1)(x-2)/Om^2

合否の基準（実行前に固定した。結果を見て変えない）
  S1 中心極限定理の分散。Om=2000、X(0)=2000（濃度1の固定点）、T=0.5、反復 R=4000、シード 801。
     xi = sqrt(Om)*(X(T)/Om - 1) の標本分散 s2 と V(T)=5*(1-exp(-3)) について
     |s2 - V| <= 3*SE + 0.02*V。SE = V*sqrt(2/(R-1))。0.02*V は有限の Om の偏りの許容分。
  S2 CME の直接法。Om=10、X(0)=10、反復 R=400、助走 20、測定 200（時間）、シード 802。
     n < 2*Om にいる時間の割合の反復平均と、厳密な定常分布の値の差が 3*SE 以下。
  S3 化学ランジュバン方程式（0 で反射、オイラー・丸山、dt=0.001）。Om=10、反復 R=400、
     助走 20、測定 200、シード 803。n < 2*Om にいる時間の割合と、流れ0の密度の積分値の差が
     3*SE + 0.01 以下（0.01 は時間の刻みの偏りの許容分）。
  S4 同じ単位ポアソン過程を使った道（図）。Om=10,100,1000、z(0)=2.5、T=1.5、シード 804。
     合否は付けない（最大の差を表示するだけ）。
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
K1, K2, K3, K4 = 8.0, 14.0, 7.0, 1.0


def lam(n, om):
    return om * K1 + K3 * n * (n - 1) / om


def mu(n, om):
    return K2 * n + K4 * n * (n - 1) * (n - 2) / om ** 2


def exact_pi(om, nmax=None):
    if nmax is None:
        nmax = int(12 * om) + 60
    n = np.arange(nmax + 1, dtype=float)
    lp = np.concatenate([[0.0], np.cumsum(np.log(lam(n[:-1], om)) - np.log(mu(n[1:], om)))])
    p = np.exp(lp - lp.max())
    return n, p / p.sum()


def cle_density(om, xmax=None, h=0.002):
    """0 で反射させた化学ランジュバン方程式の定常密度（流れ0の解）。"""
    if xmax is None:
        xmax = 12 * om + 60
    x = np.arange(0.0, xmax + h, h)
    a = lam(x, om) - mu(x, om)
    b = lam(x, om) + mu(x, om)
    g = 2 * a / b
    integ = np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) / 2 * h)])
    lp = integ - np.log(b)
    p = np.exp(lp - lp.max())
    p /= np.sum((p[1:] + p[:-1]) / 2) * h
    return x, p


def s1():
    om, T, R = 2000.0, 0.5, 4000
    rng = np.random.default_rng(801)
    x = np.full(R, om)
    t = np.zeros(R)
    idx = np.arange(R)
    out = np.empty(R)
    while idx.size:
        up = lam(x, om)
        tot = up + mu(x, om)
        t = t + rng.exponential(1.0, idx.size) / tot
        done = t > T
        if done.any():
            out[idx[done]] = x[done]
            keep = ~done
            x, t, idx, up, tot = x[keep], t[keep], idx[keep], up[keep], tot[keep]
        x = x + np.where(rng.random(idx.size) * tot < up, 1.0, -1.0)
    xi = np.sqrt(om) * (out / om - 1.0)
    s2 = xi.var(ddof=1)
    V = 5 * (1 - np.exp(-3.0))
    se = V * np.sqrt(2 / (R - 1))
    ok = abs(s2 - V) <= 3 * se + 0.02 * V
    return "S1", ok, f"var={s2:.4f} V={V:.4f} SE={se:.4f} mean={xi.mean():.4f}"


def s2():
    om, R, burn, meas = 10.0, 400, 20.0, 200.0
    rng = np.random.default_rng(802)
    x = np.full(R, om)
    t = np.zeros(R)
    low = np.zeros(R)
    end = burn + meas
    while (t < end).any():
        up = lam(x, om)
        tot = up + mu(x, om)
        dt = rng.exponential(1.0, R) / tot
        a = np.clip(t, burn, end)
        b = np.clip(t + dt, burn, end)
        low += (b - a) * (x < 2 * om)
        t += dt
        x += np.where(rng.random(R) * tot < up, 1.0, -1.0)
    frac = low / meas
    n, p = exact_pi(om)
    exact = p[n < 2 * om].sum()
    se = frac.std(ddof=1) / np.sqrt(R)
    ok = abs(frac.mean() - exact) <= 3 * se
    return "S2", ok, f"sim={frac.mean():.4f} exact={exact:.4f} SE={se:.4f}"


def s3():
    om, R, burn, meas, dt = 10.0, 400, 20.0, 200.0, 0.001
    rng = np.random.default_rng(803)
    x = np.full(R, om)
    low = np.zeros(R)
    nburn, nmeas = int(round(burn / dt)), int(round(meas / dt))
    for i in range(nburn + nmeas):
        u, d = lam(x, om), mu(x, om)
        x = np.abs(x + (u - d) * dt + np.sqrt(np.maximum(u + d, 0) * dt) * rng.standard_normal(R))
        if i >= nburn:
            low += x < 2 * om
    frac = low / nmeas
    xx, p = cle_density(om)
    m = xx <= 2 * om
    ref = np.sum((p[m][1:] + p[m][:-1]) / 2) * (xx[1] - xx[0])
    se = frac.std(ddof=1) / np.sqrt(R)
    ok = abs(frac.mean() - ref) <= 3 * se + 0.01
    return "S3", ok, f"sim={frac.mean():.4f} density={ref:.4f} SE={se:.4f}"


class Unit:
    """単位ポアソン過程の到着時刻。同じ番号の反応は、どの Om でも同じ列を使う。"""

    def __init__(self, seed, size=400000):
        rng = np.random.default_rng(seed)
        self.T = np.cumsum(rng.exponential(1.0, size))


def path(om, z0, T, units):
    """next reaction 法の形で、時間変更の表示を直接実装する。"""
    x = round(om * z0)
    t = 0.0
    clock = [0.0] * 4
    k = [0] * 4
    ts, zs = [0.0], [x / om]
    while True:
        a = (om * K1, K2 * x, K3 * x * (x - 1) / om, K4 * x * (x - 1) * (x - 2) / om ** 2)
        wait = [(units[j].T[k[j]] - clock[j]) / a[j] if a[j] > 0 else np.inf for j in range(4)]
        j = int(np.argmin(wait))
        d = wait[j]
        if t + d > T:
            break
        t += d
        for i in range(4):
            clock[i] += a[i] * d
        k[j] += 1
        x += (1, -1, 1, -1)[j]
        ts.append(t)
        zs.append(x / om)
    ts.append(T)
    zs.append(x / om)
    return np.array(ts), np.array(zs)


def ode(z0, T, h=1e-4):
    n = int(round(T / h))
    t = np.linspace(0, T, n + 1)
    z = np.empty(n + 1)
    z[0] = z0
    F = lambda y: K1 - K2 * y + K3 * y * y - K4 * y ** 3
    for i in range(n):
        y = z[i]
        a = F(y)
        b = F(y + h * a / 2)
        c = F(y + h * b / 2)
        d = F(y + h * c)
        z[i + 1] = y + h * (a + 2 * b + 2 * c + d) / 6
    return t, z


def s4():
    z0, T = 2.5, 1.5
    units = [Unit([804, j]) for j in range(4)]
    tt, phi = ode(z0, T)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    msg = []
    for ax, om in zip(axes, (10, 100, 1000)):
        ts, zs = path(om, z0, T, units)
        # 階段の道と解の差の最大値（跳びの前後の両方を調べる）
        ph = np.interp(ts, tt, phi)
        sup = np.max(np.abs(zs - ph))
        sup = max(sup, np.max(np.abs(zs[:-1] - ph[1:])))
        msg.append(f"Om={om}: sup={sup:.3f}")
        ax.step(ts, zs, where="post", lw=0.7, color="#1F4E79")
        ax.plot(tt, phi, color="#A12A2A", lw=1.2, ls="--")
        ax.set_title(rf"$\Omega={om}$", fontsize=9)
        ax.set_xlabel(r"$t$", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r"$X^\Omega(t)/\Omega$", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_lln.pdf")
    plt.close(fig)
    return "S4", True, "  ".join(msg)


def figure_stationary():
    plt.rcParams["font.family"] = "Yu Gothic"
    om = 40.0
    n, p = exact_pi(om)
    x, q = cle_density(om, h=0.005)

    def gauss(y, m, v):
        return np.exp(-(y - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)

    y = np.linspace(0, 280, 1200)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, logy in zip(axes, (False, True)):
        ax.plot(n, p, color="black", lw=1.6, label="CME（厳密）")
        ax.plot(x, q, color="#A12A2A", lw=1.2, ls="--", label="CLE（0で反射）")
        ax.plot(y, gauss(y, 1 * om, 5 * om), color="#1F4E79", lw=1.0, ls=":", label="LNA（z=1の近く）")
        ax.plot(y, gauss(y, 4 * om, 20 * om), color="#2E6B30", lw=1.0, ls="-.", label="LNA（z=4の近く）")
        ax.set_xlim(0, 280)
        ax.set_xlabel("分子数 n", fontsize=9)
        ax.tick_params(labelsize=8)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(1e-9, 1e-1)
        else:
            ax.set_ylim(0, 0.033)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch08_stationary.pdf")
    plt.close(fig)


def run(k):
    return (s1, s2, s3, s4)[k]()


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    with Pool(4) as pool:
        res = pool.map(run, range(4))
    figure_stationary()
    bad = 0
    for name, ok, msg in res:
        print(name, "PASS" if ok else "FAIL", msg)
        bad += not ok
    sys.exit(1 if bad else 0)
