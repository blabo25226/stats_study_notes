"""第10章の数値実験（本文の10.9節、図 figs/ch10_*.pdf）。乱数は使わない（すべて決定論的）。

使い方: python verify/sim_ch10.py   （合否の基準を外れたら非0終了）

合否の基準（結果を見る前に決めた。予想値は理論式による）:
 （計算時間を1分ほどにするため、最初の実行の後で、掃引の周期数と刻み、図の格子を減らし、重い計算を並列にした。基準は変えていない。
  指数の計算も短くしたら C1 が不合格になった（平均する時間が足りない）ので、長さは最初の値に戻した）
 (P) パラメトリック励振 x'' + 2 zeta x' + (1 + h cos(Omega t)) x = 0（omega0=1）。モノドロミー行列は4次のルンゲ・クッタ法
   P1 zeta=0 で det Pi と 1 の差が 1e-8 以下（刻み 1周期あたり 2000）
   P2 tr Pi の刻み幅を半分にしたときの次数と 4 の差が 0.2 以内
   P3 主不安定領域の境界（|tr Pi|=2 となる Delta）と +-h/2 の差が 0.1 h^2 以下（h=0.05, 0.1, 0.2。2次の理論は h^2/32）
   P4 h=0.1, Delta=0, zeta=0 の成長率 log|rho|/T と h/4 の相対差が 1% 以下
   P5 zeta=0.02, Delta=0 のしきい値の h と 4 zeta の相対差が 2% 以下
 (V) ファン・デル・ポール x'' - mu (1-x^2) x' + x = 0。mu>=1 は陰的解法（Radau）、mu<1 は DOP853
   V1 mu=0.1 の振幅と 2 の差が 0.01 以下
   V2 mu=0.1 の周期 T で |T/(2 pi) - 1 - mu^2/16| <= 1e-5
   V3 r(mu) = (T - (3 - 2 log 2) mu) mu^(1/3) と 3*2.33811 の相対差が、mu=10, 30, 100 の順に小さくなり、mu=100 で 10% 以下
   V4 rtol を 1e-8 から 1e-10 にしたときの周期の相対変化が 1e-6 以下（mu=10）
   失敗条件の再現: mu=10 で主要項 (3-2 log 2) mu だけだと 10% を超えてずれる
 (D) ダフィング u'' + 2 zeta u' + u + kappa u^3 = f cos(nu t)、zeta=0.02, kappa=0.04, f=0.1。nu を上下にゆっくり掃引
   D1 折り返しから 0.015 以上離れた nu で、定常の振幅と平均化の式の根（たどっている枝）の相対差が 3% 以下
   D2 掃引で振幅が跳ぶ nu と、式の折り返しの nu の差が 0.015 以下
 (K) カピッツァ theta'' + (w^2 - eps cos tau) sin theta = 0, w = eps/k, k=3, theta(0)=2.5, theta'(0)=0
   K1 0 <= tau <= 2 k/eps での、平均した方程式との theta の差の最大値が、eps を半分にすると半分程度（次数 1 +- 0.3）
      eps = 0.08, 0.04, 0.02
 (E) 内部共鳴 x'' + 4x + c y^2 = 0, y'' + y + 2 c x y = 0, c=1, y(0)=0.05, ほかは 0
   E1 全エネルギーの相対変化が 1e-8 以下
   E2 0 <= t <= 80 で y の振動のエネルギーが B0^2 sech^2(c B0 t/4)/2 と、初めのエネルギーの 5% 以内で一致
 (C) 強制振り子 th'' + th'/2 + sin th = F cos(2t/3)。最大リアプノフ指数（線形化した式を一緒に解く）
   C1 F=1.15 で正（0.05 より大きい）、F=0.9 で負。刻み幅を半分にしても F=1.15 の値の差が 20% 以内
"""
import functools
import math
from concurrent.futures import ProcessPoolExecutor
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})
results = []


def judge(name, ok, detail):
    results.append(ok)
    print(("OK  " if ok else "NG  ") + name + "  " + detail)


def monodromy(Om, h, zeta=0.0, n=2000):
    """Om, h はブロードキャストできる配列。戻り値は (..., 2, 2)。"""
    Om, h = np.broadcast_arrays(np.asarray(Om, float), np.asarray(h, float))
    T = 2 * np.pi / Om
    dt = T / n
    # 列ごとの初期値 (1,0), (0,1)
    x = np.stack([np.ones_like(Om), np.zeros_like(Om)])
    v = np.stack([np.zeros_like(Om), np.ones_like(Om)])

    def acc(c, x, v):
        return -2 * zeta * v - (1 + h * c) * x

    for i in range(n):
        c0 = math.cos(2 * math.pi * i / n)
        cm = math.cos(2 * math.pi * (i + 0.5) / n)
        c1 = math.cos(2 * math.pi * (i + 1) / n)
        k1x, k1v = v, acc(c0, x, v)
        k2x, k2v = v + dt / 2 * k1v, acc(cm, x + dt / 2 * k1x, v + dt / 2 * k1v)
        k3x, k3v = v + dt / 2 * k2v, acc(cm, x + dt / 2 * k2x, v + dt / 2 * k2v)
        k4x, k4v = v + dt * k3v, acc(c1, x + dt * k3x, v + dt * k3v)
        x = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    M = np.empty(Om.shape + (2, 2))
    M[..., 0, 0], M[..., 0, 1] = x[0], x[1]
    M[..., 1, 0], M[..., 1, 1] = v[0], v[1]
    return M


def tr(M):
    return M[..., 0, 0] + M[..., 1, 1]


def radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


@functools.lru_cache(maxsize=None)
def vdp(mu, rtol=1e-10):
    def f(t, y):
        return [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]

    def jac(t, y):
        return [[0, 1], [-2 * mu * y[0] * y[1] - 1, mu * (1 - y[0] ** 2)]]

    def up(t, y):
        return y[0]
    up.direction = 1
    t_end = 300.0 if mu < 1 else 6 * (1.6137 * mu + 8)
    opt = {"method": "DOP853"} if mu < 1 else {"method": "Radau", "jac": jac}
    sol = solve_ivp(f, (0, t_end), [2.0, 0.0], rtol=rtol, atol=rtol * 1e-2, events=up, dense_output=True, **opt)
    te = sol.t_events[0]
    T = te[-1] - te[-2]
    ts = np.linspace(te[-2], te[-1], 20001)
    y = sol.sol(ts)
    return T, float(np.max(np.abs(y[0]))), ts - te[-2], y


ZETA, KAP, F = 0.02, 0.04, 0.1

def roots(nu):
    """rho = r^2 の正の根。G(rho) = rho[(nu^2-1-3 kappa rho/4)^2 + (2 zeta nu)^2] = f^2"""
    c = 3 * KAP / 4
    d = nu * nu - 1
    g2 = (2 * ZETA * nu) ** 2
    rs = np.roots([c * c, -2 * c * d, d * d + g2, -F * F])
    return sorted(math.sqrt(z.real) for z in rs if abs(z.imag) < 1e-9 and z.real > 0)


def folds():
    nus = np.linspace(0.9, 1.3, 401)
    n = [len(roots(v)) for v in nus]
    out = []
    for i in range(len(nus) - 1):
        if n[i] != n[i + 1]:
            a, b = nus[i], nus[i + 1]
            for _ in range(20):
                c = (a + b) / 2
                a, b = (c, b) if len(roots(c)) == n[i] else (a, c)
            out.append(float(a))
    return out


def sweep(nus, y0):
    """各 nu で位相を引き継いで積分し、後半の |u| の最大値を振幅とする。"""
    y = np.array(y0, float)
    phase = 0.0
    out = []
    for nu in nus:
        T = 2 * math.pi / nu
        n = 64
        dt = T / n

        def f(s, y):
            return np.array([y[1], -2 * ZETA * y[1] - y[0] - KAP * y[0] ** 3 + F * math.cos(s)])
        amp = 0.0
        for p in range(110):
            for i in range(n):
                s = 2 * math.pi * i / n
                ds = 2 * math.pi / n
                k1 = f(s, y)
                k2 = f(s + ds / 2, y + dt / 2 * k1)
                k3 = f(s + ds / 2, y + dt / 2 * k2)
                k4 = f(s + ds, y + dt * k3)
                y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if p >= 100:
                    amp = max(amp, abs(y[0]))
        out.append(amp)
    return np.array(out)


KK = 3.0

C, B0 = 1.0, 0.05

def fe(t, z):
    x, y, p, q = z
    return [p, q, -4 * x - C * y * y, -y - 2 * C * x * y]


def energy(z):
    x, y, p, q = z
    return 0.5 * (p * p + q * q) + 2 * x * x + 0.5 * y * y + C * x * y * y


def lyap(F_, n_per=200, periods=600, trans=100):
    T = 3 * math.pi
    dt = T / n_per

    def f(t, z):
        th, w, a, b = z
        return (w, -0.5 * w - math.sin(th) + F_ * math.cos(2 * t / 3), b, -0.5 * b - math.cos(th) * a)
    z = [0.2, 0.0, 1.0, 0.0]
    total = 0.0
    for p in range(periods):
        for i in range(n_per):
            t = (p * n_per + i) * dt
            k1 = f(t, z)
            k2 = f(t + dt / 2, [z[j] + dt / 2 * k1[j] for j in range(4)])
            k3 = f(t + dt / 2, [z[j] + dt / 2 * k2[j] for j in range(4)])
            k4 = f(t + dt, [z[j] + dt * k3[j] for j in range(4)])
            z = [z[j] + dt / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(4)]
        nr = math.hypot(z[2], z[3])
        z[2] /= nr
        z[3] /= nr
        if p >= trans:
            total += math.log(nr)
    return total / ((periods - trans) * T)


def main():
    # ---------------- (P) ----------------
    M = monodromy(2.0, 0.1)
    judge("P1", abs(np.linalg.det(M) - 1) <= 1e-8, f"det-1={np.linalg.det(M) - 1:.1e}")
    t = [float(tr(monodromy(2.3, 0.5, n=n))) for n in (100, 200, 400)]
    order = math.log2(abs(t[0] - t[1]) / abs(t[1] - t[2]))
    judge("P2", abs(order - 4) <= 0.2, f"order={order:.3f}")
    for h in (0.05, 0.1, 0.2):
        for sign in (1, -1):
            D = brentq(lambda d: abs(float(tr(monodromy(2 + d, h)))) - 2, sign * h / 2 - 0.3 * h, sign * h / 2 + 0.3 * h, xtol=1e-10)
            judge("P3", abs(D - sign * h / 2) <= 0.1 * h * h, f"h={h} Delta={D:+.6f} (D-+h/2)/h^2={(D - sign * h / 2) / h ** 2:+.4f}")
    g = math.log(radius(monodromy(2.0, 0.1))) / math.pi
    judge("P4", abs(g / 0.025 - 1) <= 0.01, f"growth={g:.6f}")
    hc = brentq(lambda h: radius(monodromy(2.0, h, 0.02)) - 1, 0.03, 0.15, xtol=1e-10)
    judge("P5", abs(hc / 0.08 - 1) <= 0.02, f"h_c={hc:.6f}")

    Om = np.linspace(0.6, 2.6, 301)
    hh = np.linspace(0.0, 1.0, 151)
    OM, HH = np.meshgrid(Om, hh)
    TR = np.abs(tr(monodromy(OM, HH, n=400)))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax[0].contourf(OM, HH, TR, levels=[2.0 + 1e-7, 1e12], colors=["#d99"])
    ax[0].plot(2 + hh / 2, hh, "k--", lw=0.8)
    ax[0].plot(2 - hh / 2, hh, "k--", lw=0.8)
    ax[0].set_xlim(0.6, 2.6)
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel(r"$\Omega/\omega_0$")
    ax[0].set_ylabel(r"$h$")
    for zeta, ls in ((0.0, "-"), (0.02, "-."), (0.05, ":")):
        D = np.linspace(-0.09, 0.09, 91)
        Ms = monodromy(2 + D, np.full_like(D, 0.1), zeta, n=800)
        rate = [math.log(radius(m)) / (2 * math.pi / (2 + d)) for m, d in zip(Ms, D)]
        ax[1].plot(D, rate, "k" + ls, lw=1.0, label=rf"$\zeta={zeta}$")
    th = np.sqrt(np.clip((0.05) ** 2 - D ** 2, 0, None)) / 2
    ax[1].plot(D[::5], th[::5], "o", ms=3, color="#c60", label=r"$\frac{1}{2}\sqrt{(h/2)^2-\Delta^2}$")
    ax[1].axhline(0, color="0.6", lw=0.6)
    ax[1].set_xlabel(r"$\Delta/\omega_0$  ($h=0.1$)")
    ax[1].set_ylabel(r"$s/\omega_0$")
    ax[1].set_ylim(-0.095, 0.03)
    ax[1].legend(fontsize=6.5, frameon=False, ncol=2, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIGS / "ch10_tongue.pdf")
    plt.close(fig)

    # ---------------- (V) ----------------


    T01, A01, _, y01 = vdp(0.1)
    judge("V1", abs(A01 - 2) <= 0.01, f"A={A01:.6f}")
    judge("V2", abs(T01 / (2 * math.pi) - 1 - 0.01 / 16) <= 1e-5, f"T={T01:.8f} residual={T01 / (2 * math.pi) - 1 - 0.01 / 16:.1e}")
    c0 = 3 - 2 * math.log(2)
    alpha3 = 3 * 2.33811
    dev = []
    periods = {}
    for mu in (10, 30, 100):
        T, A, _, _ = vdp(mu, 1e-9)
        periods[mu] = T
        rr = (T - c0 * mu) * mu ** (1 / 3)
        dev.append(abs(rr / alpha3 - 1))
        print(f"    mu={mu} T={T:.4f} leading={c0 * mu:.4f} rel={T / (c0 * mu) - 1:.3f} two-term={c0 * mu + alpha3 * mu ** (-1 / 3):.4f} r={rr:.3f} A={A:.4f}")
    judge("V3", dev[0] > dev[1] > dev[2] and dev[2] <= 0.10, "dev=" + ", ".join(f"{d:.3f}" for d in dev))
    Ta, Tb = vdp(10, 1e-8)[0], vdp(10, 1e-10)[0]
    judge("V4", abs(Ta / Tb - 1) <= 1e-6, f"{abs(Ta / Tb - 1):.1e}")
    judge("V-fail", periods[10] / (c0 * 10) - 1 > 0.10, f"mu=10 rel={periods[10] / (c0 * 10) - 1:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35))
    for k, mu in enumerate((0.1, 5.0)):
        def f(t, y, mu=mu):
            return [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]
        for y0 in ([0.2, 0.0], [3.5, 0.0]):
            s = solve_ivp(f, (0, 80 if mu < 1 else 30), y0, method="Radau", rtol=1e-8, atol=1e-10,
                          t_eval=np.linspace(0, 80 if mu < 1 else 30, 4000))
            # 縦軸はリエナールの変数 y = x'/mu + x^3/3 - x（大きい mu）、小さい mu は x'
            yy = s.y[1] if mu < 1 else s.y[1] / mu + s.y[0] ** 3 / 3 - s.y[0]
            ax[k].plot(s.y[0], yy, "0.6", lw=0.5)
        T, A, ts, y = vdp(mu)
        yy = y[1] if mu < 1 else y[1] / mu + y[0] ** 3 / 3 - y[0]
        ax[k].plot(y[0], yy, "k", lw=1.4)
        ax[k].set_xlabel(r"$x$")
        ax[k].set_title(rf"$\mu={mu:g}$", fontsize=9)
    u = np.linspace(-2.3, 2.3, 200)
    ax[1].plot(u, u ** 3 / 3 - u, "--", color="#c60", lw=0.9)
    ax[1].set_ylim(-1.4, 1.4)
    ax[0].set_ylabel(r"$\dot x$")
    ax[1].set_ylabel(r"$y$", labelpad=1)
    T, A, ts, y = vdp(10)
    ax[2].plot(ts, y[0], "k", lw=1.0)
    ax[2].set_xlabel(r"$t$")
    ax[2].set_ylabel(r"$x$", labelpad=1)
    ax[2].set_title(r"$\mu=10$", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch10_vdp.pdf")
    plt.close(fig)

    # ---------------- (D) ----------------


    nu_f = folds()
    print("    folds:", ["%.4f" % v for v in nu_f])


    nus = np.round(np.arange(0.90, 1.2001, 0.005), 4)
    POOL = ProcessPoolExecutor(max_workers=5)
    job_up = POOL.submit(sweep, nus, [0, 0])
    job_down = POOL.submit(sweep, nus[::-1], [0, 0])
    job_l = [POOL.submit(lyap, 1.15), POOL.submit(lyap, 1.15, 400), POOL.submit(lyap, 0.9)]
    up = job_up.result()
    down = job_down.result()[::-1]
    worst = 0.0
    jumps = []
    for amp, sel, nn in ((up, -1, nus), (down, 0, nus[::-1])):
        seq = amp if sel == -1 else amp[::-1]
        d = np.abs(np.diff(seq))
        j = int(np.argmax(d))
        jumps.append(float((nn[j] + nn[j + 1]) / 2))
        for a, nu in zip(seq, nn):
            if min(abs(nu - v) for v in nu_f) < 0.015:
                continue
            rs = roots(nu)
            target = min(rs, key=lambda r: abs(r - a))
            worst = max(worst, abs(a / target - 1))
    judge("D1", worst <= 0.03, f"max rel={worst:.4f}")
    judge("D2", abs(jumps[0] - max(nu_f)) <= 0.015 and abs(jumps[1] - min(nu_f)) <= 0.015,
          f"jump up={jumps[0]:.4f} down={jumps[1]:.4f}")

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    curve = np.array([(v, r, i, len(roots(v))) for v in np.linspace(0.9, 1.2, 1500) for i, r in enumerate(roots(v))])
    stable = ~((curve[:, 3] == 3) & (curve[:, 2] == 1))
    ax.plot(curve[stable, 0], curve[stable, 1], "k.", ms=1.2)
    ax.plot(curve[~stable, 0], curve[~stable, 1], ".", color="0.6", ms=0.6)
    ax.plot(nus, up, "^", ms=3, mfc="none", color="#c60")
    ax.plot(nus, down, "v", ms=3, mfc="none", color="#269")
    nb = np.linspace(1.0, 1.2, 100)
    ax.plot(nb, np.sqrt(np.clip((nb ** 2 - 1) * 4 / (3 * KAP), 0, None)), "k:", lw=0.8)
    ax.set_ylim(0, 3.0)
    ax.set_xlabel(r"$\nu=\Omega/\omega_0$")
    ax.set_ylabel(r"$r$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch10_response.pdf")
    plt.close(fig)

    # ---------------- (K) ----------------
    errs = []
    for eps in (0.08, 0.04, 0.02):
        w2 = (eps / KK) ** 2
        end = 2 * KK / eps
        te = np.linspace(0, end, 8001)
        full = solve_ivp(lambda s, y: [y[1], -(w2 - eps * math.cos(s)) * math.sin(y[0])], (0, end), [2.5, 0.0],
                         t_eval=te, rtol=1e-10, atol=1e-12, method="DOP853")
        av = solve_ivp(lambda s, y: [eps * y[1], -eps * (math.sin(y[0]) / KK ** 2 + math.sin(y[0]) * math.cos(y[0]) / 2)],
                       (0, end), [2.5, 0.0], t_eval=te, rtol=1e-10, atol=1e-12, method="DOP853")
        errs.append(float(np.max(np.abs(full.y[0] - av.y[0]))))
    orders = [math.log2(errs[0] / errs[1]), math.log2(errs[1] / errs[2])]
    judge("K1", all(abs(o - 1) <= 0.3 for o in orders), "err=" + ", ".join(f"{e:.4f}" for e in errs) + " order=" + ", ".join(f"{o:.2f}" for o in orders))

    # ---------------- (E) ----------------


    te = np.linspace(0, 500, 20001)
    s = solve_ivp(fe, (0, 500), [0, B0, 0, 0], t_eval=te, rtol=1e-11, atol=1e-13, method="DOP853")
    En = energy(s.y)
    judge("E1", np.max(np.abs(En / En[0] - 1)) <= 1e-8, f"{np.max(np.abs(En / En[0] - 1)):.1e}")
    Ex = 0.5 * s.y[2] ** 2 + 2 * s.y[0] ** 2
    Ey = 0.5 * s.y[3] ** 2 + 0.5 * s.y[1] ** 2
    m = te <= 80
    pred = 0.5 * B0 ** 2 / np.cosh(C * B0 * te[m] / 4) ** 2
    e2 = float(np.max(np.abs(Ey[m] - pred)) / En[0])
    judge("E2", e2 <= 0.05, f"max diff/E={e2:.4f}")
    print(f"    min Ey/E over t<=500: {np.min(Ey) / En[0]:.4f} at t={te[np.argmin(Ey)]:.0f}; later max Ey/E={np.max(Ey[te > 250]) / En[0]:.3f}")

    # ---------------- (C) ----------------


    l1, l2, l0 = (j.result() for j in job_l)
    judge("C1", l1 > 0.05 and l0 < 0 and abs(l1 / l2 - 1) <= 0.2, f"F=1.15: {l1:.4f}, {l2:.4f}  F=0.9: {l0:.4f}")

    # 図: エネルギーの受け渡しと、2つの軌道の差
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ax[0].plot(te, Ey / En[0], "k", lw=0.9, label=r"$E_y/E$")
    ax[0].plot(te, Ex / En[0], color="#c60", lw=0.9, label=r"$E_x/E$")
    ax[0].plot(te[m], pred / En[0], "--", color="#269", lw=2.0, label=r"$\mathrm{sech}^2$")
    ax[0].set_xlabel(r"$\omega t$")
    ax[0].legend(frameon=False, fontsize=7, loc="center right")
    for F_, col, lab in ((1.15, "k", r"$F=1.15$"), (0.9, "#269", r"$F=0.9$")):
        def f(t, z, F_=F_):
            return [z[1], -0.5 * z[1] - math.sin(z[0]) + F_ * math.cos(2 * t / 3)]
        tt = np.linspace(0, 200, 3000)
        a = solve_ivp(f, (0, 200), [0.2, 0.0], t_eval=tt, rtol=1e-12, atol=1e-13, method="DOP853")
        b = solve_ivp(f, (0, 200), [0.2 + 1e-8, 0.0], t_eval=tt, rtol=1e-12, atol=1e-13, method="DOP853")
        ax[1].semilogy(tt, np.hypot(a.y[0] - b.y[0], a.y[1] - b.y[1]) + 1e-16, color=col, lw=0.8, label=lab)
    ax[1].set_xlabel(r"$t$")
    ax[1].set_ylabel(r"$\sqrt{(\Delta\theta)^2+(\Delta\dot{\theta})^2}$")
    ax[1].set_ylim(1e-14, 1e2)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ch10_exchange.pdf")
    plt.close(fig)

    print("ALL PASS" if all(results) else "SOME FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
