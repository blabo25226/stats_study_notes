"""第12章の数値実験（12-A〜12-D）と図 12.1・12.3・12.4。

目的・理論値・乱数・合否の基準は、結果を見る前にここに固定する。
乱数は numpy.random.default_rng、流れは SeedSequence([20270102, 12, i]) で分ける。

12-A（格子ノイズの係数）: (0,pi) のディリクレ条件、J = 8, 16, 32 区間、陽的差分 dt = 0.2 dx^2、
  零初期値から T = 4 まで、標本数 R = 25000。中点の標本分散 v_hat を、離散系の定常分散の厳密値 v_J と比べる。
  合格: |v_hat - v_J| <= 3 SE かつ SE/v_J <= 1%（SE = v_hat*sqrt(2/(R-1))）。
  負の対照: 係数 sqrt(dt)。v_J との差が 3 SE を超え、dx*v_J との差が 3 SE 以内。
  発散の確認（乱数なし）: J = 16、dt = 0.52 dx^2 で中点の分散が t = 6 で 10 を超える。
12-B（時間の方法の強い誤差）: 固有モード N = 1024、T = 1、dt = 2^-4 .. 2^-10、標本数 R = 400。
  線形陰的オイラー法とクランク・ニコルソン法を、同じブラウン運動で動かした厳密解と比べる。
  量は E||X(T) - X_n||^2 の標本平均。理論値は N モード・n 歩の厳密な和。
  合格: 14 個の比較で |平均 - 理論値| <= 3.57 SE（両側確率 0.005/14）かつ SE/理論値 <= 2%、
  dt = 2^-6 .. 2^-10 で log(RMS) の log(dt) に対する傾きが 0.25 +- 0.06（陰的法、CN 法のそれぞれ）。
  負の対照: 独立なブラウン運動で動かした陰的法との差は、傾きの絶対値が 0.02 未満（減らない）。
  （1回目の実行では対照が傾き -0.0256 で基準に届かなかった。差の大部分が少数の低いモードに集まり、
  標本のゆらぎが大きいためと考え、対照だけを標本数を4倍の 1600、新しい流れ 500 番台・600 番台で
  1回だけ実行し直すと決めた（引数 b2）。基準は変えない。理論値の傾きは check_ch12.py で計算する。）
12-C（確率アレン・カーン方程式）: dX = (X'' + X - X^3)dt + dW、N = 128 モード、T = 0.5、
  参照解は指数オイラー法 dt = 2^-13、dt = 2^-4 .. 2^-9、R = 100。同じノイズで RMS の差を測る。
  合格: 指数オイラー法の傾き >= 0.75、線形陰的オイラー法の傾き <= 0.40。
12-D（乗法的ノイズの2次モーメント、乱数なし）: dZ = Z'' dt + kappa Z dW、kappa = 1.5、t = 1、
  周期長 L = 20 の格子、陽的差分 dt = 0.2 dx^2、dx = 0.1, 0.05, 0.025 の2点関数の漸化式。
  合格: 2 R(dx=0.025) - R(dx=0.05) が厳密値 2 exp(kappa^4 t/8) Phi(kappa^2 sqrt(t)/2) と相対 0.5% 以内。
  対照（ストラトノビッチ型の補正）: 値が exp(kappa^2 t/dx) 倍になり、dx とともに増える。
"""
import pathlib
import platform
import sys
import time

import numpy as np
import scipy
from scipy.special import erf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"font.family": ["Yu Gothic", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 9,
                            "axes.unicode_minus": False, "mathtext.fontset": "cm"})
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
OK = []


def check(name, cond, info=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info)


def rng(i):
    return np.random.default_rng(np.random.SeedSequence([20270102, 12, i]))


def v_disc(J, r):
    """陽的差分（dt = r dx^2）の中点の定常分散（固有モードの和）。"""
    dx = np.pi / J
    k = np.arange(1, J)
    mu = 4 / dx**2 * np.sin(k * dx / 2) ** 2
    z = mu * r * dx**2
    phi2 = (2 / J) * np.sin(k * np.pi / 2) ** 2
    return np.sum(phi2 / (dx * mu * (2 - z)))


def run_12a():
    R, r, T = 25000, 0.2, 4.0
    for i, J in enumerate([8, 16, 32]):
        dx = np.pi / J
        dt = r * dx**2
        n = int(round(T / dt))
        g = rng(100 + i)
        u = np.zeros((R, J + 1))
        w = np.zeros((R, J + 1))
        for _ in range(n):
            xi = g.standard_normal((R, J - 1))
            for a, c in ((u, np.sqrt(dt / dx)), (w, np.sqrt(dt))):
                a[:, 1:-1] += r * (a[:, 2:] - 2 * a[:, 1:-1] + a[:, :-2]) + c * xi
        vJ = v_disc(J, r)
        vh = np.var(u[:, J // 2], ddof=1)
        vw = np.var(w[:, J // 2], ddof=1)
        se, sew = vh * np.sqrt(2 / (R - 1)), vw * np.sqrt(2 / (R - 1))
        check(f"12-A J={J}", abs(vh - vJ) <= 3 * se and se / vJ <= 0.01,
              f"v_hat={vh:.4f} v_J={vJ:.4f} SE={se:.4f} ({(vh - vJ) / se:+.2f} SE)")
        check(f"12-A 対照 J={J}", abs(vw - vJ) > 3 * sew and abs(vw - dx * vJ) <= 3 * sew,
              f"v_wrong={vw:.5f} dx*v_J={dx * vJ:.5f} SE={sew:.5f} ({(vw - dx * vJ) / sew:+.2f} SE)")
    # 発散の確認（共分散の漸化式）
    J = 16
    dx = np.pi / J
    r = 0.52
    A = np.eye(J - 1) * (1 - 2 * r) + r * (np.eye(J - 1, k=1) + np.eye(J - 1, k=-1))
    C = np.zeros((J - 1, J - 1))
    for _ in range(int(round(6 / (r * dx**2)))):
        C = A @ C @ A + np.eye(J - 1) * r * dx
    check("12-A 発散 r=0.52", C[J // 2 - 1, J // 2 - 1] > 10, f"v={C[J // 2 - 1, J // 2 - 1]:.3g}")


def fig_var():
    Js = np.array([8, 16, 32, 64, 128, 256])
    v = np.array([v_disc(J, 0.2) for J in Js])
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    ax.loglog(Js, v, "o-", label=r"係数 $\sqrt{\Delta t/\Delta x}$")
    ax.loglog(Js, np.pi / Js * v, "s--", label=r"係数 $\sqrt{\Delta t}$（誤り）")
    ax.axhline(np.pi / 8, color="gray", lw=0.8, ls=":", label=r"連続の極限 $\pi/8$")
    ax.set_xlabel(r"区間の数 $J=\pi/\Delta x$")
    ax.set_ylabel("中点の定常分散")
    ax.set_xticks(Js, [str(J) for J in Js])
    ax.minorticks_off()
    ax.set_ylim(3e-3, 1.5)
    ax.set_yticks([0.01, 0.1, 1.0], ["0.01", "0.1", "1"])
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_var.pdf")
    plt.close(fig)


def E_of(z, scheme):
    a = -np.expm1(-z)
    if scheme == "imp":
        return 0.5 + 1 / (2 + z) - 2 * a / (z + a)
    if scheme == "cn":
        return 1 - 4 * a / (2 * a + z * (2 - a))
    if scheme == "semi":
        e = np.exp(-z)
        return 0.5 + z * e**2 / (-np.expm1(-2 * z)) - 2 * e / (1 + e)
    raise ValueError(scheme)


def fig_mode():
    z = np.logspace(-2, 3, 400)
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    for s, lab, st in (("imp", "線形陰的オイラー", "-"), ("cn", "クランク・ニコルソン", "--"),
                       ("semi", "半群オイラー", "-.")):
        ax.loglog(z, E_of(z, s), st, label=lab)
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.axhline(1.0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel(r"$z=\lambda\Delta t$")
    ax.set_ylabel(r"$\mathsf{e}(z)=\lambda\times$（定常の2乗誤差）")
    ax.set_ylim(1e-5, 3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_mode.pdf")
    plt.close(fig)


def theory_finite(N, dt, n, scheme):
    """厳密解と離散解の差の分散を、N モード・n 歩について厳密に足す。"""
    lam = np.arange(1, N + 1, dtype=float) ** 2
    z = lam * dt
    m, g = (1 / (1 + z), 1 / (1 + z)) if scheme == "imp" else ((1 - z / 2) / (1 + z / 2), 1 / (1 + z / 2))
    ex = np.exp(-z)
    # sum_{i<n} int_0^dt (e^{-lam(i dt+s)} - g m^i)^2 ds
    geo = lambda q: (1 - q**n) / (1 - q)
    t1 = -np.expm1(-2 * z) / (2 * lam) * geo(ex**2)
    t2 = -np.expm1(-z) / lam * g * geo(ex * m)
    t3 = g**2 * dt * geo(m**2)
    return np.sum(t1 - 2 * t2 + t3), np.sum(-np.expm1(-2 * lam * n * dt) / (2 * lam) + t3)


def run_12b():
    N, R, T = 1024, 400, 1.0
    lam = np.arange(1, N + 1, dtype=float) ** 2
    dts = [2.0**-p for p in range(4, 11)]
    res = {"imp": [], "cn": [], "ind": []}
    th = {"imp": [], "cn": [], "ind": []}
    ses = {"imp": [], "cn": [], "ind": []}
    for i, dt in enumerate(dts):
        n = int(round(T / dt))
        g = rng(200 + i)
        g2 = rng(300 + i)
        z = lam * dt
        decay = np.exp(-z)
        var_I = -np.expm1(-2 * z) / (2 * lam)
        c = -np.expm1(-z) / lam
        a = c / dt
        b = np.sqrt(np.maximum(var_I - c**2 / dt, 0))
        x = np.zeros((R, N))
        y = {"imp": np.zeros((R, N)), "cn": np.zeros((R, N)), "ind": np.zeros((R, N))}
        m_i, g_i = 1 / (1 + z), 1 / (1 + z)
        m_c, g_c = (1 - z / 2) / (1 + z / 2), 1 / (1 + z / 2)
        for _ in range(n):
            db = np.sqrt(dt) * g.standard_normal((R, N))
            x *= decay
            x += a * db + b * g.standard_normal((R, N))
            y["imp"] *= m_i
            y["imp"] += g_i * db
            y["cn"] *= m_c
            y["cn"] += g_c * db
            y["ind"] *= m_i
            y["ind"] += g_i * np.sqrt(dt) * g2.standard_normal((R, N))
        for key in res:
            d = np.sum((x - y[key]) ** 2, axis=1)
            res[key].append(d.mean())
            ses[key].append(d.std(ddof=1) / np.sqrt(R))
        tm, ti = theory_finite(N, dt, n, "imp")
        th["imp"].append(tm)
        th["ind"].append(ti)
        th["cn"].append(theory_finite(N, dt, n, "cn")[0])
    for key in ("imp", "cn"):
        for dt, m, se, t in zip(dts, res[key], ses[key], th[key]):
            check(f"12-B {key} dt=2^{int(np.log2(dt))}", abs(m - t) <= 3.57 * se and se / t <= 0.02,
                  f"mean={m:.5f} theory={t:.5f} ({(m - t) / se:+.2f} SE, SE/th={se / t:.3%})")
    slopes = {}
    for key in res:
        x_ = np.log(dts[2:])
        slopes[key] = np.polyfit(x_, 0.5 * np.log(res[key][2:]), 1)[0]
    check("12-B 傾き imp", abs(slopes["imp"] - 0.25) <= 0.06, f"{slopes['imp']:.4f}")
    check("12-B 傾き cn", abs(slopes["cn"] - 0.25) <= 0.06, f"{slopes['cn']:.4f}")
    check("12-B 対照（独立な道）", abs(slopes["ind"]) < 0.02,
          f"slope={slopes['ind']:.4f} RMS={np.sqrt(res['ind'][0]):.3f}..{np.sqrt(res['ind'][-1]):.3f}")
    print("12-B RMS imp", " ".join(f"{np.sqrt(v):.4f}" for v in res["imp"]))
    print("12-B RMS cn ", " ".join(f"{np.sqrt(v):.4f}" for v in res["cn"]))
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for key, lab, mk in (("ind", "独立な道（対照）", "^"), ("cn", "クランク・ニコルソン", "s"),
                         ("imp", "線形陰的オイラー", "o")):
        line, = ax.loglog(dts, np.sqrt(res[key]), mk, ms=4, label=lab)
        ax.loglog(dts, np.sqrt(th[key]), "-", lw=0.9, color=line.get_color())
    ax.loglog(dts, 0.17 * np.array(dts) ** 0.25, ":", color="black", lw=0.9, label=r"傾き $1/4$")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("誤差の2乗平均平方根")
    ax.set_ylim(0.04, 2.5)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_strong.pdf")
    plt.close(fig)


def run_12b_control_rerun():
    N, R, T = 1024, 1600, 1.0
    lam = np.arange(1, N + 1, dtype=float) ** 2
    dts = [2.0**-p for p in range(6, 11)]
    mse = []
    for i, dt in enumerate(dts):
        n = int(round(T / dt))
        g, g2 = rng(500 + i), rng(600 + i)
        z = lam * dt
        decay = np.exp(-z)
        sd = np.sqrt(-np.expm1(-2 * z) / (2 * lam))
        x = np.zeros((R, N))
        y = np.zeros((R, N))
        for _ in range(n):
            x *= decay
            x += sd * g.standard_normal((R, N))  # 厳密解の推移
            y *= 1 / (1 + z)
            y += np.sqrt(dt) / (1 + z) * g2.standard_normal((R, N))
        mse.append(np.mean(np.sum((x - y) ** 2, axis=1)))
    slope = np.polyfit(np.log(dts), 0.5 * np.log(mse), 1)[0]
    check("12-B 対照の再実行（独立な道）", abs(slope) < 0.02,
          f"slope={slope:.4f} RMS=" + " ".join(f"{np.sqrt(v):.4f}" for v in mse))


def run_12c():
    N, R, T = 128, 100, 0.5
    n_ref = 2**12
    dtf = T / n_ref
    lam = np.arange(1, N + 1, dtype=float) ** 2
    j = np.arange(1, N + 1)
    S = np.sqrt(2 / (N + 1)) * np.sin(np.outer(j, j) * np.pi / (N + 1))
    to_grid = np.sqrt((N + 1) / np.pi)

    def F(x):
        u = x @ S * to_grid
        return (u - u**3) @ S / to_grid

    levels = [2**p for p in range(3, 9)]  # 歩数 8..256（dt = 2^-4 .. 2^-9）
    g = rng(400)
    zf = lam * dtf
    decf = np.exp(-zf)
    c = -np.expm1(-zf) / lam
    var_I = -np.expm1(-2 * zf) / (2 * lam)
    a, b = c / dtf, np.sqrt(np.maximum(var_I - c**2 / dtf, 0))
    ref = np.zeros((R, N))
    st = {n: dict(e=np.zeros((R, N)), i=np.zeros((R, N)), I=np.zeros((R, N)), B=np.zeros((R, N))) for n in levels}
    for step in range(n_ref):
        db = np.sqrt(dtf) * g.standard_normal((R, N))
        I = a * db + b * g.standard_normal((R, N))
        ref = decf * ref + c * F(ref) + I
        for n in levels:
            s = st[n]
            s["I"] = decf * s["I"] + I
            s["B"] += db
            if (step + 1) % (n_ref // n) == 0:
                dt = T / n
                z = lam * dt
                s["e"] = np.exp(-z) * s["e"] - np.expm1(-z) / lam * F(s["e"]) + s["I"]
                s["i"] = (s["i"] + dt * F(s["i"]) + s["B"]) / (1 + z)
                s["I"] = np.zeros((R, N))
                s["B"] = np.zeros((R, N))
    dts = np.array([T / n for n in levels])
    for key, name in (("e", "指数オイラー"), ("i", "線形陰的オイラー")):
        d = [np.sum((ref - st[n][key]) ** 2, axis=1) for n in levels]
        rms = np.array([np.sqrt(v.mean()) for v in d])
        rel = [v.std(ddof=1) / np.sqrt(R) / v.mean() / 2 for v in d]
        slope = np.polyfit(np.log(dts), np.log(rms), 1)[0]
        local = np.diff(np.log(rms)) / np.diff(np.log(dts))
        print(f"12-C {name} RMS", " ".join(f"{v:.5f}" for v in rms), " rel SE max", f"{max(rel):.3%}",
              " 局所の傾き", " ".join(f"{v:.3f}" for v in local))
        if key == "e":
            check("12-C 指数オイラーの傾き", slope >= 0.75, f"{slope:.3f}")
        else:
            check("12-C 陰的オイラーの傾き", slope <= 0.40, f"{slope:.3f}")


def second_moment_lattice(dx, kappa=1.5, t=1.0, L=20.0, r=0.2):
    n = int(round(L / dx))
    steps = int(round(t / (r * dx**2)))
    dt = t / steps
    a = dt / dx**2
    C = np.ones(n)  # C[r] = E[u_j u_{j+r}]
    for _ in range(steps):
        diag = C[0]
        # B(x)B(y) の作用は、差 r について (a,1-2a,a) の畳み込みを2回
        for _k in range(2):
            C = (1 - 2 * a) * C + a * (np.roll(C, 1) + np.roll(C, -1))
        C[0] += kappa**2 * dt / dx * diag
    return C[0]


def run_12d():
    kappa, t = 1.5, 1.0
    exact = 2 * np.exp(kappa**4 * t / 8) * 0.5 * (1 + erf(kappa**2 * np.sqrt(t) / 2 / np.sqrt(2)))
    dxs = [0.1, 0.05, 0.025]
    vals = [second_moment_lattice(dx) for dx in dxs]
    rich = 2 * vals[2] - vals[1]
    print(f"12-D exact={exact:.5f} lattice=" + " ".join(f"{v:.5f}" for v in vals) + f" Richardson={rich:.5f}")
    check("12-D 外挿", abs(rich / exact - 1) <= 0.005, f"rel={rich / exact - 1:+.4%}")
    s = [v * np.exp(kappa**2 * t / dx) for v, dx in zip(vals, dxs)]
    print("12-D 対照（ストラトノビッチ型）", " ".join(f"{v:.3g}" for v in s))
    check("12-D 対照は発散", s[0] < s[1] < s[2] and s[0] > 100 * exact)


if __name__ == "__main__":
    t0 = time.time()
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    only = sys.argv[1:] or ["a", "fig", "b", "b2", "c", "d"]
    FIGS.mkdir(exist_ok=True)
    if "a" in only:
        run_12a()
    if "fig" in only:
        fig_var()
        fig_mode()
    if "b" in only:
        run_12b()
    if "b2" in only:
        run_12b_control_rerun()
    if "c" in only:
        run_12c()
    if "d" in only:
        run_12d()
    print(f"{sum(OK)}/{len(OK)} PASS, {time.time() - t0:.1f}s")
    sys.exit(0 if all(OK) else 1)
