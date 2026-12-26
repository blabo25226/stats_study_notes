"""第18章の数値実験と図。

目的
  A. 道を点の列にして作用を最小化し、厳密な準ポテンシャル V と比べる（18.10節）。
  B. 2次元の勾配でない二重井戸の確率微分方程式を模擬し、谷から山へ登った道が、
     最安の登り道（ℓ の向き）と緩和の時間反転のどちらに近いかを調べる（18.10節）。

系
  J = [[0,-1],[1,0]]、U(x,y) = (x^2-1)^2/4 + y^2/2、c = 1。
  b = -grad U + c J grad U（非勾配）。V = 2(U - U(-1,0))（吸引域の閉包）。
  線形の系：b = A x、A = [[-1,-2],[2,-1]]、V = |x|^2（PR5 例題12.4）。
  離散化した作用（固定した時間 T、N 区間、中点）。
  線形の系の固定時間の厳密な最小値は |x*|^2/(1-exp(-2T))。

合否の基準（実行の前に書いて固定した）
  A1. N=400, T=12 で、2つの系とも |I - V| <= 1e-3。
  A2. T=12 で、N を 100 -> 200 にすると |I - (固定時間の参照値)| が 3 倍以上 5 倍以下で減る
      （参照値は、線形の系は固定時間の厳密値、非線形の系は V。T=12 の打ち切りの差は 1e-3 より小さいとみなす）。
  A3. 非線形の系で、4通りの出発点の最小値の差が 1e-6 以下。
  B.  観測量：道が最後に x = -0.5 を右向きに横切った点の y（そのあと x = -0.5 に戻らずに x = 0 に着いた回だけ）。
      最安の登り道の y を y_up、緩和の時間反転の y を y_rev とする。
      (a) すべての eps で、平均が y_rev より y_up に近い。
      (b) eps=0.07 の |平均 - y_up| が、eps=0.15 のそれより小さい。
      (c) 標準誤差が 0.1 |y_up - y_rev| 以下。
  結果を見た後で変えた点・加えた点（基準 A1〜A3、B(a)〜(c) は変えていない）
      - 線形の系は中点の離散化が V の平方完成を厳密に保つので、T=12 の差は丸め誤差だけになり、
        A2 は線形の系では刻みの確認にならなかった。刻みの確認として、T=2 で N=100,200 の
        固定時間の厳密値との差の比（A2'）を後から加えた。
      - 最初の実行では eps=0.07 を実時間 60 秒で打ち切り（1615回）、条件を順に計算して約3分かかった。
        回数を 1600 に固定し、並列にした。
      - 比較の曲線 y_up の計算で、峠に入る向きに正の固有値の固有ベクトルを使う誤りがあった。
        負の固有値の向き（argmin）に直した。模擬の値と基準は変えていない。
  失敗条件  eps が大きいと道が集中せず、y の標準偏差が |y_up - y_rev| と同じ程度になる
      （平均は合っても、1本の道は最安の道に沿わない）。eps が小さいと待ち時間が exp(0.5/eps) で延びる。
  シードは 20261226。刻み h=0.01（eps=0.10 で h=0.005 も実行し、差を報告する。合否には使わない）。
"""
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
SEED = 20261226
C = 1.0
J = np.array([[0.0, -1.0], [1.0, 0.0]])
A_LIN = np.array([[-1.0, -2.0], [2.0, -1.0]])


def gradU(x, y):
    return x * (x * x - 1.0), y


def b_non(z):
    x, y = z[..., 0], z[..., 1]
    gx, gy = gradU(x, y)
    return np.stack([-gx - C * gy, -gy + C * gx], axis=-1)


def Db_non(z):
    x = z[..., 0]
    D = np.zeros(z.shape[:-1] + (2, 2))
    hx = 3 * x * x - 1
    D[..., 0, 0] = -hx
    D[..., 0, 1] = -C
    D[..., 1, 0] = C * hx
    D[..., 1, 1] = -1.0
    return D


def b_lin(z):
    return z @ A_LIN.T


def Db_lin(z):
    return np.broadcast_to(A_LIN, z.shape[:-1] + (2, 2))


def action(inner, start, end, T, b, Db):
    P = np.vstack([start, inner.reshape(-1, 2), end])
    N = len(P) - 1
    h = T / N
    mid = 0.5 * (P[1:] + P[:-1])
    r = (P[1:] - P[:-1]) / h - b(mid)
    val = 0.5 * h * np.sum(r * r)
    Dr = np.einsum("kji,kj->ki", Db(mid), r)  # Db^T r
    g = np.zeros_like(P)
    g[1:] += r - 0.5 * h * Dr
    g[:-1] += -r - 0.5 * h * Dr
    return val, g[1:-1].ravel()


def initial_path(start, end, N, kind, rng):
    s = np.linspace(0, 1, N + 1)[1:-1, None]
    line = start + s * (end - start)
    bump = np.sin(np.pi * s) * np.array([0.0, 1.0])
    if kind == "line":
        return line
    if kind == "up":
        return line + 0.6 * bump
    if kind == "down":
        return line - 0.6 * bump
    return line + 0.2 * rng.standard_normal(line.shape)


def minimize_action(start, end, T, N, b, Db, kind, rng):
    x0 = initial_path(start, end, N, kind, rng).ravel()
    res = minimize(action, x0, args=(start, end, T, b, Db), jac=True, method="L-BFGS-B",
                   options={"maxiter": 200000, "maxfun": 400000, "ftol": 1e-16, "gtol": 1e-10, "maxcor": 50})
    return res.fun, np.vstack([start, res.x.reshape(-1, 2), end])


def part_a(rng):
    problems = {
        "linear": (np.array([0.0, 0.0]), np.array([1.0, 0.0]), b_lin, Db_lin, 1.0),
        "nonlinear": (np.array([-1.0, 0.0]), np.array([0.0, 0.0]), b_non, Db_non, 0.5),
    }
    out, best = {}, {}
    for name, (s, e, b, Db, V) in problems.items():
        table = []
        for T, N in [(2, 400), (4, 400), (12, 50), (12, 100), (12, 200), (12, 400)]:
            vals = []
            for kind in (["line", "up", "down", "rand"] if (T, N) == (12, 100) else ["line"]):
                v, path = minimize_action(s, e, T, N, b, Db, kind, rng)
                vals.append(v)
            table.append((T, N, min(vals), max(vals) - min(vals)))
            if (T, N) == (12, 400):
                best[name] = path
        out[name] = (V, table)
        if name == "linear":
            exact = V / (1 - np.exp(-4.0))
            e100 = minimize_action(s, e, 2, 100, b, Db, "line", rng)[0] - exact
            e200 = minimize_action(s, e, 2, 200, b, Db, "line", rng)[0] - exact
            print(f"A2' linear T=2: err100={e100:+.3e} err200={e200:+.3e} ratio={e100 / e200:.3f}")
        for T, N, v, spread in table:
            print(f"A {name}: T={T} N={N} I={v:.6f} I-V={v - V:+.2e} spread={spread:.1e}")
    ok = True
    for name, (V, table) in out.items():
        d = {(T, N): v for T, N, v, _ in table}
        ref = V / (1 - np.exp(-24.0)) if name == "linear" else V
        ratio = abs(d[(12, 100)] - ref) / abs(d[(12, 200)] - ref)
        spread = [sp for T, N, _, sp in table if (T, N) == (12, 100)][0]
        a1 = abs(d[(12, 400)] - V) <= 1e-3
        a2 = 3 <= ratio <= 5
        a3 = spread <= 1e-6
        print(f"A {name}: ratio={ratio:.3f} A1={a1} A2={a2} A3={a3}")
        ok &= bool(a1 and a2 and a3)
    for T in (2, 4):
        v = [x for x in out["linear"][1] if x[0] == T][0][2]
        print(f"A linear exact T={T}: {1 / (1 - np.exp(-2 * T)):.6f} got {v:.6f}")
    return ok, out, best


def reference_paths():
    """最安の登り道（c）と、緩和の時間反転（-c）。峠の近くから時間を逆にたどる。"""
    res = {}
    for key, c in (("up", C), ("rev", -C)):
        def rhs(t, z, c=c):
            gx, gy = gradU(z[0], z[1])
            # 登り道 dz/dt = grad U + c J grad U を逆向きにたどる
            return [-(gx - c * gy), -(gy + c * gx)]
        # 峠 (0,0) での登り道の線形化 M = (I + cJ) diag(-1,1)。峠には負の固有値の向きから入る
        M = (np.eye(2) + c * J) @ np.diag([-1.0, 1.0])
        w, v = np.linalg.eig(M)
        u = np.real(v[:, np.argmin(np.real(w))])
        if u[0] > 0:
            u = -u
        sol = solve_ivp(rhs, (0, 30), 1e-6 * u, rtol=1e-10, atol=1e-12, dense_output=True, max_step=0.05)
        t = np.linspace(0, 30, 30001)
        path = sol.sol(t).T
        k = np.argmax(path[:, 0] < -0.5)  # 峠から谷へたどって初めて x=-0.5 を切る点
        x1, x2 = path[k - 1], path[k]
        y = x1[1] + (x2[1] - x1[1]) * (-0.5 - x1[0]) / (x2[0] - x1[0])
        res[key] = (path, float(y))
    return res


def simulate(eps, h, n_walk, target, seed_seq):
    rng = np.random.default_rng(seed_seq)
    z = np.zeros((n_walk, 2))
    z[:, 0] = -1.0
    last = np.full(n_walk, np.nan)  # 直近に x=-0.5 を右向きに横切った点の y
    got = []
    sq = np.sqrt(eps * h)
    total = 0
    step = 0
    t0 = time.time()
    while total < target:
        x = z[:, 0]
        y = z[:, 1]
        gx = x * (x * x - 1.0)
        noise = rng.standard_normal((n_walk, 2))
        nx = x + h * (-gx - C * y) + sq * noise[:, 0]
        ny = y + h * (-y + C * gx) + sq * noise[:, 1]
        up = (x < -0.5) & (nx >= -0.5)
        if up.any():
            frac = (-0.5 - x[up]) / (nx[up] - x[up])
            last[up] = y[up] + frac * (ny[up] - y[up])
        last[nx < -0.5] = np.nan
        z[:, 0], z[:, 1] = nx, ny
        hit = nx >= 0.0
        if hit.any():
            vals = last[hit]
            vals = vals[~np.isnan(vals)]
            got.extend(vals.tolist())
            total += len(vals)
            z[hit, 0] = -1.0
            z[hit, 1] = 0.0
            last[hit] = np.nan
        step += 1
    return np.array(got), step * h, time.time() - t0


def make_figures(best, refs, table_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "pdf.fonttype": 42,
                         "font.family": ["Yu Gothic", "Meiryo", "MS Gothic"],
                         "axes.unicode_minus": False})

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    X, Y = np.meshgrid(np.linspace(-1.45, 0.45, 200), np.linspace(-0.75, 0.75, 160))
    V = 2 * ((X**2 - 1) ** 2 / 4 + Y**2 / 2)
    ax[0].contour(X, Y, V, levels=[0.05, 0.15, 0.3, 0.5, 0.7], colors="0.7", linewidths=0.6)
    up, rev = refs["up"][0], refs["rev"][0]
    ax[0].plot(up[:, 0], up[:, 1], "r-", lw=1.4, label="安い登り道")
    ax[0].plot(rev[:, 0], rev[:, 1], "b:", lw=1.4, label="下る道の時間反転")
    for path, col in ((up, "r"), (rev, "b")):
        # 矢印は谷から峠へ（path は峠から谷へ並んでいる）
        k = int(np.argmax(path[:, 0] < -0.5))
        j = int(np.argmax(path[:, 0] < -0.56))
        ax[0].annotate("", xy=path[k], xytext=path[j],
                       arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.2})
    p = best["nonlinear"]
    ax[0].plot(p[::12, 0], p[::12, 1], "ko", ms=2.2, label="最小化で得た点")
    ax[0].plot([-1, 0], [0, 0], "k+", ms=7)
    ax[0].set_xlim(-1.45, 0.3)
    ax[0].set_ylim(-0.6, 0.9)
    ax[0].set_xlabel("$x_1$")
    ax[0].set_ylabel("$x_2$")
    ax[0].legend(fontsize=7, loc="upper left")
    eps = [r[0] for r in table_rows]
    mean = [r[2] for r in table_rows]
    se = [r[3] for r in table_rows]
    sd = [r[4] for r in table_rows]
    ax[1].errorbar(eps, mean, yerr=sd, fmt="none", ecolor="0.7", capsize=2)
    ax[1].errorbar(eps, mean, yerr=se, fmt="ko", ms=4, capsize=3, label="平均（黒の棒は標準誤差、灰色は標準偏差）")
    ax[1].axhline(refs["up"][1], color="r", lw=1, label="安い登り道")
    ax[1].axhline(refs["rev"][1], color="b", ls=":", lw=1.2, label="下る道の時間反転")
    ax[1].set_ylim(-0.52, 0.58)
    ax[1].set_xlim(0.05, 0.17)
    ax[1].set_xlabel(r"$\varepsilon$")
    ax[1].set_ylabel("$x_1=-0.5$ での $x_2$")
    ax[1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "ch18_num.pdf")
    plt.close(fig)

    # 二重井戸の相図（1次元、a=1）
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.linspace(-1.55, 1.55, 300)
    p = np.linspace(-0.95, 0.95, 240)
    X, P = np.meshgrid(x, p)
    b = X - X**3
    H = b * P + 0.5 * P**2
    ax.streamplot(X, P, b + P, -(1 - 3 * X**2) * P, color="0.65", density=0.9, linewidth=0.6, arrowsize=0.7)
    ax.contour(X, P, H, levels=[-0.05, 0.05], colors="0.35", linewidths=0.6, linestyles="dashed")
    ax.plot(x, 0 * x, "b-", lw=1.8)
    mask = np.abs(2 * (x - x**3)) <= 0.95
    ax.plot(x[mask], -2 * (x - x**3)[mask], "r-", lw=1.8)
    ax.plot([-1, 0, 1], [0, 0, 0], "ko", ms=4)
    # 太い線の上の向き。p=0 では dx/dt=b、p=-2b では dx/dt=-b
    for xc, curve, col in [(u, c, k) for c, k, us in (("zero", "b", (-1.3, -0.5, 0.5, 1.3)),
                                                      ("climb", "r", (-1.14, -0.5, 0.5, 1.14)))
                           for u in us]:
        f = (lambda s: 0.0) if curve == "zero" else (lambda s: -2 * (s - s**3))
        d = np.sign(xc - xc**3) * (1 if curve == "zero" else -1) * 0.04
        ax.annotate("", xy=(xc + d, f(xc + d)), xytext=(xc - d, f(xc - d)), zorder=5,
                    arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.5, "mutation_scale": 13,
                                "shrinkA": 0, "shrinkB": 0})
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
    ax.text(-0.2, 0.62, "$p=-2b(x)$", color="r", bbox=box, zorder=6)
    ax.text(1.17, -0.14, "$p=0$", color="b", bbox=box, zorder=6)
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-0.95, 0.95)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$p$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch18_phase.pdf")
    plt.close(fig)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    refs = reference_paths()
    y_up, y_rev = refs["up"][1], refs["rev"][1]
    print(f"y_up={y_up:.4f} y_rev={y_rev:.4f}")
    rows = []
    seqs = np.random.SeedSequence(SEED).spawn(4)
    conds = [(0.15, 0.01, 4000), (0.10, 0.01, 4000), (0.07, 0.01, 1600), (0.10, 0.005, 4000)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        fa = pool.submit(part_a, rng)
        fs = [pool.submit(simulate, eps, h, 2000, target, ss) for (eps, h, target), ss in zip(conds, seqs)]
        ok_a, out, best = fa.result()
        for (eps, h, _), f in zip(conds, fs):
            ys, simt, wall = f.result()
            m, sd = ys.mean(), ys.std(ddof=1)
            se = sd / np.sqrt(len(ys))
            rows.append((eps, h, m, se, sd, len(ys)))
            print(f"B eps={eps} h={h} n={len(ys)} mean={m:.4f} se={se:.4f} sd={sd:.4f} wall={wall:.0f}s")
    main_rows = [r for r in rows if r[1] == 0.01]
    b_a = all(abs(r[2] - y_up) < abs(r[2] - y_rev) for r in main_rows)
    b_b = abs(main_rows[2][2] - y_up) < abs(main_rows[0][2] - y_up)
    b_c = all(r[3] <= 0.1 * abs(y_up - y_rev) for r in main_rows)
    print(f"B(a)={b_a} B(b)={b_b} B(c)={b_c}")
    make_figures(best, refs, [(r[0], r[1], r[2], r[3], r[4]) for r in main_rows])
    print(f"total {time.time() - t0:.0f}s  A={ok_a}")
    if not (ok_a and b_a and b_b and b_c):
        sys.exit(1)


if __name__ == "__main__":
    main()
