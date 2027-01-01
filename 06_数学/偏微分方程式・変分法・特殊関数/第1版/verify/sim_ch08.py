"""第8章の数値実験。使い方: python sim_ch08.py （figs/ch08_sim.pdf も作る）

以下の離散化と合否の基準は、結果を見る前に書いて固定した（2026-12-25）。

実験1（波面の速度。乱数なし）
  u_t = u_xx + u(1-u)、[0, 400]、両端はノイマン条件。初期値は x<10 で 1、それ以外は 0。
  中心差分 dx=0.1、陽的オイラー dt=0.001。水準 1/2 の位置 m(t) を線形補間で求め、
  速度 v = (m(160)-m(80))/80 を見る。
  予想: 2 - 1.5*log(2)/80 + (c_disc - 2)。c_disc は差分式の線形化の最小速度で、先に計算する。
  合格: |v - 予想| <= 0.004 かつ v < 1.994（極限の速度 2 と区別できる）。

実験2（チューリング不安定性。乱数あり）
  シュナーケンベルク系 a=0.1, b=0.9, d=40、[0, 100*pi]、ノイマン条件。
  セル中心の差分 dx=100*pi/628、拡散は陰的、反応は陽的の1次の時間刻み dt=0.002。
  初期値は定常状態に、各点独立な平均0・標準偏差1e-4の正規乱数を u, v の両方に加える。
  シードは 20261225, 1, 2。各シードで100本。
  基準A（離散化の誤差）: 差分式の線形化で最も速く伸びる波数 k_disc と理論値 k* の相対差が 1% 以下。
  基準B（線形の段階 t=15）: u-u* の余弦係数の2乗を重みにした平均波数の、100本の平均が、
    差分式の線形化から計算した値と 3*SE + 0.002 以内（SE は本ごとの平均波数の標準誤差）。
    3つのシードのすべてで満たすこと。
  t=200 の模様の波長は記録するだけで、合否を付けない（線形理論は予言しないため）。

追記（2026-12-26）：最初の版は10分を超えても終わらなかったので、本をまとめて分けて複数のプロセスで
動かすようにした。乱数は分ける前に一度に作るので、初期値は分けない場合と同じになる。
合否を付ける実験の式、刻み、本数、シード、基準は変えていない。合否を付けない t=200 の記録だけは、
時間刻みを 0.002 から 0.01 に広げた。

追記（2026-12-26、検証の指摘を受けて。以下の2つは実行の前に書いた）:
実験1 の刻みを3段階にする
  (dx, dt) = (0.2, 0.004), (0.1, 0.001), (0.05, 0.00025)。dt/dx^2 = 0.1 に固定するので、
  c_disc - 2 も速度の離散化の誤差も dx の2次を期待する。[80,160] の速度 v1, v2, v3 から
  p = log2((v1-v2)/(v2-v3)) を求め、1.8 <= p <= 2.2 なら合格。
失敗例
  dx=0.1, dt=0.0055（陽的解法の安定の目安 dt <= dx^2/2 = 0.005 を超える）を同じ初期値で解き、
  max|u| > 2 となる最初の時刻を記録する。t=20 までに起これば確認とする。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.fft import dct, idct

HERE = pathlib.Path(__file__).resolve().parent

# ---------- 実験1 ----------
LEVELS = [(0.2, 0.004), (0.1, 0.001), (0.05, 0.00025)]
DX_BAD, DT_BAD = 0.1, 0.0055


def step_fkpp(u, r, dt):
    lap = np.empty_like(u)
    lap[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
    lap[0] = 2 * (u[1] - u[0])
    lap[-1] = 2 * (u[-2] - u[-1])
    u += r * lap + dt * u * (1 - u)


def front(level):
    dx, dt = level
    lam = np.linspace(0.5, 2.0, 150001)
    c_disc = float(np.min(np.log1p(dt * (2 * (np.cosh(lam * dx) - 1) / dx**2 + 1)) / (lam * dt)))
    x = np.arange(0, 400 + dx / 2, dx)
    u = (x < 10 - dx / 4).astype(float)
    r = dt / dx**2
    per10 = round(10 / dt)
    pos = {}
    for n in range(1, 16 * per10 + 1):
        step_fkpp(u, r, dt)
        if n % (2 * per10) == 0:
            i = int(np.argmax(u < 0.5))
            pos[10 * n // per10] = float(x[i - 1] + dx * (u[i - 1] - 0.5) / (u[i - 1] - u[i]))
    return c_disc, pos


def failure():
    x = np.arange(0, 400 + DX_BAD / 2, DX_BAD)
    u = (x < 10 - DX_BAD / 4).astype(float)
    r = DT_BAD / DX_BAD**2
    n = 0
    while np.abs(u).max() <= 2 and n * DT_BAD < 20:
        step_fkpp(u, r, DT_BAD)
        n += 1
    t_bad, big = n * DT_BAD, float(np.abs(u).max())
    # 同じ時刻を安定な刻み dt=0.001 で解いたもの（図の比較用）
    v = (x < 10 - DX_BAD / 4).astype(float)
    for _ in range(round(t_bad / 0.001)):
        step_fkpp(v, 0.001 / DX_BAD**2, 0.001)
    s = x <= 20
    return t_bad, big, x[s], u[s], v[s]


def report_exp1(results, bad):
    vs_ = []
    for (dx, dt), (c_disc, pos) in zip(LEVELS, results):
        v = (pos[160] - pos[80]) / 80
        vs_.append(v)
        print(f"dx={dx} dt={dt} c_disc-2={c_disc-2:.6f} v[80,160]={v:.6f} "
              f"pred={2-1.5*math.log(2)/80+(c_disc-2):.6f}")
    c_disc, pos = results[1]
    for a, b in [(20, 40), (40, 80), (80, 160)]:
        print(f"  [{a},{b}] v={(pos[b]-pos[a])/(b-a):.4f} pred={2-1.5*math.log(b/a)/(b-a)+(c_disc-2):.4f}")
    v = vs_[1]
    ok1 = abs(v - (2 - 1.5 * math.log(2) / 80 + (c_disc - 2))) <= 0.004 and v < 1.994
    print("exp1", "PASS" if ok1 else "FAIL")
    p = math.log2((vs_[0] - vs_[1]) / (vs_[1] - vs_[2]))
    cd = [c for c, _ in results]
    okp = 1.8 <= p <= 2.2
    print(f"order p={p:.3f} (c_disc: {math.log2((cd[0]-cd[1])/(cd[1]-cd[2])):.3f}) diffs={vs_[0]-vs_[1]:.2e},{vs_[1]-vs_[2]:.2e}",
          "PASS" if okp else "FAIL")
    okf = bad[1] > 2
    print(f"failure dt={DT_BAD}: max|u|={bad[1]:.2f} at t={bad[0]:.3f}", "OK" if okf else "NOT REPRODUCED")
    return ok1 and okp and okf


# ---------- 実験2 ----------
a0, b0, d = 0.1, 0.9, 40.0
us, vs = a0 + b0, b0 / (a0 + b0) ** 2
fu, fv, gu, gv = -1 + 2 * us * vs, us**2, -2 * us * vs, -(us**2)
L, N = 100 * math.pi, 628
h = L / N
m = np.arange(N)
k = m * math.pi / L
mu = 4 / h**2 * np.sin(m * math.pi / (2 * N)) ** 2
kstar = math.sqrt(((d + 1) * math.sqrt(-fv * gu / d) - (fu - gv)) / (d - 1))
DT = 0.002
J = np.array([[fu, fv], [gu, gv]])
M = np.stack([np.diag([1 / (1 + DT * q), 1 / (1 + DT * d * q)]) @ (np.eye(2) + DT * J) for q in mu])
rho = np.max(np.abs(np.linalg.eigvals(M)), axis=1)
kdisc = k[1 + int(np.argmax(rho[1:]))]
# k_disc は格子の波数なので、放物線で補間する
i = 1 + int(np.argmax(rho[1:]))
y0, y1, y2 = rho[i - 1], rho[i], rho[i + 1]
kdisc = k[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (math.pi / L)
okA = abs(kdisc - kstar) / kstar <= 0.01
n15 = round(15 / DT)
P = np.linalg.matrix_power  # 全モードをまとめて累乗する
Mn = P(M, n15)
lin = Mn[:, 0, 0] ** 2 + Mn[:, 0, 1] ** 2
lin[0] = 0
kbar_lin = float((k * lin).sum() / lin.sum())


def evolve(args):
    U, V, T_end, step = args
    du, dv = 1 / (1 + step * mu), 1 / (1 + step * d * mu)
    for _ in range(round(T_end / step)):
        r2 = U * U * V
        U = idct(dct(U + step * (a0 - U + r2), norm="ortho", axis=1) * du, norm="ortho", axis=1)
        V = idct(dct(V + step * (b0 - r2), norm="ortho", axis=1) * dv, norm="ortho", axis=1)
    return U, V


def run(pool, seed, reps, T_end, chunk, step=DT):
    rng = np.random.default_rng(seed)
    U = us + 1e-4 * rng.standard_normal((reps, N))
    V = vs + 1e-4 * rng.standard_normal((reps, N))
    jobs = [(U[i:i + chunk], V[i:i + chunk], T_end, step) for i in range(0, reps, chunk)]
    out = list(pool.map(evolve, jobs))
    return np.vstack([o[0] for o in out]), np.vstack([o[1] for o in out])


def main():
    pool = ProcessPoolExecutor(max_workers=12)
    f1 = [pool.submit(front, lv) for lv in LEVELS]
    fbad = pool.submit(failure)
    okB = True
    spec = np.zeros(N)
    for seed in (20261225, 1, 2):
        U, _ = run(pool, seed, 100, 15, 10)
        A = dct(U - us, norm="ortho", axis=1) ** 2
        A[:, 0] = 0
        kb = (A * k).sum(axis=1) / A.sum(axis=1)
        mean, se = float(kb.mean()), float(kb.std(ddof=1) / math.sqrt(len(kb)))
        ok = abs(mean - kbar_lin) <= 3 * se + 0.002
        okB &= ok
        spec += A.mean(axis=0) / 3
        print(f"seed={seed} kbar={mean:.5f} se={se:.5f} lin={kbar_lin:.5f} max|u-1|={np.abs(U-us).max():.3f}", ok)
    print("exp2B", "PASS" if okB else "FAIL")

    U, _ = run(pool, 20261225, 20, 200, 2, step=0.01)
    A = np.abs(dct(U - U.mean(axis=1, keepdims=True), norm="ortho", axis=1))
    kp = k[np.argmax(A, axis=1)]
    print(f"t=200: peak k median={np.median(kp):.3f} range=({kp.min():.3f},{kp.max():.3f}) "
          f"wavelength median={2*math.pi/np.median(kp):.2f} u range=({U.min():.3f},{U.max():.3f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic", "sans-serif"], "mathtext.fontset": "cm",
                         "pdf.fonttype": 42})
    bad = fbad.result()
    fig = plt.figure(figsize=(7.2, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    sel = k <= 1.2
    ax[0].plot(k[sel], spec[sel] / lin.max() / (spec.sum() / lin.sum()), lw=0.8, label="数値（3シードの平均）")
    ax[0].plot(k[sel], lin[sel] / lin.max(), lw=1.4, color="k", label="線形理論")
    ax[0].axvline(kstar, ls="--", color="gray", lw=0.8)
    ax[0].set_xlabel("波数 $k$")
    ax[0].set_ylabel("$t=15$ の強さ（規格化）")
    ax[0].legend(fontsize=7, frameon=False)
    xs = (np.arange(N) + 0.5) * h
    s2 = xs <= 100
    ax[1].plot(xs[s2], U[0][s2], lw=0.9)
    ax[1].set_xlabel("$x$")
    ax[1].set_ylabel("$t=200$ の $u$")
    t_bad, _, xb, ub, vb = bad
    ax[2].plot(xb, ub, lw=0.8, color="tab:red", label=r"$\Delta t=0.0055$（不安定）")
    ax[2].plot(xb, vb, lw=1.4, color="k", label=r"$\Delta t=0.001$")
    ax[2].set_xlabel("$x$")
    ax[2].set_ylabel(f"$t={t_bad:.2f}$ の $u$")
    ax[2].legend(fontsize=7, frameon=False)
    fig.savefig(HERE.parent / "figs" / "ch08_sim.pdf", metadata={"CreationDate": None})
    ok1 = report_exp1([f.result() for f in f1], bad)
    pool.shutdown()
    if not (ok1 and okA and okB):
        sys.exit(1)


if __name__ == "__main__":
    print(f"numpy {np.__version__}, scipy {scipy.__version__}, python {sys.version.split()[0]}")
    print(f"kstar={kstar:.5f} kdisc={kdisc:.5f} exp2A", "PASS" if okA else "FAIL")
    main()
