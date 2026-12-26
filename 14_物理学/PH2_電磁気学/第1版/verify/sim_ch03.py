"""PH2 第3章の数値実験 F1（反復法）と F2（ランダムウォーク）。

問題：正方形 [0,1]^2 のラプラス方程式。上の辺の値 g(x)=4x(1-x)、ほかの辺 0。1辺を N 分割、5点差分。

理論値：ヤコビ法の反復行列のスペクトル半径 cos(pi/N)、市松順のガウス・ザイデル法 cos(pi/N)^2、
SOR 法は omega* = 2/(1+sin(pi/N)) で omega*-1。

実行の前に決めた合格の基準（結果を見てから変えない）:
  (i)   N=16,32,64。最大ノルムの誤差（差分方程式の直接解との差）が初めの 1e-4 倍を下回った回から 20 回で、
        1回あたりの縮み q=(e_{k+20}/e_k)^(1/20) を測る。(1-q)/(1-理論値) が、ヤコビと GS で [0.98,1.02]、
        SOR で [0.7,1.3]（固有値が重なり誤差が k q^k のように減るので広くする）。
  (ii)  失敗例：N=32、omega=2.05 の SOR は、200 回で誤差が初めの 100 倍を超える。
  (iii) 級数解との最大誤差の収束次数（N=8,16,32,64 の隣どうし）が [1.8,2.2]。
  (iv)  F2：N=16 の中心。シード3個、M=100,400,1600,6400 で各200組。全歩行者の平均と差分解の差が
        4 標準誤差以内。二乗平均誤差の M についての両対数の傾きが [-0.6,-0.4]。
失敗したら非0で終わる。シードは SeedSequence(20261226).spawn(3)。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

SEED = 20261226


def g(x):
    return 4 * x * (1 - x)


def boundary(N):
    u = np.zeros((N + 1, N + 1))  # u[j, i]: y=j/N, x=i/N
    u[N, :] = g(np.arange(N + 1) / N)
    return u


def direct(N):
    m = N - 1
    I = sp.identity(m)
    T = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(m, m))
    A = sp.kron(I, T) + sp.kron(T, I)
    rhs = np.zeros((m, m))
    rhs[-1, :] = g(np.arange(1, N) / N)
    u = boundary(N)
    u[1:N, 1:N] = spl.spsolve(A.tocsc(), rhs.ravel()).reshape(m, m)
    return u


def nb(u):
    return 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])


def sweep(u, method, omega, masks):
    if method == "J":
        u[1:-1, 1:-1] = nb(u)
    else:
        for mk in masks:
            inner = u[1:-1, 1:-1]
            inner[mk] += omega * (nb(u)[mk] - inner[mk])


def history(N, method, omega, nit_max, ref):
    u = boundary(N)
    jj, ii = np.indices((N - 1, N - 1))
    masks = [(ii + jj) % 2 == 0, (ii + jj) % 2 == 1]
    err = [np.max(abs(u - ref))]
    for _ in range(nit_max):
        sweep(u, method, omega, masks)
        err.append(np.max(abs(u - ref)))
        if err[-1] < 1e-10 * err[0] or err[-1] > 1e6 * err[0]:
            break
    return np.array(err)


def series(N):
    x = np.arange(N + 1) / N
    X, Y = np.meshgrid(x, x)
    s = np.zeros_like(X)
    for m in range(1, 400, 2):
        k = m * np.pi
        s += 32 / k**3 * np.sin(k * X) * np.exp(k * (Y - 1)) * (1 - np.exp(-2 * k * Y)) / (1 - np.exp(-2 * k))
    return s


def walk(N, M, rng):
    """中心から M 本。出口の境界値の配列を返す。"""
    x = np.full(M, N // 2)
    y = np.full(M, N // 2)
    out = np.zeros(M)
    ids = np.arange(M)
    dx = np.array([1, -1, 0, 0])
    dy = np.array([0, 0, 1, -1])
    while ids.size:
        d = rng.integers(0, 4, ids.size)
        x += dx[d]
        y += dy[d]
        done = (x == 0) | (x == N) | (y == 0) | (y == N)
        if done.any():
            top = done & (y == N)
            out[ids[top]] = g(x[top] / N)
            keep = ~done
            ids, x, y = ids[keep], x[keep], y[keep]
    return out


ok = True
res = {}
hist32 = {}
for N in (16, 32, 64):
    ref = direct(N)
    c = np.cos(np.pi / N)
    om = 2 / (1 + np.sin(np.pi / N))
    for name, method, omega, th, lo, hi in (("J", "J", 1.0, c, 0.98, 1.02), ("G", "S", 1.0, c * c, 0.98, 1.02),
                                            ("S", "S", om, om - 1, 0.7, 1.3)):
        err = history(N, method, omega, 40000, ref)
        k = int(np.argmax(err < 1e-4 * err[0]))
        q = (err[k + 20] / err[k]) ** (1 / 20)
        ratio = (1 - q) / (1 - th)
        res[name, N] = (q, th, ratio, k)
        passed = lo <= ratio <= hi
        ok &= passed
        print(f"N={N} {name}: q={q:.6f} theory={th:.6f} (1-q)/(1-th)={ratio:.3f} k0={k} {'PASS' if passed else 'FAIL'}")
        if N == 32:
            hist32[name] = err
ref32 = direct(32)
bad = history(32, "S", 2.05, 200, ref32)
print(f"omega=2.05: err_end/err0={bad[-1] / bad[0]:.3g} steps={len(bad) - 1}")
ok &= bad[-1] > 100 * bad[0]
errs = {N: np.max(abs(direct(N) - series(N))) for N in (8, 16, 32, 64)}
orders = [np.log2(errs[N] / errs[2 * N]) for N in (8, 16, 32)]
print("disc errors", {N: f"{v:.3e}" for N, v in errs.items()}, "orders", [f"{o:.3f}" for o in orders])
ok &= all(1.8 <= o <= 2.2 for o in orders)

N = 16
uh = direct(N)[N // 2, N // 2]
Ms = [100, 400, 1600, 6400]
rms_all = []
for s, ss in enumerate(np.random.SeedSequence(SEED).spawn(3)):
    rng = np.random.default_rng(ss)
    everything, rms = [], []
    for M in Ms:
        vals = walk(N, M * 200, rng)
        everything.append(vals)
        means = vals.reshape(200, M).mean(axis=1)
        rms.append(np.sqrt(np.mean((means - uh) ** 2)))
    allv = np.concatenate(everything)
    se = allv.std(ddof=1) / np.sqrt(allv.size)
    slope = np.polyfit(np.log(Ms), np.log(rms), 1)[0]
    passed = abs(allv.mean() - uh) <= 4 * se and -0.6 <= slope <= -0.4
    ok &= passed
    rms_all.append(rms)
    print(f"seed#{s}: mean={allv.mean():.5f} u_h={uh:.5f} diff/SE={(allv.mean() - uh) / se:.2f} SE={se:.2e} "
          f"slope={slope:.3f} sd={allv.std():.4f} {'PASS' if passed else 'FAIL'}")

figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
figs.mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for name, lab in (("J", "Jacobi"), ("G", "Gauss-Seidel"), ("S", "SOR")):
    ax[0].semilogy(hist32[name][:1500], label=lab)
ax[0].set_xlabel("iteration")
ax[0].set_ylabel("max error")
ax[0].legend(fontsize=8)
for s, rms in enumerate(rms_all):
    ax[1].loglog(Ms, rms, "o-", label=f"seed {s + 1}", ms=4)
ax[1].loglog(Ms, rms_all[0][0] * np.sqrt(Ms[0] / np.array(Ms)), "k--", lw=1)
ax[1].set_xlabel("M")
ax[1].set_ylabel("RMS error")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(figs / "ch03_num.pdf")
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
