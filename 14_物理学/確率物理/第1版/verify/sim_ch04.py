"""第4章の乱数実験（位置の度数分布からのポテンシャルの復元、露光、回転する力の流れ）と図。

基準（実行前に固定。結果を見て変えない）:
  A 二重井戸 U/kT = 2 (x^2-1)^2, D = 1。粒子 4000 個を厳密な定常分布から出発させ、
    オイラー・丸山法（刻み 0.001）で時間 25 まで進め、0.25 ごとに位置を記録（計100回）。
    区間 [-0.1,0.1] と [±0.9, ±1.1] の度数から作る障壁の推定値を、同じ区間の厳密な確率から作る値と比べる。
    合格: |差| <= 3 SE + 0.02（SE は粒子を 20 組に分けた標準誤差。0.02 は時間刻みの偏りの余裕）。
    シード 401, 402, 403。
  B 露光: OU（theta=1, 幅1）を露光時間 0.5 の間平均した位置の分散。予言 2(u-1+e^-u)/u^2（u=0.5）。
    独立な 200000 枚。露光内は 100 分割の厳密な推移の台形平均。
    合格: |差| <= 3 SE + 1e-4。シード 411, 412, 413。
  C 回転: theta=1, 幅1, 間隔 0.1, c = 0 と 0.5。2000 本 × 500 歩の厳密な推移。
    面積の速さ (x_k y_{k+1} - y_k x_{k+1})/(2 間隔) の平均を、予言 e^{-theta h} sin(c theta h)/h と比べる。
    合格: |差| <= 3 SE（SE は道ごとの平均の標準誤差）。位置の2乗の平均（予言1）も |差| <= 3 SE。
    シード 421, 422, 423。
どれか1つでも不合格なら終了コード 1。
"""
import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42,
                     "font.size": 9, "axes.unicode_minus": False})
ok = True


def judge(name, est, pred, se, extra=0.0):
    global ok
    passed = abs(est - pred) <= 3 * se + extra
    ok &= bool(passed)
    print(f"{name}: est={est:.5f} pred={pred:.5f} SE={se:.5f} {'PASS' if passed else 'FAIL'}")


# ---------- A: 二重井戸 ----------
def U(x):
    return 2 * (x * x - 1) ** 2


grid = np.linspace(-3, 3, 600001)
w = np.exp(-U(grid))
cdf = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)])
cdf /= cdf[-1]


def prob(lo, hi):
    return np.interp(hi, grid, cdf) - np.interp(lo, grid, cdf)


exact = -np.log(prob(-0.1, 0.1) / ((prob(0.9, 1.1) + prob(-1.1, -0.9)) / 2))


def barrier(x):
    c = np.count_nonzero(np.abs(x) <= 0.1)
    s = np.count_nonzero((np.abs(x) >= 0.9) & (np.abs(x) <= 1.1)) / 2
    return -np.log(c / s)


first = None
for seed in (401, 402, 403):
    rng = np.random.default_rng(seed)
    x = np.interp(rng.random(4000), cdf, grid)
    rec = np.empty((100, 4000))
    h = 1e-3
    for k in range(100):
        for _ in range(250):
            x += -8 * x * (x * x - 1) * h + np.sqrt(2 * h) * rng.standard_normal(4000)
        rec[k] = x
    groups = np.array([barrier(rec[:, i::20]) for i in range(20)])
    judge(f"A barrier seed={seed}", barrier(rec), exact, groups.std(ddof=1) / np.sqrt(20), 0.02)
    if first is None:
        first = rec.ravel()

hist, edges = np.histogram(first, bins=40, range=(-2, 2), density=True)
mid = (edges[1:] + edges[:-1]) / 2
m = hist > 0
rec_u = -np.log(hist[m])
rec_u += U(1.05) - np.interp(1.05, mid[m], rec_u)
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4))
ax[0].bar(mid, hist, width=0.1, color="#9db8d6", label="度数（模擬）")
ax[0].plot(grid, w / (np.sum(w) * (grid[1] - grid[0])), "k", lw=1, label="厳密な密度")
ax[0].set_xlim(-2, 2)
ax[0].set_ylim(0, 1.05)
ax[0].set_xlabel("位置 x")
ax[0].set_ylabel("密度")
ax[0].legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
ax[1].plot(grid, U(grid), "k", lw=1, label=r"与えた $U/(k_{\mathrm{B}}T)$")
ax[1].plot(mid[m], rec_u, "o", ms=3, color="#b35c00", label="-log(度数)+定数")
ax[1].set_xlim(-1.8, 1.8)
ax[1].set_ylim(-0.5, 8)
ax[1].set_xlabel("位置 x")
ax[1].set_ylabel(r"$U/(k_{\mathrm{B}}T)$")
ax[1].legend(frameon=False, fontsize=7, loc="upper center")
fig.tight_layout()
fig.savefig(FIGS / "fig04_recover.pdf")
plt.close(fig)

# ---------- B: 露光 ----------
u = 0.5
pred = 2 * (u - 1 + np.exp(-u)) / u ** 2
for seed in (411, 412, 413):
    rng = np.random.default_rng(seed)
    n, sub = 200000, 100
    r = np.exp(-u / sub)
    s = np.sqrt(1 - r * r)
    x = rng.standard_normal(n)
    acc = x / 2
    for k in range(sub):
        x = r * x + s * rng.standard_normal(n)
        acc += x if k < sub - 1 else x / 2
    y2 = (acc / sub) ** 2
    judge(f"B exposure seed={seed}", y2.mean(), pred, y2.std(ddof=1) / np.sqrt(n), 1e-4)

# ---------- C: 回転 ----------
theta, h = 1.0, 0.1
r = np.exp(-theta * h)
s = np.sqrt(1 - r * r)
panels = {}
for c in (0.0, 0.5):
    pred = r * np.sin(c * theta * h) / h
    co, si = np.cos(c * theta * h), np.sin(c * theta * h)
    for seed in (421, 422, 423):
        rng = np.random.default_rng(seed)
        n, steps = 2000, 500
        path = np.empty((steps + 1, n, 2))
        path[0] = rng.standard_normal((n, 2))
        for k in range(steps):
            a, b = path[k, :, 0], path[k, :, 1]
            path[k + 1, :, 0] = r * (co * a - si * b)
            path[k + 1, :, 1] = r * (si * a + co * b)
            path[k + 1] += s * rng.standard_normal((n, 2))
        x0, x1 = path[:-1], path[1:]
        area = (x0[..., 0] * x1[..., 1] - x0[..., 1] * x1[..., 0]).mean(axis=0) / (2 * h)
        judge(f"C area c={c} seed={seed}", area.mean(), pred, area.std(ddof=1) / np.sqrt(n))
        x2 = (x0[..., 0] ** 2).mean(axis=0)
        judge(f"C x^2  c={c} seed={seed}", x2.mean(), 1.0, x2.std(ddof=1) / np.sqrt(n))
        if seed == 421:
            panels[c] = (((x0 + x1) / 2).reshape(-1, 2), ((x1 - x0) / h).reshape(-1, 2))

fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.0))
edges = np.linspace(-2.5, 2.5, 11)
centers = (edges[1:] + edges[:-1]) / 2
for axi, c in zip(ax, (0.0, 0.5)):
    pos, vel = panels[c]
    ix = np.digitize(pos[:, 0], edges) - 1
    iy = np.digitize(pos[:, 1], edges) - 1
    inside = (ix >= 0) & (ix < 10) & (iy >= 0) & (iy < 10)
    idx = ix[inside] * 10 + iy[inside]
    total = len(pos)
    cell = (edges[1] - edges[0]) ** 2
    # 流れ J = （区画に中点がある歩の変位の和）/（全歩数 × 間隔 × 区画の面積）
    Jx = np.bincount(idx, weights=vel[inside, 0], minlength=100) / total / cell
    Jy = np.bincount(idx, weights=vel[inside, 1], minlength=100) / total / cell
    X, Y = np.meshgrid(centers, centers, indexing="ij")
    axi.quiver(X, Y, Jx.reshape(10, 10), Jy.reshape(10, 10), scale=0.7, width=0.005, color="#1f4e79")
    t = np.linspace(0, 2 * np.pi, 200)
    for rad in (1, 2):
        axi.plot(rad * np.cos(t), rad * np.sin(t), color="#aaaaaa", lw=0.6, ls="--")
    axi.set_aspect("equal")
    axi.set_xlim(-2.6, 2.6)
    axi.set_ylim(-2.6, 2.6)
    axi.set_title(f"c = {c}")
    axi.set_xlabel("x")
ax[0].set_ylabel("y")
fig.tight_layout()
fig.savefig(FIGS / "fig04_flow.pdf")
plt.close(fig)

print("ALL PASS" if ok else "SOME FAILED", "exact barrier", round(float(exact), 5))
sys.exit(0 if ok else 1)
