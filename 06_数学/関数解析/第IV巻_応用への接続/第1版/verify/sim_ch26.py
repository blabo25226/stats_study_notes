"""第26章の数値実験と図。合否の基準は実行の前に下に書いて固定した（結果を見て変えない）。

対象: (0,1) の確率熱方程式 du = u_xx dt + dW の定常の2次モーメント E||u||^2 = 1/12。
 (i)  固有関数の打ち切り N = 8, 32, 128。厳密値 S_N = sum_{k<=N} 1/(2 k^2 pi^2)。
      時刻 T=1 の厳密な分布から直接標本をとる。
 (ii) 内点 M = 7, 15, 31 の差分法（格子のノイズに dx^{-1/2} を掛ける）。後退オイラー法、
      dt=2e-3、T=1。定常の値の厳密値は V_dt = sum_k 1/(mu_k (2 + dt mu_k))、
      mu_k は差分行列の固有値。ノルムは dx * sum u_i^2。
 負の対照: dx^{-1/2} を掛け忘れる。厳密値は dx * V_dt。
シード 26001, 26002, 26003（SeedSequence(seed).spawn で各条件に独立な流れ）。
各シード・各条件の反復数 R = 2000。
合格の基準:
  C1 シードと条件ごとに |推定 - 厳密値| <= z SE。比較の数 k=27（打ち切り9、差分9、負の対照9）、
     z は両側確率 0.005/k の正規の点。
  C2 3つのシードをまとめた推定の SE が、厳密値の 2% 以下（分解能）。
  C3 乱数を使わない検査: 差分行列の固有値から計算した連続時間の定常値が (1-dx^2)/12 と 1e-12 で一致。
  C4 負の対照は、まとめた推定が 1/12 の半分より小さく、正しい厳密値 V_dt から 10 SE 以上離れ、
     M を増やすと減る。
失敗条件（誤った結論になる読み方）: 時間刻みが粗いと後退オイラー法の値は小さく出る
  （M=31, dt=0.02 の厳密値を別に表示する）。これは空間の誤差ではない。
"""
import pathlib
import sys
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"], "pdf.fonttype": 42,
                     "axes.unicode_minus": False, "font.size": 9})
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
print("python", sys.version.split()[0], "numpy", np.__version__)
fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


SEEDS = [26001, 26002, 26003]
R = 2000
DT, T = 2e-3, 1.0
NS, MS = [8, 32, 128], [7, 15, 31]
Z = NormalDist().inv_cdf(1 - 0.005 / (2 * 27))


def fd(M):
    dx = 1.0 / (M + 1)
    lap = (np.eye(M, k=1) + np.eye(M, k=-1) - 2 * np.eye(M)) / dx**2
    return dx, lap, np.linalg.eigvalsh(-lap)


def v_dt(M, dt):
    _, _, mu = fd(M)
    return float(np.sum(1.0 / (mu * (2 + dt * mu))))


def spectral(N, rng):
    mu = (np.arange(1, N + 1) * np.pi) ** 2
    sd = np.sqrt((1 - np.exp(-2 * mu * T)) / (2 * mu))
    x = rng.standard_normal((R, N)) * sd
    return np.sum(x**2, axis=1)


def scheme(M, rng, forget):
    dx, lap, _ = fd(M)
    Ainv = np.linalg.inv(np.eye(M) - DT * lap)  # 対称
    amp = np.sqrt(DT) if forget else np.sqrt(DT / dx)
    u = np.zeros((R, M))
    for _ in range(int(round(T / DT))):
        u = (u + amp * rng.standard_normal((R, M))) @ Ainv
    return dx * np.sum(u**2, axis=1)


# C3
for M in MS + [63, 255]:
    dx, _, mu = fd(M)
    check(f"C3 M={M}", abs(np.sum(1 / (2 * mu)) - (1 - dx**2) / 12) < 1e-12)

# C1, C2, C4
conds = ([("spec", N) for N in NS] + [("fd", M) for M in MS] + [("neg", M) for M in MS])
data = {c: [] for c in conds}
for seed in SEEDS:
    streams = np.random.SeedSequence(seed).spawn(len(conds))
    for (kind, n), ss in zip(conds, streams):
        rng = np.random.default_rng(ss)
        s = spectral(n, rng) if kind == "spec" else scheme(n, rng, kind == "neg")
        data[(kind, n)].append(s)


def theory(kind, n):
    if kind == "spec":
        return float(np.sum(1 / (2 * (np.arange(1, n + 1) * np.pi) ** 2)))
    v = v_dt(n, DT)
    return v if kind == "fd" else v / (n + 1)


pooled = {}
print(f"z = {Z:.3f}")
for kind, n in conds:
    th = theory(kind, n)
    for seed, s in zip(SEEDS, data[(kind, n)]):
        m, se = s.mean(), s.std(ddof=1) / np.sqrt(len(s))
        print(f"  {kind:4s} n={n:3d} seed={seed} est={m:.6f} th={th:.6f} (est-th)/se={(m - th) / se:+.2f}")
        check(f"C1 {kind} {n} {seed}", abs(m - th) <= Z * se)
    s = np.concatenate(data[(kind, n)])
    m, se = s.mean(), s.std(ddof=1) / np.sqrt(len(s))
    pooled[(kind, n)] = (m, se, th)
    print(f"  {kind:4s} n={n:3d} pooled est={m:.6f} se={se:.6f} se/th={se / th:.4f}")
    check(f"C2 {kind} {n}", se <= 0.02 * th)
for M in MS:
    m, se, _ = pooled[("neg", M)]
    check(f"C4 neg M={M}", m < 1 / 24 and abs(m - v_dt(M, DT)) >= 10 * se)
check("C4 decreasing", pooled[("neg", 7)][0] > pooled[("neg", 15)][0] > pooled[("neg", 31)][0])
print(f"1/12={1 / 12:.6f}  S_128={theory('spec', 128):.6f}  V_dt(31,{DT})={v_dt(31, DT):.6f}"
      f"  continuous FD(31)={(1 - 1 / 32**2) / 12:.6f}  coarse dt=0.02: V(31)={v_dt(31, 0.02):.6f}")

# ---------------- 図 ----------------
FIGS.mkdir(exist_ok=True)

# 図1: カルーネン・レーベ展開
rng = np.random.default_rng(26101)
t = np.linspace(0, 1, 800)
xi = rng.standard_normal(100)
om = (np.arange(1, 101) - 0.5) * np.pi
terms = xi[None, :] * np.sqrt(2) * np.sin(np.outer(t, om)) / om
fig, ax = plt.subplots(2, 2, figsize=(6.4, 3.4), sharex=True, sharey=True)
for a, N in zip(ax.flat, [1, 3, 10, 100]):
    a.plot(t, terms[:, :N].sum(axis=1), lw=0.9, color="#1F4E79")
    a.set_title(f"N = {N}", fontsize=9)
for a in ax[1]:
    a.set_xlabel("時刻 t")
for a in ax[:, 0]:
    a.set_ylabel("打ち切った和")
fig.tight_layout()
fig.savefig(FIGS / "ch26_kl.pdf")
plt.close(fig)

# 図2: 固有値と打ち切り誤差
k = np.arange(1, 201)
lam = 1 / ((k - 0.5) * np.pi) ** 2
tail = 0.5 - np.cumsum(lam)
fig, ax = plt.subplots(figsize=(5.6, 2.7))
ax.loglog(k, lam, color="#1F4E79", label=r"固有値 $\lambda_k$（横軸は k）")
ax.loglog(k, tail, color="#A12A2A", label=r"誤差 $\sum_{k>N}\lambda_k$（横軸は N）")
ax.loglog(k, 1 / (np.pi**2 * k), "--", color="gray", label=r"$1/(\pi^2 N)$")
ax.set_xlabel("番号 k、項数 N")
ax.set_ylabel("大きさ")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch26_eig.pdf")
plt.close(fig)

# 図3: 数値実験
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
xs = np.arange(4, 141)
ax[0].plot(xs, [theory("spec", int(n)) for n in xs], color="#1F4E79", label="打ち切り（厳密値）")
Mx = np.arange(4, 141)
ax[0].plot(Mx, [v_dt(int(m), DT) for m in Mx], color="#2E6B30", label="差分法（厳密値）")
ax[0].plot(Mx, [v_dt(int(m), DT) / (m + 1) for m in Mx], color="#B35C00", label="掛け忘れ（厳密値）")
for kind, col, mk in [("spec", "#1F4E79", "o"), ("fd", "#2E6B30", "s"), ("neg", "#B35C00", "^")]:
    ns = NS if kind == "spec" else MS
    ax[0].errorbar(ns, [pooled[(kind, n)][0] for n in ns], yerr=[Z * pooled[(kind, n)][1] for n in ns],
                   fmt=mk, color=col, ms=4, capsize=2)
ax[0].axhline(1 / 12, ls="--", color="gray", lw=0.8)
ax[0].set_xscale("log")
ax[0].set_ylim(-0.005, 0.145)
ax[0].set_xlabel("項数 N または内点数 M")
ax[0].set_ylabel("定常の2次モーメント")
ax[0].legend(loc="upper right", fontsize=7, ncol=1)
dts = np.array([0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02])
cont = (1 - 1 / 32**2) / 12
ax[1].loglog(dts, [cont - v_dt(31, d) for d in dts], "o-", color="#A12A2A")
ax[1].set_xlabel("時間刻み Δt（M = 31）")
ax[1].set_ylabel("連続時間の値との差")
fig.tight_layout()
fig.savefig(FIGS / "ch26_heat.pdf")
plt.close(fig)

print("failed:", fails if fails else "none")
sys.exit(1 if fails else 0)
