"""第16章の数値実験 16-1〜16-4 と図 16.3。

以下の基準、シード、標本数、刻みは実行の前に書いて固定した。
  シード      : 20261301 を SeedSequence.spawn で独立な3列に分ける
  統計誤差    : 模擬実験の推定値の標準誤差（MCSE）。離散化誤差は厳密値（級数・閉形式）との差で分ける
  16-1 質量   : OU（theta=0.8, 中心1, sigma=1）、0で吸収、k=0.15x^2、x0=1、t=4。区間[0,6]（右は反射）、
                指数適合の有限体積法と陰解法（dt=1e-3）。|生存+流出+消滅-1| <= 1e-10 かつ
                セル数150と300のSの差 <= 1e-3。中心差分の粗い格子（N=12）の最小値は対照として記録する
  16-2 出口   : mu=0.8, sigma=l=1, x0=0.5, 0.3、t=0.5。級数と有限体積法(N=400, dt=1e-4)の差 <= 2e-3、
                ブラウン橋補正の模擬実験(h=1/400、シードごとに経路20万)と級数の差 <= 3*MCSE。
                x0=0.5 の lambda+/lambda- は t=0.05,0.2,0.5,1 で e^0.8 との相対差 <= 1e-3
  16-3 次数   : W（sigma=1）。到達: x0=1, t=1、h=1/8,1/32,1/128,1/512、シードごとに経路20万、3シード平均の誤差の
                両対数の傾きが 0.5±0.15。橋補正の推定（h=1/32）と厳密値の差 <= 3*MCSE（シードごと）。
                消滅 k=x^2/2: 左端点和と台形和の S をガウス積分で厳密に計算し（h=1/8..1/64）、傾き 1±0.15, 2±0.15
  16-4 長時間 : 区間(0,1) の速さ: log|lambda-nu1| の傾き（t in [0.1,0.2], x0=0.3）が -4pi^2 と相対1%以内。
                半直線 mu=1, x0=1: t=200 で |lambda - (mu^2/2 + 3/(2t))| <= 1e-3。
                OU 点出発 theta=1, x0=1: t=12 で |lambda-1| <= 1e-3。
                パレート alpha=0.5, theta=1, sigma=1: t=20 で |lambda-0.5| <= 1e-3。
                パレートの S(t=1.5) は模擬実験（厳密な遷移、h=0.005、橋補正、シードごとに経路10万）で
                差 <= 3*MCSE + 2e-3（橋補正は OU では近似なので、偏りの許容 2e-3 を足す）
  失敗したら非0で終了し、結果をそのまま報告する。

後から直したこと（基準、シード、乱数の列は変えていない）
  実行時間を縮めるため、シードごとの計算を3つのスレッドに分けた。
"""
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.sparse.linalg import splu
from scipy.special import erf, log_ndtr, ndtr

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fv_ch15 import operator  # noqa: E402

SEEDS = np.random.SeedSequence(20261301).spawn(3)
FAIL = []


def judge(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        FAIL.append(name)


def point(x, h, x0):
    """点 x0 の質量を両隣のセル中心に線形に配る。"""
    P = np.zeros(len(x))
    i = int(np.searchsorted(x, x0)) - 1
    w = (x0 - x[i]) / h
    P[i], P[i + 1] = (1 - w) / h, w / h
    return P


# ---------- 16-1 ----------
def run_mass(N, scheme="sg", dt=1e-3, t=4.0):
    Phi = lambda y: 0.8 * (y - 1.0) ** 2  # theta (y-1)^2 / (2D), theta=0.8, D=0.5
    x, h, Q, out, k = operator(Phi, lambda y: 0.5, 0.0, 6.0, N, scheme=scheme,
                               ends=("abs", "refl"), kill=lambda y: 0.15 * y**2)
    lu = splu((sp.identity(N, format="csc") - dt * Q).tocsc())
    P = point(x, h, 1.0)
    O = K = mn = 0.0
    for _ in range(round(t / dt)):
        P = lu.solve(P)
        O += dt * h * np.sum((out[0] + out[1]) * P)
        K += dt * h * np.sum(k * P)
        mn = min(mn, P.min())
    return h * P.sum(), O, K, mn


a = run_mass(150)
b = run_mass(300)
for r in (a, b):
    print(f"16-1 S={r[0]:.6f} out={r[1]:.6f} kill={r[2]:.6f} sum-1={sum(r[:3]) - 1:.1e}")
judge("16-1 mass", max(abs(sum(a[:3]) - 1), abs(sum(b[:3]) - 1)) <= 1e-10)
judge("16-1 grid", abs(a[0] - b[0]) <= 1e-3, f"dS={abs(a[0] - b[0]):.1e}")
print(f"16-1 control: central N=12 min P = {run_mass(12, 'central')[3]:.3e}")

# 図16.2（質量の収支。16-1と同じ設定の有限体積法。合否の判定には使わない）
Phi = lambda y: 0.8 * (y - 1.0) ** 2
x, h, Q, out, k = operator(Phi, lambda y: 0.5, 0.0, 6.0, 150, ends=("abs", "refl"), kill=lambda y: 0.15 * y**2)
lu = splu((sp.identity(150, format="csc") - 0.01 * Q).tocsc())
P = point(x, h, 1.0)
O = K = 0.0
hist = [(0.0, 1.0, 0.0, 0.0)]
for m in range(1, 801):
    P = lu.solve(P)
    O += 0.01 * h * np.sum((out[0] + out[1]) * P)
    K += 0.01 * h * np.sum(k * P)
    hist.append((0.01 * m, h * P.sum(), O, K))
hist = np.array(hist)
plt.figure(figsize=(5.0, 2.7))
plt.rcParams["font.family"] = ["DejaVu Sans", "MS Gothic"]  # 凡例の日本語
for col, ls, nm in ((1, "-", "$S(t)$"), (2, "--", "流出"), (3, ":", "消滅")):
    plt.plot(hist[:, 0], hist[:, col], ls, color="k", label=nm)
plt.xlabel("$t$")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(HERE.parent / "figs" / "ch16_mass.pdf")
plt.close()

# ---------- 16-2 ----------
MU = 0.8
n = np.arange(1, 600)
NU = MU**2 / 2 + (n * np.pi) ** 2 / 2


def flux(t, x0):
    e = np.exp(-NU * t) * np.sin(n * np.pi * x0) * n * np.pi
    fp = -np.exp(MU * (1 - x0)) * np.sum(e * np.cos(n * np.pi))
    fm = np.exp(-MU * x0) * np.sum(e)
    return fp, fm


def cum(t, x0):  # P(T<=t, exit) の級数
    s = (-np.expm1(-NU * t)) / NU * np.sin(n * np.pi * x0) * n * np.pi
    tot_p = np.exp(MU * (1 - x0)) * -np.sum(np.sin(n * np.pi * x0) * n * np.pi * np.cos(n * np.pi) / NU)
    tot_m = np.exp(-MU * x0) * np.sum(np.sin(n * np.pi * x0) * n * np.pi / NU)
    # 全体の確率は脱出確率の閉形式を使い、残りを級数で引く（収束が速い）
    p_up = (1 - np.exp(-2 * MU * x0)) / (1 - np.exp(-2 * MU))
    rp = -np.exp(MU * (1 - x0)) * np.sum(np.sin(n * np.pi * x0) * n * np.pi * np.cos(n * np.pi) * np.exp(-NU * t) / NU)
    rm = np.exp(-MU * x0) * np.sum(np.sin(n * np.pi * x0) * n * np.pi * np.exp(-NU * t) / NU)
    return p_up - rp, (1 - p_up) - rm


for x0 in (0.5, 0.3):
    Fp, Fm = cum(0.5, x0)
    x, h, Q, out, k = operator(lambda y: -2 * MU * y, lambda y: 0.5, 0.0, 1.0, 400, ends=("abs", "abs"))
    lu = splu((sp.identity(400, format="csc") - 1e-4 * Q).tocsc())
    P = point(x, h, x0)
    gm = gp = 0.0
    for _ in range(5000):
        P = lu.solve(P)
        gm += 1e-4 * h * np.sum(out[0] * P)
        gp += 1e-4 * h * np.sum(out[1] * P)
    judge(f"16-2 fvm x0={x0}", max(abs(gp - Fp), abs(gm - Fm)) <= 2e-3,
          f"F+={Fp:.5f}/{gp:.5f} F-={Fm:.5f}/{gm:.5f}")
    children = [ss.spawn(2)[0 if x0 == 0.5 else 1] for ss in SEEDS]

    def one(child):
        rng = np.random.default_rng(child)
        M, st, hh = 200_000, 200, 0.0025
        X = np.full(M, x0)
        w = np.ones(M)
        up = np.zeros(M)
        lo = np.zeros(M)
        for _ in range(st):
            Y = X + MU * hh + np.sqrt(hh) * rng.standard_normal(M)
            pl = np.where(Y > 0, np.exp(-2 * np.maximum(X, 0) * np.maximum(Y, 0) / hh), 1.0)
            pu = np.where(Y < 1, np.exp(-2 * np.maximum(1 - X, 0) * np.maximum(1 - Y, 0) / hh), 1.0)
            alive = w > 0
            hit_u, hit_l = Y >= 1, Y <= 0
            pl = np.where(hit_u, 0.0, pl)
            pu = np.where(hit_l, 0.0, pu)
            lo += w * pl * alive
            up += w * pu * alive
            w = w * np.clip(1 - pl - pu, 0, 1)
            X = np.where(w > 0, Y, 0.5)
        return up, lo

    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(one, children))
    for j, (up, lo) in enumerate(results):
        for nm, v, ex in (("F+", up, Fp), ("F-", lo, Fm)):
            se = v.std(ddof=1) / np.sqrt(len(v))
            judge(f"16-2 mc x0={x0} seed{j} {nm}", abs(v.mean() - ex) <= 3 * se,
                  f"{v.mean():.5f} ref={ex:.5f} se={se:.5f}")
for t in (0.05, 0.2, 0.5, 1.0):
    fp, fm = flux(t, 0.5)
    judge(f"16-2 ratio t={t}", abs(fp / fm / np.exp(0.8) - 1) <= 1e-3, f"{fp / fm:.5f}")
print("16-2 control x0=0.3 ratio:", [round(float(np.divide(*flux(t, 0.3))), 4) for t in (0.05, 0.2, 0.5, 1.0)])

# 図
ts = np.linspace(0.02, 1.0, 200)
plt.figure(figsize=(5.2, 3.0))
for x0, ls in ((0.5, "-"), (0.3, "--")):
    plt.plot(ts, [np.divide(*flux(t, x0)) for t in ts], ls, color="k", label=f"$x_0={x0}$")
plt.axhline(np.exp(0.8), color="gray", ls=":", label="$e^{0.8}$")
plt.xlabel("$t$")
plt.ylabel(r"$\lambda_+(t)/\lambda_-(t)$")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(HERE.parent / "figs" / "ch16_ratio.pdf")

# ---------- 16-3 ----------
S_exact = erf(1 / np.sqrt(2))
HS = (1 / 8, 1 / 32, 1 / 128, 1 / 512)
def hit(children):
    res, w32 = [], None
    for i, hh in enumerate(HS):
        rng = np.random.default_rng(children[i])
        M = 200_000
        X = np.ones(M)
        alive = np.ones(M, bool)
        w = np.ones(M)
        for _ in range(round(1 / hh)):
            Y = X + np.sqrt(hh) * rng.standard_normal(M)
            if i == 1:
                w *= np.where((X > 0) & (Y > 0), -np.expm1(-2 * np.maximum(X * Y, 0) / hh), 0.0)
            alive &= Y > 0
            X = Y
        res.append(alive.mean() - S_exact)
        if i == 1:
            w32 = w
    return np.array(res), w32


children = [ss.spawn(len(HS) + 3)[2:] for ss in SEEDS]
with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(hit, children))
errs = sum(r[0] for r in results) / 3
for j, (_, w) in enumerate(results):
    se = w.std(ddof=1) / np.sqrt(len(w))
    judge(f"16-3 bridge seed{j}", abs(w.mean() - S_exact) <= 3 * se,
          f"{w.mean():.5f} ref={S_exact:.5f} se={se:.5f}")
sl = np.polyfit(np.log(HS), np.log(errs), 1)[0]
judge("16-3 order hit", abs(sl - 0.5) <= 0.15, f"slope={sl:.3f} err={np.round(errs, 5)}")


def S_kill(hh, trap, x0=1.0, t=1.0):
    m = round(t / hh)
    w = np.full(m + 1, hh)
    if trap:
        w[0] = w[-1] = hh / 2
    else:
        w[-1] = 0.0
    A, C = w[m], 0.0
    for j in range(m - 1, -1, -1):
        C += 0.5 * np.log1p(A * hh)
        A = A / (1 + A * hh) + w[j]
    return np.exp(-A * x0**2 / 2 - C)


S_c = np.cosh(1.0) ** -0.5 * np.exp(-np.tanh(1.0) / 2)
H2 = (1 / 8, 1 / 16, 1 / 32, 1 / 64)
for trap, order in ((False, 1), (True, 2)):
    e = [abs(S_kill(hh, trap) - S_c) for hh in H2]
    sl = np.polyfit(np.log(H2), np.log(e), 1)[0]
    judge(f"16-3 order kill trap={trap}", abs(sl - order) <= 0.15, f"slope={sl:.3f} err={np.array(e)}")


# ---------- 16-4 ----------
def interval(t, x0):
    m = np.arange(1, 40, 2)
    nu = (m * np.pi) ** 2 / 2
    c = 4 / (m * np.pi) * np.sin(m * np.pi * x0)
    d = c * np.exp(-(nu - nu[0]) * t)
    return np.sum((nu - nu[0]) * d) / np.sum(d)  # lambda - nu1


tt = np.linspace(0.1, 0.2, 11)
sl = np.polyfit(tt, np.log(np.abs([interval(t, 0.3) for t in tt])), 1)[0]
judge("16-4 interval rate", abs(sl / (-4 * np.pi**2) - 1) <= 0.01, f"slope={sl:.4f} -4pi^2={-4 * np.pi**2:.4f}")


def half(t, mu=1.0, x0=1.0):
    logS = log_ndtr((x0 - mu * t) / np.sqrt(t))
    r = 2 * mu * x0 + log_ndtr((-x0 - mu * t) / np.sqrt(t)) - logS
    logS += np.log1p(-np.exp(r))
    logf = np.log(x0) - 0.5 * np.log(2 * np.pi * t**3) - (x0 - mu * t) ** 2 / (2 * t)
    return np.exp(logf - logS)


judge("16-4 halfline", abs(half(200.0) - 0.5 - 1.5 / 200) <= 1e-3, f"lambda(200)={half(200.0):.6f}")


def vt(t, th=1.0):
    return np.expm1(2 * th * t) / (2 * th)


def ou_point(t, x0=1.0):
    v = vt(t)
    S = erf(x0 / np.sqrt(2 * v))
    dSdv = -x0 / (np.sqrt(2 * np.pi) * v**1.5) * np.exp(-x0**2 / (2 * v))
    return -dSdv * np.exp(2 * t) / S


judge("16-4 ou point", abs(ou_point(12.0) - 1) <= 1e-3, f"lambda(12)={ou_point(12.0):.6f}")


def pareto_S(v, al=0.5):
    g = lambda y: erf(y / np.sqrt(2))
    lo = v**-0.5
    I = quad(lambda y: g(y) * y ** (-al - 1), lo, 1, limit=200)[0] + quad(
        lambda y: g(y) * y ** (-al - 1), 1, np.inf, limit=200)[0]
    return al * v ** (-al / 2) * I


def pareto_lam(t, al=0.5):
    v = vt(t)
    vdS = -al / 2 * pareto_S(v, al) + al / 2 * erf(v**-0.5 / np.sqrt(2))
    return -vdS / pareto_S(v, al) * np.exp(2 * t) / v


judge("16-4 pareto", abs(pareto_lam(20.0) - 0.5) <= 1e-3, f"lambda(20)={pareto_lam(20.0):.6f}")
ref = pareto_S(vt(1.5))
for j, ss in enumerate(SEEDS):
    rng = np.random.default_rng(ss.spawn(20)[-1])
    M, hh = 100_000, 0.005
    X = (1 - rng.random(M)) ** (-2.0)
    w = np.ones(M)
    q = np.exp(-hh)
    sd = np.sqrt((1 - q**2) / 2)
    for _ in range(300):
        Y = q * X + sd * rng.standard_normal(M)
        w *= np.where((X > 0) & (Y > 0), -np.expm1(-2 * np.maximum(X * Y, 0) / hh), 0.0)
        X = Y
    se = w.std(ddof=1) / np.sqrt(M)
    judge(f"16-4 pareto mc seed{j}", abs(w.mean() - ref) <= 3 * se + 2e-3,
          f"{w.mean():.5f} ref={ref:.5f} se={se:.5f}")

print("failed:", FAIL)
sys.exit(1 if FAIL else 0)
