"""第13章の本文と解答の数値・恒等式の確認。乱数は使わない。不一致なら非0で終わる。

sim_ch13.py の関数を使うが、突き合わせる側は別の計算（行列指数の直接計算、求積、有限状態の定常分布、
カルマンフィルタ、常微分方程式）にする。sim_ch13_result.json があれば、本文に書いた数値とも照合する。
"""
import json
import math
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_ch13 as s  # noqa: E402

n_fail = 0


def ok(name, cond):
    global n_fail
    if not cond:
        n_fail += 1
        print("FAIL", name)


def close(name, a, b, tol=1e-6):
    ok(f"{name}: {a} vs {b}", np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol))


main, slow = s.vec(s.MAIN), s.vec(s.SLOW)

# ---- 定常分布のモーメントと自己共分散（有限状態の行列指数で直接） ----
for th in (main, slow):
    kon, koff, k, delta, kappa = th
    K = 60
    pi = s.stationary(kon, koff, k, delta, K)
    Q = s.generator(kon, koff, k, delta, K)
    Q[K + 1 + K, K + 1 + K] += k
    num = np.tile(np.arange(K + 1), 2).astype(float)
    m, b1, b2, c = s.moments(kon, koff, k, delta)
    close("mean", pi @ num, m, 1e-8)
    close("var", pi @ num ** 2 - (pi @ num) ** 2, b1 + b2, 1e-7)
    for tau in (0.3, 1.0, 2.5):
        cov = (pi * num) @ (expm(tau * Q) @ num) - m * m
        close("C(tau)", cov, b1 * math.exp(-delta * tau) + b2 * math.exp(-c * delta * tau), 1e-7)
    # 窓の平均の共分散（2重積分をガウス・ルジャンドル求積）
    x, wt = np.polynomial.legendre.leggauss(30)
    u = (x + 1) / 2 * s.W
    wu = wt / 2 * s.W
    C = lambda t: b1 * np.exp(-delta * np.abs(t)) + b2 * np.exp(-c * delta * np.abs(t))
    _, r = s.autocov_y(th, 5)
    for h in (1, 3):
        val = kappa ** 2 * (wu @ C(h * s.DT + u[:, None] - u[None, :]) @ wu) / s.W ** 2
        close("acov quad", r[h], val, 1e-8)
    a = u[:, None] * np.ones((1, 30))
    # lag 0 は |t-s| の折れ目があるので対称性で半分の領域を積分
    val0 = 0.0
    for ui, wi in zip(u, wu):
        d = (x + 1) / 2 * ui
        val0 += 2 * wi * np.sum(wt / 2 * ui * C(ui - d))
    close("var quad", r[0] - s.OMEGA ** 2, kappa ** 2 * val0 / s.W ** 2, 1e-7)

# ---- 命題13.1の例：もう1つの解 ----
kon, koff, k, delta, kappa = main
m, b1, b2, c = s.moments(kon, koff, k, delta)
close("main B", [m * kappa, kappa ** 2 * b1, kappa ** 2 * b2], [8, 64, -16], 1e-9)
mt = s.mirror(main)
close("mirror main", mt, [9 / 17, 8 / 17, 68, 3, 2 / 3], 1e-9)
for th in (main, slow):
    a = s.autocov_y(th, 30)
    b = s.autocov_y(s.mirror(th), 30)
    close("mirror acov mean", a[0], b[0], 1e-9)
    close("mirror acov", a[1], b[1], 1e-9)
m2, b1s, b2s, cs = s.moments(*slow[:4])
close("slow", [m2, b1s, b2s], [6, 6 - 10.8 / 0.91, 144 * 0.25 / 0.91], 1e-9)
ms = s.mirror(slow)
close("mirror slow", [ms[3], (ms[0] + ms[1]) / ms[3], ms[4]], [0.3, 10 / 3, 20 / 3], 1e-9)
# 演習13-A1
Aa, Ab, mY = 4 * b2s, 4 * b1s, 2 * m2
close("A1 data", [Aa, Ab, mY], [158.24, -23.47, 12], 0.01)
S = 0.3 * 158.24 - 1 * 23.47
close("A1", [S, S / 12, S / (0.3 * 12)], [24.00, 2.0, 6.67], 0.01)
# 命題13.1(b)の一意性：A_b>0 の例では c>1 の解がない
th = np.array([0.25, 0.25, 1.0, 1.0, 2.0])
_, b1x, b2x, cx = s.moments(*th[:4])
ok("c<1 with B1>0 has no mirror", cx < 1 and b1x > 0 and s.mirror(th) is None)

# ---- 「仮定を外すと」の2組（雑音の自己共分散が指数のとき） ----
h = np.arange(1, 30)
term = lambda lam: 4 / 3 * s.gfac(lam * s.W) * np.exp(-lam * s.DT * h)
for th, gene, noise in (([0.25, 0.25, 1, 1, 2], (0.5, 1.0), 2.0), ([0.5, 0.5, 2, 2, 2], (1.0, 2.0), 0.5)):
    mean, r = s.autocov_y(np.array(th, float), 30)
    close("noise example mean", mean, 1.0)
    close("noise example gene", r[1:], term(gene[0]) + term(gene[1]), 1e-9)
    close("noise example total", r[1:] + term(noise), term(0.5) + term(1.0) + term(2.0), 1e-9)

# ---- 正規の擬似尤度：テプリッツ行列とカルマンフィルタ ----


def kalman_ll(th, y):
    kon, koff, k, delta, kappa = th
    p = kon / (kon + koff)
    A = np.array([[-(kon + koff), 0.0], [k, -delta]])
    m, b1, b2, c = s.moments(kon, koff, k, delta)
    cov_ng = k / delta * p * (1 - p) / (c + 1)
    Sg = np.array([[p * (1 - p), cov_ng], [cov_ng, b1 + b2]])
    D = -(A @ Sg + Sg @ A.T)
    close("lyapunov", solve_continuous_lyapunov(A, -D), Sg, 1e-9)

    def vanloan(Af, Df, t):
        d = len(Af)
        big = np.block([[-Af, Df], [np.zeros((d, d)), Af.T]])
        E = expm(big * t)
        F = E[d:, d:].T
        return F, F @ E[:d, d:]

    Fg, Qg = vanloan(A, D, s.DT - s.W)
    A3 = np.zeros((3, 3))
    A3[:2, :2] = A
    A3[2, 1] = 1.0
    D3 = np.zeros((3, 3))
    D3[:2, :2] = D
    F3, Q3 = vanloan(A3, D3, s.W)
    F = F3[:, :2] @ Fg
    Qf = F3[:, :2] @ Qg @ F3[:, :2].T + Q3
    T = np.zeros((3, 3))
    T[:, :2] = F
    H = np.array([0, 0, kappa / s.W])
    x = np.zeros(3)
    P = np.zeros((3, 3))
    P[:2, :2] = Sg
    ll = 0.0
    for yi in y:
        x = T @ x
        P = T @ P @ T.T + Qf
        v = yi - kappa * m - H @ x
        Sv = H @ P @ H + s.OMEGA ** 2
        ll += -0.5 * (math.log(2 * math.pi * Sv) + v * v / Sv)
        G = P @ H / Sv
        x = x + G * v
        P = P - np.outer(G, G) * Sv
    return ll


yt = 8 + 5 * np.sin(np.arange(30) * 0.7) + np.cos(np.arange(30) * 2.1)
close("kalman=toeplitz", kalman_ll(main, yt), -s.nll_gauss(np.log(main), yt), 1e-8)
close("kalman=toeplitz slow", kalman_ll(slow, yt), -s.nll_gauss(np.log(slow), yt), 1e-8)

# ---- 命題13.2 ----
K = 6
kon, koff, k, delta, kappa = 1.0, 2.0, 3.0, 1.0, 2.0
Q = s.generator(kon, koff, k, delta, K)
num = np.tile(np.arange(K + 1), 2).astype(float)
d = len(num)
w = s.W
u = 0.9
Mu = expm(w * (Q + 1j * u * kappa / w * np.diag(num)))
sol = solve_ivp(lambda t, z: ((Q + 1j * u * kappa / w * np.diag(num)) @ z.reshape(d, d)).ravel(), (0, w),
                np.eye(d, dtype=complex).ravel(), rtol=1e-11, atol=1e-13)
close("M(u) ode", sol.y[:, -1].reshape(d, d), Mu, 1e-8)
# (c) ポアソンの和公式：刻み h の和と、細かい刻みの積分
om = s.OMEGA


def H_of(y, h, U=6.0):
    J = int(math.ceil(U / h))
    out = 0
    for j in range(-J, J + 1):
        out = out + np.exp(-1j * j * h * y) * math.exp(-0.5 * (om * j * h) ** 2) * expm(
            w * (Q + 1j * j * h * kappa / w * np.diag(num)))
    return (h / (2 * math.pi)) * out


y0, h0 = 3.0, 2 * math.pi / 14.0
fine = [H_of(y0 + 2 * math.pi * mm / h0, 0.05, 4.0).real for mm in range(-1, 2)]
close("poisson sum", H_of(y0, h0, 4.0).real, sum(fine), 1e-8)
# (b) の積分：y について足すと exp(wQ_J)
ys = np.linspace(-14, 30, 441)
kern = s.Exact([kon, koff, k, delta, kappa], K=K, ymax=60, ufac=1.3, hfac=0.7)
Hs = kern.kernels(ys)
close("int H = exp(wQ)", Hs.sum(axis=0) * (ys[1] - ys[0]), expm(w * Q), 1e-6)
ok("H nonneg", Hs.min() > -1e-7)
# (d) と箱の単調性
yy = np.array([5.0, 9.0, 4.0])
big = s.Exact(main, K=60).loglik(yy)
small = s.Exact(main, K=10, ymax=2 * 60).loglik(yy)
ok("L^J <= L", small <= big + 1e-9)
# (d) の上界
Kk = 10
Qs = s.generator(*main[:4], Kk)
mu = s.stationary(*main[:4], Kk)
p_stay = float(mu @ expm(3 * s.DT * Qs) @ np.ones(len(mu)))
ok("(d) bound", math.exp(big) - math.exp(small) <= (2 * math.pi * om ** 2) ** -1.5 * (1 - p_stay) + 1e-12)

# ---- ベータ混合の分布と有限状態の定常分布 ----
for th in (main, slow):
    kon, koff, k, delta, _ = th
    pm = s.snapshot_pmf(kon / delta, koff / delta, k / delta, 60)
    pi = s.stationary(kon, koff, k, delta, 60)
    close("pmf", pm, pi[:61] + pi[61:], 1e-9)

# ---- 演習13-C1 と B1、被覆率の標準誤差 ----


def r_ratio(j, al, c, rho, sh):
    return rho * (1 + (j - 1) / sh) * (al + j - 1) / (c + j - 1)


r1, r2, r3 = (r_ratio(j, 1, 3, 12, 10) for j in (1, 2, 3))
close("C1 r", [r1, r2, r3], [4, 6.6, 8.64], 1e-9)
cc = 2 * (r2 - r3) / (r1 - 2 * r2 + r3)
rhp = r2 * (cc + 1) - r1 * cc
alp = r1 * cc / rhp
close("C1", [cc, rhp, alp, cc - alp], [51 / 7, 178.8 / 7, 204 / 178.8, 51 / 7 - 204 / 178.8], 1e-9)
# 階乗モーメントを数値積分で確認（ガンマ×ベータ）
from scipy.special import roots_jacobi, roots_genlaguerre  # noqa: E402
xg, wg = roots_genlaguerre(20, 9)
wg = wg / wg.sum()
xb, wb = roots_jacobi(20, 1, 0)
wb = wb / wb.sum()
R = 12 / 10 * xg
Phi = (1 + xb) / 2
mj = [float((wg @ R ** j) * (wb @ Phi ** j)) for j in (1, 2, 3)]
close("C1 moments", [mj[0], mj[1] / mj[0], mj[2] / mj[1]], [4, 6.6, 8.64], 1e-8)
# B1
joint = 0.5 * 0.8
close("B1", [joint, 0.5 * 0.5, joint / 0.25], [0.4, 0.25, 1.6], 1e-12)
close("A2", [0.13 / math.sqrt(0.95 * 0.05 / 100), 0.01 / math.sqrt(0.95 * 0.05 / 100), 0.13 / math.sqrt(0.82 * 0.18 / 100)],
      [6.0, 0.46, 3.4], 0.05)

# ---- K=0 の箱（本文の小さい例）：L^J = prod phi(y_i) * P(tau_J > t_n) ----
e0 = s.Exact(main, K=0, ymax=40, ufac=1.3, hfac=0.7)
yk = np.array([1.0, -0.5, 2.0])
Q0 = s.generator(*main[:4], 0)
mu0 = s.stationary(*main[:4], 0)
lhs = e0.loglik(yk)
rhs = np.sum(-0.5 * (yk / s.OMEGA) ** 2 - math.log(s.OMEGA * math.sqrt(2 * math.pi))) + math.log(
    mu0 @ expm(3 * s.DT * Q0) @ np.ones(2))
close("K=0 box", lhs, rhs, 1e-5)


# ---- 本文の表の行（保存した結果から作る） ----
def f2(x):
    return f"{x:.2f}"


def cell(d):
    return f"{d['med']:.2f} & {d['sd_log']:.2f} & {d['se_log_med']:.2f} & {d['cover']:.2f}（{d['cover_se']:.3f}）"


SYM = dict(alpha=r"$\alpha$", beta=r"$\beta$", rho=r"$\rho$", kon=r"$\kon$", koff=r"$\koff$", k="$k$",
           delta=r"$\delta$", kappa=r"$\kappa$")


def table_rows(res):
    out = {}
    out["S"] = [f"{SYM[n]}（{v}） & {cell(res['S_main'][n])} \\\\"
                for n, v in (("alpha", 1), ("beta", 2), ("rho", 12))]
    for key, name, keys in (("T", "main", (("Tg_main_100", "正規"), ("T_main", "厳密"), ("B_main", "両方"))),
                            ("SL", "slow", (("Tg_slow", "正規"), ("T_slow", "厳密"), ("B_slow", "両方")))):
        par = s.MAIN if name == "main" else s.SLOW
        rows = []
        for n in s.NAMES:
            for i, (k_, lab) in enumerate(keys):
                head = f"{SYM[n]}（{par[n]:g}）" if i == 0 else ""
                rows.append(f"{head} & {lab} & {cell(res[k_][n])} \\\\")
            if n != s.NAMES[-1]:
                rows.append("\\addlinespace[1pt]")
        out[key] = rows
    return out


# ---- 保存した実験結果との照合（本文の数値） ----
# 注：本文13.5.2の次の2つは、このファイルでは再計算しない（反復ごとの当てはめの保存値が要る）。
#  (1) 上端に着いた反復の1つで K=70→110 の対数尤度の変化 1.07e-4。
#  (2) nll_gauss の |c-1|<1e-4 の処理の幅を 1e-9 に狭めてヘッセ行列を作り直したときの被覆率。
res_path = HERE / "sim_ch13_result.json"
if res_path.exists():
    res = json.loads(res_path.read_text(encoding="utf-8"))
    y = np.array(res["first_data"]["main"]["y"])
    yS = int(round(float(y[-1]) / 2))
    ex = s.Exact(main)
    joint_ll = ex.loglik(y, final_count=yS)
    marg = s.snapshot_pmf(*s.ratios(main), 60)[yS]
    diff = joint_ll - (ex.loglik(y) + math.log(marg))
    print(f"SAME: y_s={yS} diff={diff:.4f}")
    body = (HERE.parent / "parts" / "ch13.tex").read_text(encoding="utf-8")
    ok("same-cell number in text", f"${diff:.2f}$" in body)
    for key, rows in table_rows(res).items():
        for row in rows:
            ok(f"table {key} row in text: {row[:40]}", row in body)
    for name in ("main", "slow"):
        ck = res[f"{name}_check"]
        ok(f"F1 {name}", ck["box_change"] < 1e-4)
        ok(f"F2 {name}", ck["quad_change"] < 1e-4)
        ok(f"G6 {name}", ck["G6_rel"] < 1e-8)
    G2 = res["G2"]
    ok("G2", abs(G2["ratio_mean"] - 1) <= 4 * G2["ratio_se"])
    for name, g in res["G1"].items():
        ok(f"G1 {name} mean", abs(g["mean"] - g["mean_th"]) <= 3.3 * g["mean_se"] and g["mean_se"] <= 0.02 * g["mean_th"])
        ok(f"G1 {name} var", abs(g["var"] - g["var_th"]) <= 3.3 * g["var_se"] and g["var_se"] <= 0.02 * g["var_th"])

    # 合否（本文の記述と一致するか）
    cov = lambda key: [res[key][n]["cover"] for n in s.NAMES]
    ok("G3 pass", all(0.92 <= res["S_main"][n]["cover"] <= 0.975 for n in ("alpha", "beta", "rho")))
    ok("G4 fail (k, kappa)", [0.88 <= c <= 0.99 for c in cov("T_main")] == [True, True, False, True, False])
    ok("G5 pass", all(0.88 <= c <= 0.99 for c in cov("B_main")))
    ok("F3 counts", (res["main_exact_unconverged"], res["slow_exact_unconverged"], res["main_exact_notpd"],
                     res["main_gauss_notpd"]) == (8, 9, 5, 41))
    pm, ps = res["posthoc"]["main"], res["posthoc"]["slow"]
    ok("posthoc counts", (pm["boundary"], pm["inner"], ps["boundary"], ps["inner"]) == (4, 4, 0, 9))
    ok("posthoc gmax/gain", max(pm["inner_gmax_after"], ps["inner_gmax_after"]) < 0.01 and pm["inner_gain_max"] < 0.115)
    close("posthoc move", [pm["inner_move_max"], ps["inner_move_max"]], [0.80, 0.013], 0.006)
    close("posthoc cover", [pm["cover"][n] for n in s.NAMES], [0.97, 0.91, 0.83, 0.90, 0.85], 1e-9)
    # 端に着いた反復の数え方（厳密な尤度・主設定）
    for key, kk, kap in (("undefined_after", (0.83, 0.865, 0.87), (0.85, 0.885, 0.89)),
                         ("undefined_before", (0.82, 0.863, 0.87), (0.84, 0.884, 0.89))):
        u = pm[key]
        close(f"{key} k", [u["k"][t] for t in ("out", "drop", "within")], kk, 6e-4)
        close(f"{key} kappa", [u["kappa"][t] for t in ("out", "drop", "within")], kap, 6e-4)
    # 正規の擬似尤度の失敗の条件と追加の最大化
    ok("F3 gauss", (res["main_gauss_unconverged_100"], res["main_gauss_unconverged"],
                    res["slow_gauss_unconverged"], res["slow_gauss_notpd"]) == (38, 65, 30, 17))
    gm, gs = res["posthoc_gauss"]["main"], res["posthoc_gauss"]["slow"]
    ok("posthoc gauss counts", (gm["200"]["unconverged_after"], gs["200"]["unconverged_after"]) == (2, 8))
    close("posthoc gauss cover", [gm["100"]["cover"][n] for n in s.NAMES], [0.92, 0.81, 0.50, 0.84, 0.44], 1e-9)
    ok("posthoc gauss change", gm["100"]["cover_change_max"] <= 0.02 + 1e-9 and gs["200"]["cover_change_max"] < 1e-9)
    close("slow gauss cover", [res["Tg_slow_100"][n]["cover"] for n in ("k", "delta", "kappa")], [0.65, 0.67, 0.66], 1e-9)
    u = gs["200"]["undefined_after"]
    ok("slow gauss undefined k", u["k"]["undefined"] == 30)
    close("slow gauss within", [u[n]["within"] for n in ("k", "delta", "kappa")], [0.89, 0.91, 0.895], 6e-4)
    close("slow gauss drop", [u[n]["drop"] for n in ("k", "delta", "kappa")], [0.87, 0.89, 0.88], 5e-3)
    ok("exact slow no undefined", all(v["undefined"] == 0 for v in res["posthoc"]["slow"]["undefined_after"].values()))
    close("X med", [res["X_S"][n]["med"] for n in ("alpha", "beta", "rho")], [1.08, 4.8, 21.6], 0.05)
    close("X cover", [res["X_S"][n]["cover"] for n in ("alpha", "beta", "rho")], [0.92, 0.98, 0.95], 0.006)
    close("X pearson", [res["X_S"]["pearson_reject"], res["S_main"]["pearson_reject"]], [0.04, 0.04], 0.005)
    close("disagree", [res["disagree_correct"], res["disagree_extra"]], [0.14, 0.21], 1e-9)
    # プロファイルの形（本文の記述）
    for name, lo, hi, tol in (("main", 0.85, 6.1, 0.011), ("slow", 0.49, 2.6, 0.22)):
        pts = res[f"profile_{name}"]["gauss"]
        vmin = min(p[1] for p in pts)
        ok(f"gauss profile flat {name}", max(p[1] - vmin for p in pts if lo <= p[0] <= hi) <= tol)
    pts = res["profile_main"]["exact"]
    vmin = min(p[1] for p in pts)
    ok("exact profile at 3", min(p[1] - vmin for p in pts if p[0] > 2.9) > 11)
else:
    print("note: sim_ch13_result.json がないので照合を省いた")

print("check_ch13:", "OK" if n_fail == 0 else f"{n_fail} FAILED")
sys.exit(1 if n_fail else 0)
