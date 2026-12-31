"""第10章の本文・解答の数値、有限の反例、恒等式の検算。不一致があれば非0で終わる。

乱数は行列の恒等式の確認にだけ使う（シード固定）。数値の一致は定理の証明ではない。
"""
import platform
import sys

import numpy as np
import scipy
from scipy import integrate, linalg, stats

FAILS = []
N = stats.norm


def check(name, ok):
    print(("OK   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def close(name, got, want, tol):
    check(f"{name}: {got:.6g} (本文 {want:.6g}, 許容 {tol:g})", abs(got - want) <= tol)


def quad(f, a, b, pts=None):
    return integrate.quad(f, a, b, points=pts, limit=400, epsabs=1e-13, epsrel=1e-12)[0]


def epan(v):
    return 0.75 * max(0.0, 1.0 - v * v)


def theory(b, mu, x, h, sigma=1.0):
    """b*_h, V_h, V_h^N, κ_h。mu は正規化していない不変密度。"""
    Z = quad(mu, -8, 8)
    m = lambda u: mu(u) / Z
    K = lambda u: epan((u - x) / h) / h
    lo, hi = x - h, x + h
    kap = quad(lambda u: K(u) * m(u), lo, hi)
    bs = quad(lambda u: K(u) * b(u) * m(u), lo, hi) / kap
    F = lambda u: quad(lambda v: K(v) * (b(v) - bs) * m(v), lo, u)
    dphi = lambda u: -2.0 * F(u) / (sigma ** 2 * m(u))
    V = quad(lambda u: sigma ** 2 * (K(u) + dphi(u)) ** 2 * m(u), lo, hi) / kap ** 2
    VN = quad(lambda u: (K(u) * sigma) ** 2 * m(u), lo, hi) / kap ** 2
    return bs, V, VN, kap


# --- 例題と演習A1 ---
close("例題 窓の増分: 推定値", -0.8 / (40 * 0.1), -0.2, 1e-12)
close("例題 窓の増分: D_T", 40 * 0.1 / (2 * 0.5), 4.0, 1e-12)
close("演習A1 推定値", -30 / 25, -1.2, 1e-12)
close("演習A1 標準偏差", 2 / np.sqrt(25), 0.4, 1e-12)

# --- OU: 幅固定と偏り ---
ou_b = lambda u: -u
ou_mu = lambda u: np.exp(-u * u)
bs0, V0, VN0, _ = theory(ou_b, ou_mu, 0.0, 0.5)
bs1, V1, VN1, _ = theory(ou_b, ou_mu, 1.0, 0.5)
close("OU b*_h(1)", bs1, -0.908, 5e-4)
close("OU V_h(0)", V0, 1.83, 5e-3)
close("OU V_h(1)", V1, 4.48, 5e-3)
close("OU V_h^N(1)", VN1, 5.46, 5e-3)
check("OU b*_h(0)=0（対称性）", abs(bs0) < 1e-10)
mu1 = np.exp(-1) / np.sqrt(np.pi)
close("例題OU mu(1)", mu1, 0.2076, 5e-5)
close("例題OU V_N主要項", 0.6 / (0.5 * mu1), 5.78, 5e-3)
close("例題OU 偏りの主要項", 0.25 * 0.2 * 2, 0.1, 1e-12)
for x in (1.0, 0.5):
    r = [(theory(ou_b, ou_mu, x, h)[0] + x) / h ** 2 for h in (0.1, 0.05)]
    close(f"偏り/h^2 -> κ2 c_b (x={x})", r[1], 0.2 * 2 * x, 3e-3)
    check(f"偏り/h^2 の誤差が h とともに減る (x={x})", abs(r[1] - 0.4 * x) < abs(r[0] - 0.4 * x))
# V_h - V_h^N = O(h), V_h^N h -> ||K||^2/mu
d = [theory(ou_b, ou_mu, 1.0, h) for h in (0.1, 0.05)]
q = [abs(t[1] - t[2]) / h for t, h in zip(d, (0.1, 0.05))]
check(f"|V_h-V_h^N|/h が有界 {q[0]:.3f}, {q[1]:.3f}", q[1] <= 1.1 * q[0])
close("h V_h^N -> ||K||^2/mu(1)", 0.05 * d[1][2], 0.6 / mu1, 0.02)

# 例題: 釣り合う幅
h5 = 0.6 / (4 * 0.04 * 4 * mu1 * 400)
hs = h5 ** 0.2
close("例題 h*^5", h5, 0.01129, 5e-6)
close("例題 h*", hs, 0.41, 5e-3)
bias2, var = (hs ** 2 * 0.2 * 2) ** 2, 0.6 / (400 * hs * mu1)
close("例題 偏りの2乗", bias2, 0.0044, 5e-5)
close("例題 分散", var, 0.0177, 5e-5)
close("分散/偏りの2乗 = 4", var / bias2, 4.0, 1e-10)
close("和の平方根", np.sqrt(bias2 + var), 0.15, 5e-3)

# --- 二重井戸 ---
dw_b = lambda u: -4 * u * (u * u - 1)
dw_mu = lambda u: np.exp(-2 * (u * u - 1) ** 2)
a0 = theory(dw_b, dw_mu, 0.0, 0.25)
a1 = theory(dw_b, dw_mu, 1.0, 0.25)
close("二重井戸 V_h(1)", a1[1], 2.52, 5e-3)
close("二重井戸 V_h^N(1)", a1[2], 3.82, 5e-3)
close("二重井戸 V_h(0)", a0[1], 28.97, 5e-3)
close("二重井戸 V_h^N(0)", a0[2], 23.44, 5e-3)
close("分散の比", a0[2] / a1[2], 6.13, 5e-3)
close("窓の重みの比", a1[3] / a0[3], 6.39, 5e-3)
close("κ_h(0)", a0[3], 0.101, 5e-4)
close("κ_h(1)", a1[3], 0.645, 5e-4)
close("mu(0)/mu(1)", dw_mu(0) / dw_mu(1), np.exp(-2), 1e-12)

# --- 表: 必要な観測期間 (sd<=0.5 なら T >= V/0.25) ---
need = {1.0: (0.135, 95, 15), 0.7: (0.017, 235, 5.3), 0.5: (0.00034, 3700, 2.1)}
for s, (ratio, t0, t1) in need.items():
    mu = lambda u, s=s: np.exp(-2 * (u * u - 1) ** 2 / s ** 2)
    close(f"表 σ={s} mu比", mu(0) / mu(1), ratio, 0.03 * ratio)
    for x, want in ((0.0, t0), (1.0, t1)):
        kap = theory(dw_b, mu, x, 0.25, sigma=s)[3]
        got = s ** 2 * 0.6 / (0.25 * kap) / 0.25
        close(f"表 σ={s} x={x} のT", got, want, 0.02 * want)

# --- 帯の例題 ---
close("帯 x=0", np.sqrt(3 / 8.1), 0.61, 5e-3)
close("帯 x=1", np.sqrt(3 / 61), 0.22, 5e-3)
close("滞在の比", 61 / 8.1, 7.5, 0.05)

# --- 反例 ---
Ka = lambda v: 6 * v * (1 - v) if 0 <= v <= 1 else 0.0
close("非対称核 ∫K", quad(Ka, 0, 1), 1.0, 1e-12)
close("非対称核 ∫vK", quad(lambda v: v * Ka(v), 0, 1), 0.5, 1e-12)
h = 1e-3
x = 1.0
num = quad(lambda v: Ka(v) * (-(x + h * v)) * ou_mu(x + h * v), 0, 1)
den = quad(lambda v: Ka(v) * ou_mu(x + h * v), 0, 1)
close("非対称核 偏り/h -> b'/2", (num / den + x) / h, -0.5, 2e-3)
kb = lambda y: -2 * y + abs(y)
kmu = lambda y: np.exp(-y * y) if y > 0 else np.exp(-3 * y * y)
h = 1e-3
num = quad(lambda v: epan(v) * kb(h * v) * kmu(h * v), -1, 1, [0])
den = quad(lambda v: epan(v) * kmu(h * v), -1, 1, [0])
close("折れのあるb: b*_h/h -> 3/8", num / den / h, 0.375, 1e-4)
for a in (0.3, 1.0, 2.5):
    G = quad(lambda t: np.exp(-(a - t) ** 2 / (2 * t)) / np.sqrt(2 * np.pi * t) if t > 0 else 0.0, 0, a) \
        + quad(lambda t: np.exp(-(a - t) ** 2 / (2 * t)) / np.sqrt(2 * np.pi * t), a, np.inf)
    close(f"過渡的な例 G({a})=1", G, 1.0, 1e-7)

# --- 密度の窓の平均: tau_h^2 の h->0 の極限 (OU) ---
m = lambda u: np.exp(-u * u) / np.sqrt(np.pi)
Pi = lambda u: N.cdf(u * np.sqrt(2))
SF = lambda u: N.sf(u * np.sqrt(2))
x = 0.5


def tau2(h):
    K = lambda u: epan((u - x) / h) / h
    kap = quad(lambda u: K(u) * m(u), x - h, x + h)
    mid = quad(lambda u: (quad(lambda v: K(v) * m(v), x - h, u) - kap * Pi(u)) ** 2 / m(u), x - h, x + h)
    left = kap ** 2 * quad(lambda u: Pi(u) ** 2 / m(u), -8, x - h)
    right = kap ** 2 * quad(lambda u: SF(u) ** 2 / m(u), x + h, 8)
    return 4 * (left + mid + right)


lim = 4 * m(x) ** 2 * (quad(lambda u: Pi(u) ** 2 / m(u), -8, x) + quad(lambda u: SF(u) ** 2 / m(u), x, 8))
e1, e2 = abs(tau2(0.02) - lim) / lim, abs(tau2(0.002) - lim) / lim
check(f"tau_h^2 -> 極限（相対誤差 h=0.02: {e1:.4f}, h=0.002: {e2:.5f}）", e2 < 3e-3 and e2 < e1 / 5)

# --- 離散観測 ---
close("例題 窓: ドリフトの目安", np.sqrt(1 / 10), 0.32, 5e-3)
close("例題 窓: 拡散 Δ=0.01", np.sqrt(2 / 1000), 0.045, 5e-4)
close("例題 窓: 拡散 Δ=1", np.sqrt(2 / 10), 0.45, 5e-3)
th, s2, y = 1.3, 0.8, 0.7
for D in (1e-3, 1e-4):
    second = (np.expm1(-th * D) ** 2 * y * y - s2 * np.expm1(-2 * th * D) / (2 * th)) / D
    close(f"a_hat の偏り/Δ (Δ={D})", (second - s2) / D, th ** 2 * y ** 2 - th * s2, 20 * D)
close("OU 固定Δ=1 の傾き", 1 - np.exp(-1), 0.63, 5e-3)

# --- 固有対 ---
close("kappa Δ=1", np.exp(-np.pi ** 2 / 2), 0.0072, 5e-5)
k01 = np.exp(-np.pi ** 2 * 0.1 / 2)
close("kappa Δ=0.1", k01, 0.61, 5e-3)
close("sigma^2 の誤差", 2 * 0.01 / (np.pi ** 2 * 0.1 * k01), 0.033, 5e-4)
close("緩和時間 1/λ", 2 / np.pi ** 2, 0.2, 5e-3)
xs = 0.3
for u, du, iu, lam in (
    (np.cos(np.pi * xs), -np.pi * np.sin(np.pi * xs), np.sin(np.pi * xs) / np.pi, np.pi ** 2 / 2),
    (np.cos(2 * np.pi * xs), -2 * np.pi * np.sin(2 * np.pi * xs), np.sin(2 * np.pi * xs) / (2 * np.pi), 2 * np.pi ** 2),
):
    close("固有対の式 (反射ブラウン運動, σ^2=1.7)", -2 * (1.7 * lam) * iu / du, 1.7, 1e-10)
# 係数が定数でない場合: 有限体積で固有対を作り、a を戻す
n = 600
dx = 1 / n
c = (np.arange(n) + 0.5) * dx
f = np.arange(1, n) * dx
afun = lambda z: 1 + 0.5 * z
bfun = lambda z: 0.4 - z
g = np.linspace(0, 1, 20001)
I = np.concatenate([[0], integrate.cumulative_trapezoid(2 * bfun(g) / afun(g), g)])
mufun = lambda z: np.exp(np.interp(z, g, I)) / afun(z)
S = 0.5 * afun(f) * mufun(f) / dx ** 2
diag = np.zeros(n)
diag[:-1] += S
diag[1:] += S
w = mufun(c)
lam, vec = linalg.eigh_tridiagonal(diag / w, -S / np.sqrt(w[:-1] * w[1:]), select="i", select_range=(1, 1))
u = vec[:, 0] / np.sqrt(w)
du = np.diff(u) / dx
iu = np.cumsum(u * w)[:-1] * dx
arec = -2 * lam[0] * iu / (mufun(f) * du)
err = np.max(np.abs(arec[n // 10: -n // 10] - afun(f)[n // 10: -n // 10]))
check(f"固有対の式 (a=1+x/2, b=0.4-x) 最大誤差 {err:.2e}", err < 1e-4)
check("u_1' は内側で符号が一定", np.all(du > 0) or np.all(du < 0))
s = 2.7
close("率の次数 σ^2 (ρ=1)", s / (2 * s + 3), s / (2 * s + 2 * 1 + 1), 1e-14)
close("率の次数 b (ρ=2)", (s - 1) / (2 * s + 3), (s - 1) / (2 * (s - 1) + 2 * 2 + 1), 1e-14)

# --- モデル選択 ---
rng = np.random.default_rng(10)
for k, r in ((1, 1), (2, 3)):
    p = k + r
    A = rng.standard_normal((p, p))
    G = A @ A.T + p * np.eye(p)
    M = rng.standard_normal(p)
    E = np.eye(p)[:, :k]
    lam1 = M @ np.linalg.solve(G, M) - (E.T @ M) @ np.linalg.solve(E.T @ G @ E, E.T @ M)
    th1 = np.linalg.solve(G, M)[k:]
    Sc = G[k:, k:] - G[k:, :k] @ np.linalg.solve(G[:k, :k], G[:k, k:])
    close(f"入れ子: シューア補行列の形 (k={k},r={r})", lam1, th1 @ Sc @ th1, 1e-10)
    h2 = linalg.sqrtm(G).real
    P = h2 @ E @ np.linalg.solve(E.T @ G @ E, E.T @ h2)
    check(f"射影 P^2=P, rank=k (k={k},r={r})", np.allclose(P @ P, P) and np.linalg.matrix_rank(P) == k)
    check("(I^-1)_11 = S^-1", np.allclose(np.linalg.inv(G)[k:, k:], np.linalg.inv(Sc)))
close("tr(I^-1 V)", 0.5 / 1.5, 1 / 3, 1e-14)
close("演習B2 罰則の差", 2 - 2 * 0.5 / 1.5, 4 / 3, 1e-14)
close("演習B2 極限の係数", 1.5 * 0.5 / 1.5 ** 2, 1 / 3, 1e-14)
close("演習B2 Z の分散", 0.5 / 1.5 ** 2, 2 / 9, 1e-14)
close("P(chi2_1>2)", stats.chi2.sf(2, 1), 0.157, 5e-4)
close("演習C1 eta=0", N.sf(np.sqrt(2)) + N.cdf(-np.sqrt(2)), 0.157, 5e-4)
close("P(chi2_1>log400)", stats.chi2.sf(np.log(400), 1), 0.014, 5e-4)
G = np.array([[110.0, -24], [-24, 200]])
cv = np.array([100.0, 1.2])
Lam = cv @ np.linalg.solve(G, cv) - cv[0] ** 2 / G[0, 0]
close("例題AIC Λ", Lam, 2.72, 5e-3)
schur = G[1, 1] - G[0, 1] ** 2 / G[0, 0]
num = cv[1] - G[1, 0] * cv[0] / G[0, 0]
close("例題AIC 分子", num, 23.02, 5e-3)
close("例題AIC 分母", schur, 194.76, 5e-3)
close("例題AIC log200", np.log(200), 5.30, 5e-3)
th2 = num / schur
half = 1.96 / np.sqrt(schur)
close("プロファイル theta2", th2, 0.118, 5e-4)
close("プロファイル 半幅", half, 0.140, 5e-4)
close("区間の下端", th2 - half, -0.022, 5e-4)
close("区間の上端", th2 + half, 0.259, 5e-4)
close("chi2_1 5%点", stats.chi2.ppf(0.95, 1), 3.84, 5e-3)
T = 7.0
close("定常OU Var(X_T-X_0)", 2 * 0.5 * (1 - np.exp(-T)), 1 - np.exp(-T), 1e-14)

# --- 適合度 ---
xv = [1.0, 0.9, -0.2, 0.3, 0.1]
z = [(xv[i] - xv[i - 1] / 2) / np.sqrt(0.375) for i in range(1, 5)]
for zi, zw, uw in zip(z, (0.65, -1.06, 0.65, -0.08), (0.742, 0.145, 0.742, 0.468)):
    close("例題PIT z", zi, zw, 5e-3)
    close("例題PIT U (付表: z を小数2桁)", N.cdf(round(zi, 2)), uw, 5e-4)
close("推定後の分散係数 z=0", 0.25 - N.pdf(0) ** 2, 0.25 - 1 / (2 * np.pi), 1e-14)
close("同 数値", 0.25 - 1 / (2 * np.pi), 0.091, 5e-4)
for zz in (0.0, 0.8):
    errs = []
    for nn in (50, 500):
        s = np.sqrt(1 - 1 / nn)
        a = zz / s
        p = N.cdf(a)
        rho = -1 / (nn - 1)
        C = quad(lambda r: np.exp(-a * a / (1 + r)) / (2 * np.pi * np.sqrt(1 - r * r)), 0, rho)
        errs.append(abs(p * (1 - p) + (nn - 1) * C - (N.cdf(zz) * N.sf(zz) - N.pdf(zz) ** 2)))
    check(f"n Var F_n の極限 (z={zz}) 誤差 {errs[0]:.2e} -> {errs[1]:.2e}", errs[1] < errs[0] / 5 and errs[1] < 1e-3)
# 演習B3: n=2 では残差が反対符号
Z = rng.standard_normal((1000, 2))
R = Z - Z.mean(axis=1, keepdims=True)
check("演習B3 両方正の残差はない", not np.any((R[:, 0] > 0) & (R[:, 1] > 0)))
close("演習B3 残差の分散", 1 - 1 / 2, 0.5, 1e-14)
# 演習C2: 残差は (mu, sigma) によらない
Zc = rng.standard_normal(7)


def resid(mu, sig, D=0.3):
    d = mu * D + sig * np.sqrt(D) * Zc
    mh = d.sum() / (7 * D)
    sh = np.sqrt(np.sum((d - mh * D) ** 2) / (7 * D))
    return (d - mh * D) / (sh * np.sqrt(D))


r1, r2 = resid(0.0, 1.0), resid(3.0, 0.2)
check("演習C2 残差が母数によらない", np.allclose(r1, r2))
check("演習C2 和0・2乗和n", abs(r1.sum()) < 1e-10 and abs(np.sum(r1 ** 2) - 7) < 1e-10)
# 演習A2: 偏りの係数
th, sg, xx = 1.4, 0.7, 0.6
close("演習A2 b' mu'/mu", (-th) * (-2 * th * xx / sg ** 2), 2 * th ** 2 * xx / sg ** 2, 1e-12)
close("KS 5%点の表の値", stats.kstwobign.ppf(0.95), 1.36, 5e-3)
close("表の棄却点 n=200（有限標本の分布）", stats.kstwo.ppf(0.95, 200), 0.095, 5e-4)

# 罰則の系(c): I - I E (E'IE)^-1 E'I の2次形式は、I^{1/2}E の像の直交補への射影の長さの2乗
Im = np.array([[2.0, 1.2], [1.2, 1.5]])
Ih = linalg.sqrtm(Im).real
th0 = np.linalg.solve(Ih, np.array([1.0, 0.0]))
E1 = np.array([[1.0], [0.0]])
val = th0 @ (Im - Im @ E1 @ np.linalg.solve(E1.T @ Im @ E1, E1.T @ Im)) @ th0
q = Ih @ E1
res = Ih @ th0 - q @ np.linalg.lstsq(q, Ih @ th0, rcond=None)[0]
close("系(c) 射影の恒等式", val, res @ res, 1e-12)
check("系(c) 後ろが0でなければ正", abs(th0[1]) > 0.1 and val > 1e-3)
# 演習C2(3): D=σ̂^2（残差の関数でない）では n=3, B=1, α=1/2 で水準が破れる
close("演習C2 条件を外した反例 P(chi2_2<3)", stats.chi2.cdf(3, 2), 1 - np.exp(-1.5), 1e-14)
check("同 水準超え", stats.chi2.cdf(3, 2) > 0.5)
# 演習D1: 二重井戸の c_b と零点
for xx in (0.3, 0.8, 1.0):
    cb = -12 * xx + (4 - 12 * xx ** 2) * (-8 * xx * (xx ** 2 - 1))
    close(f"二重井戸 c_b({xx})", cb, 4 * xx * (24 * xx ** 4 - 32 * xx ** 2 + 5), 1e-10)
roots = np.sqrt(np.roots([24, -32, 5]).real)
close("c_b の零点 小", roots.min(), 0.43, 5e-3)
close("c_b の零点 大", roots.max(), 1.07, 5e-3)

# 10節の表の D_T/T: 刻み 0.005 のオイラー法の連鎖の定常分布（格子上の反復）
dt = 0.005
dxg = np.sqrt(dt) / 5
gg = np.arange(-2.6, 2.6 + dxg / 2, dxg)
mean = gg + dw_b(gg) * dt
half_w = int(6 * np.sqrt(dt) / dxg) + 1
base = np.rint((mean - gg[0]) / dxg).astype(int)
P = np.zeros((len(gg), len(gg)))
for k in range(-half_w, half_w + 1):
    j = base + k
    ok = (j >= 0) & (j < len(gg))
    P[j[ok], np.nonzero(ok)[0]] = np.exp(-(gg[j[ok]] - mean[ok]) ** 2 / (2 * dt)) * dxg / np.sqrt(2 * np.pi * dt)
P /= P.sum(axis=0)
A = P - np.eye(len(gg))
A[0] = 1.0
rhs = np.zeros(len(gg))
rhs[0] = 1.0
stat = np.linalg.solve(A, rhs)
for x, want in ((0.0, 0.103), (1.0, 0.638)):
    v = (gg - x) / 0.25
    close(f"オイラー連鎖の窓の平均 x={x}", float(np.sum(0.75 * np.clip(1 - v * v, 0, None) / 0.25 * stat)), want, 6e-4)

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
if FAILS:
    print(f"FAILED {len(FAILS)}: " + "; ".join(FAILS))
    sys.exit(1)
print("ALL OK")
