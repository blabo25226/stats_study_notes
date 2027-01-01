# -*- coding: utf-8 -*-
"""記号統一のあとの式の検算（SDE の6ノート、接続・カタログ、物理の3ノート）。
記号は統一後のもの: 拡散行列 a、拡散係数 D=a/2、小ノイズ eps=2D、水準 m、分解速度 delta、移動度 1/gamma、熱 Q は系が受け取る向きを正。
"""
import sys
import numpy as np
import sympy as sp
from scipy import integrate, optimize
from scipy.linalg import eigh_tridiagonal, solve_continuous_lyapunov

sys.stdout.reconfigure(encoding="utf-8")
bad = []


def ck(name, ok, info=""):
    print(("OK " if ok else "NG ") + name, info)
    if not ok:
        bad.append(name)


def zero(e):
    return sp.simplify(sp.expand(sp.powsimp(sp.expand(e)))) == 0


x, y, k, dl, ka, m, sg, D, eps, ga, T, s = sp.symbols("x y k delta kappa m sigma D epsilon gamma T s", positive=True)

# ---------- CIR・CLE（水準 m、分解速度 delta） ----------
flux0 = lambda b, a, logp: zero(2 * b / a - sp.diff(sp.log(a), x) - sp.diff(logp, x))
ck("CIR の定常分布", flux0(ka * (m - x), sg ** 2 * x, (2 * ka * m / sg ** 2 - 1) * sp.log(x) - 2 * ka * x / sg ** 2))
Sp = sp.exp(2 * ka * x / sg ** 2 - 2 * ka * m / sg ** 2 * sp.log(x))
ck("CIR の尺度関数", zero(sp.diff(sp.log(Sp), x) + 2 * ka * (m - x) / (sg ** 2 * x)))
# CLE: Y = X + k/delta → dY=(2k-delta Y)dt+sqrt(delta Y)dW, ガンマ（形状 4k/delta, 率 2）
ck("CLE の定常分布", flux0(2 * k - dl * x, dl * x, (4 * k / dl - 1) * sp.log(x) - 2 * x))
al, be = 4 * k / dl, 2
ck("CLE のキュムラント", zero(al / be - k / dl - k / dl) and zero(al / be ** 2 - k / dl) and zero(2 * al / be ** 3 - k / dl) and
   zero(6 * al / be ** 4 - 3 * k / (2 * dl)))

# ---------- 多変量OU（a を拡散行列に） ----------
w = 1.7
A = np.array([[-1.0, w], [-w, -1.0]])
a = 2 * np.eye(2)
S = solve_continuous_lyapunov(A, -a)
Q = -(A @ S + a / 2)
ep1 = -2 * np.trace(Q @ np.linalg.inv(a) @ Q @ np.linalg.inv(S))
ck("回転つき OU のエントロピー生成率 2 w^2", np.allclose(S, np.eye(2)) and abs(ep1 - 2 * w ** 2) < 1e-10)
rng = np.random.default_rng(20261224)
A = -np.eye(3) * 2 + 0.6 * rng.normal(size=(3, 3))
Sg = rng.normal(size=(3, 3))
a = Sg @ Sg.T
S = solve_continuous_lyapunov(A, -a)
Q = -(A @ S + a / 2)
Si, ai = np.linalg.inv(S), np.linalg.inv(a)
ck("一般の OU: 2つの式の一致と反対称性", np.allclose(Q, -Q.T) and
   np.isclose(-2 * np.trace(Q @ ai @ Q @ Si), 2 * np.trace(A.T @ ai @ A @ S) + np.trace(A)) and
   np.allclose(A, -(a / 2 + Q) @ Si))
A2 = -a @ np.diag([1.0, 2.0, 0.5])  # A a = a A^T を満たす例
S2 = solve_continuous_lyapunov(A2, -a)
ck("A a = a A^T なら S = -A^{-1}a/2", np.allclose(A2 @ a, a @ A2.T) and np.allclose(S2, -np.linalg.inv(A2) @ a / 2))

# ---------- 二重井戸: sqrt(2D) dW ----------
U = lambda z: z ** 4 / 4 - z ** 2 / 2


def mfpt(D_, x0, l):
    z = np.linspace(-2.5, l, 40001)
    h = z[1] - z[0]
    inner = np.concatenate([[0], np.cumsum((np.exp(-U(z[1:]) / D_) + np.exp(-U(z[:-1]) / D_)) / 2 * h)])
    g = np.exp(U(z) / D_) * inner / D_
    i0 = np.searchsorted(z, x0)
    return integrate.trapezoid(g[i0:], z[i0:])


kr = lambda D_: np.pi / np.sqrt(2) * np.exp(1 / (4 * D_))
rt = [mfpt(D_, -1, 0) / kr(D_) for D_ in (0.08, 0.05, 0.03)]
ck("Kramers の比 1.14, 1.10, 1.05", np.allclose(rt, [1.14, 1.10, 1.05], atol=6e-3), np.round(rt, 4))


def gap(D_, tilt=0.0, n=3000, R=2.6):
    z = np.linspace(-R, R, n)
    h = z[1] - z[0]
    V = U(z) + tilt * z
    Vm = U(z[:-1] + h / 2) + tilt * (z[:-1] + h / 2)
    up = D_ / h ** 2 * np.exp(-(Vm - V[:-1]) / D_)
    dn = D_ / h ** 2 * np.exp(-(Vm - V[1:]) / D_)
    d = np.zeros(n)
    d[:-1] += up
    d[1:] += dn
    return eigh_tridiagonal(d, -np.sqrt(up * dn), select="i", select_range=(1, 1))[0][0]


r2 = [gap(D_) / (np.sqrt(2) / np.pi * np.exp(-1 / (4 * D_))) for D_ in (0.1, 0.05, 0.03)]
ck("スペクトルギャップ/2k = 0.908, 0.915, 0.949", np.allclose(r2, [0.908, 0.915, 0.949], atol=2e-3), np.round(r2, 4))
D_ = 0.025
rts = np.sort(np.real(np.roots([1, 0, -1, 0.1])))
kk = [np.sqrt((3 * rts[i] ** 2 - 1) * abs(3 * rts[1] ** 2 - 1)) / (2 * np.pi) *
      np.exp(-(U(rts[1]) + 0.1 * rts[1] - U(rts[i]) - 0.1 * rts[i]) / D_) for i in (0, 2)]
ck("非対称井戸 0.941", abs(gap(D_, 0.1) / sum(kk) - 0.941) < 2e-3, gap(D_, 0.1) / sum(kk))

# ---------- 小ノイズの規約 eps = 2D、V = 2U ----------
u = sp.Function("u")(x)
z1, z2 = sp.symbols("z1 z2", real=True)
Lst = lambda p_, b_, a_: -sp.diff(b_ * p_, x) + sp.diff(a_ * p_, x, 2) / 2
ck("sqrt(eps) 側と sqrt(2D) 側の定常密度", zero(Lst(sp.exp(-2 * u / eps), -sp.diff(u, x), eps) * sp.exp(2 * u / eps)) and
   zero(Lst(sp.exp(-u / D), -sp.diff(u, x), 2 * D) * sp.exp(u / D)) and zero((2 * u / eps).subs(eps, 2 * D) - u / D))
ck("Hamilton-Jacobi（a=1, V=2u）", zero(-sp.diff(u, x) * sp.diff(2 * u, x) + sp.diff(2 * u, x) ** 2 / 2))
# 7.5節（確率物理）: b = -a0 grad V/2 + l, l.grad V = 0 → HJ と Lyapunov 性
a0 = sp.Matrix([[2, sp.Rational(1, 2)], [sp.Rational(1, 2), 1]])
V = z1 ** 2 + z1 * z2 + 2 * z2 ** 4
gV = sp.Matrix([sp.diff(V, z1), sp.diff(V, z2)])
l = sp.Matrix([-gV[1], gV[0]]) * (1 + z1 ** 2)
b = -a0 * gV / 2 + l
ck("直交分解・HJ・Lyapunov 性", sp.expand((b.T * gV)[0] + (gV.T * a0 * gV)[0] / 2) == 0)
# SPDE の Galerkin 1モード: du=-E' dt+sqrt(2D)dW, D=1/2 で e^{-2E}
ck("SPDE の規約 D=1/2", zero((Lst(sp.exp(-u / D), -sp.diff(u, x), 2 * D) * sp.exp(u / D)).subs(D, sp.Rational(1, 2))))
# 無次元化: x=l x~, U=dU U~, t=gamma l^2/dU t~ → ノイズ係数^2 = 2 kT/dU
ell, dU, kT = sp.symbols("ell DeltaU kT", positive=True)
t0 = ga * ell ** 2 / dU
ck("無次元化のノイズ強度 2 kT/dU", zero((2 * kT / ga) * t0 / ell ** 2 - 2 * kT / dU))

# ---------- 大偏差（傾向関数 a_r） ----------
R0, p = sp.symbols("R0 p", positive=True)
ap, am = R0 * x * (1 - x), x
ck("SIS の CLE の指数", zero(sp.diff(2 * x - 0, x) - 2) and
   abs(integrate.quad(lambda z: 2 * (2 * (1 - z) - 1) / (2 * (1 - z) + 1), 0, 0.5)[0] - (2 * 0.5 - 2 * np.log(1.5))) < 1e-12 and
   abs(integrate.quad(lambda z: np.log(2 * (1 - z)), 0, 0.5)[0] - (np.log(2) - 0.5)) < 1e-12)
Bb, alf = sp.symbols("B alpha", positive=True)
E_ = dl * x * (1 + Bb) / (Bb * (alf + dl * x))
ck("バースト産生の根（delta）", zero(alf * (1 / (1 - Bb * (E_ - 1)) - 1) + dl * x * (1 / E_ - 1)))

# ---------- 体系1: Fourier（e^{-ikx}） ----------
P = lambda z: 1 / (np.pi * (1 - z ** 2 + z ** 4))
kv = 1.3
phat = 2 * integrate.quad(lambda z: P(z) * np.cos(kv * z), 0, 400, limit=2000)[0]
c3 = np.sqrt(3) / 2
ph = lambda q: np.exp(-q / 2) * (np.cos(c3 * q) + np.sin(c3 * q) / np.sqrt(3))
ck("Cauchy ノイズの4次ポテンシャル p と phat", abs(phat - ph(kv)) < 1e-6)
q_ = sp.symbols("q", positive=True)
phs = sp.exp(-q_ / 2) * (sp.cos(sp.sqrt(3) / 2 * q_) + sp.sin(sp.sqrt(3) / 2 * q_) / sp.sqrt(3))
# 定常方程式: 0 = d(x^3 p) - |k| p → (ik)(-i) phat''' = k phat
ck("定常方程式の Fourier 変換", zero((sp.I * q_) * (-sp.I) * sp.diff(phs, q_, 3) - q_ * phs))
gs = np.exp(-(kv ** 2) / 2)  # 規則 (x^3 g)^ = (i d/dk)^3 g^ を Gauss 密度で確認（虚部）
num = -integrate.quad(lambda z: z ** 3 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * np.sin(kv * z), -12, 12)[0]
kk_ = sp.symbols("k_", real=True)
sym = complex((sp.I ** 3 * sp.diff(sp.exp(-kk_ ** 2 / 2), kk_, 3)).subs(kk_, kv).evalf())
ck("変換規則の符号", abs(sym - 1j * num) < 1e-8)
# バースト: 形状 kb/delta、尺度 m のガンマ分布
kb = sp.symbols("k_b", positive=True)
pih = (1 + m * s) ** (-kb / dl)
ck("転写・翻訳バーストの定常分布", zero((-dl * s * sp.diff(pih, s) - kb * (1 - 1 / (1 + m * s)) * pih) / pih))

# ---------- 物理 ----------
# テレグラフモデルの平均と Fano 因子（分解速度 delta）
kon, koff, sr = sp.symbols("k_on k_off s_r", positive=True)
g1, n1, gn, n2 = sp.symbols("g1 n1 gn n2")
sol = sp.solve([kon * (1 - g1) - koff * g1, sr * g1 - dl * n1, kon * n1 - (kon + koff + dl) * gn + sr * g1,
                sr * g1 + dl * n1 + 2 * sr * gn - 2 * dl * n2], [g1, n1, gn, n2], dict=True)[0]
fano = (sol[n2] - sol[n1] ** 2) / sol[n1]
ck("テレグラフモデルの Fano 因子", sp.simplify(fano - 1 - sr * koff / ((kon + koff) * (kon + koff + dl))) == 0 and
   sp.simplify(sol[n1] - sr / dl * kon / (kon + koff)) == 0)
# 移動度 1/gamma: 平衡で J=0 → D = kT/gamma、Green-Kubo
ck("Einstein の関係式", sp.solve(sp.Eq(-1 / ga + D / kT, 0), D)[0] == kT / ga)
tt, mm = sp.symbols("t M", positive=True)
ck("Green-Kubo: 1/gamma = beta int <vv>", zero(sp.integrate(kT / mm * sp.exp(-ga * tt / mm), (tt, 0, sp.oo)) / kT - 1 / ga))
# 粘性率 mu: Stokes-Einstein と惰行距離、Reynolds 数
visc, R_ = 1e-3, 1e-6
gm = 6 * np.pi * visc * R_
ms = 4 / 3 * np.pi * R_ ** 3 * 1e3
ck("粘性率 mu を使う数値", abs(4.1e-21 / gm * 1e12 - 0.2) < 0.03 and abs(ms / gm - 2.2e-7) < 1e-8 and abs(ms / gm * 30e-6 / 7e-12 - 1) < 0.1)

# 熱の符号: 動く調和トラップで dU = dQ + dW（Stratonovich は中点）、力を止めた一定速度の定常状態で q=-Q>0
kap, vel, kTn, gn_, dt = 1.0, 0.8, 1.0, 1.0, 1e-3
M, NT = 20000, 4000
X = rng.normal(size=M) * np.sqrt(kTn / kap) - gn_ * vel / kap  # 共動系の定常分布
lamb = 0.0
Un = lambda X_, l_: kap * (X_ - l_) ** 2 / 2
Qh = np.zeros(M)
Wk = np.zeros(M)
U0 = Un(X, lamb)
for _ in range(NT):
    Xn = X - kap * (X - lamb) / gn_ * dt + np.sqrt(2 * kTn / gn_ * dt) * rng.normal(size=M)
    ln = lamb + vel * dt
    Qh += kap * ((X + Xn) / 2 - (lamb + ln) / 2) * (Xn - X)
    Wk += -kap * ((X + Xn) / 2 - (lamb + ln) / 2) * (ln - lamb)
    X, lamb = Xn, ln
tm = NT * dt
ck("第一法則 dU = d'Q + d'W（道ごと）", np.abs(Un(X, lamb) - U0 - Qh - Wk).max() < 1e-9)
ck("散逸する熱 q=-Q の平均は gamma v^2 t", abs(-Qh.mean() / (gn_ * vel ** 2 * tm) - 1) < 5 * Qh.std() / np.sqrt(M) / (gn_ * vel ** 2 * tm) + 2e-3,
   (-Qh.mean(), gn_ * vel ** 2 * tm))

print("\n不一致:", bad)
