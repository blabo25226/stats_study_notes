"""第3章の本文と解答の数値・有限の反例・恒等式を確かめる。不一致なら非0で終わる。

本文の式を写すだけにせず、別の計算（総当たり、SymPy の厳密計算、数値積分、
アルゴリズムをそのまま動かした軌跡）で突き合わせる。乱数は確かめる等式の入力を作るためだけに使う。
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
from scipy import integrate, optimize

rng = np.random.default_rng(20260303)
N_CHECK = 0


def ok(cond, msg):
    global N_CHECK
    assert cond, msg
    N_CHECK += 1


def close(a, b, tol=1e-10):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


relu = lambda z: np.maximum(z, 0.0)

# ---------------------------------------------------------------- 最初の問いの表
ok(100 ** 50 == 10 ** 100, "100^50")
ok(close(50.0 ** 50, 8.88e84, 1e-3), "50^50")
ok(close(2.0 ** -50, 8.88e-16, 1e-3), "2^-50")
# 幅2、重み ±1 の総当たり：恒等写像で |Wh|^2 の平均は 2|h|^2、ReLU を通すとその半分
for h in (np.array([1.0, 0.0]), np.array([1.0, 1.0]), np.array([3.0, -1.0])):
    vals, valr = [], []
    for s in itertools.product([-1.0, 1.0], repeat=4):
        a = np.array(s).reshape(2, 2) @ h
        vals.append(a @ a)
        valr.append(relu(a) @ relu(a))
    ok(close(np.mean(vals), 2 * (h @ h)), "width-2 identity")
    ok(close(np.mean(valr), h @ h), "width-2 relu")
# 本文の2層目：h=(1,1) なら a_i は 2,0,0,-2
ok(sorted(s1 + s2 for s1 in (-1, 1) for s2 in (-1, 1)) == [-2, 0, 0, 2], "a_i values")

# ---------------------------------------------------------------- 定理（前向き）：総当たり
# 幅 3->2->2->2、重みは各層で ±s_l（等確率、対称）、ReLU と恒等写像。2^(6+4+4) 通りを全部たどる。
def enum_forward(actname, x, dims, svals):
    """各層 l の E[(a_i)^2]（i ごと）と E|h|^2 を厳密に（全通りの平均で）返す。"""
    shapes = [(dims[l + 1], dims[l]) for l in range(len(dims) - 1)]
    nbits = sum(m * n for m, n in shapes)
    Ea2 = [np.zeros(m) for m, _ in shapes]
    Eh2 = [0.0 for _ in shapes]
    Epos = [np.zeros(m) for m, _ in shapes]
    cnt = 0
    for bits in itertools.product([-1.0, 1.0], repeat=nbits):
        pos = 0
        h = x
        for l, (m, n) in enumerate(shapes):
            W = svals[l] * np.array(bits[pos:pos + m * n]).reshape(m, n)
            pos += m * n
            a = W @ h
            Ea2[l] += a * a
            Epos[l] += (a > 0)
            h = relu(a) if actname == "relu" else a
            Eh2[l] += h @ h
        cnt += 1
    return [v / cnt for v in Ea2], [v / cnt for v in Eh2], [v / cnt for v in Epos]


x0 = np.array([1.0, -2.0, 0.5])
dims = [3, 2, 2, 2]
sv = [0.7, 1.3, 0.4]
for actname in ("relu", "id"):
    Ea2, Eh2, Epos = enum_forward(actname, x0, dims, sv)
    prev = x0 @ x0
    for l in range(3):
        # E[(a_i^{(l)})^2] = s_l^2 E|h^{(l-1)}|^2（すべての i）
        ok(np.allclose(Ea2[l], sv[l] ** 2 * prev, rtol=1e-12), f"forward identity {actname} l={l}")
        if actname == "relu":
            ok(close(Eh2[l], 0.5 * dims[l + 1] * sv[l] ** 2 * prev), f"relu half l={l}")
        else:
            ok(close(Eh2[l], dims[l + 1] * sv[l] ** 2 * prev), f"identity l={l}")
        prev = Eh2[l]
# ヒーの初期化：s_l^2=2/d_{l-1} なら E[(a_i^{(l)})^2]=2|x|^2/d_0 が l によらない
sv_he = [math.sqrt(2 / 3), math.sqrt(2 / 2), math.sqrt(2 / 2)]
Ea2, Eh2, _ = enum_forward("relu", x0, dims, sv_he)
for l in range(3):
    ok(np.allclose(Ea2[l], 2 * (x0 @ x0) / 3), f"He keeps scale l={l}")

# 反例：対称性を外す（P(W=2)=1/5, P(W=-1/2)=4/5）
pm = [(Fr(2), Fr(1, 5)), (Fr(-1, 2), Fr(4, 5))]
ok(sum(w * p for w, p in pm) == 0, "asym mean 0")
ok(sum(w * w * p for w, p in pm) == 1, "asym var 1")
ok(sum(max(w, 0) ** 2 * p for w, p in pm) == Fr(4, 5), "asym relu second moment 4/5 != 1/2")
# 反例：平均0を外す（W in {0,2} 等確率、h=(1,1)）
vals = [(w1 + w2) ** 2 for w1 in (0, 2) for w2 in (0, 2)]
ok(Fr(sum(vals), 4) == 6 and 1 * 2 == 2, "nonzero mean: E a^2 = 6 != s^2|h|^2 = 2")
# 反例：独立性を外す（学習を1歩した後）。w'=w-eta(wx-y)x の平均は eta*x*y
w, x, y, eta = sp.symbols("w x y eta", real=True)
wn = w - eta * (w * x - y) * x
ok(sp.simplify(wn.subs(w, 0) + (wn - wn.subs(w, 0)).subs(w, 0) - eta * x * y) == 0, "mean after one step")
ok(sp.expand(wn).coeff(w, 0) == eta * x * y, "E w' = eta x y when E w = 0")

# tanh：|tanh z - z| <= |z|^3/3、E tanh(a)^2 < E a^2
zs = np.linspace(-6, 6, 4801)
ok(np.all(np.abs(np.tanh(zs) - zs) <= np.abs(zs) ** 3 / 3 + 1e-15), "tanh cubic bound")
ok(np.all(np.abs(np.tanh(zs)) <= np.abs(zs) + 1e-15), "|tanh z|<=|z|")
for s2 in (0.01, 0.3, 1.0, 4.0):
    f = lambda z: np.tanh(z) ** 2 * math.exp(-z * z / (2 * s2)) / math.sqrt(2 * math.pi * s2)
    val = integrate.quad(f, -12 * math.sqrt(s2), 12 * math.sqrt(s2), points=[0])[0]
    ok(0 < val < s2, "E tanh^2 < E a^2")
# 小さい分散では比が 1 に近い（線形の近似）
f = lambda z: np.tanh(z) ** 2 * math.exp(-z * z / (2 * 1e-4)) / math.sqrt(2 * math.pi * 1e-4)
ok(abs(integrate.quad(f, -1, 1, points=[0])[0] / 1e-4 - 1) < 1e-3, "tanh nearly linear near 0")

# ---------------------------------------------------------------- 後ろ向き
# 線形の網（J=u.a^{(L+1)}）：E|delta^{(l)}|^2 = d_l s_{l+1}^2 E|delta^{(l+1)}|^2 を総当たりで
dims = [2, 3, 2, 2]  # d_0..d_3、L=2
sv = [0.9, 1.1, 0.6]
u = np.array([1.0, -2.0])
shapes = [(dims[l + 1], dims[l]) for l in range(3)]
E2 = np.zeros(3)  # E|delta^{(1)}|^2, E|delta^{(2)}|^2, E|delta^{(3)}|^2
cnt = 0
for bits in itertools.product([-1.0, 1.0], repeat=6 + 4):  # W^{(2)} (2x3) と W^{(3)} (2x2)
    W2 = sv[1] * np.array(bits[:6]).reshape(2, 3)
    W3 = sv[2] * np.array(bits[6:]).reshape(2, 2)
    d3 = u
    d2 = W3.T @ d3
    d1 = W2.T @ d2
    E2 += np.array([d1 @ d1, d2 @ d2, d3 @ d3])
    cnt += 1
E2 /= cnt
ok(close(E2[1], dims[2] * sv[2] ** 2 * E2[2]), "linear backward l=2")
ok(close(E2[0], dims[1] * sv[1] ** 2 * E2[1]), "linear backward l=1")

# 反例（独立の仮定 (B1) を外す）：幅1の線形の網、2乗損失、正規分布の重み
s, xx, yy = sp.symbols("s x y", positive=True)
w1, w2 = sp.symbols("w1 w2", real=True)
dens = lambda v: sp.exp(-v ** 2 / (2 * s ** 2)) / sp.sqrt(2 * sp.pi * s ** 2)
Eg = lambda expr: sp.simplify(sp.integrate(sp.integrate(expr * dens(w1) * dens(w2), (w1, -sp.oo, sp.oo)), (w2, -sp.oo, sp.oo)))
d2 = w2 * w1 * xx - yy
d1 = w2 * d2
actual = Eg(d1 ** 2)
formula = sp.simplify(s ** 2 * Eg(d2 ** 2))
ok(sp.simplify(actual - (3 * s ** 6 * xx ** 2 + s ** 2 * yy ** 2)) == 0, "linear sq-loss actual")
ok(sp.simplify(formula - (s ** 6 * xx ** 2 + s ** 2 * yy ** 2)) == 0, "linear sq-loss formula")
ok(sp.simplify(actual - formula - 2 * s ** 6 * xx ** 2) == 0, "difference 2 s^6 x^2")
# ±s の重みなら差が出ない（E w^4 = s^4）
vals_a, vals_f = [], []
for a1, a2 in itertools.product([-1.0, 1.0], repeat=2):
    dd2 = a2 * a1 * 0.5 * 0.5 * 1.3 - 0.7
    vals_a.append((a2 * 0.5 * dd2) ** 2)
    vals_f.append(dd2 ** 2)
ok(close(np.mean(vals_a), 0.25 * np.mean(vals_f)), "Rademacher: no gap")

# 幅1の ReLU の網：a1=w1 x (x=1), a2=w2 relu(a1), J=w3 relu(a2)
# delta2 = 1{a2>0} w3, delta1 = 1{a1>0} w2 delta2。正規分布で厳密に：
half2 = sp.integrate(w1 ** 2 * dens(w1), (w1, 0, sp.oo))  # E[w^2 1{w>0}] = s^2/2
ok(sp.simplify(half2 - s ** 2 / 2) == 0, "half second moment")
actual = sp.Rational(1, 2) * half2 * s ** 2           # P(w1>0) E[w2^2 1{w2>0}] E[w3^2]
chi1, chi2 = sp.Rational(1, 2), sp.Rational(1, 4)     # P(a1>0)=1/2, P(a2>0)=P(w1>0,w2>0)=1/4
Ed2 = chi2 * s ** 2
formula = s ** 2 * chi1 * Ed2
ok(sp.simplify(actual - s ** 4 / 4) == 0 and sp.simplify(formula - s ** 4 / 8) == 0, "relu width-1: s^4/4 vs s^4/8")
# モンテカルロでも同じ（確かめる側は別の方法）
ww = rng.standard_normal((3, 2_000_000))
a1 = ww[0]
a2 = ww[1] * relu(a1)
dl2 = (a2 > 0) * ww[2]
dl1 = (a1 > 0) * ww[1] * dl2
ok(abs(np.mean(dl1 ** 2) - 0.25) < 0.005, "MC relu width-1 actual 1/4")
ok(abs(np.mean(a2 > 0) - 0.25) < 0.002 and abs(np.mean(a2 == 0) - 0.5) < 0.002, "P(a2>0)=1/4, P(a2=0)=1/2")
ok(abs(np.mean(dl2 ** 2) - 0.25) < 0.005, "E delta2^2 = 1/4")

# ---------------------------------------------------------------- 深さ
ok(close(0.9 ** 50, 5.15e-3, 2e-3) and close(1.1 ** 50, 117.4, 1e-3), "0.9^50, 1.1^50")
ok(abs(math.log10(0.9) - (-0.0458)) < 5e-5 and abs(math.log10(1.1) - 0.0414) < 5e-5, "log table values")
ok(abs(10 ** (50 * -0.0458) - 5.13e-3) < 2e-5 and abs(10 ** (50 * 0.0414) - 117.5) < 0.2, "table-based values")
ok(abs(math.log10(5.13) - 0.7101) < 2e-4 and abs(math.log10(1.175) - 0.07) < 1e-3, "table lookups")
ok(0.9 ** 44 < 0.01 < 0.9 ** 43 and math.ceil(2 / 0.0458) == 44, "44 layers")
ok(close(math.sqrt(0.9 ** 50), 0.0718, 2e-3) and close(math.sqrt(1.1 ** 50), 10.83, 2e-3), "sd scale")
ok(close(0.99 ** 50, 0.605, 1e-3) and close(1.01 ** 50, 1.645, 1e-3), "0.99^50, 1.01^50")
ok(close(0.5 ** 50, 8.88e-16, 1e-3) and close(1.5 ** 30, 1.9175e5, 1e-4), "0.5^50, 1.5^30")

# ---------------------------------------------------------------- Adam の偏り補正
def ema(gs, beta):
    m, out = 0.0, []
    for g in gs:
        m = beta * m + (1 - beta) * g
        out.append(m)
    return np.array(out)


for beta in (0.0, 0.5, 0.9, 0.999):
    gs = rng.standard_normal(40)
    ms = ema(gs, beta)
    for t in (1, 2, 7, 40):
        closed = (1 - beta) * sum(beta ** (t - s_) * gs[s_ - 1] for s_ in range(1, t + 1))
        ok(close(ms[t - 1], closed), "EMA closed form")
        wts = np.array([(1 - beta) * beta ** (t - s_) for s_ in range(1, t + 1)])
        ok(close(wts.sum(), 1 - beta ** t), "weights sum to 1-beta^t")
# 期待値が時間で変わる例：E g_s = s
b, t = sp.symbols("beta t", positive=True)
for bb, tt in ((sp.Rational(9, 10), 2), (sp.Rational(9, 10), 30), (sp.Rational(1, 2), 5)):
    direct = (1 - bb) / (1 - bb ** tt) * sum(bb ** (tt - s_) * s_ for s_ in range(1, tt + 1))
    closed = tt - bb / (1 - bb) + tt * bb ** tt / (1 - bb ** tt)
    ok(sp.simplify(direct - closed) == 0, "trend example closed form")
ok(sp.Rational(29, 19) == (1 - sp.Rational(9, 10)) / (1 - sp.Rational(81, 100)) * (sp.Rational(9, 10) * 1 + 2), "t=2: 29/19")
ok(abs(29 / 19 - 1.526) < 1e-3, "29/19 = 1.526")
# 比の期待値：g=3 (1/2), -1 (1/2)。t=1 で mhat/sqrt(vhat)=sign(g)
ok(0.5 * 1 + 0.5 * (-1) == 0 and close(1 / math.sqrt(5), 0.4472, 1e-4), "ratio expectation 0 vs 0.447")


def adam_run(grad_fn, theta1, T, eta, b1=0.9, b2=0.999, eps=0.0, lam_l2=0.0, lam_w=0.0):
    """Adam（偏り補正あり）。lam_l2 は罰則（勾配に足す）、lam_w は AdamW の減衰。"""
    th = np.array(theta1, dtype=float)
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    out = [th.copy()]
    for t in range(1, T + 1):
        g = grad_fn(th, t) + lam_l2 * th
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t)
        vh = v / (1 - b2 ** t)
        th = th - eta * mh / (np.sqrt(vh) + eps) - eta * lam_w * th
        out.append(th.copy())
    return np.array(out)


# 最初の1歩の長さは eta（eps=0）
for scale in (1e-6, 1.0, 1e6):
    tr = adam_run(lambda th, t: scale * np.array([3.0, -0.2]), [0.0, 0.0], 1, 0.01)
    ok(np.allclose(np.abs(tr[1] - tr[0]), 0.01), "first Adam step has length eta")

# ---------------------------------------------------------------- Adam が逆の端へ進む例
def A_vals(beta, C):
    S = 1 + beta + beta ** 2
    return ((C * C + beta + beta ** 2) / S, (1 + beta * C * C + beta ** 2) / S, (1 + beta + beta ** 2 * C * C) / S)


def delta_star(beta, C):
    A1, A2, A3 = A_vals(beta, C)
    return 1 / math.sqrt(A2) + 1 / math.sqrt(A3) - C / math.sqrt(A1)


def online(method, theta1, T, eta, p, beta2, C, bias_corr=True):
    th, v, vhat, reg = float(theta1), 0.0, 0.0, 0.0
    starts, vs = [], []
    for t in range(1, T + 1):
        if t % 3 == 1:
            starts.append(th)
        g = C if t % 3 == 1 else -1.0
        reg += g * (th + 1)
        et = eta / t ** p
        if method == "sgd":
            step = et * g
        else:
            v = beta2 * v + (1 - beta2) * g * g
            if method == "amsgrad":
                vhat = max(vhat, v)
                den = vhat
            else:
                den = v / (1 - beta2 ** t) if (bias_corr and beta2 > 0) else v
            step = et * g / math.sqrt(den)
        vs.append(v)
        th = min(1.0, max(-1.0, th - step))
    starts.append(th)
    return th, reg, starts, vs


# v の極限 A_1, A_2, A_3
for beta, C in ((0.1, 3.0), (0.4, 3.0), (0.9, 5.0), (0.0, 3.0)):
    _, _, _, vs = online("adam", 0.0, 3000, 0.01, 0.0, beta, C)
    A = A_vals(beta, C)
    for i in range(3):
        ok(close(vs[-3 + i], A[i], 1e-9), "limit of v on each phase")
# 本文の数値（C=3, beta_2=0.1）
A1, A2, A3 = A_vals(0.1, 3.0)
ok(abs(A1 - 8.2072) < 5e-5 and abs(A2 - 1.7207) < 5e-5 and abs(A3 - 1.0721) < 5e-5, "A values")
ok(abs(3 / math.sqrt(A1) - 1.047) < 5e-4 and abs(1 / math.sqrt(A2) - 0.762) < 5e-4 and abs(1 / math.sqrt(A3) - 0.966) < 5e-4, "step ratios")
ok(abs(delta_star(0.1, 3.0) - 0.681) < 5e-4, "Delta*=0.681")
ok(delta_star(0.0, 3.0) == 1.0, "beta2=0: Delta*=1")
# 定理：Delta*>0 なら、刻み eta t^{-p}（p=0, 1/2, 1）で theta_{3k+1} が 1 に着いて動かない
for beta, C in ((0.0, 3.0), (0.1, 3.0), (0.4, 3.0), (0.05, 4.0), (1 / 26, 5.0), (0.2, 2.2)):
    ok(delta_star(beta, C) > 0, "Delta*>0")
    # 定理は極限の主張なので、T は「下から 1 まで届く」長さにとる（p=1 は和の発散が対数的で遅いので、
    # Delta^* の大きい2組だけで確かめる）
    for p, eta, T in ((0.0, 0.02, 6000), (0.5, 0.3, 60000), (1.0, 2.0, 300000)):
        if p == 1.0 and beta > 0.1:
            continue
        for th1 in (-1.0, 0.3, 1.0):
            for bc in (True, False):
                end, reg, starts, _ = online("adam", th1, T, eta, p, beta, C, bias_corr=bc)
                ok(end == 1.0 and all(s_ == 1.0 for s_ in starts[-(len(starts) // 10):]), f"Adam reaches 1 ({beta},{C},{p})")
                # 証明の不等式：theta_{3k+1}=1 が k>=K で続くなら R_T >= 2N(C-2) - 2KC（T=3N）
                K = len(starts)
                while K > 0 and starts[K - 1] == 1.0:
                    K -= 1
                ok(reg >= 2 * (T // 3) * (C - 2) - 2 * K * C - 1e-9, "regret lower bound from the proof")
# beta_2 = 1/(1+C^2) は (H4) をみたす（C>2）
for C in np.concatenate([np.linspace(2.0001, 10, 400), np.linspace(10, 1000, 400)]):
    ok(delta_star(1 / (1 + C * C), C) > 0, "Reddi's beta2 satisfies Delta*>0")
    be = 1 / (1 + C * C)
    S = 1 + be + be * be
    lower = math.sqrt(S) * (1 / math.sqrt(2 - be + be * be) + 1 / math.sqrt(1 + 2 * be - be * be) - 1)
    ok(delta_star(be, C) >= lower - 1e-12 and lower > 0.56, "lower bound in the text")
ok(1 / math.sqrt(2) + 1 / math.sqrt(1.36) - 1 > 0.56, "0.707+0.857-1")
# しきい値（C=3）
root = optimize.brentq(lambda be: delta_star(be, 3.0), 0.3, 0.6)
ok(abs(root - 0.4723) < 5e-4, f"threshold beta2 for C=3: {root}")
ok(delta_star(0.472, 3.0) > 0 > delta_star(0.473, 3.0), "Delta* changes sign between 0.472 and 0.473")
_grid = np.linspace(0.0, 0.9999, 20001)
_sg = np.sign([delta_star(float(b_), 3.0) for b_ in _grid])
ok(int(np.sum(_sg[1:] != _sg[:-1])) == 1 and _sg[0] > 0, "Delta* (C=3) changes sign exactly once on [0,1)")
# 反例（(H4) を外す）：beta_2=0.9, C=3 は Delta*<0 で、theta は -1 の近くへ行く
ok(abs(delta_star(0.9, 3.0) - (-0.443)) < 1e-3, "Delta*(0.9)=-0.443")
end, reg, starts, _ = online("adam", 1.0, 30000, 0.01, 0.0, 0.9, 3.0)
ok(end + 1 <= 0.02 and reg / 30000 < 0.05, "beta2=0.9: goes to -1")
# 固定の C では beta_2 が 1 に近いと Delta*<0（極限 (2-C)/sqrt((C^2+2)/3)）
ok(close(delta_star(1 - 1e-9, 3.0), (2 - 3) / math.sqrt(11 / 3), 1e-6), "beta2 -> 1 limit")
# SGD と AMSGrad は同じ例で -1 へ
for method in ("sgd", "amsgrad"):
    end, reg, starts, _ = online(method, 1.0, 30000, 0.5, 0.5, 0.1, 3.0)
    ok(end + 1 < 0.02 and reg / 30000 < 0.02, f"{method} converges")
# 演習 C1：u_{k+1} <= max(u_k-(C-2)eta_{3k+1}, 2 eta_{3k+2})、符号だけの Adam は 1 へ
for th1 in (-0.5, 0.2, 1.0):
    _, _, starts, _ = online("sgd", th1, 3000, 0.3, 0.5, 0.0, 3.0)
    for k in range(len(starts) - 1):
        e1, e2 = 0.3 / math.sqrt(3 * k + 1), 0.3 / math.sqrt(3 * k + 2)
        ok(starts[k + 1] + 1 <= max(starts[k] + 1 - e1, 2 * e2) + 1e-12, "C1 recursion")
    end, reg, starts, _ = online("adam", th1, 3000, 0.3, 0.5, 0.0, 3.0)
    ok(end == 1.0, "sign-Adam reaches 1")
for k in range(0, 2000):
    ok(2 / math.sqrt(3 * k + 3) - 1 / math.sqrt(3 * k + 1) >= (2 - math.sqrt(3)) / math.sqrt(3 * k + 3) - 1e-15, "C1 drift bound")
# 比較する固定点：どの T でも係数の和は正
for T in range(1, 40):
    ok(sum(3.0 if t % 3 == 1 else -1.0 for t in range(1, T + 1)) > 0, "comparator is -1")

# ---------------------------------------------------------------- 罰則と重みの減衰
Q = rng.standard_normal((4, 4))
Q = Q @ Q.T + np.eye(4)
bq = rng.standard_normal(4)
gradJ = lambda th: Q @ th - bq
eta, lam = 0.03, 0.2
tA = tB = rng.standard_normal(4)
for _ in range(200):
    tA = tA - eta * (gradJ(tA) + lam * tA)          # 罰則つきの SGD
    tB = (1 - eta * lam) * tB - eta * gradJ(tB)      # 重みの減衰
    ok(np.allclose(tA, tB, rtol=1e-12, atol=1e-12), "SGD: L2 == decay")
# Adam：最初の1歩。罰則つきは theta - eta sign(g+lam theta)、AdamW は (1-eta lam) theta - eta sign(g)
th1 = np.array([1.0, 1.0])
g1 = np.array([10.0, 0.1])
for b1, b2 in ((0.0, 0.0), (0.9, 0.999), (0.5, 0.3)):
    l2 = adam_run(lambda th, t: g1, th1, 1, 0.1, b1, max(b2, 1e-12), lam_l2=0.1)[1]
    l0 = adam_run(lambda th, t: g1, th1, 1, 0.1, b1, max(b2, 1e-12), lam_l2=0.0)[1]
    aw = adam_run(lambda th, t: g1, th1, 1, 0.1, b1, max(b2, 1e-12), lam_w=0.1)[1]
    ok(np.allclose(l2, th1 - 0.1) and np.allclose(l2, l0), "Adam+L2 first step ignores lambda")
    ok(np.allclose(aw, 0.99 * th1 - 0.1) and not np.allclose(aw, l2), "AdamW first step differs")
# 本文の2座標の例：sqrt(vhat)=(10, 0.1)、theta=(1,1)、lam=0.1
ok(close(0.1 * 1 / 10, 0.01) and close(0.1 * 1 / 0.1, 1.0), "effective decay 0.01 vs 1 (ratio 100)")
# 罰則つき Adam の分解：mhat は g と theta について線形
gs = rng.standard_normal((6, 2))
ths = rng.standard_normal((6, 2))
for b1 in (0.0, 0.9):
    for t in (1, 3, 6):
        mg = ema(gs[:, 0], b1)[t - 1] / (1 - b1 ** t) if b1 > 0 else gs[t - 1, 0]
        mt = ema(ths[:, 0], b1)[t - 1] / (1 - b1 ** t) if b1 > 0 else ths[t - 1, 0]
        mall = ema(gs[:, 0] + 0.3 * ths[:, 0], b1)[t - 1] / (1 - b1 ** t) if b1 > 0 else gs[t - 1, 0] + 0.3 * ths[t - 1, 0]
        ok(close(mall, mg + 0.3 * mt), "linearity of the moving average")
# 演習 B3
th = np.array([2.0, 2.0])
g = np.array([8.0, -0.3])
ok(np.allclose(th - 0.1 * (g + 0.1 * th), [1.18, 2.01]) and np.allclose(0.99 * th - 0.1 * g, [1.18, 2.01]), "B3 (1)")
ok(np.allclose(adam_run(lambda a, t: g, th, 1, 0.1, lam_l2=0.1)[1], [1.9, 2.1]), "B3 (2)")
ok(np.allclose(adam_run(lambda a, t: g, th, 1, 0.1, lam_w=0.1)[1], [1.88, 2.08]), "B3 (3)")
ok(np.allclose(adam_run(lambda a, t: g, th, 1, 0.1, lam_l2=0.149)[1], [1.9, 2.1]) and
   np.allclose(adam_run(lambda a, t: g, th, 1, 0.1, lam_l2=0.151)[1], [1.9, 1.9]), "B3 (4) threshold 0.15")

# ---------------------------------------------------------------- バッチ正規化
def bn(z, gamma=1.0, c=0.0, eps=0.0):
    z = np.asarray(z, dtype=float)
    return gamma * (z - z.mean()) / np.sqrt(z.var() + eps) + c


for z in ([0.3, -1.2], [5.0, 5.1], [-2.0, 7.0]):
    out = bn(z, 2.0, 0.5)
    sg = np.sign(z[0] - z[1])
    ok(np.allclose(out, [0.5 + 2 * sg, 0.5 - 2 * sg]), "B=2: outputs are c +- gamma")
# 演習 A3
ok(np.allclose(bn([3, 5, 5, 11]), [-1, -1 / 3, -1 / 3, 5 / 3]) and close(np.var([3, 5, 5, 11]), 9.0), "A3 (1)")
ok(np.allclose(bn([3, 5, 5, 3]), [-1, 1, 1, -1]) and close(np.var([3, 5, 5, 3]), 1.0), "A3 (2)")
ok(np.allclose(bn([6, 10, 10, 22]), bn([3, 5, 5, 11])) and np.allclose(bn(np.array([3, 5, 5, 11]) + 7.0), bn([3, 5, 5, 11])), "A3 (3) scale/shift invariance")
ok(close((5 - 4) / math.sqrt(4), 0.5), "A3 (4) inference value 1/2")
# eps>0 では不変でない：z=(1,-1), eps=1
ok(close(bn([1, -1], eps=1.0)[0], 1 / math.sqrt(2)) and close(bn([2, -2], eps=1.0)[0], 2 / math.sqrt(5)), "eps>0 breaks invariance")
# スケール不変な損失：BN つきの小さな網（B=4）で、勾配と重みの直交、勾配の逆数倍
Hin = rng.standard_normal((4, 3))       # 4標本、前の層の出力3次元
yb = rng.standard_normal(4)
vout = rng.standard_normal(2)


def Fbn(wflat, eps=0.0):
    W = wflat.reshape(2, 3)
    a = Hin @ W.T                         # (4,2)
    z = np.column_stack([bn(a[:, j], 1.3, -0.2, eps) for j in range(2)])
    out = np.tanh(z) @ vout
    return 0.5 * np.mean((out - yb) ** 2)


def numgrad(f, w, h=1e-6):
    g = np.zeros_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w)
        e[i] = h
        g[i] = (f(w + e) - f(w - e)) / (2 * h)
    return g


w0 = rng.standard_normal(6)
g0 = numgrad(Fbn, w0)
ok(close(Fbn(2.5 * w0), Fbn(w0), 1e-12), "F(alpha w)=F(w)")
ok(abs(g0 @ w0) < 1e-7 * np.linalg.norm(g0) * np.linalg.norm(w0) + 1e-9, "grad orthogonal to w")
ok(np.allclose(numgrad(Fbn, 2.5 * w0), g0 / 2.5, rtol=1e-5, atol=1e-8), "grad(alpha w)=grad(w)/alpha")
# 行ごとの定数倍でも不変
W0 = w0.reshape(2, 3).copy()
W0[0] *= 3.0
W0[1] *= 0.2
ok(close(Fbn(W0.ravel()), Fbn(w0), 1e-12), "row-wise scale invariance")
# eps>0 では厳密には成り立たない
ok(abs(Fbn(2.5 * w0, eps=0.5) - Fbn(w0, eps=0.5)) > 1e-4, "eps>0: not invariant")
# 勾配降下の1歩：|w+|^2 = |w|^2 + eta^2 |grad|^2、罰則つきは (1-eta lam)^2 |w|^2 + eta^2 |grad|^2
etaw, lamw = 0.7, 0.3
wp = w0 - etaw * g0
ok(close(wp @ wp, w0 @ w0 + etaw ** 2 * (g0 @ g0), 1e-7), "norm grows")
wq = (1 - etaw * lamw) * w0 - etaw * g0
ok(close(wq @ wq, (1 - etaw * lamw) ** 2 * (w0 @ w0) + etaw ** 2 * (g0 @ g0), 1e-7), "norm with penalty")
r0 = np.linalg.norm(w0)
u0 = w0 / r0
gu = numgrad(Fbn, u0)
eta_eff = etaw / ((1 - etaw * lamw) * r0 ** 2)
ok(close(Fbn(wq), Fbn(u0 - eta_eff * gu), 1e-7), "effective step eta/((1-eta lam) r^2)")
# 罰則つきの目的関数に最小点がない：半分にすると必ず下がる
for _ in range(20):
    wr = rng.standard_normal(6)
    ok(Fbn(wr / 2) + 0.5 * lamw * (wr / 2) @ (wr / 2) < Fbn(wr) + 0.5 * lamw * wr @ wr, "halving decreases")
# 反例（斉次性を外す）：F=|w|^2/2 は grad.w=|w|^2
ok(close(w0 @ w0, numgrad(lambda w_: 0.5 * w_ @ w_, w0) @ w0, 1e-6), "non-invariant F")
# 演習 B4：F=w1 w2/(w1^2+w2^2)
a1s, a2s, lm = sp.symbols("w1 w2 lambda", real=True)
Fs = a1s * a2s / (a1s ** 2 + a2s ** 2)
grad = [sp.diff(Fs, a1s), sp.diff(Fs, a2s)]
ok(sp.simplify(grad[0] * a1s + grad[1] * a2s) == 0, "B4 orthogonal")
gv = [g_.subs({a1s: 1, a2s: 2}) for g_ in grad]
ok(gv == [sp.Rational(6, 25), sp.Rational(-3, 25)], "B4 gradient at (1,2)")
gv2 = [g_.subs({a1s: 2, a2s: 4}) for g_ in grad]
ok(gv2 == [sp.Rational(3, 25), sp.Rational(-3, 50)], "B4 gradient at (2,4)")
wnew = [1 - 5 * gv[0], 2 - 5 * gv[1]]
ok(wnew == [sp.Rational(-1, 5), sp.Rational(13, 5)] and wnew[0] ** 2 + wnew[1] ** 2 == sp.Rational(34, 5), "B4 step")
ok(sp.Rational(34, 5) == 5 + 25 * (gv[0] ** 2 + gv[1] ** 2) and gv[0] ** 2 + gv[1] ** 2 == sp.Rational(9, 125), "B4 norm identity")
ok(Fs.subs({a1s: 1, a2s: -1}) == sp.Rational(-1, 2), "B4 min value -1/2")
ths_ = np.linspace(0, 2 * np.pi, 2001)
ok(abs(np.min(np.cos(ths_) * np.sin(ths_)) + 0.5) < 1e-6, "B4 inf F = -1/2")
# 層正規化：ほかの標本に依存しない（1標本の成分の間で標準化）
aL = rng.standard_normal(5)
ok(np.allclose(bn(aL), bn(3.0 * aL)), "layer norm scale invariance (bias 0)")
ok(np.allclose(bn(aL), bn(3.0 * aL + 0.7)), "layer norm: common shift of all components")
# 切片が0でないと、重みだけの定数倍では不変でない（Wh=(1,-1)、b=(0,3)、Wを4倍）
Wh_, b_ = np.array([1.0, -1.0]), np.array([0.0, 3.0])
ok(np.allclose(bn(Wh_ + b_), [-1.0, 1.0]) and np.allclose(bn(4 * Wh_ + b_), [1.0, -1.0]), "layer norm: not invariant with bias")
ok(np.allclose(bn(Wh_ + b_), bn(4 * Wh_ + 4 * b_)), "layer norm: invariant if W and b are scaled together")

# ---------------------------------------------------------------- 対称性（同じ値で始める）
def net_grads(params, X, Y, actname):
    W1, b1, W2, b2 = params
    A1 = X @ W1.T + b1
    if actname == "tanh":
        Hh, dH = np.tanh(A1), 1 - np.tanh(A1) ** 2
    else:
        Hh, dH = relu(A1), (A1 > 0).astype(float)
    out = Hh @ W2.T + b2
    d2 = (out - Y) / len(X)
    gW2 = d2.T @ Hh
    gb2 = d2.sum(axis=0)
    d1 = dH * (d2 @ W2)
    return [d1.T @ X, d1.sum(axis=0), gW2, gb2]


Xs = rng.standard_normal((6, 3))
Ys = rng.standard_normal((6, 1))
# 隠れ層の素子を全部同じ値で始める（0 でない定数）
params = [np.full((4, 3), 0.3), np.full(4, -0.1), np.full((1, 4), 0.7), np.zeros(1)]
for step in range(50):
    gr = net_grads(params, Xs, Ys, "tanh")
    params = [p_ - 0.2 * g_ for p_, g_ in zip(params, gr)]
    ok(np.allclose(params[0], params[0][0]) and np.allclose(params[1], params[1][0]) and np.allclose(params[2], params[2][0, 0]),
       "equal units stay equal")
ok(not np.allclose(params[0][0], 0.3), "but they do move")
# Adam（座標ごとの更新）でも同じ
params = [np.full((4, 3), 0.3), np.full(4, -0.1), np.full((1, 4), 0.7), np.zeros(1)]
ms = [np.zeros_like(p_) for p_ in params]
vs_ = [np.zeros_like(p_) for p_ in params]
for step in range(1, 30):
    gr = net_grads(params, Xs, Ys, "tanh")
    for i in range(4):
        ms[i] = 0.9 * ms[i] + 0.1 * gr[i]
        vs_[i] = 0.999 * vs_[i] + 0.001 * gr[i] ** 2
        params[i] = params[i] - 0.01 * (ms[i] / (1 - 0.9 ** step)) / (np.sqrt(vs_[i] / (1 - 0.999 ** step)) + 1e-8)
    ok(np.allclose(params[0], params[0][0]) and np.allclose(params[2], params[2][0, 0]), "equal units stay equal under Adam")
# 全部 0 で始める：重みは 0 のまま、出力の切片だけが動く（tanh と ReLU）
for actname in ("tanh", "relu"):
    params = [np.zeros((4, 3)), np.zeros(4), np.zeros((1, 4)), np.zeros(1)]
    for step in range(30):
        gr = net_grads(params, Xs, Ys, actname)
        params = [p_ - 0.2 * g_ for p_, g_ in zip(params, gr)]
    ok(np.all(params[0] == 0) and np.all(params[1] == 0) and np.all(params[2] == 0), f"zero init stays zero ({actname})")
    ok(abs(params[3][0] - Ys.mean()) < 1e-2, "output intercept goes to the mean of y")

# ---------------------------------------------------------------- 勾配の切り詰め
g = np.array([3.0, 0.5])
cn = g * min(1.0, 1.0 / np.linalg.norm(g))
cv = np.clip(g, -1.0, 1.0)
ok(close(cn[0] * g[1] - cn[1] * g[0], 0.0) and close(np.linalg.norm(cn), 1.0), "norm clipping keeps direction")
ok(np.allclose(cv, [1.0, 0.5]) and abs(cv[0] * g[1] - cv[1] * g[0]) > 0.5, "value clipping changes direction")
ok(Fr(1, 4) * 3 + Fr(3, 4) * (-1) == 0 and Fr(1, 4) * 1 + Fr(3, 4) * (-1) == Fr(-1, 2), "clipping biases the mean")

# ---------------------------------------------------------------- 演習の残り
# A1：|x|^2=4、幅 4->8->2->1、s^2=(1/2,1/4,1)
x4 = np.array([1.0, 1.0, 1.0, 1.0])
e1 = 0.5 * (x4 @ x4)
h1 = 8 * e1 / 2
e2 = 0.25 * h1
h2 = 2 * e2 / 2
e3 = 1.0 * h2
ok((e1, h1, e2, h2, e3) == (2.0, 8.0, 2.0, 2.0, 2.0), "A1 values")
ok(2 / 4 == 0.5 and 2 / 8 == 0.25 and 2 / 2 == 1.0, "A1: all three are He")
ok(close((2 * 0.5) * 4 * (8 / 2) * (2 * 0.25) * (2 / 2) * (2 * 1.0), 16.0), "A1 (3): doubling gives 8 times")
# A2：beta_1=1/2、g=(4,2,1)
ms_ = ema([4.0, 2.0, 1.0], 0.5)
ok(np.allclose(ms_, [2.0, 2.0, 1.5]), "A2 m")
ok(np.allclose([ms_[0] / 0.5, ms_[1] / 0.75, ms_[2] / 0.875], [4.0, 8 / 3, 12 / 7]), "A2 mhat")
ok(Fr(4, 7) + Fr(2, 7) + Fr(1, 7) == 1 and Fr(4, 7) * 1 + Fr(2, 7) * 2 + Fr(1, 7) * 4 == Fr(12, 7), "A2 weights")
# B1：漏れのある ReLU（傾き alpha）
for al in (0.0, 0.1, 0.5, 1.0):
    f = lambda z: np.maximum(z, al * z) ** 2 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    ok(close(integrate.quad(f, -40, 40, points=[0])[0], (1 + al * al) / 2, 1e-8), "B1 second moment (1+alpha^2)/2")
    # 対称な離散分布でも同じ
    pts = np.array([-2.0, -0.5, 0.5, 2.0])
    ok(close(np.mean(np.maximum(pts, al * pts) ** 2), (1 + al * al) / 2 * np.mean(pts ** 2)), "B1 discrete symmetric")
ok(close(2 / (1 + 0.25), 1.6), "B1: alpha=1/2 gives 8/5")
# C2 (2)：d_{l-1} s^2=1 と d_l s^2=1 は d_{l-1}=d_l のときだけ両立。折り合い 2/(d_{l-1}+d_l)
for din, dout in ((100, 100), (100, 400)):
    s2 = 2 / (din + dout)
    ok((close(din * s2, 1) and close(dout * s2, 1)) == (din == dout), "Glorot compromise")
ok(close(100 * 2 / 500, 0.4) and close(400 * 2 / 500, 1.6), "Glorot numbers 0.4 and 1.6")

# 追加：本文の表の 1.5^50、反例（(H4) を外す）の数値、演習 B2・C2 の数値
ok(close(1.5 ** 50, 6.4e8, 1e-2), "1.5^50")
A1_, A2_, A3_ = A_vals(0.9, 3.0)
ok(abs(A1_ - 3.952) < 1e-3 and abs(A2_ - 3.657) < 1e-3 and abs(A3_ - 3.391) < 1e-3, "A values for beta2=0.9")
ok(abs(1 / math.sqrt(A2_) - 0.523) < 1e-3 and abs(1 / math.sqrt(A3_) - 0.543) < 1e-3
   and abs(3 / math.sqrt(A1_) - 1.509) < 1e-3, "terms of Delta* for beta2=0.9")
ok(abs(0.01 * delta_star(0.9, 3.0) - (-0.0044)) < 1e-4
   and abs(0.01 * (1 / math.sqrt(A2_) + 1 / math.sqrt(A3_)) - 0.0107) < 1e-4, "per-period candidates 0.0044, 0.0107")
end0, reg0, _, _ = online("adam", 0.0, 30000, 0.01, 0.0, 0.9, 3.0)
ok(abs(end0 - (-0.989)) < 1e-3 and abs(reg0 / 30000 - 0.013) < 1e-3, f"beta2=0.9 from 0: {end0}, {reg0 / 30000}")
ok(abs(0.9 ** 43 - 0.0108) < 1e-4 and abs(0.9 ** 44 - 0.0097) < 1e-4, "0.9^43, 0.9^44")
ok(close(400 * (1 / 100), 4.0) and close(100 * (1 / 400), 0.25), "C2 (1): 4 and 0.25")

# ---------------------------------------------------------------- 独立検証の指摘を受けて足した検査
# 反例 3.4(b)：a は 0,2,2,4 を等確率でとる。平均2、分散2、2次モーメント6
_a = [Fr(0), Fr(2), Fr(2), Fr(4)]
_m = sum(_a) / 4
ok(_m == 2 and sum(x * x for x in _a) / 4 == 6 and sum((x - _m) ** 2 for x in _a) / 4 == 2, "cex 3.4(b): mean 2, var 2, 2nd moment 6")
# 演習 C2(3)：w1,w2 が独立に ±s のとき、w1 w2 と w2 は独立。組 (w1 x, w1 w2 x - y) からは w2 が決まる（x≠0）
_cnt = {}
for w1_, w2_ in itertools.product((1, -1), repeat=2):
    _cnt[(w1_ * w2_, w2_)] = _cnt.get((w1_ * w2_, w2_), 0) + 1
ok(len(_cnt) == 4 and all(v == 1 for v in _cnt.values()), "C2(3): w1 w2 and w2 independent for +-s")
for xx, yy, ss in ((1.5, 0.7, 2.0), (-0.4, 0.0, 0.5)):
    for w1_, w2_ in itertools.product((ss, -ss), repeat=2):
        a1_, d2_ = w1_ * xx, w1_ * w2_ * xx - yy
        ok(close((d2_ + yy) / a1_, w2_), "C2(3): w2 recovered from (a1, delta2)")
# SGD、刻み一定（eta）：やがて theta_t+1 は 0, eta, 2 eta をくり返す（C>2、-1 には収束しない）
for C_, eta_, th1_ in ((3.0, 0.01, 0.0), (2.5, 0.05, 1.0), (7.0, 0.01, -0.3)):
    th_, tail_ = th1_, []
    for t_ in range(1, 6001):
        g_ = C_ if t_ % 3 == 1 else -1.0
        th_ = min(1.0, max(-1.0, th_ - eta_ * g_))
        if t_ > 5700:
            tail_.append(th_ + 1)
    ok(max(tail_) <= 2 * eta_ + 1e-12 and close(max(tail_), 2 * eta_, 1e-9) and min(tail_) == 0.0, "constant-step SGD stays within 2 eta")
    ok(all(close(tail_[i], [0.0, eta_, 2 * eta_][i % 3], 1e-9) for i in range(len(tail_))), "constant-step SGD: period 3")
# AMSGrad：vhat_t は減らず C^2 以下で、収束する
vh_, v_, seq_ = 0.0, 0.0, []
for t_ in range(1, 301):
    g_ = 3.0 if t_ % 3 == 1 else -1.0
    v_ = 0.1 * v_ + 0.9 * g_ * g_
    vh_ = max(vh_, v_)
    seq_.append(vh_)
ok(all(b2_ >= a2_ for a2_, b2_ in zip(seq_, seq_[1:])) and seq_[-1] <= 9.0 and close(seq_[-1], seq_[-50]), "AMSGrad vhat monotone, bounded, converges")
# 0.9^50：付表の4桁では 5.13e-3、正確には 5.15e-3
ok(abs(0.9 ** 50 - 5.154e-3) < 1e-6 and abs(1.1 ** 50 - 117.39) < 1e-2, "exact 0.9^50, 1.1^50")
# 系 3.23(b)：w≠0 のとき F(w^+)=F(wbar - eta_eff grad F(wbar))（演習 B4 の F で）
_F = lambda w_: w_[0] * w_[1] / (w_ @ w_)
_gF = lambda w_: np.array([w_[1] * (w_[1] ** 2 - w_[0] ** 2), w_[0] * (w_[0] ** 2 - w_[1] ** 2)]) / (w_ @ w_) ** 2
for _ in range(20):
    w_ = rng.standard_normal(2) * 3
    et_, la_ = 0.3, 0.5
    wp_ = (1 - et_ * la_) * w_ - et_ * _gF(w_)
    nb_ = w_ / np.linalg.norm(w_)
    ee_ = et_ / ((1 - et_ * la_) * (w_ @ w_))
    ok(close(_F(wp_), _F(nb_ - ee_ * _gF(nb_)), 1e-9), "cor 3.23(b) effective step")
    ok(close(wp_ @ wp_, (1 - et_ * la_) ** 2 * (w_ @ w_) + et_ ** 2 * (_gF(w_) @ _gF(w_)), 1e-9), "cor 3.23(b) norm")

# Delta*<0 でも、一定の刻みが大きいと射影のために周期の初めで +1 に着く（3.6節「主張の範囲」）
_th, _v = 0.0, 0.0
for _t in range(1, 3001):
    _c = 3.0 if _t % 3 == 1 else -1.0
    if _t % 3 == 1 and _t >= 4:
        ok(_th == 1.0, "large constant step: theta_{3k+1}=1")
    _v = 0.9 * _v + 0.1 * _c * _c
    _th = max(-1.0, min(1.0, _th - 10.0 * _c / math.sqrt(_v / (1 - 0.9 ** _t))))

print(f"check_ch03: all {N_CHECK} checks passed")
