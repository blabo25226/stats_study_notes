"""第2章の本文と解答の数値・有限の反例・恒等式を確かめる。不一致なら非0で終わる。

本文の式を写すだけにせず、別の計算（SymPy による厳密微分、有限差分、総当たり演算カウント）で
突き合わせる。
"""
import math
import numpy as np
import sympy as sp

rng = np.random.default_rng(20260202)


def relu(z):
    return np.maximum(0.0, z)


def relu_d(z):
    """0 での微分を 0 と約束した ReLU の導関数。"""
    return (z > 0.0).astype(float)


def softmax(a):
    z = a - np.max(a)
    e = np.exp(z)
    return e / np.sum(e)


# ---- 1. 冒頭の例 f(x1, x2) = (x1*x2 + sin(x1))^2 ----
x1, x2 = sp.symbols("x1 x2", real=True)
f_sym = (x1 * x2 + sp.sin(x1)) ** 2
vals = {x1: 1.0, x2: 2.0}
v1, v2 = 1.0, 2.0
v3 = v1 * v2
v4 = math.sin(v1)
v5 = v3 + v4
v6 = v5 ** 2
assert abs(v6 - float(f_sym.subs(vals))) < 1e-12

# 逆モード（後ろ向き）
b6 = 1.0
b5 = 2 * v5 * b6
b4 = 1.0 * b5
b3 = 1.0 * b5
b2 = v1 * b3
b1 = v2 * b3 + math.cos(v1) * b4  # 2か所で使われるので和
g1_sym = float(sp.diff(f_sym, x1).subs(vals))
g2_sym = float(sp.diff(f_sym, x2).subs(vals))
assert abs(b1 - g1_sym) < 1e-12 and abs(b2 - g2_sym) < 1e-12

# 足し忘れたときの値（x1 の片方の経路だけ）
b1_miss_sin = v2 * b3
b1_miss_mul = math.cos(v1) * b4
assert abs(b1_miss_sin - g1_sym) > 1.0
assert abs(b1_miss_mul - g1_sym) > 1.0

# 前進モード（x1 についてシード (1,0)、x2 についてシード (0,1)）
for (d1, d2), target in [((1.0, 0.0), g1_sym), ((0.0, 1.0), g2_sym)]:
    d3 = v2 * d1 + v1 * d2
    d4 = math.cos(v1) * d1
    d5 = d3 + d4
    d6 = 2 * v5 * d5
    assert abs(d6 - target) < 1e-12

# ---- 2. 行列微分の約束（M1 第10章と一致） ----
W = rng.normal(size=(3, 4))
h = rng.normal(size=4)
delta = rng.normal(size=3)
H = rng.normal(size=(3, 4))
# d(delta^T W h) = delta^T H h = tr((delta h^T)^T H)
lhs = float(delta @ H @ h)
rhs = float(np.sum(np.outer(delta, h) * H))
assert abs(lhs - rhs) < 1e-12

# ---- 3. 全結合網の逆伝播（成分式・行列式・罰則・出力層3種） ----
def bp_full(params, x, y, act, act_d, loss_type, lam=0.0):
    L_tot = len(params)
    hs = [x]
    as_ = []
    cur = x
    for l, (Wl, bl) in enumerate(params):
        a = Wl @ cur + bl
        as_.append(a)
        cur = act(a) if l < L_tot - 1 else a
        hs.append(cur)
    a_out = as_[-1]
    if loss_type == "sq":
        loss = 0.5 * float(np.sum((a_out - y) ** 2))
        d_out = a_out - y
    elif loss_type == "logit":
        p = 1.0 / (1.0 + np.exp(-a_out[0]))
        loss = float(np.log1p(np.exp(-a_out[0])) + (1 - y[0]) * a_out[0])
        d_out = np.array([p - y[0]])
    elif loss_type == "ce":
        p = softmax(a_out)
        loss = -float(np.log(p[int(y)]))
        ey = np.zeros_like(a_out)
        ey[int(y)] = 1.0
        d_out = p - ey
    else:
        raise ValueError(loss_type)
    # 罰則 (lam/2) sum ||W^(l)||_F^2、切片 b^(l) には罰則なし
    loss += 0.5 * lam * sum(float(np.sum(Wl ** 2)) for Wl, _ in params)

    gW, gb = [None] * L_tot, [None] * L_tot
    d = d_out
    for l in range(L_tot - 1, -1, -1):
        gW[l] = np.outer(d, hs[l]) + lam * params[l][0]
        gb[l] = d.copy()
        if l > 0:
            d = act_d(as_[l - 1]) * (params[l][0].T @ d)
    return loss, gW, gb, d_out, hs, as_


def check_bp_case(dims, loss_type, lam):
    params = [(rng.normal(scale=0.5, size=(dims[l + 1], dims[l])),
               rng.normal(scale=0.5, size=dims[l + 1])) for l in range(len(dims) - 1)]
    x = rng.normal(size=dims[0])
    if loss_type == "sq":
        y = rng.normal(size=dims[-1])
    elif loss_type == "logit":
        y = np.array([1.0])
    else:
        y = 1  # class index
    _, gW, gb, _, _, _ = bp_full(params, x, y, np.tanh, lambda z: 1 - np.tanh(z) ** 2, loss_type, lam)
    eps = 1e-6
    for l in range(len(params)):
        Wl, bl = params[l]
        for r in range(Wl.shape[0]):
            for c in range(Wl.shape[1]):
                p_plus = [(w.copy(), b.copy()) for w, b in params]
                p_minus = [(w.copy(), b.copy()) for w, b in params]
                p_plus[l][0][r, c] += eps
                p_minus[l][0][r, c] -= eps
                lp = bp_full(p_plus, x, y, np.tanh, lambda z: 1 - np.tanh(z) ** 2, loss_type, lam)[0]
                lm = bp_full(p_minus, x, y, np.tanh, lambda z: 1 - np.tanh(z) ** 2, loss_type, lam)[0]
                assert abs((lp - lm) / (2 * eps) - gW[l][r, c]) < 1e-8
        for r in range(bl.shape[0]):
            p_plus = [(w.copy(), b.copy()) for w, b in params]
            p_minus = [(w.copy(), b.copy()) for w, b in params]
            p_plus[l][1][r] += eps
            p_minus[l][1][r] -= eps
            lp = bp_full(p_plus, x, y, np.tanh, lambda z: 1 - np.tanh(z) ** 2, loss_type, lam)[0]
            lm = bp_full(p_minus, x, y, np.tanh, lambda z: 1 - np.tanh(z) ** 2, loss_type, lam)[0]
            assert abs((lp - lm) / (2 * eps) - gb[l][r]) < 1e-8


check_bp_case([2, 3, 2, 1], "sq", 0.3)
check_bp_case([2, 3, 2, 1], "logit", 0.2)
check_bp_case([2, 3, 4, 3], "ce", 0.1)

# 例題2.1 の母数と数値
J_r, gW_r, gb_r, d2_r1, hs_r, as_r = bp_full(
    [(np.array([[1.0, 0.0], [0.0, -1.0]]), np.zeros(2)), (np.array([[2.0, -1.0]]), np.array([1.0]))],
    np.array([3.0, 1.0]), np.array([5.0]), relu, relu_d, "sq")
assert np.allclose(as_r[0], [3, -1]) and np.allclose(as_r[1], [7]) and J_r == 2.0 and np.allclose(d2_r1, [2])
assert np.allclose(gW_r[1], [[6, 0]]) and np.allclose(gb_r[1], [2])
assert np.allclose(gW_r[0], [[12, 4], [0, 0]]) and np.allclose(gb_r[0], [4, 0])

# 出力層の組を変えると「予測 - 正解」にならない例
a_s = sp.Symbol("a", real=True)
y_s = sp.Symbol("y", real=True)
# (a) 2乗損失とシグモイド
p_sig = 1 / (1 + sp.exp(-a_s))
loss_sq_sig = sp.Rational(1, 2) * (p_sig - y_s) ** 2
d_sq_sig = sp.simplify(sp.diff(loss_sq_sig, a_s))
assert sp.simplify(d_sq_sig - (p_sig - y_s) * p_sig * (1 - p_sig)) == 0
assert abs(float(d_sq_sig.subs({a_s: 0.0, y_s: 1.0})) - (-0.125)) < 1e-12  # != -0.5

# (b) 2値交差エントロピーと (1 + tanh(a))/2 -> 実は logistic(2a) なので 2(p-y) になる！
p_th = (1 + sp.tanh(a_s)) / 2
loss_ce_th = -y_s * sp.log(p_th) - (1 - y_s) * sp.log(1 - p_th)
assert abs(float(sp.diff(loss_ce_th, a_s).subs({a_s: 0.0, y_s: 1.0})) - (-1.0)) < 1e-12
# 実際 d/da = 2*(p_th - y):
assert sp.simplify(sp.diff(loss_ce_th, a_s) - 2 * (p_th - y_s)) == 0

# (c) 2値交差エントロピーと 0.5 + a/4 (a in (-2, 2)) などの非正準リンク
p_lin = sp.Rational(1, 2) + a_s / 4
loss_ce_lin = -y_s * sp.log(p_lin) - (1 - y_s) * sp.log(1 - p_lin)
assert sp.simplify(sp.diff(loss_ce_lin, a_s).subs({a_s: 0, y_s: 1}) - (-sp.Rational(1, 2))) == 0
assert sp.simplify(sp.diff(loss_ce_lin, a_s).subs({a_s: 1, y_s: 1}) - (-sp.Rational(1, 3))) == 0  # p-y = -1/4 != -1/3

# ---- 4. 前進・逆モードの掛け算回数（幅 1->100->100->100 と 100->100->100->1） ----
def fwd_mults(widths):
    # J_1 v, J_2 (J_1 v), ... を n_0 本の基底について行う
    return widths[0] * sum(widths[k] * widths[k + 1] for k in range(len(widths) - 1))


def rev_mults(widths):
    # u^T J_M, ... を n_M 本の基底について行う
    return widths[-1] * sum(widths[k] * widths[k + 1] for k in range(len(widths) - 1))


assert fwd_mults([1, 100, 100, 100]) == 20100
assert rev_mults([1, 100, 100, 100]) == 2010000
assert rev_mults([100, 100, 100, 1]) == 20100
assert fwd_mults([100, 100, 100, 1]) == 2010000

# ---- 5. 費用の上界：演算数を厳密に数える小さな自動微分 ----
class CountingTape:
    """1演算ごとの前進・後退の演算数を正確に数える自動微分。"""
    def __init__(self):
        self.nodes = []
        self.fwd_ops = 0
        self.bwd_ops = 0

    def var(self, val):
        idx = len(self.nodes)
        self.nodes.append(("var", float(val), ()))
        return idx

    def op(self, kind, *args):
        idx = len(self.nodes)
        if kind == "add":
            v = self.nodes[args[0]][1] + self.nodes[args[1]][1]
        elif kind == "sub":
            v = self.nodes[args[0]][1] - self.nodes[args[1]][1]
        elif kind == "mul":
            v = self.nodes[args[0]][1] * self.nodes[args[1]][1]
        elif kind == "div":
            v = self.nodes[args[0]][1] / self.nodes[args[1]][1]
        elif kind == "exp":
            v = math.exp(self.nodes[args[0]][1])
        elif kind == "log":
            v = math.log(self.nodes[args[0]][1])
        elif kind == "sin":
            v = math.sin(self.nodes[args[0]][1])
        elif kind == "cos":
            v = math.cos(self.nodes[args[0]][1])
        elif kind == "tanh":
            v = math.tanh(self.nodes[args[0]][1])
        elif kind == "relu":
            v = max(0.0, self.nodes[args[0]][1])
        else:
            raise ValueError(kind)
        self.nodes.append((kind, v, args))
        self.fwd_ops += 1
        return idx

    def backward(self, out_idx):
        grads = [0.0] * len(self.nodes)
        grads[out_idx] = 1.0
        ops = 0
        for idx in range(len(self.nodes) - 1, -1, -1):
            kind, v, args = self.nodes[idx]
            b = grads[idx]
            if kind == "var":
                continue
            elif kind == "add":
                grads[args[0]] += b
                grads[args[1]] += b
                ops += 2
            elif kind == "sub":
                grads[args[0]] += b
                grads[args[1]] -= b
                ops += 2
            elif kind == "mul":
                u_val = self.nodes[args[0]][1]
                w_val = self.nodes[args[1]][1]
                grads[args[0]] += w_val * b
                grads[args[1]] += u_val * b
                ops += 4  # 2 mult + 2 add
            elif kind == "div":
                w_val = self.nodes[args[1]][1]
                t = b / w_val          # 1 div
                grads[args[0]] += t    # 1 add
                grads[args[1]] -= v * t  # 1 mult + 1 sub
                ops += 4
            elif kind == "exp":
                grads[args[0]] += v * b
                ops += 2
            elif kind == "log":
                grads[args[0]] += b / self.nodes[args[0]][1]
                ops += 2
            elif kind == "sin":
                grads[args[0]] += math.cos(self.nodes[args[0]][1]) * b
                ops += 3  # 1 cos + 1 mult + 1 add
            elif kind == "cos":
                grads[args[0]] -= math.sin(self.nodes[args[0]][1]) * b
                ops += 3  # 1 sin + 1 mult + 1 sub
            elif kind == "tanh":
                grads[args[0]] += (1.0 - v * v) * b
                ops += 4  # 1 mult + 1 sub + 1 mult + 1 add
            elif kind == "relu":
                if self.nodes[args[0]][1] > 0.0:
                    grads[args[0]] += b
                ops += 2  # 1 cmp + 1 add (上界)
        self.bwd_ops = ops
        return grads


tape = CountingTape()
a = tape.var(1.2)
b = tape.var(0.7)
c = tape.var(2.3)
u1 = tape.op("mul", a, b)
u2 = tape.op("sin", a)
u3 = tape.op("add", u1, u2)
u4 = tape.op("div", u3, c)
u5 = tape.op("exp", u4)
u6 = tape.op("log", tape.op("add", u5, tape.var(1.0)))
u7 = tape.op("tanh", u6)
u8 = tape.op("relu", tape.op("sub", u7, b))
gs = tape.backward(u8)
assert tape.bwd_ops <= 4 * tape.fwd_ops
assert tape.fwd_ops + tape.bwd_ops <= 5 * tape.fwd_ops

# 微分値も SymPy で検算
sa, sb, sc = sp.symbols("a b c", real=True)
expr = sp.Max(0, sp.tanh(sp.log(sp.exp((sa * sb + sp.sin(sa)) / sc) + 1)) - sb)
subs_d = {sa: 1.2, sb: 0.7, sc: 2.3}
val_inner = float((sp.tanh(sp.log(sp.exp((sa * sb + sp.sin(sa)) / sc) + 1)) - sb).subs(subs_d))
assert val_inner > 0  # ReLU active
for sym, idx in [(sa, a), (sb, b), (sc, c)]:
    ex_d = float(sp.diff(sp.tanh(sp.log(sp.exp((sa * sb + sp.sin(sa)) / sc) + 1)) - sb, sym).subs(subs_d))
    assert abs(gs[idx] - ex_d) < 1e-12
print(f"op-count test: fwd={tape.fwd_ops}, bwd={tape.bwd_ops}, ratio={tape.bwd_ops/tape.fwd_ops:.2f}")

for kinds in (["mul"], ["div"], ["tanh"], ["mul", "div", "tanh"]):
    tp = CountingTape()
    z = tp.var(0.8)
    w = tp.var(1.3)
    for kind in kinds:
        z = tp.op(kind, z) if kind == "tanh" else tp.op(kind, z, w)
    tp.backward(z)
    assert tp.bwd_ops == 4 * tp.fwd_ops

# ---- 6. チェックポイント法：正確な状態数と順伝播の回数 ----
def ckpt_stats(L, B):
    # 区間境界: 0, B, 2B, ..., R*B (最後の区間は長さ <= B)
    bounds = list(range(0, L, B)) + [L]
    R = len(bounds) - 1
    # 保存する中間状態のピーク（入力 h_0 を除く）：
    # 区間 r = R-1, ..., 0 を逆順に処理するとき、
    # 保持中のチェックポイント h_{bounds[1..r]} (r 個) + 区間 r 内の再計算状態 (len_r - 1 個)
    # 最後の区間 r=R-1 は終点 h_L の逆伝播に既に h_L を使う（最大値 r + len_r）
    peak_saved = max(r + (bounds[r + 1] - bounds[r]) for r in range(R))
    # 順伝播：初回 L ステップ + 各区間の再計算 (len_r - 1) ステップ
    recomp_interior = sum((bounds[r + 1] - bounds[r]) - 1 for r in range(R))
    # もし区間終点の事前活性化も作り直すなら sum len_r = L
    return R, peak_saved, L + recomp_interior, L + L


for k in (2, 3, 4, 5):
    L = k * k
    R, peak, fwd_no_end, fwd_full = ckpt_stats(L, k)
    assert R == k
    assert peak == 2 * k - 1
    assert fwd_no_end == 2 * L - k
    assert fwd_full == 2 * L

# 本文の L=100, B=10
assert ckpt_stats(100, 10) == (10, 19, 190, 200)

# L=10 の各 B
assert ckpt_stats(10, 2) == (5, 6, 15, 20)
assert ckpt_stats(10, 3) == (4, 5, 16, 20)
assert ckpt_stats(10, 4) == (3, 5, 17, 20)
assert ckpt_stats(10, 5) == (2, 6, 18, 20)

# ---- 7. ヘッセ行列とベクトルの積 (HVP) ----
p1, p2, p3 = sp.symbols("p1 p2 p3", real=True)
J_h = sp.sin(p1 * p2) + sp.exp(p2 * p3) + p1 ** 2 * p3
grad_h = [sp.diff(J_h, q) for q in (p1, p2, p3)]
H_h = sp.Matrix([[sp.diff(g, q) for q in (p1, p2, p3)] for g in grad_h])
v_h = sp.Matrix([1, -2, 3])
eps_s = sp.Symbol("eps", real=True)
subs_h = {p1: 0.4, p2: -0.5, p3: 0.2}
d_eps = sp.Matrix([sp.diff(g.subs({p1: p1 + eps_s * v_h[0],
                                    p2: p2 + eps_s * v_h[1],
                                    p3: p3 + eps_s * v_h[2]}), eps_s).subs(eps_s, 0)
                   for g in grad_h])
assert sp.simplify(H_h * v_h - d_eps) == sp.zeros(3, 1)

# C^2 でない反例（2階偏微分が存在しない / 対称でない）
J_bad = p1 * p2 * (p1 ** 2 - p2 ** 2) / (p1 ** 2 + p2 ** 2)
# d1 J(0, y) = lim_{x->0} y(x^2-y^2)/(x^2+y^2) = -y  => d2 d1 J(0,0) = -1
# d2 J(x, 0) = lim_{y->0} x(x^2-y^2)/(x^2+y^2) = +x  => d1 d2 J(0,0) = +1
assert sp.limit(sp.diff(J_bad, p1).subs(p1, 0), p2, 0) == 0
d1_0y = sp.simplify(sp.limit(J_bad / p1, p1, 0))  # -p2
d2_x0 = sp.simplify(sp.limit(J_bad / p2, p2, 0))  # +p1
assert sp.diff(d1_0y, p2) == -1 and sp.diff(d2_x0, p1) == 1

gb_f = [sp.lambdify((p1, p2), sp.diff(J_bad, q)) for q in (p1, p2)]
for pt, want in (((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((1, 1), (1, -1))):
    assert tuple(g(*pt) for g in gb_f) == want
for t_h in (-0.3, 2.0):
    assert all(abs(g(t_h * 1.0, t_h * 2.0) - t_h * g(1.0, 2.0)) < 1e-12 for g in gb_f)


# 命題の (H3) を外す例: J = relu(th)^2 + relu(-th)^2。勾配プログラムを前進モードで微分する
def grad_prog_dual(th, dth):
    g, dg = 0.0, 0.0
    for sign in (1.0, -1.0):
        u = sign * th
        if u > 0.0:  # relu'(0)=0 の分岐
            g += sign * 2.0 * u
            dg += 2.0 * dth
    return g, dg


assert grad_prog_dual(0.0, 1.0) == (0.0, 0.0)  # 真の H xi は 2
assert grad_prog_dual(0.5, 1.0) == (1.0, 2.0)


# 反例（第2層の切片を0に固定）: 第1層が全部負の母数の近くで a2=0、逆伝播は正しい
def net_dead(vec):
    W1, b1, W2, W3, b3 = vec[:4].reshape(2, 2), vec[4:6], vec[6:10].reshape(2, 2), vec[10:12], vec[12]
    h1 = relu(W1 @ np.array([0.5, -1.0]) + b1)
    a2 = W2 @ h1
    return a2, float(W3 @ relu(a2) + b3)


vec0 = rng.normal(size=13)
vec0[:4] *= 0.1
vec0[4:6] = -3.0
assert np.all(net_dead(vec0)[0] == 0.0)
# 同じ網を逆伝播のコードで微分する（第2層の切片は0に固定し、その勾配は使わない）
_, gW_d, gb_d, _, _, _ = bp_full(
    [(vec0[:4].reshape(2, 2), vec0[4:6]), (vec0[6:10].reshape(2, 2), np.zeros(2)),
     (vec0[10:12].reshape(1, 2), vec0[12:13])],
    np.array([0.5, -1.0]), np.array([1.0]), relu, relu_d, "sq")
g_bp = np.concatenate([gW_d[0].ravel(), gb_d[0], gW_d[1].ravel(), gW_d[2].ravel(), gb_d[2]])
assert g_bp.shape == (13,)
for k in range(13):
    e_k = np.zeros(13)
    e_k[k] = 1e-6
    assert np.all(net_dead(vec0 + e_k)[0] == 0.0)
    fd = (0.5 * (net_dead(vec0 + e_k)[1] - 1.0) ** 2 - 0.5 * (net_dead(vec0 - e_k)[1] - 1.0) ** 2) / 2e-6
    assert abs(fd - g_bp[k]) < 1e-8

# ---- 8. 微分できない点：ReLU(x) - ReLU(-x) = x ----
# AD で relu'(0) = c と約束すると、x=0 で 2c を返す（正しい値は 1）
def ad_id_relu(x, c=0.0):
    rp = 1.0 if x > 0 else (0.0 if x < 0 else c)
    rm = 1.0 if -x > 0 else (0.0 if -x < 0 else c)
    return rp - rm * (-1.0)


assert ad_id_relu(0.0, 0.0) == 0.0  # != 1, 劣勾配でもない
assert ad_id_relu(0.0, 1.0) == 2.0  # != 1, 劣勾配でもない
assert ad_id_relu(0.0, 0.5) == 1.0  # この約束なら偶然 1
# 書き方による違い：2*relu(x) - relu(x) - relu(-x) = x
def ad_id_relu2(x, c=0.0):
    rp = 1.0 if x > 0 else (0.0 if x < 0 else c)
    rm = 1.0 if -x > 0 else (0.0 if -x < 0 else c)
    return 2.0 * rp - rp - rm * (-1.0)
assert ad_id_relu2(0.0, 0.0) == 0.0

# 入力 x=0 で、全 w != 0 に対して誤る例：f_w(x) = relu(wx) - relu(-wx) = wx
for w in (-2.5, -0.1, 0.3, 4.0):
    # 真の微分は w、AD（relu'(0)=0）は 0
    ad_x = w * 0.0 - (-w) * 0.0
    assert abs(ad_x - w) > 0.05

# ---- 9. 数値微分：中心差分・前進差分の最適刻み ----
eps_m = np.finfo(float).eps  # 2^{-52}
assert abs(eps_m - 2 ** -52) == 0.0
h_c_opt = eps_m ** (1 / 3)
e_c_opt = eps_m ** (2 / 3)
assert 6.0e-6 < h_c_opt < 6.1e-6
assert 3.6e-11 < e_c_opt < 3.7e-11

# M3=1, Mf=1 の厳密な最小点
h_star = (3 * eps_m) ** (1 / 3)
e_star = (h_star ** 2) / 6 + eps_m / h_star
assert abs(e_star - 1.5 * (1 / 3) ** (1 / 3) * eps_m ** (2 / 3)) < 1e-18

# 前進差分の最小点 M2=1, Mf=1: E(h) = h/2 + 2*eps/h -> h* = 2*sqrt(eps), E* = 2*sqrt(eps)
hf_star = 2 * math.sqrt(eps_m)
ef_star = hf_star / 2 + 2 * eps_m / hf_star
assert abs(ef_star - 2 * math.sqrt(eps_m)) < 1e-18

# ---- 10. 演習の検算 ----
# A1: f(x,y) = exp(x^2 * y) + sin(x) at (0, 3)
x_s, y_s = sp.symbols("x y", real=True)
f_a1 = sp.exp(x_s ** 2 * y_s) + sp.sin(x_s)
assert float(f_a1.subs({x_s: 0, y_s: 3})) == 1.0
assert float(sp.diff(f_a1, x_s).subs({x_s: 0, y_s: 3})) == 1.0
assert float(sp.diff(f_a1, y_s).subs({x_s: 0, y_s: 3})) == 0.0
# f(x,y) = (x*y + x)^2 at (1, 2) のような非自明な数値例の方が A1 向き
f_a1b = sp.exp(x_s * y_s) + sp.sin(x_s)
assert float(sp.diff(f_a1b, x_s).subs({x_s: 0, y_s: 3})) == 4.0  # 3*e^0 + cos(0) = 4
assert float(sp.diff(f_a1b, y_s).subs({x_s: 0, y_s: 3})) == 0.0  # 0*e^0 = 0
# (x*y + x^2) + sin(x) も使える。exp(xy) + sin(x) は (0,3) で e^0=1, cos(0)=1 なので付表不要！

# A2: 2層網 W1=[[1,-1],[2,1]], b1=[0,1], W2=[[1,2]], b2=[-1], ReLU, x=[1,0], y=2, J=(1/2)(a2-y)^2
W1_a2 = np.array([[1.0, -1.0], [2.0, 1.0]])
b1_a2 = np.array([0.0, 1.0])
W2_a2 = np.array([[1.0, 2.0]])
b2_a2 = np.array([-1.0])
x_a2 = np.array([1.0, 0.0])
y_a2 = np.array([2.0])
J_a2, gW_a2, gb_a2, d2_a2, _, _ = bp_full([(W1_a2, b1_a2), (W2_a2, b2_a2)], x_a2, y_a2, relu, relu_d, "sq", 0.0)
assert np.allclose(J_a2, 8.0)  # a1=[1,3], h1=[1,3], a2=1+6-1=6, J=(1/2)*(6-2)^2=8
assert np.allclose(d2_a2, [4.0])
assert np.allclose(gW_a2[1], [[4.0, 12.0]])
assert np.allclose(gb_a2[1], [4.0])
assert np.allclose(gW_a2[0], [[4.0, 0.0], [8.0, 0.0]])
assert np.allclose(gb_a2[0], [4.0, 8.0])

# A3: [2, 10, 5, 1] vs [1, 10, 5, 20]
assert fwd_mults([2, 10, 5, 1]) == 2 * (20 + 50 + 5) == 150
assert rev_mults([2, 10, 5, 1]) == 1 * (20 + 50 + 5) == 75
assert fwd_mults([1, 10, 5, 20]) == 1 * (10 + 50 + 100) == 160
assert rev_mults([1, 10, 5, 20]) == 20 * (10 + 50 + 100) == 3200

# B1: 2乗損失とソフトマックス (1/2) sum_k (p_k - e_{yk})^2
a1_b, a2_b, a3_b = sp.symbols("a1 a2 a3", real=True)
exps = [sp.exp(a1_b), sp.exp(a2_b), sp.exp(a3_b)]
Z = sum(exps)
ps = [e / Z for e in exps]
ey = [1, 0, 0]
L_b1 = sp.Rational(1, 2) * sum((p - t) ** 2 for p, t in zip(ps, ey))
# 理論式: delta_k = p_k * ((p_k - e_yk) - sum_j p_j (p_j - e_yj))
s_b = sum(p * (p - t) for p, t in zip(ps, ey))
for k, ak in enumerate((a1_b, a2_b, a3_b)):
    dk = sp.diff(L_b1, ak)
    th = ps[k] * ((ps[k] - ey[k]) - s_b)
    assert sp.simplify(dk - th) == 0
# 一致しない例: a=(0,0,0)
d_u = [float(sp.diff(L_b1, ak).subs({a1_b: 0, a2_b: 0, a3_b: 0})) for ak in (a1_b, a2_b, a3_b)]
assert abs(d_u[0] - (-2 / 9)) < 1e-12
# 数値例: p = (0.01, 0.98, 0.01), y = 1 (第1区分)
p_num = np.array([0.01, 0.98, 0.01])
e_num = np.array([1.0, 0.0, 0.0])
s_num = float(np.sum(p_num * (p_num - e_num)))
d_num = p_num * ((p_num - e_num) - s_num)
assert abs(s_num - 0.9506) < 1e-12
assert abs(d_num[0] - (-0.019406)) < 1e-12  # 予測は大外れ (-0.99) なのに勾配は小さい
assert round(0.99 / 0.019406) == 51

# B2: 2ステップ RNN
w_s, u_s, h0_s, x1_s, x2_s, y_rnn = sp.symbols("w u h0 x1 x2 y", real=True)
a1_r = w_s * h0_s + u_s * x1_s
h1_r = sp.tanh(a1_r)
a2_r = w_s * h1_r + u_s * x2_s
h2_r = sp.tanh(a2_r)
J_rnn = sp.Rational(1, 2) * (h2_r - y_rnn) ** 2
dw_direct = sp.diff(J_rnn, w_s)
d2_r = (h2_r - y_rnn) * (1 - h2_r ** 2)
d1_r = d2_r * w_s * (1 - h1_r ** 2)
dw_bp = d2_r * h1_r + d1_r * h0_s
assert sp.simplify(dw_direct - dw_bp) == 0
du_direct = sp.diff(J_rnn, u_s)
du_bp = d2_r * x2_s + d1_r * x1_s
assert sp.simplify(du_direct - du_bp) == 0

# B3: L=16, B=4 と L=10, B=2,3,4,5 は上で確認済み

# B4: 前進差分 M2=4, Mf=1, eps=1e-16 -> h* = 2*sqrt(eps/4) = 1e-8, err* = 2*sqrt(4*eps) = 4e-8
eps_b4 = 1e-16
h_f_b4 = 2 * math.sqrt(eps_b4 * 1.0 / 4.0)
e_f_b4 = 4.0 / 2.0 * h_f_b4 + 2 * eps_b4 * 1.0 / h_f_b4
assert abs(h_f_b4 - 1e-8) < 1e-18
assert abs(e_f_b4 - 2 * math.sqrt(4.0 * 1.0 * eps_b4)) < 1e-18
# 中心差分 M3=6, Mf=1, eps=1e-16 -> h* = (3*1e-16/6)^{1/3} = (0.05)^{1/3}*1e-5 = 50^{1/3}*1e-6
h_c_b4 = (3 * eps_b4 * 1.0 / 6.0) ** (1 / 3)
e_c_b4 = 6.0 / 6.0 * h_c_b4 ** 2 + eps_b4 * 1.0 / h_c_b4
assert abs(h_c_b4 - 50 ** (1 / 3) * 1e-6) < 1e-18
assert abs(e_c_b4 - 1.5 * 20 ** (1 / 3) * 1e-11) < 1e-18
assert abs(h_c_b4 - 3.684e-6) < 1e-8
assert abs(e_c_b4 - 4.072e-11) < 1e-13

def table(x):
    return round(math.log10(x), 4)


def interp(y, lo, hi):
    return lo + (hi - lo) * (y - table(lo)) / (table(hi) - table(lo))


assert (table(5.0), table(3.68), table(3.69), table(2.0), table(2.71), table(2.72)) == (
    0.699, 0.5658, 0.567, 0.301, 0.433, 0.4346)
assert abs(interp(round(1.6990 / 3, 4), 3.68, 3.69) - 3.684) < 1e-3
assert abs(interp(round(1.3010 / 3, 4), 2.71, 2.72) - 2.714) < 1e-3

# C1: 1隠れ層網の HVP (Pearlmutter)
d_c, m_c = 2, 3
Wc = sp.Matrix(m_c, d_c, lambda i, j: sp.Symbol(f"w{i}{j}", real=True))
bc = sp.Matrix(m_c, 1, lambda i, j: sp.Symbol(f"b{i}", real=True))
vc = sp.Matrix(m_c, 1, lambda i, j: sp.Symbol(f"v{i}", real=True))
xc = sp.Matrix([0.3, -0.7])
yc = 0.5
ac = Wc * xc + bc
hc = ac.applyfunc(sp.tanh)
fc = (vc.T * hc)[0]
Jc = sp.Rational(1, 2) * (fc - yc) ** 2
theta_c = list(Wc) + list(bc) + list(vc)
# 数値点と方向 xi を選ぶ
rng_c = np.random.default_rng(1234)
t_val = rng_c.normal(scale=0.5, size=len(theta_c))
xi_val = rng_c.normal(scale=0.5, size=len(theta_c))
subs_c = dict(zip(theta_c, t_val))

# 直接のヘッセ行列積
grad_c = [sp.diff(Jc, q) for q in theta_c]
# forward-over-reverse (方向微分 R_xi)
hvp_direct = np.zeros(len(theta_c))
for i in range(len(theta_c)):
    g_i = grad_c[i]
    hvp_direct[i] = sum(float(sp.diff(g_i, theta_c[j]).subs(subs_c)) * xi_val[j] for j in range(len(theta_c)))

# 陽な公式の HVP（R_xi 演算子）
W_v = t_val[:m_c * d_c].reshape(m_c, d_c)
b_v = t_val[m_c * d_c:m_c * d_c + m_c]
v_v = t_val[m_c * d_c + m_c:]
dW = xi_val[:m_c * d_c].reshape(m_c, d_c)
db = xi_val[m_c * d_c:m_c * d_c + m_c]
dv = xi_val[m_c * d_c + m_c:]
xv = np.array([0.3, -0.7])
a_v = W_v @ xv + b_v
da_v = dW @ xv + db
h_v = np.tanh(a_v)
sp1 = 1.0 - h_v ** 2
sp2 = -2.0 * h_v * sp1
dh_v = sp1 * da_v
f_v = float(v_v @ h_v)
df_v = float(dv @ h_v + v_v @ dh_v)
d_out = f_v - yc
dd_out = df_v
d1 = d_out * (v_v * sp1)
dd1 = dd_out * (v_v * sp1) + d_out * (dv * sp1 + v_v * sp2 * da_v)
hvp_r = np.concatenate([
    np.outer(dd1, xv).ravel(),
    dd1,
    dd_out * h_v + d_out * dh_v,
])
assert np.allclose(hvp_direct, hvp_r, atol=1e-12)

# C1: 1次元 2母数例 f(x) = v * tanh(w * x), x=1, y=1, w=0, v=1 -> 厳密なヘッセ行列
ws, vs = sp.symbols("w v", real=True)
J_c1_ex = sp.Rational(1, 2) * (vs * sp.tanh(ws) - 1) ** 2
H_c1_ex = sp.hessian(J_c1_ex, (ws, vs)).subs({ws: 0, vs: 1})
assert H_c1_ex == sp.Matrix([[1, -1], [-1, 0]])

# ---- 11. 数式処理の式膨張（ロジスティック写像 g_k） ----
xs = sp.Symbol("x", real=True)
gk = xs
term_counts = []
for k in range(1, 6):
    gk = sp.expand(4 * gk * (1 - gk))
    term_counts.append(len(sp.diff(gk, xs).as_ordered_terms()))
assert term_counts == [2, 4, 8, 16, 32]  # 2^k に増える

print("check_ch02: all assertions passed; symbolic deriv terms =", term_counts)
