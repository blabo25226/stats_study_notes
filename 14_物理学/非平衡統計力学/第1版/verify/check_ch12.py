"""第12章の数値・恒等式・反例の検算。不一致なら例外で非0終了する。

本文の式を写すだけにしないように、行列指数関数（固有分解を使わない Taylor 展開）、
常微分方程式の数値積分、総当たり（道の列挙）、行列の線形方程式で確かめる。
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(12012)
log = math.log


def expm(m):
    """2乗とスケーリングによる指数関数（固有分解を使わない）。"""
    n = max(0, int(np.ceil(np.log2(np.abs(m).sum(1).max() + 1e-12))) + 2)
    x = m / 2.0**n
    out, term = np.eye(len(m)), np.eye(len(m))
    for k in range(1, 20):
        term = term @ x / k
        out = out + term
    for _ in range(n):
        out = out @ out
    return out


def rk4(s, v, t, steps):
    """v' = s v を t まで積分（後退方程式）。"""
    h = t / steps
    for _ in range(steps):
        k1 = s @ v
        k2 = s @ (v + h / 2 * k1)
        k3 = s @ (v + h / 2 * k2)
        k4 = s @ (v + h * k3)
        v = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return v


def qmat(n, rates):
    q = np.zeros((n, n))
    for (i, j), w in rates.items():
        q[i, j] = w
    np.fill_diagonal(q, -q.sum(1))
    return q


def stationary(q):
    a = np.vstack([q.T, np.ones(len(q))])
    b = np.zeros(len(q) + 1)
    b[-1] = 1
    return np.linalg.lstsq(a, b, rcond=None)[0]


def near(x, y, tol=1e-8):
    assert np.allclose(x, y, atol=tol, rtol=0), (x, y)


# ---- チャネル（状態 0=O, 1=C1, 2=C2） ----
def channel(eps=1.0):
    return qmat(3, {(0, 1): 400, (1, 0): 200, (1, 2): 100 / eps, (2, 1): 20 / eps})


Q3 = channel()
S = Q3[1:, 1:]
alpha = np.array([1.0, 0.0])
r = Q3[1:, 0]
one = np.ones(2)


def G(s, a, t):
    return float(a @ expm(s * t) @ np.ones(len(a)))


for t in (0.005, 0.03, 0.1):
    # マスター方程式（後退方程式）の数値積分、吸収のある3状態の指数関数
    qa = Q3.copy()
    qa[0] = 0
    near(G(S, alpha, t), alpha @ rk4(S, one, t, 4000), 1e-7)
    near(G(S, alpha, t), expm(qa * t)[1, 1:].sum(), 1e-10)
roots = np.roots([1, 320, 4000])
lam = np.sort(-roots.real)
near(lam, [160 - math.sqrt(21600), 160 + math.sqrt(21600)])
assert abs(lam[0] - 13.03) < 0.005 and abs(lam[1] - 306.97) < 0.005
c1 = (lam[1] - 200) / (lam[1] - lam[0])
assert abs(c1 - 0.364) < 5e-4
for t in (0.005, 0.02, 0.12):
    near(G(S, alpha, t), c1 * math.exp(-lam[0] * t) + (1 - c1) * math.exp(-lam[1] * t))
assert abs(G(S, alpha, 0.005) - 0.478) < 5e-4 and abs(math.exp(-0.005 / 0.03) - 0.846) < 5e-4
near(alpha @ np.linalg.solve(-S, one), 0.03)
assert abs(1000 / lam[0] - 77) < 0.5 and abs(1000 / lam[1] - 3.3) < 0.05
pi = stationary(Q3)
piC = pi[1:] / pi[1:].sum()
near(piC, [1 / 6, 5 / 6])
near(1 / (piC @ r), 0.03)

# 定理12.1(c)：無作為な率で E tau = 1/(pi^C r) と G(0)
for _ in range(300):
    n, m = 5, int(rng.integers(1, 4))
    q = qmat(n, {(i, j): rng.uniform(0.1, 3) for i in range(n) for j in range(n) if i != j})
    p = stationary(q)
    C = list(range(n - m, n))
    O = list(range(n - m))
    eta = p[O] @ q[np.ix_(O, C)]
    al = eta / eta.sum()
    s = q[np.ix_(C, C)]
    rr = q[np.ix_(C, O)].sum(1)
    near(al @ np.linalg.solve(-s, np.ones(m)), 1 / ((p[C] / p[C].sum()) @ rr), 1e-9)

# ---- 定理12.2：2状態が1指数になる条件 ----
for _ in range(2000):
    a, b, r1, r2 = rng.uniform(0.2, 3, 4)
    a1 = rng.uniform()
    s = np.array([[-(a + r1), a], [b, -(b + r2)]])
    al = np.array([a1, 1 - a1])
    k = al @ np.array([r1, r2])
    cond = a * a1 + a1 * (1 - a1) * (r1 - r2) - b * (1 - a1)
    d = G(s, al, 0.7) - math.exp(-k * 0.7)
    assert (abs(d) < 1e-9) == (abs(cond) < 1e-6 or abs(r1 - r2) < 1e-6) or abs(cond) < 1e-3
# 条件を満たすように b を解いて作ると1指数になる
for _ in range(200):
    a, r1, r2 = rng.uniform(0.5, 3, 3)
    a1 = rng.uniform(0.2, 0.8)
    b = (a * a1 + a1 * (1 - a1) * (r1 - r2)) / (1 - a1)
    if b <= 0:
        continue
    s = np.array([[-(a + r1), a], [b, -(b + r2)]])
    al = np.array([a1, 1 - a1])
    for t in (0.1, 0.9, 3):
        near(G(s, al, t), math.exp(-(a1 * r1 + (1 - a1) * r2) * t))

# ---- 定理12.3：まとめ可能性（総当たりの経路確率） ----
for _ in range(50):
    R = rng.uniform(0.2, 2, (2, 2))
    blocks = [[0, 1], [2, 3, 4]]
    q = np.zeros((5, 5))
    for A, B in ((0, 1), (1, 0)):
        for x in blocks[A]:
            w = rng.uniform(0.1, 1, len(blocks[B]))
            q[x, blocks[B]] = R[A, B] * w / w.sum()
    for bl in blocks:
        for x in bl:
            for y in bl:
                if x != y:
                    q[x, y] = rng.uniform(0.1, 2)
    np.fill_diagonal(q, 0)
    np.fill_diagonal(q, -q.sum(1))
    Rq = qmat(2, {(0, 1): R[0, 1], (1, 0): R[1, 0]})
    mu = rng.dirichlet(np.ones(5))
    P1, P2 = expm(q * 0.4), expm(q * 0.9)
    H1, H2 = expm(Rq * 0.4), expm(Rq * 0.9)
    mub = np.array([mu[b].sum() for b in blocks])
    for A, B, C in itertools.product(range(2), repeat=3):
        v = sum(mu[x] * P1[x, y] * P2[y, z] for x in blocks[A] for y in blocks[B] for z in blocks[C])
        near(v, mub[A] * H1[A, B] * H2[B, C], 1e-10)

# ---- 反例：2指数なのに1指数（α S = -2α）と定常のマルコフ性 ----
Qh = qmat(3, {(0, 1): 1, (0, 2): 1, (1, 0): 3, (2, 0): 1, (1, 2): 1, (2, 1): 2})
near(stationary(Qh), [0.5, 0.25, 0.25])
sh = Qh[1:, 1:]
alh = np.array([0.5, 0.5])
near(alh @ sh, -2 * alh)
rh = Qh[1:, 0]
near(rh, [3, 1])
for t in (0.2, 1.0, 3.0):
    near(G(sh, alh, t), math.exp(-2 * t))
    near(alh @ expm(sh * t) @ rh, 2 * math.exp(-2 * t))
# 観測の3時点の確率が2状態の連鎖（率2,2）と一致する（総当たり）
obs = {0: [0], 1: [1, 2]}
mu = stationary(Qh)
H = qmat(2, {(0, 1): 2, (1, 0): 2})
for d1, d2 in ((0.3, 0.8), (1.1, 0.2)):
    P1, P2 = expm(Qh * d1), expm(Qh * d2)
    for A, B, C in itertools.product(range(2), repeat=3):
        v = sum(mu[x] * P1[x, y] * P2[y, z] for x in obs[A] for y in obs[B] for z in obs[C])
        near(v, 0.5 * expm(H * d1)[A, B] * expm(H * d2)[B, C], 1e-10)
assert not np.isclose(G(sh, np.array([1.0, 0.0]), 1.0), math.exp(-2))
# 例11.15 の率（w21=1）では指数分布にならない
Qm = qmat(3, {(0, 1): 1, (0, 2): 1, (1, 0): 3, (2, 0): 1, (1, 2): 1, (2, 1): 1})
assert abs(G(Qm[1:, 1:], alh, 1.0) - math.exp(-2.0)) > 1e-3

# ---- 反例：4状態の輪（行き先の記憶） ----
p, qq = 2.0, 1.0
# 状態 0=X,1=C1,2=Y,3=C2
Q4 = qmat(4, {(0, 1): p, (1, 2): p, (2, 3): p, (3, 0): p, (1, 0): qq, (2, 1): qq, (3, 2): qq, (0, 3): qq})
near(-np.diag(Q4), [3, 3, 3, 3])
jump = Q4 / (-np.diag(Q4))[:, None]
np.fill_diagonal(jump, 0)
pis = stationary(Q4)
near(pis, 0.25)


def next_y_given_prev(prev):
    num = sum(pis[prev] * jump[prev, c] * jump[c, 2] for c in (1, 3))
    den = sum(pis[prev] * jump[prev, c] for c in (1, 3))
    return num / den


near(next_y_given_prev(0), 5 / 9)
near(next_y_given_prev(2), 4 / 9)

# ---- 定理12.4 と系：係数の非負性 ----
for _ in range(300):
    n = 6
    nu = rng.uniform(0.2, 2, n)
    sym = rng.uniform(0.05, 1.5, (n, n))
    sym = (sym + sym.T) / 2
    w = sym / nu[:, None]
    np.fill_diagonal(w, 0)
    np.fill_diagonal(w, -w.sum(1))
    C = [2, 3, 4, 5]
    s = w[np.ix_(C, C)]
    rr = w[np.ix_(C, [0, 1])].sum(1)
    pst = stationary(w)
    near(pst, nu / nu.sum(), 1e-9)
    al = pst[[0, 1]] @ w[np.ix_([0, 1], C)]
    al = al / al.sum()
    d = np.diag(np.sqrt(nu[C]))
    val, vec = np.linalg.eigh(d @ s @ np.linalg.inv(d))
    coef = (al @ np.linalg.inv(d) @ vec) * (vec.T @ d @ rr)
    assert (coef > -1e-10).all() and (val < 0).all()
    for t in (0.1, 1.0):
        near(coef @ np.exp(val * t), al @ expm(s * t) @ rr, 1e-9)

# 反例(H4)：a=b=1, r=(0,1), C1 から入る
s = np.array([[-1.0, 1.0], [1.0, -2.0]])
rr = np.array([0.0, 1.0])
al = np.array([1.0, 0.0])
l1, l2 = (3 - math.sqrt(5)) / 2, (3 + math.sqrt(5)) / 2


def f(t):
    return float(al @ expm(s * t) @ rr)


near(f(0), 0)
for t in (0.3, 1.0, 4.0):
    near(f(t), (math.exp(-l1 * t) - math.exp(-l2 * t)) / math.sqrt(5))
tstar = math.log(l2 / l1) / (l2 - l1)
assert abs(l2 / l1 - 6.854) < 1e-3 and abs(log(6.854) - 1.925) < 1e-3
assert abs(tstar - 0.861) < 1e-3
grid = np.linspace(0, 5, 2001)
assert abs(grid[int(np.argmax([f(t) for t in grid]))] - tstar) < 0.003
# 一方向の鎖 C1->C2->外
k = 1.7
s1 = np.array([[-k, k], [0, -k]])
for t in (0.2, 1.5):
    near(al @ expm(s1 * t) @ np.array([0, k]), k * k * t * math.exp(-k * t))

# ---- 定理12.5：速い内部 ----
keff = (20 * 200 + 100 * 0) / 120
near(keff, 100 / 3)
for eps in (1.0, 0.1, 0.01, 0.001):
    s = channel(eps)[1:, 1:]
    l = np.sort(-np.linalg.eigvals(s).real)
    assert l[0] <= keff + 1e-9
    if eps == 0.1:
        assert abs(l[0] - 29.2) < 0.05
    if eps == 0.01:
        assert abs(l[0] - 32.9) < 0.05
    if eps == 1.0:
        assert abs(l[0] - 13.03) < 0.005
corr = 100 * 20 * 200**2 / 120**3
assert abs(keff - 0.1 * corr - 28.7) < 0.05 and abs(keff - 0.01 * corr - 32.9) < 0.05 and keff - corr < 0
# 2次の誤差：残差/eps^2 が有界
res = []
for eps in (1e-2, 1e-3):
    l = np.sort(-np.linalg.eigvals(channel(eps)[1:, 1:]).real)
    res.append((l[0] - (keff - eps * corr)) / eps**2)
assert abs(res[0] - res[1]) < 0.2 * abs(res[1])
sups = []
tt = np.concatenate([np.linspace(0, 0.02, 100), np.linspace(0.02, 0.3, 100)])
for eps in (0.1, 0.01, 0.001):
    s = channel(eps)[1:, 1:]
    sups.append(max(abs(G(s, alpha, t) - math.exp(-keff * t)) for t in tt) / eps)
assert max(sups) < 2 * min(sups) + 1
assert abs(G(S, alpha, 0.005) - math.exp(-keff * 0.005)) > 0.36
near(alpha @ r, 200)

# 近似の目安：n=a+b>M=max(r) なら sup|G-exp(-keff t)| <= M/(n-M)+M/(e n)
cases = [(20.0, 10000.0, 200.0, 0.0), (10000.0, 20.0, 200.0, 0.0), (200.0, 100.0, 200.0, 50.0)]
for _ in range(200):
    r1, r2 = rng.uniform(0, 10, 2)
    n_ = max(r1, r2) * 10 ** rng.uniform(0.05, 2)
    a_ = n_ * rng.uniform(0.01, 0.99)
    cases.append((a_, n_ - a_, r1, r2))
for a_, b_, r1, r2 in cases:
    s = np.array([[-(a_ + r1), a_], [b_, -(b_ + r2)]])
    n_, mm = a_ + b_, max(r1, r2)
    ke = (b_ * r1 + a_ * r2) / n_
    p1 = rng.uniform()
    for al2 in ([1.0, 0.0], [0.0, 1.0], [p1, 1 - p1]):
        for t in np.linspace(0, 5 / ke, 41):
            gap = abs(G(s, np.array(al2), t) - math.exp(-ke * t))
            assert gap <= mm / (n_ - mm) + mm / (math.e * n_) + 1e-8

# ---- 定理/系12.6：見かけの生成率（無作為な率と組分け） ----


def epr(q, blocks):
    p_ = stationary(q)
    off = p_[:, None] * (q - np.diag(np.diag(q)))
    u = np.zeros((len(q), len(blocks)))
    for i, b in enumerate(blocks):
        u[b, i] = 1
    m = u.T @ off @ u
    tot = 0.0
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            if m[i, j] > 1e-15 or m[j, i] > 1e-15:
                tot += (m[i, j] - m[j, i]) * log(m[i, j] / m[j, i])
    return tot


full = lambda n: [[i] for i in range(n)]
for _ in range(1000):
    n = 5
    q = qmat(n, {(i, j): math.exp(rng.uniform(-2, 2)) for i in range(n) for j in range(n) if i != j})
    lab = rng.integers(0, 3, n)
    blocks = [list(np.where(lab == k_)[0]) for k_ in range(3) if (lab == k_).any()]
    assert epr(q, blocks) <= epr(q, full(n)) + 1e-10


def ringq(n, p_, q_):
    d = {}
    for i in range(n):
        d[(i, (i + 1) % n)] = p_
        d[((i + 1) % n, i)] = q_
    return qmat(n, d)


near(epr(ringq(3, 2, 1), full(3)), log(2))
near(epr(ringq(3, 2, 1), [[0], [1, 2]]), 0)
near(epr(ringq(4, 2, 1), [[0, 1], [2], [3]]), 0.75 * log(2))
assert abs(log(2) - 0.693) < 5e-4
kB = 1.380649e-23
assert abs(kB * log(2) - 9.6e-24) < 5e-26 and abs(300 * kB * log(2) - 2.9e-21) < 5e-23
for n in range(3, 8):
    for m in range(2, n + 1):
        blocks = [list(b) for b in np.array_split(np.arange(n), m)]
        want = 0.0 if m == 2 else m / n * (3 - 1) * log(3)
        near(epr(ringq(n, 3, 1), blocks), want)
        near(epr(ringq(n, 3, 1), full(n)), 2 * log(3))

# ---- 反例：滞在時間の密度の傾き（3状態の輪、C={2,3}） ----
for p_, q_ in ((2.0, 1.0), (3.0, 1.0), (2.6, 1.0), (2.65, 1.0), (1.0, 1.0)):
    q = ringq(3, p_, q_)
    s = q[1:, 1:]
    al = q[0, 1:] / q[0, 1:].sum()
    rr = q[1:, 0]
    h = 1e-6
    d = (al @ expm(s * h) @ rr - al @ expm(-s * h) @ rr) / (2 * h)
    near(d, p_**2 - 3 * p_ * q_ + q_**2, 1e-4)
assert abs((3 + math.sqrt(5)) / 2 - 2.62) < 5e-3
assert G(ringq(3, 5, 1)[1:, 1:], np.array([5, 1]) / 6, 0) == 1.0

# ---- 演習 ----
# A1
qa1 = qmat(4, {(0, 2): 2, (0, 3): 1, (1, 2): 1, (1, 3): 2, (2, 0): 1, (2, 1): 1, (3, 0): 1, (3, 1): 1})
near(qa1[0, 2:].sum(), 3)
near(qa1[1, 2:].sum(), 3)
near(qa1[2, :2].sum(), 2)
near(qa1[3, :2].sum(), 2)
# A2
qa2 = qmat(3, {(0, 1): 400, (1, 0): 400, (1, 2): 300, (2, 1): 100})
near(np.array([1.0, 0.0]) @ np.linalg.solve(-qa2[1:, 1:], one), 0.01)
# A3（チャネルの値を読み取り値として使う）
g20, g120 = G(S, alpha, 0.02), G(S, alpha, 0.12)
assert abs(g20 - 0.282) < 5e-4 and abs(g120 - 0.0762) < 5e-5
assert abs(0.282 / 0.0762 - 3.70) < 5e-3 and abs(log(3.70) - 1.308) < 5e-4
assert abs(log(3.70) / 0.1 - 13.1) < 0.05
assert abs(math.exp(0.262) - 1.30) < 5e-3 and abs(0.282 * 1.30 - 0.37) < 5e-3
# B3
for _ in range(50):
    a, b = rng.uniform(0.5, 2, 2)
    sm = rng.uniform(0.1, 2, (2, 2))
    eps = 1e-6
    q = qmat(4, {(0, 1): a / eps, (1, 0): b / eps, (0, 2): sm[0, 0], (0, 3): sm[0, 1],
                 (1, 2): sm[1, 0], (1, 3): sm[1, 1]})
    s = q[:2, :2]
    h = np.linalg.solve(-s, q[:2, 2:])
    ri = sm.sum(1)
    want = (b * sm[0] + a * sm[1]) / (b * ri[0] + a * ri[1])
    near(h, np.vstack([want, want]), 1e-4)
    if _ < 5:
        eps = 0.01
        q = qmat(4, {(0, 1): a / eps, (1, 0): b / eps, (0, 2): sm[0, 0], (0, 3): sm[0, 1],
                     (1, 2): sm[1, 0], (1, 3): sm[1, 1]})
        s = q[:2, :2]
        rr = q[:2, 2:].sum(1)
        M = np.array([[b / eps * 0 + b + eps * ri[1], a], [b, a + eps * ri[0]]])
        M[0, 0] = b + eps * ri[1]
        near(np.linalg.inv(-s), M / (a * ri[1] + b * ri[0] + eps * ri[0] * ri[1]))
# C1：指数成分は状態数以下（3状態の無作為な例）
for _ in range(50):
    n = 4
    q = qmat(n, {(i, j): rng.uniform(0.1, 2) for i in range(n) for j in range(n) if i != j})
    s = q[1:, 1:]
    rr = q[1:, 0]
    al = rng.dirichlet(np.ones(3))
    coef = np.poly(s)
    val = sum(c * (al @ np.linalg.matrix_power(s, len(coef) - 1 - i) @ rr) for i, c in enumerate(coef))
    near(val, 0, 1e-8)
# ---- 数値実験の節に書いた値（保存した結果と照合） ----
import json
import pathlib

runs = json.loads(pathlib.Path(__file__).with_name("sim_ch12_result.json").read_text(encoding="utf-8"))["runs"]
d = lambda e, k: [x["dwell"][e][k] for x in runs]
assert abs(max(d("1.0", "max_z")) - 2.8) < 0.05
assert all(abs(v - 0.37) < 0.005 for v in d("1.0", "diff_single"))
assert all(abs(v - 0.092) < 0.001 for v in d("0.1", "diff_single"))
assert all(0.007 <= v < 0.0115 for v in d("0.01", "diff_single"))
zs = [abs(x["ring"][k][0] - t) / x["ring"][k][1] for x in runs
      for k, t in (("true3", log(2)), ("true4", log(2)), ("app4", 0.75 * log(2)))]
assert abs(max(zs) - 3.3) < 0.1, max(zs)
# ---- 査読後に加えた記述の検算 ----
# 成分ごとの時間の割合と、C2 を通らない確率
share = c1 / lam[0] / (c1 / lam[0] + (1 - c1) / lam[1])
assert abs(share - 0.93) < 5e-3 and abs(c1 / lam[0] - 0.028) < 5e-4
# C2 から出発すると f(0)=0 で山をもつ
e2 = np.array([0.0, 1.0])
fc2 = [e2 @ expm(S * t) @ r for t in (0.0, 0.005, 0.02, 0.05, 0.2)]
assert abs(fc2[0]) < 1e-12 and fc2[2] > fc2[1] > 0 and fc2[2] > fc2[3] > fc2[4]
# 3状態の輪の係数の式（固有分解を使わず行列指数関数と比較）
for p_, q_ in ((1.2, 1.0), (2.0, 1.0), (5.0, 1.0)):
    q = ringq(3, p_, q_)
    s, rr, al = q[1:, 1:], q[1:, 0], q[0, 1:] / q[0, 1:].sum()
    den = 2 * math.sqrt(p_ * q_) * (p_ + q_)
    b1 = (p_**1.5 + q_**1.5) ** 2 / den
    b2 = -((p_**1.5 - q_**1.5) ** 2) / den
    m1, m2 = p_ + q_ - math.sqrt(p_ * q_), p_ + q_ + math.sqrt(p_ * q_)
    for t in (0.0, 0.4, 1.5):
        near(al @ expm(s * t) @ rr, b1 * math.exp(-m1 * t) + b2 * math.exp(-m2 * t))
    if p_ == 1.2:
        assert abs(b2 + 0.021) < 5e-4
# 一般の場合の遅い固有値（5状態の組、無作為な率）
for _ in range(20):
    inner = qmat(5, {(i, j): rng.uniform(0.2, 2) for i in range(5) for j in range(5) if i != j})
    rr = rng.uniform(0, 2, 5)
    want = stationary(inner) @ rr
    for eps in (1e-3, 1e-4):
        ev = np.linalg.eigvals(-inner / eps + np.diag(rr))
        assert abs(ev[np.argmin(abs(ev))] - want) < 5 * eps
# 比較の個数を考えた z の値（両側確率 0.005/k）と、実験の最大値
for k_, zmax in ((12, 2.8), (9, max(zs))):
    zc = 3.5
    assert abs(math.erfc(zc / math.sqrt(2)) * k_ / 0.005 - 1) < 0.25 and zmax < 3.44
# A4
s = np.array([[-6.0, 1.0], [4 / 3, -(4 / 3 + 1)]])
al = np.array([0.25, 0.75])
for t in (0.1, 1.0):
    near(G(s, al, t), math.exp(-2 * t))
# B2
s = np.array([[-2.0, 2.0], [2.0, -5.0]])
rr = np.array([0.0, 3.0])
al = np.array([1.0, 0.0])
for t in (0.0, 0.2, 1.0):
    near(al @ expm(s * t) @ rr, 1.2 * (math.exp(-t) - math.exp(-6 * t)))
assert abs(math.log(6) - 1.792) < 5e-4 and abs(math.log(6) / 5 - 0.358) < 5e-4
# B4
q = ringq(4, 3, 1)
jump = q / (-np.diag(q))[:, None]
np.fill_diagonal(jump, 0)
for prev, want in ((0, 5 / 8), (2, 3 / 8)):
    near(sum(jump[prev, c] * jump[c, 2] for c in (1, 3)) / sum(jump[prev, c] for c in (1, 3)), want)
# B5
s = np.array([[-31.0, 30.0], [10.0, -15.0]])
l1 = min(-np.linalg.eigvals(s).real)
near(l1, 23 - math.sqrt(364))
assert abs(23 - 19.079 - 3.921) < 1e-9 and abs(l1 - 3.921) < 5e-4 and abs(math.sqrt(364) - 19.079) < 5e-4
# C3：詳細釣り合いのある無作為な連鎖で E tau^2 >= 2 (E tau)^2、一方向の輪で逆向き
for _ in range(200):
    nu = rng.uniform(0.2, 2, 5)
    sym = rng.uniform(0.05, 1.5, (5, 5))
    w = (sym + sym.T) / 2 / nu[:, None]
    np.fill_diagonal(w, 0)
    np.fill_diagonal(w, -w.sum(1))
    s = w[2:, 2:]
    al = nu[:2] @ w[:2, 2:]
    al = al / al.sum()
    inv = np.linalg.inv(-s)
    assert 2 * al @ inv @ inv @ np.ones(3) >= 2 * (al @ inv @ np.ones(3)) ** 2 - 1e-9
inv = np.linalg.inv(-np.array([[-1.0, 1.0], [0.0, -1.0]]))
near(np.array([1.0, 0.0]) @ inv @ one, 2)
near(2 * np.array([1.0, 0.0]) @ inv @ inv @ one, 6)
print("check_ch12: all assertions passed")
