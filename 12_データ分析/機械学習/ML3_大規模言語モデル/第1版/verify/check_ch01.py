"""第1章の本文・解答の数値、反例、恒等式の検算（乱数は固定の種）。不一致なら非0で終わる。

本文の式を写すだけにせず、総当たり（文の列挙）、数値最適化、有理数の厳密計算で同じ値を出す。
"""
import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy.optimize import minimize

LOG = math.log
rng = np.random.default_rng(2027)


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1, abs(b)), (a, b)


# ---------- 表の上の総当たり ----------
def sent_prob(row, s):
    """row(h) -> dict(記号->確率)。s は語のタプル。eos は 'E'。"""
    p, h = 1, ()
    for a in s + ("E",):
        p *= row(h)[a]
        h += (a,)
    return p


def all_sentences(V, L):
    for n in range(L + 1):
        yield from itertools.product(V, repeat=n)


def bigram(start, after):
    return lambda h: start if not h else after[h[-1]]


def D(*v):
    return {k: F(x).limit_denominator(1000) for k, x in zip(("雨", "傘", "E"), v)}


# 1.1 節の表
row = bigram(D(0.6, 0.3, 0.1), {"雨": D(0.2, 0.5, 0.3), "傘": D(0.1, 0.1, 0.8)})
V = ("雨", "傘")
probs = {s: sent_prob(row, s) for s in all_sentences(V, 2)}
expect = {(): "0.1", ("雨",): "0.18", ("傘",): "0.24", ("雨", "雨"): "0.036", ("雨", "傘"): "0.24",
          ("傘", "雨"): "0.009", ("傘", "傘"): "0.024"}
assert len(probs) == 7
for s, v in expect.items():
    assert probs[s] == F(v), s
assert sum(probs.values()) == F("0.829")
reach = {s: row(())[s[0]] * row((s[0],))[s[1]] for s in itertools.product(V, repeat=2)}
assert sum(reach.values()) == F("0.48") and sum(probs[s] for s in reach) == F("0.309")
assert F("0.48") - F("0.309") == F("0.171") == 1 - F("0.829")
total = sum(float(sent_prob(row, s)) for s in all_sentences(V, 16))
assert 1 - 0.9 ** 16 < total <= 1 + 1e-12 and total > 0.999

# ---------- 命題1.2・定理1.3（ランダムな同時分布と表） ----------
joint = rng.dirichlet(np.ones(27)).reshape(3, 3, 3)
joint[1, 2, :] = 0  # 確率0の接頭辞を作る
joint /= joint.sum()
for x in itertools.product(range(3), repeat=3):
    p = 1.0
    for t in range(3):
        pre = joint[x[:t]]
        tot = pre.sum()
        p *= (pre[x[t]].sum() / tot) if tot > 0 else 1 / 3
    close(p, joint[x], 1e-12)
for x in [(0, 1), (2, 2)]:
    assert abs(joint[x].sum() - sum(joint[x + (a,)] for a in range(3))) < 1e-15

# ---------- 反例1.8 と演習1.4 ----------
def R(rho, n):
    out = F(1)
    for t in range(1, n + 1):
        out *= 1 - rho(t)
    return out


for n in (1, 2, 7, 100):
    assert R(lambda t: F(1, (t + 1) ** 2), n) == F(n + 2, 2 * (n + 1))
    assert R(lambda t: F(1, t + 1), n) == F(1, n + 1)
    assert R(lambda t: F(1, (t + 2) ** 2), n) == F(2, n + 2) * F(n + 3, 3)
# 反例の表を V={雨} で列挙して、長さ N 以下の文の確率の和が 1-R_{N+1} になること
r1 = lambda h: {"雨": 1 - F(1, (len(h) + 2) ** 2), "E": F(1, (len(h) + 2) ** 2)}
for N in (0, 3, 20):
    assert sum(sent_prob(r1, s) for s in all_sentences(("雨",), N)) == 1 - F(N + 3, 2 * (N + 2))
for t in (1, 5, 50):  # softmax のロジット
    rho = 1 / (t + 1) ** 2
    z = LOG(rho / (1 - rho))
    close(z, -LOG(t * (t + 2)))
    close(math.exp(z) / (math.exp(z) + math.exp(0)), rho)
# ロジットが |z|<=B なら eos の確率は exp(-2B)/K 以上
for _ in range(200):
    z = rng.uniform(-2, 2, 4)
    assert np.exp(z[0]) / np.exp(z).sum() >= math.exp(-4) / 4 - 1e-15
# (H1) を外した例：a の後は b、b の後は eos か a
def rx(h):
    if not h:
        return {"a": 0, "b": 1, "E": 0}
    if h[-1] == "a":
        return {"a": 0, "b": 1, "E": 0}
    return {"a": 0.5, "b": 0, "E": 0.5}


tot = sum(sent_prob(rx, ("b",) + ("a", "b") * k) for k in range(40))
close(tot, 1.0, 1e-11)
for t in (2, 5):
    assert min(rx(h)["E"] for h in itertools.product("ab", repeat=t - 1)) == 0

# ---------- 定理1.10・反例1.11 ----------
for _ in range(100):
    q = rng.dirichlet(np.ones(5))
    r = rng.dirichlet(np.ones(5)) * rng.uniform(0.3, 1)
    Hq = -(q * np.log(q)).sum()
    close(-(q * np.log(r)).sum(), Hq + (q * np.log(q / r)).sum(), 1e-10)
    assert -(q * np.log(r)).sum() >= Hq - 1e-12
# (H3) の反例：q(n)=c/(n log^2 n) のエントロピーの部分和は log log N のように増え続ける
def partial_H(N):
    n = np.arange(2, N, dtype=float)
    q = 1 / (n * np.log(n) ** 2)
    return float(-(q * np.log(q / 2.1)).sum())  # c≈1/2.1
h3, h5, h7 = partial_H(10 ** 3), partial_H(10 ** 5), partial_H(10 ** 7)
assert h5 - h3 > 0.15 and h7 - h5 > 0.1

# ---------- 定理1.12 と 例1.13・演習1.6 ----------
def kl(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a > 0
    return float((a[m] * np.log(a[m] / b[m])).sum())


for _ in range(100):
    q = rng.dirichlet(np.ones(8)).reshape(2, 2, 2)
    r = rng.dirichlet(np.ones(8)).reshape(2, 2, 2)
    rhs = 0.0
    for t in range(3):
        for pre in itertools.product(range(2), repeat=t):
            qm, rm = q[pre].reshape(2, -1).sum(1), r[pre].reshape(2, -1).sum(1)
            rhs += qm.sum() * kl(qm / qm.sum(), rm / rm.sum())
    close(kl(q.ravel(), r.ravel()), rhs, 1e-10)
q = np.array([[0.4, 0.1], [0.1, 0.4]])
val = 0.8 * LOG(1.6) + 0.2 * LOG(0.4)
close(kl(q.ravel(), np.full(4, 0.25)), val)
obj = lambda z: kl(q.ravel(), np.outer([z[0], 1 - z[0]], [z[1], 1 - z[1]]).ravel())
best = minimize(obj, [0.3, 0.7], bounds=[(1e-6, 1 - 1e-6)] * 2, method="L-BFGS-B")
assert np.allclose(best.x, 0.5, atol=1e-4)
close(best.fun, val, 1e-7)
assert abs(val - 0.193) < 5e-4 and abs(math.exp(val / 2) - 1.10) < 5e-3
assert abs(0.8 * 0.4700 - 0.2 * 0.9162 - val) < 5e-4

# ---------- 補題1.15・例1.16・演習1.5 ----------
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def num_argmax(c):
    c = np.asarray(c, float)
    res = minimize(lambda z: -(c * np.log(softmax(z))).sum() / c.sum(), np.zeros(len(c)), method="BFGS",
                   options={"gtol": 1e-9})
    return softmax(res.x)


for _ in range(20):
    c = rng.integers(1, 9, 4).astype(float)
    assert np.allclose(num_argmax(c), c / c.sum(), atol=1e-5)
docs = [1, 10]  # eos を含むトークン数


def obj_tok(v, ns):
    return -sum(LOG(v) + (n - 1) * LOG(1 - v) for n in ns) / sum(ns)


def obj_doc(v, ns):
    return -sum((LOG(v) + (n - 1) * LOG(1 - v)) / n for n in ns) / len(ns)


grid = np.linspace(1e-4, 1 - 1e-4, 199999)
vt = grid[np.argmin(obj_tok(1, docs) if False else [obj_tok(v, docs) for v in grid[::20]]) * 20]
vd = grid[np.argmin([obj_doc(v, docs) for v in grid[::20]]) * 20]
assert abs(vt - 2 / 11) < 3e-4 and abs(vd - 11 / 20) < 3e-4
for _ in range(1000):
    ns = rng.integers(1, 20, rng.integers(1, 8))
    assert np.mean(1 / ns) >= len(ns) / ns.sum() - 1e-12
k = np.arange(1, 200)
for th in (0.2, 0.5, 0.8):
    close((th * (1 - th) ** (k - 1) / k).sum(), -th * LOG(th) / (1 - th), 1e-9)
assert abs(2.3026 * 0.3010 - LOG(2)) < 5e-4

# ---------- 定理1.17・例1.18・演習1.2 ----------
def counts(docs_):
    N = {}
    for d in docs_:
        h = "^"
        for a in tuple(d) + ("E",):
            N.setdefault(h, {}).setdefault(a, 0)
            N[h][a] += 1
            h = a
    return N


def table(N, V_, alpha=F(0)):
    K = len(V_) + 1
    return {c: {a: F(N[c].get(a, 0) + alpha, 1) / (sum(N[c].values()) + K * alpha) for a in V_ + ("E",)} for c in N}


def prob(tab, s):
    p, h = F(1), "^"
    for a in tuple(s) + ("E",):
        p *= tab[h][a]
        h = a
    return p


Ex = [("雨", "傘"), ("傘",), ("雨", "雨", "傘")]
N = counts(Ex)
T = table(N, V)
assert T["^"] == D(0, 0, 0) | {"雨": F(2, 3), "傘": F(1, 3), "E": 0}
assert (T["雨"]["雨"], T["雨"]["傘"], T["雨"]["E"]) == (F(1, 3), F(2, 3), 0)
assert (T["傘"]["雨"], T["傘"]["傘"], T["傘"]["E"]) == (0, 0, 1)
lik = math.prod(prob(T, d) for d in Ex)
assert lik == F(4, 27) ** 2 and sum(len(d) + 1 for d in Ex) == 9
assert prob(T, ("傘", "雨")) == 0
T1 = table(N, V, F(1))
assert (T1["傘"]["雨"], T1["傘"]["傘"], T1["傘"]["E"]) == (F(1, 6), F(1, 6), F(4, 6))
assert prob(T1, ("傘", "雨")) > 0
ppl = float(lik) ** (-1 / 9)
close(ppl, (27 / 4) ** (2 / 9))
assert abs(ppl - 1.529) < 2e-3
assert abs((3 * 0.4771 - 2 * 0.3010) - 0.8293) < 1e-9 and abs(2 / 9 * 0.8293 - 0.1843) < 5e-5
# 最尤性を数値最適化で確かめる（各行を softmax で母数化して全尤度を最大化）
keys = list(N)
cnt = np.array([[N[c].get(a, 0) for a in V + ("E",)] for c in keys], float)
res = minimize(lambda z: -(cnt * np.log(np.array([softmax(r_) for r_ in z.reshape(3, 3)]) + 1e-300)).sum(),
               np.zeros(9), method="BFGS")
assert abs(res.fun - (-math.log(lik))) < 1e-4
# (c) ランダムな文書で、相対度数の表は確率の和が1（吸収確率を線形方程式で）
for _ in range(200):
    ds = [tuple(rng.choice(["a", "b", "c"], rng.integers(0, 6))) for _ in range(rng.integers(1, 5))]
    Nc = counts(ds)
    Tb = table(Nc, ("a", "b", "c"))
    ks = list(Tb)
    Q = np.array([[float(Tb[c][d]) if d != "^" else 0 for d in ks] for c in ks])
    stop = np.array([float(Tb[c]["E"]) for c in ks])
    end = np.linalg.solve(np.eye(len(ks)) - Q, stop)
    close(end[ks.index("^")], 1.0, 1e-9)

# 演習1.2
Ex2 = [("a", "b"), ("a", "a"), ("b",)]
N2 = counts(Ex2)
T2 = table(N2, ("a", "b"))
assert [T2["^"][a] for a in "abE"] == [F(2, 3), F(1, 3), 0]
assert [T2["a"][a] for a in "abE"] == [F(1, 3)] * 3
assert [T2["b"][a] for a in "abE"] == [0, 0, 1]
assert prob(T2, ("b", "a", "a")) == 0
S2 = table(N2, ("a", "b"), F(1))
assert [S2["^"][a] for a in "abE"] == [F(3, 6), F(2, 6), F(1, 6)]
assert [S2["a"][a] for a in "abE"] == [F(1, 3)] * 3
assert [S2["b"][a] for a in "abE"] == [F(1, 5), F(1, 5), F(3, 5)]
assert prob(S2, ("b", "a", "a")) == F(1, 135)
assert abs(135 ** 0.25 - 3.409) < 1e-3 and abs(math.sqrt(135) - 11.619) < 1e-3

# ---------- 定理1.19（ディリクレの事後平均を Monte Carlo 積分で） ----------
alpha, n = 0.5, np.array([3, 0, 1])
th = rng.dirichlet(np.full(3, alpha), 2_000_000)
w = np.prod(th ** n, axis=1)
post = (th * w[:, None]).sum(0) / w.sum()
assert np.allclose(post, (n + alpha) / (n.sum() + 3 * alpha), atol=5e-3), post

# ---------- perplexity・換算・演習1.3 ----------
assert (1 + 100) / 2 == 50.5 and math.isclose((1 * 100) ** 0.5, 10)
for K in (2, 5):
    close(math.exp(-sum(LOG(1 / K) for _ in range(7)) / 7), K)
assert (2.0 ** -12) ** (-1 / 12) == 2 and math.isclose((2.0 ** -9) ** (-1 / 3), 8)
assert math.isclose((2.0 ** -9) ** (-1 / 12), math.sqrt(math.sqrt(8)))
assert abs(math.sqrt(math.sqrt(8)) - 1.682) < 1e-3
assert math.isclose((2.0 ** -8) ** (-1 / 4), 4) and math.isclose((2.0 ** -8) ** (-1 / 8), 2)
assert math.isclose(0.25 ** 4, 0.5 ** 8)
# 複数の分割：トークン列を総当たりして文字列 ab の確率
pt = {"a": F(3, 10), "b": F(3, 10), "ab": F(2, 10)}
zs = [z for L in (1, 2) for z in itertools.product(pt, repeat=L) if "".join(z) == "ab"]
Pw = sum(math.prod(pt[x] for x in z) * F(2, 10) for z in zs)
assert Pw == F("0.058") and pt["ab"] * F(2, 10) == F("0.04")
# eos を数えるか、窓で区切るか
assert math.isclose((0.5 * 0.125) ** (-1 / 2), 4) and math.isclose(0.5 ** -1, 2)
assert math.isclose(0.5 ** (-1 / 8), 2 ** (1 / 8)) and math.isclose((0.5 ** 4) ** (-1 / 8), math.sqrt(2))
# 分布のずれ
close(kl([0.1, 0.9], [0.9, 0.1]), 0.8 * LOG(9))
# H(q) <= E[n] log K（r(s)=K^-(|s|+1) の和が1）
for vsize in (1, 3):
    K = vsize + 1
    close(sum(vsize ** m / K ** (m + 1) for m in range(400)), 1.0)

# ---------- 例1.23・定理1.22・定理1.29（1次の小さな連鎖で列挙と比較） ----------
# 列挙の打ち切り誤差を小さくするため、終端の確率が高い表で比べる
rowh = bigram(D(0.2, 0.2, 0.6), {"雨": D(0.1, 0.2, 0.7), "傘": D(0.2, 0.1, 0.7)})
P = {"^": [0.2, 0.2, 0.6], "雨": [0.1, 0.2, 0.7], "傘": [0.2, 0.1, 0.7]}
Q = np.array([[0, P[c][0], P[c][1]] for c in ("^", "雨", "傘")])
nu = np.linalg.solve(np.eye(3) - Q.T, [1, 0, 0])
H = lambda p: -sum(x * LOG(x) for x in p if x)
formula = sum(nu[i] * H(P[c]) for i, c in enumerate(("^", "雨", "傘")))
Hs, En = 0.0, 0.0
level = [((), 1.0)]
for depth in range(15):
    nxt = []
    for s, pr in level:
        rr = rowh(s)
        pe = pr * float(rr["E"])
        Hs -= pe * LOG(pe)
        En += pe * (len(s) + 1)
        if depth < 14:
            nxt += [(s + (a,), pr * float(rr[a])) for a in V]
    level = nxt
assert abs(En - nu.sum()) < 1e-4 and abs(Hs - formula) < 1e-3, (En, nu.sum(), Hs, formula)
row3 = bigram(D(0.5, 0.3, 0.2), {"雨": D(0.1, 0.6, 0.3), "傘": D(0.4, 0.1, 0.5)})

# ---------- 演習1.1・1.7 ----------
assert sent_prob(row3, ("雨", "傘")) == F("0.15") and sent_prob(row3, ("傘", "雨")) == F("0.036")
short = sum(sent_prob(row3, s) for s in all_sentences(V, 1))
assert short == F("0.5")
r2 = sum(row3(())[a] * row3((a,))[b] for a in V for b in V)
assert r2 == F("0.5")
# 打ち切り尤度の最大点を数値で
D_, A_, N_ = 3, 11, 5
g = np.linspace(1e-6, 1 - 1e-6, 100001)
assert abs(g[np.argmax(D_ * np.log(g) + A_ * np.log(1 - g))] - D_ / (D_ + A_)) < 2e-5
assert abs(g[np.argmax(N_ * np.log(g) + A_ * np.log(1 - g))] - N_ / (N_ + A_)) < 2e-5
assert N_ / (N_ + A_) > D_ / (D_ + A_)
# 打ち切りの記録の確率の和が1（L=3, 幾何分布）
th_ = F(1, 4)
assert sum((1 - th_) ** kk * th_ for kk in range(3)) + (1 - th_) ** 3 == 1
# 反例：記録 "b eos" と "a a a"
Nt = {"^": {"b": 1, "a": 1}, "b": {"E": 1}, "a": {"a": 2}}
Tt = table(Nt, ("a", "b"))
assert Tt["a"]["a"] == 1 and Tt["b"]["E"] == 1
assert sum(prob(Tt, s) for s in all_sentences(("a", "b"), 8) if all(x in Tt for x in s)) == F(1, 2)

print("check_ch01: all assertions passed")
