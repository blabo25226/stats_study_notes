"""第2章の本文と解答の数値・反例・恒等式の検算。不一致なら assert で非0終了。

式を写すだけでなく、総当たり・数値最適化・列の列挙など別の方法でも確かめる。
反例の最小性の全範囲の総当たりは search_ch02.rs（出力 search_ch02_output.txt）で行い、
ここでは小さい範囲だけを独立の実装で確かめ直す。
"""
import itertools
import math
import pathlib
from collections import Counter
from fractions import Fraction as F

import numpy as np
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
rng = np.random.default_rng(2)
EOS = "$"


def merge(seq, a, b):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == (a, b):
            out.append(a + b)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def pairs(C):
    c = Counter()
    for s, f in C:
        for p in zip(s, s[1:]):
            c[p] += f
    return c


def total(C):
    return sum(len(s) * f for s, f in C)


def apply(C, p):
    return [(merge(s, *p), f) for s, f in C]


def greedy(C, m):
    """同数をすべて試したときの、BPE の m 回後の総数の集合と、規則の列。"""
    c = pairs(C)
    if m == 0 or not c:
        return {total(C)}
    top = max(c.values())
    return set().union(*[greedy(apply(C, p), m - 1) for p, v in c.items() if v == top])


def best(C, m):
    c = pairs(C)
    if m == 0 or not c:
        return total(C)
    return min(best(apply(C, p), m - 1) for p in c)


def corpus(words):
    return [(list(w), f) for w, f in words]


def encode(w, rules):
    s = list(w)
    for p in rules:
        s = merge(s, *p)
    return s


# --- 2.1 節の手計算 ---
C = corpus([("あめ", 6), ("あめが", 4), ("かめ", 3), ("かさ", 5), ("あさ", 2)])
assert total(C) == 44
assert pairs(C) == Counter({("あ", "め"): 10, ("か", "さ"): 5, ("め", "が"): 4, ("か", "め"): 3, ("あ", "さ"): 2})
rules, tot = [], []
for _ in range(3):
    c = pairs(C)
    top = max(c.values())
    assert list(c.values()).count(top) == 1
    p = max(c, key=c.get)
    rules.append(p)
    C = apply(C, p)
    tot.append(total(C))
assert rules == [("あ", "め"), ("か", "さ"), ("あめ", "が")] and tot == [34, 29, 25]
assert encode("かさめがあめ", rules) == ["かさ", "め", "が", "あめ"]
assert encode("あめがさ", rules) == ["あめが", "さ"]


# --- 分割の個数 ---
def segs(w, V):
    if not w:
        return [[]]
    return [[w[:i]] + r for i in range(1, len(w) + 1) if w[:i] in V for r in segs(w[i:], V)]


def count_rec(w, V):
    N = [1] + [0] * len(w)
    for i in range(1, len(w) + 1):
        N[i] = sum(N[i - len(u)] for u in V if len(u) <= i and w[i - len(u):i] == u)
    return N[-1]


for _ in range(200):
    w = "".join(rng.choice(list("ab"), rng.integers(1, 8)))
    allV = {w[i:j] for i in range(len(w)) for j in range(i + 1, len(w) + 1)}
    assert len(segs(w, allV)) == count_rec(w, allV) == 2 ** (len(w) - 1)
    V = {u for u in allV if rng.random() < 0.6}
    assert len(segs(w, V)) == count_rec(w, V)
assert 2 ** (10 - 1) == 512
assert segs("ab", {"a", "b", "ab"}) == [["a", "b"], ["ab"]] and segs("a", {"ab"}) == []

# --- 併合とトークン数 ---
assert pairs(corpus([("aaa", 1)]))[("a", "a")] == 2 and merge(list("aaa"), "a", "a") == ["aa", "a"]
for ell in range(1, 12):
    assert ell - len(merge(["a"] * ell, "a", "a")) == ell // 2
for _ in range(500):
    s = list("".join(rng.choice(list("ab"), rng.integers(2, 12))))
    for p, n in pairs([(s, 1)]).items():
        r = len(s) - len(merge(s, *p))
        assert 1 <= r <= n and (p[0] == p[1] or r == n)
        assert "".join(merge(s, *p)) == "".join(s)

# --- 貪欲の反例 ---
C = corpus([("abab", 1), ("ab", 1), ("ba", 3)])
assert total(C) == 12 and pairs(C) == Counter({("b", "a"): 4, ("a", "b"): 3})
assert greedy(C, 2) == {7} and best(C, 2) == 6
assert total(apply(C, ("b", "a"))) == 8 and pairs(apply(C, ("b", "a"))) == Counter(
    {("a", "ba"): 1, ("ba", "b"): 1, ("a", "b"): 1})
assert total(apply(apply(C, ("a", "b")), ("b", "a"))) == 6
C = corpus([("aaabaab", 1)])
assert greedy(C, 2) == {4} and total(apply(apply(C, ("a", "b")), ("a", "ab"))) == 3 == best(C, 2)
C = corpus([("aaaaababab", 1)])
assert greedy(C, 1) == {8} and best(C, 1) == 7 and pairs(C)[("a", "a")] == 4


def corpora(N, adjacent_distinct):
    """総文字数 N、語の長さ2以上のコーパス（文字の付け替えを除く）。"""
    def parts(n, mx):
        if n == 0:
            yield []
        for L in range(min(n, mx), 1, -1):
            for r in parts(n - L, L):
                yield [L] + r
    for lens in parts(N, N):
        def rec(i, j, m, ws, cur):
            if i == len(lens):
                yield ws
                return
            if j == lens[i]:
                yield from rec(i + 1, 0, m, ws + [cur], "")
                return
            for c in range(m + 1):
                ch = "abcdefghij"[c]
                if adjacent_distinct and cur and cur[-1] == ch:
                    continue
                yield from rec(i, j + 1, m + (c == m), ws, cur + ch)
        yield from rec(0, 0, 0, [], "")


for m, adj, Nmax in [(2, True, 8), (2, False, 6), (1, False, 7), (1, True, 8)]:
    for N in range(2, Nmax + 1):
        for ws in corpora(N, adj):
            C = corpus([(w, 1) for w in ws])
            assert min(greedy(C, m)) == best(C, m), (m, adj, ws)
out = (HERE / "search_ch02_output.txt").read_text(encoding="utf-8")
assert "N=11 none" in out and '["abab", "ab", "ba", "ba", "ba"] greedy=7 best=6' in out
assert '["aaabaab"] greedy=4 best=3' in out and '["aaaaababab"] greedy=8 best=7' in out

# --- 日本語・数字・数式 ---
assert len("雨が降る") == 4 and len("雨が降る".encode()) == 12
assert len("it rains") == len("it rains".encode()) == 8
assert len("𠮟".encode()) == 4 and "雨".encode() == bytes([0xE9, 0x9B, 0xA8])
try:
    bytes([0xE9, 0x9B]).decode()
    raise AssertionError("途中で切れたバイト列が読めた")
except UnicodeDecodeError:
    pass
assert sorted(segs("雨が降る", {"雨", "が", "降る", "雨が", "降", "る"})) == sorted(
    [["雨", "が", "降る"], ["雨が", "降る"], ["雨", "が", "降", "る"], ["雨が", "降", "る"]])
left = lambda s: [s[i:i + 3] for i in range(0, len(s), 3)]
right = lambda s: [x[::-1] for x in left(s[::-1])][::-1]
assert left("1234") == ["123", "4"] and right("1234") == ["1", "234"]
assert left("12345") == ["123", "45"] and right("12345") == ["12", "345"]
assert (len("x^2"), len("x^2".encode())) == (3, 3) and (len("x²"), len("x²".encode())) == (2, 3)


# --- unigram: 漸化式と総当たり ---
def p_tok(z, pi):
    return math.prod([pi[u] for u in z]) * pi[EOS]


def forward(w, pi, op=sum):
    a = [1] + [0] * len(w)
    for i in range(1, len(w) + 1):
        a[i] = op([a[i - len(u)] * p for u, p in pi.items() if u != EOS and len(u) <= i and w[:i].endswith(u)] or [0])
    return a


def backward(w, pi):
    b = [0] * len(w) + [1]
    for i in range(len(w) - 1, -1, -1):
        b[i] = sum(p * b[i + len(u)] for u, p in pi.items() if u != EOS and w.startswith(u, i))
    return b


def brute(w, pi):
    return sum(p_tok(z, pi) for z in segs(w, set(pi) - {EOS}))


def em_step(data, pi):
    c = Counter({u: 0 for u in pi})
    for w in data:
        a, b = forward(w, pi), backward(w, pi)
        for u in pi:
            if u != EOS:
                c[u] += sum(a[i] * pi[u] * b[i + len(u)] for i in range(len(w)) if w.startswith(u, i)) / a[-1]
        c[EOS] += 1
    # 期待回数は総当たりでも同じ
    c2 = Counter({EOS: len(data)})
    for w in data:
        P = brute(w, pi)
        for z in segs(w, set(pi) - {EOS}):
            for u in z:
                c2[u] += p_tok(z, pi) / P
    assert all(abs(float(c[u]) - float(c2[u])) < 1e-9 for u in pi)
    S = sum(c.values())
    return {u: c[u] / S for u in pi}, S


def loglik(data, pi):
    return sum(math.log(brute(w, pi)) for w in data)


V = ["a", "b", "ab", "ba"]
for _ in range(100):
    x = rng.dirichlet(np.ones(5))
    pi = dict(zip(V + [EOS], x.tolist()))
    data = ["".join(rng.choice(list("ab"), rng.integers(0, 7))) for _ in range(3)]
    for w in data:
        assert math.isclose(forward(w, pi)[-1] * pi[EOS], brute(w, pi), rel_tol=1e-12)
        assert math.isclose(forward(w, pi, max)[-1] * pi[EOS], max(p_tok(z, pi) for z in segs(w, set(V))), rel_tol=1e-12)
    new, S = em_step(data, pi)
    kl = sum(new[u] * math.log(new[u] / pi[u]) for u in pi if new[u] > 0)
    assert loglik(data, new) - loglik(data, pi) >= S * kl - 1e-10 and kl >= -1e-12

# 例題
pi = {u: F(1, 4) for u in ["a", "b", "ab", EOS]}
assert p_tok(["a", "b"], pi) == F(1, 64) and p_tok(["ab"], pi) == F(1, 16)
new, S = em_step(["ab", "a"], pi)
assert S == F(21, 5) and new == {"a": F(6, 21), "b": F(1, 21), "ab": F(4, 21), EOS: F(10, 21)}
assert brute("ab", pi) * brute("a", pi) == F(5, 1024)
assert brute("a", new) == F(60, 441) and brute("ab", new) == F(900, 9261)
assert round(float(F(5, 1024)), 4) == 0.0049 and round(float(F(60, 441) * F(900, 9261)), 4) == 0.0132
# 動かない点
stuck = {"a": F(1, 3), "b": F(1, 3), "ab": F(0), EOS: F(1, 3)}
assert em_step(["ab"], stuck)[0] == stuck and brute("ab", stuck) == F(1, 27)
assert brute("ab", {"a": F(0), "b": F(0), "ab": F(1, 2), EOS: F(1, 2)}) == F(1, 4)


# --- 漏れ（長さごとに状態の確率を進めて足す。本文の連立方程式とは別の計算） ---
def leak(pi, steps=400):
    state, std = {False: 1.0, True: 0.0}, 0.0  # True: 直前が a
    for _ in range(steps):
        new = {False: 0.0, True: 0.0}
        for after_a, mass in state.items():
            std += mass * float(pi[EOS])
            new[True] += mass * float(pi["a"])
            new[False] += mass * float(pi["ab"])
            if not after_a:
                new[False] += mass * float(pi["b"])
        state = new
    return 1 - std


pi1 = {"a": 0.3, "b": 0.3, "ab": 0.2, EOS: 0.2}
assert math.isclose(brute("ab", pi1), 0.058) and math.isclose(p_tok(["ab"], pi1), 0.04)
assert math.isclose(leak(pi1), 9 / 29, rel_tol=1e-9)


def fit_unigram(q):
    """q: 文字列 -> 確率。e(W) の対数尤度の期待値を数値的に最大にする。"""
    keys = ["a", "b", "ab", EOS]
    count = {u: sum(p * encode(w, [("a", "b")]).count(u) for w, p in q.items()) for u in keys[:3]}
    count[EOS] = 1
    obj = lambda t: -sum(count[u] * (t[i] - np.log(np.exp(t).sum())) for i, u in enumerate(keys))
    t = minimize(obj, np.zeros(4), method="BFGS", options={"gtol": 1e-10}).x
    return dict(zip(keys, (np.exp(t) / np.exp(t).sum()).tolist()))


p2 = fit_unigram({"a": 1 / 3, "b": 1 / 3, "ab": 1 / 3})
assert np.allclose([p2[u] for u in ["a", "b", "ab", EOS]], [1 / 6] * 3 + [1 / 2], atol=1e-6)
assert math.isclose(leak({"a": F(1, 6), "b": F(1, 6), "ab": F(1, 6), EOS: F(1, 2)}), 1 / 19, rel_tol=1e-9)

# 境界の問題
Ptok = {("ab",): F(7, 10), ("a", "c"): F(3, 10)}
assert all(tuple(encode("".join(z), [("a", "b")])) == z for z in Ptok)
assert sum(p for z, p in Ptok.items() if "".join(z).startswith("ab")) == F(7, 10)
assert sum(p for z, p in Ptok.items() if z[:2] == ("a", "b")) == 0

# --- 埋め込み：勾配 ---
K, d, T = 5, 3, 4
Wg = [rng.normal(size=d) for _ in range(T)]
E = rng.normal(size=(d, K))
ctx = [0, 2, 2, 4]
loss = lambda E: sum(np.tanh(Wg[i] @ E[:, a]) for i, a in enumerate(ctx)) ** 2


def numgrad(f, X, h=1e-6):
    G = np.zeros_like(X)
    for i in np.ndindex(X.shape):
        H = np.zeros_like(X)
        H[i] = h
        G[i] = (f(X + H) - f(X - H)) / (2 * h)
    return G


S = sum(np.tanh(Wg[i] @ E[:, a]) for i, a in enumerate(ctx))
G = sum(np.outer(2 * S * (1 - np.tanh(Wg[i] @ E[:, a]) ** 2) * Wg[i], np.eye(K)[a]) for i, a in enumerate(ctx))
assert np.allclose(G, numgrad(loss, E), atol=1e-6) and np.allclose(G[:, [1, 3]], 0)


def softmax(x):
    y = np.exp(x - x.max(axis=0))
    return y / y.sum(axis=0)


def shared_loss(E):  # 重み共有
    h = np.tanh(E[:, ctx].sum(axis=1))
    return -np.log(softmax(E.T @ h)[1])


assert np.all(np.linalg.norm(numgrad(shared_loss, E), axis=0) > 1e-6)

# 座標の取り替え
W, U, A, B = rng.normal(size=(4, d)), rng.normal(size=(d, K)), rng.normal(size=(d, d)), rng.normal(size=(d, d))
V_o = rng.normal(size=(d, 4))
net = lambda E, W, U, V_o: softmax(U.T @ (V_o @ np.tanh(sum(W @ E[:, a] for a in ctx))))
base = net(E, W, U, V_o)
assert np.allclose(base, net(A @ E, W @ np.linalg.inv(A), U, V_o))
assert np.allclose(base, net(E, W, np.linalg.inv(B).T @ U, B @ V_o))
v = rng.normal(size=(d, 1))
assert np.allclose(base, net(E, W, U + v, V_o))
cos = lambda x, y: float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
assert math.isclose(cos([1, 1], [2, -1]), 1 / math.sqrt(10))
assert math.isclose(cos(np.diag([1, 2]) @ [1, 1], np.diag([1, 2]) @ [2, -1]), -1 / math.sqrt(10))
far = U + 1e6 * v
assert min(cos(far[:, i], far[:, j]) for i in range(K) for j in range(K)) > 1 - 1e-6


# --- 階数 ---
def rank(M):
    return int(np.linalg.matrix_rank(M, tol=1e-9))


for _ in range(100):
    K, dh, n = int(rng.integers(3, 8)), int(rng.integers(1, 4)), 9
    Z = rng.normal(size=(K, dh)) @ rng.normal(size=(dh, n))
    assert rank(Z) <= dh and rank(np.log(softmax(Z))) <= dh + 1
for K in range(2, 9):
    P = (np.ones((K, K)) + np.eye(K)) / (K + 1)
    assert np.allclose(P.sum(axis=0), 1) and rank(np.log(P)) == K
for _ in range(50):
    K = int(rng.integers(3, 7))
    P = rng.dirichlet(np.ones(K), size=8).T
    Z = np.log(P) - np.log(P[0])
    assert rank(Z) <= K - 1 and np.allclose(softmax(Z), P)
P3 = (np.ones((3, 3)) + np.eye(3)) / 4
assert rank(np.log(P3)) == 3 > 1 + 1
Zb = np.outer([0, 1, 2], [0, 1, 2]) + np.array([[0], [1], [0]])
assert rank(Zb) <= 2 and rank(np.log(softmax(Zb.astype(float)))) == 3


# --- 共起 ---
def J(s, P, Pw, Q, k):
    return float(np.sum(P * -np.logaddexp(0, -s) + k * np.outer(Pw, Q) * -np.logaddexp(0, s)))


for _ in range(20):
    P = rng.dirichlet(np.ones(6)).reshape(2, 3)
    Pw, Q, k = P.sum(axis=1), rng.dirichlet(np.ones(3)), float(rng.uniform(0.3, 5))
    star = np.log(P / np.outer(Pw, Q)) - math.log(k)
    r = minimize(lambda x: -J(x.reshape(2, 3), P, Pw, Q, k), np.zeros(6), method="BFGS", options={"gtol": 1e-10})
    assert np.allclose(r.x.reshape(2, 3), star, atol=1e-4)

# --- 演習 ---
C = corpus([("xyz", 4), ("xy", 3), ("yz", 5)])
assert total(C) == 28 and pairs(C) == Counter({("x", "y"): 7, ("y", "z"): 9})
assert greedy(C, 2) == {15} and best(C, 2) == 15
assert total(apply(C, ("y", "z"))) == 19 and total(apply(C, ("x", "y"))) == 21
assert best(apply(C, ("x", "y")), 1) == 16
r = [("y", "z"), ("x", "yz")]
assert encode("xyzxy", r) == ["xyz", "x", "y"] and encode("xxyz", r) == ["x", "xyz"]

pi = {"a": F(3, 10), "b": F(1, 5), "ab": F(1, 5), "ba": F(1, 10), EOS: F(1, 5)}
assert count_rec("abab", {"a", "b", "ab", "ba"}) == 5
assert forward("abab", pi) == [1, F(3, 10), F(26, 100), F(108, 1000), F(736, 10000)]
assert brute("abab", pi) == F(1472, 100000)
assert forward("abab", pi, max) == [1, F(3, 10), F(1, 5), F(6, 100), F(4, 100)]
top = max(segs("abab", set(pi) - {EOS}), key=lambda z: p_tok(z, pi))
assert top == ["ab", "ab"] and p_tok(top, pi) == F(8, 1000)

E3 = np.array([[1, 1, 0], [1, -1, 1]], float)
U3 = np.array([[1, 0, 0], [0, 1, 0]], float)
A = np.diag([2.0, 1.0])
assert np.array_equal(U3.T @ E3[:, 0], [1, 1, 0])
assert np.allclose(np.linalg.inv(A) @ A @ E3, E3)
assert abs(cos(E3[:, 0], E3[:, 1])) < 1e-12 and math.isclose(cos((A @ E3)[:, 0], (A @ E3)[:, 1]), 0.6)
assert np.allclose(softmax(U3.T @ E3[:, 0]), softmax((U3 + 5).T @ E3[:, 0]))

p3 = fit_unigram({"ab": 0.5, "a": 0.25, "b": 0.25})
assert np.allclose([p3[u] for u in ["a", "b", "ab", EOS]], [1 / 8, 1 / 8, 1 / 4, 1 / 2], atol=1e-6)
pi = {"a": F(1, 8), "b": F(1, 8), "ab": F(1, 4), EOS: F(1, 2)}
assert brute("ab", pi) == F(17, 128) and p_tok(["ab"], pi) == F(1, 8)
assert math.isclose(leak(pi), 1 / 33, rel_tol=1e-9)


def enum_prefix(prefix, pi, depth=3):
    """最初の depth トークンで、復元が prefix で始まる確率（prefix は depth 文字以下）。"""
    return sum(math.prod(pi[u] for u in z) for z in itertools.product([u for u in pi if u != EOS], repeat=depth)
               if "".join(z).startswith(prefix)) + sum(
        math.prod(pi[u] for u in z) * pi[EOS] for n in range(depth)
        for z in itertools.product([u for u in pi if u != EOS], repeat=n) if "".join(z).startswith(prefix))


assert enum_prefix("ab", pi) / enum_prefix("a", pi) == F(17, 24)

# B2
assert np.allclose(softmax(np.outer([1, 0, 0], [math.log(2), math.log(4)])),
                   np.array([[1 / 2, 2 / 3], [1 / 4, 1 / 6], [1 / 4, 1 / 6]]))
L2 = np.log(P3[:, :2])
grid = np.linspace(-8, 8, 161)
assert min(np.linalg.svd(L2 + np.array([c1, c2]), compute_uv=False)[1] for c1 in grid for c2 in grid) > 0.1

# C1
P = np.array([[0.4, 0.1], [0.1, 0.4]])
Pw = Q = np.array([0.5, 0.5])
star = np.log(P / np.outer(Pw, Q))
assert np.allclose(star, np.log([[1.6, 0.4], [0.4, 1.6]])) and rank(star) == 2
g, f = math.log(1.6), math.log(0.4)
assert g > 0 > f and math.isclose(g + f, math.log(16 / 25)) and g * g - f * f != 0
vals = []
for _ in range(30):
    r = minimize(lambda x: -J(np.outer(x[:2], x[2:]), P, Pw, Q, 1), rng.normal(size=4), method="BFGS")
    vals.append(-r.fun)
assert max(vals) < J(star, P, Pw, Q, 1) - 1e-3

# --- 数値実験の表と本文の一致 ---
sim = (HERE / "sim_ch02_output.txt").read_text(encoding="utf-8")
tex = (HERE.parent / "parts" / "ch02.tex").read_text(encoding="utf-8")
block = sim.split("[seed 101]")[1].split("[seed 202]")[0]
for line in block.splitlines():
    t = line.split()
    if t and t[0] in {"0", "2", "5", "10", "20"}:
        row = f"{t[0]} & {t[1]} & {t[3]} {t[4]} & {t[5]} {t[6]}"
        assert row in tex, row
        gap = float(t[9])
        if gap:
            e = math.floor(math.log10(gap))
            m = round(gap / 10 ** e)
            assert f"約${m}\\times10^{{{e}}}$" in tex, (gap, m, e)
assert "as predicted" in sim and "C1/C3: pass" in sim
print("check_ch02: all assertions passed")
