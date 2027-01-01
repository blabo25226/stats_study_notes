"""設計書 R3・R5 の修正8件の検算（査読_R3R5 の第3節の提案を、別の方法で確かめる）。

使い方: python r3r5_check.py rd | aipw | mnar | gee | meta | small
乱数の種は 20261224 に固定する。
"""
import sys
import numpy as np
from scipy.stats import norm, t as tdist

SEED = 20261224
expit = lambda z: 1 / (1 + np.exp(-z))


def rd():
    """R5 F17: 回帰不連続の局所線形推定。X を固定した条件付きの偏りと分散から被覆率を計算する。"""
    rng = np.random.default_rng(SEED)
    print("limit coverage at asymptotic MSE optimum", norm.cdf(1.96 - 0.5) - norm.cdf(-1.96 - 0.5))

    def bias_var(x, h, s=0.5):
        b = v = 0.0
        for side in (1, -1):
            xs = x[(side * x > 0) & (np.abs(x) < h)]
            w = 1 - np.abs(xs) / h
            s0, s1, s2 = w.sum(), (w * xs).sum(), (w * xs * xs).sum()
            l = w * (s2 - s1 * xs) / (s0 * s2 - s1 * s1)
            m = -side * xs * xs            # 右で -x^2、左で +x^2
            b += side * (l * m).sum()
            v += s * s * (l * l).sum()
        return b, v

    for n in (500, 5000):
        xs = [rng.standard_normal(n) for _ in range(300)]
        hs = np.linspace(0.25, 0.9, 27)
        mse = []
        for h in hs:
            bv = np.array([bias_var(x, h) for x in xs])
            mse.append(np.mean(bv[:, 0] ** 2 + bv[:, 1]))
        h0 = hs[int(np.argmin(mse))]
        for c in (1.0, 1.25):
            bv = np.array([bias_var(x, c * h0) for x in xs])
            r = bv[:, 0] / np.sqrt(bv[:, 1])
            print(n, "h", round(c * h0, 3), "mean bias/se", round(float(np.mean(np.abs(r))), 3),
                  "coverage", round(float(np.mean(norm.cdf(1.96 - r) - norm.cdf(-1.96 - r))), 4))


def aipw():
    """R3 §3.2 の表: 影響関数の2次モーメントを Gauss 型の格子で積分し、漸近標準偏差を出す。"""
    g = np.linspace(-14, 14, 2801)
    w = np.exp(-g * g / 2) / np.sqrt(2 * np.pi) * (g[1] - g[0])
    x1 = np.linspace(-8, 8, 401)
    w1 = np.exp(-x1 * x1 / 2) / np.sqrt(2 * np.pi) * (x1[1] - x1[0])
    X1, X2 = np.meshgrid(x1, g, indexing="ij")
    W = np.outer(w1, w)
    E = lambda f: float((W * f).sum())
    e = expit(0.25 + 0.7 * X1 - 0.2 * X2 ** 2)
    mu1, mu0 = 1 + X1 + X2 ** 2, X1 + X2 ** 2
    n = 1000
    Z = [np.ones_like(X1), X1, X2 ** 2]
    J = np.array([[E(a * b * e * (1 - e)) for b in Z] for a in Z])

    def var(m1, m0, project):
        # phi = A(Y-m1)/e - (1-A)(Y-m0)/(1-e) + m1 - m0 - 1
        d1, d0 = mu1 - m1, mu0 - m0
        r = m1 - m0 - 1
        second = E((d1 ** 2 + 1) / e + (d0 ** 2 + 1) / (1 - e) + 2 * r * (d1 - d0) + r ** 2)
        if project:   # 正しい傾向スコアモデルのスコアへの射影を引く
            c = np.array([E(z * (d1 * (1 - e) + d0 * e)) for z in Z])
            second -= c @ np.linalg.solve(J, c)
        return second
    zero = np.zeros_like(X1)
    print("IPW true e", np.sqrt(var(zero, zero, False) / n))
    print("IPW est e", np.sqrt(var(zero, zero, True) / n))

    def proj(weight, target, feats):
        G = np.array([[E(weight * a * b) for b in feats] for a in feats])
        c = np.array([E(weight * a * target) for a in feats])
        co = np.linalg.solve(G, c)
        return sum(k * f for k, f in zip(co, feats))
    F = [np.ones_like(X1), X1, X2]
    print("AIPW e only (arm-wise OLS)", np.sqrt(var(proj(e, mu1, F), proj(1 - e, mu0, F), True) / n))
    print("AIPW both", np.sqrt(var(mu1, mu0, True) / n), "bound", E(1 / e + 1 / (1 - e)))
    # E[1/e^3] は exp(0.6 x^2 - 0.5 x^2) を含み発散する
    for L in (6, 9, 12):
        mk = np.abs(X2) < L
        print("truncated E[1/e^3], |X2|<", L, E(mk / e ** 3))


def mnar():
    """R3 第6章 (a)〜(c): 完全ケースの平均差と ANCOVA の極限を求積で出す。"""
    y1 = np.linspace(-9, 9, 1201)
    ep = np.linspace(-9, 9, 1201)
    Y1, EP = np.meshgrid(y1, ep, indexing="ij")
    W = np.exp(-(Y1 ** 2 + EP ** 2) / 2) / (2 * np.pi) * (y1[1] - y1[0]) ** 2

    def run(name, r0, r1):
        M = np.zeros((3, 3)); c = np.zeros(3); mean = []
        for a, r in ((0, r0), (1, r1)):
            Y2 = 0.5 * a + 0.6 * Y1 + 0.8 * EP
            q = W * r(Y1, Y2)
            mean.append((q * Y2).sum() / q.sum())
            f = [np.ones_like(Y1), np.full_like(Y1, a), Y1]
            for i in range(3):
                c[i] += (q * f[i] * Y2).sum()
                for j in range(3):
                    M[i, j] += (q * f[i] * f[j]).sum()
        print(name, "complete-case diff", round(mean[1] - mean[0], 4),
              "ANCOVA", round(np.linalg.solve(M, c)[1], 4))
    run("a", lambda u, v: expit(1 + u), lambda u, v: expit(1 - u))
    run("b", lambda u, v: expit(0.5 + v), lambda u, v: expit(0.5 + v))
    run("c", lambda u, v: expit(0.5 + u), lambda u, v: expit(0.5 + v))


def gee():
    """R3 第2章: 割合が Beta 分布、対数オッズ比の Wald 検定。"""
    rng = np.random.default_rng(SEED)
    R, m, p, rho = 40000, 20, 0.3, 0.05
    s = 1 / rho - 1
    for K in (6, 10, 20, 40):
        k = K // 2
        ybar = rng.binomial(m, rng.beta(p * s, (1 - p) * s, size=(R, 2, k))) / m
        ph = ybar.mean(2)
        V = (((ybar - ph[..., None]) ** 2).sum(2) / (k * ph * (1 - ph)) ** 2).sum(1)
        lor = np.log(ph[:, 1] / (1 - ph[:, 1])) - np.log(ph[:, 0] / (1 - ph[:, 0]))
        out = []
        for f in (1.0, k / (k - 1), (k / (k - 1)) ** 2):
            z = np.abs(lor) / np.sqrt(f * V)
            out += [np.mean(z > 1.96), np.mean(z > tdist.ppf(0.975, K - 2))]
        print(K, np.round(out, 3))


def meta():
    """R3 第16章: 研究内分散は対数正規（中央値0.05、対数の標準偏差0.8）。"""
    rng = np.random.default_rng(SEED)
    R, tau2 = 40000, 0.05
    for K in (3, 5, 10):
        v = 0.05 * np.exp(0.8 * rng.standard_normal((R, K)))
        y = rng.standard_normal((R, K)) * np.sqrt(v + tau2)
        w = 1 / v
        mu = (w * y).sum(1) / w.sum(1)
        Q = (w * (y - mu[:, None]) ** 2).sum(1)
        t2 = np.maximum(0, (Q - (K - 1)) / (w.sum(1) - (w ** 2).sum(1) / w.sum(1)))
        ws = 1 / (v + t2[:, None])
        mus = (ws * y).sum(1) / ws.sum(1)
        q = (ws * (y - mus[:, None]) ** 2).sum(1) / (K - 1)
        dl = np.mean(np.abs(mus) * np.sqrt(ws.sum(1)) > 1.96)
        hk = np.mean(np.abs(mus) * np.sqrt(ws.sum(1) / q) > tdist.ppf(0.975, K - 1))
        print(K, "DL", round(dl, 3), "HKSJ", round(hk, 3))


def small():
    """残りの小さな確認。"""
    S = 2 * np.eye(3) + np.ones((3, 3))
    def eps(C):
        T = C @ S @ C.T
        return np.trace(T) ** 2 / (2 * np.trace(T @ T))
    C = np.array([[1, -1, 0], [1, 1, -2.0]])
    print("epsilon orthonormal", eps(C / np.linalg.norm(C, axis=1, keepdims=True)), "raw", eps(C))
    # 反例9.4: E[1/e]=inf でも sigma1^2 = e なら E[sigma1^2/e] = 1
    x = np.linspace(-1, 1, 5)
    for L in (6, 9, 12):
        g = np.linspace(-L, L, 20001)
        w = np.exp(-g * g / 2) / np.sqrt(2 * np.pi) * (g[1] - g[0])
        e = expit(1 - g * g / 2)
        print("L", L, "E[1/e]", (w / e).sum(), "E[e/e]", (w * e / e).sum())
    # 2値曝露の非差異的誤分類: 観測リスク差 = 真のリスク差 * p(1-p)(se+sp-1)/{q(1-q)}
    p, r1, r0 = 0.3, 0.5, 0.2
    for se, sp in ((0.8, 0.9), (0.5, 0.5), (0.3, 0.4)):
        q = se * p + (1 - sp) * (1 - p)
        rd_obs = (se * p * r1 + (1 - sp) * (1 - p) * r0) / q \
            - ((1 - se) * p * r1 + sp * (1 - p) * r0) / (1 - q)
        print("se,sp", se, sp, "true RD", r1 - r0, "observed", round(rd_obs, 4),
              "formula", round((r1 - r0) * p * (1 - p) * (se + sp - 1) / (q * (1 - q)), 4))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print("==", name)
        globals()[name]()
