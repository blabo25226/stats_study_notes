"""MB3 第7章の数値実験：分裂と死のある細胞を1個ずつ動かす。

目的と理論値（本文の式）
  E1 2状態 k1=k2=1, beta=(1.5,0.5), d=(0.5,0.5), g=(1,0), 初期200個（状態は一様）, T=8
     p(T)：集団の型1の割合（行列の指数関数による有限時間の値）
     lam ：log(N(8)/N(4))/4
     anc ：時刻8の細胞の、時刻4の先祖が型1である割合（多対一の公式の有限時間の値）
     fwd ：型1から出て分裂では片方の娘を追い、時刻2まで生きた系譜の型1の割合 = (1+e^{-4})/2
  E2 分裂時間が形状2・率2のガンマ分布（平均1）, 死なし, 齢0の細胞100個, T=7
     安定な齢の分布 2 lam e^{-lam a} S(a) の平均齢と P(a<0.5)、lam=2(sqrt2-1)（log(N(7)/N(5))/2）
  E3 刻み h=0.1, 0.05 の離散時間の近似の成長率 log(N(8)/N(4))/4（理論値は (I+hM) のべき）

合否の基準（実行の前に固定した。結果を見て変えない）
  9個の量のそれぞれで |推定 - 理論| <= z*SE（z は両側確率 0.005/9）かつ SE <= 0.02*|理論|。
  加えて、増殖を無視した割合 0.5 と p(T) の推定が 10 SE より離れること（失敗するはずの公式の確認）。
  繰り返しはシード3個×各10回の計30回。SE は30個の推定値の標準偏差/sqrt(30)。
  1つでも満たさなければ終了コード1。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.stats import norm

SEED = 20261231
K = 1.0
BETA = np.array([1.5, 0.5])
DEATH = np.array([0.5, 0.5])
M = np.array([[-K + 1.0, K], [K, -K + 0.0]])  # Q^T + G
LAM_AGE = 2 * (np.sqrt(2) - 1)
FIGS = pathlib.Path(__file__).resolve().parents[1] / "figs"


def exact_tree(rng, n0=200, T=8.0, S=4.0):
    state = rng.integers(0, 2, n0)
    t = np.zeros(n0)
    anc = np.full(n0, -1)
    n_s = 0
    final_state, final_anc = [], []
    rate = K + BETA + DEATH
    while state.size:
        new_t = t + rng.exponential(1.0 / rate[state])
        cross = (t <= S) & (new_t > S)
        anc[cross] = state[cross]
        n_s += int(cross.sum())
        done = new_t > T
        final_state.append(state[done])
        final_anc.append(anc[done])
        state, t, anc = state[~done], new_t[~done], anc[~done]
        u = rng.random(state.size) * rate[state]
        switch = u < K
        divide = (u >= K) & (u < K + BETA[state])
        nxt = np.where(switch, 1 - state, state)
        keep = switch | divide
        state = np.concatenate([nxt[keep], nxt[divide]])
        t = np.concatenate([t[keep], t[divide]])
        anc = np.concatenate([anc[keep], anc[divide]])
    fs = np.concatenate(final_state)
    fa = np.concatenate(final_anc)
    return (fs == 0).mean(), np.log(fs.size / n_s) / (T - S), (fa == 0).mean()


def forward_lineage(rng, n=20000, T=2.0):
    state = np.zeros(n, dtype=int)
    t = np.zeros(n)
    out = []
    rate = K + BETA + DEATH
    while state.size:
        t = t + rng.exponential(1.0 / rate[state])
        done = t > T
        out.append(state[done])
        state, t = state[~done], t[~done]
        u = rng.random(state.size) * rate[state]
        switch = u < K
        divide = (u >= K) & (u < K + BETA[state])  # 娘の片方を追う（状態は同じ）
        state = np.where(switch, 1 - state, state)[switch | divide]
        t = t[switch | divide]
    return (np.concatenate(out) == 0).mean()


def age_tree(rng, n0=100, T=7.0, S=5.0):
    birth = np.zeros(n0)
    ages, n_s = [], 0
    while birth.size:
        end = birth + rng.gamma(2.0, 0.5, birth.size)
        n_s += int(((birth <= S) & (end > S)).sum())
        alive = end > T
        ages.append(T - birth[alive])
        born = end[~alive]
        birth = np.concatenate([born, born])
    a = np.concatenate(ages)
    return a, np.log(a.size / n_s) / (T - S)


def discrete_tree(rng, h, n0=200, T=8.0, S=4.0):
    state = rng.integers(0, 2, n0)
    n_s = 0
    for step in range(int(round(T / h))):
        if step == int(round(S / h)):
            n_s = state.size
        u = rng.random(state.size)
        b, d = BETA[state] * h, DEATH[state] * h
        divide = u < b
        die = (u >= b) & (u < b + d)
        switch = (u >= b + d) & (u < b + d + K * h)
        nxt = np.where(switch, 1 - state, state)
        state = np.concatenate([nxt[~die], nxt[divide]])
    return np.log(state.size / n_s) / (T - S)


def replicate(seq):
    rng = np.random.default_rng(seq)
    p, lam, anc = exact_tree(rng)
    fwd = forward_lineage(rng)
    ages, lam_age = age_tree(rng)
    hist = np.histogram(ages, bins=30, range=(0, 3))[0] / ages.size
    d1 = discrete_tree(rng, 0.1)
    d2 = discrete_tree(rng, 0.05)
    return [p, lam, anc, fwd, ages.mean(), (ages < 0.5).mean(), lam_age, d1, d2], hist


def theory():
    n0 = np.array([100.0, 100.0])
    n4, n8 = expm(4 * M) @ n0, expm(8 * M) @ n0
    one = np.ones(2)
    p = n8[0] / n8.sum()
    lam = np.log(n8.sum() / n4.sum()) / 4
    v = expm(4 * M.T) @ one
    anc = n4[0] * v[0] / n8.sum()
    fwd = (1 + np.exp(-4.0)) / 2
    lam_a = LAM_AGE

    def dens(a):
        return 2 * lam_a * np.exp(-lam_a * a) * (1 + 2 * a) * np.exp(-2 * a)

    assert abs(quad(dens, 0, np.inf)[0] - 1) < 1e-8
    mean_age = quad(lambda a: a * dens(a), 0, np.inf)[0]
    young = quad(dens, 0, 0.5)[0]
    disc = []
    for h in (0.1, 0.05):
        A = np.eye(2) + h * M
        x4 = np.linalg.matrix_power(A, int(round(4 / h))) @ n0
        x8 = np.linalg.matrix_power(A, int(round(8 / h))) @ n0
        disc.append(np.log(x8.sum() / x4.sum()) / 4)
    return [p, lam, anc, fwd, mean_age, young, lam_a, *disc], dens


def figure(hist, dens, sim_p, sim_anc):
    kap = np.logspace(-1.3, 1, 200)
    # F(p)=k(1-p)-kp+p(1-p)=0 の (0,1) の根
    p = ((1 - 2 * kap) + np.sqrt((1 - 2 * kap) ** 2 + 4 * kap)) / 2
    r = (kap + p - 1) / kap  # h2/h1
    a = p / (p + (1 - p) * r)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].semilogx(kap, a, "-.", label=r"$a^\ast_1$ (ancestors)")
    ax[0].semilogx(kap, p, "-", label=r"$p^\ast$ (population)")
    ax[0].semilogx(kap, 0.5 * np.ones_like(kap), "--", label=r"$\pi_1$ (one lineage)")
    ax[0].plot([1, 1], [sim_anc, sim_p], "ko", ms=4)
    ax[0].set_xlabel(r"switching rate $\kappa$")
    ax[0].set_ylabel("fraction of type 1")
    ax[0].legend(fontsize=8)
    edges = np.linspace(0, 3, 31)
    ax[1].bar(edges[:-1], hist / 0.1, width=0.1, align="edge", color="0.8", label="simulation")
    x = np.linspace(0, 3, 300)
    ax[1].plot(x, dens(x), "-", label=r"$2\lambda e^{-\lambda a}S(a)$")
    ax[1].plot(x, 4 * x * np.exp(-2 * x), "--", label=r"$f(a)$")
    ax[1].set_xlabel("age $a$")
    ax[1].set_ylabel("density")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_sim.pdf", metadata={"CreationDate": None})


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__, "python", sys.version.split()[0])
    seqs = [c for s in np.random.SeedSequence(SEED).spawn(3) for c in s.spawn(10)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(replicate, seqs))
    vals = np.array([r[0] for r in res])
    hist = np.mean([r[1] for r in res], axis=0)
    th, dens = theory()
    names = ["p", "lam", "anc", "fwd", "mean_age", "young", "lam_age", "lam_h0.1", "lam_h0.05"]
    z = norm.ppf(1 - 0.005 / 9 / 2)
    ok = True
    est = vals.mean(axis=0)
    se = vals.std(axis=0, ddof=1) / np.sqrt(len(vals))
    for name, e, s, t in zip(names, est, se, th):
        good = abs(e - t) <= z * s and s <= 0.02 * abs(t)
        ok &= bool(good)
        print(f"{name:10s} theory={t:.5f} sim={e:.5f} se={s:.5f} dev/se={(e - t) / s:+.2f} {'OK' if good else 'NG'}")
    gap = abs(est[0] - 0.5) / se[0]
    print(f"z={z:.3f}  |p_sim-0.5|/se={gap:.1f}")
    ok &= gap > 10
    figure(hist, dens, est[0], est[2])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
