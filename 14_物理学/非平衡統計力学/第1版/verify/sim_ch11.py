"""第11章の数値実験：指数型の記憶をもつ粒を3変数の方程式で数値積分する。

方程式（U = m w0^2 x^2/2）
    dx = (p/m) dt,  dp = (-m w0^2 x + z) dt,
    dz = (-z/tau - gam p/(tau m)) dt + sqrt(theta * 2 gam kT) / tau dW
単位は m = w0 = kT = 1。gam = 0.5, tau = 2。

実行の前に固定した条件（結果を見た後で変えない）
  刻み dt = 0.05 と 0.025。種 11101, 11102, 11103（独立な3個）。1種あたり 20000 本の道。
  すべての道を x = p = z = 0 から出し、t = 80 まで捨てる。t = 80 から 120 の間を測る。
  平均 2 乗は、各道の時間平均（時間 1 おき）を 1 個の値とみて、道の間の標準誤差 SE を出す。
  相関 C(t) = E[v(s+t) v(s)] は、s = 80, 85, ..., 110 の平均を各道で作り、道の間で SE を出す。
  時間差 t = 0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10。

合格の基準（どれか1つでも外れれば不合格）
  (i)   theta = 1、各種・両方の刻みで |<p^2>/m - kT| <= 4 SE かつ |m w0^2 <x^2> - kT| <= 4 SE。
  (ii)  theta = 1、各種・両方の刻みで、すべての時間差で |C_sim - C_exact| <= 4 SE。
        C_exact は 3x3 の行列の指数関数と定常の共分散から計算する。
  (iii) 負の対照 theta = 1.5（dt = 0.05）、各種で |<p^2>/m - 1.5 kT| <= 4 SE かつ
        |<p^2>/m - kT| >= 10 SE（x^2 も同じ）。
  (iv)  刻みを半分にしたとき、3種をまとめた平均の差が、両者の SE を合わせた値の 4 倍以内
        （p^2, x^2, すべての時間差の C）。
        注意（実行後に追記。計算と判定は変えていない）：(iv) の SE は2つの刻みを独立な標本とみた式で、
        実際は同じ種で始まり乱数列の一部を共有する。共分散を無視した目安で、正しい標準誤差ではない。

失敗の条件（起こりうる失敗）：緩和が足りず初めの状態が残る（捨てる時間が短い）、
刻みが粗く平均 2 乗がずれる、道の本数が少なく SE が大きくて対照を見分けられない。
"""
import json
import pathlib
import sys

import numpy as np

M_, W0, KT, GAM, TAU = 1.0, 1.0, 1.0, 0.5, 2.0
SEEDS = [11101, 11102, 11103]
N_PATH = 20000
T_BURN, T_END = 80.0, 120.0
LAGS = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
ORIGINS = [80, 85, 90, 95, 100, 105, 110]


def drift_matrix(tau=TAU, gam=GAM, w0=W0, m=M_):
    return np.array([[0, 1 / m, 0], [-m * w0**2, 0, 1], [0, -gam / (tau * m), -1 / tau]])


def expm_eig(a, t):
    w, v = np.linalg.eig(a)
    return (v @ np.diag(np.exp(w * t)) @ np.linalg.inv(v)).real


def lyapunov(a, q):
    n = len(a)
    op = np.kron(a, np.eye(n)) + np.kron(np.eye(n), a)
    return np.linalg.solve(op, -q.reshape(-1)).reshape(n, n)


def exact_corr(lags, theta=1.0, tau=TAU):
    a = drift_matrix(tau)
    q = np.zeros((3, 3))
    q[2, 2] = theta * 2 * GAM * KT / tau**2
    s = lyapunov(a, q)
    return np.array([(expm_eig(a, t) @ s)[1, 1] / M_**2 for t in lags]), s


def simulate(seed, dt, theta=1.0):
    rng = np.random.default_rng(seed)
    x = np.zeros(N_PATH)
    p = np.zeros(N_PATH)
    z = np.zeros(N_PATH)
    var_z = theta * KT * GAM / TAU
    decay = np.exp(-dt / (2 * TAU))
    amp = np.sqrt(var_z * (1 - decay**2))
    n_end = int(round(T_END / dt))
    sample = int(round(1.0 / dt))
    n_burn = int(round(T_BURN / dt))
    need = {int(round((s + t) / dt)) for s in ORIGINS for t in LAGS} | {int(round(s / dt)) for s in ORIGINS}
    saved = {}
    p2 = np.zeros(N_PATH)
    x2 = np.zeros(N_PATH)
    count = 0
    for n in range(1, n_end + 1):
        z = decay * z + amp * rng.standard_normal(N_PATH)
        p += 0.5 * dt * (-M_ * W0**2 * x + z)
        x += dt * p / M_
        z -= dt * GAM * p / (TAU * M_)
        p += 0.5 * dt * (-M_ * W0**2 * x + z)
        z = decay * z + amp * rng.standard_normal(N_PATH)
        if n > n_burn and n % sample == 0:
            p2 += p**2
            x2 += x**2
            count += 1
        if n in need:
            saved[n] = p.copy() / M_
    p2 /= count * M_
    x2 *= M_ * W0**2 / count
    corr = []
    for t in LAGS:
        corr.append(np.mean([saved[int(round((s + t) / dt))] * saved[int(round(s / dt))] for s in ORIGINS], axis=0))
    stat = lambda v: (float(v.mean()), float(v.std(ddof=1) / np.sqrt(N_PATH)))
    return {"p2": stat(p2), "x2": stat(x2), "C": [stat(c) for c in corr]}


def main():
    exact, _ = exact_corr(LAGS)
    out = {"lags": LAGS, "C_exact": exact.tolist(), "runs": []}
    fails = []
    max_z = {"i": 0.0, "ii": 0.0, "iii": 0.0, "iv": 0.0}
    pooled = {}
    for dt in (0.05, 0.025):
        for seed in SEEDS:
            r = simulate(seed, dt)
            out["runs"].append({"dt": dt, "seed": seed, "theta": 1.0, **r})
            for key in ("p2", "x2"):
                zz = abs(r[key][0] - KT) / r[key][1]
                max_z["i"] = max(max_z["i"], zz)
                if zz > 4:
                    fails.append(f"(i) dt={dt} seed={seed} {key} z={zz:.2f}")
            for t, (c, se), ce in zip(LAGS, r["C"], exact):
                zz = abs(c - ce) / se
                max_z["ii"] = max(max_z["ii"], zz)
                if zz > 4:
                    fails.append(f"(ii) dt={dt} seed={seed} t={t} z={zz:.2f}")
            pooled.setdefault(dt, []).append(r)
    ratios = []
    for seed in SEEDS:
        r = simulate(seed, 0.05, theta=1.5)
        out["runs"].append({"dt": 0.05, "seed": seed, "theta": 1.5, **r})
        for key in ("p2", "x2"):
            za = abs(r[key][0] - 1.5 * KT) / r[key][1]
            zb = abs(r[key][0] - KT) / r[key][1]
            max_z["iii"] = max(max_z["iii"], za)
            ratios.append(zb)
            if za > 4 or zb < 10:
                fails.append(f"(iii) seed={seed} {key} z_theta={za:.2f} z_kT={zb:.2f}")

    def pool(rs, get):
        vals = [get(r) for r in rs]
        return np.mean([v[0] for v in vals]), np.sqrt(sum(v[1] ** 2 for v in vals)) / len(vals)

    getters = {"p2": lambda r: r["p2"], "x2": lambda r: r["x2"]}
    for i, t in enumerate(LAGS):
        getters[f"C{t}"] = lambda r, i=i: r["C"][i]
    for name, get in getters.items():
        a, sa = pool(pooled[0.05], get)
        b, sb = pool(pooled[0.025], get)
        zz = abs(a - b) / np.hypot(sa, sb)
        max_z["iv"] = max(max_z["iv"], zz)
        if zz > 4:
            fails.append(f"(iv) {name} z={zz:.2f}")
    out["max_z"] = max_z
    out["min_z_from_kT_theta15"] = min(ratios)
    out["fails"] = fails
    path = pathlib.Path(__file__).resolve().parent / "sim_ch11_result.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for dt in (0.05, 0.025):
        print("dt", dt, "p2", pool(pooled[dt], getters["p2"]), "x2", pool(pooled[dt], getters["x2"]))
    th = [r for r in out["runs"] if r["theta"] == 1.5]
    print("theta1.5 p2", pool(th, getters["p2"]), "x2", pool(th, getters["x2"]))
    print("max_z", max_z, "min_z_from_kT", min(ratios))
    for t, ce, c in zip(LAGS, exact, [pool(pooled[0.05], getters[f"C{t}"]) for t in LAGS]):
        print(f"t={t} exact={ce:.4f} sim={c[0]:.4f} se={c[1]:.4f}")
    print("FAIL" if fails else "PASS", fails[:10])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
