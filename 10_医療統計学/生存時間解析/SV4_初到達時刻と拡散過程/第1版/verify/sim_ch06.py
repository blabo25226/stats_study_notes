"""SV4 第6章の乱数実験。実行: python sim_ch06.py  （不合格があれば非0で終了）

以下は実行の前に書いて固定した設定と合否基準であり、結果を見た後で変えない。

実験(a) 二次のハザード: dX=(0.5 - X)dt + dW, k(x)=x^2 (kappa=2), X0 ~ N(1.5, 0.25).
  理論値: モーメント方程式 m'=b0+b1 m-kappa*g*m, g'=2 b1 g+sigma^2-kappa g^2, lambda=kappa(m^2+g)/2,
          S(t)=exp(-int lambda)  （4次ルンゲ・クッタ, 刻み 1e-4）。
  推定: X の遷移は厳密、int k は台形則（刻み 0.02）。S=E[e^{-A}], lambda=E[k e^{-A}]/E[e^{-A}]。
        反復数 200000、シード 20270101, 20270102, 20270103。MCSE は標本標準偏差（比はデルタ法）。
  比較する数: 時刻 {0.5,1,2,4} x {S, lambda} x シード3 = 24。
  合格 (A1): 24 個すべてで |推定 - 理論| <= 3 MCSE。
  合格 (A2): 同じ道で刻み 0.04 の台形則も計算し、24 個すべてで |推定(0.02) - 推定(0.04)| <= 0.3 MCSE。
  失敗の条件: (A1) か (A2) の1個でも破れたら不合格としてそのまま記録する。

（実行後の記録）最初の実行では、t=0.5 の粗い刻みの積分が 0.48 で止まるプログラムの誤りがあり、(A2) が誤って
破れた。上の設定・基準・シードは変えずに、この誤りだけを直して実行し直した。

実験(b) 間引き法: dX=-X dt+dW, X0=1.5, k(x)=2x^2/(1+x^2) <= 2, t=1.5.
  理論値: 後退方程式 u_t=-x u_x+u_xx/2-k u, u(0,x)=1 の差分解（クランク・ニコルソン, [-8,8],
          刻み dx=0.01, dt=0.001。刻みを半分にした値との差が 2e-5 未満であることを確かめる）。
  推定: 率 2 のポアソン過程の点で OU の遷移を厳密に引き、確率 k/2 で消滅。反復数 1000000、
        シード 20270111, 20270112, 20270113。
  合格 (B1): 3個すべてで |推定 - 理論| <= 3 MCSE。
  負の対照 (B2): int k を左端の値だけで近似する（刻み 0.5 と 0.1, 同じシード, 反復数 1000000）。
        6個すべてで |推定 - 理論| > 3 MCSE となること（ならなければ、対照として失敗と記録する）。

（(B1) が不合格になった後の再実行。品質基準 §7.4(2)。実行の前に決めて書いた）
  新しいシード 20270301、反復数 4000000（4倍）の間引き法を1回だけ実行し、合否にかかわらず記録する。
  合否基準は (B1) と同じ |推定 - 理論| <= 3 MCSE。最初の (B1) の不合格の記録は変えない。
  `python sim_ch06.py rerun` はこの再実行だけを行い、結果を json の "rerun" に足す。
  下の事後診断（10シード）はこの再実行より前に、結果を見た後で足したもので、§7.4(2) の手順ではない。
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy.linalg import solve_banded

HERE = pathlib.Path(__file__).resolve().parent


def moment_theory(times, b0=0.5, b1=-1.0, sig=1.0, kap=2.0, m=1.5, g=0.25, h=1e-4):
    def f(y):
        m, g, L = y
        return np.array([b0 + b1 * m - kap * g * m, 2 * b1 * g + sig**2 - kap * g**2,
                         kap * (m * m + g) / 2])
    y = np.array([m, g, 0.0])
    out, t = {}, 0.0
    n_done = 0
    for tt in times:
        n = int(round(tt / h))
        for _ in range(n - n_done):
            k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        n_done = n
        out[tt] = (float(np.exp(-y[2])), float(kap * (y[0]**2 + y[1]) / 2))
    return out


def estimate(w, kx):
    """S と lambda の推定値と MCSE"""
    n = w.size
    S = w.mean()
    seS = w.std(ddof=1) / np.sqrt(n)
    lam = (kx * w).mean() / S
    infl = (kx * w - lam * w) / S
    return (S, seS), (lam, infl.std(ddof=1) / np.sqrt(n))


def exp_a():
    times = [0.5, 1.0, 2.0, 4.0]
    th = moment_theory(times)
    b0, th_ = 0.5, 1.0
    d = 0.02
    decay = np.exp(-th_ * d)
    mean_add = b0 / th_ * (1 - decay)
    sd = np.sqrt((1 - decay**2) / (2 * th_))
    N = 200_000
    rows = []
    for seed in (20270101, 20270102, 20270103):
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        x = 1.5 + 0.5 * rng.standard_normal(N)
        kx = x * x
        k_prev_c = kx.copy()
        Af = np.zeros(N)
        Ac = np.zeros(N)
        nsteps = int(round(times[-1] / d))
        for j in range(1, nsteps + 1):
            x = x * decay + mean_add + sd * rng.standard_normal(N)
            kn = x * x
            Af += d / 2 * (kx + kn)
            kx = kn
            if j % 2 == 0:
                Ac += d * (k_prev_c + kn)  # 刻み 2d の台形則
                k_prev_c = kn
            for tt in times:
                if j == int(round(tt / d)):
                    fine = estimate(np.exp(-Af), kx)
                    # 刻み 0.04 が t を割り切らないとき（t=0.5）は、最後の区間だけ幅 d の台形を足す
                    Ac_t = Ac if j % 2 == 0 else Ac + d / 2 * (k_prev_c + kx)
                    coarse = estimate(np.exp(-Ac_t), kx)
                    for name, i in (("S", 0), ("lambda", 1)):
                        val, se = fine[i]
                        rows.append(dict(seed=seed, t=tt, q=name, theory=th[tt][i], est=val, se=se,
                                         z=(val - th[tt][i]) / se, stepdiff=(val - coarse[i][0]) / se))
    return rows


def fd_solve(dx=0.01, dt=0.001, T=1.5, X=8.0):
    n = int(round(2 * X / dx)) + 1
    x = np.linspace(-X, X, n)
    k = 2 * x**2 / (1 + x**2)
    lo = 0.5 / dx**2 + x / (2 * dx)   # -x u_x の中心差分
    di = -1.0 / dx**2 - k
    up = 0.5 / dx**2 - x / (2 * dx)
    # 端は反射（u_x=0）
    up[0] += lo[0]
    lo[-1] += up[-1]
    ab = np.zeros((3, n))
    ab[0, 1:] = -dt / 2 * up[:-1]
    ab[1, :] = 1 - dt / 2 * di
    ab[2, :-1] = -dt / 2 * lo[1:]
    u = np.ones(n)
    for _ in range(int(round(T / dt))):
        r = (1 + dt / 2 * di) * u
        r[1:] += dt / 2 * lo[1:] * u[:-1]
        r[:-1] += dt / 2 * up[:-1] * u[1:]
        u = solve_banded((1, 1), ab, r)
    return float(np.interp(1.5, x, u))


def ou_step(x, d, rng):
    dec = np.exp(-d)
    return x * dec + np.sqrt((1 - dec * dec) / 2) * rng.standard_normal(x.size)


def thinning(seed, N=1_000_000, T=1.5, K=2.0):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    x = np.full(N, 1.5)
    t = np.zeros(N)
    survived = 0
    while x.size:
        gap = rng.exponential(1 / K, size=x.size)
        t = t + gap
        inside = t <= T
        survived += int((~inside).sum())
        x, t, gap = x[inside], t[inside], gap[inside]
        if not x.size:
            break
        x = ou_step(x, gap, rng)
        k = 2 * x * x / (1 + x * x)
        alive = rng.random(x.size) * K >= k
        x, t = x[alive], t[alive]
    p = survived / N
    return p, np.sqrt(p * (1 - p) / N)


def left_point(seed, d, N=1_000_000, T=1.5):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    x = np.full(N, 1.5)
    A = np.zeros(N)
    n = int(round(T / d))
    for j in range(n):
        A += d * 2 * x * x / (1 + x * x)
        if j < n - 1:
            x = ou_step(x, d, rng)
    w = np.exp(-A)
    return float(w.mean()), float(w.std(ddof=1) / np.sqrt(N))


def rerun():
    """(B1) 不合格後の再実行（§7.4(2)）。シードと反復数は実行前に固定。"""
    u = fd_solve(dx=0.005, dt=0.0005)
    p, se = thinning(20270301, N=4_000_000)
    z = (p - u) / se
    print("(B1 rerun) seed 20270301 est=%.6f se=%.6f theory=%.6f z=%.3f pass=%s" % (p, se, u, z, abs(z) <= 3))
    return dict(seed=20270301, N=4_000_000, est=p, se=se, z=z, passed=bool(abs(z) <= 3))


def main():
    t0 = time.time()
    ra = exp_a()
    A1 = all(abs(r["z"]) <= 3 for r in ra)
    A2 = all(abs(r["stepdiff"]) <= 0.3 for r in ra)
    print("(a) comparisons", len(ra), "max|z|=%.3f" % max(abs(r["z"]) for r in ra),
          "max|stepdiff/se|=%.3f" % max(abs(r["stepdiff"]) for r in ra), "A1", A1, "A2", A2,
          "max se=%.5f" % max(r["se"] for r in ra))
    for r in ra:
        if r["seed"] == 20270101:
            print("  t=%.1f %s theory=%.5f est=%.5f se=%.5f" % (r["t"], r["q"], r["theory"], r["est"], r["se"]))
    u1 = fd_solve()
    u2 = fd_solve(dx=0.005, dt=0.0005)
    print("(b) FD", u1, u2, "diff", u1 - u2)
    grid_ok = abs(u1 - u2) < 2e-5
    thin, neg = [], []
    for seed in (20270111, 20270112, 20270113):
        p, se = thinning(seed)
        thin.append(dict(seed=seed, est=p, se=se, z=(p - u2) / se))
        print("  thin", seed, "%.5f %.5f z=%.2f" % (p, se, (p - u2) / se))
        for d in (0.5, 0.1):
            p, se = left_point(seed, d)
            neg.append(dict(seed=seed, d=d, est=p, se=se, z=(p - u2) / se))
            print("  left d=%.1f %.5f %.5f z=%.1f" % (d, p, se, (p - u2) / se))
    B1 = all(abs(r["z"]) <= 3 for r in thin)
    B2 = all(abs(r["z"]) > 3 for r in neg)
    print("B1", B1, "B2", B2, "grid_ok", grid_ok, "time %.1fs" % (time.time() - t0))
    again = rerun()
    # 事後の診断（合否には含めない。(B1) の結果を見た後に足した。§7.4(2) の手順ではない）: 別のシード 10 個
    extra = [thinning(seed) for seed in range(20270201, 20270211)]
    ze = [(p - u2) / se for p, se in extra]
    pooled = float(np.mean([p for p, _ in extra]))
    pooled_se = float(np.sqrt(sum(se**2 for _, se in extra)) / len(extra))
    print("post-hoc z", [round(float(v), 2) for v in ze], "pooled %.5f %.5f z=%.2f" % (pooled, pooled_se, (pooled - u2) / pooled_se))
    (HERE / "sim_ch06_results.json").write_text(json.dumps(
        dict(rerun=again, posthoc=dict(z=[float(v) for v in ze], pooled=pooled, se=pooled_se), a=ra, A1=A1, A2=A2, fd=[u1, u2], thin=thin, neg=neg, B1=B1, B2=B2), indent=1),
        encoding="utf-8")
    sys.exit(0 if (A1 and A2 and B1 and B2 and grid_ok) else 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["rerun"]:
        path = HERE / "sim_ch06_results.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["rerun"] = rerun()
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    else:
        main()
