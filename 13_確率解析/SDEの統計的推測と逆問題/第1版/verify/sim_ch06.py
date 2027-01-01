"""第6章の数値実験（E3〜E7）と図。

目的: 積分観測と観測雑音の定理を、厳密な分布からの乱数で照合する。離散化の誤差はない。
シード: SeedSequence(20261230)（実行前に固定）。条件ごとに spawn で独立な流れを作る。
合否の基準（実行前に固定）:
 E3  BM、sigma=1.3、Delta=0.1、T=6000（増分 n=60000、1本）、delta/Delta=1, 0.5, 0.2。
     分散比 |差|<=0.01、rho1 |差|<=0.015（設計の失敗条件）。
     併せて rho2 の |値|<=3.34/sqrt(n)、長期分散比 |差|<=3.34 SE を確かめる
     （全12比較、両側 0.005/12 の点は約 3.53。3.34 はそれより厳しい）。
 E4  定常OU、theta=sigma=1、Delta=0.05, 0.2、T=4000、反復100。
     phi の平均の |差|<=0.005（設計の失敗条件）かつ <=3.3 SE + 2e-4（有限標本の偏り O(1/n) の幅）。
     操作変数型 theta の平均の相対誤差 <=2%。
 E5  BM+雑音、sigma=1、omega=0.05、T=1、増分 n=1e2,1e3,1e4,1e5、反復 4000,2000,400,200。
     実現分散の平均の相対誤差 <=2%、lag1 自己相関の |差|<=0.01。
 E6  定常OU、theta=0.8、sigma=1.1、Delta=0.3、n=40。カルマンの対数尤度と
     自己共分散から作る多変量正規の対数尤度の差 <=1e-8。omega=0.5 でも同じ基準。
 E7  （E3〜E6の実行後に追加。基準はE7の実行前に固定）CIR、kappa=1、mu=4、nu=1、x0=4、T=1、delta=Delta。
     非心カイ二乗の厳密な遷移で、1区間を40等分した点を作り、区間平均は台形則（BMなら係数の誤差は 1/(3*40^2)）。
     n=100, 1000、反復200。n=1000 の nu^2 推定値の平均の |差|<=0.02、点の値とみなした値との比 2/3 の |差|<=1e-12、
     平方平均二乗誤差が n=100 の半分未満（理論上の次数は 1/sqrt(10)）。
 仮定を外した設定（実行前に固定）:
  (A) delta=2*Delta（窓が重なる。delta<=Delta を外す）: rho2 が理論値 > 0 から 3.34 SE 以内。
  (B) 雑音が全時点で同じ値（無相関だけを外す）: 実現分散の平均が sigma^2 T から 3.3 SE 以内（発散しない）。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.signal import lfilter

SEED = 20261230
HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    if not cond:
        print("FAIL", name)


def bm_window_increments(rng, sigma, dt, delta, n):
    """D_i (i=1..n) を厳密に作る。1区間を gap (dt-delta) と窓 delta に分ける。"""
    m = n + 1
    gap = rng.normal(0, np.sqrt(dt - delta), m) if delta < dt else np.zeros(m)
    z1, z2 = rng.standard_normal((2, m))
    dw = np.sqrt(delta) * z1                                  # 窓の中の増分
    avg = np.sqrt(delta) * (z1 / 2 + z2 / np.sqrt(12))        # 窓平均 - 窓の始点の値
    start = np.cumsum(gap) + np.concatenate([[0], np.cumsum(dw)[:-1]])
    return sigma * np.diff(start + avg)


def e3(rng):
    sigma, dt, n = 1.3, 0.1, 60000
    rows = []
    for r in (1.0, 0.5, 0.2):
        d = bm_window_increments(rng, sigma, dt, r * dt, n)
        s0 = sigma**2 * dt
        g0 = np.mean(d * d)
        g1 = np.mean(d[1:] * d[:-1])
        g2 = np.mean(d[2:] * d[:-2])
        ratio, rho1, rho2 = g0 / s0, g1 / g0, g2 / g0
        longr = (g0 + 2 * g1) / s0
        t_ratio, t_rho = 1 - r / 3, r / (6 - 2 * r)
        se_ratio = t_ratio * np.sqrt(2 * (1 + 2 * t_rho**2) / n)
        se_rho = np.sqrt((1 - 3 * t_rho**2 + 4 * t_rho**4) / n)  # MA(1) のバートレットの式
        q = d[:-1] ** 2 + 2 * d[:-1] * d[1:]
        qc = q - q.mean()
        v = np.mean(qc * qc) + 2 * sum(np.mean(qc[k:] * qc[:-k]) for k in (1, 2))
        se_long = np.sqrt(v / len(q)) / s0
        check("E3 ratio", abs(ratio - t_ratio) <= 0.01)
        check("E3 rho1", abs(rho1 - t_rho) <= 0.015)
        check("E3 rho2", abs(rho2) <= 3.34 / np.sqrt(n))
        check("E3 long", abs(longr - 1) <= 3.34 * se_long)
        rows.append((r, t_ratio, ratio, se_ratio, t_rho, rho1, se_rho, rho2, longr, se_long))
    print("E3  r, ratio(th, est, se), rho1(th, est, se), rho2, long, se")
    for row in rows:
        print("   " + " ".join(f"{v:.4f}" for v in row))
    return rows


def q_step(theta, sigma, dt):
    phi = np.exp(-theta * dt)
    qxx = sigma**2 * (1 - phi**2) / (2 * theta)
    qxj = sigma**2 * (1 - phi) ** 2 / (2 * theta**2)
    qjj = sigma**2 / theta**2 * (dt - 2 * (1 - phi) / theta + (1 - phi**2) / (2 * theta))
    return phi, (1 - phi) / theta, np.array([[qxx, qxj], [qxj, qjj]])


def ou_averages(rng, theta, sigma, dt, m, reps):
    """定常OUの区間平均 Y_1..Y_m を厳密に作る。"""
    phi, h, q = q_step(theta, sigma, dt)
    noise = rng.standard_normal((reps, m, 2)) @ np.linalg.cholesky(q).T
    x0 = rng.normal(0, sigma / np.sqrt(2 * theta), (reps, 1))
    x, _ = lfilter([1.0], [1.0, -phi], noise[:, :, 0], axis=1, zi=phi * x0)
    prev = np.concatenate([x0, x[:, :-1]], axis=1)
    return (h * prev + noise[:, :, 1]) / dt


def theory_ou(theta, sigma, dt):
    x = theta * dt
    v = sigma**2 / (2 * theta)
    g0 = v * 2 * (x + np.expm1(-x)) / x**2
    g1 = v * np.expm1(-x) ** 2 / x**2
    return g0, g1


def e4(rng, dt, reps=100):
    theta = sigma = 1.0
    n = int(round(4000 / dt))
    y = ou_averages(rng, theta, sigma, dt, n + 2, reps)
    a = y[:, :-2]
    s0 = np.sum(a * a, 1)
    s1 = np.sum(a * y[:, 1:-1], 1)
    s2 = np.sum(a * y[:, 2:], 1)
    phi1 = s1 / s0
    res = np.sum((y[:, 1:-1] - phi1[:, None] * a) ** 2, 1) / n
    th_fit = -np.log(phi1) / dt
    s_fit = 2 * th_fit * res / (1 - phi1**2)
    th_iv = -np.log(s2 / s1) / dt
    g0, g1 = theory_ou(theta, sigma, dt)
    t_phi = g1 / g0
    t_th = -np.log(t_phi) / dt
    t_s = 2 * t_th * g0

    def ms(z):
        return z.mean(), z.std(ddof=1) / np.sqrt(reps)

    out = {"dt": dt, "t_phi": t_phi, "phi": ms(phi1), "phi_first": phi1[0],
           "t_th": t_th, "th": ms(th_fit), "t_s": t_s, "s": ms(s_fit), "iv": ms(th_iv),
           "phi_true": np.exp(-dt)}
    m, se = out["phi"]
    check("E4 phi design", abs(m - t_phi) <= 0.005)
    check("E4 phi se", abs(m - t_phi) <= 3.3 * se + 2e-4)
    check("E4 iv", abs(out["iv"][0] - theta) / theta <= 0.02)
    print(f"E4 dt={dt}: phi th {t_phi:.4f} est {m:.4f} se {se:.5f} first {phi1[0]:.4f} | "
          f"theta th {t_th:.4f} est {out['th'][0]:.4f} se {out['th'][1]:.4f} | "
          f"s th {t_s:.4f} est {out['s'][0]:.4f} se {out['s'][1]:.4f} | "
          f"iv {out['iv'][0]:.4f} se {out['iv'][1]:.4f}")
    return out


def e5(rng):
    sigma, omega = 1.0, 0.05
    rows = []
    for n, reps in ((100, 4000), (1000, 2000), (10000, 400), (100000, 200)):
        rv, c1 = [], []
        done = 0
        while done < reps:
            r = min(reps - done, max(1, 2_000_000 // n))
            x = sigma * rng.normal(0, np.sqrt(1 / n), (r, n))
            eps = rng.normal(0, omega, (r, n + 1))
            d = x + np.diff(eps, axis=1)
            rv.append(np.sum(d * d, 1))
            c1.append(np.sum(d[:, 1:] * d[:, :-1], 1) / (n - 1))
            done += r
        rv, c1 = np.concatenate(rv), np.concatenate(c1)
        t_rv = sigma**2 + 2 * n * omega**2
        t_rho = -omega**2 / (sigma**2 / n + 2 * omega**2)
        rho = c1.mean() / (rv.mean() / n)
        se = rv.std(ddof=1) / np.sqrt(reps)
        check("E5 rv", abs(rv.mean() / t_rv - 1) <= 0.02)
        check("E5 rho", abs(rho - t_rho) <= 0.01)
        rows.append((n, reps, t_rv, rv.mean(), se, t_rho, rho))
    print("E5  n reps theory mean se rho_th rho")
    for row in rows:
        print("   " + " ".join(f"{v:.4f}" for v in row))
    return rows


def kalman_loglik(y, theta, sigma, dt, omega=0.0):
    phi, h, q = q_step(theta, sigma, dt)
    m, p, ll = 0.0, sigma**2 / (2 * theta), 0.0
    for obs in y:
        mean = h * m / dt
        s = (h * h * p + q[1, 1]) / dt**2 + omega**2
        k = (phi * p * h + q[0, 1]) / (dt * s)
        ll += -0.5 * (np.log(2 * np.pi * s) + (obs - mean) ** 2 / s)
        m, p = phi * m + k * (obs - mean), phi**2 * p + q[0, 0] - k * k * s
    return ll


def dense_loglik(y, theta, sigma, dt, omega=0.0):
    n = len(y)
    g0, g1 = theory_ou(theta, sigma, dt)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    c = np.where(lag == 0, g0 + omega**2, g1 * np.exp(-theta * dt * np.maximum(lag - 1, 0)))
    _, logdet = np.linalg.slogdet(c)
    return -0.5 * (n * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(c, y))


def e6(rng):
    theta, sigma, dt, n = 0.8, 1.1, 0.3, 40
    y = ou_averages(rng, theta, sigma, dt, n, 1)[0]
    out = []
    for omega in (0.0, 0.5):
        z = y + omega * rng.standard_normal(n)
        a, b = kalman_loglik(z, theta, sigma, dt, omega), dense_loglik(z, theta, sigma, dt, omega)
        check("E6", abs(a - b) <= 1e-8)
        out.append((omega, a, b, abs(a - b)))
        print(f"E6 omega={omega}: kalman {a:.8f} dense {b:.8f} diff {abs(a-b):.1e}")
    return out


def outside(rng):
    sigma, dt, n = 1.3, 0.1, 60000
    # (A) 窓が重なる: delta=2dt。刻み dt の区間ごとの (増分, 区間平均のずれ) を厳密に作り、隣り合う2区間の平均を取る
    m = n + 2
    z1, z2 = rng.standard_normal((2, m))
    dw = np.sqrt(dt) * z1
    start = np.concatenate([[0], np.cumsum(dw)[:-1]])
    one = start + np.sqrt(dt) * (z1 / 2 + z2 / np.sqrt(12))
    y = sigma * (one[1:] + one[:-1]) / 2
    d = np.diff(y)
    u = np.linspace(-6 * dt, 6 * dt, 1200001)

    def psi(a):  # 窓 [a-2dt, a] の重み
        return np.clip((a - u) / (2 * dt), 0, 1)

    h0, h2 = psi(dt) - psi(0), psi(3 * dt) - psi(2 * dt)
    t_rho2 = np.sum(h0 * h2) / np.sum(h0 * h0)
    g0, g2 = np.mean(d * d), np.mean(d[2:] * d[:-2])
    se = 1.5 / np.sqrt(len(d))
    check("A rho2", t_rho2 > 0 and abs(g2 / g0 - t_rho2) <= 3.34 * se)
    print(f"A  delta=2dt: rho2 th {t_rho2:.4f} est {g2/g0:.4f} (SE<= {se:.4f})")
    # (B) 全時点で同じ雑音
    res = []
    for nn in (100, 10000):
        x = rng.normal(0, np.sqrt(1 / nn), (400, nn))
        eps = np.repeat(rng.normal(0, 0.05, (400, 1)), nn + 1, axis=1)
        rv = np.sum((x + np.diff(eps, axis=1)) ** 2, 1)
        se = rv.std(ddof=1) / 20
        check("B", abs(rv.mean() - 1) <= 3.3 * se)
        res.append((nn, rv.mean(), se))
        print(f"B  n={nn}: RV mean {rv.mean():.4f} se {se:.4f}")
    return (t_rho2, g2 / g0), res


def e7(rng, reps=200, sub=40):
    kappa, mu, nu, x0, t = 1.0, 4.0, 1.0, 4.0, 1.0
    out = []
    for n in (100, 1000):
        h = t / n / sub
        c = nu**2 * (1 - np.exp(-kappa * h)) / (4 * kappa)
        df = 4 * kappa * mu / nu**2
        m = (n + 1) * sub
        x = np.empty((m + 1, reps))
        x[0] = x0
        for k in range(m):
            x[k + 1] = c * rng.noncentral_chisquare(df, x[k] * np.exp(-kappa * h) / c)
        blocks = 0.5 * (x[:-1] + x[1:])
        y = blocks.reshape(n + 1, sub, reps).mean(axis=1)
        d = np.diff(y, axis=0)
        est = 1.5 * np.sum(d * d, 0) / (t / n * np.sum(y[:-1], 0))
        rmse = np.sqrt(np.mean((est - nu**2) ** 2))
        out.append((n, est.mean(), est.std(ddof=1) / np.sqrt(reps), rmse))
        print(f"E7 n={n}: nu2 mean {est.mean():.4f} se {out[-1][2]:.4f} rmse {rmse:.4f}")
    check("E7 mean", abs(out[1][1] - nu**2) <= 0.02)
    check("E7 rmse", out[1][3] < 0.5 * out[0][3])
    return out


def jp_font():
    for name in ("Yu Gothic", "Meiryo", "MS Gothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False, "font.size": 9})


def fig_path(rng):
    """同じブラウン運動の道を、点の値の列と区間平均の列で見る。"""
    sigma, dt, m, sub = 1.0, 0.25, 24, 250
    inc = rng.normal(0, np.sqrt(dt / sub), m * sub) * sigma
    w = np.concatenate([[0], np.cumsum(inc)])
    t = np.linspace(0, m * dt, m * sub + 1)
    pts = w[::sub]
    avg = np.array([(w[i * sub:(i + 1) * sub].sum() + 0.5 * (w[(i + 1) * sub] - w[i * sub])) / sub for i in range(m)])
    sp, sa = np.sum(np.diff(pts) ** 2), np.sum(np.diff(avg) ** 2)
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(t, w, color="0.65", lw=0.6, label="道")
    ax[0].plot(np.arange(m + 1) * dt, pts, "o-", color="#1F4E79", ms=3, lw=1, label="点の値 $X_{i\\Delta}$")
    mid = (np.arange(m) + 0.5) * dt
    ax[0].plot(mid, avg, "s--", color="#A12A2A", ms=3, lw=1, label="区間平均 $Y_i$")
    ax[0].legend(frameon=False, ncol=3, fontsize=8)
    ax[0].set_ylabel("値")
    ax[1].plot(np.arange(1, m + 1) * dt, np.diff(pts), "o", color="#1F4E79", ms=3, label="点の増分")
    ax[1].plot(mid[:-1] + dt / 2, np.diff(avg), "s", color="#A12A2A", ms=3, label="平均の増分")
    ax[1].axhline(0, color="0.5", lw=0.5)
    ax[1].legend(frameon=False, ncol=2, fontsize=8)
    ax[1].set_xlabel("時刻")
    ax[1].set_ylabel("増分")
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_path.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"path: sum sq points {sp:.3f}, averages {sa:.3f}, T={m*dt}")
    return sp, sa


def fig_sim(r3, r4, r5):
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.5))
    r = np.linspace(0.001, 1, 200)
    ax[0].plot(r, 1 - r / 3, color="#1F4E79", label="分散比")
    ax[0].plot(r, r / (6 - 2 * r), "--", color="#A12A2A", label="$\\rho_1$")
    ax[0].errorbar([a[0] for a in r3], [a[2] for a in r3], [2 * a[3] for a in r3], fmt="o", ms=3, color="#1F4E79")
    ax[0].errorbar([a[0] for a in r3], [a[5] for a in r3], [2 * a[6] for a in r3], fmt="s", ms=3, color="#A12A2A")
    ax[0].set_xlabel("$\\delta/\\Delta$")
    ax[0].set_title("E3")
    ax[0].legend(frameon=False, fontsize=7)
    x = np.linspace(0.005, 0.25, 200)
    phi1 = np.expm1(-x) ** 2 / (2 * (x + np.expm1(-x)))
    th = -np.log(phi1) / x
    s = th * 2 * (x + np.expm1(-x)) / x**2
    ax[1].plot(x, th, color="#1F4E79", label="$\\theta$ の比")
    ax[1].plot(x, s, "--", color="#A12A2A", label="$\\sigma^2$ の比")
    ax[1].axhline(2 / 3, color="0.6", lw=0.6)
    for o in r4:
        ax[1].errorbar(o["dt"], o["th"][0], 2 * o["th"][1], fmt="o", ms=3, color="#1F4E79")
        ax[1].errorbar(o["dt"], o["s"][0], 2 * o["s"][1], fmt="s", ms=3, color="#A12A2A")
    ax[1].set_xlabel("$\\theta\\Delta$")
    ax[1].set_title("E4")
    ax[1].legend(frameon=False, fontsize=7)
    n = np.logspace(2, 5, 100)
    ax[2].loglog(n, 1 + 2 * n * 0.05**2, color="#1F4E79", label="理論値")
    ax[2].loglog([a[0] for a in r5], [a[3] for a in r5], "o", ms=4, color="#A12A2A", label="平均")
    ax[2].axhline(1, color="0.6", lw=0.6)
    ax[2].set_xlabel("$n$")
    ax[2].set_title("E5（実現分散）")
    ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_sim.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    print("numpy", np.__version__, "seed", SEED)
    jp_font()
    s = [np.random.default_rng(q) for q in np.random.SeedSequence(SEED).spawn(8)]
    fig_path(s[0])
    r3 = e3(s[1])
    r4 = [e4(s[2], 0.05), e4(s[3], 0.2)]
    r5 = e5(s[4])
    e6(s[5])
    outside(s[6])
    e7(s[7])
    fig_sim(r3, r4, r5)
    print("ALL OK" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
