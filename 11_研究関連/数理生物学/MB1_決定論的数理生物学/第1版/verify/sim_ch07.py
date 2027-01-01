"""MB1 第7章の数値実験。条件と合否の基準は、結果を見る前にここに書いて固定した。

対象: dx/dt = s + a x^2/(1+x^2) - x, a = 50/27（下の折り返し x1=1/3, s_on=4/27, f_xx=9/5）。

(1) 遅い掃引: s = eps*t, x(0)=0。跳んだ入力 = x が 1.0 を超える時刻の eps*t。
    4次のルンゲ・クッタ法、刻み h=0.01 と 0.005。eps = 1e-2, 1e-3, 1e-4, 1e-5。
    予測: s_jump - s_on = tau * c^(-1/3) * eps^(2/3), c = f_xx/2, tau = Ai の最初の零点。
    基準: (a) 2つの刻みの s_jump の差 <= 1e-5。(b) 比（数値/予測）の 1 からのずれが eps とともに単調に減る。
          (c) eps=1e-5 でずれが 0.15 以下。

(2) ゆらぎ: dx = f dt + sigma dW（伊藤）, sigma=0.003, オイラー・丸山法、刻み h=0.02 と 0.04、経路 8000、
    シード 20261226（SeedSequence で条件ごとに分ける）。delta = s_on - s = 0.04, 0.01, 0.0025, 0.0001。
    x_L から出発し、時間 T = max(100, 10/lambda) 走らせ、x > x_M になった経路は「跳んだ」として以後除く。
    残った経路の時刻 T の分散と、時刻 T と T+1 の相関を、離散化した線形化
    分散 sigma^2/(2 lambda (1 - lambda h/2))、相関 (1-lambda h)^(1/h) と比べる。
    基準: delta=0.04, 0.01, 0.0025 で 分散の比の 1 からのずれ <= 0.05、相関の差 <= 0.03、
          分散の相対標準誤差 <= 0.02。delta=0.0001（線形化が破れる予想）で 跳んだ割合 >= 0.5。

記録（実行後の追記。上の基準は変えていない）:
    (1b) は不合格だった。比は eps=1e-2..1e-5 で 0.947, 1.054, 1.066, 1.047 で、ずれは単調でない
    （しきい値 x=1.0 で測ることによる負の補正と、高次の項による正の補正が打ち消し合うためと考えられる。分けて確かめてはいない）。
    このため、このスクリプトは FAIL を表示して終了コード 1 で終わる。
    結果を見た後に、合否に使わない補足として eps=1e-6, 1e-7（s = s_on - 0.01 から出発、h=0.02）を足した。
"""
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.special import ai_zeros

A = 50 / 27
S_ON = 4 / 27
C = 0.9
TAU = -ai_zeros(1)[0][0]
EPS = [1e-2, 1e-3, 1e-4, 1e-5]
DELTAS = [0.04, 0.01, 0.0025, 0.0001]
SIGMA, NPATH, SEED = 0.003, 8000, 20261226


def ramp(args):
    eps, h = args
    x, t = 0.0, 0.0

    def f(t_, y):
        return eps * t_ + A * y * y / (1 + y * y) - y

    n = 0
    while True:
        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        new = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        n += 1
        if new > 1.0:
            return eps * (t + h * (1.0 - x) / (new - x))
        x, t = new, n * h


def ramp_near(eps, h=0.02):
    """補足（合否に使わない）: s_on - 0.01 の静的な平衡点から掃引を始める。"""
    s0 = S_ON - 0.01
    x = roots(s0)[0]
    t = 0.0
    n = 0

    def f(t_, y):
        return s0 + eps * t_ + A * y * y / (1 + y * y) - y

    while True:
        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        new = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        n += 1
        if new > 1.0:
            return s0 + eps * (t + h * (1.0 - x) / (new - x)) - S_ON
        x, t = new, n * h


def roots(s):
    r = np.roots([1, -(s + A), 1, -s])
    return sorted(z.real for z in r)


def noise(args):
    delta, h, seq = args
    rng = np.random.default_rng(seq)
    s = S_ON - delta
    xl, xm, _ = roots(s)
    lam = 1 - A * 2 * xl / (1 + xl * xl) ** 2
    T = max(100.0, 10 / lam)
    x = np.full(NPATH, xl)
    alive = np.ones(NPATH, bool)
    sq = SIGMA * math.sqrt(h)
    n1, n2 = round(T / h), round((T + 1) / h)
    first = None
    for k in range(1, n2 + 1):
        x += h * (s + A * x * x / (1 + x * x) - x) + sq * rng.standard_normal(NPATH)
        out = x > xm
        alive &= ~out
        x[out] = xl  # 除いた経路は値を戻すだけで、alive には戻さない
        if k == n1:
            first = x.copy()
    y0, y1 = first[alive], x[alive]
    m = int(alive.sum())
    var = y0.var(ddof=1) if m > 2 else float("nan")
    rho = np.corrcoef(y0, y1)[0, 1] if m > 2 else float("nan")
    v_lin = SIGMA**2 / (2 * lam * (1 - lam * h / 2))
    rho_lin = (1 - lam * h) ** (1 / h)
    return dict(delta=delta, h=h, lam=lam, var=var, vlin=v_lin, rho=rho, rholin=rho_lin,
                jumped=1 - m / NPATH, rse=math.sqrt(2 / max(m - 1, 1)))


def main():
    print(f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}")
    seqs = np.random.SeedSequence(SEED).spawn(len(DELTAS) * 2)
    jobs = [(d, h, seqs[2 * i + j]) for i, d in enumerate(DELTAS) for j, h in enumerate((0.02, 0.04))]
    with ProcessPoolExecutor(max_workers=8) as ex:
        ramps = list(ex.map(ramp, [(e, h) for e in EPS for h in (0.01, 0.005)]))
        res = list(ex.map(noise, jobs))
    fails = []
    dev = []
    delays = []
    for i, e in enumerate(EPS):
        s1, s2 = ramps[2 * i], ramps[2 * i + 1]
        pred = TAU * C ** (-1 / 3) * e ** (2 / 3)
        ratio = (s2 - S_ON) / pred
        delays.append(s2 - S_ON)
        dev.append(abs(ratio - 1))
        print(f"eps={e:g} delay={s2 - S_ON:.6g} ratio={ratio:.4f} step_diff={abs(s1 - s2):.2e}")
        if abs(s1 - s2) > 1e-5:
            fails.append(f"(1a) eps={e}")
    if not all(np.diff(dev) < 0):
        fails.append("(1b)")
    if dev[-1] > 0.15:
        fails.append("(1c)")
    for e in (1e-6, 1e-7):
        pred = TAU * C ** (-1 / 3) * e ** (2 / 3)
        print(f"supplement eps={e:g} ratio={ramp_near(e) / pred:.4f}")
    for r in res:
        q = r["var"] / r["vlin"]
        print(f"delta={r['delta']:g} h={r['h']} lam={r['lam']:.4f} var_ratio={q:.4f} rse={r['rse']:.4f} "
              f"rho={r['rho']:.4f} rho_lin={r['rholin']:.4f} jumped={r['jumped']:.4f}")
        if r["delta"] > 0.001:
            if abs(q - 1) > 0.05 or abs(r["rho"] - r["rholin"]) > 0.03 or r["rse"] > 0.02:
                fails.append(f"(2) delta={r['delta']} h={r['h']}")
        elif r["jumped"] < 0.5:
            fails.append(f"(2far) h={r['h']}")
    figure(delays, res)
    if fails:
        print("FAIL", fails)
        sys.exit(1)
    print("PASS")


def figure(delays, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    e = np.logspace(-5.2, -1.8, 100)
    ax[0].loglog(e, TAU * C ** (-1 / 3) * e ** (2 / 3), "k-", label=r"$\tau_* c^{-1/3}\varepsilon^{2/3}$")
    ax[0].loglog(EPS, delays, "o", color="#1F4E79", label="numerical")
    ax[0].set_xlabel(r"sweep rate $\varepsilon$")
    ax[0].set_ylabel(r"$s_{\rm jump}-s_{\rm on}$")
    ax[0].legend(frameon=False)
    d = np.logspace(-4.2, -1.3, 100)
    lam = []
    for dd in d:
        xl = roots(S_ON - dd)[0]
        lam.append(1 - A * 2 * xl / (1 + xl * xl) ** 2)
    ax[1].loglog(d, SIGMA**2 / (2 * np.array(lam)), "k-", label=r"$\sigma^2/(2\lambda)$")
    for r in res:
        if r["h"] == 0.02:
            filled = r["delta"] > 0.001
            ax[1].loglog(r["delta"], r["var"], "o", color="#A12A2A", mfc="#A12A2A" if filled else "white")
    ax[1].set_xlabel(r"distance $\delta=s_{\rm on}-s$")
    ax[1].set_ylabel("variance")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch07_sim.pdf",
                metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
