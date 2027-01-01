"""第11章の数値実験（実行の前に書いた手順と基準。結果を見て変えない）。

シード 20261231。乱数は SeedSequence.spawn で実験ごと・条件ごとに分ける。
実験1（弱い操作変数）: n=500（Z=0,1 が 250 人ずつ固定）、beta=1、sigma_U=sigma_V=1、rho=0.8、
  A = kappa Z + V、Y = beta A + U。lambda = n kappa^2 / 4 が 0, 1, 10, 100 になる kappa、各 20000 回。
  (a) ワルド比のデルタ法の 95% 区間（残差 Y - b A の群内分散から標準誤差）。
  (b) アンダーソン・ルービン型: beta=1 で |t| <= 1.96（被覆）。
  (c) 信頼集合が有界でない割合 = 第1段階の |t| <= 1.96。理論値 Phi(1.96-sqrt(lambda))-Phi(-1.96-sqrt(lambda))。
  合否: (b) の被覆率と 0.95、(c) の割合と理論値の差が MC 標準誤差の 3.53 倍以内
        （理論値が 0 に近い場合は 1/R の 3 倍以内）。
  (a) は合否なし。予想: lambda=0 で 0.90 未満、lambda=100 で 0.95±0.01。
実験2（導入時期）: 群 200, 200, 100 人（早期、後期、未処置）、3時点、
  theta_E2=1, theta_E3=10, theta_L3=1、個人の効果 N(0,1)、誤差 N(0,1)、4000 回。
  2方向の固定効果の係数（個人内・時点内の中心化）の理論値 -1/8、
  まだ処置を受けていない群を対照にする推定量の理論値 1, 10, 1。
  合否: 平均と理論値の差が MC 標準誤差の 3.53 倍以内。
失敗した反復（分母 0、非有限値）は件数を報告する。
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import norm

SEED = 20261231
Z_CRIT = 3.53
N, R1 = 500, 20000


def weak_iv(args):
    lam, ss = args
    rng = np.random.default_rng(ss)
    half = N // 2
    kappa = np.sqrt(4 * lam / N)
    z = np.r_[np.zeros(half), np.ones(half)]
    cover_w = cover_ar = unb = bad = 0
    chunk = 2000
    for start in range(0, R1, chunk):
        m = min(chunk, R1 - start)
        e1 = rng.standard_normal((m, N))
        e2 = rng.standard_normal((m, N))
        V = e1
        U = 0.8 * e1 + 0.6 * e2
        A = kappa * z + V
        Y = 1.0 * A + U

        def diff_var(X):
            d = X[:, half:].mean(1) - X[:, :half].mean(1)
            v = (X[:, half:].var(1, ddof=1) + X[:, :half].var(1, ddof=1)) / half
            return d, v

        DA, vA = diff_var(A)
        DY, _ = diff_var(Y)
        b = DY / DA
        bad += int((~np.isfinite(b)).sum())
        _, vres = diff_var(Y - b[:, None] * A)
        se = np.sqrt(vres) / np.abs(DA)
        cover_w += int((np.abs(b - 1.0) <= 1.96 * se).sum())
        De, ve = diff_var(Y - 1.0 * A)
        cover_ar += int((np.abs(De) <= 1.96 * np.sqrt(ve)).sum())
        unb += int((np.abs(DA) <= 1.96 * np.sqrt(vA)).sum())
    return lam, cover_w / R1, cover_ar / R1, unb / R1, bad


def stagger(ss):
    rng = np.random.default_rng(ss)
    sizes = [200, 200, 100]
    starts = [2, 3, None]
    theta = {(0, 2): 1.0, (0, 3): 10.0, (1, 3): 1.0}
    R = 4000
    g = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    n = g.size
    mean = np.zeros((n, 3))
    D = np.zeros((n, 3))
    for i in range(n):
        for t in (1, 2, 3):
            st = starts[g[i]]
            if st is not None and t >= st:
                D[i, t - 1] = 1
                mean[i, t - 1] = theta[(g[i], t)]
            mean[i, t - 1] += 3 * g[i] + 2 * t
    Dt = D - D.mean(1, keepdims=True) - D.mean(0, keepdims=True) + D.mean()
    den = (Dt**2).sum()
    out = np.empty((R, 4))
    E, L, Nn = (g == 0), (g == 1), (g == 2)
    for s in range(0, R, 500):
        m = min(500, R - s)
        Y = mean[None] + rng.standard_normal((m, n, 1)) + rng.standard_normal((m, n, 3))
        out[s:s + m, 0] = (Dt[None] * Y).sum((1, 2)) / den
        ch = lambda mask, t: (Y[:, mask, t - 1] - Y[:, mask, 0]).mean(1)
        out[s:s + m, 1] = ch(E, 2) - ch(L | Nn, 2)
        out[s:s + m, 2] = ch(E, 3) - ch(Nn, 3)
        # g=3 の基準時点は t=2
        ch2 = lambda mask: (Y[:, mask, 2] - Y[:, mask, 1]).mean(1)
        out[s:s + m, 3] = ch2(L) - ch2(Nn)
    return out


def main():
    print("Python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    root = np.random.SeedSequence(SEED)
    s1, s2 = root.spawn(2)
    lams = [0, 1, 10, 100]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res1 = list(ex.map(weak_iv, zip(lams, s1.spawn(4))))
    out = stagger(s2)
    ok = True
    result = {"seed": SEED, "iv": [], "stagger": []}
    se95 = np.sqrt(0.95 * 0.05 / R1)
    for lam, cw, car, unb, bad in res1:
        th = norm.cdf(1.96 - np.sqrt(lam)) - norm.cdf(-1.96 - np.sqrt(lam))
        se_u = np.sqrt(th * (1 - th) / R1)
        p1 = abs(car - 0.95) <= Z_CRIT * se95
        p2 = abs(unb - th) <= max(Z_CRIT * se_u, 3 / R1)
        ok &= bool(p1 and p2)
        result["iv"].append(dict(lam=lam, wald=cw, ar=car, unbounded=unb, theory_unbounded=float(th),
                                 se_wald=float(np.sqrt(cw * (1 - cw) / R1)), se_ar=float(se95),
                                 fail=bad, pass_ar=bool(p1), pass_unb=bool(p2)))
    theory = [-0.125, 1.0, 10.0, 1.0]
    names = ["twfe", "E2", "E3", "L3"]
    for k in range(4):
        mu = out[:, k].mean()
        sd = out[:, k].std(ddof=1)
        se = sd / np.sqrt(out.shape[0])
        p = abs(mu - theory[k]) <= Z_CRIT * se
        ok &= bool(p)
        result["stagger"].append(dict(name=names[k], theory=theory[k], mean=float(mu), sd=float(sd), se=float(se),
                                      nonfinite=int((~np.isfinite(out[:, k])).sum()), passed=bool(p)))
    result["pass"] = bool(ok)
    Path(__file__).with_name("sim_ch11_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
