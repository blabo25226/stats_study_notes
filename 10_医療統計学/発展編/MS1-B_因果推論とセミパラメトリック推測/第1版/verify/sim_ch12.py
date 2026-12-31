"""第12章の数値実験。

実行の前に固定したもの
  シード: 20261231（SeedSequence から (A)(B)(C) の独立な流れを作る）
  (A) 仮定がすべて成り立つ模型。n=2000, R=2000。理論値 NDE(0)=0.22, NIE(1)=0.24。
  (B) 補題12.5 の模型2（異なる世界の独立だけが破れる）。n=2000, R=2000。
      媒介公式の推定の理論の極限 NIE=0（真値は -0.5）。
  (C) 係数が両方 0 の積の検定。n=2000, R=20000。理論値 Var(z)=1/4。
      |z|>1.96 の回数は参考に報告するだけで、合否にしない。
  合否: |平均-理論値| <= z*SE かつ 分解能。z は両側 0.005/4 の正規の点（3.23）。
        分解能: (A) SE<=0.02*|理論値|、(B) SE<=0.005、(C) SE<=0.02*0.25。
  失敗条件: 空の組がある反復は除き、件数を報告する。
"""
import json
import pathlib
import sys

import numpy as np
from scipy import stats

SEED = 20261231
N, R = 2000, 2000
Z_CRIT = stats.norm.ppf(1 - 0.005 / 4 / 2)


def estimate(x, a, m, y):
    """飽和した推定。x, a, m, y は (R, n) の 0/1 配列。NDE(0), NIE(1) を返す（空の組は nan）。"""
    code = 4 * x + 2 * a + m
    r = code.shape[0]
    idx = (code + 8 * np.arange(r)[:, None]).ravel()
    cnt = np.bincount(idx, minlength=8 * r).reshape(r, 2, 2, 2).astype(float)
    sy = np.bincount(idx, weights=y.ravel(), minlength=8 * r).reshape(r, 2, 2, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = sy / cnt  # [r, x, a, m]
        pm = cnt / cnt.sum(axis=3, keepdims=True)
    px = cnt.sum(axis=(2, 3)) / code.shape[1]

    def psi(a1, a2):
        return (px * (mu[:, :, a1, :] * pm[:, :, a2, :]).sum(axis=2)).sum(axis=1)

    return psi(1, 0) - psi(0, 0), psi(1, 1) - psi(1, 0)


def sim_a(rng):
    x = (rng.random((R, N)) < 0.5).astype(np.int64)
    a = (rng.random((R, N)) < 0.4 + 0.2 * x).astype(np.int64)
    m = (rng.random((R, N)) < 0.2 + 0.4 * a + 0.2 * x).astype(np.int64)
    y = (rng.random((R, N)) < 0.1 + 0.1 * a + 0.2 * m + 0.4 * a * m + 0.1 * x).astype(float)
    return estimate(x, a, m, y)


def sim_b(rng):
    x = np.zeros((R, N), dtype=np.int64)
    a = rng.integers(0, 2, (R, N))
    m0 = rng.integers(0, 2, (R, N))
    m1 = rng.integers(0, 2, (R, N))
    m = np.where(a == 1, m1, m0)
    y = np.where(a == 1, (m0 == m).astype(float), 0.0)
    # x は定数。x=1 の組は空なので、x=0 だけで計算する
    code = 2 * a + m
    idx = (code + 4 * np.arange(R)[:, None]).ravel()
    cnt = np.bincount(idx, minlength=4 * R).reshape(R, 2, 2).astype(float)
    sy = np.bincount(idx, weights=y.ravel(), minlength=4 * R).reshape(R, 2, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = sy / cnt
        pm = cnt / cnt.sum(axis=2, keepdims=True)
    nie = (mu[:, 1, :] * (pm[:, 1, :] - pm[:, 0, :])).sum(axis=1)
    return nie


def sim_c(rng, n=2000, reps=20000, chunk=1000):
    zs = []
    for _ in range(reps // chunk):
        a = rng.integers(0, 2, (chunk, n)).astype(float)
        m = rng.standard_normal((chunk, n))  # beta1=0
        y = rng.standard_normal((chunk, n)) + a  # theta2=0, theta1=1
        n1 = a.sum(1)
        n0 = n - n1
        mbar1 = (a * m).sum(1) / n1
        mbar0 = ((1 - a) * m).sum(1) / n0
        ybar1 = (a * y).sum(1) / n1
        ybar0 = ((1 - a) * y).sum(1) / n0
        rm = m - np.where(a == 1, mbar1[:, None], mbar0[:, None])
        ry = y - np.where(a == 1, ybar1[:, None], ybar0[:, None])
        sxx = (rm ** 2).sum(1)
        th2 = (rm * ry).sum(1) / sxx
        res = ry - th2[:, None] * rm
        s_eps = (res ** 2).sum(1) / (n - 3)
        s_eta = sxx / (n - 2)
        b1 = mbar1 - mbar0
        se1 = np.sqrt(s_eta * (1 / n0 + 1 / n1))
        se2 = np.sqrt(s_eps / sxx)
        t1, t2 = b1 / se1, th2 / se2
        zs.append(t1 * t2 / np.sqrt(t1 ** 2 + t2 ** 2))
    return np.concatenate(zs)


def judge(name, values, theory, res_limit, out):
    ok_mask = np.isfinite(values)
    v = values[ok_mask]
    mean = v.mean()
    se = v.std(ddof=1) / np.sqrt(v.size)
    ok = abs(mean - theory) <= Z_CRIT * se and se <= res_limit
    out[name] = dict(theory=theory, mean=float(mean), se=float(se), failed=int((~ok_mask).sum()), ok=bool(ok))
    print(f"{name}: theory={theory} mean={mean:.5f} se={se:.5f} failed={int((~ok_mask).sum())} ok={ok}")
    return ok


def main():
    print("numpy", np.__version__, "z_crit", round(float(Z_CRIT), 3))
    s_a, s_b, s_c = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(3)]
    out = {}
    nde, nie = sim_a(s_a)
    ok = judge("A_NDE0", nde, 0.22, 0.02 * 0.22, out)
    ok &= judge("A_NIE1", nie, 0.24, 0.02 * 0.24, out)
    ok &= judge("B_NIE_formula", sim_b(s_b), 0.0, 0.005, out)
    z = sim_c(s_c)
    var = float(z.var(ddof=1))
    mu4 = float(((z - z.mean()) ** 4).mean())
    se_var = float(np.sqrt((mu4 - var ** 2) / z.size))
    ok_c = abs(var - 0.25) <= Z_CRIT * se_var and se_var <= 0.02 * 0.25
    out["C_var_z"] = dict(theory=0.25, value=var, se=se_var, reject=int((np.abs(z) > 1.96).sum()), ok=bool(ok_c))
    print(f"C_var_z: {var:.4f} se={se_var:.4f} reject={out['C_var_z']['reject']} of {z.size} ok={ok_c}")
    ok &= ok_c
    pathlib.Path(__file__).with_name("sim_ch12_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
