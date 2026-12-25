"""SV1 第7章の乱数実験（結果を見る前に固定した設定と合否の基準）。

目的：独立な共変量 Z2 を落としたとき、(a) AFT の係数は変わらず（命題7.15）、
      (b) コックスモデル（比例ハザード）の係数は 0 の側へ縮むことを、ワイブルデータで確かめる。
モデル：log T = 0.5 Z1 + 0.5 Z2 + 0.5 eps。eps は P(eps>w)=exp(-e^w)、Z1 は確率 0.5 のベルヌーイ、
        Z2 は標準正規で Z1 と独立。打ち切りなし。よって比例ハザードの係数は beta = -gamma/sigma = -1。
設定：n=400、反復 R=2000、シード 20261225（SeedSequence で 8 系列に分ける）。
推定量：AFT は log T の群平均の差（最小2乗）。コックスは Z1 だけ、および (Z1,Z2) の部分尤度の最大化（同時刻なし）。
合否の基準（MCSE は反復の標準偏差 / sqrt(R)）：
  (1) |mean(AFT 係数) - 0.5| <= 3 MCSE
  (2) |mean(両方を入れたコックスの beta1) - (-1)| <= 3 MCSE + 0.02（有限標本の偏りの余裕）
  (3) mean(Z1 だけのコックスの beta) - mean(両方を入れた beta1) >= 3 MCSE（0 の側への縮み）
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED, N, R, BLOCKS = 20261225, 400, 2000, 8


def cox(x):
    """x: (m,n,p)。行は時間の昇順。打ち切りなし。Newton 法。"""
    m, n, p = x.shape
    b = np.zeros((m, p))
    xx = x[:, :, :, None] * x[:, :, None, :]
    for _ in range(12):
        r = np.exp(np.einsum("mnp,mp->mn", x, b))
        rc = lambda a: np.flip(np.cumsum(np.flip(a, 1), 1), 1)
        s0 = rc(r)
        s1 = rc(r[:, :, None] * x)
        s2 = rc(r[:, :, None, None] * xx)
        e = s1 / s0[:, :, None]
        v = s2 / s0[:, :, None, None] - e[:, :, :, None] * e[:, :, None, :]
        U = (x - e).sum(1)
        step = np.linalg.solve(v.sum(1), U[:, :, None])[:, :, 0]
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    assert np.max(np.abs(step)) < 1e-6
    return b


def block(args):
    ss, m = args
    rng = np.random.default_rng(ss)
    z1 = (rng.random((m, N)) < 0.5).astype(float)
    z2 = rng.standard_normal((m, N))
    eps = np.log(-np.log(rng.random((m, N))))
    lt = 0.5 * z1 + 0.5 * z2 + 0.5 * eps
    aft = (lt * z1).sum(1) / z1.sum(1) - (lt * (1 - z1)).sum(1) / (1 - z1).sum(1)
    o = np.argsort(lt, axis=1)
    x = np.stack([np.take_along_axis(z1, o, 1), np.take_along_axis(z2, o, 1)], axis=2)
    return aft, cox(x[:, :, :1])[:, 0], cox(x)[:, 0]


def main():
    seeds = np.random.SeedSequence(SEED).spawn(BLOCKS)
    with ProcessPoolExecutor(max_workers=4) as ex:
        out = list(ex.map(block, [(s, R // BLOCKS) for s in seeds]))
    aft, omit, full = (np.concatenate([o[i] for o in out]) for i in range(3))
    res = {}
    for name, a in (("aft_omit", aft), ("cox_omit", omit), ("cox_full", full)):
        res[name] = {"mean": float(a.mean()), "mcse": float(a.std(ddof=1) / np.sqrt(len(a)))}
    diff = omit - full
    res["diff"] = {"mean": float(diff.mean()), "mcse": float(diff.std(ddof=1) / np.sqrt(len(diff)))}
    checks = {
        "aft": abs(res["aft_omit"]["mean"] - 0.5) <= 3 * res["aft_omit"]["mcse"],
        "cox_full": abs(res["cox_full"]["mean"] + 1) <= 3 * res["cox_full"]["mcse"] + 0.02,
        "attenuation": res["diff"]["mean"] >= 3 * res["diff"]["mcse"],
    }
    res.update(seed=SEED, n=N, reps=R, numpy=np.__version__, checks=checks)
    pathlib.Path(__file__).with_name("sim_ch07_result.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
