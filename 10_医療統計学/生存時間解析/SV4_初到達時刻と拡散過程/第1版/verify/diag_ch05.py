"""SV4 第5章の不合格 III-c の事後診断（合否には使わない）。

sim_ch05.py の差分法と厳密解の関数をそのまま使い、格子を N=600, 1200, 2400 に
細かくしたときのハザードの最大相対誤差と、|λ(t)-1| の片対数傾きを出力する。
評価する時刻と傾きを測る区間は sim_ch05.py の III と同じ。乱数は使わない。
"""
import json
import pathlib

import numpy as np

from sim_ch05 import ols_slope, ou_cn, ou_exact_hazard

OUT = pathlib.Path(__file__).resolve().parent / "diag_ch05_results.json"


def main():
    t = np.linspace(0.5, 2.5, 41)
    mask = t >= 1.0
    _, _, exact = ou_exact_hazard(t, x0=1.0, theta=1.0, sigma=1.0)
    result = {
        "slope_exact": ols_slope(t[mask], np.log(np.abs(exact[mask] - 1.0))),
        "abs_lambda_minus_1_at_2.5": float(abs(exact[-1] - 1.0)),
        "grids": {},
    }
    for n in [600, 1200, 2400]:
        _, _, lam = ou_cn(t, x0=1.0, theta=1.0, sigma=1.0, R=6.0, N=n, dt=2e-3)
        result["grids"][str(n)] = {
            "max_rel_diff": float(np.max(np.abs(lam - exact) / exact)),
            "abs_diff_at_2.5": float(abs(lam[-1] - exact[-1])),
            "slope": ols_slope(t[mask], np.log(np.abs(lam[mask] - 1.0))),
        }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
