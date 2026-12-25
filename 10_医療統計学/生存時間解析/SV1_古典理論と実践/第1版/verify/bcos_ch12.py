"""SV1 第12章の実データの例（乳房の整容性のデータ bcos）の NPMLE と図。

データは R パッケージ interval（Fay・Shaw）の data/bcos.rda の 94 行を書き写したもの。
元は Finkelstein・Wolfe (1985)。組は (left, right]（単位は月、inf は観察されなかった）。
群ごとに EM で NPMLE を求め、最大点の条件（定理 12.8）を確かめる。不一致なら非0で終わる。
"""
import pathlib
from math import inf

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

RAD = [
    (45, inf), (6, 10), (0, 7), (46, inf), (46, inf), (7, 16), (17, inf), (7, 14),
    (37, 44), (0, 8), (4, 11), (15, inf), (11, 15), (22, inf), (46, inf), (46, inf),
    (25, 37), (46, inf), (26, 40), (46, inf), (27, 34), (36, 44), (46, inf), (36, 48),
    (37, inf), (40, inf), (17, 25), (46, inf), (11, 18), (38, inf), (5, 12), (37, inf),
    (0, 5), (18, inf), (24, inf), (36, inf), (5, 11), (19, 35), (17, 25), (24, inf),
    (32, inf), (33, inf), (19, 26), (37, inf), (34, inf), (36, inf),
]
RADCHEM = [
    (8, 12), (0, 22), (24, 31), (17, 27), (17, 23), (24, 30), (16, 24), (13, inf),
    (11, 13), (16, 20), (18, 25), (17, 26), (32, inf), (23, inf), (44, 48), (14, 17),
    (0, 5), (5, 8), (12, 20), (11, inf), (33, 40), (31, inf), (13, 39), (19, 32),
    (34, inf), (13, inf), (16, 24), (35, inf), (15, 22), (11, 17), (22, 32), (10, 35),
    (30, 34), (13, inf), (10, 17), (8, 21), (4, 9), (11, inf), (14, 19), (4, 8),
    (34, inf), (30, 36), (18, 24), (16, 60), (35, 39), (21, inf), (11, 20), (48, inf),
]


def npmle(iv):
    ls = {a for a, _ in iv}
    rs = {b for _, b in iv}
    pts = ls | rs
    js = sorted((u, v) for u in ls for v in rs if u < v and not any(u < x < v for x in pts))
    al = np.array([[1.0 if a <= u and v <= b else 0.0 for u, v in js] for a, b in iv])
    n = len(iv)
    p = np.full(len(js), 1.0 / len(js))
    for _ in range(200000):
        p = p * (al.T @ (1.0 / (al @ p))) / n
    p[p < 1e-8] = 0.0
    p /= p.sum()
    rho = al.T @ (1.0 / (al @ p)) / n
    assert rho.max() <= 1 + 1e-8, rho.max()
    assert np.all(np.abs(rho[p > 0] - 1) < 1e-8)
    return js, p, rho


def surv(js, p, t):
    """S(t)。t が質量のある区間の内側にあれば決まらない。"""
    assert not any(u < t < v and x > 0 for (u, v), x in zip(js, p))
    return 1.0 - sum(x for (u, v), x in zip(js, p) if v <= t)


def main():
    assert len(RAD) == 46 and len(RADCHEM) == 48
    fit = {"rad": npmle(RAD), "chem": npmle(RADCHEM)}
    for name, (js, p, rho) in fit.items():
        print(name, "m =", len(js), "positive =", int((p > 0).sum()), "max rho - 1 =", rho.max() - 1)
        for (u, v), x in zip(js, p):
            if x > 0:
                print(f"  ({u}, {v}]  {x:.4f}")
    a, b = fit["rad"], fit["chem"]
    assert (len(a[0]), int((a[1] > 0).sum())) == (14, 8)
    assert (len(b[0]), int((b[1] > 0).sum())) == (19, 11)
    assert [round(surv(a[0], a[1], t), 2) for t in (24, 36)] == [0.76, 0.59]
    assert [round(surv(b[0], b[1], t), 2) for t in (24, 36)] == [0.44, 0.11]
    last = {k: (v[0][-1], round(float(v[1][-1]), 3)) for k, v in fit.items()}
    assert last == {"rad": ((46, 48), 0.466), "chem": ((48, 60), 0.055)}, last
    # 本文で挙げた、右端が最後の区間の右端である人
    assert [x for x in RAD if x[1] == 48] == [(36, 48)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic"], "pdf.fonttype": 42,
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    for key, lab, color, ls in (("rad", "放射線のみ（46人）", "C0", "-"),
                                ("chem", "放射線と化学療法（48人）", "C1", "--")):
        js, p, _ = fit[key]
        t0, s = 0.0, 1.0
        for (u, v), x in zip(js, p):
            if x == 0:
                continue
            ax.hlines(s, t0, u, color=color, linestyle=ls, lw=1.6, label=lab if t0 == 0 else None)
            ax.fill_between([u, v], s - x, s, color=color, alpha=0.3, lw=0)
            t0, s = v, s - x
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("月")
    ax.set_ylabel("退縮がまだ現れていない確率")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch12_bcos.pdf", metadata={"CreationDate": None})
    print("bcos_ch12: all passed")


if __name__ == "__main__":
    main()
