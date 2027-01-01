"""第6章の図を作る。流線は流れ関数の等高線を計算し、TikZ に書き出して LuaLaTeX で PDF にする。

使い方: python figs/ch06_figures.py
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "verify"))
from sim_ch06 import panel_lift  # noqa: E402

HEAD = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage{luatexja}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usetikzlibrary{arrows.meta,decorations.markings}
\begin{document}
\begin{tikzpicture}[>=Latex,
  flow/.style={blue!65!black,line width=0.5pt,postaction={decorate},
    decoration={markings,mark=at position 0.22 with {\arrow{>}}}},
  shortflow/.style={blue!65!black,line width=0.5pt},
  body/.style={fill=gray!30,draw=black,line width=0.8pt},
  stag/.style={fill=red!85!black},
  low/.style={fill=blue!80!white,draw=white,line width=0.3pt}]
"""
TAIL = "\\end{tikzpicture}\n\\end{document}\n"


def contours(x, y, psi, levels):
    fig, ax = plt.subplots()
    cs = ax.contour(x, y, psi, levels=levels)
    segs = [s for level in cs.allsegs for s in level if len(s) > 8]
    plt.close(fig)
    return segs


def thin(seg, tol=0.035):
    keep = [seg[0]]
    for p in seg[1:-1]:
        if np.hypot(*(p - keep[-1])) > tol:
            keep.append(p)
    keep.append(seg[-1])
    return keep


def path(seg, dx=0.0, dy=0.0, tol=0.035):
    seg = np.asarray(seg)
    closed = np.hypot(*(seg[0] - seg[-1])) < 1e-6
    if closed:  # 閉じた流線は循環の向き（時計回り）にそろえる
        area = np.sum(seg[:-1, 0] * seg[1:, 1] - seg[1:, 0] * seg[:-1, 1])
        if area > 0:
            seg = seg[::-1]
    elif seg[0, 0] > seg[-1, 0]:  # 矢印が流れの向き（右向き）になるようにそろえる
        seg = seg[::-1]
    pts = " ".join(f"({p[0] + dx:.3f},{p[1] + dy:.3f})" for p in thin(seg, tol))
    length = np.sum(np.hypot(*np.diff(seg, axis=0).T))
    style = "flow" if length > 1.6 else "shortflow"  # 短い切れ端には矢印を付けない
    return f"\\draw[{style}] plot coordinates {{{pts}}};\n"


def cylinder(kappa, dx, width, height, inflow, nlines, below=()):
    x = np.linspace(-width, width, 721)
    y = np.linspace(-height, height, 601)
    X, Y = np.meshgrid(x, y)
    r = np.hypot(X, Y)
    r = np.where(r < 1e-9, 1e-9, r)
    gam = 4 * np.pi * kappa
    psi = Y * (1 - 1 / r**2) - gam / (2 * np.pi) * np.log(r)
    def psi_at(px, py):
        rr = np.hypot(px, py)
        return py * (1 - 1 / rr**2) - gam / (2 * np.pi) * np.log(rr)

    # 左端で等間隔の高さを通る流線と、よどみ点を通る流線を引く
    levels = [psi_at(-width, h) for h in np.linspace(-inflow, inflow, nlines)]
    if abs(kappa) <= 1:
        surf = psi_at(0.0, 1.0)
        levels = [v for v in levels if abs(v - surf) > 0.12]  # 表面の流線と重なる線は省く
        levels.append(surf)  # 表面の値
    else:
        v = np.sign(kappa) * (abs(kappa) + np.sqrt(kappa**2 - 1))
        levels.append(psi_at(1e-12, v))
        levels += [psi_at(0.0, np.sign(kappa) * t) for t in (1.12, 1.4)]
    levels += [psi_at(0.0, np.sign(kappa) * t) for t in below]  # よどみ点より下を通る流線
    levels = np.unique(np.round(levels, 6))
    psi = np.ma.masked_where(r < 1.0, psi)
    out = "".join(path(s, dx) for s in contours(X, Y, psi, levels) if np.ptp(s[:, 0]) > 0.5)
    out += f"\\draw[body] ({dx},0) circle (1);\n"
    if abs(kappa) <= 1:
        th = np.arcsin(kappa)
        for t in sorted({round(th, 6), round(np.pi - th, 6)}):
            out += f"\\fill[stag] ({dx + np.cos(t):.3f},{np.sin(t):.3f}) circle (2.4pt);\n"
    else:
        v = np.sign(kappa) * (abs(kappa) + np.sqrt(kappa**2 - 1))
        out += f"\\fill[stag] ({dx},{v:.3f}) circle (2.4pt);\n"
    return out


def square(x, y):
    h = 0.085
    return f"\\fill[low] ({x - h:.3f},{y - h:.3f}) rectangle ({x + h:.3f},{y + h:.3f});\n"


def fig_cylinder():
    out = cylinder(0.0, 0.0, 2.9, 2.8, 1.8, 11)
    out += square(0, 1) + square(0, -1)
    out += cylinder(-0.5, 6.4, 2.9, 2.8, 1.8, 11)
    out += square(6.4, 1)
    out += "\\node at (0,-2.65) {循環なし $\\Gamma=0$};\n"
    out += "\\node at (6.4,-2.65) {時計回りの循環 $\\Gamma<0$};\n"
    out += "\\draw[->,very thick,red!75!black] (6.4,0)--(6.4,0.75) node[midway,right]{揚力};\n"
    return out


def fig_stagnation():
    out = ""
    for i, k in enumerate([-0.5, -1.0, -1.5]):
        dx = 5.0 * i
        below = {0: (), 1: (1.6, 2.4), 2: (3.1, 3.5)}[i]
        out += cylinder(k, dx, 2.25, 3.8, 2.4, 11, below)
        lab = {0: "$|\\kappa|=0.5$", 1: "$|\\kappa|=1$", 2: "$|\\kappa|=1.5$"}[i]
        out += f"\\node at ({dx},-4.15) {{{lab}}};\n"
    return out


def mapped_flow(zeta0, R, alpha, gam, b, dx, dy, levels, beta=0.0):
    g = np.linspace(-3.6, 3.6, 901)
    X, Y = np.meshgrid(g, g)
    Z = X + 1j * Y - zeta0
    r = np.abs(Z)
    r = np.where(r < 1e-9, 1e-9, r)
    Zs = np.where(np.abs(Z) < 1e-9, 1e-9, Z)
    psi = np.imag(np.exp(-1j * alpha) * Zs + R**2 * np.exp(1j * alpha) / Zs) - gam / (2 * np.pi) * np.log(r)
    psi = np.ma.masked_where(r < R, psi)
    segs = contours(X, Y, psi, levels)
    circle = zeta0 + R * np.exp(1j * np.linspace(0, 2 * np.pi, 241))
    out = ""
    for offset, mapped in ((0.0, False), (6.6, True)):
        for s in segs:
            z = s[:, 0] + 1j * s[:, 1]
            if mapped:
                z = z + b**2 / z
            # 枠の中だけ残す（枠の外に出たら線を分ける）
            inside = (np.abs(z.real) < 2.9) & (np.abs(z.imag) < 1.75)
            idx = np.flatnonzero(np.diff(np.concatenate(([0], inside.astype(int), [0]))))
            for i0, i1 in zip(idx[::2], idx[1::2]):
                if i1 - i0 > 30:
                    out += path(np.c_[z.real[i0:i1], z.imag[i0:i1]], dx + offset, dy)
        c = circle + b**2 / circle if mapped else circle
        pts = " ".join(f"({p.real + dx + offset:.3f},{p.imag + dy:.3f})" for p in c)
        if mapped and zeta0 == 0:
            out += f"\\draw[line width=2.2pt] ({dx + offset - 2 * b},{dy})--({dx + offset + 2 * b},{dy});\n"
        else:
            out += f"\\draw[body] plot coordinates {{{pts}}} -- cycle;\n"
    # よどみ点: ζ平面では円上の2点、z平面では前の1点（後縁では速さが有限で0でない）
    front = zeta0 + R * np.exp(1j * (np.pi + 2 * alpha + beta))
    back = zeta0 + R * np.exp(-1j * beta)
    for q in (front, back):
        out += f"\\fill[stag] ({dx + q.real:.3f},{dy + q.imag:.3f}) circle (2pt);\n"
    zf = front + b**2 / front
    out += f"\\fill[stag] ({dx + 6.6 + zf.real:.3f},{dy + zf.imag:.3f}) circle (2pt);\n"
    out += f"\\draw[->,very thick] ({dx + 3.05},{dy})--({dx + 3.55},{dy}) node[midway,above]{{$J$}};\n"
    return out


def fig_joukowski():
    alpha = np.radians(12)
    lv = np.linspace(-2.4, 2.4, 13)
    gam = -4 * np.pi * 1.0 * np.sin(alpha)
    out = mapped_flow(0, 1.0, alpha, gam, 1.0, 0.0, 0.0, np.unique(np.round(np.append(lv, 0.0), 9)))
    zeta0 = -0.1 + 0.1j
    R = abs(1 - zeta0)
    beta = -np.angle(1 - zeta0)
    gam = -4 * np.pi * R * np.sin(alpha + beta)
    psi_s = -gam / (2 * np.pi) * np.log(R)
    out += mapped_flow(zeta0, R, alpha, gam, 1.0, 0.0, -4.15, np.unique(np.append(lv, psi_s)), beta)
    out += "\\node at (0,-2.1) {$\\zeta$ 平面（円）};\n\\node at (6.6,-2.1) {$z$ 平面（平板）};\n"
    out += "\\node at (0,-6.2) {$\\zeta$ 平面（中心をずらした円）};\n\\node at (6.6,-6.2) {$z$ 平面（翼の形）};\n"
    return out


def fig_cl():
    deg = np.arange(0, 13, 2)
    pts = " ".join(f"({d},{panel_lift(200, alpha=np.radians(d)):.5f})" for d in deg)
    return rf"""\begin{{axis}}[width=11cm,height=6cm,xmin=0,xmax=12.5,ymin=-0.08,ymax=1.75,
  xlabel={{迎え角 $\alpha$（度）}},ylabel={{$C_L$}},
  legend pos=north west,legend cell align=left,legend style={{font=\small}}]
\addplot[domain=0:12.5,samples=60,thick,blue!70!black]{{2*pi*1.2*sin(x)}};
\addlegendentry{{楕円 $B/A=0.2$（理論）}}
\addplot[only marks,mark=o,mark size=2.6pt,black] coordinates {{{pts}}};
\addlegendentry{{パネル法 $N=200$}}
\addplot[domain=0:12.5,samples=60,thick,dashed,red!70!black]{{2*pi*sin(x)}};
\addlegendentry{{平板（理論）}}
\addplot[domain=0:12.5,thick,gray]{{0}};
\addlegendentry{{循環0}}
\end{{axis}}
"""


def fig_basic():
    """湧き出し・渦（Γ>0）・二重極（m>0）の流線。"""
    out = ""
    for k in range(8):  # 湧き出し
        t = 45 * k
        out += f"\\draw[flow] ({t}:0.12) -- ({t}:1.5);\n"
        out += f"\\draw[->,blue!65!black] ({t}:0.75) -- ({t}:0.95);\n"
    out += "\\fill (0,0) circle (2pt);\n"
    for r in (0.45, 0.9, 1.4):  # 反時計回りの渦
        out += f"\\draw[shortflow] (4.4,0) circle ({r});\n"
        out += f"\\draw[->,blue!65!black] (4.4,0) ++(80:{r}) arc (80:100:{r});\n"
    out += "\\fill (4.4,0) circle (2pt);\n"
    for R in (0.35, 0.6, 0.85):  # 二重極: 上の円は時計回り、下の円は反時計回り
        out += f"\\draw[shortflow] (8.8,{R}) circle ({R});\n"
        out += f"\\draw[->,blue!65!black] (8.8,{R}) ++(100:{R}) arc (100:75:{R});\n"
        out += f"\\draw[shortflow] (8.8,{-R}) circle ({R});\n"
        out += f"\\draw[->,blue!65!black] (8.8,{-R}) ++(260:{R}) arc (260:285:{R});\n"
    out += "\\draw[shortflow] (7.3,0) -- (10.3,0);\n"
    out += "\\draw[->,blue!65!black] (10.0,0) -- (9.6,0);\n\\draw[->,blue!65!black] (8.0,0) -- (7.6,0);\n"
    out += "\\fill (8.8,0) circle (2pt);\n"
    out += "\\node at (0,-2.05) {湧き出し $Q>0$};\n"
    out += "\\node at (4.4,-2.05) {渦 $\\Gamma>0$};\n"
    out += "\\node at (8.8,-2.05) {二重極 $m>0$};\n"
    return out


def fig_forces():
    """迎え角をつけた平板にはたらく力（板の向きを横軸にとる。図の迎え角は大きめ）。"""
    a = np.radians(25)
    L = 2.6
    nx, ny = 0.0, L * np.cos(a)
    sx, sy = -L * np.sin(a), 0.0
    out = "\\draw[line width=2.6pt] (-2,0) -- (2,0);\n"
    for y0 in (-1.5, -0.85):  # 一様流
        out += (f"\\draw[->,blue!65!black,line width=0.7pt] (-4.6,{y0}) -- "
                f"++({1.6 * np.cos(a):.3f},{1.6 * np.sin(a):.3f});\n")
    out += "\\node[blue!65!black] at (-3.6,-1.85) {一様流 $U$};\n"
    out += f"\\draw[dashed,gray] (2,0) -- ++({-1.6 * np.cos(a):.3f},{-1.6 * np.sin(a):.3f});\n"
    out += "\\draw[->] (1.0,0) arc (180:205:1.0);\n\\node at (0.75,-0.22) {$\\alpha$};\n"
    out += f"\\draw[->,very thick,red!75!black] (-1,0) -- ({-1 + nx},{ny:.3f}) node[right]{{$L\\cos\\alpha$（板に垂直）}};\n"
    out += f"\\draw[->,very thick,orange!80!black] (-2,0) -- ({-2 + sx:.3f},{sy}) node[above,xshift=-14pt]{{吸引力 $L\\sin\\alpha$}};\n"
    out += (f"\\draw[->,very thick] (-1,0) -- ({-1 + sx:.3f},{ny:.3f}) "
            f"node[above left,xshift=12pt]{{合力 $L$（一様流に垂直）}};\n")
    out += f"\\draw[dashed,gray] ({-1 + sx:.3f},{ny:.3f}) -- (-1,{ny:.3f});\n"
    out += f"\\draw[dashed,gray] ({-1 + sx:.3f},{ny:.3f}) -- ({-1 + sx:.3f},0) -- (-1,0);\n"
    out += "\\fill (-1,0) circle (1.8pt) node[below]{$c/4$};\n"
    out += "\\node[below] at (-2,-0.05) {前縁};\n\\node[below] at (2,-0.05) {後縁};\n"
    out += "\\draw[<->] (-2,-1.25) -- (2,-1.25) node[midway,below]{翼弦長 $c$};\n"
    return out


def fig_start():
    """静かな空気の中で翼が左へ動き始めたときの模式図。"""
    out = "\\draw[dashed] (0,0) ellipse (5.0 and 1.85);\n"
    out += "\\draw[line width=2.4pt] (-3.2,0.15) -- (-1.8,-0.15);\n"
    out += "\\draw[->,very thick] (-3.4,0.15) -- (-4.2,0.15) node[midway,below,xshift=-8pt]{翼の運動};\n"
    out += "\\draw[->,thick,blue!70!black] (-2.5,0) ++(150:0.95) arc (150:30:0.95);\n"
    out += "\\node at (-2.4,-0.85) {翼の循環 $\\Gamma<0$};\n"
    out += "\\draw[->,thick,red!75!black] (2.7,0) ++(30:0.55) arc (30:320:0.55);\n"
    out += "\\fill[red!75!black] (2.7,0) circle (2pt);\n"
    out += "\\node at (2.7,-0.95) {出発渦 $-\\Gamma>0$};\n"
    out += "\\node at (0,2.15) {大きな物質閉曲線: 循環の合計は0};\n"
    return out


def build(name, body):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "fig.tex").write_text(HEAD + body + TAIL, encoding="utf-8")
        r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
                           cwd=tmp, capture_output=True)
        if r.returncode != 0:
            print(r.stdout[-2500:].decode("utf-8", "replace"))
            raise SystemExit(f"{name}: lualatex failed")
        shutil.copy(tmp / "fig.pdf", HERE / f"{name}.pdf")
        print("wrote", name)


if __name__ == "__main__":
    build("ch06-cylinder", fig_cylinder())
    build("ch06-stagnation", fig_stagnation())
    build("ch06-joukowski", fig_joukowski())
    build("ch06-basic", fig_basic())
    build("ch06-forces", fig_forces())
    build("ch06-start", fig_start())
    build("ch06-cl", fig_cl())
