---
tags:
  - 確率偏微分方程式
  - 時空ホワイトノイズ
  - 円筒Wiener過程
  - 確率熱方程式
  - mild解
  - 作用素半群
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-24
---

# SPDE入門：核心導出ノート（参考書PR8の先行執筆）

> [!note] このノートの状態
> 全節を執筆済み。数値で確かめられる公式・係数は§12のとおり検算した。【引用】とした定理の原典確認と、§12.3に挙げた項目は未了である。§8冒頭にユーザー確認事項が1件ある。

## 0. このノートの位置づけと読み方

**対象と目的。** PR5（SDEの確率論）とM7（関数解析：コンパクト自己共役作用素、Hilbert–Schmidt作用素、作用素半群、Sobolev空間）を終えた学習者が、確率偏微分方程式（SPDE）の「どこが有限次元のSDEと本質的に違うのか」を、1つの方程式（確率熱方程式）を完全に解くことで掴むためのノートである。網羅ではなく、後続の執筆者が参考書PR8を書くときに誤りやすい箇所（解が関数になる次元の条件、正則性の指数、ノイズの離散化の係数、不変測度の係数、解の概念の区別）を先に確定させることを狙う。

**主張のラベル。** 【証明】はこのノート内で厳密に示したもの、【形式的導出】は発見的議論（厳密化の条件を付記）、【引用】は文献の定理で証明を書かないもの。

**規約（文献と定数がずれる最大の原因）。** 本ノートの確率熱方程式は

$$
dX = \Delta X\,dt + dW
$$

であり、Laplacianに $\tfrac12$ を付けない。$\tfrac12\Delta$ を使う文献（Walsh流に多い）とは、定常分散・Hölder定数が2倍ずれる。一般形 $dX = \theta\Delta X\,dt + \sigma\,dW$ の公式を§4.6にまとめたので、換算はそこで行う。

**記法。**

| 記号 | 意味 |
|---|---|
| $D \subset \mathbb{R}^d$ | 有界開集合（空間領域） |
| $H = L^2(D)$、$\langle\cdot,\cdot\rangle$、$\Vert\cdot\Vert$ | 状態空間とその内積・ノルム |
| $A$ | Dirichlet Laplacian。$-A e_k = \lambda_k e_k$、$0<\lambda_1\le\lambda_2\le\cdots\to\infty$、$(e_k)$ は $H$ の正規直交基底 |
| $S(t) = e^{tA}$ | 熱半群。$S(t)e_k = e^{-\lambda_k t}e_k$ |
| $U$、$Q$ | ノイズの住む可分Hilbert空間と共分散作用素（対称・非負） |
| $L_2(U,H)$、$\Vert\cdot\Vert_{HS}$ | Hilbert–Schmidt作用素とそのノルム。$\Vert T\Vert_{HS}^2 = \sum_k \Vert Te_k\Vert^2$ |
| $W_A(t)$ | 確率畳み込み $\int_0^t S(t-s)\,dW(s)$ |
| 基準例 | $D=(0,\pi)$、$e_k(x) = \sqrt{2/\pi}\,\sin kx$、$\lambda_k = k^2$ |

SDEの記法 $(b,\sigma,a=\sigma\sigma^{\mathsf T})$、生成作用素 $L$、Fokker–Planck方程式 $\partial_t p = L^*p$ はシリーズ共通記法に従う。

## 1. なぜ無限次元か：確率場と時空ホワイトノイズ

### 1.1 状態が関数になる

SDEの状態は $X_t\in\mathbb{R}^n$ であった。SPDEの状態は各時刻で空間の関数 $u(t,\cdot)$ であり、$\omega$ も入れると $u(t,x,\omega)$ という**確率場**である。状態空間が関数空間（無限次元）になる由来は主に3つあり、PR8はこの3つを別々の章で扱うべきである。

1. 決定論的PDE（反応拡散、流体、界面）に空間的に分布したゆらぎが加わる（§6、§7、§10）。
2. 多粒子系の経験測度・密度場のゆらぎ（§8のDean–Kawasaki方程式）。
3. 観測で条件付けた分布の時間発展（§8のZakai方程式）。3だけはノイズが有限次元でも方程式がSPDEになる。

### 1.2 格子からの発見的導入【形式的導出】

1次元格子 $x_j = j\,\Delta x$ の各点に独立なBrown運動 $\beta_j$ を置き、$du_j = (\Delta_h u)_j\,dt + c_{\Delta x}\,d\beta_j$ とする。長さ $\ell$ の区間 $I$ でノイズを積分した量 $\sum_{x_j\in I} c_{\Delta x}\beta_j(t)\,\Delta x$ の分散は $c_{\Delta x}^2\, t\,\Delta x\,\ell$ である。これが格子幅によらない（$=t\ell$）ためには

$$
c_{\Delta x} = \Delta x^{-1/2}\qquad(\text{$d$ 次元では } \Delta x^{-d/2})
$$

でなければならない。1点あたりのノイズ強度は $\Delta x\to0$ で発散する。これが「時空ホワイトノイズは関数ではない」ことの素朴な現れであり、§9の差分法の係数 $\sqrt{\Delta t/\Delta x}$ の出所でもある。

### 1.3 時空ホワイトノイズの定義

**定義1.1（等長的Gauss確率測度）。** $E = [0,\infty)\times D$ にLebesgue測度を入れる。確率空間 $(\Omega,\mathcal F,P)$ 上の確率変数族 $\{W(h) : h\in L^2(E)\}$ が**時空ホワイトノイズ**であるとは、各 $W(h)$ が平均0のGauss確率変数で、任意の有限個が同時Gauss分布に従い、

$$
E[W(h)W(g)] = \langle h,g\rangle_{L^2(E)}
$$

を満たすことをいう。すなわち $h\mapsto W(h)$ は $L^2(E)$ から $L^2(\Omega)$ のGauss部分空間への線形等長写像である。Lebesgue測度有限のBorel集合 $B$ に対し $W(B) := W(1_B)$ と書くと、$E[W(B)W(B')] = \vert B\cap B'\vert$ であり、交わらない集合上の値は独立、$W(B\cup B') = W(B)+W(B')$ a.s.（$B\cap B'=\emptyset$）となる。

**命題1.2（存在）【証明】。** $L^2(E)$ の正規直交基底 $(h_n)$ と独立な標準正規列 $(\xi_n)$ をとり $W(h) := \sum_n \langle h,h_n\rangle\,\xi_n$ とおく。部分和は $L^2(\Omega)$ でCauchy列（$\sum_n\langle h,h_n\rangle^2 = \Vert h\Vert^2<\infty$）なので収束し、Gauss確率変数の $L^2$ 極限はGaussである。共分散はParsevalの等式から $\sum_n\langle h,h_n\rangle\langle g,h_n\rangle = \langle h,g\rangle$。$\square$

**誤りやすい点。**

- $B\mapsto W(B)(\omega)$ は $\omega$ を固定すると符号付き測度に**ならない**。σ加法性は $L^2(\Omega)$ の意味でしか成り立たず、全変動は無限大である。したがって「$\int f\,dW$」は道ごとのLebesgue–Stieltjes積分ではなく、等長性による $L^2$ 拡張（Wiener積分、被積分関数がランダムならItô型積分）で定義する。
- 「$\dot W(t,x)$」という点ごとの値は存在しない。形式的な共分散 $E[\dot W(t,x)\dot W(s,y)] = \delta(t-s)\,\delta(x-y)$ は定義1.1の等長性の略記にすぎない。
- 線形性 $W(ah+bg) = aW(h)+bW(g)$ は a.s. の等式であり、除外集合は $(a,b,h,g)$ に依存する。

$d=1$ で $W(t,x) := W([0,t]\times[0,x])$ とおくと共分散 $(t\wedge s)(x\wedge y)$ をもつ2径数のGauss過程（Brownian sheet）になる。

### 1.4 円筒Wiener過程への橋渡し

$\varphi\in L^2(D)$ に対し $W_t(\varphi) := W(1_{[0,t]}\otimes\varphi)$ とおく。等長性から

$$
E[W_t(\varphi)W_s(\psi)] = (t\wedge s)\,\langle\varphi,\psi\rangle_{L^2(D)}
$$

である。とくに正規直交基底 $(e_k)$ に対する $\beta_k(t) := W_t(e_k)$ は**互いに独立な標準Brown運動**の列になる（連続な変形をとる）。形式的には $W(t) = \sum_k\beta_k(t)e_k$ と書きたいが、

$$
E\Big\Vert\sum_{k\le N}\beta_k(t)e_k\Big\Vert^2 = Nt\to\infty
$$

なので $H=L^2(D)$ の中では収束しない。時空ホワイトノイズを時間について積分したものは、$L^2(D)$ 値の過程ではなく§2.3の**円筒Wiener過程**である。

### 1.5 正則性の勘定【形式的導出】

放物型スケーリング $(t,x)\mapsto(\varepsilon^2t,\varepsilon x)$ では時間は空間2次元分に数える。時空ホワイトノイズは「実効次元 $d+2$ の半分だけ負」の正則性 $-\tfrac{d+2}{2}$（より正確にはこれより僅かに小さい任意の指数）をもち、熱作用素 $(\partial_t-\Delta)^{-1}$ は正則性を2だけ上げるので、解の正則性は

$$
-\frac{d+2}{2}+2 = 1-\frac d2\quad\text{（より僅かに小さい任意の指数）}
$$

となる。$d=1$ で $\tfrac12$ 未満（連続関数）、$d=2$ で $0$ 未満（わずかに関数でない）、$d=3$ で $-\tfrac12$ 未満。§4（線形）と§6（非線形の繰り込みの必要性）の結論は、すべてこの1行の勘定の厳密版である。

## 2. Hilbert空間値Wiener過程と確率積分

### 2.1 Gauss測度とトレース級作用素

可分Hilbert空間 $U$ 上の平均0のGauss測度 $\mu$ とは、すべての $u\in U$ について $x\mapsto\langle x,u\rangle$ が平均0の（退化も許す）Gauss分布に従うBorel確率測度をいう。共分散作用素 $Q$ を $\langle Qu,v\rangle = \int\langle x,u\rangle\langle x,v\rangle\,\mu(dx)$ で定める。

**命題2.1。** (i)【引用】$Q$ は対称・非負のトレース級作用素で $\mathrm{Tr}\,Q = \int\Vert x\Vert^2\mu(dx)<\infty$（2次モーメントの有限性はFerniqueの定理による）。(ii)【証明】逆に、対称・非負のトレース級作用素 $Q$（固有対 $Qe_k = q_ke_k$）に対し、独立な標準正規列 $(\xi_k)$ を用いた $X = \sum_k\sqrt{q_k}\,\xi_ke_k$ は $L^2(\Omega;U)$ で収束し、その法則が $N(0,Q)$ である。実際 $E\Vert\sum_{M<k\le N}\sqrt{q_k}\xi_ke_k\Vert^2 = \sum_{M<k\le N}q_k\to0$ であり、$E\langle X,u\rangle\langle X,v\rangle = \sum_kq_k\langle u,e_k\rangle\langle v,e_k\rangle = \langle Qu,v\rangle$。$\square$

**補題2.2（Gauss級数の二分法）【証明】。** $x_k\sim N(0,v_k)$（$v_k\ge0$）が独立とする。$\sum_kv_k<\infty$ なら $\sum_kx_k^2<\infty$ a.s.、$\sum_kv_k=\infty$ なら $\sum_kx_k^2=\infty$ a.s. である。

前半は $E\sum_kx_k^2 = \sum_kv_k<\infty$ から従う。後半を示す。$x\sim N(0,v)$ に対し $E[e^{-x^2}] = (1+2v)^{-1/2}$ である（Gauss積分）。独立性と不等式 $\prod_k(1+2v_k)\ge1+2\sum_kv_k$ から

$$
E\Big[\exp\Big(-\sum_{k\le N}x_k^2\Big)\Big] = \prod_{k\le N}(1+2v_k)^{-1/2}\le\Big(1+2\sum_{k\le N}v_k\Big)^{-1/2}\xrightarrow[N\to\infty]{}0 .
$$

被積分関数は $[0,1]$ 値で $N$ について単調減少するから、有界収束定理により $E[\exp(-\sum_kx_k^2)] = 0$（$e^{-\infty}=0$ と約束する）。非負確率変数の期待値が0なので $\exp(-\sum_kx_k^2)=0$ a.s.、すなわち $\sum_kx_k^2=\infty$ a.s. $\square$

**系2.3（無限次元には標準Gauss測度がない）。** $\dim U=\infty$ のとき $N(0,I)$ は $U$ 上の測度として存在しない（$v_k\equiv1$ として補題2.2）。同じ理由で平行移動不変な「Lebesgue測度」も存在しない。帰結として、無限次元では確率分布の「密度」を素朴には語れない。SPDEの法則に対するFokker–Planck方程式は、密度ではなく**測度**の方程式になる（§8.5）。

### 2.2 Q-Wiener過程とKarhunen–Loève展開

**定義2.4。** $Q$ を $U$ 上の対称・非負のトレース級作用素とする。フィルトレーション $(\mathcal F_t)$ に適合した $U$ 値過程 $W$ が **Q-Wiener過程**であるとは、(i) $W(0)=0$、(ii) 道が連続、(iii) $W(t)-W(s)$ が $\mathcal F_s$ と独立（$s<t$）、(iv) $W(t)-W(s)\sim N(0,(t-s)Q)$ を満たすことをいう。

**命題2.5（Karhunen–Loève展開）【証明】。** $Qe_k=q_ke_k$、$(\beta_k)$ を独立な標準Brown運動とすると

$$
W(t) = \sum_k\sqrt{q_k}\,\beta_k(t)\,e_k
$$

は $L^2(\Omega;C([0,T];U))$ で収束し、Q-Wiener過程を与える。とくに $E\Vert W(t)\Vert^2 = t\,\mathrm{Tr}\,Q$。

部分和を $W^N$ とする。$M<N$ に対し $W^N-W^M$ は有限次元の連続マルチンゲールなので、そのノルムは非負劣マルチンゲールであり、Doobの $L^2$ 最大不等式から

$$
E\sup_{t\le T}\Vert W^N(t)-W^M(t)\Vert^2\le4E\Vert W^N(T)-W^M(T)\Vert^2 = 4T\sum_{M<k\le N}q_k\to0 .
$$

よって $(W^N)$ は $L^2(\Omega;C([0,T];U))$ のCauchy列で、極限 $W$ は連続な道をもつ。増分の独立性とGauss性は部分和から引き継がれ、共分散は $E\langle W(t)-W(s),u\rangle\langle W(t)-W(s),v\rangle = (t-s)\sum_kq_k\langle u,e_k\rangle\langle v,e_k\rangle = (t-s)\langle Qu,v\rangle$。$\square$

逆に任意のQ-Wiener過程は、$\beta_k := q_k^{-1/2}\langle W,e_k\rangle$（$q_k>0$）としてこの形に書ける【引用】。

### 2.3 円筒Wiener過程

**定義2.6。** $U$ 上の**円筒Wiener過程**（形式的に $Q=I$）とは、確率変数族 $\{W_t(u):t\ge0,u\in U\}$ であって、$u$ について線形、各 $u$ について $t\mapsto W_t(u)$ が分散 $t\Vert u\Vert^2$ の $(\mathcal F_t)$-Brown運動、かつ $E[W_t(u)W_s(v)] = (t\wedge s)\langle u,v\rangle$ を満たすものをいう。

- §1.4より、**$L^2(D)$ 上の円筒Wiener過程と $[0,\infty)\times D$ 上の時空ホワイトノイズは同じもの**である（$W_t(\varphi) = W(1_{[0,t]}\otimes\varphi)$）。
- 円筒Wiener過程は $U$ 値の過程では**ない**。$\sum_k\beta_k(t)^2=\infty$ a.s.（補題2.2）だからである。
- Hilbert–Schmidtな埋め込み $J:U\to U_1$ を1つ選べば、$\sum_k\beta_k(t)Je_k$ は $U_1$ で収束し、$U_1$ 上の $JJ^*$-Wiener過程になる。例：$U=L^2(D)$、$U_1 = H^{-s}$（$\Vert u\Vert_{H^{-s}}^2 = \sum_k\lambda_k^{-s}\langle u,e_k\rangle^2$）。$\sum_k\lambda_k^{-s}<\infty$ となるのは、$\lambda_k\asymp k^{2/d}$（§4.3）より $s>d/2$ のとき。つまり空間ホワイトノイズの正則性は $-d/2$ 未満である。$U_1$ の選び方は一意でないが、確率積分は選び方によらない【引用】。

### 2.4 確率積分とItô等長

$U_0 := Q^{1/2}(U)$（Cameron–Martin空間）とし、被積分関数の空間を $L_2^0 := L_2(U_0,H)$、$\Vert\Phi\Vert_{L_2^0} := \Vert\Phi Q^{1/2}\Vert_{HS}$ とする。$Q=I$ なら $L_2^0 = L_2(U,H)$ である。

**補題2.7【証明】。** $\xi\sim N(0,Q)$（$U$ 値）、$T\in L(U,H)$ のとき $E\Vert T\xi\Vert^2 = \Vert TQ^{1/2}\Vert_{HS}^2 = \mathrm{Tr}(TQT^*)$。

$H$ の正規直交基底 $(f_i)$ をとると、$E\Vert T\xi\Vert^2 = \sum_iE\langle\xi,T^*f_i\rangle^2 = \sum_i\langle QT^*f_i,T^*f_i\rangle = \sum_i\Vert Q^{1/2}T^*f_i\Vert^2 = \Vert Q^{1/2}T^*\Vert_{HS}^2$。Hilbert–Schmidtノルムは共役で不変なので $=\Vert TQ^{1/2}\Vert_{HS}^2$。$\square$

**定理2.8（Itô等長）。** 【証明：単純過程の場合】$\Phi = \sum_j\Phi_j1_{(t_j,t_{j+1}]}$、各 $\Phi_j$ は $\mathcal F_{t_j}$-可測で有限個の値を $L(U,H)$ にとるとする。$\int_0^T\Phi\,dW := \sum_j\Phi_j\,(W(t_{j+1})-W(t_j))$ に対し

$$
E\Big\Vert\int_0^T\Phi\,dW\Big\Vert^2 = E\int_0^T\Vert\Phi(s)Q^{1/2}\Vert_{HS}^2\,ds .
$$

$\Delta_j := W(t_{j+1})-W(t_j)$ とおく。$i<j$ の交差項は、$\Phi_i\Delta_i$ と $\Phi_j$ が $\mathcal F_{t_j}$-可測、$\Delta_j$ が $\mathcal F_{t_j}$ と独立で平均0であることから $E\langle\Phi_i\Delta_i,\Phi_j\Delta_j\rangle=0$。対角項は、$\Phi_j$ の各値 $T$ ごとに事象 $\{\Phi_j=T\}\in\mathcal F_{t_j}$ 上で補題2.7を使って $E[\Vert\Phi_j\Delta_j\Vert^2\mid\mathcal F_{t_j}] = (t_{j+1}-t_j)\Vert\Phi_jQ^{1/2}\Vert_{HS}^2$。和をとればよい。$\square$

【引用】この等長性により、積分は $E\int_0^T\Vert\Phi Q^{1/2}\Vert_{HS}^2ds<\infty$ を満たす可予測な $L_2^0$ 値過程へ一意に拡張され、$t\mapsto\int_0^t\Phi\,dW$ は連続な2乗可積分 $H$ 値マルチンゲールになる。Burkholder–Davis–Gundy型不等式 $E\sup_{t\le T}\Vert\int_0^t\Phi\,dW\Vert^p\le C_pE(\int_0^T\Vert\Phi Q^{1/2}\Vert_{HS}^2ds)^{p/2}$ も成り立つ（Da Prato–Zabczyk 第4章）。

**円筒の場合。** $\int_0^T\Phi\,dW := \sum_k\int_0^T\Phi(s)e_k\,d\beta_k(s)$ と定めると、右辺が $L^2(\Omega;H)$ で収束する条件は $E\int_0^T\Vert\Phi(s)\Vert_{HS}^2ds<\infty$ である。**ノイズ自体は $U$ 値でなくても、被積分作用素がHilbert–Schmidtであれば積分は $H$ 値になる。** SPDEでは $\Phi(s) = S(t-s)$（熱半群）がこの平滑化の役を担う。どの次元でそれが可能かが§4の主題である。

**誤りやすい点。** 確率畳み込み $t\mapsto\int_0^tS(t-s)\Phi(s)\,dW(s)$ は被積分関数が $t$ に依存するので**マルチンゲールではない**。Doobの不等式やBDG不等式を直接は使えず、道の連続性や $\sup_t$ の評価には因数分解法（Da Prato–Kwapień–Zabczyk）などが要る【引用】。

## 3. 3つのアプローチ：半群・変分・確率場

モデル問題 $\partial_tu = \Delta u+f(u)+\sigma(u)\,\dot W$ に意味を与える流儀は3つある。**同じ方程式を別の言語で書いているだけの範囲と、片方でしか扱えない範囲がある。** PR8ではまず半群の流儀で線形方程式を完全に解き（§4）、その後で他の2つを「何が新たに扱えるようになるか」という観点で導入するのがよい。

### 3.1 半群アプローチ（Da Prato–Zabczyk）

SPDEを $H$ 上の発展方程式 $dX = (AX+F(X))\,dt+G(X)\,dW$ とみなす。$A$ は $C_0$ 半群 $S(t)$ の生成作用素。定数変化法の公式

$$
X(t) = S(t)X_0+\int_0^tS(t-s)F(X(s))\,ds+\int_0^tS(t-s)G(X(s))\,dW(s)
$$

を満たす可予測過程を **mild解** という。$X$ が $D(A)$ に入ることを要求しないのが要点である。半線形方程式（主要部が線形）と円筒ノイズに強く、不変測度・無限次元Kolmogorov方程式の理論と直結する。主要部が解に依存する準線形方程式は苦手。

### 3.2 変分アプローチ（Pardoux、Krylov–Rozovskii）

Gelfandの三つ組 $V\subset H\cong H^*\subset V^*$（$V$ は回帰的Banach空間で $H$ に稠密かつ連続に埋め込まれる）の上で、$A:V\to V^*$、$B:V\to L_2(U,H)$ に対し $dX = A(X)\,dt+B(X)\,dW$ を $V^*$ における積分等式として解く。【引用】$\alpha>1$ に対し、(H1) 半連続性（$\lambda\mapsto\langle A(u+\lambda v),w\rangle$ が連続）、(H2) 弱単調性 $2\langle A(u)-A(v),u-v\rangle+\Vert B(u)-B(v)\Vert_{L_2(U,H)}^2\le c\Vert u-v\Vert_H^2$、(H3) 強圧性 $2\langle A(v),v\rangle+\Vert B(v)\Vert_{L_2(U,H)}^2+c_2\Vert v\Vert_V^\alpha\le c_1\Vert v\Vert_H^2+f$、(H4) 増大度 $\Vert A(v)\Vert_{V^*}\le g+c_3\Vert v\Vert_V^{\alpha-1}$（$c_2>0$。$f\ge0$ は適合過程で $f\in L^1(\Omega\times[0,T])$、$g\in L^{\alpha/(\alpha-1)}(\Omega\times[0,T])$）のもとで、$X_0\in L^2(\Omega,\mathcal F_0;H)$ に対し解 $X\in L^\alpha(\Omega\times[0,T];V)\cap L^2(\Omega;C([0,T];H))$ が一意に存在する（Krylov–Rozovskii。仮定はLiu–Röckner 2010（arXiv:1005.0632）の付録に再録された形と照合した）。鍵は $\Vert X\Vert_H^2$ に対するItôの公式

$$
d\Vert X\Vert_H^2 = \big(2\langle A(X),X\rangle+\Vert B(X)\Vert_{L_2(U,H)}^2\big)\,dt+2\langle X,B(X)\,dW\rangle
$$

であり、決定論的PDEのエネルギー法がそのまま確率版になる。$p$-Laplacianや多孔質媒質方程式など、半群では扱えない準線形方程式に強い。

**適用限界（重要）。** $B(v)\in L_2(U,H)$ を要求するので、円筒ノイズに対する $B=I$ は入らない。実際 $V=H_0^1$、$H=L^2$ の三つ組では、時空ホワイトノイズ駆動の熱方程式の解は $d=1$ でも $V$ に入らない（§4.3より $E\Vert W_A(t)\Vert_{H^1}^2=\infty$）。三つ組を $V=L^2\subset H=H^{-1}\subset V^*=H^{-2}$ にずらせば、$d=1$ では $\sum_k\lambda_k^{-1}<\infty$ より $I\in L_2(L^2,H^{-1})$ となり線形方程式は扱えるが、一般の非線形項は $H^{-1}$ 上で単調にならない。

### 3.3 確率場アプローチ（Walsh）

$G_t(x,y)$ を熱方程式のGreen関数とし、$u(t,x)$ を点ごとの実数値確率変数として

$$
u(t,x) = \int_DG_t(x,y)u_0(y)\,dy+\int_0^t\!\!\int_DG_{t-s}(x,y)f(u(s,y))\,dy\,ds+\int_0^t\!\!\int_DG_{t-s}(x,y)\sigma(u(s,y))\,W(ds,dy)
$$

を満たす可予測な確率場を**確率場解**という。最後の項は、$M_t(B) := W([0,t]\times B)$ をマルチンゲール測度とみたWalshの確率積分で、可予測な $\phi$ に対する等長性 $E(\int_0^t\!\int_D\phi\,W(ds,dy))^2 = E\int_0^t\!\int_D\phi^2\,dy\,ds$ で定義される。点ごとの情報（Hölder連続性、モーメント、比較定理、間欠性）と乗法的ノイズ $\sigma(u)\dot W$ に強い。Green関数が関数でない場合（高次元の波動方程式）は拡張が必要（Dalang）。

### 3.4 一致する範囲

| 観点 | 半群 | 変分 | 確率場 |
|---|---|---|---|
| 解の見方 | $H$ 値過程 $X(t)$ | $V$ 値・$V^*$ での等式 | 実数値の場 $u(t,x)$ |
| 主要な道具 | 定数変化法、不動点、因数分解法 | エネルギー等式、単調性、Galerkin近似 | Green関数評価、マルチンゲール測度 |
| 得意 | 半線形、円筒ノイズ、不変測度 | 準線形、退化、非Lipschitzな単調項 | 乗法的ホワイトノイズ、点ごとの性質 |
| 不得意 | 準線形 | 時空ホワイトノイズ（$B=I$） | 抽象的な作用素、Green関数が特異な場合 |
| 代表文献 | Da Prato–Zabczyk | Liu–Röckner、Prévôt–Röckner | Walsh、Dalangほか |

一致についての事実：

1. 【証明】$g(s,\cdot)\in L^2(D)$ が可予測なら、作用素 $\Phi(s) = S(t-s)M_{g(s)}$（$M_g$ は $g$ の掛け算）は積分核 $G_{t-s}(x,y)g(s,y)$ をもつ積分作用素であり、積分作用素のHilbert–Schmidtノルムは核の $L^2$ ノルムに等しいから $\Vert\Phi(s)\Vert_{HS}^2 = \int\!\!\int G_{t-s}(x,y)^2g(s,y)^2\,dy\,dx$。両流儀の等長性は同じ量を与える。
2. 【引用】より一般に、Walshの積分とHilbert空間値の確率積分は共通の適用範囲で一致し、確率熱方程式（Lipschitz係数、$d=1$ の時空ホワイトノイズ）の確率場解 $u$ は $X(t) = u(t,\cdot)$ としてmild解になる（Dalang–Quer-Sardanyons）。
3. 【引用】$A$ が線形で強圧的、ノイズが $L_2(U,H)$ 値のとき、変分解は解析的弱解（§5）であり、mild解と一致する（Prévôt–Röckner 付録。要確認：該当箇所）。

## 4. 確率熱方程式の完全な扱い

### 4.1 設定とモード分解

$H=L^2(D)$、$A$ をDirichlet Laplacian、$W$ を $H$ 上の円筒Wiener過程とし、共分散 $Q$ は $A$ と同時対角化できる（$Qe_k=q_ke_k$、$q_k\ge0$）として

$$
dX = AX\,dt+Q^{1/2}\,dW,\qquad X(0)=x_0\in H
$$

を考える。$Q=I$（$q_k\equiv1$）が時空ホワイトノイズ駆動の方程式 $dX=AX\,dt+dW$ である。$H$ 値の可予測過程 $X$ が**（解析的）弱解**であるとは、任意の $\zeta\in D(A)$ に対し a.s. で

$$
\langle X(t),\zeta\rangle = \langle x_0,\zeta\rangle+\int_0^t\langle X(s),A\zeta\rangle\,ds+W_t(Q^{1/2}\zeta)\qquad(t\ge0)
$$

が成り立つことをいう。$\zeta=e_k$ ととると $x_k(t) := \langle X(t),e_k\rangle$ は

$$
dx_k = -\lambda_kx_k\,dt+\sqrt{q_k}\,d\beta_k
$$

を満たす。これは**互いに独立なOrnstein–Uhlenbeck過程**であり、PR4の結果から

$$
x_k(t) = e^{-\lambda_kt}x_k(0)+\sqrt{q_k}\int_0^te^{-\lambda_k(t-s)}\,d\beta_k(s),\qquad\mathrm{Var}\,x_k(t) = q_k\,\frac{1-e^{-2\lambda_kt}}{2\lambda_k}.
$$

したがって弱解が存在すれば座標は一意に決まり（一意性）、存在は「この座標の列が $\ell^2$ に入るか」という問題に帰着する。確率畳み込みは $W_A(t) = \sum_k\sqrt{q_k}\int_0^te^{-\lambda_k(t-s)}d\beta_k(s)\,e_k$ である。

### 4.2 確率畳み込みが定義できる条件

**定理4.1【証明：対角の場合】。** $t>0$ を固定する。次は同値である。

1. $\displaystyle\int_0^t\Vert S(s)Q^{1/2}\Vert_{HS}^2\,ds = \sum_kq_k\,\frac{1-e^{-2\lambda_kt}}{2\lambda_k}<\infty$。
2. $W_A(t)$ を定める級数が $L^2(\Omega;H)$ で収束する。
3. その部分和が $H$ で a.s. に収束する。

このとき $W_A(t)\sim N(0,Q_t)$、$Q_t = \int_0^tS(s)QS(s)^*ds$、$E\Vert W_A(t)\Vert^2 = \mathrm{Tr}\,Q_t$ であり、$X(t) = S(t)x_0+W_A(t)$ が唯一の弱解（かつmild解）である。1が成り立たなければ部分和のノルムは a.s. に発散し、$H$ 値の解は存在しない。

*証明。* 等式は $\Vert S(s)Q^{1/2}\Vert_{HS}^2 = \sum_kq_ke^{-2\lambda_ks}$ を項別積分したもの。各項は独立で平均0だから、部分和の $L^2(\Omega;H)$ ノルムの2乗は分散の部分和に等しく、1と2は同値。$v_k := \mathrm{Var}\langle W_A(t),e_k\rangle$ とおくと、補題2.2より $\sum_kv_k<\infty$ なら $\sum_k\langle W_A(t),e_k\rangle^2<\infty$ a.s.（1⇒3）、$\sum_kv_k=\infty$ なら $=\infty$ a.s.（1の否定⇒3の否定、かつ最後の主張）。弱解であることは4.1の計算を逆にたどればよい。$\square$

【引用】一般の（同時対角化できない）$A$、$Q$、$B\in L(U,H)$ でも、$\int_0^T\Vert S(s)BQ^{1/2}\Vert_{HS}^2ds<\infty$ が $W_A$ の存在の必要十分条件で、このとき弱解は一意で定数変化法の公式で与えられる（Da Prato–Zabczyk 第5章）。

### 4.3 次元の二分法：時空ホワイトノイズで関数値の解があるのは $d=1$ のみ

**定理4.2【証明】。** $D\subset\mathbb{R}^d$ を空でない有界開集合、$A$ をDirichlet Laplacian、$Q=I$ とする。任意の $t>0$ に対し

$$
\sum_k\frac{1-e^{-2\lambda_kt}}{2\lambda_k}<\infty\iff d=1 .
$$

したがって定理4.1より、時空ホワイトノイズ駆動の熱方程式が $L^2(D)$ 値の解をもつのは $d=1$ のときに限る。$d\ge2$ では $\Vert\sum_{k\le N}x_k(t)e_k\Vert_{L^2}\to\infty$ a.s. である。

*証明。*

**(a) $\sum_k1/\lambda_k$ への帰着。** $\lambda_k\to\infty$ なので、有限個を除くすべての $k$ で $2\lambda_kt\ge1$、このとき $1-e^{-1}\le1-e^{-2\lambda_kt}\le1$。除いた有限個の項は有限の正数。よって問題の級数の収束は $\sum_k1/\lambda_k<\infty$ と同値。

**(b) 立方体の場合。** $D=(0,\ell)^d$ では変数分離により固有値は $(\pi/\ell)^2\vert n\vert^2$、$n\in\mathbb{N}^d$（$\mathbb{N}=\{1,2,\dots\}$）で尽くされる。$d=1$ なら $\sum_n n^{-2}=\pi^2/6<\infty$。$d\ge2$ なら、$\max_in_i=m$ となる $n$ は $m^d-(m-1)^d\ge m^{d-1}$ 個あり、それらは $\vert n\vert^2\le dm^2$ を満たすから

$$
\sum_{n\in\mathbb{N}^d}\frac1{\vert n\vert^2}\ge\sum_{m\ge1}\frac{m^{d-1}}{dm^2} = \frac1d\sum_{m\ge1}m^{d-3}=\infty .
$$

**(c) 一般の領域。** Courant–Fischerのmin-max原理【引用】

$$
\lambda_k(D) = \min_{\substack{V\subset H_0^1(D)\\ \dim V=k}}\ \max_{u\in V\setminus\{0\}}\frac{\int_D\vert\nabla u\vert^2}{\int_Du^2}
$$

を使う。$D'\subset D$ なら、ゼロ拡張によって $H_0^1(D')\subset H_0^1(D)$ とみなせ、Rayleigh商は変わらないので、より広い族での最小である $\lambda_k(D)$ の方が小さい：$\lambda_k(D)\le\lambda_k(D')$（領域単調性）。$d\ge2$ のとき、$D$ は開集合なので立方体 $D'$ を含み、(b)より $\sum_k1/\lambda_k(D)\ge\sum_k1/\lambda_k(D')=\infty$。$d=1$ のとき、$D$ は有界なのである区間 $I\supset D$ があり、$\lambda_k(D)\ge\lambda_k(I)$ から $\sum_k1/\lambda_k(D)\le\sum_k1/\lambda_k(I)<\infty$。$\square$

**注意。**

- 証明には立方体との比較しか使っていない。固有値の漸近形そのものはWeylの法則【引用】$\lambda_k\sim4\pi^2\,(k/(\omega_d\vert D\vert))^{2/d}$（$\omega_d$ は単位球の体積）で与えられ、$\sum_kk^{-2/d}<\infty\iff d<2$ と読める。正方形 $(0,\pi)^2$ では $\lambda_k\sim4k/\pi$（§12で数値確認）。
- 別の見方【引用】：$\Vert S(s)\Vert_{HS}^2 = \mathrm{Tr}\,S(2s)\approx\vert D\vert\,(8\pi s)^{-d/2}$（$s\to0$、熱核の対角漸近）であり、これが $s=0$ で可積分なのは $d/2<1$ のときに限る。§6.2の評価と同じ量である。
- 発散の速さ：$d=2$ で対数的、$d=3$ で波数カットオフに比例（§12）。$d=2$ は「ぎりぎり関数でない」。
- **正則性の物差し。** $\Vert u\Vert_{H^s}^2 := \sum_k\lambda_k^s\langle u,e_k\rangle^2$ とすると、$E\Vert W_A(t)\Vert_{H^s}^2\asymp\sum_k\lambda_k^{s-1}$ であり、$\lambda_k\asymp k^{2/d}$ から、これが有限なのは $s<1-d/2$ のとき、かつそのときに限る（§1.5の勘定の厳密版）。$d\ge2$ でも解は超関数値（$H^{-s}$、$s>d/2-1$）の過程としては存在する。
- **有色ノイズによる回避。** $Q=(-A)^{-\gamma}$ なら条件は $\sum_k\lambda_k^{-1-\gamma}<\infty\iff\gamma>d/2-1$。空間相関をもつノイズなら高次元でも関数値の解がある。

### 4.4 $d=1$ の正則性：時間 $1/4$ 未満、空間 $1/2$ 未満

$D=(0,\pi)$、$Q=I$、$x_0=0$ とし、$u(t,x) := \sum_kx_k(t)e_k(x)$ とおく。各 $(t,x)$ で $\sum_ke_k(x)^2\,\mathrm{Var}\,x_k(t)\le\frac2\pi\sum_k\frac1{2k^2}<\infty$ なので級数は $L^2(\Omega)$ で収束し、$u$ は平均0のGauss確率場である。

**補題4.3（Green関数の固有関数展開）【証明】。** $x,y\in[0,\pi]$ に対し

$$
\sum_{k\ge1}\frac{e_k(x)e_k(y)}{k^2} = G(x,y) := \frac{\min(x,y)\,(\pi-\max(x,y))}{\pi}.
$$

$G(\cdot,y)$ は $-g''=\delta_y$、$g(0)=g(\pi)=0$ の解（折れ線）であり、2回の部分積分で $\langle G(\cdot,y),e_k\rangle = e_k(y)/k^2$ がわかる。左辺の級数は $\sum_kk^{-2}<\infty$ により一様絶対収束して連続関数を定め、$G(\cdot,y)$ と同じFourier正弦係数をもつので両者は一致する。$\square$

**定理4.4（増分の2次モーメント）【証明】。** 任意の $t\ge0$、$h>0$、$x,y\in[0,\pi]$ に対し

$$
\begin{align*}
E\vert u(t,x)-u(t,y)\vert^2&\le\frac{\vert x-y\vert}2-\frac{\vert x-y\vert^2}{2\pi}\le\frac{\vert x-y\vert}2,\\
E\vert u(t+h,x)-u(t,x)\vert^2&\le\frac2\pi\sum_{k\ge1}\frac{1-e^{-k^2h}}{k^2}\le2\sqrt{\frac h\pi}.
\end{align*}
$$

*証明（空間）。* モードの独立性から $E\vert u(t,x)-u(t,y)\vert^2 = \sum_k\frac{1-e^{-2k^2t}}{2k^2}(e_k(x)-e_k(y))^2\le\sum_k\frac{(e_k(x)-e_k(y))^2}{2k^2}$。補題4.3より右辺は $\tfrac12[G(x,x)+G(y,y)-2G(x,y)]$ で、$x<y$ として計算すると

$$
\frac{x(\pi-x)+y(\pi-y)-2x(\pi-y)}{2\pi} = \frac{\pi(y-x)-(y-x)^2}{2\pi}.
$$

*証明（時間）。* $a_k := e^{-k^2h}$ とおく。$x_k(t+h)-x_k(t) = (a_k-1)x_k(t)+\int_t^{t+h}e^{-k^2(t+h-s)}d\beta_k(s)$ で、2項は独立だから

$$
\mathrm{Var}\big(x_k(t+h)-x_k(t)\big) = (1-a_k)^2\,\frac{1-e^{-2k^2t}}{2k^2}+\frac{1-a_k^2}{2k^2}\le\frac{(1-a_k)^2+(1-a_k^2)}{2k^2} = \frac{1-a_k}{k^2}.
$$

$e_k(x)^2\le2/\pi$ を掛けて和をとれば第1の不等式。次に $g(s) := (1-e^{-s})/s$ は $g'(s) = (e^{-s}(1+s)-1)/s^2<0$ より単調減少なので、$k\mapsto(1-e^{-k^2h})/k^2 = h\,g(k^2h)$ も単調減少であり、和は積分で抑えられる：

$$
\sum_{k\ge1}\frac{1-e^{-k^2h}}{k^2}\le\int_0^\infty\frac{1-e^{-\xi^2h}}{\xi^2}\,d\xi = \sqrt h\int_0^\infty\frac{1-e^{-y^2}}{y^2}\,dy = \sqrt{\pi h}.
$$

最後の積分は部分積分で $\big[-(1-e^{-y^2})/y\big]_0^\infty+\int_0^\infty2e^{-y^2}dy = \sqrt\pi$。$\square$

**系4.5（Hölder連続性）。** $u$ は、時間について任意の $\alpha<1/4$、空間について任意の $\beta<1/2$ のHölder連続性をもつ変形を $[0,T]\times[0,\pi]$ 上にもつ。

*導出。* 増分はGaussなので $E\vert Z\vert^{2m} = (2m-1)!!\,(EZ^2)^m$。定理4.4と三角不等式から $E\vert u(t,x)-u(s,y)\vert^{2m}\le C_m(\vert t-s\vert^{1/4}+\vert x-y\vert^{1/2})^{2m}$。非等方型のKolmogorov連続性定理【引用】（指数 $(\alpha_1,\alpha_2)=(1/4,1/2)$ に対し $2m>1/\alpha_1+1/\alpha_2=6$ なら、各変数について $\gamma\alpha_i$ 次、$\gamma<1-6/(2m)$ のHölder連続な変形がある）を $m\to\infty$ で使う。$\square$

**指数は最良である。** 定常解では $E\vert u(t+h,x)-u(t,x)\vert^2 = \sum_ke_k(x)^2(1-e^{-k^2h})/k^2$ で、$x=\pi/2$ では $h\to0$ で $\sqrt{h/\pi}\,(1+o(1))$（§12で数値確認。内点一般でも同じ主要項になる【形式的導出】）。つまり時間方向は「Hurst指数 $1/4$ の分数Brown運動」程度の粗さで、4次変分が有限・2次変分は無限大である【引用】（Swanson）。空間方向は次項のとおりBrown運動と同じ粗さ。**時間方向の粗さが通常のSDE（$1/2$ 未満）より悪いことは、§9の数値解法の収束次数 $1/4$ に直結する。**

### 4.5 不変測度

**定理4.6【証明】。** $D=(0,\pi)$、$Q=I$ とする。$\mu := N(0,(-2A)^{-1})$ は $dX=AX\,dt+dW$ の唯一の不変確率測度であり、任意の初期値 $x_0\in H$ に対し $X(t)$ の法則は $\mu$ に弱収束する。$\mu$ は**Brown橋の $1/\sqrt2$ 倍**の法則に等しい。

*証明。* $(-2A)^{-1}$ の固有値は $1/(2k^2)$ でトレース級（$\mathrm{Tr}=\pi^2/12$）だから $\mu$ は $H$ 上の測度として存在する（命題2.1）。$X(0)\sim\mu$ を $W$ と独立にとれば各モードは定常OU過程で、$X(t)\sim\mu$（不変性）。任意の $x_0$ に対し $X(t)$ は $S(t)x_0+\sum_k\sqrt{(1-e^{-2k^2t})/(2k^2)}\,\xi_ke_k$（$\xi_k$ は独立標準正規）と同分布で、これは $L^2(\Omega;H)$ で $\sum_k(2k^2)^{-1/2}\xi_ke_k\sim\mu$ に収束するから、法則は弱収束する。$\nu$ が不変なら、有界連続な $\varphi$ に対し $\int\varphi\,d\nu = \int P_t\varphi\,d\nu\to\int\varphi\,d\mu$（各点収束 $P_t\varphi(x)\to\int\varphi\,d\mu$ と有界収束定理）となり $\nu=\mu$。共分散核は補題4.3より $\frac12G(x,y)$ で、$G$ は $[0,\pi]$ 上のBrown橋の共分散だから最後の主張を得る。$\square$

さらに、同じノイズで駆動した2つの解は $\Vert X^x(t)-X^y(t)\Vert = \Vert S(t)(x-y)\Vert\le e^{-\lambda_1t}\Vert x-y\Vert$ を満たす（収束は指数的）。

**反例・適用限界（定常分布を無理に導かないこと）。**

- **全直線 $D=\mathbb{R}$。** $E\,u(t,x)^2 = \int_0^t\!\int_{\mathbb{R}}G_s(x-y)^2dy\,ds = \int_0^t(8\pi s)^{-1/2}ds = \sqrt{t/(2\pi)}\to\infty$。関数値の不変確率測度は存在しない（空間増分の法則だけが定常化する）。
- **Neumann条件・周期境界条件。** 零固有値のモードは純粋なBrown運動になり、不変確率測度は存在しない。質量項 $-mu$ を加えるか、零モードを除いた空間で考える必要がある。
- **$d\ge2$。** $(-2A)^{-1}$ はトレース級でなく、$N(0,(-2A)^{-1})$ は $L^2(D)$ 上の測度ではない。負のSobolev空間上の測度（Gauss自由場に対応）としてのみ意味をもつ。

### 4.6 一般係数の公式と、無限次元特有の特異性

$du = \theta\,\partial_x^2u\,dt+\sigma\,dW$（$(0,L)$ 上、Dirichlet条件、$\theta,\sigma>0$）では、モードは $dx_k = -\theta\lambda_kx_k\,dt+\sigma\,d\beta_k$ で、

| 量 | 公式 |
|---|---|
| モードの定常分散 | $\sigma^2/(2\theta\lambda_k)$、$\lambda_k=(k\pi/L)^2$ |
| 定常共分散 | $\dfrac{\sigma^2}{2\theta}\cdot\dfrac{\min(x,y)\,(L-\max(x,y))}{L}$ |
| 空間増分（定常） | $E\vert u(x+\delta)-u(x)\vert^2 = \dfrac{\sigma^2}{2\theta}\Big(\delta-\dfrac{\delta^2}L\Big)$ |
| 時間増分（定常、内点、$h\to0$ の主要項） | $E\vert u(t+h,x)-u(t,x)\vert^2\approx\sigma^2\sqrt{h/(\pi\theta)}$ |

**注意（統計的に重要）。** 無限次元では $N(0,Q)$ と $N(0,cQ)$（$c\ne1$）は**互いに特異**である【証明】：$x_k\sim N(0,cq_k)$ 独立のとき大数の強法則から $\frac1N\sum_{k\le N}x_k^2/q_k\to c$ a.s. であり、この極限値で2つの測度の台が分離される。帰結として、上の方程式のある1時刻の空間プロファイルを連続に観測すれば、$\sigma^2/\theta$ は「推定」ではなく誤差なしに**同定**される（空間方向の2次変分が $\frac{\sigma^2}{2\theta}\times$ 区間長）。有限次元SDEで拡散係数が道の2次変分から同定されるのと同じ現象が、空間方向にも現れる（§10.3、PR9）。

## 5. 解の概念：2つの軸

SPDEの「強解・弱解」は、**解析的な意味**（空間変数についてどこまで微分できるか）と**確率論的な意味**（確率空間とノイズが与えられているか）の2つの軸で独立に使われる。論文の題名の「strong solution」がどちらを指すかは文脈でしか分からない。PR8では必ず「解析的に○○、確率論的に○○」と2語で書くこと。

### 5.1 解析的な軸

$dX = (AX+F(X))\,dt+G(X)\,dW$、$X(0)=X_0$ に対し、

- **解析的強解**：$X(t)\in D(A)$（a.e. $t$）、$\int_0^T\Vert AX(s)\Vert ds<\infty$ a.s. で、$H$ における等式 $X(t) = X_0+\int_0^t(AX+F(X))\,ds+\int_0^tG(X)\,dW$ が成り立つ。
- **解析的弱解**：任意の $\zeta\in D(A^*)$ に対し $\langle X(t),\zeta\rangle = \langle X_0,\zeta\rangle+\int_0^t\big(\langle X,A^*\zeta\rangle+\langle F(X),\zeta\rangle\big)ds+\int_0^t\langle G(X)\,dW,\zeta\rangle$。
- **mild解**：§3.1の定数変化法の公式を満たす。

【引用】適切な可積分性のもとで 強 ⟹ 弱 ⟺ mild（Da Prato–Zabczyk 第5〜6章）。線形・対角の場合の 弱 ⟺ mild は§4.1で証明した。逆向きの mild ⟹ 強 は一般に成り立たない。

**反例【証明】。** $d=1$ の時空ホワイトノイズ駆動の熱方程式には解析的強解がない。$D(A)=H^2\cap H_0^1$ だが、$s\ge1/2$ では $\sum_k\lambda_k^s\,\mathrm{Var}\,x_k(t)\asymp\sum_kk^{2s-2}=\infty$ なので、補題2.2より $\Vert X(t)\Vert_{H^s}=\infty$ a.s.、とくに $X(t)\notin D(A)$。そもそも円筒ノイズでは $\int_0^tdW$ が $H$ 値でないので、強解の等式自体が $H$ で意味をもたない。SPDEでは解析的強解はむしろ例外であり、**mild解（＝解析的弱解）が標準の解の概念**である。

### 5.2 確率論的な軸

- **確率論的強解**：フィルトレーションつき確率空間と $W$ を先に与え、その上で $W$ に適合した解を作る。
- **確率論的弱解（マルチンゲール解）**：確率空間・フィルトレーション・$W$・$X$ の組全体を解とみなす。

対応する一意性は、道ごとの一意性と法則の一意性である。「弱存在＋道ごとの一意性 ⟹ 強存在」というYamada–Watanabeの定理は無限次元でも成り立つ【引用】（Ondreját、Röckner–Schmuland–Zhang）。

### 5.3 組合せの例

| 方程式・設定 | 確率論的 | 解析的 |
|---|---|---|
| Lipschitz係数の半線形方程式（定理6.1、6.3） | 強 | mild（＝弱） |
| 変分解（§3.2） | 強 | 弱（$V^*$ での等式） |
| 3次元確率Navier–Stokes方程式のマルチンゲール解 | 弱 | 弱 |
| トレース級ノイズで初期値・係数が十分滑らかな線形方程式 | 強 | 強（例外的） |

さらに、数値解析の「強収束・弱収束」（道の誤差か、分布の汎関数の誤差か）、関数解析の「弱収束」、決定論的PDEの「弱解」は、いずれも別の概念である。用語集（YAML）では `strong solution (analytic)` と `strong solution (probabilistic)` を別項目として登録することを勧める。

## 6. 非線形方程式

### 6.1 Lipschitz非線形項・トレース級ノイズ

**定理6.1【証明：$p=2$ の存在と一意性】。** $A$ は $H$ 上の $C_0$ 半群 $S(t)$ を生成し、$F:H\to H$、$G:H\to L_2^0$ は $\Vert F(x)-F(y)\Vert+\Vert G(x)-G(y)\Vert_{L_2^0}\le L\Vert x-y\Vert$ を満たすとする。$E\Vert X_0\Vert^2<\infty$（$X_0$ は $\mathcal F_0$-可測）なら、$\sup_{t\le T}E\Vert X(t)\Vert^2<\infty$ を満たす可予測過程の中にmild解がただ1つ存在する。

*証明。* $M := \sup_{t\le T}\Vert S(t)\Vert$ とし、可予測過程の空間に重みつきノルム $\Vert X\Vert_\lambda^2 := \sup_{t\le T}e^{-\lambda t}E\Vert X(t)\Vert^2$ を入れる（完備）。$\mathcal K(X)(t)$ をmild解の式の右辺とする。$(a+b)^2\le2a^2+2b^2$、Bochner積分に対するCauchy–Schwarzの不等式、Itô等長（定理2.8）と $\Vert ST\Vert_{HS}\le\Vert S\Vert\,\Vert T\Vert_{HS}$ から

$$
\begin{align*}
E\Vert\mathcal K(X)(t)-\mathcal K(Y)(t)\Vert^2&\le2t\int_0^tM^2L^2E\Vert X-Y\Vert^2ds+2\int_0^tM^2L^2E\Vert X-Y\Vert^2ds\\
&=2M^2L^2(t+1)\int_0^tE\Vert X(s)-Y(s)\Vert^2ds .
\end{align*}
$$

両辺に $e^{-\lambda t}$ を掛け、$\int_0^te^{-\lambda(t-s)}\,e^{-\lambda s}E\Vert X(s)-Y(s)\Vert^2ds\le\lambda^{-1}\Vert X-Y\Vert_\lambda^2$ を使うと $\Vert\mathcal K(X)-\mathcal K(Y)\Vert_\lambda^2\le2M^2L^2(T+1)\lambda^{-1}\Vert X-Y\Vert_\lambda^2$。$\lambda$ を大きくとれば縮小写像になる。同じ評価（Lipschitz性から従う線形増大度を使う）で $\mathcal K$ はこの空間をそれ自身に写す。Banachの不動点定理より結論を得る（$\mathcal K(X)$ の可予測性は【引用】）。$\square$

【引用】道の連続な変形の存在と $E\sup_t\Vert X(t)\Vert^p<\infty$ は因数分解法による（Da Prato–Zabczyk 第7章）。

### 6.2 乗法的な時空ホワイトノイズ（$d=1$、Itô–Walsh）

$\partial_tu = \partial_x^2u+f(u)+\sigma(u)\,\dot W$ では $G(u)=M_{\sigma(u)}$（掛け算作用素）で、これはHilbert–Schmidtでないから定理6.1は使えない。しかし半群と合成すればHilbert–Schmidtになる。

**補題6.2【証明。熱核の比較は引用】。** $D=(0,\pi)$、$g\in L^2(D)$、$t>0$ とする。積分核 $G_t(x,y)g(y)$ の定める作用素 $S(t)M_g$ は

$$
\Vert S(t)M_g\Vert_{HS}^2 = \int_Dg(y)^2\,G_{2t}(y,y)\,dy\le(8\pi t)^{-1/2}\,\Vert g\Vert^2
$$

を満たす。実際、左辺は核の $L^2$ ノルムの2乗 $\int\!\!\int G_t(x,y)^2g(y)^2dx\,dy$ で、対称性と半群性から $\int G_t(y,x)G_t(x,y)\,dx = G_{2t}(y,y)$。Dirichlet熱核は全空間の熱核以下なので【引用】$G_{2t}(y,y)\le(4\pi\cdot2t)^{-1/2}$。$\square$

**定理6.3【証明：定理6.1の修正】。** $d=1$、$f,\sigma:\mathbb{R}\to\mathbb{R}$ が大域的Lipschitz（定数 $L$）なら、mild解が一意に存在する。

*証明の要点。* ノイズ項の差は補題6.2とItô等長から

$$
E\Big\Vert\int_0^tS(t-s)M_{\sigma(X(s))-\sigma(Y(s))}\,dW(s)\Big\Vert^2\le L^2\int_0^t(8\pi(t-s))^{-1/2}E\Vert X(s)-Y(s)\Vert^2ds .
$$

重み $e^{-\lambda t}$ を掛けると右辺は $L^2\Vert X-Y\Vert_\lambda^2\int_0^\infty(8\pi r)^{-1/2}e^{-\lambda r}dr = L^2(8\lambda)^{-1/2}\Vert X-Y\Vert_\lambda^2$ 以下で、$\lambda\to\infty$ で縮小定数が0に向かう。残りは定理6.1と同じ。$\square$

**なぜ $d\ge2$ で破綻するか。** $G_{2t}(y,y)\approx(8\pi t)^{-d/2}$ は $d\ge2$ で $t=0$ において可積分でない。§4.3と同じ障害である。

**誤りやすい点（Itô型かStratonovich型か）。** 時空ホワイトノイズの乗法的ノイズでは、Stratonovich補正項が形式的に $\tfrac12\sigma\sigma'(u)\cdot\delta(0)$ と無限大になる。直接意味をもつのはItô–Walsh型だけであり、滑らかなノイズで近似して極限をとる（Wong–Zakai型）場合は発散する補正項を引く必要がある【引用】（Hairer–Pardoux）。トレース級ノイズなら補正は有限で、有限次元と同様に変換できる。物理の文献の「$\sigma(u)\xi$」がどちらの解釈かは、必ず確認すること。

### 6.3 確率反応拡散方程式（Allen–Cahn型）

$$
du = (\partial_x^2u+u-u^3)\,dt+dW\qquad(d=1,\ \text{Dirichlet条件})
$$

$f(u)=u-u^3$ は大域的Lipschitzでないが、片側Lipschitz条件 $(f(a)-f(b))(a-b)\le(a-b)^2$ を満たす。【引用】$Y := X-W_A$ とおくと $Y$ は道ごとのランダム係数PDE $\partial_tY = \partial_x^2Y+f(Y+W_A)$ を満たし、$W_A$ が $(t,x)$ について連続（系4.5。ここで $d=1$ が効く）なので右辺は意味をもつ。Youngの不等式による $f(y+w)\,y\le-\tfrac12y^4+C(1+w^4)$ からエネルギー評価 $\tfrac12\tfrac d{dt}\Vert Y\Vert^2\le-\Vert\partial_xY\Vert^2+C\int(1+W_A^4)\,dx$ が得られ、解は時間大域的に存在する（Da Prato–Zabczyk 第7章の散逸的な系の理論）。

**勾配構造と不変測度。** $\mathcal E(u) := \int_0^\pi\big(\tfrac12\vert\partial_xu\vert^2+V(u)\big)dx$、$V(u) = \tfrac{u^4}4-\tfrac{u^2}2$ とすると方程式は $du = -\frac{\delta\mathcal E}{\delta u}\,dt+dW$ と書ける。不変測度は

$$
\nu(du) = \frac1Z\exp\Big(-2\int_0^\pi V(u(x))\,dx\Big)\,\mu(du),\qquad\mu = N(0,(-2A)^{-1})
$$

である【引用】（Da Prato–Zabczyk『Ergodicity for Infinite Dimensional Systems』）。$\mu$-a.s. に $u$ は連続で $V$ は下に有界だから、右辺は確率測度として意味をもつ。形式的には「$\nu\propto e^{-2\mathcal E(u)}\mathcal Du$」だが、$\mathcal Du$（Lebesgue測度）は存在せず（系2.3）、勾配エネルギーの部分をGauss測度 $\mu$ に吸収して初めて意味がつく。

- **係数2の由来【証明：Galerkin近似の段階】。** $N$ モードに射影した系は $\mathbb{R}^N$ 上の勾配系 $dx = -\nabla E_N(x)\,dt+d\beta$ で、$L^* = \nabla\cdot(\nabla E_N\,\cdot)+\tfrac12\Delta$ に対し $L^*e^{-2E_N} = \nabla\cdot(\nabla E_N\,e^{-2E_N}-\nabla E_N\,e^{-2E_N})=0$。一般に $du = -\frac{\delta\mathcal E}{\delta u}dt+\sqrt{2D}\,dW$ なら $\nu\propto e^{-\mathcal E/D}$ で、本ノートの規約は $D=1/2$ に当たる（この $D$ は拡散係数 $a/2$ で、領域の $D$ とは別。小ノイズの規約 $\sqrt\varepsilon\,dW$ とは $\varepsilon=2D$、ここでは $\varepsilon=1$）。§12でこの係数を数値的に確認した。
- **地形の言葉との接続。** これは有限次元の勾配系のGibbs分布 $e^{-U/D}$ の無限次元版であり、「ポテンシャル地形」はエネルギー汎関数 $\mathcal E$ になる。準安定状態間の遷移（核生成）のKramers型公式と、無限次元のFreidlin–Wentzell理論が対応する【引用】（Faris–Jona-Lasinio）。非勾配系（一般の反応拡散系）では、有限次元と同じく準ポテンシャルは $\mathcal E$ のような閉じた形をもたない。

### 6.4 $d\ge2$ の時空ホワイトノイズ：繰り込みが必要になる

$d\ge2$ では $W_A$ が関数でない（定理4.2）ので、$u=W_A+v$ と分解したとき $u^3$ が定義できない。ノイズを波数 $N$ で切断して $u_N$ を作ると、$C_N := E[W_{A,N}(t,x)^2]\to\infty$ であり、2次元トーラス（一辺 $2\pi$）・定常（零モードを除くか、質量項を加える）・本ノートの規約では主要項が

$$
C_N\sim\frac1{4\pi}\log N
$$

となる【形式的導出】（$\sum_{0<\vert k\vert\le N}\frac1{2\vert k\vert^2}\cdot\frac1{(2\pi)^2}$ と $\sum_{0<\vert k\vert\le N}\vert k\vert^{-2}\sim2\pi\log N$。後者は§12で数値確認）。【引用】このとき次が知られている。

- **$d=2$（Da Prato–Debussche）。** Wickべき $:W_A^2: = \lim(W_{A,N}^2-C_N)$、$:W_A^3: = \lim(W_{A,N}^3-3C_NW_{A,N})$ は負の正則性の超関数として収束する。非線形項を $u_N^3-3C_Nu_N$ に置き換えた方程式の解は $N\to\infty$ で非自明な極限に収束し、残差 $v=u-W_A$ は正の正則性をもつ関数として、通常の意味でPDEを満たす。繰り込みをしないと極限は自明になる（Hairer–Ryser–Weber）。
- **$d=3$。** $W_A$ の正則性が $-\tfrac12$ 未満になり、上の分解1回では積が定義できない。regularity structures（Hairer）やparacontrolled distributions（Gubinelli–Imkeller–Perkowski）が必要になる。本シリーズでは名称と位置づけのみ扱う。
- **$d\ge4$。** 劣臨界でなくなり、これらの理論の適用範囲外。

**学習者への要点。** 「ノイズをホワイトノイズにする極限」と「非線形項」は $d\ge2$ では可換でない。空間2次元以上の確率的反応拡散モデルでは、ノイズの相関長（または格子間隔）がモデルのパラメータとして残り、それを0に飛ばした普遍的なモデルは素朴には存在しない。§10.2のRDMEの格子極限の問題と同根である。

### 6.5 有色ノイズによる回避

空間相関のあるノイズ（$Q$ がトレース級、あるいは§4.3の $Q=(-A)^{-\gamma}$、$\gamma>d/2-1$）なら $W_A$ は関数値になり、定理6.1の枠組みが任意の次元で使える。$\mathbb{R}^d$ 上の空間的に一様なノイズ（スペクトル測度 $\mu$）に対しては、**Dalangの条件** $\int_{\mathbb{R}^d}\frac{\mu(d\xi)}{1+\vert\xi\vert^2}<\infty$ が確率場解の存在の必要十分条件である【引用】。ホワイトノイズ（$\mu$ がLebesgue測度）ではこれは $d=1$ と同値で、定理4.2と整合する。Riesz核 $\vert x\vert^{-\beta}$ では $0<\beta<\min(d,2)$。

## 7. 他の代表的SPDE：波動・Navier–Stokes・KPZ（位置づけのみ）

この節の主張は、明記したものを除きすべて【引用】である。

### 7.1 確率波動方程式

$\partial_t^2u = \Delta u+\dot W$ をモード分解すると $\ddot x_k+\lambda_kx_k = \dot\beta_k$、零初期値で $x_k(t) = \int_0^t\frac{\sin(\sqrt{\lambda_k}(t-s))}{\sqrt{\lambda_k}}\,d\beta_k(s)$ となり、【証明：直接計算】

$$
\mathrm{Var}\,x_k(t) = \frac t{2\lambda_k}-\frac{\sin(2\sqrt{\lambda_k}\,t)}{4\lambda_k^{3/2}} .
$$

関数値の解の条件は熱方程式と同じ $\sum_k1/\lambda_k<\infty$、すなわち $d=1$ である。ただし散逸がないので分散は $t$ に比例して増え、不変測度はない。平滑化もないので、$d=1$ の解は時間・空間とも $1/2$ 未満のHölder連続性をもつ（熱方程式の時間 $1/4$ とは異なる）。$d\ge2$ では基本解の特異性が強くなり（$d=2$ で2乗可積分でない関数、$d=3$ で測度、$d\ge4$ で超関数）、空間相関のあるノイズと、$d\ge3$ ではWalshの積分の拡張が必要で、条件は熱方程式と同じDalangの条件になる。

### 7.2 確率Navier–Stokes方程式

- **確立：2次元。** 加法的ノイズのもとで解析的弱解が時間大域的に一意に存在する。不変測度の一意性（エルゴード性）は、非退化ノイズに対してFlandoli–Maslowski、少数のモードしか駆動しない退化ノイズに対してHairer–Mattingly（漸近的強Feller性）が示した。
- **部分的：3次元。** マルチンゲール解（確率論的にも解析的にも弱）の存在は知られている（Flandoli–Gątarek）。道ごとの一意性は決定論的な場合と同じく**未解決**。Markov選択の構成、凸積分による「法則の非一意性」の結果（Hofmanová–Zhu–Zhu）がある。ノイズが一意性を回復するかどうかも未解決。

### 7.3 KPZ方程式

$\partial_th = \nu\,\partial_x^2h+\tfrac\lambda2(\partial_xh)^2+\sqrt D\,\xi$（$d=1$、$\xi$ は時空ホワイトノイズ）。線形部分（Edwards–Wilkinson方程式＝確率熱方程式）の解は空間について $1/2$ 未満の正則性しかないので、$\partial_xh$ は超関数であり $(\partial_xh)^2$ は定義できない。

【形式的導出】$Z := \exp(\tfrac\lambda{2\nu}h)$（Cole–Hopf変換）とおくと、滑らかな $h$ に対しては $\partial_tZ-\nu\,\partial_x^2Z = \tfrac\lambda{2\nu}Z\,\big(\partial_th-\nu\,\partial_x^2h-\tfrac\lambda2(\partial_xh)^2\big)$ が成り立つ（§12でSymPyにより確認）ので、$Z$ は乗法的ノイズの確率熱方程式 $\partial_tZ = \nu\,\partial_x^2Z+\tfrac{\lambda\sqrt D}{2\nu}Z\,\xi$ を形式的に満たす。こちらは定理6.3の型でItô–Walshの意味で適切であり、正の初期値に対して $Z>0$（Mueller）なので $h := \tfrac{2\nu}\lambda\log Z$ が定義できる（**Cole–Hopf解**、Bertini–Giacomin）。Itôの公式の2次の項は $\delta(0)$ に比例する無限大の定数になり、Cole–Hopf解が満たすのは「$(\partial_xh)^2-\infty$」という繰り込まれたKPZ方程式である。方程式そのものに直接意味を与えたのがHairer（2013）である。スケーリング指数（ゆらぎ $t^{1/3}$、相関長 $t^{2/3}$）とTracy–Widom型のゆらぎは厳密に示されている（Amir–Corwin–Quastel、Sasamoto–Spohn）。$d\ge2$ のKPZ方程式は臨界または超臨界で、一般論は未確立。

## 8. 決定論的PDEとの関係の整理

> [!warning] ユーザー確認事項
> Issue本文の「DPDE等との関係」の略語 DPDE の意味は確定できなかった。本ノートでは「決定論的PDE（deterministic PDE）」と解釈して書いている。他の候補として、遅延偏微分方程式（delay PDE）、散逸粒子動力学（DPD: dissipative particle dynamics）がありうる。意図が異なる場合はこの節の追補が必要である。

### 8.1 基本の区別

**Fokker–Planck方程式は「法則」の決定論的PDEであり、SPDEは「確率場そのもの」の方程式である。** 有限次元SDEの密度 $p(t,x)$ は $\omega$ に依存せず、$\partial_tp=L^*p$ にノイズ項はない。FP型の方程式にノイズ項が付くのは、(a) 有限個の粒子の経験測度を見るとき（§8.2）、(b) 一部のノイズで条件付けた分布を見るとき（§8.3、§8.4）に限られる。逆にSPDEの解の法則は、無限次元空間上の決定論的な方程式に従う（§8.5）。

| 対象 | 未知量 | 方程式の種類 | ノイズの入り方 |
|---|---|---|---|
| SDEの法則 | 密度 $p(t,x)$ | 決定論的・線形PDE（FP） | なし |
| 平均場SDEの法則 | 密度 $p(t,x)$ | 決定論的・非線形PDE（McKean–Vlasov） | なし |
| 有限 $N$ 粒子の経験測度 | 測度 $\mu_t^N$ | 形式的SPDE（Dean–Kawasaki） | 保存型、強度 $N^{-1/2}$ |
| 共通ノイズつき平均場系 | 条件付き密度 | SPDE（確率FP） | 有限次元、輸送型 |
| フィルタリング | 条件付き密度 | SPDE（Zakai） | 観測過程、乗法型 |
| SPDEの法則 | $H$ 上の測度 | 無限次元の決定論的方程式 | なし |

### 8.2 粒子系：経験測度、McKean–Vlasov方程式、Dean–Kawasaki方程式

$N$ 粒子系 $dX^i = b(X^i,\mu_t^N)\,dt+\sigma\,dW^i$（$\sigma>0$ は定数、$W^i$ は独立）、経験測度 $\mu_t^N := \frac1N\sum_i\delta_{X_t^i}$ を考える。

【証明：Itôの公式】$\varphi\in C_b^2$ に対し

$$
d\langle\mu_t^N,\varphi\rangle = \Big\langle\mu_t^N,\ b(\cdot,\mu_t^N)\cdot\nabla\varphi+\frac{\sigma^2}2\Delta\varphi\Big\rangle dt+dM_t^\varphi,\qquad[M^\varphi]_t = \frac{\sigma^2}N\int_0^t\langle\mu_s^N,\vert\nabla\varphi\vert^2\rangle\,ds .
$$

ここで $M_t^\varphi = \frac\sigma N\sum_i\int_0^t\nabla\varphi(X_s^i)\cdot dW_s^i$。$E\vert M_t^\varphi\vert^2\le\sigma^2t\Vert\nabla\varphi\Vert_\infty^2/N\to0$ なので、$\mu^N$ の極限 $\mu$ が存在して $b(\cdot,\mu_t^N)\to b(\cdot,\mu_t)$ が局所一様に成り立てば（$b$ は連続とし、試験関数は $\varphi\in C_c^2$ に限る。非有界な $b$ と $C_b^2$ の関数の積では極限を移せるとは限らない）、極限は決定論的な非線形FP方程式（McKean–Vlasov方程式）

$$
\partial_t\mu = -\nabla\cdot\big(b(\cdot,\mu)\,\mu\big)+\frac{\sigma^2}2\Delta\mu
$$

の弱解である。収束そのもの（カオスの伝播）はLipschitz条件などのもとで【引用】（Sznitman）。

【形式的導出】有限の $N$ でマルチンゲール項を残し、密度 $\rho$ に対する閉じた式として書いたものが **Dean–Kawasaki方程式**

$$
\partial_t\rho = \frac{\sigma^2}2\Delta\rho-\nabla\cdot\big(\rho\,b(\cdot,\rho)\big)+\frac\sigma{\sqrt N}\,\nabla\cdot\big(\sqrt\rho\,\boldsymbol\xi\big)
$$

である（$\boldsymbol\xi$ は $\mathbb{R}^d$ 値の時空ホワイトノイズ）。ノイズ項を $\varphi$ でテストした $-\frac\sigma{\sqrt N}\int\sqrt\rho\,\nabla\varphi\cdot\boldsymbol\xi$ の2次変分が $\frac{\sigma^2}N\int\rho\vert\nabla\varphi\vert^2dx\,dt$ となり、上の $[M^\varphi]$ と一致する、というのが根拠である。ノイズが発散形なので総質量は保存される。

**数学的な位置づけ（誤解しやすい）。**

- 【引用】相互作用のない場合、Dean–Kawasaki方程式のマルチンゲール解は、係数が粒子数 $N\in\mathbb{N}$ と整合し、かつ初期測度が $\frac1N\sum_{i=1}^N\delta_{x_i}$ の形のときに限って存在し、そのとき解は独立な $N$ 個のBrown粒子の経験測度に限られる（Konarovskyi–Lehmann–von Renesse）。つまりこの方程式は粒子系の書き直しであり、§6の意味で解ける連続体のSPDEではない（解はデルタ関数の和で、$\sqrt\rho$ は意味をもたない）。
- 厳密に意味をもつのは、(i) $N\to\infty$ の極限であるMcKean–Vlasov方程式、(ii) その周りのゆらぎ $\sqrt N(\mu^N-\mu)$ が従う**線形**SPDE（中心極限定理。Dean–Kawasaki方程式を $\mu$ の周りで線形化し、ノイズを $\nabla\cdot(\sigma\sqrt{\mu_t}\,\boldsymbol\xi)$ としたもの）【引用】、(iii) ノイズを切断・正則化したモデル（要確認：文献）である。
- (ii) は、MB2の線形ノイズ近似（van KampenのΩ展開）の空間版にあたる。

### 8.3 共通ノイズつきFokker–Planck方程式

全粒子に共通のBrown運動 $B$ を加え、$dX^i = b\,dt+\sigma\,dW^i+\sigma^0\,dB$ とする。$N\to\infty$ でも $B$ のゆらぎは平均化されず、極限は $B$ で条件付けた法則 $\mu_t = \mathrm{Law}(X_t\mid\mathcal F_t^B)$ になる。

【形式的導出】$\varphi(X_t)$ にItôの公式を使い、$\mathcal F^B$ で条件付き期待値をとると、$dW$ の積分は消え、$dB$ の積分は残る：

$$
d\langle\mu_t,\varphi\rangle = \Big\langle\mu_t,\ b\cdot\nabla\varphi+\frac12\sum_{i,j}(a+a^0)_{ij}\partial_i\partial_j\varphi\Big\rangle dt+\big\langle\mu_t,(\sigma^0)^{\mathsf T}\nabla\varphi\big\rangle\cdot dB_t,\qquad a^0 := \sigma^0(\sigma^0)^{\mathsf T}.
$$

密度の形では

$$
dp = \Big[-\nabla\cdot(bp)+\frac12\sum_{i,j}\partial_i\partial_j\big((a+a^0)_{ij}\,p\big)\Big]dt-\nabla\cdot\big(p\,\sigma^0\,dB_t\big).
$$

**検算【証明：定数係数の場合】。** $\sigma^0$ が定数なら $p(t,x) = q(t,x-\sigma^0B_t)$、ただし $q$ は確率積分を含まないランダム係数のFP方程式 $\partial_tq = -\nabla\cdot(b(\cdot+\sigma^0B_t)\,q)+\frac12\sum_{i,j}\partial_i\partial_j(a_{ij}q)$ の解、と書ける。Itôの公式から $dp = \big(\partial_tq+\tfrac12\sum_{i,j}a_{ij}^0\partial_i\partial_jq\big)dt-\nabla q\cdot\sigma^0dB$ となり上式と一致する。共通ノイズは密度を「運ぶ」だけで、$\tfrac12a^0$ の拡散項はItô補正である。

**変分法の条件との関係。** 定数係数・$b=0$ で §3.2 の強圧性を計算すると $2\langle Ap,p\rangle+\Vert Bp\Vert^2 = -\langle(a+a^0)\nabla p,\nabla p\rangle+\langle a^0\nabla p,\nabla p\rangle = -\langle a\nabla p,\nabla p\rangle$。Itô補正による拡散の増加は、ノイズ項のエネルギー注入とちょうど相殺する。個別ノイズ $a$ が正定値であることが適切性の源であり、$a=0$ なら純粋な輸送方程式に退化する（「確率的放物性」の条件）。

### 8.4 フィルタリング：Zakai方程式

信号 $dX = b(X)\,dt+\sigma(X)\,dW$ を、観測 $dY = h(X)\,dt+dV$（$V$ は $W$ と独立なBrown運動）を通して見る。【引用】条件付き分布 $\mathrm{Law}(X_t\mid\mathcal F_t^Y)$ の非正規化密度 $q$ は線形SPDE

$$
dq = L^*q\,dt+q\,h^{\mathsf T}dY_t\qquad\text{（Zakai方程式）}
$$

を満たし、正規化した $\pi = q/\int q$ は非線形なKushner–Stratonovich方程式 $d\pi = L^*\pi\,dt+\pi\,(h-\bar h_t)^{\mathsf T}(dY_t-\bar h_t\,dt)$、$\bar h_t := \int h\,\pi_t\,dx$ を満たす（Bain–Crisan）。ノイズは有限次元（観測の次元）だが、未知量が関数なのでSPDEである。線形Gaussの場合は有限次元に閉じてKalman–Bucyフィルタになる。

**研究関心（潜在確率過程と逆問題）との接続。** パラメータ $\vartheta$ の尤度は、$Y$ がBrown運動になる参照測度に対して $\int q_T^\vartheta(x)\,dx$（Zakai方程式の解の総質量）で与えられ、$d\langle q,1\rangle = \langle q,1\rangle\,\bar h^{\mathsf T}dY$ から

$$
\log\int q_T^\vartheta(x)\,dx = \int_0^T\bar h_t^{\mathsf T}\,dY_t-\frac12\int_0^T\vert\bar h_t\vert^2\,dt
$$

となる【引用】。観測が離散時刻の場合は、観測の間は決定論的なFP方程式で分布を進め、観測時刻にBayes更新（密度に尤度を掛けて正規化）を行う「FP＋ジャンプ」になる。PR9の「FP方程式を解いて尤度を計算する」方法は、この構造の離散観測版である。

### 8.5 無限次元のKolmogorov方程式

$H$ 上のSPDE $dX = (AX+F(X))\,dt+\sqrt Q\,dW$ の遷移半群 $u(t,x) := E\varphi(X^x(t))$ は、形式的に

$$
\partial_tu = \frac12\mathrm{Tr}\big(Q\,D^2u\big)+\langle Ax+F(x),Du\rangle,\qquad u(0,\cdot)=\varphi
$$

という無限個の変数をもつPDEを満たす【引用】（Da Prato–Zabczyk）。$\langle Ax,Du\rangle$ は $x\in D(A)$ でしか意味をもたないので、解の概念に注意が要る。線形の場合は§4から直接 $P_t\varphi(x) = \int\varphi(S(t)x+y)\,N(0,Q_t)(dy)$（Mehlerの公式）と書ける【証明：定理4.1】。前進方程式は、柱状関数 $\varphi$ に対する $\frac d{dt}\int\varphi\,d\mu_t = \int L\varphi\,d\mu_t$ という測度の方程式であり、Lebesgue密度による表示はない（系2.3）。§6.3のように、Gauss測度に対する密度としてなら書ける場合がある。

## 9. 数値解法

### 9.1 差分法：格子ノイズの係数

$\Delta x=\pi/M$、$x_j=j\,\Delta x$ とする。時空ホワイトノイズをセル $[t_n,t_{n+1}]\times[x_j-\tfrac{\Delta x}2,x_j+\tfrac{\Delta x}2]$ で平均したものは $W(\text{セル})/(\Delta t\,\Delta x)\sim N(0,\tfrac1{\Delta t\,\Delta x})$ であり、時間刻み $\Delta t$ を掛けて加えるので、陽的差分は

$$
u_j^{n+1} = u_j^n+\frac{\Delta t}{\Delta x^2}\big(u_{j+1}^n-2u_j^n+u_{j-1}^n\big)+\sqrt{\frac{\Delta t}{\Delta x}}\ \eta_j^n,\qquad\eta_j^n\sim N(0,1)\ \text{独立}
$$

となる（$d$ 次元では $\sqrt{\Delta t/\Delta x^d}$）。$\sqrt{\Delta t}$ だけを付けるのは誤りで、その場合は分散が格子幅に比例して消えてしまう。

**命題9.1（半離散系の定常共分散は格子点で厳密）【証明】。** 半離散系 $du = A_hu\,dt+\Delta x^{-1/2}\,d\beta$（$A_h$ は3点差分のDirichlet Laplacian）の定常共分散は $\mathrm{Cov}(u_i,u_j) = \tfrac12G(x_i,x_j)$ で、連続系（定理4.6）と格子点上で一致する。

定常共分散 $\Sigma$ はLyapunov方程式 $A_h\Sigma+\Sigma A_h+\Delta x^{-1}I=0$ の解で、$A_h$ が対称・負定値だから $\Sigma = \tfrac1{2\Delta x}(-A_h)^{-1}$。$G(\cdot,x_j)$ は格子点 $x_j$ でのみ折れる折れ線で、傾きの跳びは $-1$ だから、2階差分は $G(x_{i+1},x_j)-2G(x_i,x_j)+G(x_{i-1},x_j) = -\Delta x\,\delta_{ij}$。よって $(-A_h)^{-1}_{ij} = \Delta x\,G(x_i,x_j)$。$\square$

### 9.2 時間離散化：安定性と定常分散

1つのモード $dx = -\lambda x\,dt+d\beta$ に、刻み $\Delta t$（$z := \lambda\Delta t$）で各スキームを適用する。更新が $x_{n+1} = m\,x_n+g\,\Delta\beta_n$ の形なら、定常分散は $v = g^2\Delta t/(1-m^2)$（$\vert m\vert<1$ のとき）である【証明：$v=m^2v+g^2\Delta t$ を解く】。

| スキーム | $m$ | $g$ | 定常分散 | 安定条件 |
|---|---|---|---|---|
| 厳密（OUの遷移） | $e^{-z}$ | ― | $\dfrac1{2\lambda}$ | 常に安定 |
| 陽的Euler | $1-z$ | $1$ | $\dfrac1{\lambda(2-z)}$ | $z<2$ |
| 陰的Euler | $\dfrac1{1+z}$ | $\dfrac1{1+z}$ | $\dfrac1{\lambda(2+z)}$ | 常に安定 |
| Crank–Nicolson | $\dfrac{1-z/2}{1+z/2}$ | $\dfrac1{1+z/2}$ | $\dfrac1{2\lambda}$ | 常に安定 |

- **陽的Euler。** 差分Laplacianの最大固有値は $4/\Delta x^2$ 未満なので、安定条件は決定論的な場合と同じ $\Delta t\le\Delta x^2/2$。ただし限界近くでは高波数モードの分散が $1/(\lambda(2-z))$ と過大になる。$\Delta t\le\Delta x^2/4$ 程度にとる。
- **陰的Euler。** 無条件安定だが高波数モード（$z\gg1$）を過剰に減衰させる。全モードの分散の欠損は $\sum_k\frac{\Delta t}{2(2+k^2\Delta t)}\approx\frac\pi{4\sqrt2}\sqrt{\Delta t}$ で、分布の誤差（弱誤差）が $\Delta t^{1/2}$ のオーダーになる。
- **Crank–Nicolson。** 各モードの定常分散は厳密だが、$z\to\infty$ で $m\to-1$ となり、高波数モードが減衰せず符号を変えながら残る。時間相関は不正確。
- **指数Euler。** 線形部分を厳密なOUの遷移で進める（§9.4）。

### 9.3 収束次数

$d=1$、時空ホワイトノイズ、$L^2(\Omega;H)$ での強誤差について：

- **空間（スペクトルGalerkin、$N$ モード）【証明】。** 線形方程式の定常解では $E\Vert X-P_NX\Vert^2 = \sum_{k>N}\frac1{2k^2}\approx\frac1{2N}$。強誤差は $N^{-1/2}$、格子幅 $\Delta x\sim1/N$ でいえば**次数 $1/2$**。
- **時間（線形陰的Euler）。** 同じBrown運動で駆動した厳密解との2乗平均誤差は、モードごとの同時共分散の厳密式を足し上げると $\approx0.305\sqrt{\Delta t}$（§12で数値評価。両対数の傾きは $0.500$）。強誤差は**次数 $1/4$**。
- 【引用】半線形方程式でも同じ次数（空間 $1/2$、時間 $1/4$。いずれも僅かに小さい任意の指数）が成り立ち、Brown増分だけを使うスキームでは改善できない（Gyöngy、Davie–Gaines）。これらは系4.5のHölder指数そのものである。弱誤差の次数は強誤差の約2倍（時間 $1/2$）である（Debussche–Printems）。
- **計算量。** 誤差 $\approx N^{-1/2}+M^{-1/4}$（$M$ は時間ステップ数）、計算量 $NM$ とすると、最適な釣り合い $M=N^2$ のもとで誤差は計算量の $-1/6$ 乗。確率畳み込みを厳密にサンプルする指数Eulerは加法的ノイズの場合にこの壁を越える【引用】（Jentzen–Kloeden）。時間誤差が対数因子を除いて $M^{-1}$ なら、誤差 $\approx N^{-1/2}+M^{-1}$、計算量 $NM$ で、$M=N^{1/2}$ ととると誤差は計算量の $-1/3$ 乗になる【手計算。時間誤差 $M^{-1}$ の仮定は原典で要確認】。

### 9.4 スペクトルGalerkin＋指数Euler

$X^N = \sum_{k\le N}x_ke_k$ に対し

$$
x_k^{n+1} = e^{-\lambda_k\Delta t}x_k^n+\frac{1-e^{-\lambda_k\Delta t}}{\lambda_k}\,F_k(X^{N,n})+\sqrt{\frac{1-e^{-2\lambda_k\Delta t}}{2\lambda_k}}\ \xi_k^n,\qquad F_k(u) := \langle F(u),e_k\rangle .
$$

線形方程式（$F=0$）では、任意の $\Delta t$ で格子時刻における法則が厳密になる。非線形項 $F_k$ を求積で計算するとき、$F=-V'$ なら $F_k(u)\approx\sum_jF(u(x_j))e_k(x_j)\,\Delta x = -\partial_{x_k}\big[\sum_jV(u(x_j))\,\Delta x\big]$ となり、空間離散化後の系も厳密に勾配系のままである（不変測度が $e^{-2E_N}$ の形で分かるので検証に使える）。

### 9.5 誤りやすい点

1. 格子ノイズの係数 $\Delta x^{-d/2}$ の付け忘れ（§9.1）。
2. $d\ge2$ の時空ホワイトノイズで格子を細かくすると、1点の分散が $d=2$ で $\log(1/\Delta x)$、$d=3$ で $1/\Delta x$ に比例して発散する。**格子幅に依存する結果は、数値誤差ではなく連続極限が存在しないことの現れである**（§6.4）。
3. 乗法的ノイズ $\sigma(u)\dot W$ をEuler–Maruyama型で離散化するとItô–Walsh解に対応する。Stratonovich型のつもりで使わない（§6.2）。
4. $\sqrt u$ 型のノイズでは、陽的スキームが非負性を壊す。

## 10. 応用

### 10.1 空間的な確率的反応拡散（遺伝子発現・パターン形成）

分子数密度 $c(t,x)$ に対する空間的な化学Langevin方程式は、形式的に

$$
\partial_tc = D\,\Delta c+f(c)+\nabla\cdot\big(\sqrt{2Dc}\ \boldsymbol\xi\big)+\sum_r\nu_r\sqrt{a_r(c)}\ \xi_r
$$

と書かれる【形式的導出】。第3項は拡散に伴う保存型ノイズ（Dean–Kawasaki型。§8.2で $\sigma^2=2D$、粒子数密度で書いたもの）、第4項は反応 $r$（化学量論係数 $\nu_r$、単位体積あたりの傾向関数 $a_r$）のノイズである。数学的な位置づけは§8.2と同じで、意味をもつのは (i) 決定論的な反応拡散方程式の周りの線形化（空間的な線形ノイズ近似）、(ii) ノイズを有限の相関長で切断したモデル、(iii) $d=1$ で係数が良い場合、である。応用：決定論的にはTuring不安定でないパラメータ領域でノイズが作る準パターン、モルフォゲン勾配の位置情報の精度、細胞間結合のあるGRN（MB4）。

### 10.2 RDMEとの関係と注意

反応拡散マスター方程式（RDME）は、空間を一辺 $h$ のボクセルに分け、各ボクセル内は均一に混ざっていると仮定して、ボクセル内の反応（CME）と隣接ボクセルへのホップ（率 $D/h^2$）を連続時間Markov連鎖として記述する。

- ボクセルあたりの分子数が多いとき、RDMEの拡散近似が§10.1の方程式の空間離散版になる。
- **格子極限の問題【引用】。** 2分子反応を含むRDMEは、$d\ge2$ で反応率定数を固定して $h\to0$ とすると、2分子反応が起こらなくなる（点粒子は連続空間で出会わない）。RDMEは決定論的な反応拡散方程式の「差分近似」のように $h\to0$ で収束するモデルではなく、$h$ に下限（反応半径より十分大きい）と上限（ボクセル内が均一とみなせる）がある中間スケールのモデルである（Isaacson、Hellander–Hellander–Petzold）。微視的モデルはSmoluchowski型・Doi型の粒子反応モデルである。
- これは§6.4（$d\ge2$ でホワイトノイズ極限と非線形項が可換でない）と同じ現象の離散・粒子版である。

### 10.3 その他の応用（位置づけ）

| 分野 | 方程式 | 本ノートとの関係 |
|---|---|---|
| ゆらぐ流体力学 | Landau–Lifshitz–Navier–Stokes方程式（応力に熱ゆらぎ） | 揺動散逸関係がノイズの共分散を決める（PH6・PH7）。非線形版は§6.4と同じ困難をもつ |
| 界面成長 | Edwards–Wilkinson（＝確率熱方程式）、KPZ | §4、§7.3 |
| 相分離・核生成 | 確率Allen–Cahn（非保存）、Cahn–Hilliard–Cook（保存型ノイズ） | §6.3 |
| 神経科学 | 確率ケーブル方程式、確率的神経場方程式 | Walshの理論の出発点。§6.2 |
| 空間集団遺伝学 | 確率Fisher–KPP方程式 $\partial_tu = \partial_x^2u+su(1-u)+\sqrt{u(1-u)}\,\dot W$ | $d=1$ のみ関数値。飛び石モデルの極限。係数が非Lipschitzで、法則の一意性は双対性による。$d\ge2$ の対応物は測度値過程（密度をもたない） |
| 分枝粒子系 | $\partial_tu = \partial_x^2u+\sqrt u\,\dot W$（super-Brown運動の密度、$d=1$） | 道ごとの一意性は未解決【引用】 |

### 10.4 SPDEの統計的推測（PR9への接続）

- **スペクトル法のMLE【形式的導出】。** $dx_k = -\theta\lambda_kx_k\,dt+d\beta_k$ の最初の $N$ モードを $[0,T]$ で連続観測すると、Girsanovの定理による対数尤度は $\sum_{k\le N}\big(-\theta\lambda_k\int_0^Tx_k\,dx_k-\tfrac12\theta^2\lambda_k^2\int_0^Tx_k^2\,dt\big)$ で、Fisher情報量は $I_N\approx\frac T{2\theta}\sum_{k\le N}\lambda_k\asymp N^{2/d+1}$。$T$ を固定したまま $N\to\infty$ で $\hat\theta_N$ は一致性をもつ（標準偏差 $\asymp N^{-(1/d+1/2)}$）【引用】（Huebner–Rozovskii）。**有限次元SDEではドリフトは有限時間の観測から一致推定できないが、SPDEではできる。** 理由は§4.6の測度の特異性である。
- **離散観測【形式的導出】。** §4.6より、空間方向の実現2次変分は $\sigma^2/(2\theta)\times$ 区間長に、内点での時間方向の実現4次変分 $\sum_i(\Delta_iu)^4$ は $3\sigma^4T/(\pi\theta)$ に近づく。両者を組み合わせると $\sigma^2$ と $\theta$ が分離できる【引用】（Bibinger–Trabs ほか）。
- **局所観測。** 実験で得られるのは点の値ではなく $\int u(t,x)K(x)\,dx$ という核 $K$ による平均である。この設定での推定理論がある【引用】（Altmeyer–Reiß）。学習者の関心である「潜在確率過程の積分観測」の空間版にあたる。

## 11. 参考書PR8の章構成案

**書名案：** 『確率偏微分方程式入門：無限次元の確率解析と確率場』（PR8）

**想定：** 序章＋13章＋付録、約340ページ。難易度は「難」（大学院〜研究入門）。前提はM7（コンパクト自己共役作用素のスペクトル分解、Hilbert–Schmidt・トレース級作用素、$C_0$ 半群、Sobolev空間）とPR5（強解・弱解、Girsanov、エルゴード性）。PR6（FP方程式、OU過程の不変測度）とPR4（数値解法）も使う。保存先は `13_確率解析/` 配下。

**優先度：** 院試には不要、研究では空間モデル（MB4）と状態推定（PR9）に進む段階で必要。作成順はM7・PR5・PR6の後。PR7（特殊なSDE）とは独立に書ける。PR9のうちSPDEの統計とフィルタリングの節は本書の第10章・第13章に依存する。

**構成の理由。**

1. **線形の確率熱方程式を中心に据える。** 各Fourierモードが独立なOU過程になるので、学習者が既に知っている対象だけで、存在条件・次元の制約・正則性・不変測度・数値解法の収束次数がすべて計算できる。抽象論（第2・3章）はその直前に必要最小限だけ置く。
2. **半群アプローチを主軸にし、確率場・変分は「何が新たに扱えるか」で導入する。** 3流儀を並列に概説すると、学習者はどれも使えないまま終わる。
3. **解の概念を独立した短い章にする。** 2軸の混同が、文献を読むときの最大の障害だからである。
4. **特異SPDEは「なぜ繰り込みが要るか」と「確立した結果・未解決の区別」だけを書く。** regularity structures の技術は本シリーズの範囲外とする。
5. **各章に厳密値つきの数値実験を置く。** 本ノート§12の検算は、そのまま演習の正解値になる。

| 章 | 題 | 頁 | 核心 | 本ノート |
|---|---|---|---|---|
| 0 | 序論：SPDEの3つの由来と全体の地図 | 8 | 状態が関数になる理由、決定論的PDEとの区別 | §1.1、§8.1 |
| 1 | 関数解析の準備 | 28 | スペクトル分解、HS・トレース級、半群、分数べきとSobolevの物差し、Dirichlet Laplacianとmin-max、Weylの法則 | §0、§4.3 |
| 2 | 無限次元のGauss測度 | 24 | 共分散とトレース級、Cameron–Martin空間、同値・特異の二分法、時空ホワイトノイズ | §1.3、§2.1、§4.6 |
| 3 | Hilbert空間値Wiener過程と確率積分 | 28 | Q-Wiener・円筒Wiener過程、Karhunen–Loève展開、Itô等長、BDG不等式、確率Fubini | §2 |
| 4 | 線形方程式：確率畳み込みと確率熱方程式 | 36 | 存在条件、次元の二分法、Hölder正則性、不変測度、因数分解法 | §4 |
| 5 | 解の概念 | 14 | 解析的・確率論的の2軸、強解が例外であること | §5 |
| 6 | 半線形方程式（半群アプローチ） | 30 | 不動点定理、乗法的ホワイトノイズ（$d=1$）、散逸的非線形項、局所解と爆発 | §6.1〜6.3 |
| 7 | 確率場アプローチ | 28 | マルチンゲール測度、Walshの積分、熱・波動方程式、比較定理、Dalangの条件 | §3.3、§6.5、§7.1 |
| 8 | 変分アプローチ | 28 | Gelfandの三つ組、単調作用素、Krylov–Rozovskiiの定理、エネルギー等式、確率的放物性 | §3.2、§8.3 |
| 9 | 長時間挙動 | 26 | 不変測度の存在（Krylov–Bogoliubov）と一意性、勾配系とGibbs測度、無限次元のKolmogorov方程式 | §4.5、§6.3、§8.5 |
| 10 | 粒子系・フィルタリングとSPDE | 24 | McKean–Vlasov極限、ゆらぎ、Dean–Kawasaki方程式、共通ノイズ、Zakai方程式 | §8.2〜8.4 |
| 11 | 特異SPDEへの展望 | 16 | 繰り込みの必要性、Da Prato–Debussche分解、KPZとCole–Hopf、確率Navier–Stokes | §6.4、§7.2、§7.3 |
| 12 | 数値解法 | 30 | 格子ノイズの係数、安定性、収束次数、指数Euler、検証法 | §9 |
| 13 | 応用と統計的推測 | 26 | 確率的反応拡散とRDME、ゆらぐ流体力学、空間集団遺伝学、スペクトルMLE、離散・局所観測 | §10 |
| 付録 | 非等方型Kolmogorov連続性定理、記号表、数値実験の仕様 | 12 | | |

**他の参考書との境界。** OU過程と有限次元のFP方程式はPR6に、Kramersの公式と準ポテンシャルはPR5・PH7に、線形ノイズ近似はMB2に置き、本書はその無限次元版だけを書く（重複させない）。フィルタリングの一般論（Kallianpur–Striebelの公式の証明など）はPR9に置き、本書第10章はZakai方程式をSPDEとして解く部分に限る。

## 12. 検証状況

検算は3本のPythonスクリプト（numpy・scipy・sympy。リポジトリ外の作業用フォルダに置いたため保存されない）で行った。再現に必要な設定は下に書いた。

### 12.1 記号計算・決定論的な数値計算で確認したもの

| 主張 | 方法と結果 |
|---|---|
| 補題4.3（$\sum_ke_k(x)e_k(y)/k^2 = G(x,y)$）、$\mathrm{Tr}(-2A)^{-1}=\pi^2/12$ | $2\times10^6$ 項の部分和。4点で6桁一致 |
| $\int_0^\infty(1-e^{-y^2})/y^2\,dy=\sqrt\pi$ | SymPy |
| $\sum_k(1-e^{-k^2h})/k^2\le\sqrt{\pi h}$ | 数値和。$h=10^{-1}$〜$10^{-4}$ で $\sqrt{\pi h}-h/2$ に6桁一致（不等式と整合） |
| 定常解の時間増分の主要項 $\sqrt{h/\pi}$（$x=\pi/2$） | 数値和。$h=10^{-2}$〜$10^{-4}$ で6桁一致 |
| 一般係数の時間増分 $\sigma^2\sqrt{h/(\pi\theta)}$ | $\theta=0.3$、$\sigma=1.7$ で数値和と5桁一致 |
| $d=2$ の対数発散、$d=3$ の線形発散（定理4.2） | 正方形 $(0,\pi)^2$：切断半径を2倍するごとの増分 $0.5441$（理論 $(\pi/4)\log2=0.5444$）。立方体：増分の傾き $0.775$（理論 $\pi/4$ に向かう） |
| Weylの法則（正方形で $\lambda_k\sim4k/\pi$） | 比が $k=10^2,10^3,10^4,5\times10^4$ で $1.139,1.032,1.011,1.005$ |
| 補題6.2の上界 $G_{2t}(y,y)\le(8\pi t)^{-1/2}$ | 固有関数展開で数値評価。$t=10^{-3}$〜$10^{-1}$ で上限は上界と5桁一致（内点でほぼ等号） |
| $\int_0^\infty(8\pi r)^{-1/2}e^{-\lambda r}dr=(8\lambda)^{-1/2}$ | SymPy |
| 全直線の分散 $\sqrt{t/(2\pi)}$、$\int G_s^2dx=(8\pi s)^{-1/2}$ | 数値積分 |
| 確率波動方程式のモード分散（§7.1） | SymPy |
| Cole–Hopf変換の恒等式（§7.3、滑らかな $h$） | SymPy（残差0） |
| $\sum_{0<\vert k\vert\le N,\,k\in\mathbb{Z}^2}\vert k\vert^{-2}\sim2\pi\log N$（§6.4） | $N$ を2倍するごとの増分 $4.3552$（理論 $2\pi\log2=4.3552$） |
| §9.2の定常分散の表 | 漸化式の反復と公式が6桁一致（3組の $(\lambda,\Delta t)$） |
| 陰的Eulerの分散欠損 $\frac\pi{4\sqrt2}\sqrt{\Delta t}$ | $\Delta t=10^{-4}$ で $0.005541$ 対 $0.005554$ |
| 陰的Eulerの強誤差（§9.3） | 同時共分散の厳密式を $4\times10^6$ モードまで加算。$\text{MSE}/\sqrt{\Delta t}=0.3049$、傾き $0.5000$（$\Delta t=2^{-4}$〜$2^{-14}$） |
| スペクトル切断誤差 $\sum_{k>N}\frac1{2k^2}\approx\frac1{2N}$ | $N=1024$ で $4.879\times10^{-4}$ 対 $4.883\times10^{-4}$ |
| 命題9.1（離散Green関数） | $M=16$ で最大誤差 $1.7\times10^{-16}$、中点の分散 $=\pi/8$ |

### 12.2 Monte Carloシミュレーションで確認したもの

- **OUモードの厳密サンプリング**（$N=1024$ モード、200本、$\Delta t=10^{-4}$、定常分布から開始、$T=0.4$）。$x=\pi/2$ の時間増分の2次モーメントは切断込みの理論和と約1%以内で一致、両対数の傾き $0.509$（理論 $1/2$、すなわちHölder指数 $1/4$）。空間増分は閉形式 $\delta/2-\delta^2/(2\pi)$ と小さい $\delta$ で数%以内、傾き $0.976$（理論 $1$、Hölder指数 $1/2$）。
- **空間2次変分・時間4次変分。** 長さ $\pi/2$ の区間の実現2次変分の平均 $0.744$（極限値 $\pi/4=0.785$。刻み $\pi/256$ に対して $N=1024$ モードの切断で約5%小さくなることと整合）。時間4次変分の平均 $0.342$（極限値 $3T/\pi=0.382$。切断込みの1増分の分散 $0.00533$ から計算される $0.341$ と一致）。**極限値そのものの確認にはより多くのモードが必要で、未達。**
- **陽的差分**（$M=32$、$\Delta t=0.2\,\Delta x^2$、ノイズ $\sqrt{\Delta t/\Delta x}\,\eta$、4000本）。中点の定常分散 $0.3998$、完全離散の公式 $0.3990$、連続極限 $\pi/8=0.3927$。係数 $\sqrt{\Delta t/\Delta x}$ と§9.2の陽的Eulerの偏りの公式の両方と整合。
- **確率Allen–Cahn方程式の不変測度の係数**（$N=32$ モード、求積96点、指数Euler）。Gauss測度 $\mu$ からの重点サンプリングによるGibbs平均と長時間シミュレーションの比較：

| | $E\,u(\pi/2)^2$ | $E\Vert u\Vert^2$ |
|---|---|---|
| 重み $\exp(-2\int V)$（§6.3の主張） | $0.4192$ | $0.8794$ |
| 重み $\exp(-\int V)$（誤った係数） | $0.3986$ | $0.8352$ |
| 重みなし（$\mu$ のみ） | $0.3898$ | $0.8097$ |
| SPDE、$\Delta t=0.01$ | $0.4181$ | $0.8787$ |
| SPDE、$\Delta t=0.005$ | $0.4136$ | $0.8728$ |

係数2の主張と整合し、係数1とは明確に区別できる。2つの $\Delta t$ の差（約 $0.005$）は統計誤差の範囲である。表の値に付けたブロック標準誤差（$0.001$〜$0.002$）は、時間相関のため過小評価だった。独立な標本路の間のばらつきから求めた標準誤差は1回あたり $0.0025$ で、乱数の種を変えた6回（$\Delta t=0.005$）の平均は $E\,u(\pi/2)^2=0.4176\pm0.0010$、$E\Vert u\Vert^2=0.8770\pm0.0016$ となり、係数2の値と標準誤差の1.6倍以内で合う。

### 12.3 未検証・要確認

査読と第三者検証（`00_学習管理/総合強化計画/レビュー/査読_E3_カタログとSPDE.md`）で、項目3、項目6、項目7の式の形、項目8（線形Gaussの場合）には計算の裏づけが取れた。項目1のうち、変分法の条件とKonarovskyi–Lehmann–von Renesseの定理は、公開版の論文と照合した。

1. 【引用】としたすべての定理（内容は標準的だが、定理番号・仮定の細部は原典で確認していない）。とくに：変分法の条件 (H1)〜(H4) の定数と可積分性、非等方型Kolmogorov定理の指数条件の書き方、Dalangの条件が「必要十分」である正確な設定、Konarovskyi–Lehmann–von Renesseの結果の正確な仮定。
2. 系4.5の道ごとのHölder連続性と指数の最良性は、2次モーメントの振る舞いしか数値確認していない。
3. 定常解の時間増分の主要項 $\sqrt{h/\pi}$ が内点一般で成り立つこと（$x=\pi/2$ のみ確認）。
4. §6.4の繰り込み定数 $C_N\sim\frac1{4\pi}\log N$ は格子和のみ確認。Wickべきの収束、$d=3$ の記述は文献の要約。
5. §9.3の半線形方程式の収束次数、Jentzen–Kloedenの「全体の次数 $1/3$」、弱収束の次数。
6. §10.4のスペクトルMLEの収束率と、時間4次変分の極限値 $3\sigma^4T/(\pi\theta)$（導出は形式的、数値は切断の影響あり）。
7. §8.3の確率FP方程式は定数 $\sigma^0$ の場合のみ検算した。$\sigma^0$ が状態依存の場合の式と、適切性の条件は未確認。
8. §8.4の尤度の式は標準的な結果の要約で、独立の検算はしていない。
9. 書誌：§14で「要確認」を付したもの。

## 13. 後続モデルへの指示

### 13.1 章に展開するときの方針

- 章構成は§11の表に従う。本ノートの§4が第4章の骨格、§2が第2・3章の骨格である。証明済みの部分（補題2.2、定理2.8の単純過程の場合、定理4.1・4.2・4.4・4.6、補題6.2、定理6.1・6.3、命題9.1）はそのまま使ってよいが、展開時に行間（可測性、極限と期待値の交換）を補うこと。
- **規約を変えない。** 熱方程式は $dX=\Delta X\,dt+dW$。文献から式を引くときは§4.6の表で換算し、換算したことを注記する。$\tfrac12\Delta$ の流儀の文献ではBrown橋そのものが不変測度になる。
- 【証明】【形式的導出】【引用】のラベルを維持する。【引用】を【証明】に格上げする場合は、原典の仮定を確認してから書く。
- 一般には成り立たないことを一般的に書かない。とくに (i)「SPDEの解は関数である」（$d\ge2$ のホワイトノイズでは偽）、(ii)「不変測度は $e^{-2\mathcal E}$」（勾配系でかつ参照Gauss測度が存在する場合のみ）、(iii)「Dean–Kawasaki方程式を解く」（§8.2）、(iv)「RDMEは $h\to0$ で反応拡散SPDEに収束する」（§10.2）。
- 解の概念は必ず2軸で書く（§5）。用語集に `mild解`、`解析的弱解`、`マルチンゲール解`、`円筒Wiener過程`、`確率畳み込み`、`時空ホワイトノイズ`、`繰り込み` を登録する。regularity structures と paracontrolled distributions は訳さず、原綴のまま使う。

### 13.2 追加すべき演習（難易度）

1. （易）独立な標準正規列について大数の法則から $\sum_k\xi_k^2=\infty$ a.s. を示し、$N(0,I)$ が $\ell^2$ 上に存在しないことを説明せよ。
2. （易）$Q$-Wiener過程について $E\Vert W(t)\Vert^2=t\,\mathrm{Tr}\,Q$ と $E\langle W(t),u\rangle\langle W(s),v\rangle=(t\wedge s)\langle Qu,v\rangle$ を示せ。
3. （中）$(0,\pi)$ 上で $\int_0^\infty\Vert S(s)\Vert_{HS}^2ds=\pi^2/12$ を示せ。
4. （中）Neumann条件の確率熱方程式には不変確率測度がないことを示し、質量項 $-mu$ を加えたときの不変測度を求めよ。
5. （中）$Q=(-A)^{-\gamma}$ のとき、$W_A(t)\in L^2(D)$ となる $\gamma$ の範囲を $d$ ごとに求めよ。
6. （中）定理4.4の空間増分の式を、Brown橋の共分散から直接導け。
7. （中）$\vartheta$ 法（$\vartheta=0,\tfrac12,1$ が陽的Euler、Crank–Nicolson、陰的Euler）の定常分散が $1/(\lambda(2+(2\vartheta-1)\lambda\Delta t))$ になることを示せ。
8. （中）命題9.1のLyapunov方程式を解き、$M=4$ で数値的に確かめよ。
9. （中）無限次元で $N(0,Q)$ と $N(0,cQ)$ が特異であることを使い、1時刻の空間プロファイルから $\sigma^2/\theta$ を同定する統計量を作れ。
10. （難）$d=1$ の確率波動方程式の解が時間・空間とも $1/2$ 未満のHölder連続性をもつことを、定理4.4と同じ方法で示せ。
11. （難）共通ノイズつきFP方程式を、定数 $\sigma^0$ の場合に平行移動で検算せよ（§8.3）。状態依存の場合に何が変わるか調べよ。
12. （難）線形Gaussの場合にZakai方程式がGauss型の解をもつことを示し、Kalman–Bucyフィルタの方程式を導け。
13. （難）2次元トーラスで $C_N$ の主要項を求め、Gauss場 $W_{A,N}$ について $W_{A,N}^3-3C_NW_{A,N}$ が $W_{A,N}$ と直交する（$E[(W^3-3CW)W]=3C^2-3C^2=0$、Hermite多項式の直交性）ことを確かめよ。
14. （難）乗法的確率熱方程式の解 $Z$ に対し、平滑化したノイズのもとで $h=\tfrac{2\nu}\lambda\log Z$ が満たす方程式をItôの公式で求め、発散する定数を特定せよ。
15. （難）スペクトルMLEのFisher情報量を計算し、$T$ 固定・$N\to\infty$ での収束率を求めよ。

### 13.3 追加すべき数値実験（SIM教材と共有）

| 実験 | 設定 | 確認すべき値 |
|---|---|---|
| OUモードの厳密サンプリング | $(0,\pi)$、$N\ge1024$ | 中点の定常分散 $\pi/8$、時間増分 $\sqrt{h/\pi}$、空間増分 $\delta/2-\delta^2/(2\pi)$ |
| 陽的差分とノイズの係数 | $\sqrt{\Delta t/\Delta x}$ と誤った $\sqrt{\Delta t}$ の比較 | 前者は格子によらず $x(\pi-x)/(2\pi)$、後者は格子幅に比例して消える |
| 時間スキームの比較 | 陽的・陰的・Crank–Nicolson・指数Euler | §9.2の表、分散欠損 $\frac\pi{4\sqrt2}\sqrt{\Delta t}$ |
| 強収束次数 | 同じノイズで結合した参照解との比較 | 時間 $1/4$、空間 $1/2$ |
| 次元の効果 | 2次元の差分法で格子を細かくする | 1点の分散が $\log(1/\Delta x)$ で増える |
| 確率Allen–Cahn方程式 | $d=1$、指数Euler | Gibbs測度による平均との一致（§12.2）、2つの井戸の間の遷移 |
| 乗法的ノイズ | $\partial_tu=\partial_x^2u+u\,\dot W$ | 正値性、モーメントの増大 |
| スペクトルMLE | モード数 $N$ を変える | 誤差の標準偏差が $N^{-3/2}$ |
| 空間的な線形ノイズ近似 | 1次元の反応拡散系とRDMEのGillespie法 | パワースペクトルの一致、ボクセル幅への依存 |

実装上の注意：モード数は「$N^2h\gg1$」（$h$ は見たい最小の時間差）を満たすようにとる。満たさないと§12.2のように切断の偏りが出る。乱数の種と使用したモード数・刻みを必ず記録する。

### 13.4 残っている作業

- §12.3の未検証項目の原典確認（とくに1、5、6、7）。
- §8冒頭の「DPDE」の意味をユーザーに確認し、必要なら追補する。
- 既存ノート「フォッカープランク方程式調査_1021」はドリフトを $a$、拡散を $b^2$ と書いている。本ノートは $(b,\sigma,a=\sigma\sigma^{\mathsf T})$ を使うので、相互参照するときは対応を注記する。

## 14. 参考文献

書誌に確信がもてないものには「要確認」を付した。

**教科書・講義録**

- G. Da Prato, J. Zabczyk, *Stochastic Equations in Infinite Dimensions*, Cambridge University Press, 1992（第2版 2014）。半群アプローチの標準書。
- G. Da Prato, J. Zabczyk, *Ergodicity for Infinite Dimensional Systems*, Cambridge University Press, 1996。
- G. Da Prato, J. Zabczyk, *Second Order Partial Differential Equations in Hilbert Spaces*, Cambridge University Press, 2002。
- J. B. Walsh, "An introduction to stochastic partial differential equations", École d'Été de Probabilités de Saint-Flour XIV–1984, Lecture Notes in Mathematics 1180, Springer, 1986。
- C. Prévôt, M. Röckner, *A Concise Course on Stochastic Partial Differential Equations*, Lecture Notes in Mathematics 1905, Springer, 2007。
- W. Liu, M. Röckner, *Stochastic Partial Differential Equations: An Introduction*, Springer, 2015。
- R. Dalang, D. Khoshnevisan, C. Mueller, D. Nualart, Y. Xiao, *A Minicourse on Stochastic Partial Differential Equations*, Lecture Notes in Mathematics 1962, Springer, 2009。
- D. Khoshnevisan, *Analysis of Stochastic Partial Differential Equations*, CBMS Regional Conference Series in Mathematics 119, AMS, 2014。
- M. Hairer, "An Introduction to Stochastic PDEs", 講義ノート, 2009（arXivで公開）。
- G. J. Lord, C. E. Powell, T. Shardlow, *An Introduction to Computational Stochastic PDEs*, Cambridge University Press, 2014。
- A. Bain, D. Crisan, *Fundamentals of Stochastic Filtering*, Springer, 2009。
- S. Kuksin, A. Shirikyan, *Mathematics of Two-Dimensional Turbulence*, Cambridge University Press, 2012。
- V. I. Bogachev, N. V. Krylov, M. Röckner, S. V. Shaposhnikov, *Fokker–Planck–Kolmogorov Equations*, AMS, 2015。
- R. Carmona, F. Delarue, *Probabilistic Theory of Mean Field Games with Applications I–II*, Springer, 2018（共通ノイズは第II巻）。

**原論文**

- E. Pardoux, "Équations aux dérivées partielles stochastiques non linéaires monotones", 学位論文, Université Paris XI, 1975。
- N. V. Krylov, B. L. Rozovskii, "Stochastic evolution equations", 1979（英訳 J. Soviet Math., 16, 1981, 1233–1277）。
- R. C. Dalang, "Extending the martingale measure stochastic integral with applications to spatially homogeneous s.p.d.e.'s", Electron. J. Probab. 4, 1999。
- R. C. Dalang, L. Quer-Sardanyons, "Stochastic integrals for spde's: a comparison", Expo. Math. 29, 2011。
- J. Swanson, "Variations of the solution to a stochastic heat equation", Ann. Probab. 35, 2007。
- G. Da Prato, A. Debussche, "Strong solutions to the stochastic quantization equations", Ann. Probab. 31, 2003。
- M. Hairer, "A theory of regularity structures", Invent. Math. 198, 2014。
- M. Gubinelli, P. Imkeller, N. Perkowski, "Paracontrolled distributions and singular PDEs", Forum Math. Pi 3, 2015。
- M. Hairer, M. D. Ryser, H. Weber, "Triviality of the 2D stochastic Allen–Cahn equation", Electron. J. Probab. 17, 2012。
- M. Hairer, É. Pardoux, "A Wong–Zakai theorem for stochastic PDEs", J. Math. Soc. Japan 67, 2015。
- W. G. Faris, G. Jona-Lasinio, "Large fluctuations for a nonlinear heat equation with noise", J. Phys. A 15, 1982。
- M. Ondreját, "Uniqueness for stochastic evolution equations in Banach spaces", Dissertationes Math. 426, 2004。
- M. Röckner, B. Schmuland, X. Zhang, "Yamada–Watanabe theorem for stochastic evolution equations in infinite dimensions", Condensed Matter Physics 11, 2008, 247–259。
- F. Flandoli, D. Gątarek, "Martingale and stationary solutions for stochastic Navier–Stokes equations", Probab. Theory Related Fields 102, 1995。
- F. Flandoli, B. Maslowski, "Ergodicity of the 2-D Navier–Stokes equation under random perturbations", Comm. Math. Phys. 172, 1995。
- M. Hairer, J. C. Mattingly, "Ergodicity of the 2D Navier–Stokes equations with degenerate stochastic forcing", Ann. of Math. 164, 2006。
- M. Hofmanová, R. Zhu, X. Zhu, "Nonuniqueness in law of stochastic 3D Navier–Stokes equations", J. Eur. Math. Soc. 26, 2024, 163–260。
- L. Bertini, G. Giacomin, "Stochastic Burgers and KPZ equations from particle systems", Comm. Math. Phys. 183, 1997。
- C. Mueller, "On the support of solutions to the heat equation with noise", Stochastics Stochastics Rep. 37, 1991。
- M. Hairer, "Solving the KPZ equation", Ann. of Math. 178, 2013。
- G. Amir, I. Corwin, J. Quastel, "Probability distribution of the free energy of the continuum directed random polymer in 1+1 dimensions", Comm. Pure Appl. Math. 64, 2011。
- T. Sasamoto, H. Spohn, "One-dimensional Kardar–Parisi–Zhang equation: an exact solution and its universality", Phys. Rev. Lett. 104, 2010。
- D. S. Dean, "Langevin equation for the density of a system of interacting Langevin processes", J. Phys. A 29, 1996。
- K. Kawasaki, "Stochastic model of slow dynamics in supercooled liquids and dense colloidal suspensions", Physica A 208, 1994。
- V. Konarovskyi, T. Lehmann, M.-K. von Renesse, "Dean–Kawasaki dynamics: ill-posedness vs. triviality", Electron. Commun. Probab. 24, 2019。
- A.-S. Sznitman, "Topics in propagation of chaos", École d'Été de Probabilités de Saint-Flour XIX–1989, Lecture Notes in Mathematics 1464, Springer, 1991。
- M. Zakai, "On the optimal filtering of diffusion processes", Z. Wahrsch. Verw. Gebiete 11, 1969。
- I. Gyöngy, "Lattice approximations for stochastic quasi-linear parabolic partial differential equations driven by space-time white noise I, II", Potential Anal. 9, 1998；11, 1999。
- A. M. Davie, J. G. Gaines, "Convergence of numerical schemes for the solution of parabolic stochastic partial differential equations", Math. Comp. 70, 2001。
- A. Jentzen, P. E. Kloeden, "Overcoming the order barrier in the numerical approximation of stochastic partial differential equations with additive space-time noise", Proc. R. Soc. A 465, 2009。
- A. Debussche, J. Printems, "Weak order for the discretization of the stochastic heat equation", Math. Comp. 78, 2009。
- S. A. Isaacson, "The reaction-diffusion master equation as an asymptotic approximation of diffusion to a small target", SIAM J. Appl. Math. 70, 2009。
- S. Hellander, A. Hellander, L. Petzold, "Reaction-diffusion master equation in the microscopic limit", Phys. Rev. E 85, 2012。
- M. Huebner, B. L. Rozovskii, "On asymptotic properties of maximum likelihood estimators for parabolic stochastic PDE's", Probab. Theory Related Fields 103, 1995。
- I. Cialenco, "Statistical inference for SPDEs: an overview", Stat. Inference Stoch. Process. 21, 2018。
- M. Bibinger, M. Trabs, "Volatility estimation for stochastic PDEs using high-frequency observations", Stochastic Process. Appl. 130, 2020。
- R. Altmeyer, M. Reiß, "Nonparametric estimation for linear SPDEs from local measurements", Ann. Appl. Probab. 31, 2021。
- L. Mytnik, E. Perkins, "Pathwise uniqueness for stochastic heat equations with Hölder continuous coefficients: the white noise case", Probab. Theory Related Fields 149, 2011。
- T. Shiga, "Stepping stone models in population genetics and population dynamics", in: Stochastic Processes in Physics and Engineering (Bielefeld, 1986), Math. Appl. 42, Reidel, 1988, 345–355。
