---
tags:
  - 確率微分方程式
  - Fokker–Planck方程式
  - 生成作用素
  - マルチンゲール問題
  - Markov半群
  - 関数不等式
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-24
---

# SDE・生成作用素・半群・Fokker–Planck方程式・マルチンゲールの接続

> [!note] このノートの位置づけ
> 設計書ではなく、最難関部分の数理的核心を先に書いた学習者向けノートである。PR5・PR6の章に展開する前提で、定義、定理（仮定つき）、証明または導出、例、反例の順に書く。完全な証明を付けたのは、(a) Itôの公式 ⇒ マルチンゲール問題 ⇒ 弱形式FP方程式、(b) Poincaré不等式 ⇔ $L^2$ 指数減衰、(c) 1次元の定常解の公式と多次元の可逆性の特徴づけ、(d) 時間反転公式（密度の滑らかさを仮定）、(e) 基底状態変換、の5つである。検算の範囲と未検証の主張は§14にまとめた。

## 0. 位置づけ・記法・ラベル

### 0.1 このノートの主張

拡散過程には、道ごとのSDE、道空間上の確率測度、Markov半群、生成作用素、測度の発展方程式という5通りの記述がある。教科書はどれか1つを主役にするが、研究で必要になるのは記述どうしの翻訳であり、翻訳には毎回仮定が要る。このノートは翻訳表を「矢印ごとの仮定」と「矢印が壊れる例」つきで与える。PR4〜PR9、M7、PH6・PH7、MB2・MB3、SV2・SV4 の各冊はこの表のどこかを使うので、ここを共通の参照点にする。

### 0.2 記法と常設の仮定

- 状態空間は $\mathbb{R}^d$、$W$ は $m$ 次元標準Brown運動、$b:\mathbb{R}^d\to\mathbb{R}^d$、$\sigma:\mathbb{R}^d\to\mathbb{R}^{d\times m}$、$a=\sigma\sigma^\top$。SDEは $dX_t=b(X_t)\,dt+\sigma(X_t)\,dW_t$（Itô型）。
- 生成作用素（微分作用素としての表示）と形式的随伴、確率流は次のとおり。

$$
\begin{align*}
Lf &= \sum_i b_i\,\partial_i f+\frac12\sum_{i,j}a_{ij}\,\partial_i\partial_j f,\\
L^*p &= -\sum_i\partial_i(b_i p)+\frac12\sum_{i,j}\partial_i\partial_j(a_{ij}p),\\
J_i &= b_i p-\frac12\sum_j\partial_j(a_{ij}p),\qquad L^*p=-\nabla\cdot J .
\end{align*}
$$

- 以下 $\nabla\cdot(ap)$ は第 $i$ 成分が $\sum_j\partial_j(a_{ij}p)$ のベクトルを表す。
- 既存ノート「フォッカープランク方程式調査_1021」の $a(x,t)$（ドリフト）はここでの $b$、$b^2(x,t)$（拡散）はここでの $a=\sigma^2$ である。文字 $a$ の意味が入れ替わるので注意する。
- $C_c^\infty$：コンパクト台の滑らかな関数。$C_0$：無限遠で $0$ に収束する連続関数（上限ノルム）。$C_b$：有界連続関数。$\mathcal{M}$：有限符号付きBorel測度（全変動ノルム）。$\langle\mu,f\rangle=\int f\,d\mu$。
- carré du champ を $\Gamma(f,g)=\frac12\{L(fg)-fLg-gLf\}=\frac12\nabla f^\top a\,\nabla g$、$\Gamma(f)=\Gamma(f,f)$ と書く。
- 仮定の略号。**(H0)** $b,\sigma$ はBorel可測で局所有界。**(Lip)** $b,\sigma$ は大域Lipschitz。**(UE)** 一様楕円性：ある $\lambda>0$ で $\xi^\top a(x)\xi\ge\lambda\lvert\xi\rvert^2$。**(Sm)** $b\in C^1$、$a\in C^2$。

### 0.3 ラベル

各主張に、【証明】（このノートで厳密に示した）、【形式的導出】（発見的議論。厳密化に必要な条件を付記）、【引用】（文献の定理。証明は書かない）を付ける。

## 1. 拡散過程の5つの顔

| 顔 | 対象 | 住む空間 | 主な道具 |
|---|---|---|---|
| (i) 道ごとのSDE | $X_t(\omega)$ と駆動ノイズ $W$ | フィルトレーションつき確率空間 | Itô積分、逐次近似、Gronwall |
| (ii) 道空間上の法則 | $C([0,\infty);\mathbb{R}^d)$ 上の確率測度 $P_x$ | 確率測度の空間 | マルチンゲール問題、緊密性、Girsanov |
| (iii) Markov半群 | $P_tf(x)=E_x[f(X_t)]$ | $C_0$、$C_b$、$L^2(\pi)$ | 半群論、関数不等式 |
| (iv) 生成作用素 | $(A,\mathcal{D}(A))$ と $\partial_tu=Lu$ | 同上 | 楕円型・放物型PDE、スペクトル理論 |
| (v) 双対半群 | $\mu_t=\mu_0P_t$ と $\partial_tp=L^*p$ | $\mathcal{M}=C_0^*$、$L^1$ | 弱解、エントロピー、最適輸送 |

矢印とその条件、壊れ方を先にまとめる。詳細は括弧内の節で扱う。

| 矢印 | 中身 | 成り立つ条件 | 壊れる例 |
|---|---|---|---|
| (i)→(ii) | Itôの公式（§2） | 解があれば常に局所マルチンゲール問題の解 | $f\notin C_c^2$ では真のマルチンゲールとは限らない（3次元Brown運動と $1/\lvert x\rvert$） |
| (ii)→(i) | 弱解の構成（§3） | 弱解は常に作れる（$\sigma$ が退化すれば確率空間を拡張）。強解には道ごとの一意性が要る | Tanakaの方程式（強解なし） |
| (ii)→(iii) | Markov性（§3） | マルチンゲール問題の適切性 | $dX=\lvert X\rvert^\alpha dW$、$0<\alpha<\tfrac12$（法則が一意でない） |
| (iii)→(iv) | 生成作用素（§4） | 半群の強連続性 | $C_b$ 上の熱半群は強連続でない |
| (iv)→(iii) | Hille–Yosida（§4） | 定義域の指定と値域条件 | 半直線上の $\frac12f''$：境界条件ごとに別の半群 |
| (iii)→(v) | 双対（§6） | 常に（弱＊位相で） | 全変動ノルムでは連続でない |
| (v)→(ii) | 重ね合わせ原理（§6） | 係数の可積分性 | 法則が一意でなければFP解も一意でない |
| (iv)↔(v) | 形式的随伴（§6） | (Sm) と密度の滑らかさ | 退化拡散で密度が無い |

5つの顔が全部そろって互いに同値になるのは、たとえば (Lip) と (UE) と係数の有界性・滑らかさを仮定した場合である。研究で出会うモデル（多項式ドリフト、$\sqrt{x}$ 型拡散、境界つき、退化ノイズ）は、たいていどれかの仮定を外しているので、どの矢印が残るかを個別に確かめる必要がある。

## 2. Itôの公式からマルチンゲール問題、弱形式FP方程式へ

### 2.1 Itôの公式とマルチンゲール

**定理 2.1**【証明】 (H0) を仮定し、$(X,W)$ がある確率空間上でSDEを満たす連続適合過程（弱解）であるとする。$f\in C^2(\mathbb{R}^d)$ に対して

$$
M^f_t:=f(X_t)-f(X_0)-\int_0^tLf(X_s)\,ds=\int_0^t\nabla f(X_s)^\top\sigma(X_s)\,dW_s
$$

は連続局所マルチンゲールで、$[M^f]_t=\int_0^t2\Gamma(f)(X_s)\,ds$ である。さらに $f\in C_c^2$ なら $M^f$ は真のマルチンゲールである。

*証明.* $X$ は連続セミマルチンゲールで、$X^i_t=X^i_0+\int_0^tb_i(X_s)ds+\sum_k\int_0^t\sigma_{ik}(X_s)dW^k_s$ だから、共変分は $d[X^i,X^j]_t=\sum_k\sigma_{ik}\sigma_{jk}(X_t)\,dt=a_{ij}(X_t)\,dt$ である。Itôの公式

$$
df(X_t)=\sum_i\partial_if(X_t)\,dX^i_t+\frac12\sum_{i,j}\partial_i\partial_jf(X_t)\,d[X^i,X^j]_t
$$

に代入すると、$dt$ の係数が $Lf(X_t)$、残りが $\nabla f^\top\sigma\,dW$ となる。被積分関数 $\nabla f(X_s)^\top\sigma(X_s)$ は連続適合過程と局所有界関数の合成なので道ごとに局所有界であり、確率積分は連続局所マルチンゲールである。二次変分は $\int_0^t\lvert\sigma^\top\nabla f\rvert^2(X_s)ds=\int_0^t\nabla f^\top a\nabla f(X_s)ds$。$f\in C_c^2$ のときは $Lf$ が有界（台の上で $b,a$ が有界）なので、$\sup_{s\le t}\lvert M^f_s\rvert\le2\lVert f\rVert_\infty+t\lVert Lf\rVert_\infty$。局所化列 $\tau_n\uparrow\infty$ に対する $E[M^f_{t\wedge\tau_n}\mid\mathcal{F}_s]=M^f_{s\wedge\tau_n}$ で $n\to\infty$ とすれば、有界収束定理（条件つき期待値版）によりマルチンゲール性が従う。$\square$

**系 2.2（Dynkinの公式）**【証明】 $f\in C_c^2$、$\tau$ を $E[\tau]<\infty$ の停止時刻とすると $E[f(X_\tau)]=E[f(X_0)]+E\big[\int_0^\tau Lf(X_s)ds\big]$。

*証明.* 任意停止定理より $E[M^f_{t\wedge\tau}]=0$。$t\to\infty$ で、$f(X_{t\wedge\tau})$ には有界収束、$\int_0^{t\wedge\tau}Lf\,ds$ には優関数 $\lVert Lf\rVert_\infty\tau$ による優収束を使う。$\square$

有界領域 $G$ からの脱出時刻 $\tau_G$ までしか使わないなら、$f\in C^2(\overline{G})$ で十分である（$G$ の外で $f$ を切り落としても $\tau_G$ までの値は変わらない）。

### 2.2 弱形式のFokker–Planck方程式

**定理 2.3**【証明】 定理2.1の仮定のもとで $\mu_t$ を $X_t$ の分布とする。任意の $f\in C_c^2$ と $t\ge0$ に対して

$$
\int f\,d\mu_t-\int f\,d\mu_0=\int_0^t\!\!\int Lf\,d\mu_s\,ds .
$$

さらに $b,\sigma$ が連続なら $t\mapsto\int f\,d\mu_t$ は $C^1$ 級で $\frac{d}{dt}\int f\,d\mu_t=\int Lf\,d\mu_t$。

*証明.* $E[M^f_t]=0$ を書き直すと $E[f(X_t)]-E[f(X_0)]=E\big[\int_0^tLf(X_s)ds\big]$。$Lf$ は有界可測なのでFubiniの定理で期待値と時間積分を交換でき、主張の式を得る。$b,\sigma$ が連続なら $Lf\in C_c$ で、道の連続性と有界収束により $s\mapsto E[Lf(X_s)]$ は連続。連続関数の不定積分は $C^1$ 級である。$\square$

時間に依存する試験関数 $f\in C_c^{1,2}([0,T]\times\mathbb{R}^d)$ では、同じ証明で $\int f(t,\cdot)d\mu_t-\int f(0,\cdot)d\mu_0=\int_0^t\!\int(\partial_s+L)f\,d\mu_s\,ds$ となる。

**命題 2.4（強形式）**【証明】 (Sm) を仮定し、$\mu_t(dx)=p(t,x)dx$ で $p\in C^{1,2}((0,T)\times\mathbb{R}^d)$ とする。このとき $(0,T)\times\mathbb{R}^d$ 上で各点で $\partial_tp=L^*p$。

*証明.* $f\in C_c^\infty$ に対し、定理2.3と積分記号下の微分（$f$ の台がコンパクトなので正当）から $\int f\,\partial_tp\,dx=\int(Lf)\,p\,dx$。右辺を部分積分すると、$f$ の台がコンパクトなので境界項は消えて $\int f\,L^*p\,dx$ となる。$\int f(\partial_tp-L^*p)dx=0$ がすべての $f\in C_c^\infty$ で成り立ち、$\partial_tp-L^*p$ は連続なので、変分法の基本補題により恒等的に $0$ である。$\square$

ここまでで使ったのは「解が存在すること」だけであり、一意性も楕円性も使っていない。逆に言えば、弱形式FP方程式は解の法則について1時刻周辺分布の情報しか持たない。多時刻の結合分布を決めるのはマルチンゲール問題のほうである。

### 2.3 局所マルチンゲールで止まる例

**例 2.5（3次元Bessel過程の逆数）**【証明の概略と数値検算】 $B$ を $x\neq0$ から出発する3次元Brown運動、$f(y)=1/\lvert y\rvert$ とする。$B$ は確率1で原点に到達せず、原点の外で $\Delta f=0$ なので、$f(B_t)$ は連続局所マルチンゲールである。しかしGauss分布に対するNewtonの球殻定理から

$$
E_x\!\left[\frac{1}{\lvert B_t\rvert}\right]=\frac{1}{\lvert x\rvert}\,\mathrm{erf}\!\left(\frac{\lvert x\rvert}{\sqrt{2t}}\right)<\frac{1}{\lvert x\rvert}\qquad(t>0)
$$

で、期待値が時間とともに減る。したがって真のマルチンゲールではない（非負の優マルチンゲールである）。$\lvert x\rvert=1$ で $t=0.5,1,4$ のモンテカルロ値は $0.844,0.683,0.383$、公式の値は $0.843,0.683,0.383$ で一致した（§14）。

教訓：$Lf=0$ から $E_x[f(X_t)]=f(x)$ を結論するには $f$ の増大度や一様可積分性の確認が要る。検証定理（§5）で増大度条件が現れるのはこのためである。

## 3. マルチンゲール問題から弱解へ：適切性とMarkov性

### 3.1 定義

**定義 3.1** $\Omega=C([0,\infty);\mathbb{R}^d)$、$X_t(\omega)=\omega(t)$、$(\mathcal{F}_t)$ を座標過程の生成するフィルトレーションとする。$\Omega$ 上の確率測度 $P$ が $(b,a)$ に対する**マルチンゲール問題**の解で初期分布が $\mu_0$ であるとは、$P\circ X_0^{-1}=\mu_0$ かつすべての $f\in C_c^\infty$ で $M^f$ が $P$ のもとでマルチンゲールであることをいう。すべての初期点 $x$ に対して解 $P_x$ が存在して一意であるとき、マルチンゲール問題は**適切**であるという。

定義に現れるのは $(b,a)$ だけで、$\sigma$ は現れない。$a=\sigma\sigma^\top$ を満たす $\sigma$ は一意でない（直交行列 $O$ に対し $\sigma O$ も同じ $a$ を与える）が、法則は $a$ だけで決まる。$\sigma$ の選び方は道ごとの構成 (i) にしか影響しない。

### 3.2 マルチンゲール問題の解は弱解である

**補題 3.2**【証明】 (H0) のもとで $P$ がマルチンゲール問題の解なら、$M^i_t:=X^i_t-X^i_0-\int_0^tb_i(X_s)ds$ は連続局所マルチンゲールで、$[M^i,M^j]_t=\int_0^ta_{ij}(X_s)ds$。

*証明.* $\tau_n$ を半径 $n$ の球からの脱出時刻とする。球の上で $f_n(x)=x_i$ となる $f_n\in C_c^\infty$ をとると、$M^{f_n}_{t\wedge\tau_n}=M^i_{t\wedge\tau_n}$ はマルチンゲールである。道は $[0,\infty)$ 上で連続なので $\tau_n\uparrow\infty$ で、$M^i$ は局所マルチンゲール。同様に球の上で $x_ix_j$ に一致する関数を使うと、$L(x_ix_j)=b_ix_j+b_jx_i+a_{ij}$ より

$$
X^i_tX^j_t-\int_0^t\big(b_iX^j+b_jX^i+a_{ij}\big)(X_s)\,ds
$$

は局所マルチンゲール。一方、部分積分公式と $dX^i=dM^i+b_i\,dt$ から

$$
X^i_tX^j_t-\int_0^t\big(b_iX^j+b_jX^i\big)(X_s)\,ds-[M^i,M^j]_t
$$

も局所マルチンゲール。差をとると $[M^i,M^j]_t-\int_0^ta_{ij}(X_s)ds$ は $0$ から出発する有界変動の連続局所マルチンゲールなので恒等的に $0$ である。$\square$

**定理 3.3**【非退化の場合は証明、一般の場合は引用】 (H0) のもとで $P$ をマルチンゲール問題の解とする。

1. $d=m$ で $\sigma(x)$ が各点で可逆、$\sigma^{-1}$ が局所有界なら、$W_t:=\int_0^t\sigma^{-1}(X_s)\,dM_s$ は $(\Omega,\mathcal{F},(\mathcal{F}_t),P)$ 上のBrown運動で、$(X,W)$ はSDEの弱解である。
2. $\sigma$ が退化する場合も、確率空間を独立なBrown運動で拡張すれば、その上にBrown運動 $W$ がとれて $(X,W)$ は弱解になる。

*1の証明.* 補題3.2より $[W^k,W^l]_t=\int_0^t(\sigma^{-1}a\,\sigma^{-\top})_{kl}(X_s)ds=\delta_{kl}t$。Lévyの特徴づけにより $W$ はBrown運動。$\int_0^t\sigma(X_s)dW_s=\int_0^t\sigma\sigma^{-1}(X_s)dM_s=M_t$ なので $X_t=X_0+\int_0^tb\,ds+\int_0^t\sigma\,dW$。$\square$

2は、$\sigma$ の零空間の方向に独立なBrown運動を補って $W$ を構成する（Karatzas–Shreve 5.4節、Ikeda–Watanabe 第IV章）。$\sigma\equiv0$ の極端な場合を考えれば、元の空間にノイズが無いので拡張が必要なことがわかる。

定理2.1と合わせると、「弱解が存在する」と「マルチンゲール問題の解が存在する」は同値で、「法則の一意性」と「マルチンゲール問題の解の一意性」も同値である。

### 3.3 適切性の十分条件と帰結

**定理 3.4（Stroock–Varadhan）**【引用】 $a$ が有界連続で各点で正定値、$b$ が有界Borel可測なら、マルチンゲール問題は適切である。有界性は爆発を防ぐ増大度条件に緩められる。

**定理 3.5（Yamada–Watanabe）**【引用】 弱解が存在し道ごとの一意性が成り立てば、強解が存在し法則も一意である。(Lip) のもとでは逐次近似で強解の存在と道ごとの一意性が直接示せる。1次元では $\sigma$ が $1/2$-Hölder連続、$b$ がLipschitzなら道ごとの一意性が成り立つ（$\sqrt{x}$ 型拡散を扱える根拠）。

**定理 3.6**【引用】 マルチンゲール問題が適切なら、$(P_x)$ は強Markov族である（Stroock–Varadhan 第6章）。また、どの初期分布についても「同じ初期分布を持つ任意の2つの解の1時刻周辺分布が一致する」が成り立つなら、有限次元分布も一致する（Ethier–Kurtz 第4章4節）。

後半は重要である。1時刻周辺分布の一意性、すなわちFP方程式の測度値解の一意性が、すべての初期分布について成り立てば、マルチンゲール問題の一意性が従う。前進方程式の一意性という解析の問題と、法則の一意性という確率論の問題が、ここで同じものになる（§6.4）。

### 3.4 矢印が壊れる例

**例 3.7（Tanaka）**【引用】 $dX_t=\mathrm{sgn}(X_t)dW_t$、$X_0=0$（$\mathrm{sgn}(0)=1$）。任意の解はLévyの特徴づけによりBrown運動なので法則は一意。$X$ をBrown運動として $W=\int\mathrm{sgn}(X)dX$ と置けば弱解になる。しかし $-X$ も同じ $W$ に対する解になり（$X$ が $0$ にいる時間のLebesgue測度は $0$）、道ごとの一意性は成り立たない。さらに $W$ の生成するフィルトレーションは $\lvert X\rvert$ のそれに一致し、$X$ の符号を決められないので、強解は存在しない。

**例 3.8（Girsanov）**【引用】 $dX_t=\lvert X_t\rvert^\alpha dW_t$、$X_0=0$、$0<\alpha<\frac12$。$X\equiv0$ は解であり、時間変更したBrown運動として恒等的に $0$ でない解も作れるので、法則は一意でない。$\alpha\ge\frac12$ では $0$ にとどまる解しかない。一般に $dX=\sigma(X)dW$ では、$\sigma$ の零点集合と $\sigma^{-2}$ が局所可積分でない点の集合が一致することが、すべての初期値で弱解が存在して法則が一意であるための必要十分条件である（Engelbert–Schmidt）。

例3.8では、$\mu_t\equiv\delta_0$ も、非自明な解の周辺分布も、同じ弱形式FP方程式 $\frac{d}{dt}\int f\,d\mu_t=\frac12\int\lvert x\rvert^{2\alpha}f''\,d\mu_t$ を満たす。FP方程式の解の非一意性の最も単純な例である。

## 4. 半群論：Feller半群・Hille–Yosida・芯と定義域

### 4.1 Feller半群と生成作用素

**定義 4.1** $C_0(\mathbb{R}^d)$ 上の線形作用素の族 $(P_t)_{t\ge0}$ が**Feller半群**であるとは、(a) $P_0=I$、$P_{t+s}=P_tP_s$、(b) $0\le f\le1$ なら $0\le P_tf\le1$、(c) $t\downarrow0$ で $\lVert P_tf-f\rVert_\infty\to0$、を満たすことをいう。**生成作用素** $(A,\mathcal{D}(A))$ を、$\mathcal{D}(A)=\{f\in C_0:\lim_{t\downarrow0}(P_tf-f)/t$ が上限ノルムで存在$\}$、$Af$ をその極限、で定める。（「Feller」を $C_b\to C_b$ の意味で使う文献もあるので、引用時は定義を確認する。）

**命題 4.2**【証明】 $f\in\mathcal{D}(A)$ なら $P_tf\in\mathcal{D}(A)$ で、$\frac{d}{dt}P_tf=AP_tf=P_tAf$、$P_tf-f=\int_0^tP_sAf\,ds$。

*証明.* $h\downarrow0$ で $\frac{P_h-I}{h}P_tf=P_t\frac{P_hf-f}{h}\to P_tAf$（$P_t$ は縮小）。よって $P_tf\in\mathcal{D}(A)$、$AP_tf=P_tAf$ で、これが右微分。左微分は $\frac{P_tf-P_{t-h}f}{h}=P_{t-h}\frac{P_hf-f}{h}$ と書き、$\lVert P_{t-h}\frac{P_hf-f}{h}-P_tAf\rVert\le\lVert\frac{P_hf-f}{h}-Af\rVert+\lVert P_{t-h}Af-P_tAf\rVert\to0$。積分形は連続微分可能なBanach空間値関数に対する微積分の基本定理。$\square$

積分形 $P_tf-f=\int_0^tP_sAf\,ds$ を点 $x$ で評価すればDynkinの公式 $E_x[f(X_t)]-f(x)=E_x[\int_0^tAf(X_s)ds]$、初期分布 $\mu_0$ で積分すれば弱形式FP方程式になる。つまり、半群の基本公式、$M^f$ のマルチンゲール性（の期待値）、弱形式FP方程式は、同じ恒等式を3つの言葉で書いたものである。

### 4.2 Hille–Yosidaの定理と正値最大値原理

**定理 4.3（Hille–Yosida、Lumer–Phillips型）**【引用】 Banach空間上の線形作用素 $A$ が強連続縮小半群の生成作用素であるための必要十分条件は、(1) $\mathcal{D}(A)$ が稠密、(2) 散逸的：$\lVert\lambda f-Af\rVert\ge\lambda\lVert f\rVert$（$\lambda>0$）、(3) ある $\lambda>0$ で $\mathrm{Ran}(\lambda-A)$ が全空間、である。

**定理 4.4（Feller半群版）**【引用】 $C_0$ 上の作用素 $(A,\mathcal{D})$ の閉包がFeller半群を生成するための必要十分条件は、(1) $\mathcal{D}$ が稠密、(2) **正値最大値原理**：$f\in\mathcal{D}$、$f(x_0)=\sup f\ge0$ なら $Af(x_0)\le0$、(3) ある $\lambda>0$ で $\mathrm{Ran}(\lambda-A)$ が稠密、である（Ethier–Kurtz 第4章2節）。

**補題 4.5**【証明】 正値最大値原理を満たす作用素は散逸的である。

*証明.* $f\in\mathcal{D}$ に対し $\lvert f(x_0)\rvert=\lVert f\rVert$ となる $x_0$ をとる（$f\in C_0$ なので存在する）。$f(x_0)\ge0$ としてよい（そうでなければ $-f$ を考える）。$Af(x_0)\le0$ だから $\lVert\lambda f-Af\rVert\ge\lambda f(x_0)-Af(x_0)\ge\lambda\lVert f\rVert$。$\square$

**補題 4.6**【証明】 $L$ は $C_c^2$ 上で正値最大値原理を満たす。

*証明.* 最大点 $x_0$ では $\nabla f(x_0)=0$ で、Hesse行列 $H=\nabla^2f(x_0)$ は半負定値。よって $Lf(x_0)=\frac12\mathrm{tr}(aH)=\frac12\sum_k\sigma_{\cdot k}^\top H\,\sigma_{\cdot k}\le0$（$\sigma_{\cdot k}$ は $\sigma$ の第 $k$ 列）。$\square$

この3つから読み取れることを整理する。

- 条件(1)(2)は2階の（退化を許す）楕円型という形だけから自動的に従う。難しいのは値域条件(3)で、これは $\lambda u-Lu=g$ が稠密な $g$ について $\mathcal{D}$ の中で解けることを意味する。楕円型PDEの可解性・正則性理論が入るのはここである。逆にSDEを先に解いて半群を作れば、値域条件を解析的に確かめる必要がなくなる。SDEとPDEは互いの存在定理の代わりになる。
- 逆向きの定理もある。$C_c^\infty$ 上で定義されて正値最大値原理を満たす作用素は、2階の拡散項、1階のドリフト項、消滅項、非局所的なジャンプ積分項の和に限られる（Courrègeの定理【引用】）。3階以上の微分項を持つ「生成作用素」は存在しない。物理でKramers–Moyal展開を3次以上の有限次で打ち切ると正値性が壊れること（Pawulaの定理）と同じ事実である。

### 4.3 芯と定義域：生成作用素は微分作用素そのものではない

**定義 4.7** 部分空間 $\mathcal{C}\subset\mathcal{D}(A)$ が $A$ の**芯**（core）であるとは、$A\vert_{\mathcal{C}}$ の閉包が $A$ に一致することをいう。

生成作用素は「微分作用素 $L$」ではなく「$L$ をある芯の上で考えたものの閉包」であり、定義域まで含めて1つの対象である。$C_c^\infty$ が芯になるかどうかは定理であって自明ではない。

**定理 4.8**【証明の概略。類似の定理は Ethier–Kurtz 第8章】 $b,\sigma$ が $C^2$ 級で1階・2階導関数が有界なら、SDEの解の半群は $C_0(\mathbb{R}^d)$ 上のFeller半群で、$C_c^\infty$ はその生成作用素の芯である。このとき $C_c^\infty$ 上の $L$ が半群を一意に決める。

*概略.* $b,\sigma$ は高々線形増大なので、$(1+\lvert x\rvert^2)^{-p/2}$ にItôの公式を使うと、すべての $p,R$ で $P_x(\lvert X_t\rvert\le R)=O(\lvert x\rvert^{-p})$ となり、$P_t$ は $C_0$ を保つ。解の初期値に関する1階・2階微分のモーメントは $x$ について一様に有界なので、$f\in C_c^\infty$ に対する $u=P_tf$ は $C^2$ 級で、Cauchy–Schwarzの不等式により $u,\nabla u,\nabla^2u$ は $\lvert x\rvert$ のどの負べきよりも速く減衰する。$\chi\in C_c^\infty$ を原点の近くで $1$ となる関数とし、$u_n=\chi(\cdot/n)u$ と切り落とすと、$a=O(\lvert x\rvert^2)$、$b=O(\lvert x\rvert)$ なので $u_n\to u$、$Lu_n\to Lu$ が一様に成り立つ。$u_n$ を軟化すれば、$u$ は $L\vert_{C_c^\infty}$ の閉包の定義域に入る。$\{P_tf\}$ の張る空間は稠密で $P_t$ について不変だから芯であり【引用：Ethier–Kurtz 第1章】、したがって $C_c^\infty$ も芯である。$\square$

**例 4.9（同じ微分作用素、異なる半群）**【引用】 半直線 $[0,\infty)$ 上で内部の作用が $\frac12f''$ である過程は1つではない。

| 原点での挙動 | 定義域の境界条件 |
|---|---|
| 吸収して消滅 | $f(0)=0$ |
| 反射 | $f'(0)=0$ |
| 弾性（局所時間に比例する率で消滅） | $f'(0)=\kappa f(0)$、$\kappa>0$ |
| 粘着（原点に正の時間とどまる） | $\frac12f''(0)=\theta f'(0)$、$\theta>0$ |
| 停止（原点で止まり続ける） | $f''(0)=0$ |

どの生成作用素も $C_c^\infty((0,\infty))$ 上では $\frac12f''$ に一致する。したがって $C_c^\infty((0,\infty))$ はどれの芯でもなく、その上の閉包は小さすぎて値域条件を満たさない。境界条件は定義域の一部として生成作用素に含まれている。粘着条件の符号は正値最大値原理で確かめられる（原点で正の最大なら $f'(0)\le0$ なので $Af(0)=\theta f'(0)\le0$）。

### 4.4 どの関数空間で考えるか

| 空間 | 半群の性質 | 主な用途 |
|---|---|---|
| $C_0$ | Feller半群。最大値原理が使える | 過程の構成、近似定理（Trotter–Kurtz） |
| $C_b$ | 一般には強連続でない | 弱収束、粘性解 |
| $L^2(\pi)$ | 不変測度 $\pi$ があれば強連続縮小。可逆なら自己共役 | スペクトル、収束速度、中心極限定理 |
| $L^1(dx)$ | 密度の発展 | FP方程式、エントロピー |
| $\mathcal{M}$ | 双対半群。弱＊連続のみ | 測度値解 |

- 熱半群は $C_b(\mathbb{R})$ 上で強連続でない。$f(x)=\sin(x^2)$ では、$\lvert x\rvert$ が大きいところで $P_tf(x)$ は振動が平均されてほぼ $0$ になり、$\sup_x\lvert P_tf(x)-f(x)\rvert$ は $t\downarrow0$ で $0$ に収束しない。Ornstein–Uhlenbeck半群は一様連続有界関数の空間でも強連続でない（$f=\sin$ で $f(e^{-\theta t}x)$ と $f(x)$ の差の上限が $0$ に収束しない）。
- $\pi$ が不変なら $P_t$ は $L^p(\pi)$（$1\le p\le\infty$）の縮小である。【証明】Jensenの不等式で $\lvert P_tf\rvert^p\le P_t\lvert f\rvert^p$、両辺を $\pi$ で積分して不変性を使う。$\square$

## 5. 後退方程式とFeynman–Kac型の検証定理

### 5.1 半群から後退方程式へ

**定理 5.1**【証明】 $f\in\mathcal{D}(A)$ なら $u(t)=P_tf$ は、$u\in C^1([0,\infty);C_0)$、$u(t)\in\mathcal{D}(A)$、$u'(t)=Au(t)$、$u(0)=f$ を満たすただ1つの関数である。

*証明.* 存在は命題4.2。一意性：$v$ を別の解、$t>0$ を固定し $w(s)=P_{t-s}v(s)$（$0\le s\le t$）と置く。

$$
\frac{w(s+h)-w(s)}{h}=P_{t-s-h}\frac{v(s+h)-v(s)}{h}+\frac{P_{t-s-h}-P_{t-s}}{h}v(s)
$$

で、第1項は $P_{t-s}v'(s)$ に、第2項は $v(s)\in\mathcal{D}(A)$ より $-P_{t-s}Av(s)$ に収束する。$v'=Av$ だから $w'\equiv0$、よって $v(t)=w(t)=w(0)=P_tf$。$\square$

これは抽象的Cauchy問題の解であり、「$u\in C^{1,2}$ で各点で $\partial_tu=Lu$」という古典解とは別の主張である。古典解になるには正則性の定理が要る。

**定理 5.2**【引用】 $u(t,x)=E_x[f(X_t)]$ が $C^{1,2}$ 級で $\partial_tu=Lu$ を各点で満たす十分条件。

1. （確率論的経路）$b,\sigma$ が $C^2$ 級で1階・2階導関数が有界、$f\in C^2$ で2階までの導関数が多項式増大。証明は解の初期値に関する微分可能性による（Friedman 1975 第5章）。$f$ の滑らかさが $u$ に遺伝するだけで、平滑化は起きない。
2. （解析的経路）(UE) と、$a,b$ の有界性・Hölder連続性。基本解 $p(t,x,y)$ が存在し、$f$ が有界連続なだけで $t>0$ において $u\in C^{1,2}$ となる（平滑化効果。Friedman 1964）。

**例 5.3（古典解にならない）** $\sigma\equiv0$、$b\equiv1$ なら $u(t,x)=f(x+t)$ で、$f$ が微分可能でなければ $u$ もそうである。退化したノイズは平滑化しない。この場合、後退方程式は弱い意味（超関数解・粘性解）でしか成り立たない。

### 5.2 検証定理：PDEの解から確率表現へ

**定理 5.4（Feynman–Kac型の検証定理）**【証明】 $b,\sigma$ は連続で線形増大 $\lvert b(x)\rvert+\lvert\sigma(x)\rvert\le K(1+\lvert x\rvert)$ を満たすとする。$c\ge0$ と $g$ は連続、$\lvert g(x)\rvert\le K(1+\lvert x\rvert^q)$ とする。$u\in C^{1,2}((0,T]\times\mathbb{R}^d)\cap C([0,T]\times\mathbb{R}^d)$ が

$$
\partial_tu=Lu-cu+g,\qquad u(0,\cdot)=f,\qquad\sup_{t\le T}\lvert u(t,x)\rvert\le K(1+\lvert x\rvert^q)
$$

を満たすなら、$x$ から出発する任意の弱解 $X$ と $t\le T$ に対して

$$
u(t,x)=E_x\!\left[f(X_t)\,e^{-\int_0^tc(X_r)dr}+\int_0^tg(X_s)\,e^{-\int_0^sc(X_r)dr}ds\right].
$$

特に、多項式増大の範囲で古典解は一意である。また、分布を決めるのに十分な族の $f$（たとえば $C_c^\infty$）について古典解が存在すれば、弱解の1時刻周辺分布は一意に決まる。

*証明.* $t$ を固定し、$C_s=\int_0^sc(X_r)dr$、$Y_s=e^{-C_s}u(t-s,X_s)$（$0\le s<t$）と置く。Itôの公式と方程式から

$$
dY_s=e^{-C_s}\big(-\partial_tu+Lu-cu\big)(t-s,X_s)\,ds+e^{-C_s}\nabla u^\top\sigma\,dW_s=-e^{-C_s}g(X_s)\,ds+e^{-C_s}\nabla u^\top\sigma\,dW_s .
$$

$\tau_n$ を半径 $n$ の球からの脱出時刻、$\varepsilon>0$ とする。$[0,(t-\varepsilon)\wedge\tau_n]$ 上で被積分関数 $e^{-C_s}\nabla u^\top\sigma$ は有界なので確率積分の期待値は $0$ で、

$$
u(t,x)=E_x\!\left[Y_{(t-\varepsilon)\wedge\tau_n}+\int_0^{(t-\varepsilon)\wedge\tau_n}e^{-C_s}g(X_s)\,ds\right].
$$

線形増大のもとでは解は爆発せず、すべての $p\ge1$ で $E_x[\sup_{s\le T}\lvert X_s\rvert^p]<\infty$ である【引用：標準的なモーメント評価】。$\varepsilon\downarrow0$、$n\to\infty$ とすると、$u$ の $[0,T]\times\mathbb{R}^d$ 上の連続性から被積分量は概収束し、$K(1+\sup_{s\le T}\lvert X_s\rvert^q)(1+T)$ が可積分な優関数になる。優収束定理で主張を得る。$\square$

増大度条件を外すと一意性は壊れる。

- **Tychonoffの例**【引用】 熱方程式 $\partial_tu=\frac12\partial_x^2u$、$u(0,\cdot)=0$ には恒等的に $0$ でない古典解がある。その解は $e^{cx^2}$ より速く増大する。$\lvert u\rvert\le Ce^{c\lvert x\rvert^2}$ の範囲では一意である。
- **爆発と有界解の非一意性**【引用】 爆発時刻を $\zeta$ とする。$u_1\equiv1$ と $u_2(t,x)=P_x(\zeta>t)$ は、（$u_2$ の正則性のもとで）どちらも $\partial_tu=Lu$、$u(0,\cdot)=1$ の有界解である。爆発が起きないことは、$Lu=\lambda u$（$\lambda>0$）の有界な正の解が存在しないことと同値である（Khasminskiiの判定。局所的な正則性と楕円性のもとで）。§6.5の質量の欠損と同じ現象の後退側の現れである。

## 6. 前進方程式：双対半群・密度・随伴・一意性・質量の欠損

### 6.1 双対半群と3つの「随伴」

Riesz–Markovの定理で $C_0^*=\mathcal{M}$。$\mu\in\mathcal{M}$ に対し $\mu P_t(B)=\int P_t(x,B)\,\mu(dx)$ と置くと $\langle\mu P_t,f\rangle=\langle\mu,P_tf\rangle$ で、$(\mu P_t)$ が**双対半群**である。命題4.2を $\mu_0$ で積分すれば、$f\in\mathcal{D}(A)$ に対して $\frac{d}{dt}\langle\mu_t,f\rangle=\langle\mu_t,Af\rangle$。これが前進方程式の本来の形である。

双対半群は全変動ノルムでは連続でない。Brown運動で $\delta_xP_t=N(x,tI)$ だが、$\lVert N(x,tI)-\delta_x\rVert_{TV}=2$ が $t>0$ で常に成り立つ。連続性は弱＊位相でしか成り立たず、$\mathcal{M}$ 上の随伴作用素の定義域は稠密でない。

「随伴」と呼ばれるものが3つあり、混同が誤りのもとになる。

| 名前 | 定義 | 必要な仮定 |
|---|---|---|
| 形式的随伴 $L^*$ | Lebesgue測度に関する部分積分で得る微分式 | (Sm)（または超関数の意味） |
| Banach空間の随伴 $A^*$ | $\langle\mu,Af\rangle=\langle\nu,f\rangle$（$f\in\mathcal{D}(A)$）となる $\nu$ があるとき $A^*\mu=\nu$ | 定義域つきの生成作用素 |
| $L^2(\pi)$ での随伴 $L^{*,\pi}$ | $\int(Lf)g\,d\pi=\int f\,L^{*,\pi}g\,d\pi$ | 不変測度 $\pi$ |

**命題 6.1**【証明】 (Sm) を仮定し $\pi$ が正の $C^2$ 級密度を持つとする。$f,g\in C_c^\infty$ に対して $L^{*,\pi}g=\frac{1}{\pi}L^*(g\pi)$。

*証明.* $\int(Lf)\,g\pi\,dx=\int f\,L^*(g\pi)\,dx=\int f\,\frac{L^*(g\pi)}{\pi}\,\pi\,dx$。$\square$

$L^{*,\pi}$ は定常過程の時間反転の生成作用素である（§7、§11）。境界がある場合、形式的随伴の式は同じでも定義域（境界条件）が変わる（§10.4）。

### 6.2 測度値解

**定義 6.2** 漠連続な（すべての $f\in C_c$ で $t\mapsto\int f\,d\mu_t$ が連続な）劣確率測度の族 $(\mu_t)_{t\in[0,T]}$ がFP方程式の**測度値解**であるとは、各コンパクト集合 $K$ で $\int_0^T\!\int_K(\lvert b\rvert+\lvert a\rvert)d\mu_tdt<\infty$ であり、すべての $f\in C_c^\infty$ と $t$ に対して $\int f\,d\mu_t-\int f\,d\mu_0=\int_0^t\!\int Lf\,d\mu_s\,ds$ が成り立つことをいう。

定理2.3により弱解の周辺分布は測度値解である。この定義は密度の存在も係数の微分可能性も要求しない。すべての $\mu_t$ が確率測度なら、漠連続と弱連続は同値である。質量が失われる場合は弱連続とは限らない。たとえば $\sigma\equiv0$、$b=x^3$ で $x\ne0$ から出発すると、爆発時刻で質量が $1$ から $0$ に跳ぶが、漠連続ではある。

### 6.3 密度の存在と正則性

**定理 6.3**【引用】

1. (UE) と $a,b$ の有界性・Hölder連続性のもとで、遷移確率は密度 $p(t,x,y)$ を持ち、上下からGauss型の評価を受ける（Aronson）。さらに (Sm) と導関数のHölder連続性があれば、$p$ は $y$ について前進方程式 $\partial_tp=L^*_yp$ の古典解である。
2. （Hörmander）SDEをStratonovich型 $dX=V_0(X)dt+\sum_kV_k(X)\circ dW^k$ に書き、$V_0,\dots,V_m$ が滑らかで導関数が有界とする。$V_1,\dots,V_m$ と、$V_0,\dots,V_m$ との交換子を繰り返しとって得られるベクトル場全体が各点で $\mathbb{R}^d$ を張るなら、$t>0$ で $X_t$ の分布は滑らかな密度を持つ。

**例 6.4（退化していても密度がある）** $dX=V\,dt$、$dV=dW$（Kolmogorov 1934）。ノイズは $V$ にしか入らないが、$[\partial_v,v\,\partial_x]=\partial_x$ なのでHörmander条件を満たす。実際 $(X_t,V_t)$ はGauss分布で、原点出発のとき共分散行列は $\begin{pmatrix}t^3/3&t^2/2\\t^2/2&t\end{pmatrix}$、行列式は $t^4/12>0$。低減衰Langevin方程式（PH7）が密度を持つのも同じ理由である。

**例 6.5（密度が無い）** $dX^1=dW$、$dX^2=dW$（同じBrown運動）。原点出発なら分布は対角線 $\{x_1=x_2\}$ 上に集中し、$\mathbb{R}^2$ のLebesgue測度に関する密度を持たない。$a=\begin{pmatrix}1&1\\1&1\end{pmatrix}$ は階数1で、交換子はすべて $0$ である。この場合も測度値解としてのFP方程式は成り立つ。

### 6.4 一意性と重ね合わせ原理

**定理 6.6（重ね合わせ原理）**【引用：Trevisan 2016 定理2.5】 $(\mu_t)_{t\in[0,T]}$ が弱連続な確率測度の族でFP方程式の測度値解であり、$\int_0^T\!\int(\lvert b\rvert+\lvert a\rvert)\,d\mu_t\,dt<\infty$ を満たすなら、マルチンゲール問題の解 $P$ で $P\circ X_t^{-1}=\mu_t$（$t\in[0,T]$）となるものが存在する（係数が有界な場合はFigalli 2008、一般の場合はTrevisan 2016）。

帰結は2方向ある。

- マルチンゲール問題の解が一意なら、FP方程式の確率測度値解（上の可積分性を満たすもの）は一意である。
- 逆に、FP方程式の確率測度値解がすべての初期分布について一意なら、定理3.6によりマルチンゲール問題の解も一意である。

したがって「法則の一意性」と「FP方程式の確率測度値解の一意性」は実質的に同じ問題である。一意性の証明は、やりやすい側で行えばよい。係数が滑らかなら確率論側（Lipschitz条件）、係数が粗いが楕円型ならPDE側、という使い分けになる。

注意：一意性は「非負で質量1」という解のクラスの中での話である。符号つきの解まで許すとTychonoff型の非一意性が現れる。熱方程式では非負解は一意である（Widderの定理【引用】）。

### 6.5 爆発と質量の欠損

**命題 6.7**【証明】 $b,\sigma$ が局所Lipschitzで、爆発時刻 $\zeta=\lim_n\tau_n$（$\tau_n$ は半径 $n$ の球からの脱出時刻）までの解 $X$ が一意に定まるとする。$\mu_t(B):=P_x(X_t\in B,\ t<\zeta)$ はFP方程式の劣確率測度値解で、$\mu_t(\mathbb{R}^d)=P_x(\zeta>t)$ である。

*証明.* $f\in C_c^\infty$ の台が半径 $R$ の球に含まれるとする。定理2.1を $\tau_n$ で止めた過程に適用すると $E_x[f(X_{t\wedge\tau_n})]-f(x)=E_x\big[\int_0^{t\wedge\tau_n}Lf(X_s)ds\big]$。$n>R$ のとき、$\{\tau_n\le t\}$ 上では $\lvert X_{\tau_n}\rvert=n$ なので $f(X_{t\wedge\tau_n})=0$。よって $f(X_{t\wedge\tau_n})=f(X_t)1_{\{t<\tau_n\}}\to f(X_t)1_{\{t<\zeta\}}$。右辺は $\lVert Lf\rVert_\infty t$ で抑えられ、$\int_0^{t\wedge\zeta}Lf(X_s)ds$ に収束する。有界収束定理で $\int f\,d\mu_t-f(x)=\int_0^t\!\int Lf\,d\mu_s\,ds$。右辺は $t$ について連続で、$\mu_t$ の質量は $1$ 以下だから、$C_c$ の関数を $C_c^\infty$ の関数で一様近似すれば漠連続性も従う。$\square$

「$\frac{d}{dt}\int p\,dx=\int L^*p\,dx=-\int\nabla\cdot J\,dx=0$ だから全確率は保存する」という計算は、無限遠での流束が $0$ であることを暗黙に仮定している。弱形式では試験関数 $f\equiv1$ はコンパクト台を持たないので使えず、保存則は $f_n\uparrow1$ で $\int Lf_n\,d\mu_s\to0$ となる近似列がとれるかという係数の増大度の問題になる。十分条件は、$V\ge0$、$V(x)\to\infty$（$\lvert x\rvert\to\infty$）、$LV\le CV$ を満たすLyapunov関数の存在である（Khasminskii【引用】）。

**例 6.8** $dX=X^3dt+dW$。Fellerの判定で両側の無限遠に有限時間で到達し、確率1で爆発する。Euler法（発散を検出して打ち切る）による数値実験では、$X_0=0$ から出発して爆発していない割合は $t=1,2,4$ で約 $0.68,0.27,0.04$ だった（定性的確認。§14）。逆向きのドリフト $-X^3$ なら $V=1+x^2$ がLyapunov関数になり（$LV=1-2x^4\le V$）爆発しない。多項式ドリフトのモデルでは符号の確認が欠かせない。

## 7. 不変測度と可逆性：$L^2(\pi)$ での対称・反対称分解

### 7.1 不変測度

測度 $\pi$ が**不変**であるとは $\pi P_t=\pi$（$t\ge0$）をいう。$\int Lf\,d\pi=0$（$f\in C_c^\infty$）、すなわち超関数の意味の $L^*\pi=0$ を**無限小不変**という。不変なら無限小不変である（命題4.2）。逆は、$C_c^\infty$ が芯である場合やFP方程式の一意性がある場合には成り立つが、一般には成り立たない【引用：Bogachev–Krylov–Röckner–Shaposhnikov 2015】。$L^*\pi=0$ を解いただけで定常分布と呼ぶのは、厳密には1段階の確認を省いている。

### 7.2 1次元の定常解の公式

**定理 7.1**【証明】 $d=1$、区間 $I=(l,r)$ 上で $a\in C^1$、$a>0$、$b$ は連続とする。$x_0\in I$ を固定し

$$
\Psi(x)=\int_{x_0}^x\frac{2b(y)}{a(y)}\,dy,\qquad S(x)=\int_{x_0}^xe^{-\Psi(y)}\,dy
$$

と置く。$ap\in C^1(I)$ である $p$ が定常FP方程式を満たすことは、確率流 $J=bp-\frac12(ap)'$ が定数 $J_0$ であることと同値で、その一般解は

$$
p(x)=\frac{e^{\Psi(x)}}{a(x)}\Big[C-2J_0\,S(x)\Big]\qquad(C,J_0\text{ は定数})
$$

である。

*証明.* $L^*p=-J'$ なので定常性は $J\equiv J_0$ と同値。$q=ap$ と置くと $q'=\Psi'q-2J_0$、すなわち $(e^{-\Psi}q)'=-2J_0e^{-\Psi}=-2J_0S'$。積分して $e^{-\Psi}q=C-2J_0S$。$\square$

**系 7.2**【証明】 (1) 流束 $0$ の解は $\pi(x)=\dfrac{C}{a(x)}\exp\!\Big(\displaystyle\int_{x_0}^x\frac{2b}{a}dy\Big)$。(2) $S(l+)=-\infty$ かつ $S(r-)=+\infty$ なら、非負の定常解はすべて流束 $0$ である。

*(2)の証明.* $p\ge0$ は $C-2J_0S(x)\ge0$（すべての $x$）を意味する。$S$ が上にも下にも非有界なので $J_0=0$ でなければならない。$\square$

$\Psi$ は地形 $-\log\pi$ とは別の量で、流束 $0$ の密度 $\pi$ に対して $-\log\pi=-\Psi+\log a+\text{定数}$ となる（符号と $\log a$ の項が違う）。$S$ は尺度関数、$\frac{2}{aS'}=\frac{2e^{\Psi}}{a}$ は速度測度の密度で、流束 $0$ の定常解は速度測度そのものである。$S(l+)=-\infty$、$S(r-)=+\infty$ は再帰性の条件で、これに $\int_I\frac{e^\Psi}{a}dx<\infty$ が加わると不変確率測度がただ1つ存在する【引用】。

| 例 | $b$、$a$ | 流束 $0$ の解 | 不変確率測度 |
|---|---|---|---|
| Brown運動 | $0$、$1$ | 定数 | 無い（Lebesgue測度は不変だが有限でない） |
| Ornstein–Uhlenbeck | $-\theta x$、$\sigma^2$ | $e^{-\theta x^2/\sigma^2}$ | $N(0,\sigma^2/(2\theta))$ |
| 幾何Brown運動（$x>0$） | $\mu x$、$\sigma^2x^2$ | $x^{2\mu/\sigma^2-2}$ | 無い（どの $\mu$ でも $(0,\infty)$ で可積分でない） |
| CIR（$x>0$） | $\kappa(m-x)$、$\sigma^2x$ | $x^{2\kappa m/\sigma^2-1}e^{-2\kappa x/\sigma^2}$ | ガンマ分布 |
| 既存ノートの例1 | $k-\delta x$、$k+\delta x$ | $(k+\delta x)^{4k/\delta-1}e^{-2x}$ | 下記 |

最後の行は既存ノートの遺伝子発現の例（合成率 $k$、分解率 $\delta$。既存ノートでは分解率を $\gamma$ と書く）である。$y=k+\delta x$ と置くと $y$ は形状 $4k/\delta$、率 $2/\delta$ のガンマ分布で、$x$ の平均と分散はどちらも $k/\delta$ になる（SymPyで確認）。元の化学マスター方程式の定常分布 $\mathrm{Poisson}(k/\delta)$ と平均・分散は一致するが、分布そのものは異なり、台は $x>-k/\delta$ で負の分子数を含む。拡散近似は分布の中心部の近似であり、裾や $x=0$ 付近では信用できない（§10.5、§12.1）。

**例 7.3（1次元でも流束が残る）** 円周 $\mathbb{R}/\mathbb{Z}$ 上の $dX=v\,dt+\sqrt{2D}\,dW$ では、一様分布が不変で $J_0=v\neq0$ である。系7.2(2)の仮定（両端で $S$ が発散）が成り立たない状況、すなわち周期境界や流入・流出のある境界では、1次元でも非平衡定常状態が現れる。

### 7.3 多次元：対称・反対称分解と可逆性の特徴づけ

**命題 7.4**【証明】 (Sm) を仮定し、$\pi$ を正の $C^2$ 級関数（不変とは限らない）とする。$J_\pi:=b\pi-\frac12\nabla\cdot(a\pi)$ と置くと、$f\in C^2$ に対して

$$
Lf=\underbrace{\frac{1}{2\pi}\nabla\cdot\big(\pi\,a\nabla f\big)}_{=:\,\mathcal{S}f}+\underbrace{\frac{J_\pi}{\pi}\cdot\nabla f}_{=:\,\mathcal{A}f}.
$$

$f,g\in C_c^\infty$ に対して $\int(\mathcal{S}f)\,g\,\pi\,dx=-\frac12\int\nabla f^\top a\nabla g\,\pi\,dx$ で、$\mathcal{S}$ は $L^2(\pi)$ で対称。さらに $\nabla\cdot J_\pi=0$（すなわち $L^*\pi=0$）なら $\int(\mathcal{A}f)g\,\pi\,dx=-\int f(\mathcal{A}g)\,\pi\,dx$ で、$\mathcal{A}$ は反対称。

*証明.* $a$ の対称性を使って展開すると

$$
\frac{1}{2\pi}\sum_i\partial_i\Big(\pi\sum_ja_{ij}\partial_jf\Big)=\frac12\sum_{i,j}a_{ij}\partial_i\partial_jf+\sum_j\Big[\frac{1}{2\pi}\sum_i\partial_i(a_{ij}\pi)\Big]\partial_jf .
$$

角括弧の中は $b_j-J_{\pi,j}/\pi$ なので、$\mathcal{S}f=Lf-\frac{J_\pi}{\pi}\cdot\nabla f$。$\mathcal{S}$ の対称性は1回の部分積分。$\mathcal{A}$ については $\int g\,J_\pi\cdot\nabla f\,dx=-\int f\,\nabla\cdot(gJ_\pi)\,dx=-\int f\,J_\pi\cdot\nabla g\,dx-\int fg\,\nabla\cdot J_\pi\,dx$ で、最後の項が $0$。$\square$

**定理 7.5（可逆性の特徴づけ）**【証明】 命題7.4の仮定のもとで次は同値である。

1. すべての $f,g\in C_c^\infty$ で $\int f\,Lg\,\pi\,dx=\int g\,Lf\,\pi\,dx$（$L$ は $L^2(\pi)$ で対称）。
2. $J_\pi\equiv0$、すなわち $b_i=\dfrac{1}{2\pi}\displaystyle\sum_j\partial_j(a_{ij}\pi)$（詳細釣り合い、定常確率流ゼロ）。
3. $\mathcal{A}=0$、すなわち $Lf=\frac{1}{2\pi}\nabla\cdot(\pi a\nabla f)$。

このとき $L^*\pi=-\nabla\cdot J_\pi=0$ が自動的に成り立つ。

*証明.* 2⇔3は命題7.4の分解から明らか（$\mathcal{A}f=0$ がすべての $f$ で成り立つことと $J_\pi=0$ は同値）。3⇒1は $\mathcal{S}$ の対称性。1⇒2を示す。命題7.4より

$$
\int f\,Lg\,\pi\,dx-\int g\,Lf\,\pi\,dx=\int\big(f\,J_\pi\cdot\nabla g-g\,J_\pi\cdot\nabla f\big)\,dx .
$$

$g$ の台の近傍で $f\equiv1$ となる $f\in C_c^\infty$ をとると、右辺は $\int J_\pi\cdot\nabla g\,dx$ で、これがすべての $g$ で $0$ だから $\nabla\cdot J_\pi=0$。すると部分積分で $-\int g\,J_\pi\cdot\nabla f\,dx=\int f\,J_\pi\cdot\nabla g\,dx$ となり、右辺は $2\int f\,J_\pi\cdot\nabla g\,dx$。これがすべての $f$ で $0$ なので各点で $J_\pi\cdot\nabla g=0$。点 $x_0$ で $\nabla g(x_0)$ が任意の基底ベクトルになるように $g$ を選べば $J_\pi(x_0)=0$。$\square$

**系 7.6（ポテンシャル条件）** $a$ が可逆なら、2は $\nabla\log\pi=a^{-1}\big(2b-\nabla\cdot a\big)$ と同値である（$(\nabla\cdot a)_i=\sum_j\partial_ja_{ij}$）。したがって可逆な $\pi$ が存在するのは、ベクトル場 $a^{-1}(2b-\nabla\cdot a)$ が勾配場であるときに限る。$a=2D\,I$ なら $b=-\nabla U$、$\pi\propto e^{-U/D}$ である。一般のドリフトは勾配場でないので、多次元では可逆性は例外的な性質である。GRNのモデル（MB3）はふつう非勾配系で、ポテンシャル地形 $-\log\pi$ だけでは動力学が決まらず、$J_\pi$ の情報が別に要る。

注意を3つ挙げる。

- 1は $C_c^\infty$ 上の対称性である。ここから半群の対称性 $\pi(dx)P_t(x,dy)=\pi(dy)P_t(y,dx)$ を結論するには、$C_c^\infty$ が $L^2(\pi)$ での生成作用素を決めること（本質的自己共役性）が要る【引用】。
- $\pi$ が不変なら $L^{*,\pi}=\mathcal{S}-\mathcal{A}$ で、これはドリフトが $b-\frac{2J_\pi}{\pi}=-b+\frac{1}{\pi}\nabla\cdot(a\pi)$ の拡散の生成作用素である。定常過程の時間反転に一致する（§11）。
- 不変密度 $\pi$ が同じでも $J_\pi$ の違う過程は無数にある。$\nabla\cdot(\pi c)=0$ を満たすベクトル場 $c$ をドリフトに足しても $\pi$ は不変のままである。

**例 7.7（回転つきOrnstein–Uhlenbeck過程）** $d=2$、$R=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$、$dX=-(I+\omega R)X\,dt+\sqrt2\,dW$。$\pi=N(0,I)$ は $\omega$ によらず不変で、$J_\pi=-\omega Rx\,\pi(x)$、$\nabla\cdot J_\pi=0$（SymPyで確認）。$\omega\neq0$ で詳細釣り合いが破れる。

### 7.4 Dirichlet形式

**命題 7.8**【証明】 $\pi$ が無限小不変なら、$f\in C_c^\infty$ に対して $\mathcal{E}(f):=-\int f\,Lf\,d\pi=\int\Gamma(f)\,d\pi=\frac12\int\nabla f^\top a\nabla f\,d\pi\ge0$。

*証明.* $L(f^2)=2fLf+2\Gamma(f)$ を $\pi$ で積分し、$\int L(f^2)d\pi=0$ を使う。$\square$

可逆性は不要である。二次形式 $\mathcal{E}$ は対称部分 $\mathcal{S}$ だけで決まり、反対称部分は寄与しない。また定理2.1より $[M^f]_t=\int_0^t2\Gamma(f)(X_s)ds$ なので、$\Gamma$ はマルチンゲール $M^f$ の二次変分の密度でもある。解析のエネルギーと確率論の二次変分が同じ量である。

## 8. 関数不等式と平衡への収束

### 8.1 Poincaré不等式と $L^2$ 指数収束

設定：$\pi$ は確率測度、$(P_t)$ は $L^2(\pi)$ 上の強連続縮小半群で、$P_t1=1$、$\int P_tf\,d\pi=\int f\,d\pi$。生成作用素を $(L,\mathcal{D}(L))$、$\mathcal{E}(f)=-\langle f,Lf\rangle_\pi$（$f\in\mathcal{D}(L)$）、$\mathrm{Var}_\pi(f)=\int f^2d\pi-(\int f\,d\pi)^2$ とする。

**定理 8.1**【証明】 $\lambda>0$ に対して次は同値である。

- (PI) すべての $f\in\mathcal{D}(L)$ で $\lambda\,\mathrm{Var}_\pi(f)\le\mathcal{E}(f)$。
- (Dec) すべての $f\in L^2(\pi)$、$t\ge0$ で $\mathrm{Var}_\pi(P_tf)\le e^{-2\lambda t}\,\mathrm{Var}_\pi(f)$。

*証明.* $P_t1=1$ より $1\in\mathcal{D}(L)$、$L1=0$。$f$ を $f-c$（$c=\int f\,d\pi$）に置き換えても両条件は変わらない。実際、分散は定数のずれで不変であり、$L(f-c)=Lf$ と、不変性から従う $\int Lf\,d\pi=\lim_{t\downarrow0}\frac1t\int(P_tf-f)\,d\pi=0$ により $\mathcal{E}(f-c)=-\langle f,Lf\rangle+c\int Lf\,d\pi=\mathcal{E}(f)$ である。以下 $\int f\,d\pi=0$ とする。不変性から $\int P_tf\,d\pi=0$ なので $\mathrm{Var}_\pi(P_tf)=\lVert P_tf\rVert^2$。

(PI)⇒(Dec)：$f\in\mathcal{D}(L)$ に対し $\phi(t)=\lVert P_tf\rVert^2$ と置く。命題4.2（Hilbert空間版）より $\phi'(t)=2\langle P_tf,LP_tf\rangle=-2\mathcal{E}(P_tf)\le-2\lambda\phi(t)$。$(e^{2\lambda t}\phi)'\le0$ だから $\phi(t)\le e^{-2\lambda t}\phi(0)$。一般の $f\in L^2(\pi)$ は $\mathcal{D}(L)$ の元で近似し、両辺が $f$ について $L^2$ 連続であることを使う。

(Dec)⇒(PI)：$f\in\mathcal{D}(L)$ に対し $\phi(t)-\phi(0)\le(e^{-2\lambda t}-1)\phi(0)$。$t>0$ で割って $t\downarrow0$ とすると $\phi'(0)=-2\mathcal{E}(f)\le-2\lambda\phi(0)$。$\square$

この証明は可逆性を使っていない。可逆（$L$ が自己共役）な場合は、Rayleigh商の変分原理により (PI) は「$-L$ のスペクトルが定数関数の直交補空間上で $[\lambda,\infty)$ に含まれる」こと、すなわちスペクトルギャップ $\ge\lambda$ と同値である【証明の概略：スペクトル定理】。

非可逆な場合の注意。

- (PI) に入るのは対称部分だけである。反対称部分は $\frac{d}{dt}\lVert P_tf\rVert^2$ に寄与しないので、収束を遅くすることはないが、速くすることはある【引用：Hwang–Hwang-Ma–Sheu 2005】。
- (Dec) は前因子が1の減衰である。低減衰Langevin方程式では $\Gamma(f)$ が速度微分しか含まず、位置だけの関数で $\mathcal{E}=0$ となるので (PI) は成り立たない。それでも $\lVert P_tf\rVert\le Ce^{-\lambda t}\lVert f\rVert$（$C>1$）型の指数収束は成り立つ（hypocoercivity。Villani 2009【引用】）。「Poincaré不等式が無い」と「指数収束しない」は同じではない。

### 8.2 対数Sobolev不等式とエントロピー減衰

$h\ge0$ に対し $\mathrm{Ent}_\pi(h)=\int h\log h\,d\pi-\int h\,d\pi\,\log\!\int h\,d\pi$。**対数Sobolev不等式** LSI($\alpha$) を

$$
\mathrm{Ent}_\pi(f^2)\le\frac{2}{\alpha}\int\Gamma(f)\,d\pi
$$

と定める（Bakry–Gentil–Ledouxの規約で定数 $C=1/\alpha$。文献により係数の規約が異なる）。

**定理 8.2（エントロピー減衰）**【形式的導出：積分記号下の微分と $h_t>0$ の正則性を仮定】 $\pi$ を不変確率測度、$\mu_t=\mu_0P_t$ の $\pi$ に関する密度を $h_t$ とすると

$$
\frac{d}{dt}\mathrm{KL}(\mu_t\,\Vert\,\pi)=-\int\frac{\Gamma(h_t)}{h_t}\,d\pi=-4\int\Gamma(\sqrt{h_t})\,d\pi\le0 ,
$$

LSI($\alpha$) のもとで $\mathrm{KL}(\mu_t\Vert\pi)\le e^{-2\alpha t}\,\mathrm{KL}(\mu_0\Vert\pi)$。

*導出.* $h_t$ は $\partial_th=L^{*,\pi}h$ に従う。$\frac{d}{dt}\int h\log h\,d\pi=\int(\log h+1)L^{*,\pi}h\,d\pi=\int L(\log h)\,h\,d\pi$。拡散の連鎖律 $L\log h=\frac{Lh}{h}-\frac{\Gamma(h)}{h^2}$（SymPyで確認）と $\int Lh\,d\pi=0$ から第1の等式。$\Gamma(\sqrt h)=\Gamma(h)/(4h)$ で第2の等式。LSIを $f=\sqrt{h_t}$ に適用すると $\mathrm{KL}\le\frac{2}{\alpha}\int\Gamma(\sqrt{h_t})d\pi$ なので $\frac{d}{dt}\mathrm{KL}\le-2\alpha\,\mathrm{KL}$。$\square$

- ここでも可逆性は使っていない。
- LSI($\alpha$) は同じ定数のPoincaré不等式を導く（$f=1+\varepsilon g$ で展開）【引用】。Pinskerの不等式 $\lVert\mu-\pi\rVert_{TV}^2\le2\,\mathrm{KL}(\mu\Vert\pi)$ と合わせると全変動距離の指数収束が得られる。
- 過減衰Langevin方程式では自由エネルギー $F[p]=\int Up\,dx+k_BT\int p\log p\,dx$ が $F[p]-F[\pi]=k_BT\,\mathrm{KL}(p\Vert\pi)$ を満たす。定理8.2は自由エネルギーの単調減少（H定理）であり、FP方程式は $F$ のWasserstein勾配流である（Jordan–Kinderlehrer–Otto 1998【引用】）。

### 8.3 Bakry–Émery規準

$\Gamma_2(f)=\frac12\{L\Gamma(f)-2\Gamma(f,Lf)\}$ と置く。$L=\Delta-\nabla U\cdot\nabla$（$dX=-\nabla U\,dt+\sqrt2\,dW$、$\pi\propto e^{-U}$）では、$\Gamma(f)=\lvert\nabla f\rvert^2$ で

$$
\Gamma_2(f)=\lVert\nabla^2f\rVert_{HS}^2+\nabla f^\top(\nabla^2U)\nabla f
$$

となる（Bochnerの公式。2次元でSymPyにより確認）。したがって $\nabla^2U\ge\rho I$（$\rho>0$）なら $\Gamma_2(f)\ge\rho\,\Gamma(f)$ である。

**定理 8.3（Bakry–Émery）**【証明の概略：正則性とエルゴード性 $P_tf\to\int f\,d\pi$ を仮定】 $\Gamma_2\ge\rho\Gamma$ なら、Poincaré不等式 $\rho\,\mathrm{Var}_\pi(f)\le\int\Gamma(f)d\pi$ と LSI($\rho$) が成り立つ。

*Poincaré不等式の導出.* $\Lambda(t)=\int\Gamma(P_tf)\,d\pi$ と置く。$\Lambda'(t)=2\int\Gamma(P_tf,LP_tf)\,d\pi=-2\int\Gamma_2(P_tf)\,d\pi\le-2\rho\Lambda(t)$（$\int L\Gamma(\cdot)\,d\pi=0$ を使った）。よって $\Lambda(t)\le e^{-2\rho t}\Lambda(0)$。一方 $\frac{d}{dt}\int(P_tf)^2d\pi=-2\Lambda(t)$ とエルゴード性から $\mathrm{Var}_\pi(f)=2\int_0^\infty\Lambda(t)\,dt\le\frac{1}{\rho}\Lambda(0)$。$\square$

LSIは、$\Lambda$ をFisher情報量 $\int\Gamma(P_tf)/P_tf\,d\pi$ に置き換えて同じ議論を行う。その際 $\Gamma_2\ge\rho\Gamma$ に加えて拡散の連鎖律を使う（Bakry–Gentil–Ledoux 第5章【引用】）。

- 物理の規約 $dX=-\nabla U\,dt+\sqrt{2D}\,dW$ では $L=D(\Delta-\nabla(U/D)\cdot\nabla)$ なので、$\nabla^2U\ge\kappa I$ ならスペクトルギャップは $\kappa$ 以上で、$D$ によらない。Ornstein–Uhlenbeck過程で等号。
- 凸でないポテンシャルでは規準が使えない。有界な摂動に対しては定数が $e^{\mathrm{osc}}$ 倍だけ悪化する形で不等式が保たれる（Holley–Stroock【引用】）。二重井戸ではギャップが $e^{-\Delta U/D}$ の程度に小さくなる（§9.3）。

## 9. Schrödinger作用素との対応：基底状態変換

### 9.1 変換の公式

**定理 9.1（基底状態変換）**【証明】 $U\in C^2(\mathbb{R}^d)$、$D>0$、$L=D\Delta-\nabla U\cdot\nabla$（$dX=-\nabla U\,dt+\sqrt{2D}\,dW$）とする。$\psi\in C^2$ に対して

$$
e^{-U/(2D)}\,(-L)\big(e^{U/(2D)}\psi\big)=H\psi,\qquad H=-D\Delta+V,\qquad V=\frac{\lvert\nabla U\rvert^2}{4D}-\frac{\Delta U}{2} .
$$

同様に $e^{U/(2D)}(-L^*)\big(e^{-U/(2D)}\psi\big)=H\psi$。また $Q=\nabla+\frac{\nabla U}{2D}$ とすると $H=D\,Q^\dagger Q$（$Q^\dagger=-\nabla\cdot+\frac{\nabla U}{2D}\cdot$）で、$H\ge0$、$H e^{-U/(2D)}=0$。

*証明.* $f=e^{U/(2D)}\psi$ と置く。

$$
\begin{align*}
\nabla f&=e^{U/(2D)}\Big(\nabla\psi+\frac{\nabla U}{2D}\psi\Big),\\
\Delta f&=e^{U/(2D)}\Big(\Delta\psi+\frac{\nabla U}{D}\cdot\nabla\psi+\frac{\Delta U}{2D}\psi+\frac{\lvert\nabla U\rvert^2}{4D^2}\psi\Big).
\end{align*}
$$

$Lf=D\Delta f-\nabla U\cdot\nabla f$ に代入すると、$\nabla U\cdot\nabla\psi$ の項が打ち消し合い、

$$
Lf=e^{U/(2D)}\Big(D\Delta\psi+\frac{\Delta U}{2}\psi-\frac{\lvert\nabla U\rvert^2}{4D}\psi\Big)=-e^{U/(2D)}H\psi .
$$

$L^*$ の側も同様の計算。$Q^\dagger Q\psi=-\Delta\psi-\nabla\cdot\big(\frac{\nabla U}{2D}\psi\big)+\frac{\nabla U}{2D}\cdot\nabla\psi+\frac{\lvert\nabla U\rvert^2}{4D^2}\psi=-\Delta\psi-\frac{\Delta U}{2D}\psi+\frac{\lvert\nabla U\rvert^2}{4D^2}\psi$ なので $DQ^\dagger Q=H$。$\square$

$Z=\int e^{-U/D}dx<\infty$ のとき、$Tf=\sqrt{\pi}\,f$ は $L^2(\pi)$ から $L^2(dx)$ へのユニタリ作用素で、定理9.1は $T(-L)T^{-1}=H$ を意味する。FP方程式 $\partial_tp=L^*p$ は $p=e^{-U/(2D)}\psi$ により虚時間Schrödinger方程式 $\partial_t\psi=-H\psi$ になる。

| 拡散過程 | Schrödinger作用素 |
|---|---|
| 不変密度 $\pi\propto e^{-U/D}$ | 基底状態 $\psi_0=\sqrt{\pi}$（固有値 $0$） |
| $-L$ の固有値 $\lambda_n$、固有関数 $\phi_n$ | $H$ の固有値 $\lambda_n$、固有関数 $\sqrt{\pi}\,\phi_n$ |
| スペクトルギャップ | 第1励起エネルギー |
| 遷移密度 $p_t(x,y)$ | $\sqrt{\pi(y)/\pi(x)}\;e^{-tH}(x,y)$ |
| 詳細釣り合い | $H$ の自己共役性 |

スペクトルが離散的なら $p_t(x,y)=\pi(y)\sum_ne^{-\lambda_nt}\phi_n(x)\phi_n(y)$ と展開でき、離散観測の尤度（PR9）や初到達時刻分布（SV4）の計算に使える。

**規約の対応**（係数を誤りやすいので表にする。すべて定理9.1に代入して得られる）

| SDE | 不変密度 | $H$ |
|---|---|---|
| $dX=-\nabla U\,dt+\sqrt2\,dW$ | $e^{-U}$ | $-\Delta+\frac14\lvert\nabla U\rvert^2-\frac12\Delta U$ |
| $dX=-\nabla U\,dt+dW$ | $e^{-2U}$ | $-\frac12\Delta+\frac12\lvert\nabla U\rvert^2-\frac12\Delta U$ |
| $\gamma\,dX=-\nabla U\,dt+\sqrt{2\gamma k_BT}\,dW$ | $e^{-\beta U}$ | $-D\Delta+\frac{1}{\gamma}\big(\frac{\beta}{4}\lvert\nabla U\rvert^2-\frac12\Delta U\big)$、$D=\frac{k_BT}{\gamma}$ |

**一般の可逆拡散**【証明】 $L=\frac{1}{2\pi}\nabla\cdot(\pi a\nabla\,\cdot\,)$ のとき $T(-L)T^{-1}=-\frac12\nabla\cdot(a\nabla\,\cdot\,)+V$、$V=\dfrac{\nabla\cdot(a\nabla\sqrt{\pi})}{2\sqrt{\pi}}$。（$\pi\nabla(\psi/\sqrt\pi)=\sqrt\pi\nabla\psi-\psi\nabla\sqrt\pi$ を代入して展開すると交差項が $a$ の対称性で消える。1次元でSymPyにより確認。）

**適用限界.** 非可逆な場合、同じ変換は $H$ に1階の反Hermite項（$\mathcal{A}$ の像）を加えたものを与え、自己共役にならない。固有値は複素数になりうる。基底状態変換で自己共役なSchrödinger作用素に移せるのは可逆な拡散だけである。

### 9.2 Ornstein–Uhlenbeck過程と調和振動子

$d=1$、$U=\frac{\theta}{2}x^2$ とすると $V=\frac{\theta^2x^2}{4D}-\frac{\theta}{2}$、$H=-D\partial_x^2+\frac{\theta^2}{4D}x^2-\frac{\theta}{2}$。量子調和振動子 $-\frac{\hbar^2}{2m}\partial_x^2+\frac12m\omega^2x^2$（固有値 $\hbar\omega(n+\frac12)$）と比べると $\frac{\hbar^2}{2m}=D$、$\frac12m\omega^2=\frac{\theta^2}{4D}$ から $\hbar\omega=\theta$。零点エネルギー $\frac{\theta}{2}$ が $V$ の定数項 $-\frac{\theta}{2}$ とちょうど打ち消し合い、

$$
\lambda_n=n\theta\quad(n=0,1,2,\dots),\qquad\phi_n(x)=\mathrm{He}_n\!\big(x\sqrt{\theta/D}\big)
$$

（$\mathrm{He}_n$ は確率論の規約のHermite多項式）。固有値は $D$ によらない。$n\le4$ についてSymPyで、また差分法で $D=0.3,1$ について数値的に確認した。

### 9.3 二重井戸とKramers率

$U$ が対称な二重井戸（極小点 $\pm x_m$、障壁の頂点 $0$、障壁の高さ $\Delta U$）のとき、$V$ は $U$ の3つの臨界点それぞれの近くに井戸を持つ。$U$ の臨界点では $V=-\frac12U''$ なので、極小点では $V<0$、障壁の頂点では $V>0$ である。各井戸を調和近似すると、極小点の井戸からは $nU''(x_m)$、頂点の井戸からは $(n+1)\lvert U''(0)\rvert$ という準位が出る。

- $\lambda_0=0$：基底状態 $e^{-U/(2D)}$（左右対称）。
- $\lambda_1$：左右の井戸の間のトンネル分裂で、指数的に小さい。$D\to0$ で $\lambda_1\simeq2k$、$k=\frac{1}{2\pi}\sqrt{U''(x_m)\,\lvert U''(0)\rvert}\;e^{-\Delta U/D}$ である。$k$ は過減衰のKramers率で、摩擦係数 $\gamma$ を戻すと前因子が $1/\gamma$ 倍、指数が $-\beta\Delta U$ になる。係数2は、2状態Markov連鎖の緩和率が往復の率の和であることによる。
- $\lambda_2$ 以降は $D\to0$ で $O(1)$ にとどまる（$\min\{\lvert U''(0)\rvert,U''(x_m)\}$ に近づく）。

$U=\frac{x^4}{4}-\frac{x^2}{2}$（$U''(\pm1)=2$、$U''(0)=-1$、$\Delta U=\frac14$）での数値検算（$H$ の差分近似の固有値。$T$ は $-1$ から $0$ への平均初到達時刻で§10.2の積分公式による）：

| $D$ | $\lambda_1$ | $1/T(-1\to0)$ | $2k$ | $\lambda_1/(2k)$ | $\lambda_2$ |
|---|---|---|---|---|---|
| $0.100$ | $3.355\times10^{-2}$ | $3.245\times10^{-2}$ | $3.695\times10^{-2}$ | $0.908$ | $0.927$ |
| $0.050$ | $2.776\times10^{-3}$ | $2.763\times10^{-3}$ | $3.033\times10^{-3}$ | $0.915$ | $0.822$ |
| $0.035$ | $3.344\times10^{-4}$ | $3.342\times10^{-4}$ | $3.558\times10^{-4}$ | $0.940$ | $0.856$ |
| $0.025$ | $1.959\times10^{-5}$ | $1.959\times10^{-5}$ | $2.044\times10^{-5}$ | $0.959$ | $0.904$ |

$\lambda_1$ は $1/T$ に急速に一致し、Kramersの公式とは $O(D)$ の相対誤差で一致する。$\lambda_1\ll\lambda_2$ というスペクトルの分離が、遅い井戸間遷移と速い井戸内緩和という時間スケールの分離（準安定性）の正確な表現である。厳密な漸近公式はBovier–Gayrard–Klein 2005【引用】。

**スペクトルが離散的でない例**【形式的導出】 $d=1$、$D=1$、$U=\lvert x\rvert$（Laplace分布）では $V=\frac14-\delta(x)$ で、$H$ は固有値 $0$ と連続スペクトル $[\frac14,\infty)$ を持つ。ギャップは $\frac14$ だが第1励起状態は無い。$U=\lvert x\rvert^\alpha$、$\alpha<1$ では遠方で $V\to0$ となり、ギャップが $0$ でPoincaré不等式が成り立たない。裾が指数分布より重い定常分布への $L^2$ 収束は指数的でない。

## 10. PDEの確率的解法と境界条件

### 10.1 Dirichlet問題と脱出時刻

**定理 10.1**【証明】 $G\subset\mathbb{R}^d$ を有界領域、$\tau=\inf\{t\ge0:X_t\notin G\}$ とし、$\sup_{x\in G}E_x[\tau]<\infty$ を仮定する。$c\ge0$ と $g$ は $\overline{G}$ 上の有界連続関数、$\phi$ は $\partial G$ 上の連続関数とする。$u\in C^2(G)\cap C(\overline{G})$ が $Lu-cu=-g$（$G$ 内）、$u=\phi$（$\partial G$ 上）を満たすなら

$$
u(x)=E_x\!\left[\phi(X_\tau)\,e^{-\int_0^\tau c(X_r)dr}+\int_0^\tau g(X_s)\,e^{-\int_0^sc(X_r)dr}ds\right].
$$

*証明.* $G_n=\{x\in G:\mathrm{dist}(x,\partial G)>1/n\}$ からの脱出時刻を $\tau_n$ とする。$\overline{G_n}$ 上で $u$ は $C^2$ 級なので、定理5.4と同じ計算で $u(x)=E_x\big[e^{-C_{t\wedge\tau_n}}u(X_{t\wedge\tau_n})+\int_0^{t\wedge\tau_n}e^{-C_s}g(X_s)ds\big]$。$n\to\infty$、$t\to\infty$ とする。道の連続性から $\tau_n\uparrow\tau<\infty$ で、$u$ の $\overline{G}$ 上の連続性から $u(X_{t\wedge\tau_n})\to\phi(X_\tau)$。第1項には有界収束、第2項には優関数 $\lVert g\rVert_\infty\tau$ による優収束を使う。$\square$

$E_x[\tau]<\infty$ の十分条件は、ある $i$ で $a_{ii}\ge\delta>0$ が $\overline{G}$ 上で成り立つことである【引用：Karatzas–Shreve 5.7節】。

| 確率的な量 | 方程式（$G$ 内） | 境界条件 |
|---|---|---|
| 脱出位置の期待値 $E_x[\phi(X_\tau)]$ | $Lu=0$ | $u=\phi$ |
| 分岐確率 $P_x(X_\tau\in\Gamma_1)$ | $Lh=0$ | $\Gamma_1$ 上 $1$、残りで $0$ |
| 平均脱出時刻 $T(x)=E_x[\tau]$ | $LT=-1$ | $T=0$ |
| $n$ 次モーメント $T_n=E_x[\tau^n]$ | $LT_n=-nT_{n-1}$ | $T_n=0$ |
| Laplace変換 $E_x[e^{-s\tau}]$ | $Lu=su$ | $u=1$ |
| 生存関数 $P_x(\tau>t)$ | $\partial_tu=Lu$ | $u=0$、初期値 $1$ |

最後の行が生存時間解析との接点である。潜在的な拡散過程が閾値に達する時刻をイベント時刻とするモデル（SV4）では、生存関数は後退方程式のDirichlet問題の解で、ハザードは $-\partial_t\log P_x(\tau>t)$ である。有界領域で一様楕円な場合、スペクトル展開（§9）により、$t\to\infty$ でハザードはDirichlet境界条件つきの $-L$ の最小固有値に収束する【引用・要確認：準定常分布の理論】。

逆向き（確率表現で定義した $u$ が古典解になり境界値をとるか）には境界点の正則性が要る【引用】。$d\ge2$ の穴あき円板 $\{0<\lvert x\rvert<1\}$ では、Brown運動が原点に到達しないので、原点での境界値は解に反映されない。

### 10.2 1次元の平均初到達時刻

**命題 10.2**【証明】 $dX=-U'(X)dt+\sqrt{2D}\,dW$、区間 $(l,r)$、$l$ で反射、$r$ で吸収とする。

$$
T(x)=\frac1D\int_x^re^{U(y)/D}\int_l^ye^{-U(z)/D}\,dz\,dy
$$

は $DT''-U'T'=-1$、$T'(l)=0$、$T(r)=0$ を満たす。

*証明.* $T'(x)=-\frac1De^{U(x)/D}\int_l^xe^{-U/D}dz$ より $T'(l)=0$。もう一度微分して $T''=\frac{U'}{D}T'-\frac1D$。$\square$

$D\to0$ でLaplaceの方法を使うと、井戸の底 $x_m$ から出発し $r$ が障壁の頂点 $x_b$ を十分越えているとき $T\simeq\frac{2\pi}{\sqrt{U''(x_m)\lvert U''(x_b)\rvert}}e^{\Delta U/D}=1/k$、$r=x_b$ のときはその半分である【形式的導出】。§9.3の数値で $1/T(-1\to0)\simeq2k$ となっているのはこのためである。

### 10.3 Poisson方程式と加法的汎関数の中心極限定理

**定理 10.3**【証明の概略】 $X$ を不変確率測度 $\pi$ から出発する定常エルゴード的な過程、$g\in L^2(\pi)$、$\int g\,d\pi=0$ とする。Poisson方程式 $-Lu=g$ が $L^2(\pi)$ の生成作用素の定義域に解 $u$ を持つなら

$$
\frac{1}{\sqrt t}\int_0^tg(X_s)\,ds\ \Rightarrow\ N(0,\sigma_g^2),\qquad\sigma_g^2=2\int\Gamma(u)\,d\pi=2\int u\,g\,d\pi .
$$

*概略.* $M^u_t=u(X_t)-u(X_0)-\int_0^tLu(X_s)ds$ より $\int_0^tg(X_s)ds=u(X_0)-u(X_t)+M^u_t$。$u(X_t)/\sqrt t\to0$（確率収束。定常性と $u\in L^2(\pi)$）。$M^u$ は定常増分の二乗可積分マルチンゲールで、$\frac1t[M^u]_t=\frac1t\int_0^t2\Gamma(u)(X_s)ds\to2\int\Gamma(u)d\pi$（エルゴード定理）なので、マルチンゲール中心極限定理が使える。最後の等号は命題7.8。$\square$

スペクトルギャップがあれば $u=\int_0^\infty P_tg\,dt$ が解で、$\sigma_g^2=2\int_0^\infty\!\int g\,P_tg\,d\pi\,dt$（自己相関関数の積分。Green–Kuboの公式）となる。時間平均の漸近分散、均質化の有効拡散係数、拡散過程のドリフト推定量の漸近正規性（PR9）は、すべてこの定理の応用である。可逆な場合の最良の条件はKipnis–Varadhan 1986【引用】。

### 10.4 境界条件と過程の対応

| 過程の境界での挙動 | 後退側（生成作用素の定義域） | 前進側（FP方程式） |
|---|---|---|
| 消滅（吸収） | $u=0$（Dirichlet） | $p=0$ |
| 反射 | $(an)\cdot\nabla u=0$（Neumann型） | $J\cdot n=0$（ゼロ流束） |
| 弾性（部分反射） | $\partial_nu+\kappa u=0$（Robin。$n$ は外向き、$\kappa>0$） | 流出する流束が $p$ に比例 |
| 粘着 | $Lu$ の境界値が $\partial_nu$ に比例（Wentzell） | 境界上に質量が載る |

**反射の場合の導出**【証明：滑らかな有界領域 $G$、(Sm)、外向き法線 $n$、境界で $n^\top an>0$、$p$ は境界まで $C^2$ 級】 部分積分を2回行うと

$$
\int_G(Lf)\,p\,dx=\int_Gf\,L^*p\,dx+\oint_{\partial G}f\,(J\cdot n)\,dS+\frac12\oint_{\partial G}p\,(a\nabla f)\cdot n\,dS .
$$

$(an)\cdot\nabla f=0$ を満たすすべての $f$ に対して $\frac{d}{dt}\int fp\,dx=\int(Lf)p\,dx$ が成り立つためには、$\partial_tp=L^*p$ と $J\cdot n=0$ が必要十分である。$\square$

注意点が2つある。

- 前進側の反射条件はゼロ流束 $J\cdot n=\big(bp-\frac12\nabla\cdot(ap)\big)\cdot n=0$ であり、$p$ のNeumann条件 $\partial_np=0$ ではない。両者が同値になるのは、境界で $an$ が $n$ に平行かつ $b\cdot n=\frac12(\nabla\cdot a)\cdot n$ の場合である（たとえば $a$ が定数のスカラー行列で $b\cdot n=0$）。数値計算で最も多い誤りの1つである。
- 上の対応は余法線方向 $an$ への反射の場合である。境界で $an$ が $n$ に平行でなければ、法線方向の反射は余法線方向から見て斜めの反射になり、前進側の条件はさらに複雑になる。

弾性境界の例：$[0,\infty)$ 上の $L=\frac12\partial_x^2$ で後退側が $f'(0)=\kappa f(0)$ なら、前進側は $p'(0)=\kappa p(0)$ である（具体的な関数の組でSymPyにより $\int(Lf)p=\int f(L^*p)$ を確認）。

### 10.5 1次元の境界分類（Feller）

1次元拡散の端点は、尺度関数 $S$ と速度測度から、正則（到達でき、戻れる。境界条件の指定が必要）、流出（到達できるが戻れない）、流入（到達できないが、そこから出発できる）、自然（どちらもできない）の4種に分類される【引用：Karlin–Taylor 1981 第15章】。境界条件を選ぶ自由があるのは正則境界だけである。

**例 10.4（CIR型）** $dX=\kappa(m-X)dt+\sigma\sqrt{X}\,dW$ の端点 $0$ は、$2\kappa m\ge\sigma^2$ なら到達不能、$2\kappa m<\sigma^2$ なら正則である。§7.2の遺伝子発現の拡散近似は $y=k+\delta x$ についてCIR型（$\kappa=\delta$、$m=2k$、$\sigma=\delta$）なので、$4k\ge\delta$ なら $y=0$（$x=-k/\delta$）に到達しない。ただし $x<0$ の領域には入る。分子数が少ない領域で拡散近似を使うときは、境界の種類と境界条件の選択がモデルの一部になる。

## 11. 時間反転とエントロピー生成

### 11.1 時間反転公式

**定理 11.1**【証明：密度の滑らかさを仮定。一般の条件は引用】 (Sm) を仮定し、次の2つを仮定する。

- (R1) $X_t$ の分布は密度 $p(t,x)$ を持ち、$p\in C^{1,2}((0,T]\times\mathbb{R}^d)$ で $\partial_tp=L^*p$ を各点で満たす。
- (R2) 各 $g\in C_c^\infty$、$t_2\le T$ に対し $v(r,x)=E[g(X_{t_2})\mid X_r=x]$ は有界で、$(0,t_2)\times\mathbb{R}^d$ で $C^{1,2}$ 級、$\partial_rv+Lv=0$ を満たし、$r\uparrow t_2$ で $g$ に有界収束する。

$\{p>0\}$ 上で

$$
\bar b(r,x)=-b(x)+\frac{1}{p(r,x)}\nabla\cdot\big(a(x)\,p(r,x)\big),\qquad\bar L_rf=\bar b(r,\cdot)\cdot\nabla f+\frac12\sum_{i,j}a_{ij}\partial_i\partial_jf
$$

と置く。このとき $0<t_1<t_2\le T$、$f,g\in C_c^\infty$ に対して

$$
E\big[\{f(X_{t_1})-f(X_{t_2})\}\,g(X_{t_2})\big]=E\Big[\int_{t_1}^{t_2}\bar L_rf(X_r)\,dr\;g(X_{t_2})\Big].
$$

したがって時間反転過程 $\bar X_s=X_{T-s}$（$0\le s<T$）は、ドリフト $\bar b(T-s,\cdot)$、拡散行列 $a$ のマルチンゲール問題の解である。

*証明.* **(1) 代数的恒等式.** $f\in C^2$ に対して

$$
L^*(fp)-fL^*p=-p\,b\cdot\nabla f+\nabla f\cdot\big(\nabla\cdot(ap)\big)+\frac12p\sum_{i,j}a_{ij}\partial_i\partial_jf .
$$

実際、$-\nabla\cdot(bfp)=-f\nabla\cdot(bp)-p\,b\cdot\nabla f$、また $a$ の対称性から $\frac12\sum\partial_i\partial_j(a_{ij}pf)=\frac12f\sum\partial_i\partial_j(a_{ij}p)+\sum_i\partial_if\sum_j\partial_j(a_{ij}p)+\frac12p\sum a_{ij}\partial_i\partial_jf$。右辺は $\{p>0\}$ 上で $p\,\bar L_rf$ に等しい（2次元でSymPyにより確認）。

**(2) 時間微分.** Markov性より、有界可測な $\phi$ に対し $E[\phi(X_r)g(X_{t_2})]=\int\phi\,p(r,\cdot)\,v(r,\cdot)\,dx$。$I(r)=\int f\,p(r,x)\,v(r,x)\,dx$ と置く。$f$ の台がコンパクトなので積分記号下で微分でき、(R1)(R2) から

$$
I'(r)=\int f\,v\,L^*p\,dx-\int(fp)\,Lv\,dx=\int v\,\big\{fL^*p-L^*(fp)\big\}\,dx=-\int v\,p\,\bar L_rf\,dx .
$$

2番目の等号は、$fp$ がコンパクト台の $C^2$ 級関数であることによる部分積分。最右辺は $-E[\bar L_rf(X_r)\,g(X_{t_2})]$ である（$X_r$ は確率1で $\{p(r,\cdot)>0\}$ にいる）。

**(3) 積分.** $I(t_1)-I(t_2)=-\int_{t_1}^{t_2}I'(r)dr$ で、$I(t_1)=E[f(X_{t_1})g(X_{t_2})]$、$I(t_2)=E[f(X_{t_2})g(X_{t_2})]$（(R2) の有界収束）。これが主張の等式である。

**(4) マルチンゲール問題.** $s<s'$、$t_2=T-s$、$t_1=T-s'$ とすると、等式は $E\big[\{f(\bar X_{s'})-f(\bar X_s)-\int_s^{s'}\bar L_{T-u}f(\bar X_u)du\}\,g(\bar X_s)\big]=0$ と書ける。$X$ のMarkov性から、$\bar X$ の時刻 $s$ までの情報（$X$ の時刻 $T-s$ 以降）のもとでの条件つき期待値は $\bar X_s$ だけの関数なので、$g(\bar X_s)$ 型の試験関数で十分である（単調族の議論）。$\square$

§3の定理3.3と合わせると、$\bar X$ は $d\bar X_s=\bar b(T-s,\bar X_s)ds+\sigma(\bar X_s)d\bar W_s$ の弱解である。$a$ が定数なら $\bar b=-b+a\nabla\log p$ で、スコア関数 $\nabla\log p$ が現れる。(R1)(R2) を仮定しない厳密な定理はHaussmann–Pardoux 1986【引用】（最初の導出はAnderson 1982）。

帰結を3つ挙げる。

- **定常な場合.** $p=\pi$ なら $\bar b=-b+\frac1\pi\nabla\cdot(a\pi)$ で、§7.3の $L^{*,\pi}=\mathcal{S}-\mathcal{A}$ と一致する。$\bar b=b$ は $J_\pi=0$ と同値である。可逆性は文字どおり「時間反転しても同じ過程」を意味する。
- **スコアに基づく拡散モデル（ML2）.** データ分布 $p_0$ からノイズを加える順過程 $dX=f\,dt+g(t)\,dW$ を走らせると、逆過程のドリフトは $-f+g^2\nabla\log p_t$ である。未知なのは $\nabla\log p_t$ だけなので、これをニューラルネットワークで推定すればノイズからデータを生成できる（Song et al. 2021）。
- **確率フローODE（probability flow ODE）.** 連続の式 $\partial_tp+\nabla\cdot J=0$ は、速度場 $J/p=b-\frac{1}{2p}\nabla\cdot(ap)$ の常微分方程式で粒子を運んでも同じ周辺分布 $p_t$ が得られることを意味する。同じ周辺分布を持つ過程は一意でない（§2.2の末尾の注意の具体例）。

### 11.2 エントロピー生成

$a$ は可逆とする。$\mathbb{P}$ を順過程の $[0,T]$ 上の道の法則、$\tilde{\mathbb{P}}$ を「終端分布 $p_T$ から同じ係数 $(b,a)$ で走らせた過程」の法則、$R$ を道の時間反転とする。

**定理 11.2**【形式的導出：Girsanovの定理の適用条件と定理11.1の仮定のもとで】

$$
\mathrm{KL}\big(\mathbb{P}\,\Vert\,\tilde{\mathbb{P}}\circ R^{-1}\big)=\int_0^T\!\!\int\frac{2\,J_t^\top a^{-1}J_t}{p_t}\,dx\,dt .
$$

*導出.* 相対エントロピーは全単射 $R$ で不変なので、左辺は $\mathrm{KL}(\mathbb{P}\circ R^{-1}\Vert\tilde{\mathbb{P}})$ に等しい。$\mathbb{P}\circ R^{-1}$ は $\bar X$ の法則で、定理11.1より初期分布 $p_T$、ドリフト $\bar b$、拡散行列 $a$ の拡散である。$\tilde{\mathbb{P}}$ は初期分布と拡散行列が同じでドリフトが $b$ である。Girsanovの定理より、相対エントロピーは $\frac12E\int_0^T(\bar b-b)^\top a^{-1}(\bar b-b)\,ds$。$\bar b-b=-2b+\frac1p\nabla\cdot(ap)=-2J/p$ を代入する。$\square$

被積分量 $e_p(t)=\int\frac{2J_t^\top a^{-1}J_t}{p_t}dx\ge0$ が**エントロピー生成率**である。拡散係数 $D=a/2$ で書けば $\int J^\top D^{-1}J/p\,dx$ で、確率熱力学の標準的な式に一致する（単位は $k_B$）。$e_p=0$ は $J=0$ と同値であり、定常状態では詳細釣り合いと同値である。時間の矢の統計的な検出可能性（順過程と逆過程の区別のつきやすさ）が熱力学的な散逸に等しい、というのがこの式の内容である。

- **分解.** 過減衰Langevin方程式（$b=F/\gamma$、$a=2D$、$D=k_BT/\gamma$）では $e_p=-\frac{d}{dt}\int p\log p\,dx+\frac{1}{k_BT}\int J\cdot F\,dx$。第1項は系のShannonエントロピーの変化率、第2項は熱浴に散逸する熱の率を $k_BT$ で割ったものである【証明：$\nabla\log p=\frac bD-\frac{J}{Dp}$ を $-\int J\cdot\nabla\log p\,dx$ に代入】。
- **道ごとの量.** $\Delta s_{tot}=\log\frac{d\mathbb{P}}{d(\tilde{\mathbb{P}}\circ R^{-1})}$ と置くと、2つの測度が互いに絶対連続なら $E_{\mathbb{P}}[e^{-\Delta s_{tot}}]=1$（積分型ゆらぎの定理）。これはRadon–Nikodym微分の定義から直ちに従う。$a=2D\,I$ のとき $\Delta s_{tot}=\log\frac{p_0(X_0)}{p_T(X_T)}+\frac1D\int_0^Tb(X_t)\circ dX_t$【形式的導出】。
- **例 7.7の続き.** 回転つきOrnstein–Uhlenbeck過程では $e_p=2\omega^2$（SymPy）。$\omega=0.7$ のシミュレーションで平均生成率 $0.986\pm0.005$（理論値 $0.98$）、$T=0.5$ で $E[e^{-\Delta s_{tot}}]=0.992\pm0.003$ を得た（この誤差は過小評価である。§14）。

**適用限界.** $a$ が退化する場合（低減衰Langevin方程式など）、位置と速度をそのまま時間反転すると2つの道の測度は互いに特異になり、上の量は発散する。速度のような時間反転で符号を変える変数は、反転と同時に符号を変える必要がある。外部から時間変化するパラメータがある場合は、その時間変化も反転する。エントロピー生成の定義は「何を時間反転とみなすか」という物理的な選択を含んでいる（PH7で扱う）。

## 12. 一般化：ジャンプ過程・McKean–Vlasov・無限次元

### 12.1 ジャンプ過程とマスター方程式

可算集合 $E$ 上の連続時間Markov連鎖（遷移率 $q(x,y)$）では

$$
Lf(x)=\sum_{y\neq x}q(x,y)\,\{f(y)-f(x)\},\qquad\frac{d}{dt}p_t(y)=\sum_{x\neq y}\{p_t(x)q(x,y)-p_t(y)q(y,x)\}.
$$

関数を列ベクトル、測度を行ベクトルと見ると、$L$ は $Q$ 行列を左から掛ける作用、前進方程式（マスター方程式）は右から掛ける作用 $\dot p=pQ$ である。(iv) と (v) の双対性の最も単純な姿で、§1の5つの顔はそのまま成り立つ（$M^f_t=f(X_t)-f(X_0)-\int_0^tLf(X_s)ds$ は局所マルチンゲール）。変わるのは、$L$ が局所作用素でないこと、$M^f$ が不連続で $[M^f]\neq\langle M^f\rangle$ となること、爆発が「有限時間に無限回跳ぶ」形で起きることである。

**化学マスター方程式**はその特殊例である。状態 $n\in\mathbb{N}^S$、反応 $r$ の量論ベクトル $\nu_r$、傾向関数 $a_r(n)$（添字つき。拡散行列 $a$ とは別）に対して $Lf(n)=\sum_ra_r(n)\{f(n+\nu_r)-f(n)\}$。

- 反応 $r$ の発生回数 $R_r(t)$ は計数過程で、$R_r(t)-\int_0^ta_r(N_s)ds$ は局所マルチンゲールである。計数過程 $=$ 補償過程 $+$ マルチンゲールという分解は、生存時間解析（SV2）の $N=A+M$（$A$ は補償過程）と同じ構造である。強度がMarkov過程の状態の関数か、履歴に依存するat-risk過程とハザードの積かが違うだけである。
- $f(n)=n$ とすると $\frac{d}{dt}E[N_t]=\sum_r\nu_rE[a_r(N_t)]$。$a_r$ が非線形ならモーメントの方程式は閉じない（モーメント閉包の問題）。
- $f(n+\nu_r)-f(n)$ を2次までTaylor展開すると $b=\sum_r\nu_ra_r$、$a=\sum_r\nu_r\nu_r^\top a_r$ の拡散の生成作用素になる（Kramers–Moyal展開の2次打ち切り、化学Langevin方程式）。既存ノートの例1（$b=k-\delta x$、$a=k+\delta x$）はこれである。3次以上の有限次で打ち切ると正値最大値原理が壊れる（§4.2）。近似の正当化は系のサイズを大きくする極限定理による【引用：Kurtz。Anderson–Kurtz 2015】。

ジャンプと拡散の両方を持つ一般の場合、生成作用素は $L$ に積分項 $\int\{f(x+z)-f(x)-z\cdot\nabla f(x)1_{\lvert z\rvert\le1}\}\,\nu(x,dz)$ を加えた形で、前進方程式は積分微分方程式になる。安定過程では $L=-(-\Delta)^{\alpha/2}$ で、分数階のFP方程式が現れる（PR7）。

### 12.2 McKean–Vlasov方程式

$dX_t=b(X_t,\mu_t)\,dt+\sigma(X_t,\mu_t)\,dW_t$、$\mu_t=\mathrm{Law}(X_t)$。前進方程式は $p$ について非線形になる：$\partial_tp=-\nabla\cdot(b(x,p_t)p)+\frac12\sum\partial_i\partial_j(a_{ij}(x,p_t)p)$。

- 関数に作用する線形半群 $P_t$ は存在しない。あるのは確率測度の空間上の非線形な流れだけで、(iii)(iv) の顔は「解 $(\mu_t)$ を固定して得られる時間非斉次の線形拡散」としてしか意味を持たない。
- 線形の場合と違い、非退化なノイズがあっても定常分布が一意とは限らない（相転移。平均場的に結合した二重井戸系【引用：Dawson 1983】）。
- 相互作用が勾配型（$b=-\nabla V-\nabla W*\mu$、$a=2D\,I$）なら、自由エネルギー $\int V\,d\mu+\frac12\iint W\,d\mu\,d\mu+D\int\mu\log\mu$ の勾配流になり、§8のエントロピー法が拡張できる。$N$ 粒子系との関係はカオスの伝播（Sznitman 1991【引用】）。細胞集団の平均場モデル（MB3、MB4）で使う。

### 12.3 無限次元：SPDEのKolmogorov方程式

Hilbert空間 $H$ 上の $dX=(AX+F(X))\,dt+\sqrt{Q}\,dW$ に対し、後退方程式は形式的に $\partial_tu=\frac12\mathrm{Tr}(QD^2u)+\langle Ax+F(x),Du\rangle$ である。有限次元との違いは次のとおり。

- Lebesgue測度が無いので「密度のFP方程式」は書けない。前進方程式は測度に対する弱形式（柱状試験関数）としてのみ意味を持つ。§6.2の測度値解の定式化が本質的になる。
- $A$ が非有界なので、$\langle Ax,Du\rangle$ はすべての $x$ では定義されない。$\mathrm{Tr}(QD^2u)$ も $Q$ がトレース族でなければ一般の $u$ では発散する。
- 参照測度として線形部分の不変Gauss測度 $N(0,Q_\infty)$、$Q_\infty=\int_0^\infty e^{tA}Qe^{tA^*}dt$ を使い、$L^2$ 理論を展開する。$Q_\infty$ がトレース族であることが不変測度の存在条件になる【引用：Da Prato–Zabczyk 2014】。

5つの顔の対応は残るが、どの矢印にも関数解析的な条件が付く。PR8はこの節を出発点にする。

## 13. まとめ：構造と冊の対応表・反例集

### 13.1 1枚の図式

$$
\begin{align*}
\text{(i) SDEの解}\ &\Longrightarrow\ \text{(ii) }M^f\text{ がマルチンゲール}&&\text{（Itôの公式。}f\in C_c^2\text{ なら常に）}\\
\text{(ii)}\ &\Longrightarrow\ \text{(v) }\tfrac{d}{dt}\langle\mu_t,f\rangle=\langle\mu_t,Lf\rangle&&\text{（期待値をとる。}f\in C_c^2\text{ なら積分形で常に。}b,\sigma\text{ が連続なら微分形）}\\
\text{(v)}\ &\Longrightarrow\ \text{(ii)}&&\text{（重ね合わせ原理。周辺分布だけが一致）}\\
\text{(ii)}\ &\Longrightarrow\ \text{(i)}&&\text{（弱解。強解には道ごとの一意性）}\\
\text{(ii)}\ &\Longrightarrow\ \text{(iii) Markov半群 }P_t&&\text{（適切性）}\\
\text{(iii)}\ &\Longleftrightarrow\ \text{(iv) }(A,\mathcal{D}(A))&&\text{（強連続性とHille–Yosida）}\\
\text{(iii)}\ &\Longleftrightarrow\ \text{(v) }\mu_0P_t&&\text{（双対。弱＊位相で）}
\end{align*}
$$

その上に、不変測度 $\pi$ を1つ選ぶと $L^2(\pi)$ の構造が載る：$L=\mathcal{S}+\mathcal{A}$、$\mathcal{S}$ がDirichlet形式と収束速度を、$\mathcal{A}$ が確率流とエントロピー生成を担う。可逆なら $\mathcal{A}=0$ で、Schrödinger作用素のスペクトル理論がそのまま使える。

### 13.2 構造と冊の対応

| 構造 | 本ノート | 主に使う冊 | 用途 |
|---|---|---|---|
| Itô ⇒ $M^f$ ⇒ 弱形式FP | §2 | PR4、PR6 | FP方程式の標準的な導出 |
| マルチンゲール問題、弱解・強解 | §3 | PR5 | 存在と一意性、極限定理（緊密性と極限の同定） |
| Feller半群、Hille–Yosida、芯 | §4 | M7、PR5 | 非有界作用素と半群の章の主例 |
| 後退方程式、検証定理 | §5 | PR5、M6 | PDEの一意性、期待値の計算 |
| 測度値解、密度、重ね合わせ原理 | §6 | PR6、PR8 | FP方程式の解の概念 |
| 定常解、可逆性、確率流 | §7 | PR6、PH7、MB3 | ポテンシャル地形と流束の分解 |
| Poincaré、対数Sobolev、Bakry–Émery | §8 | PR6、M7、ML1（Langevin型サンプリング） | 収束速度、MCMCの解析 |
| 基底状態変換、スペクトル | §9 | PR6、PH8、PH7、PR9 | 緩和時間、遷移率、尤度の展開 |
| Dirichlet問題、平均初到達時刻、境界条件 | §10 | M6、SV4、MB2、PH7 | 初到達時刻モデル、脱出問題 |
| Poisson方程式と中心極限定理 | §10.3 | PR9、ST1 | 推定量の漸近正規性、漸近分散 |
| 時間反転、エントロピー生成 | §11 | PH6、PH7、ML2 | 確率熱力学、拡散モデル |
| マスター方程式、化学マスター方程式 | §12.1 | MB2、SV2、PR7 | 計数過程とマルチンゲールの共通構造 |
| McKean–Vlasov | §12.2 | PR7、MB3、MB4 | 平均場モデル |
| 無限次元のKolmogorov方程式 | §12.3 | PR8、MB4 | SPDE |

### 13.3 反例集：何が壊れうるか

| 壊れるもの | 例 | 原因 | 節 |
|---|---|---|---|
| 強解の存在、道ごとの一意性 | $dX=\mathrm{sgn}(X)dW$ | 不連続な $\sigma$ | 3.4 |
| 法則の一意性、FP解の一意性 | $dX=\lvert X\rvert^\alpha dW$、$\alpha<\frac12$ | $\sigma$ の零点で $\sigma^{-2}$ が可積分 | 3.4 |
| 真のマルチンゲール性 | 3次元Brown運動の $1/\lvert B_t\rvert$ | 一様可積分性の欠如 | 2.3 |
| 質量の保存（$P_t1=1$） | $dX=X^3dt+dW$ | 爆発 | 6.5 |
| 後退方程式の有界解の一意性 | 同上 | 爆発 | 5.2 |
| 増大度制限なしの一意性 | Tychonoffの解 | 速すぎる増大 | 5.2 |
| 密度の存在 | 同じBrown運動で駆動する2成分 | Hörmander条件の破れ | 6.3 |
| 平滑化（古典解） | $dX=dt$ | 退化 | 5.1 |
| 半群の強連続性 | $C_b$ 上の熱半群 | 関数空間の選択 | 4.4 |
| 微分式が半群を決めること | 半直線上の $\frac12f''$ | 境界条件は定義域に入る | 4.3 |
| 古典的Dirichlet問題の可解性 | 穴あき円板 | 正則でない境界点 | 10.1 |
| 不変確率測度の存在 | Brown運動、幾何Brown運動 | 正再帰でない | 7.2 |
| 不変確率測度の一意性 | $dX=(X-X^3)dt+X\,dW$ | 既約でない（下記） | 13.3 |
| 同上（非退化でも） | 平均場結合した二重井戸 | 非線形性 | 12.2 |
| 詳細釣り合い | 回転つきOrnstein–Uhlenbeck、円周上の定数ドリフト | 非勾配ドリフト、周期境界 | 7.2、7.3 |
| Poincaré不等式 | $\pi\propto e^{-\lvert x\rvert^\alpha}$（$\alpha<1$）、低減衰Langevin | 重い裾、$\Gamma$ の退化 | 8.1、9.3 |
| 自己共役作用素への変換 | 非可逆な拡散 | 反対称部分 | 9.1 |
| 有限なエントロピー生成 | 低減衰Langevinの素朴な時間反転 | 道の測度が互いに特異 | 11.2 |
| 拡散近似の妥当性 | 化学マスター方程式の裾と低分子数領域 | Kramers–Moyal打ち切り | 7.2、12.1 |
| 無限小不変 ⇒ 不変 | 【引用】 | $C_c^\infty$ が芯でない | 7.1 |

**不変確率測度が一意でない例**【証明の概略：定理7.1を各半直線に適用】 $dX=(X-X^3)dt+X\,dW$ では $\sigma(0)=0$、$b(0)=0$ なので $\delta_0$ は不変である。$(0,\infty)$ 上では $\Psi(x)=2\log x-x^2$、流束 $0$ の解は $\frac{1}{x^2}e^{\Psi}=e^{-x^2}$ で可積分、$S'(x)=x^{-2}e^{x^2}$ より $S(0+)=-\infty$、$S(\infty)=+\infty$ なので、過程は $0$ に到達せず $(0,\infty)$ で正再帰的である。$(-\infty,0)$ も同様で、エルゴード的な不変確率測度が3つある。乗法的ノイズが状態空間を分断する例である。

## 14. 検証状況

検算スクリプトはリポジトリ外の一時フォルダで実行した（リポジトリには置いていない）。再現できるように内容を記す。

**SymPyによる記号検算（28項目すべて一致）**

- 定理9.1：関数側 $e^{-U/(2D)}(-L)e^{U/(2D)}\psi=H\psi$ と密度側（1次元、$U$ と $D$ は一般）。
- 一般の可逆拡散の変換公式 $V=\nabla\cdot(a\nabla\sqrt\pi)/(2\sqrt\pi)$（1次元、$a,\pi$ は一般）。
- §9.2：$L\,\mathrm{He}_n(x\sqrt{\theta/D})=-n\theta\,\mathrm{He}_n$ と $H\psi_n=n\theta\psi_n$（$n=0,\dots,4$）。
- 定理7.1：一般解の流束が $J_0$ に等しいこと（$a,\Psi$ は一般）。
- §7.2：CIRと遺伝子発現の例の流束 $0$、後者の平均と分散が $k/\delta$（$k=3$、$\delta=\frac12$ で厳密積分）。
- 命題7.4：2次元の分解 $L=\mathcal{S}+\mathcal{A}$（$a,\pi,b$ は一般）。
- 定理11.1(1)：恒等式 $L^*(fp)-fL^*p=p\bar Lf$（2次元、一般）。
- §8.3：$\Gamma(f)=\lvert\nabla f\rvert^2$ と $\Gamma_2$ の公式（2次元、$U$ は一般）。
- 定理8.2で使った連鎖律 $L\log h=Lh/h-\Gamma(h)/h^2$（1次元、一般）。
- 命題10.2：$DT''-U'T'=-1$。
- 例7.7：$\nabla\cdot J_\pi=0$、$J_\pi=-\omega Rx\,\pi$、$e_p=2\omega^2$。
- §10.4：弾性境界の組（$f'(0)=\kappa f(0)$、$p'(0)=\kappa p(0)$）で $\int(Lf)p=\int fL^*p$。

**数値検算**

- §9.3の表：三重対角の差分近似（格子点8万、区間 $[-2.6,2.6]$）による $H$ の固有値、数値積分による $T$。粗い格子（6千点）では $\lambda_1\sim10^{-5}$ に対して離散化誤差が無視できなかったので、表には細かい格子の値を載せた。
- §9.2：差分法で固有値 $n\theta$（$n\le4$、$D=0.3,1$）。
- 例2.5：$E[1/\lvert B_t\rvert]$ のモンテカルロ（200万標本）と公式の一致。
- 例6.8：爆発の割合（Euler法、刻み $10^{-4}$、2万標本、$\lvert X\rvert\ge50$ で爆発と判定）。数値は判定閾値と刻みに依存するので定性的な確認にとどまる。
- §11.2：回転つきOrnstein–Uhlenbeck過程の平均エントロピー生成率と積分型ゆらぎの定理。後者は $T=5$ では指数平均が稀な事象に支配されて $0.78$ と大きく外れ、$T=0.5$（40万標本）で $0.992\pm0.003$ となった。$1$ からのずれは時間離散化の偏りではない（中点則とEuler法の組では、1ステップの寄与が $\omega^2h\lvert x\rvert^2-\omega\sqrt{2h}\,Rx\cdot\xi$（$h$ は刻み、$\xi\sim N(0,I)$）となり、$e^{-(\cdot)}$ の条件つき期待値が厳密に $1$ だから、全体の期待値も刻みによらず $1$ である）。$e^{-\Delta s_{tot}}$ の裾が重く、標本から求めた標準誤差が過小なためで、真の標準誤差は $0.0039$、ずれはその約2倍である。二次モーメントは $T\ge0.62$ で発散するので、$T=5$ の標本平均には標準誤差を付けられない。

**別経路の手計算で確認したもの**

- 時間反転のドリフト（定理11.1）と $L^{*,\pi}=\mathcal{S}-\mathcal{A}$（命題7.4）の一致。
- 定理11.2の式と、道ごとの式 $\frac1D\int b\circ dX$ の期待値から求めた定常生成率 $\frac1DE_\pi\lvert J_\pi/\pi\rvert^2$ の一致。
- 遺伝子発現の例のガンマ分布のパラメータと、CIR型への変換から得るパラメータの一致。
- 命題10.2のLaplace近似とKramers率、および $r=x_b$ で半分になること（数値の $1/T\simeq2k$ と整合）。
- §4.4の強連続性の反例。熱半群では $E[e^{i(x+\sqrt tZ)^2}]=(1-2it)^{-1/2}\exp\{ix^2/(1-2it)\}$ の絶対値が $\lvert x\rvert\to\infty$ で $0$ に収束すること、Ornstein–Uhlenbeck半群では $P_t\sin(x)=e^{-v_t/2}\sin(e^{-\theta t}x)$（$v_t$ は遷移分布の分散）となることを直接計算した。
- §13.3の不変確率測度が一意でない例（定理7.1の適用。スクリプトでは検算していない）。
- 演習6の答え（§15.2）。

**未検証（記憶に基づく引用で、原典と照合していないもの）**

- 定理3.4（Stroock–Varadhan）、定理4.4の仮定の正確な形と定理番号。定理4.8は概略の証明を付けたが、Ethier–Kurtzの対応する定理の仮定とは照合していない。
- 定理3.6後半（1時刻周辺分布の一意性から有限次元分布の一意性）の正確な仮定。
- 定理6.6のうちFigalli 2008の原文（Trevisan 2016の定理2.5と可積分性条件はarXiv版1507.01357で照合済み）。
- Engelbert–Schmidtの条件、Khasminskiiの非爆発判定の同値性の仮定、Widderの定理。
- 無限小不変だが不変でない測度の例の存在（§7.1）。
- §9.3の $\lambda_2\to\min\{\lvert U''(0)\rvert,U''(x_m)\}$（調和近似による発見的議論。数値は $0.82$〜$0.93$ で、極限値 $1$ への収束は確認しきれていない）。
- §9.3末尾の連続スペクトルの主張、§10.1のハザードの極限、§10.5の境界分類の詳細。
- 例6.8の「確率1で爆発」（Fellerの判定を手計算で適用しただけである）。
- §12の各主張（Dawson、Da Prato–Zabczyk、Kurtzの極限定理）の正確な仮定。
- 例3.7、例3.8の細部。

## 15. 後続モデルへの指示

### 15.1 参考書の章への展開

このノートは1冊にはせず、PR5とPR6に分けて展開する。証明の粒度はこのノートを下限とし、【引用】の定理には原典の定理番号を付ける（照合できなければ「要確認」を残す）。

- **PR5（SDEの確率論）**：§2〜§3を「マルチンゲール問題と弱解」、§4を「Markov半群と生成作用素」、§5を「Kolmogorov後退方程式とFeynman–Kacの公式」、§10.1〜§10.3を「PDEの確率的解法」、§11.1を「時間反転」の各章に展開する。Girsanovの定理、エルゴード性、大偏差は別ノートの担当である。
- **PR6（FP方程式と拡散過程の解析）**：§6を「前進方程式と解の概念」、§7を「定常解・可逆性・確率流」、§8を「関数不等式と平衡への収束」、§9を「スペクトル理論とSchrödinger作用素」、§10.4〜§10.5を「境界条件と境界分類」、§11.2を「エントロピー生成」、§12を「非局所・非線形・無限次元への展望」の各章に展開する。
- **M7（関数解析）**：非有界作用素と半群の章で、§4.3の例4.9（境界条件と定義域）と§6.1の3つの随伴を主例にする。抽象論の後に置くのではなく、動機づけとして章の最初に置く。
- **PH7、MB2、MB3、SV2、SV4**：§13.2の表の該当行から本ノートの節を参照し、導出を重複させない。

### 15.2 追加すべき演習

1. 定理2.1を $f(x)=x_i$、$x_ix_j$ に適用して平均と共分散の微分方程式を導き、Ornstein–Uhlenbeck過程で解く（易）。
2. $E_x[1/\lvert B_t\rvert]$ の公式を球殻定理から導く（中）。
3. 例4.9の5つの境界条件それぞれについて正値最大値原理を確認する（中）。
4. $[0,\infty)$ 上の反射Brown運動と吸収Brown運動の遷移密度を鏡像法で求め、前進側の境界条件を確認する（易）。
5. 定理7.1を使って、ロジスティック型ドリフトと乗法的ノイズを持つ1次元SDEの定常密度と存在条件を求める（中）。
6. 2次元の線形SDE $dX=BX\,dt+\sigma\,dW$ が可逆である条件を $B$ と $a$ の関係式で求める（系7.6の応用。答えは $Ba$ が対称であること。中〜難）。
7. 定理8.1の証明を、有限状態の連続時間Markov連鎖で書き直す（中）。
8. $U=\frac{x^4}{4}-\frac{x^2}{2}$ の $V$ を図示し、3つの井戸の調和近似から低い固有値を見積もる（中）。
9. 命題10.2からLaplaceの方法でKramersの公式を導き、$O(D)$ の補正項を求める（難）。
10. 出生死滅過程について、化学マスター方程式の定常分布（Poisson）と拡散近似の定常分布（§7.2）を比較し、裾の確率の比を計算する（中）。
11. 定理11.1をOrnstein–Uhlenbeck過程（初期分布が点）に適用し、逆過程のドリフトを具体的に求める（中）。
12. 例7.7で $\mathrm{KL}(\mathbb{P}\Vert\tilde{\mathbb{P}}\circ R^{-1})$ をGirsanovの定理から直接計算する（難）。

演習6の答えは系7.6から手計算で導いた（$a^{-1}B$ が対称であることと $Ba$ が対称であることは同値）。例7.7（$Ba=-2(I+\omega R)$ は $\omega=0$ のときだけ対称）と整合する。スクリプトでは検算していない。

### 15.3 追加すべき数値実験

- 二重井戸の固有値とKramers率（§9.3の表の再現）。格子が粗いと指数的に小さい固有値が離散化誤差に埋もれることを体験させる。
- 3つの方法（SDEのシミュレーション、FP方程式の差分解法、スペクトル展開）で同じ遷移密度を求めて比較する。
- 反射境界つきFP方程式を、ゼロ流束条件と誤ったNeumann条件 $\partial_np=0$ の両方で解き、質量保存の違いを見る。
- 回転つきOrnstein–Uhlenbeck過程でエントロピー生成率を推定し、$\omega$ 依存性 $2\omega^2$ を確認する。積分型ゆらぎの定理の推定が長時間で破綻する理由（稀な事象の支配）も観察する。
- 出生死滅過程のGillespie法と化学Langevin方程式の比較（平均分子数を変えて）。
- $dX=X^3dt+dW$ の爆発と、陽的Euler法が超線形ドリフトで発散する問題（tamed Euler法との比較。PR4の数値解法の章と接続）。

これらは `SIM`（数値シミュレーション教材）に置き、本文からリンクする。本ノートの検算に使ったスクリプトは一時フォルダにあり残らないので、§14の記述から再実装する。

### 15.4 注意点

- 記法は本ノートの $(b,\sigma,a=\sigma\sigma^\top)$ に統一する。物理の文献の $D$ は $a/2$ であり、$\sqrt2$ の有無で係数が変わる式（§9.1の表、§8.3、§11.2）は必ず規約を明記する。
- 「生成作用素は $L$ である」と書かない。関数空間と定義域（芯）を必ず添える。
- 「FP方程式の解」と書くときは、古典解、$L^1$ の解、測度値解のどれかを明記する。
- 「定常分布」を $L^*\pi=0$ の解として導くときは、可積分性、非爆発、（必要なら）一意性の確認を省かない。存在しない定常分布を形式的に書かない。
- 反射境界の前進側の条件はゼロ流束である。Neumann条件と書かない。
- 可逆性を仮定している箇所と仮定していない箇所を区別する。定理8.1、定理8.2、命題7.8は可逆性を使わない。§9は可逆性が本質である。
- 局所マルチンゲールと真のマルチンゲールを区別し、期待値をとる前に必ず根拠を書く。
- 訳語：core は「芯」、carré du champ と hypocoercivity は訳さない。superposition principle は「重ね合わせ原理」としたが、線形方程式の重ね合わせの原理と紛らわしいので初出で原語を併記する。

## 16. 参考文献

書誌は記憶に基づく。版と年は照合していないものがあり、採用時に確認すること。

**確率解析・マルチンゲール問題**

- I. Karatzas, S. E. Shreve, *Brownian Motion and Stochastic Calculus*, 2nd ed., Springer, 1991.
- D. W. Stroock, S. R. S. Varadhan, *Multidimensional Diffusion Processes*, Springer, 1979.
- S. N. Ethier, T. G. Kurtz, *Markov Processes: Characterization and Convergence*, Wiley, 1986.
- N. Ikeda, S. Watanabe, *Stochastic Differential Equations and Diffusion Processes*, 2nd ed., North-Holland/Kodansha, 1989.
- D. Revuz, M. Yor, *Continuous Martingales and Brownian Motion*, 3rd ed., Springer, 1999.
- B. Øksendal, *Stochastic Differential Equations*, 6th ed., Springer, 2003.
- A. Friedman, *Stochastic Differential Equations and Applications*, Vol. 1, Academic Press, 1975.
- S. Karlin, H. M. Taylor, *A Second Course in Stochastic Processes*, Academic Press, 1981.
- R. Khasminskii, *Stochastic Stability of Differential Equations*, 2nd ed., Springer, 2012.

**半群・PDE・FP方程式**

- A. Pazy, *Semigroups of Linear Operators and Applications to Partial Differential Equations*, Springer, 1983.
- K.-J. Engel, R. Nagel, *One-Parameter Semigroups for Linear Evolution Equations*, Springer, 2000.
- A. Friedman, *Partial Differential Equations of Parabolic Type*, Prentice-Hall, 1964.
- V. I. Bogachev, N. V. Krylov, M. Röckner, S. V. Shaposhnikov, *Fokker–Planck–Kolmogorov Equations*, American Mathematical Society, 2015.
- L. Hörmander, Hypoelliptic second order differential equations, *Acta Mathematica* 119 (1967).
- A. Figalli, Existence and uniqueness of martingale solutions for SDEs with rough or degenerate coefficients, *Journal of Functional Analysis* 254 (2008).
- D. Trevisan, Well-posedness of multidimensional diffusion processes with weakly differentiable coefficients, *Electronic Journal of Probability* 21 (2016).

**関数不等式・収束・スペクトル**

- D. Bakry, I. Gentil, M. Ledoux, *Analysis and Geometry of Markov Diffusion Operators*, Springer, 2014.
- G. A. Pavliotis, *Stochastic Processes and Applications: Diffusion Processes, the Fokker–Planck and Langevin Equations*, Springer, 2014.
- C. Villani, Hypocoercivity, *Memoirs of the American Mathematical Society* 202 (2009).
- R. Jordan, D. Kinderlehrer, F. Otto, The variational formulation of the Fokker–Planck equation, *SIAM Journal on Mathematical Analysis* 29 (1998).
- A. Bovier, V. Gayrard, M. Klein, Metastability in reversible diffusion processes II: Precise asymptotics for small eigenvalues, *Journal of the European Mathematical Society* 7 (2005).
- C.-R. Hwang, S.-Y. Hwang-Ma, S.-J. Sheu, Accelerating diffusions, *Annals of Applied Probability* 15 (2005).（要確認）
- C. Kipnis, S. R. S. Varadhan, Central limit theorem for additive functionals of reversible Markov processes and applications to simple exclusions, *Communications in Mathematical Physics* 104 (1986).

**時間反転・確率熱力学・物理**

- B. D. O. Anderson, Reverse-time diffusion equation models, *Stochastic Processes and their Applications* 12 (1982).
- U. G. Haussmann, É. Pardoux, Time reversal of diffusions, *Annals of Probability* 14 (1986).
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole, Score-based generative modeling through stochastic differential equations, *International Conference on Learning Representations*, 2021.
- U. Seifert, Stochastic thermodynamics, fluctuation theorems and molecular machines, *Reports on Progress in Physics* 75 (2012).
- H. Risken, *The Fokker–Planck Equation: Methods of Solution and Applications*, 2nd ed., Springer, 1989.
- C. W. Gardiner, *Stochastic Methods: A Handbook for the Natural and Social Sciences*, 4th ed., Springer, 2009.

**一般化**

- D. F. Anderson, T. G. Kurtz, *Stochastic Analysis of Biochemical Systems*, Springer, 2015.
- A.-S. Sznitman, Topics in propagation of chaos, in *École d'Été de Probabilités de Saint-Flour XIX—1989*, Lecture Notes in Mathematics 1464, Springer, 1991.
- D. A. Dawson, Critical dynamics and fluctuations for a mean-field model of cooperative behavior, *Journal of Statistical Physics* 31 (1983).
- G. Da Prato, J. Zabczyk, *Stochastic Equations in Infinite Dimensions*, 2nd ed., Cambridge University Press, 2014.
