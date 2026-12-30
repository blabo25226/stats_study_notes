---
tags:
  - 化学マスター方程式
  - 確率的遺伝子発現
  - テレグラフモデル
  - 線形ノイズ近似
  - 準ポテンシャル
  - 逆問題
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-31
---

# 確率的遺伝子発現の数理：CMEから地形・逆問題まで

> [!note] このノートの状態
> 全節を執筆済み。設計書ではなく、最難関部分の数理的核心を先行して書いた学習者向けノートである。数値検算の結果と未検証の主張は9節、参考書への展開方針は10節にまとめた。

## 0. 位置づけ・記法・定義の固定

### 0.1 位置づけ

このノートは参考書 MB2（確率的数理生物学）の中核であり、MB3（細胞運命・GRN・地形）と MB6（逆問題）の出発点を兼ねる。前提は、連続時間マルコフ連鎖と計数過程（PR3、SV2）、伊藤解析とSDE（PR4）、フォッカープランク方程式（PR6）である。稀事象と遷移率の詳細は別ノート「大偏差原理、フレイドリン・ヴェンツェル理論、準ポテンシャルと遷移率」に委ね、ここでは結論と落とし穴だけを書く。

各主張には次のラベルを付ける。

- 【証明】このノートの中で厳密に示した。
- 【形式的導出】発見的な議論。厳密化に必要な条件を付記する。
- 【引用】文献の定理を引用する。証明は書かない。

### 0.2 記法

- 状態は分子数ベクトル $X(t)\in\mathbb{Z}_{\ge 0}^d$。反応 $r=1,\dots,R$ は化学量論ベクトル $\nu_r\in\mathbb{Z}^d$ と傾向関数 $a_r(x)\ge 0$ をもつ。化学量論行列は $S=[\nu_1\ \cdots\ \nu_R]$（$d\times R$）、$\boldsymbol a(x)=(a_1(x),\dots,a_R(x))^{\top}$。
- 系サイズ（体積）を $\Omega$、濃度を $x=n/\Omega$、巨視的濃度を $\bar x(t)$、線形ノイズ近似のゆらぎを $\xi$ と書く。
- SDE は $dX_t=b(X_t)\,dt+\sigma(X_t)\,dW_t$（伊藤型）、$a=\sigma\sigma^{\top}$。既存ノート「フォッカープランク方程式調査_1021」のドリフト $a(x,t)$・拡散 $b^2(x,t)$ は、このノートの $b$・$a$ に対応する。
- 確率母関数は $G(z,t)=E[z^{N(t)}]$。$(a)_k=a(a+1)\cdots(a+k-1)$ はポッホハマー記号、${}_1F_1(a;c;u)=\sum_{k\ge 0}\frac{(a)_k}{(c)_k}\frac{u^k}{k!}$ は合流型超幾何関数。
- 平均バーストサイズは $\bar b$ と書き、ドリフト $b(\cdot)$ と区別する。傾向関数 $a_r$ は必ず添字をつけ、並べたベクトルは太字 $\boldsymbol a$ とし、拡散行列 $a$ と区別する。分解速度は $\delta$（タンパク質は $\delta_p$）、捕捉効率は $q$（2節の離散版の命題だけは $q=\bar b/(1+\bar b)$）、WKB の共役変数は $\zeta$、推定対象のパラメータは $\theta$。

### 0.3 テレグラフモデルと定数の固定

プロモーターが OFF と ON を行き来し、ON のときだけ mRNA（分子数 $N$）が合成されるモデルを**テレグラフモデル**と呼ぶ。

$$
G_{\mathrm{off}} \underset{k_{\mathrm{off}}}{\overset{k_{\mathrm{on}}}{\rightleftharpoons}} G_{\mathrm{on}},\qquad G_{\mathrm{on}} \xrightarrow{\ k_{\mathrm{syn}}\ } G_{\mathrm{on}}+M,\qquad M \xrightarrow{\ \delta\ } \varnothing
$$

| 記号 | 定義 | 意味 |
|---|---|---|
| $\kappa_{\mathrm{on}}$ | $k_{\mathrm{on}}/\delta$ | 無次元の ON 化率（バースト極限では mRNA 寿命あたりのバースト回数） |
| $\kappa_{\mathrm{off}}$ | $k_{\mathrm{off}}/\delta$ | 無次元の OFF 化率 |
| $\rho$ | $k_{\mathrm{syn}}/\delta$ | 常に ON のときの定常平均 |
| $\bar b$ | $k_{\mathrm{syn}}/k_{\mathrm{off}}=\rho/\kappa_{\mathrm{off}}$ | 平均バーストサイズ（ON 期間1回あたりの合成数の平均） |
| ファノ因子 $F$ | $\mathrm{Var}(N)/E[N]$ | ポアソン分布で $1$ |
| $\mathrm{CV}^2$ | $\mathrm{Var}(N)/E[N]^2$ | ノイズ強度（文献の $\eta^2$） |

**バースト頻度**という語は文献で2通りに使われるので、このノートでは次のように固定する。

- バースト極限（2.3節）での**バースト開始率**は $k_{\mathrm{on}}$（単位時間あたり）、無次元では $\kappa_{\mathrm{on}}$。
- 一般のパラメータでは、ON 化事象の定常発生率は $k_{\mathrm{on}}k_{\mathrm{off}}/(k_{\mathrm{on}}+k_{\mathrm{off}})$ であり、$k_{\mathrm{off}}\gg k_{\mathrm{on}}$ のときだけ $k_{\mathrm{on}}$ に一致する。

よく使われる「バーストサイズ $=F-1$、バースト頻度 $=E[N]/(F-1)$」という読み替えは、バースト極限でのみ正しい（命題2.5）。

## 1. 化学マスター方程式と計数過程表現

### 1.1 定義

**定義1.1（反応ネットワークの確率モデル）** $X$ は $\mathbb{Z}_{\ge 0}^d$ 上の連続時間マルコフ連鎖で、状態 $x$ から $x+\nu_r$ への遷移率が $a_r(x)$ であるものとする。$x+\nu_r\notin\mathbb{Z}_{\ge 0}^d$ となる $x$ では $a_r(x)=0$ とする。

**仮定1.2（非爆発）** 有限時間に無限回の遷移が起きない。傾向関数が $x$ の1次以下（0次・1次反応だけ）なら成り立つ。2次以上の反応を含む場合は個別に確認が必要である（リヤプノフ関数による十分条件が知られている。【引用】Anderson–Kurtz 2015）。

$p(x,t)=P(X(t)=x)$ が満たすコルモゴロフ前進方程式が**化学マスター方程式（CME）**である。

$$
\frac{\partial p(x,t)}{\partial t}=\sum_{r=1}^{R}\Bigl[a_r(x-\nu_r)\,p(x-\nu_r,t)-a_r(x)\,p(x,t)\Bigr]
$$

質量作用則では $a_r(x)=c_r h_r(x)$ と書ける。$c_r$ は確率的速度定数、$h_r(x)$ は反応物の組合せ数である（例：$M\to\varnothing$ なら $h=n$、$2M\to\cdot$ なら $h=n(n-1)/2$）。

### 1.2 生成作用素と随伴

**命題1.3** 有界な $f$ に対して生成作用素は

$$
(Lf)(x)=\sum_{r=1}^{R}a_r(x)\bigl[f(x+\nu_r)-f(x)\bigr]
$$

であり、CME は $\partial_t p=L^{*}p$ と書ける。ここで $L^{*}$ は計数測度に関する双対 $\sum_x p(x)(Lf)(x)=\sum_x f(x)(L^{*}p)(x)$ で定まる作用素である。

【証明】有限台の $f$ について、$\sum_x p(x)a_r(x)f(x+\nu_r)$ で $x'=x+\nu_r$ と置き換えると $\sum_{x'}f(x')\,a_r(x'-\nu_r)p(x'-\nu_r)$ になる。したがって $(L^{*}p)(x)=\sum_r[a_r(x-\nu_r)p(x-\nu_r)-a_r(x)p(x)]$ で、CME の右辺に一致する。$\blacksquare$

これは拡散過程での「後退方程式は $L$、フォッカープランク方程式は $L^{*}$」と同じ構造である。CME は離散状態空間でのフォッカープランク方程式にあたる。

### 1.3 モーメント方程式

【引用】（ディンキンの公式）適切な可積分性のもとで $f(X(t))-f(X(0))-\int_0^t(Lf)(X(s))\,ds$ はマルチンゲールであり、$\frac{d}{dt}E[f(X(t))]=E[(Lf)(X(t))]$ が成り立つ。

**命題1.4（平均と共分散の方程式）** $E\lvert X(t)\rvert^2<\infty$ かつ $E[\lvert X\rvert^2 a_r(X)]<\infty$ とする。$m=E[X]$、$\Sigma=\mathrm{Cov}(X)$ について

$$
\begin{align*}
\frac{dm}{dt}&=S\,E[\boldsymbol a(X)],\\
\frac{d\Sigma}{dt}&=\mathrm{Cov}\bigl(S\boldsymbol a(X),X\bigr)+\mathrm{Cov}\bigl(X,S\boldsymbol a(X)\bigr)+S\,\mathrm{diag}\bigl(E[\boldsymbol a(X)]\bigr)S^{\top}.
\end{align*}
$$

特に $\boldsymbol a(x)=Wx+\boldsymbol a_0$（1次以下）のとき、$A=SW$ として

$$
\frac{dm}{dt}=Am+S\boldsymbol a_0,\qquad \frac{d\Sigma}{dt}=A\Sigma+\Sigma A^{\top}+S\,\mathrm{diag}(Wm+\boldsymbol a_0)\,S^{\top}
$$

と閉じる。

【証明】$f(x)=x_i$ とすると $(Lf)(x)=\sum_r a_r(x)\nu_{ri}$ で第1式を得る。$f(x)=x_ix_j$ とすると

$$
(Lf)(x)=\sum_r a_r(x)\bigl[x_i\nu_{rj}+\nu_{ri}x_j+\nu_{ri}\nu_{rj}\bigr]
$$

なので $\frac{d}{dt}E[XX^{\top}]=E[X(S\boldsymbol a)^{\top}]+E[(S\boldsymbol a)X^{\top}]+S\,\mathrm{diag}(E[\boldsymbol a])S^{\top}$。ここから $\frac{d}{dt}(mm^{\top})=m(SE[\boldsymbol a])^{\top}+(SE[\boldsymbol a])m^{\top}$ を引くと第2式になる。$\boldsymbol a$ が1次なら $\mathrm{Cov}(S\boldsymbol a(X),X)=SW\Sigma$ である。$\blacksquare$

> [!warning] 誤りやすい点
> $\boldsymbol a$ が非線形（2分子反応、ヒル型の制御）のとき、$E[\boldsymbol a(X)]\ne \boldsymbol a(E[X])$ であり、平均の方程式は高次モーメントを含んで閉じない。決定論的な反応速度式は「平均の方程式」ではない。分布によらず両者の一致が保証されるのは1次以下のネットワークである（非線形でも特定の分布では一致しうる。例えば $X$ がポアソン分布に従う時点では $E[X(X-1)]=(E[X])^2$ で、巨視的な2次の質量作用則と一致する）。

### 1.4 ランダム時間変更表現と計数過程マルチンゲール

【引用】（カーツ。Ethier–Kurtz 1986 第6章、Anderson–Kurtz 2015）仮定1.2のもとで、独立な単位率ポアソン過程 $Y_1,\dots,Y_R$ を用いて

$$
X(t)=X(0)+\sum_{r=1}^{R}\nu_r\,Y_r\!\left(\int_0^t a_r(X(s))\,ds\right)
$$

と表せる。$R_r(t)=Y_r\bigl(\int_0^t a_r(X(s))\,ds\bigr)$ は反応 $r$ の発火回数を数える**反応計数過程**である。

【引用】$R_r$ の補償過程は $A_r(t)=\int_0^t a_r(X(s))\,ds$ で、$M_r=R_r-A_r$ は局所マルチンゲールである。可予測二次変分は $\langle M_r\rangle=A_r$。異なる反応は同時に発火しない（確率1）ので、$r\ne s$ なら $\langle M_r,M_s\rangle=0$。

したがって $X$ は半マルチンゲール分解

$$
X(t)=X(0)+\int_0^t S\boldsymbol a(X(s))\,ds+\sum_r\nu_rM_r(t)
$$

をもつ。第2項が決定論的反応速度式に対応する有界変動部分、第3項がマルチンゲール部分で、その可予測二次変分は $\int_0^t S\,\mathrm{diag}(\boldsymbol a(X(s)))S^{\top}ds$ である。3節の拡散近似は、このマルチンゲール部分を同じ二次変分をもつブラウン運動の確率積分に置き換える操作である。

### 1.5 生存時間解析と同じ構造

強度 $a_r(X(t-))=c_r\,h_r(X(t-))$ は、アーレンの乗法的強度モデル $Y(t)\lambda(t)$（$\lambda$ はハザード）と同じ形をしている。分解反応 $M\to\varnothing$ では、各分子がハザード $\delta$ をもち、リスク集合の大きさが $n$ である。

| 生存時間解析（SV2） | 反応ネットワーク |
|---|---|
| 事象の計数過程 $N(t)$ | 反応計数過程 $R_r(t)$ |
| 強度 $Y(t)\lambda(t)$ | $c_r\,h_r(X(t-))$ |
| リスク集合の大きさ $Y(t)$ | 反応物の組合せ数 $h_r(X(t-))$ |
| ハザード $\lambda$ | 確率的速度定数 $c_r$ |
| 発生率 $=$ 事象数 $/$ 人時 | $\hat c_r=R_r(T)\big/\int_0^T h_r(X(s))\,ds$ |
| 打ち切り・区間打ち切り | 離散時刻観測・部分観測 |

【引用】（計数過程の尤度。Andersen–Borgan–Gill–Keiding 1993）経路 $\{X(s)\}_{0\le s\le T}$ とすべての発火が観測されたとき、対数尤度は

$$
\ell(c)=\sum_{r=1}^{R}\left[\int_0^T\log\bigl(c_rh_r(X(s-))\bigr)\,dR_r(s)-c_r\int_0^T h_r(X(s))\,ds\right]
$$

である。$c_r$ で微分して $0$ と置くと $\hat c_r=R_r(T)/\int_0^T h_r(X(s))ds$ を得る。真値でのスコアは $M_r(T)/c_r$ でマルチンゲールになり、漸近正規性はマルチンゲール中心極限定理から従う。これはコックスモデルの部分尤度の漸近理論と同じ道具立てである。

実際のデータでは発火時刻は見えない。離散時刻でしか観測できないことは区間打ち切りに、一部の分子種しか見えないことは潜在過程に対応する。8節の逆問題の難しさはここから生じる。なお、$\nu_r$ が等しい2つの反応は $X$ の経路からは区別できず、強度の和しか識別できない。

## 2. 厳密に解けるモデル

### 2.1 出生死滅過程：母関数と特性曲線法

反応 $\varnothing\xrightarrow{k}M$、$M\xrightarrow{\delta}\varnothing$ を考える。CME は

$$
\frac{dp_n}{dt}=k\,p_{n-1}-k\,p_n+\delta(n+1)\,p_{n+1}-\delta n\,p_n .
$$

**定理2.1** 初期分布の母関数を $G_0(z)$ とすると

$$
G(z,t)=G_0\bigl(1+(z-1)e^{-\delta t}\bigr)\exp\!\left[\frac{k}{\delta}(z-1)\bigl(1-e^{-\delta t}\bigr)\right].
$$

【証明】CME に $z^n$ を掛けて和をとる。$\sum_n z^nkp_{n-1}=kzG$、$\sum_n z^n\delta(n+1)p_{n+1}=\delta\,\partial_zG$、$\sum_n z^n\delta np_n=\delta z\,\partial_zG$ より

$$
\partial_tG+\delta(z-1)\,\partial_zG=k(z-1)\,G .
$$

$s=z-1$ とおく。特性曲線は $ds/dt=\delta s$ で $s(t)=s_0e^{\delta t}$。その上で $d\log G/dt=ks(t)=ks_0e^{\delta t}$ だから

$$
\log G(t)=\log G_0(1+s_0)+\frac{k}{\delta}s_0\bigl(e^{\delta t}-1\bigr).
$$

$s_0=se^{-\delta t}$ を代入すると主張を得る。$\blacksquare$

第1因子は「初期の各分子が確率 $e^{-\delta t}$ で生き残る」二項間引き、第2因子は平均 $(k/\delta)(1-e^{-\delta t})$ の独立なポアソン分布である。$t\to\infty$ で定常分布は $\mathrm{Poisson}(k/\delta)$、ファノ因子は $1$。

**系2.2（合成率が時間変化する場合）** $k$ を既知の関数 $k(t)$ に置き換えても同じ計算ができ、第2因子は $\exp\bigl[(z-1)\int_0^tk(u)e^{-\delta(t-u)}du\bigr]$ になる。つまり合成率の経路を与えたとき、分子数は平均 $\int_0^tk(u)e^{-\delta(t-u)}du$ のポアソン分布（と初期分子の間引きの和）に従う。

【証明】特性曲線上で $d\log G/dt=k(t)s_0e^{\delta t}$ を積分し、$s_0=se^{-\delta t}$ を代入する。$\blacksquare$

### 2.2 テレグラフモデルの定常分布

プロモーター状態 $g\in\{0,1\}$ と mRNA 数 $n$ の同時分布を $p_g(n)$ とする。

$$
\begin{align*}
\frac{dp_0(n)}{dt}&=-k_{\mathrm{on}}p_0(n)+k_{\mathrm{off}}p_1(n)+\delta\bigl[(n+1)p_0(n+1)-np_0(n)\bigr],\\
\frac{dp_1(n)}{dt}&=k_{\mathrm{on}}p_0(n)-k_{\mathrm{off}}p_1(n)+k_{\mathrm{syn}}\bigl[p_1(n-1)-p_1(n)\bigr]+\delta\bigl[(n+1)p_1(n+1)-np_1(n)\bigr].
\end{align*}
$$

**定理2.3（ポアソン・ベータ混合）** $k_{\mathrm{on}},k_{\mathrm{off}},k_{\mathrm{syn}},\delta>0$ とする。定常分布の母関数は

$$
G(z)={}_1F_1\bigl(\kappa_{\mathrm{on}};\ \kappa_{\mathrm{on}}+\kappa_{\mathrm{off}};\ \rho(z-1)\bigr)
$$

であり、定常分布は次の混合分布に一致する。

$$
N\mid\Psi\sim\mathrm{Poisson}(\rho\,\Psi),\qquad \Psi\sim\mathrm{Beta}(\kappa_{\mathrm{on}},\kappa_{\mathrm{off}}).
$$

【証明】手順1（母関数の方程式）。$G_g(z)=\sum_np_g(n)z^n$、$s=z-1$ とおき、定常の CME を $\delta$ で割ると

$$
\begin{align*}
s\,G_0'&=-\kappa_{\mathrm{on}}G_0+\kappa_{\mathrm{off}}G_1,\\
s\,G_1'&=\kappa_{\mathrm{on}}G_0-\kappa_{\mathrm{off}}G_1+\rho s\,G_1 .
\end{align*}
$$

手順2（1本の方程式へ）。辺々加えると $G=G_0+G_1$ について $G'=\rho G_1$、ゆえに $G_0=G-G'/\rho$。これを第1式に代入して $\rho$ を掛けると

$$
s\,G''+(\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}-\rho s)\,G'-\kappa_{\mathrm{on}}\rho\,G=0 .
$$

$u=\rho s$ とおくとクンマーの方程式 $u\,G_{uu}+(c-u)\,G_u-\alpha G=0$（$\alpha=\kappa_{\mathrm{on}}$、$c=\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}$）になる。

手順3（解の選択）。$N$ は「常に ON」の出生死滅過程（定常分布 $\mathrm{Poisson}(\rho)$）に確率的に支配されるので、$G$ は整関数で、特に $u=0$ で解析的である。クンマーの方程式の $u=0$ での指数は $0$ と $1-c$ である。$c>0$ なので $1-c$ が非負整数になるのは $c=1$ のときだけで、その場合は第2の解が対数項をもつ。したがって $u=0$ で解析的な解は ${}_1F_1(\alpha;c;u)$ の定数倍に限られ、$G(1)=1$ から定数は $1$ である。

手順4（混合表示）。$\alpha,c-\alpha>0$ のときオイラーの積分表示

$$
{}_1F_1(\alpha;c;u)=\frac{\Gamma(c)}{\Gamma(\alpha)\Gamma(c-\alpha)}\int_0^1e^{u\varphi}\varphi^{\alpha-1}(1-\varphi)^{c-\alpha-1}\,d\varphi
$$

が成り立つ（$e^{u\varphi}$ を展開して項別積分すれば確かめられる）。$e^{\rho\varphi(z-1)}$ は $\mathrm{Poisson}(\rho\varphi)$ の母関数だから、$G$ はベータ分布で混合したポアソン分布の母関数である。母関数は分布を一意に定める。$\blacksquare$

**潜在変数 $\Psi$ の意味（別証明）** $\Psi$ は「ON の割合」そのものではない。系2.2より、プロモーターの経路 $g(\cdot)$ を与えると、定常状態の $N(t)$ は平均 $k_{\mathrm{syn}}\int_0^\infty e^{-\delta u}g(t-u)\,du=\rho\,\Psi(t)$ のポアソン分布に従う。ここで

$$
\Psi(t)=\int_0^\infty\delta e^{-\delta u}\,g(t-u)\,du\in[0,1]
$$

は、過去の ON 状態を mRNA の寿命で指数的に重みづけた平均である。$(\Psi,g)$ は区分的決定論的マルコフ過程（$d\Psi/dt=\delta(g-\Psi)$）で、定常密度 $f_g(\varphi)$ は

$$
\begin{align*}
0&=-\partial_\varphi\bigl[(1-\varphi)f_1\bigr]-\kappa_{\mathrm{off}}f_1+\kappa_{\mathrm{on}}f_0,\\
0&=\partial_\varphi\bigl[\varphi f_0\bigr]+\kappa_{\mathrm{off}}f_1-\kappa_{\mathrm{on}}f_0
\end{align*}
$$

を満たす。【証明】辺々加えると $\partial_\varphi[(1-\varphi)f_1-\varphi f_0]=0$。境界で流れが $0$ なので $(1-\varphi)f_1=\varphi f_0$、つまり $f=f_0+f_1$ として $f_1=\varphi f$、$f_0=(1-\varphi)f$。第2式に代入し $\psi=\varphi(1-\varphi)f$ とおくと $\psi'/\psi=\kappa_{\mathrm{on}}/\varphi-\kappa_{\mathrm{off}}/(1-\varphi)$。よって $f\propto\varphi^{\kappa_{\mathrm{on}}-1}(1-\varphi)^{\kappa_{\mathrm{off}}-1}$。$\blacksquare$

この見方は8節で効いてくる。「ポアソンの平均が、上流の活性を指数核で積分した潜在過程である」という構造が、積分観測の最も簡単な例になっている。

**系2.4（モーメントと確率関数）**

$$
\begin{align*}
E\bigl[N(N-1)\cdots(N-k+1)\bigr]&=\rho^k\,\frac{(\kappa_{\mathrm{on}})_k}{(\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}})_k},\\
E[N]&=\frac{k_{\mathrm{syn}}}{\delta}\cdot\frac{k_{\mathrm{on}}}{k_{\mathrm{on}}+k_{\mathrm{off}}},\\
F&=1+\frac{k_{\mathrm{syn}}\,k_{\mathrm{off}}}{(k_{\mathrm{on}}+k_{\mathrm{off}})(k_{\mathrm{on}}+k_{\mathrm{off}}+\delta)},\\
P(N=n)&=\frac{\rho^n}{n!}\,\frac{\Gamma(\kappa_{\mathrm{on}}+n)\,\Gamma(\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}})}{\Gamma(\kappa_{\mathrm{on}})\,\Gamma(\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}+n)}\ {}_1F_1\bigl(\kappa_{\mathrm{on}}+n;\ \kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}+n;\ -\rho\bigr).
\end{align*}
$$

【証明】ポアソン分布の $k$ 次階乗モーメントは平均の $k$ 乗なので、$E[N^{\underline{k}}]=\rho^kE[\Psi^k]$。ベータ分布のモーメント $E[\Psi^k]=(\alpha)_k/(c)_k$ を使う。分散は全分散の法則で

$$
\mathrm{Var}(N)=E[\rho\Psi]+\mathrm{Var}(\rho\Psi)=\rho\frac{\kappa_{\mathrm{on}}}{c}+\rho^2\frac{\kappa_{\mathrm{on}}\kappa_{\mathrm{off}}}{c^2(c+1)},\qquad c=\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}
$$

となり、平均で割って $F=1+\rho\kappa_{\mathrm{off}}/(c(c+1))$。次元を戻すと主張の式になる。確率関数は $\int_0^1\frac{(\rho\varphi)^n}{n!}e^{-\rho\varphi}\,\mathrm{Beta}(\varphi)\,d\varphi$ にオイラーの積分表示を使う。$\blacksquare$

$\mathrm{CV}^2=1/E[N]+\kappa_{\mathrm{off}}/\bigl(\kappa_{\mathrm{on}}(\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}+1)\bigr)$ とも書ける。第1項がポアソン的なノイズ、第2項がプロモーターの切り替えによるノイズで、後者は平均を上げても（$\rho$ を大きくしても）消えない。

### 2.3 極限：ポアソン、負の二項分布、二峰

**命題2.5（バースト極限）** $\kappa_{\mathrm{on}}$ と $\bar b=\rho/\kappa_{\mathrm{off}}$ を固定して $\kappa_{\mathrm{off}}\to\infty$ とすると、定常分布は負の二項分布に分布収束する。

$$
P(N=n)\to\frac{\Gamma(n+\kappa_{\mathrm{on}})}{n!\,\Gamma(\kappa_{\mathrm{on}})}\left(\frac{\bar b}{1+\bar b}\right)^{n}\left(\frac{1}{1+\bar b}\right)^{\kappa_{\mathrm{on}}},\qquad E[N]=\kappa_{\mathrm{on}}\bar b,\quad F=1+\bar b .
$$

【証明】$G(z)=\sum_k\frac{(\kappa_{\mathrm{on}})_k}{(c)_k}\frac{(\bar b\kappa_{\mathrm{off}}s)^k}{k!}$。$(c)_k\ge\kappa_{\mathrm{off}}^k$ より各項は $(\kappa_{\mathrm{on}})_k\lvert\bar bs\rvert^k/k!$ で抑えられ、$\lvert\bar bs\rvert<1$ で和が収束する。$\kappa_{\mathrm{off}}^k/(c)_k\to1$ なので優収束定理より $G(z)\to\sum_k(\kappa_{\mathrm{on}})_k(\bar bs)^k/k!=(1-\bar b(z-1))^{-\kappa_{\mathrm{on}}}$。これは上の負の二項分布の母関数である。母関数が $z=1$ の左側の区間で収束すれば分布収束する。$\blacksquare$

バーストサイズが幾何分布になる理由も直接確かめられる。ON 期間中、次に起きる事象が合成である確率は $k_{\mathrm{syn}}/(k_{\mathrm{syn}}+k_{\mathrm{off}})$ なので、OFF になるまでの合成数 $B$ は

$$
P(B=j)=\left(\frac{\bar b}{1+\bar b}\right)^{j}\frac{1}{1+\bar b}\quad(j=0,1,2,\dots),\qquad E[B]=\bar b
$$

に従う。$B=0$（空のバースト）を含むことに注意する。バースト極限のモデルを直接書くと「率 $k_{\mathrm{on}}$ で幾何分布サイズのバーストが起き、各分子が率 $\delta$ で分解する」CME になり、母関数の方程式 $\delta(z-1)G'=k_{\mathrm{on}}\bigl(\tfrac{1}{1+\bar b(1-z)}-1\bigr)G$ から同じ負の二項分布が出る。

他の極限は次のとおり。

- **速い切り替え**（$\kappa_{\mathrm{on}},\kappa_{\mathrm{off}}\to\infty$、比を固定）：$\Psi$ が $\kappa_{\mathrm{on}}/c$ に集中し、$\mathrm{Poisson}(\rho\kappa_{\mathrm{on}}/c)$ になる。
- **遅い切り替え**（$\kappa_{\mathrm{on}},\kappa_{\mathrm{off}}<1$）：ベータ分布が U 字型になり、$\rho$ が大きければ $N$ の分布は $0$ 付近と $\rho$ 付近に峰をもつ。

**例2.6（線形モデルの二峰）** $\kappa_{\mathrm{on}}=\kappa_{\mathrm{off}}=0.3$、$\rho=30$ のとき、定常分布は $n=0$ と $n=27$ に極大をもち、$P(N=0)\approx0.181$、平均は $15$ だが $P(N=15)\approx0.016$ である（数値検算済み）。対応する決定論的方程式 $\dot g=k_{\mathrm{on}}(1-g)-k_{\mathrm{off}}g$、$\dot n=k_{\mathrm{syn}}g-\delta n$ は線形で、固定点は $n^{*}=15$ の1つしかない。5節で使う反例である。

### 2.4 mRNA–タンパク質の2段階モデル

$\varnothing\xrightarrow{k_m}M\xrightarrow{\delta_m}\varnothing$、$M\xrightarrow{k_p}M+P$、$P\xrightarrow{\delta_p}\varnothing$ とする。傾向関数が1次以下なので、命題1.4によりモーメントは厳密に求まる。

**命題2.7** 定常状態で $\langle m\rangle=k_m/\delta_m$、$\langle p\rangle=k_mk_p/(\delta_m\delta_p)$、

$$
F_p=1+\frac{k_p}{\delta_m+\delta_p},\qquad \mathrm{CV}_p^2=\frac{1}{\langle p\rangle}+\frac{1}{\langle m\rangle}\cdot\frac{\delta_p}{\delta_m+\delta_p}.
$$

【証明】$A=\begin{pmatrix}-\delta_m&0\\k_p&-\delta_p\end{pmatrix}$、$S\,\mathrm{diag}(\boldsymbol a)S^{\top}=\mathrm{diag}(2k_m,\ 2k_p\langle m\rangle)$。リヤプノフ方程式 $A\Sigma+\Sigma A^{\top}+S\,\mathrm{diag}(\boldsymbol a)S^{\top}=0$ の成分を順に解く。$(1,1)$ 成分から $\Sigma_{11}=\langle m\rangle$。$(1,2)$ 成分 $-(\delta_m+\delta_p)\Sigma_{12}+k_p\Sigma_{11}=0$ から $\Sigma_{12}=k_p\langle m\rangle/(\delta_m+\delta_p)$。$(2,2)$ 成分 $2k_p\Sigma_{12}-2\delta_p\Sigma_{22}+2k_p\langle m\rangle=0$ から $\Sigma_{22}=\langle p\rangle\bigl(1+k_p/(\delta_m+\delta_p)\bigr)$。$\blacksquare$

$\tau_m=1/\delta_m$、$\tau_p=1/\delta_p$ と書くと第2項は $\frac{1}{\langle m\rangle}\frac{\tau_m}{\tau_m+\tau_p}$ で、「mRNA のノイズが、タンパク質の寿命による時間平均で減衰して伝わる」と読める（4.3節）。$\delta_m\gg\delta_p$ のとき、1本の mRNA は寿命の間に平均 $\bar b=k_p/\delta_m$ 個のタンパク質を幾何分布に従って作り、$F_p\approx1+\bar b$ となる。このときタンパク質数の分布は負の二項分布（形状 $k_m/\delta_p$）で近似できる（【引用】Shahrezaei–Swain 2008）。

### 2.5 タンパク質の連続近似とフィードバック（Friedman–Cai–Xie 型）

タンパク質量 $x\ge0$ を連続量とみなし、「率 $k_{\mathrm b}c(x)$ でバーストが起き、サイズは平均 $\bar b$ の指数分布、バースト間は $\dot x=-\delta_px$」とする。$c(x)\ge0$ は自己制御を表す関数で、フィードバックなしは $c\equiv1$。密度 $p(x,t)$ は

$$
\frac{\partial p}{\partial t}=\frac{\partial}{\partial x}\bigl[\delta_px\,p\bigr]+k_{\mathrm b}\int_0^x\nu(x-y)\,c(y)\,p(y,t)\,dy-k_{\mathrm b}c(x)\,p,\qquad\nu(u)=\frac{1}{\bar b}e^{-u/\bar b}
$$

に従う。$a=k_{\mathrm b}/\delta_p$（タンパク質寿命あたりの最大バースト回数）とおく。

**定理2.8** 定常密度 $p$ が存在し、$x\downarrow0$ で $xp(x)\to0$ を満たすなら

$$
p(x)=C\,x^{-1}e^{-x/\bar b}\exp\!\left(a\int^{x}\frac{c(y)}{y}\,dy\right).
$$

【証明】$\partial_x\int_0^xc(y)p(y)e^{-(x-y)/\bar b}dy=c(x)p(x)-\int_0^x\nu(x-y)c(y)p(y)dy$ なので、方程式は保存形 $\partial_tp=-\partial_xJ$、

$$
J(x)=-\delta_pxp(x)+k_{\mathrm b}\int_0^xc(y)p(y)e^{-(x-y)/\bar b}\,dy
$$

に書ける（積分項は「$y<x$ からバーストで $x$ を飛び越える流れ」）。定常では $J$ は定数で、仮定より $J(0+)=0$ だから $J\equiv0$。$\psi(x)=xp(x)e^{x/\bar b}$ とおくと $\psi(x)=a\int_0^x\frac{c(y)}{y}\psi(y)dy$、すなわち $\psi'=a\,c(x)\psi/x$。これを解いて主張を得る。$\blacksquare$

例を挙げる（$K$ は閾値、$n_{\mathrm H}$ はヒル係数、$\varepsilon\ge0$ は基底発現）。

| 制御 | $c(x)$ | 定常密度（正規化定数を除く） |
|---|---|---|
| なし | $1$ | $x^{a-1}e^{-x/\bar b}$（ガンマ分布、形状 $a$、尺度 $\bar b$） |
| 負のフィードバック | $\dfrac{K^{n_{\mathrm H}}}{K^{n_{\mathrm H}}+x^{n_{\mathrm H}}}+\varepsilon$ | $x^{a(1+\varepsilon)-1}e^{-x/\bar b}\bigl[1+(x/K)^{n_{\mathrm H}}\bigr]^{-a/n_{\mathrm H}}$ |
| 正のフィードバック | $\varepsilon+\dfrac{x^{n_{\mathrm H}}}{K^{n_{\mathrm H}}+x^{n_{\mathrm H}}}$ | $x^{a\varepsilon-1}e^{-x/\bar b}\bigl[1+(x/K)^{n_{\mathrm H}}\bigr]^{a/n_{\mathrm H}}$ |

フィードバックなしのガンマ分布は、命題2.5の負の二項分布の連続版である。正のフィードバックの密度は二峰になりうる（$a=10$、$\bar b=5$、$n_{\mathrm H}=4$、$K=30$、$\varepsilon=0.2$ で極大が $x\approx5.0$ と $x\approx48.7$）。

> [!warning] 定常密度が存在しない場合
> 正のフィードバックで $\varepsilon=0$ とすると、上の式は $x\to0$ で $x^{-1}$ のように振る舞い積分できない。これは式の誤りではなく、定常密度が存在しないことを示している。$c(x)=x^{n_{\mathrm H}}/(K^{n_{\mathrm H}}+x^{n_{\mathrm H}})$ のとき、$x(t)=x_0e^{-\delta_pt}$ に沿った累積バースト率 $\int_0^\infty k_{\mathrm b}c(x(t))dt\le k_{\mathrm b}(x_0/K)^{n_{\mathrm H}}/(n_{\mathrm H}\delta_p)$ が有限なので、正の確率でバーストが二度と起きず $x\to0$ に落ちる。定常分布は $0$ に集中する。式を機械的に正規化してはならない。

**命題2.9（離散版）** 分子数 $n$ の離散モデル（率 $k_{\mathrm b}c(n)$ で幾何分布サイズのバースト、率 $\delta_pn$ で分解）の定常分布は、$q=\bar b/(1+\bar b)$ として

$$
p_n=p_0\,\frac{q^n}{n!}\prod_{m=0}^{n-1}\bigl(m+a\,c(m)\bigr).
$$

【証明】$n-1$ と $n$ の間の切断を横切る確率の流れの釣り合いは $\delta_pnp_n=k_{\mathrm b}\sum_{m<n}c(m)p_mP(B\ge n-m)$ で、$P(B\ge j)=q^j$。$\psi_n=np_nq^{-n}$ とおくと $\psi_n=a\sum_{m<n}c(m)p_mq^{-m}$、ゆえに $\psi_{n+1}-\psi_n=a\,c(n)\psi_n/n$（$n\ge1$）、$\psi_1=a\,c(0)p_0$。したがって $\psi_n=a\,c(0)p_0\prod_{m=1}^{n-1}(m+a\,c(m))/m$ で、$p_n=q^n\psi_n/n$ に代入して主張を得る。$\blacksquare$

$c\equiv1$ なら $p_n\propto q^n(a)_n/n!$ で負の二項分布に戻る。この離散版の式は自分で導出して数値検算したものであり、文献（Kumar–Platini–Kulkarni 2014 など）の表式との照合は未実施である（要確認）。

## 3. 系サイズ展開と拡散近似

### 3.1 密度依存スケーリングとクラマース・モヤル展開

**仮定3.1（密度依存性）** 傾向関数が $a_r(n)=\Omega\,\tilde a_r(n/\Omega)$ の形をしている（質量作用則では $\Omega\to\infty$ の主要項として成り立つ）。

【形式的導出】濃度 $x=n/\Omega$ の密度 $P(x,t)$ について、CME は $\partial_tP=\Omega\sum_r[\tilde a_r(x-\nu_r/\Omega)P(x-\nu_r/\Omega,t)-\tilde a_r(x)P(x,t)]$ となる。$\nu_r/\Omega$ についてテイラー展開すると

$$
\frac{\partial P}{\partial t}=\sum_{k=1}^{\infty}\frac{(-1)^k}{k!}\,\Omega^{1-k}\sum_{r}(\nu_r\cdot\nabla)^k\bigl[\tilde a_r(x)P\bigr]
$$

（クラマース・モヤル展開）。$k=2$ で打ち切るとフォッカープランク方程式

$$
\frac{\partial P}{\partial t}=-\nabla\cdot\bigl(S\tilde{\boldsymbol a}\,P\bigr)+\frac{1}{2\Omega}\sum_{i,j}\partial_i\partial_j\bigl[B_{ij}(x)P\bigr],\qquad B=S\,\mathrm{diag}(\tilde{\boldsymbol a})\,S^{\top}
$$

になる。厳密化には $P$ の滑らかさと高階項の評価が必要で、一般には保証されない。

### 3.2 パウラの定理：打ち切りが系統的でない理由

**定理3.2（パウラ）** 1次元のマルコフ過程について、すべての $k\ge1$ で

$$
D_k(x)=\lim_{\Delta t\downarrow0}\frac{1}{k!\,\Delta t}E\bigl[(X_{t+\Delta t}-x)^k\mid X_t=x\bigr]
$$

が存在して有限とする。ある $r\ge1$ で $D_{2r}(x)=0$ ならば、すべての $k\ge3$ で $D_k(x)=0$ である。

【証明】$Y=X_{t+\Delta t}-x$、$M_k=E[Y^k\mid X_t=x]$ とおく。コーシー・シュワルツの不等式から $n,m\ge1$ について $M_{n+m}^2\le M_{2n}M_{2m}$。両辺を $\Delta t^2$ で割って極限をとると

$$
\bigl((n+m)!\,D_{n+m}\bigr)^2\le(2n)!\,D_{2n}\cdot(2m)!\,D_{2m}.
$$

$D_{2r}=0$ とし $n=r$ とすると、すべての $m\ge1$ で $D_{r+m}=0$、つまり $k\ge r+1$ で $D_k=0$。$r\le2$ ならこれで主張が出る。$r\ge3$ なら $2(r-1)\ge r+1$ なので $D_{2(r-1)}=0$ であり、$r$ を $r-1$ に置き換えて同じ議論を繰り返せば $r=2$ に帰着する。$\blacksquare$

したがってクラマース・モヤル展開は「2階以下で止まる（拡散過程）」か「無限に続く」かのどちらかである。3階以上の有限次で打ち切った方程式は、解の非負性が保証されない。CME では1次元の場合 $D_k=\frac{1}{k!}\sum_r\nu_r^k\,a_r(x)$ で、偶数次は反応が起きる限り正だから、展開は必ず無限に続く。

【形式的導出】2階での打ち切りが「小さいパラメータについての系統的な展開」になっていないことは、次数を数えるとわかる。ゆらぎを $\xi=\sqrt{\Omega}(x-\bar x)$ の尺度で測ると、捨てた3階微分項は主要項に対して $\Omega^{-1/2}$ の大きさで、これは残した項のうち「ドリフトの2次の非線形性」「拡散係数の状態依存性」と同じ次数である。つまり打ち切ったフォッカープランク方程式は、次に述べる線形ノイズ近似の次数までは正しいが、その先の補正は一部しか含まない（ファン・カンペンの批判）。

### 3.3 ファン・カンペンの $\Omega$ 展開と線形ノイズ近似（LNA）

【形式的導出】$n=\Omega\bar x(t)+\Omega^{1/2}\xi$ とおき、$P(n,t)=\Pi(\xi,t)$ と書く。$f(n-\nu_r)=\exp(-\Omega^{-1/2}\nu_r\cdot\nabla_\xi)f$、$a_r=\Omega[\tilde a_r(\bar x)+\Omega^{-1/2}\nabla\tilde a_r(\bar x)\cdot\xi+\cdots]$、$\partial_tP=\partial_t\Pi-\Omega^{1/2}\dot{\bar x}\cdot\nabla_\xi\Pi$ を CME に代入して次数ごとに比べる。

- $\Omega^{1/2}$ の次数：**巨視的反応速度式** $\dfrac{d\bar x}{dt}=S\,\tilde{\boldsymbol a}(\bar x)$。
- $\Omega^{0}$ の次数：線形のフォッカープランク方程式

$$
\frac{\partial\Pi}{\partial t}=-\sum_{i,j}A_{ij}(t)\,\partial_i(\xi_j\Pi)+\frac12\sum_{i,j}B_{ij}(t)\,\partial_i\partial_j\Pi,\qquad A=S\,\frac{\partial\tilde{\boldsymbol a}}{\partial x}\Big|_{\bar x(t)},\quad B=S\,\mathrm{diag}\bigl(\tilde{\boldsymbol a}(\bar x(t))\bigr)S^{\top}.
$$

これは $d\xi=A(t)\xi\,dt+\sigma(t)\,dW$（$\sigma\sigma^{\top}=B$）の法則で、ガウス初期値ならガウス分布のままであり、共分散は **リヤプノフ方程式**

$$
\frac{d\Sigma}{dt}=A\Sigma+\Sigma A^{\top}+B
$$

に従う。分子数の単位でも同じ形（$A=S\,\partial \boldsymbol a/\partial n$、$B=S\,\mathrm{diag}(\boldsymbol a)S^{\top}$）になる。

【引用】（カーツ。Ethier–Kurtz 1986 第11章）$\tilde{\boldsymbol a}$ が局所リプシッツで、$\bar x$ が $[0,T]$ 上に存在し、初期値が収束するなら、$\sup_{t\le T}\lvert X_\Omega(t)/\Omega-\bar x(t)\rvert\to0$（概収束）。さらに $\tilde{\boldsymbol a}$ が $C^1$ で、初期のゆらぎ $\sqrt\Omega\,(X_\Omega(0)/\Omega-\bar x(0))$ が $\xi(0)$ に分布収束するなら、$\sqrt\Omega\,(X_\Omega/\Omega-\bar x)$ は $[0,T]$ 上で上のガウス過程 $\xi$ に分布収束する。

参考書『確率的数理生物学』（[[確率的数理生物学_案内]]）では、この2つを仮定つきで証明している。大数の法則が定理8.4、中心極限定理が定理8.12である。安定な平衡点のまわりの定常なゆらぎの共分散がリヤプノフ方程式で決まることは、定理8.19で示している。

> [!warning] 適用限界
> この収束は**有限区間 $[0,T]$ 上**のもので、$t$ について一様ではない。多安定系では $e^{c\Omega}$ 程度の時間でアトラクター間の遷移が起き、LNA（単峰のガウス分布）は定常分布の記述として破綻する。また LNA は負の分子数にも確率を与える。

**例3.3（LNA が平均と分散を厳密に与える例）** テレグラフモデルは、$g\in\{0,1\}$ を分子数とみなすと傾向関数 $(k_{\mathrm{on}}(1-g),\ k_{\mathrm{off}}g,\ k_{\mathrm{syn}}g,\ \delta n)$ がすべて1次以下である。命題1.4より、LNA のリヤプノフ方程式は厳密な共分散を与える。$A=\begin{pmatrix}-(k_{\mathrm{on}}+k_{\mathrm{off}})&0\\k_{\mathrm{syn}}&-\delta\end{pmatrix}$、$B=\mathrm{diag}\bigl(2k_{\mathrm{on}}k_{\mathrm{off}}/(k_{\mathrm{on}}+k_{\mathrm{off}}),\ 2k_{\mathrm{syn}}\bar g\bigr)$、$\bar g=k_{\mathrm{on}}/(k_{\mathrm{on}}+k_{\mathrm{off}})$ として解くと $\Sigma_{11}=\bar g(1-\bar g)$、$\Sigma_{12}=k_{\mathrm{syn}}\Sigma_{11}/(k_{\mathrm{on}}+k_{\mathrm{off}}+\delta)$、$\Sigma_{22}=(k_{\mathrm{syn}}/\delta)(\Sigma_{12}+\bar g)$ となり、系2.4のファノ因子に一致する。ただし分布の形（例2.6の二峰）は LNA では決して再現できない。「2次モーメントまで正しい」ことと「分布が正しい」ことは別である。

### 3.4 化学ランジュバン方程式（CLE）

【形式的導出】（Gillespie 2000）時間幅 $\tau$ の間に (i) 傾向関数がほとんど変化せず、(ii) 各反応が多数回起きる（$a_r\tau\gg1$）とする。(i) より発火回数は $\mathrm{Poisson}(a_r(X(t))\tau)$、(ii) よりこれを正規分布 $N(a_r\tau,a_r\tau)$ で近似できる。$\tau$ を $dt$ とみなすと

$$
dX=S\,\boldsymbol a(X)\,dt+S\,\mathrm{diag}\bigl(\sqrt{\boldsymbol a(X)}\bigr)\,dW,
$$

$W$ は反応ごとに独立な $R$ 次元ブラウン運動である。ランダム時間変更表現（1.4節）で $Y_r(u)\approx u+W_r(u)$ と置き換えたものにあたる。

- CLE のフォッカープランク方程式は、3.1節の2階打ち切りに一致する。
- ノイズ項の書き方は一意でない。$\sigma\sigma^{\top}=S\,\mathrm{diag}(\boldsymbol a)S^{\top}$ を満たす $\sigma$ なら解の法則は同じである（マルチンゲール問題が適切な場合。PR5）。
- LNA は CLE を決定論的軌道 $\bar x(t)$ のまわりで線形化したものである。CLE は乗法的ノイズをもつ非線形 SDE で、分布の歪みや二峰性を表せる点が LNA と異なる。
- 条件 (i)(ii) を同時に満たす $\tau$ があるのは、関係するすべての分子種が多数あるときだけである。
- 参考書『確率的数理生物学』では、定義8.20とそれに続く節で、CLE の定義、ノイズの本数の選び方、平方根が定義できなくなる問題を扱う。

### 3.5 拡散近似の限界

**(a) 境界と負値** $\varnothing\to M\to\varnothing$ の CLE は $dX=(k-\delta X)dt+\sqrt{k}\,dW_1-\sqrt{\delta X}\,dW_2$ で、$X=0$ でも拡散係数が $k>0$ なので $X$ は負になり、そこで $\sqrt{\delta X}$ が実数でなくなる。CLE は境界に達するまでしか定義されない。反射壁や複素数値への拡張（Schnoerr–Sanguinetti–Grima 2014）は別のモデルを作っているのであって、CME の近似としての根拠は別途必要である。

**(b) 少数分子と離散状態** プロモーター状態（$0$ か $1$）や数分子の転写因子は拡散近似できない。離散変数を連鎖のまま残し、多数分子の変数だけを連続化するハイブリッド（区分的決定論的マルコフ過程、切り替え拡散）が自然で、2.2節の $(\Psi,g)$ や2.5節のモデルはその例である。

**(c) 稀事象** 遷移率の指数が CME と拡散近似で異なる。

**命題3.4（1次元での準ポテンシャルの比較）** 出生率 $\lambda_n=\Omega\lambda(n/\Omega)$、死亡率 $\mu_n=\Omega\mu(n/\Omega)$ の出生死滅連鎖を考え、区間 $[x_0,x]$ で $\lambda,\mu$ は正で連続とする。

1. 定常分布は $\pi_n=\pi_{n-1}\lambda_{n-1}/\mu_n$ を満たし、$n/\Omega\to x$、$n_0/\Omega\to x_0$ のとき $-\frac1\Omega\log\frac{\pi_n}{\pi_{n_0}}\to\int_{x_0}^{x}\log\frac{\mu(y)}{\lambda(y)}\,dy=:S_{\mathrm{CME}}(x)-S_{\mathrm{CME}}(x_0)$。
2. 2階打ち切りのフォッカープランク方程式の流れ $0$ の定常解は $P\propto(\lambda+\mu)^{-1}\exp(-\Omega S_{\mathrm{FP}})$、$S_{\mathrm{FP}}(x)=\int^{x}\frac{2(\mu-\lambda)}{\mu+\lambda}\,dy$。
3. $u=\log(\mu/\lambda)$ とおくと $S_{\mathrm{CME}}'=u$、$S_{\mathrm{FP}}'=2\tanh(u/2)=u-u^3/12+\cdots$。

【証明】1. 出生死滅連鎖は詳細釣り合い $\pi_{n-1}\lambda_{n-1}=\pi_n\mu_n$ を満たす。対数をとると $\log(\pi_n/\pi_{n_0})=\sum_{i=n_0+1}^{n}[\log\lambda((i-1)/\Omega)-\log\mu(i/\Omega)]$ で、これは $\Omega\int_{x_0}^{x}\log(\lambda/\mu)dy$ のリーマン和である。2. 流れ $0$ の条件 $(\lambda-\mu)P-\frac{1}{2\Omega}\partial_x[(\lambda+\mu)P]=0$ を $Q=(\lambda+\mu)P$ について解く。3. $(\mu-\lambda)/(\mu+\lambda)=(e^u-1)/(e^u+1)=\tanh(u/2)$。$\blacksquare$

1次元では拡散近似の障壁が低く出ること、つまり $\lvert\log(\mu/\lambda)\rvert\ge2\lvert\mu-\lambda\rvert/(\mu+\lambda)$ で、等号は $\mu=\lambda$ のときだけであることは、参考書『確率的数理生物学』の命題10.21にある。

両者は固定点の近く（$u\approx0$）では $u^2$ の次数まで一致するが、固定点から離れると異なる。平均遷移時間は $e^{\Omega\Delta S}$ に比例するので、誤差の比は $e^{\Omega(\Delta S_{\mathrm{CME}}-\Delta S_{\mathrm{FP}})}$ で、$\Omega$ について指数的に大きくなる。

| 例 | $\Delta S_{\mathrm{CME}}$ | $\Delta S_{\mathrm{FP}}$ | 備考 |
|---|---|---|---|
| $\lambda=k$、$\mu=x$（ポアソン）で $x=k$ から $x=0$ へ | $k$ | $(4\log2-2)k\approx0.773k$ | $P(N\approx0)$ を $e^{0.227\Omega k}$ 倍に過大評価 |
| $\lambda=0.05+\dfrac{2x^2}{1+x^2}$、$\mu=x$ の低→高 | $0.14378$ | $0.14224$ | 厳密な平均初到達時刻の傾き $d\log T/d\Omega$ は $0.14374$（$\Omega=400\to800$） |
| 同、高→低 | $0.021501$ | $0.021498$ | 区別できない |

2行目の例では差が小さい（遷移率の比は $\Omega=200$ で約 $1.4$ 倍、$\Omega=2000$ で約 $21$ 倍）。経路上で $\lvert\log(\mu/\lambda)\rvert$ が小さいためである。つまり「拡散近似は稀事象で指数が誤る」は一般に正しいが、誤差の大きさは経路上の $\lvert\log(\mu/\lambda)\rvert$ で決まり、分岐点の近く（障壁が浅い場合）では拡散近似はよい。絶滅のように $\lambda$ と $\mu$ の比が大きく崩れる領域を通る事象では大きく誤る。

## 4. 内因性ノイズ・外因性ノイズと細胞周期

### 4.1 全分散の法則による分解

$Z$ を細胞ごとに異なる環境変数（速度定数、リボソーム量、体積、細胞周期の位置など）とする。$\mathrm{Var}(X)=E[\mathrm{Var}(X\mid Z)]+\mathrm{Var}(E[X\mid Z])$ の第1項を**内因性ノイズ**、第2項を**外因性ノイズ**と呼ぶ。

**命題4.1（二重レポーター。Swain–Elowitz–Siggia）** 同じ細胞内の2つのレポーター $X_1,X_2$ が、$Z$ を与えたとき条件付き独立で同分布とする。このとき

$$
\mathrm{Cov}(X_1,X_2)=\mathrm{Var}\bigl(E[X_1\mid Z]\bigr),\qquad\frac12E\bigl[(X_1-X_2)^2\bigr]=E\bigl[\mathrm{Var}(X_1\mid Z)\bigr].
$$

【証明】共分散の分解 $\mathrm{Cov}(X_1,X_2)=E[\mathrm{Cov}(X_1,X_2\mid Z)]+\mathrm{Cov}(E[X_1\mid Z],E[X_2\mid Z])$ で、第1項は条件付き独立性から $0$、第2項は同分布性から $\mathrm{Var}(E[X_1\mid Z])$。また条件付き独立同分布より $E[(X_1-X_2)^2\mid Z]=2\mathrm{Var}(X_1\mid Z)$。$\blacksquare$

参考書『確率的数理生物学』（[[確率的数理生物学_案内]]）の定理9.7は、この命題を仮定つきで述べ、続く反例で条件付き同分布と条件付き独立をそれぞれ外している。

両辺を $E[X_1]E[X_2]$ で割ったものが $\mathrm{CV}^2_{\mathrm{ext}}$、$\mathrm{CV}^2_{\mathrm{int}}$ で、和が $\mathrm{CV}^2_{\mathrm{tot}}$ になる。

### 4.2 この分解の注意点

1. **分解は $Z$ の選び方に依存する。** 何を「環境」とみなすかで内因性・外因性の値は変わる。物理的に一意な量ではない。条件にする情報を細かくすると外因性ノイズが増え、内因性ノイズが減る（参考書『確率的数理生物学』定理9.2）。
2. **$Z$ が時間変動するとき**、条件づけるのは $Z$ の履歴全体である。二重レポーターで測った内因性ノイズは、環境を一定に固定した仮想的な系のノイズとは一般に一致しない（【引用】Hilfinger–Paulsson 2011）。
3. **条件付き独立性が破れる場合**（2つのレポーターが RNA ポリメラーゼやリボソームを奪い合う、コピー数や染色体上の位置が違う）には命題4.1は使えない。
4. **過分散の原因は1つの分布からは決まらない。** $N\mid Z\sim\mathrm{Poisson}(Z)$ で $Z$ がガンマ分布なら $N$ は負の二項分布になり、バースト極限（命題2.5）と区別できない。8.2節で再論する。

### 4.3 ノイズの伝播

命題2.7の $\mathrm{CV}_p^2=\frac{1}{\langle p\rangle}+\frac{1}{\langle m\rangle}\frac{\tau_m}{\tau_m+\tau_p}$ は、上流のノイズが下流に伝わる規則の最も簡単な例である。一般に LNA の範囲では、下流のノイズは「自分自身の出生死滅によるノイズ」と「上流のノイズ $\times$ 感度（対数ゲイン）の2乗 $\times$ 時間平均による減衰因子」の和になる（【引用】Paulsson 2004）。下流の寿命が長いほど上流のゆらぎは平均化される。時間平均による減衰因子の式は、参考書『確率的数理生物学』の定理9.12で証明している。この「上流の時間積分」という構造が、8.6節の積分観測の難しさと表裏をなす。

### 4.4 細胞分裂と細胞周期

**命題4.2（二項分配）** 分裂時に各分子が独立に確率 $1/2$ で一方の娘細胞に入るとする。分裂直前のファノ因子を $F$ とすると、娘細胞では $F'=(1+F)/2$。ポアソン分布（$F=1$）は保存される。

【証明】$n'\mid n\sim\mathrm{Bin}(n,1/2)$ より $E[n']=E[n]/2$、$\mathrm{Var}(n')=E[n]/4+\mathrm{Var}(n)/4$。比をとる。$\blacksquare$

娘細胞に入る割合が $1/2$ でない場合や、割合がばらつく場合の平均と分散は、参考書『確率的数理生物学』の命題9.18にある。周期が一定の細胞系譜で、分裂直後の分子数が周期的な定常状態に近づくことは、同じ本の定理9.20で証明している（次の例は、分解がなく割合が $1/2$ の場合にあたる）。

分配ノイズは $1/\langle n\rangle$ に比例し、合成・分解の内因性ノイズと同じ形でスケールする。そのためノイズの平均依存性だけからは両者を区別できない（【引用】Huh–Paulsson 2011）。

**例4.3（バーストがなくても過分散になる）** 安定な分子が一定の率 $k$ で合成され、周期 $T$（決定論的）で二項分配されるとする。ポアソン分布は独立なポアソンの加算と二項間引きで保存されるので、齢 $a\in[0,T)$ の細胞の分子数は $\mathrm{Poisson}(k(T+a))$ に従う（分裂直後の平均 $m_0$ は $m_0=(m_0+kT)/2$ より $kT$）。指数増殖する集団の齢分布は $f(a)=\frac{2\log2}{T}2^{-a/T}$ である（時刻 $t$ に齢 $a$ の細胞は時刻 $t-a$ に生まれたもので、その数は $e^{-(\log2)a/T}$ に比例する）。スナップショットではこの齢で混合されるので

$$
E[N]=\frac{kT}{\log2}\approx1.443\,kT,\qquad F=1+kT\left(\frac{1}{\log2}-2\log2\right)\approx1+0.0564\,kT .
$$

【証明】$u=a/T$ の分布は密度 $2c\,e^{-cu}$（$c=\log2$、$0\le u\le1$）で、部分積分により $E[u]=1/c-1$、$\mathrm{Var}(u)=1/c^2-2$。$E[N]=kT(1+E[u])$、$\mathrm{Var}(N)=E[N]+k^2T^2\mathrm{Var}(u)$ から従う。$\blacksquare$

$kT=100$ なら $F\approx6.6$ である。バーストも制御もないモデルで、齢の混合だけからこの過分散が生じる。スナップショットのファノ因子をそのままバーストサイズと読んではならない。

## 5. 多安定な遺伝子制御ネットワーク

### 5.1 トグルスイッチの決定論的分岐

互いに抑制しあう2遺伝子の無次元化モデル（Gardner–Cantor–Collins 2000）

$$
\frac{du}{dt}=\frac{\alpha}{1+v^{n_{\mathrm H}}}-u,\qquad\frac{dv}{dt}=\frac{\alpha}{1+u^{n_{\mathrm H}}}-v\qquad(\alpha>0,\ n_{\mathrm H}\ge1)
$$

を考える。

**命題5.1**

1. 対称な固定点 $u=v=u^{*}$ はただ1つあり、$u^{*}(1+u^{*n_{\mathrm H}})=\alpha$ を満たす。
2. そこでのヤコビ行列の固有値は $-1\pm g$、$g=\dfrac{n_{\mathrm H}u^{*n_{\mathrm H}}}{1+u^{*n_{\mathrm H}}}$。固有値 $-1+g$ の固有ベクトルは反対称方向 $(1,-1)$ である。
3. $n_{\mathrm H}=1$ のとき固定点は対称なもの1つだけで、安定である。
4. $n_{\mathrm H}>1$ のとき、対称固定点は $\alpha>\alpha_c=n_{\mathrm H}(n_{\mathrm H}-1)^{-(n_{\mathrm H}+1)/n_{\mathrm H}}$ で不安定になる。
5. $n_{\mathrm H}=2$ のとき $\alpha_c=2$。$\alpha>2$ では非対称な固定点がちょうど2つあり、$uv=1$、$u+v=\alpha$ を満たし、ともに安定である。

【証明】1. $u\mapsto u(1+u^{n_{\mathrm H}})$ は $[0,\infty)$ 上で狭義単調増加で値域が $[0,\infty)$。2. $\partial_v[\alpha/(1+v^{n})]=-\alpha nv^{n-1}/(1+v^{n})^2$ に $\alpha=u^{*}(1+u^{*n})$ を代入すると $-g$。ヤコビ行列は $\begin{pmatrix}-1&-g\\-g&-1\end{pmatrix}$。3. $g=u^{*}/(1+u^{*})<1$。また固定点の条件 $u(1+v)=\alpha=v(1+u)$ から $u=v$。4. $g$ は $u^{*}$ の、$u^{*}$ は $\alpha$ の増加関数で、$g=1$ は $u^{*n}=1/(n-1)$ のとき。このとき $\alpha=u^{*}\cdot n/(n-1)$。5. $u(1+v^2)=v(1+u^2)$ は $(u-v)(1-uv)=0$ と同値。$uv=1$ なら $u(1+v^2)=u+v=\alpha$ で、$t^2-\alpha t+1=0$ が相異なる正の実根をもつのは $\alpha>2$ のとき。そこでのヤコビ行列の非対角成分の積は $4u^3v^3/\alpha^2=4/\alpha^2<1$ なので固有値 $-1\pm2/\alpha$ はともに負。$\blacksquare$

決定論的モデルでは、協同性（$n_{\mathrm H}>1$）がなければ双安定にならない。

**命題5.1の補足（固定点の個数）** 任意の $n_{\mathrm H}>1$ について、$\alpha\le\alpha_c$ なら固定点は対称なもの1つだけ、$\alpha>\alpha_c$ ならちょうど3つで、非対称な2つは安定である。

【証明】$n=n_{\mathrm H}$、$f(x)=\alpha/(1+x^n)$、$h=f\circ f$ とおく。固定点は $h(u)=u$ の解（$v=f(u)$）に対応する。

- **$h'$ の性質**：シュワルツ微分 $\mathcal{S}f=\frac{f'''}{f'}-\frac32\bigl(\frac{f''}{f'}\bigr)^2$ を計算すると $\mathcal{S}f(x)=-\frac{n^2-1}{2x^2}<0$ で、合成則 $\mathcal{S}h=(\mathcal{S}f\circ f)\,(f')^2+\mathcal{S}f$ より $\mathcal{S}h<0$。$h'>0$ なので $h''=0$ となる点では $h'''=h'\,\mathcal{S}h<0$、つまり $h'$ は $(0,\infty)$ の内部に極小をもたない。ゆえに $\xi_1<\xi<\xi_3$ なら $h'(\xi)>\min\{h'(\xi_1),h'(\xi_3)\}$（*）。
- **高々3つ**：固定点が4つ以上あれば、平均値の定理から $h'(\xi_1)=h'(\xi_2)=h'(\xi_3)=1$ となる $\xi_1<\xi_2<\xi_3$ があり、（*）に反する。
- **$\alpha>\alpha_c$**：$f'(u^{*})=-g$ より $h'(u^{*})=g^2>1$。$h(0)=f(\alpha)>0$、$h(x)\to\alpha$（$x\to\infty$）なので、$u^{*}$ の両側に固定点が少なくとも1つずつある。よってちょうど3つ。
- **$\alpha\le\alpha_c$**：非対称な固定点 $(u,v)$ があれば $u,v$ は $u^{*}$ の両側にあるので、平均値の定理から $h'(\xi_1)=h'(\xi_3)=1$、$\xi_1<u^{*}<\xi_3$ となる点がある。（*）から $h'(u^{*})>1$ となり、$h'(u^{*})=g^2\le1$ に反する。
- **安定性**：最小の固定点 $u_1$ の左では $h(x)>x$ なので $h'(u_1)\le1$。等号なら、$h'=1$ となる3点 $u_1<\xi_1<\xi_3$ ができて（*）に反する。よって $h'(u_1)=f'(u_1)f'(v_1)<1$ で、ヤコビ行列の固有値 $-1\pm\sqrt{f'(u_1)f'(v_1)}$ はともに負。もう1つの非対称な固定点は $(v_1,u_1)$ で、固有値は同じである。$\blacksquare$

### 5.2 決定論的な双安定性と定常分布の二峰性は別の概念である

両者はしばしば同一視されるが、どちら向きの含意も一般には成り立たない。

**(a) 双安定でないのに二峰（遅いプロモーター切り替え）** 例2.6のテレグラフモデルは線形で固定点が1つだが、定常分布は二峰である。峰は「固定点」ではなく「プロモーターの離散状態」に対応している。

**(b) 双安定でないのに二峰（協同性のないトグル）** $n_{\mathrm H}=1$ に相当する、協同的結合のないトグルスイッチでも、確率的記述では二峰の定常分布が現れうる（【引用】Lipshtat–Loinger–Balaban–Biham 2006）。少数分子の離散性が効いている。

**(c) 双安定でないのに二峰（ノイズ誘起転移）** 状態に依存するノイズは定常分布の峰を動かし、分裂させることがある（例6.8）。

**(d) 双安定なのに実質的に単峰** 1次元の出生死滅連鎖では $\pi_n\ge\pi_{n-1}\iff\lambda_{n-1}\ge\mu_n$ なので、$\Omega$ が大きければ峰は安定固定点の $O(1/\Omega)$ 近傍にある。しかし2つの峰の高さの比は $e^{-\Omega[S_{\mathrm{CME}}(x_1)-S_{\mathrm{CME}}(x_2)]}$ で、$\Omega\to\infty$ では準ポテンシャルの低い方に確率が集中する。逆に $\Omega$ が小さいと峰が融合して消える。

**(e) 安定固定点があるのに定常分布が退化** 吸収状態（基底発現のない自己活性化で分子数 $0$）があると、定常分布は吸収状態に集中する。決定論的モデルの正の安定固定点に対応するのは**準定常分布**である（Keizer のパラドックス。2.5節の注意と同じ構造）。

### 5.3 確率的な系での「双安定」の意味

確率的な系での双安定性は、分布の形ではなく**時間スケールの分離**で定義するのが適切である。生成作用素の固有値を $0>-\lambda_1>-\lambda_2>\cdots$ とすると（詳細釣り合いが成り立たない系では固有値は複素数になりうるので、実部の大きさで並べる）、準安定な2状態があるとは $\lambda_1\ll\lambda_2$ のことで、$\lambda_1$ は2方向の遷移率の和に近い（$\lambda_1\sim e^{-\Omega\Delta S}$）。定常分布は「どこにいるか」を、$\lambda_1$ は「どれだけ留まるか」を表す。観測時間が $1/\lambda_1$ より短い実験で見えるのは初期状態に依存した分布（ヒステリシス）であり、定常分布ではない。

## 6. 地形（ランドスケープ）とその落とし穴

### 6.1 定義

**定義6.1** 定常密度 $p_{\mathrm{ss}}>0$ が存在するとき、$\Phi(x)=-\log p_{\mathrm{ss}}(x)$ を（定常分布から定まる）**地形**と呼ぶ。

**勾配系では真のポテンシャルに一致する。**【証明】$dX=-\nabla U\,dt+\sqrt{2D}\,dW$ で $e^{-U/D}$ が可積分とする。$p=Ce^{-U/D}$ に対して確率流 $J=-\nabla U\,p-D\nabla p=0$ なので $p$ は定常解で、$\Phi=U/D+$ 定数。$\blacksquare$

**準ポテンシャル**は、ノイズを $\sqrt\varepsilon\,\sigma$ としたときの $V(x)=\lim_{\varepsilon\to0}\bigl(-\varepsilon\log p^{\varepsilon}_{\mathrm{ss}}(x)\bigr)$ である（極限が存在する場合。【引用】フレイドリン・ヴェンツェル）。$\Phi$ は有限のノイズでの量、$V$ は弱ノイズ極限の量で、別物である。

**記号の使い分け**：ドリフトのポテンシャルを $U$、定常密度から作る地形を $\Phi$、準ポテンシャルを $V$ と書く。ノイズを $\sqrt\varepsilon\,\sigma\,dW$ と書くときは、強さを掛けた地形 $\phi_\varepsilon=-\varepsilon\log p_{\mathrm{ss}}=\varepsilon \Phi$ を使う。$\varepsilon\to0$ で $V$ と比べるのは $\phi_\varepsilon$ の方で、$\Phi$ は $1/\varepsilon$ の速さで大きくなる。このノートの $\Phi$ は標準正規分布の分布関数ではない。上の勾配系では $\sigma=I$、$\varepsilon=2D$ なので $\phi_\varepsilon=2U+$ 定数となる。

### 6.2 勾配部分と回転部分への分解

**命題6.2** $dX=b\,dt+\sigma\,dW$、$a=\sigma\sigma^{\top}$ が滑らかで、定常密度 $p_{\mathrm{ss}}>0$ が滑らかとする。定常確率流を $J_{\mathrm{ss}}=bp_{\mathrm{ss}}-\frac12\nabla\cdot(ap_{\mathrm{ss}})$ とすると

$$
b=-\frac12a\nabla \Phi+\frac12\nabla\cdot a+\frac{J_{\mathrm{ss}}}{p_{\mathrm{ss}}},\qquad\nabla\cdot J_{\mathrm{ss}}=0,
$$

ここで $(\nabla\cdot a)_i=\sum_j\partial_ja_{ij}$。

【証明】$J_i=b_ip-\frac12\sum_j(\partial_ja_{ij})p-\frac12\sum_ja_{ij}\partial_jp$ に $\partial_jp=-p\,\partial_j\Phi$ を代入し、$p$ で割って $b_i$ について解く。$\nabla\cdot J_{\mathrm{ss}}=0$ は定常のフォッカープランク方程式そのものである。$\blacksquare$

$a=2D\,I$（一様等方ノイズ）なら $b=-D\nabla \Phi+J_{\mathrm{ss}}/p_{\mathrm{ss}}$ で、「地形の勾配」と「確率流による回転的な力」の和になる（Wang–Xu–Wang 2008 の枠組み）。$J_{\mathrm{ss}}\equiv0$ が詳細釣り合いである。

【形式的導出】弱ノイズ $a=\varepsilon a_0$ では、$p\approx e^{-V/\varepsilon}$ を定常フォッカープランク方程式に代入した主要項からハミルトン・ヤコビ方程式 $b\cdot\nabla V+\frac12\nabla V\cdot a_0\nabla V=0$ を得る。$b=-\frac12a_0\nabla V+\ell$ と書くと $\ell\cdot\nabla V=0$（直交分解）であり、決定論的軌道に沿って $\frac{d}{dt}V=-\frac12\nabla V\cdot a_0\nabla V\le0$、つまり $V$ はリヤプノフ関数になる。有限ノイズの $\Phi$ では、この直交性もリヤプノフ性も一般には成り立たない。

### 6.3 落とし穴

#### (i) $-\log p_{\mathrm{ss}}$ は座標変換で不変でない

**命題6.3** $y=h(x)$ が微分同相のとき、$\Phi_Y(y)=\Phi_X(x(y))-\log\bigl\lvert\det\,\partial x/\partial y\bigr\rvert$。

【証明】密度の変数変換 $p_Y(y)=p_X(x(y))\lvert\det\partial x/\partial y\rvert$ の対数をとる。$\blacksquare$

**例6.4（対数変換で峰が動き、現れる）** ガンマ分布 $p_X(x)\propto x^{a-1}e^{-x/\bar b}$ の極大点は $a>1$ で $x=(a-1)\bar b$、$a\le1$ では内部に極大がない（$x=0$ で最大または発散）。$y=\log x$ では $p_Y(y)\propto e^{ay}\exp(-e^{y}/\bar b)$ で、極大は $a-e^{y}/\bar b=0$ すなわち $x=a\bar b$ にある。$a=3,\ \bar b=2$ なら峰は $x=4$ から $x=6$ へ動く。$a=0.7$ なら、$x$ では「$0$ に張り付いた単調減少」だったものが、$\log x$ では $x=1.4$ に「井戸」をもつ。井戸の位置も個数も座標に依存する。

不変なのは密度の値ではなく、領域の確率 $\int_Ap_{\mathrm{ss}}$ である。$\Phi$ は基準測度 $m$ に対する密度 $-\log(d\mu/dm)$ として初めて意味をもち、基準測度を明示しなければならない。弱ノイズ極限では、$x$ によらない正規化の項（$\log\varepsilon$ の次数）を除いて $\Phi=V/\varepsilon+O(1)$ で、ヤコビ行列式の項も $O(1)$ なので、$V$ は座標によらない。実データは有限ノイズであり、しかも $\log(1+x)$ 変換、主成分、非線形埋め込み（UMAP など）の座標で密度を推定することが多い。非線形埋め込みはヤコビ行列式が一様でも既知でもないので、そこでの密度から描いた「地形」の井戸の深さは、力学的な意味をもたない。

周辺化も同様である。$\Phi_1(x_1)=-\log\int e^{-\Phi(x_1,x_2)}dx_2$ は $\Phi$ の断面ではなく、消去した方向の広がり（エントロピー）を含む。周辺分布の峰の個数は同時分布の峰の個数と一致するとは限らない。

#### (ii) 非勾配系では地形だけでは力学が決まらない

**例6.5（回転が地形に現れない）** $dX=(-I+\omega\mathcal{J})X\,dt+\sqrt{2D}\,dW$、$\mathcal{J}=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$ とする。定常分布は任意の $\omega$ で $N(0,DI)$、つまり $\Phi=\lvert x\rvert^2/(2D)$ である。

【証明】定常共分散は $A\Sigma+\Sigma A^{\top}+2DI=0$（$A=-I+\omega\mathcal{J}$）の解。$\Sigma=DI$ を代入すると $D(A+A^{\top})+2DI=-2DI+2DI=0$（$\mathcal{J}^{\top}=-\mathcal{J}$ を使った）。安定な $A$ に対し解は一意である。$\blacksquare$

一方、確率流は $J_{\mathrm{ss}}=\omega\mathcal{J}x\,p_{\mathrm{ss}}\ne0$ で、時間相関 $\mathrm{Cov}(X_{t+\tau},X_t)=De^{A\tau}$ は $\omega$ に依存して回転する。同じ地形をもつ系が、まったく異なる力学（振動的な相関、遷移経路の向き）をもつ。非勾配系では遷移経路は一般に鞍点を通る最急勾配線に沿わず、行きと帰りの経路も一致しない。GRN は一般に非勾配系である（相互作用が対称でない）。

#### (iii) 地形は時間スケールの情報を持たない

**例6.6** 任意の定数 $M>0$ に対して $dX=-M\nabla U\,dt+\sqrt{2MD}\,dW$ の定常分布は $e^{-U/D}$ に比例し、$M$ によらない。

【証明】フォッカープランク作用素が $M$ 倍になるだけで、零空間は変わらない。$\blacksquare$

すべての緩和率・遷移率は $M$ に比例するが、$\Phi$ からは $M$ が見えない。障壁の高さ $\Delta \Phi$ は遷移率の指数部分を与えるだけで、前因子（時間の単位）を与えない。これは8.2節の「定常スナップショットからは速度定数が $\delta$ との比でしか決まらない」と同じ事実の別の表現である。より一般に、与えられた $p_{\mathrm{ss}}$ と両立する $(b,a)$ は無数にある（$a$ の選び方と、$\nabla\cdot J=0$ を満たす流れの選び方の自由度）。

#### (iv) 状態依存ノイズでは峰が固定点からずれる

**命題6.7** 1次元の $dX=b(X)dt+\sigma(X)dW$（伊藤型、$a=\sigma^2>0$）の流れ $0$ の定常密度は $p_{\mathrm{ss}}\propto\frac{1}{a(x)}\exp\int^{x}\frac{2b}{a}dy$ で、その極値点は

$$
b(x)=\tfrac12a'(x)
$$

を満たす。ストラトノビッチ型 $dX=f\,dt+\sigma\circ dW$ では $f(x)=\tfrac12\sigma\sigma'$ である。

【証明】$\frac{d}{dx}\log p_{\mathrm{ss}}=-a'/a+2b/a=0$。ストラトノビッチ型は伊藤型のドリフト $b=f+\frac12\sigma\sigma'$ と $a'=2\sigma\sigma'$ を代入する。$\blacksquare$

決定論的固定点 $b=0$ と峰の位置は、$a'\ne0$ のとき一致しない。CLE のノイズは必ず状態依存（$a=S\,\mathrm{diag}(\boldsymbol a)S^{\top}$）なので、これは例外ではなく通常の状況である。

**例6.8（ノイズ誘起の二峰。Horsthemke–Lefever 型）** $dX=(\tfrac12-X)\,dt+s\,X(1-X)\circ dW$（$0<X<1$）の決定論的部分は $x=1/2$ だけを安定固定点にもつ。定常密度は

$$
p_{\mathrm{ss}}(x)\propto\frac{1}{x(1-x)}\exp\!\left(-\frac{1}{s^2x(1-x)}\right)
$$

で、$s^2\le4$ なら $x=1/2$ の単峰、$s^2>4$ なら $x_\pm=\frac12\bigl(1\pm\sqrt{1-4/s^2}\bigr)$ の二峰になる。

【証明】命題6.7（ストラトノビッチ型）で $f=\frac12-x$、$\sigma=sx(1-x)$ とすると、$\int\frac{2f}{\sigma^2}dx=\frac{1}{s^2}\int\frac{1-2x}{x^2(1-x)^2}dx=-\frac{1}{s^2x(1-x)}$。$w=x(1-x)\in(0,1/4]$ の関数として $w^{-1}e^{-1/(s^2w)}$ は $w=1/s^2$ で最大になる。$1/s^2\ge1/4$ なら $w$ について単調増加なので $w$ が最大の $x=1/2$ が唯一の峰。$1/s^2<1/4$ なら $x(1-x)=1/s^2$ の2解が峰で、$x=1/2$ は極小。$\blacksquare$

ノイズ強度を変えるだけで「地形」の井戸が1つから2つに変わる。決定論的な力学は何も変わっていない。なお、同じ式を伊藤型と読むと、命題6.7の条件 $b=\frac12a'$ は $(\frac12-x)[1-2s^2x(1-x)]=0$ となり、二峰になる閾値は $s^2>2$ に変わる。乗法的ノイズでは解釈（伊藤かストラトノビッチか）を明示しない地形の議論は意味をなさない。

### 6.4 遷移率

【引用】（クラマースの公式）1次元の過減衰系 $dX=-U'(X)dt+\sqrt{2D}\,dW$ で、井戸 $x_a$ から障壁 $x_b$ を越える率は、$D\ll\Delta U=U(x_b)-U(x_a)$ のとき

$$
k_{a\to b}\approx\frac{\sqrt{U''(x_a)\,\lvert U''(x_b)\rvert}}{2\pi}\,e^{-\Delta U/D}.
$$

【形式的導出】離散系（CME）では $\pi(n)\approx e^{-\Omega S(x)}$ と置くと、$S$ はハミルトン・ヤコビ方程式 $H(x,\nabla S)=0$、

$$
H(x,\zeta)=\sum_r\tilde a_r(x)\bigl(e^{\nu_r\cdot\zeta}-1\bigr)
$$

を満たす。拡散近似のハミルトニアンは $H_{\mathrm{FP}}=\zeta\cdot S\tilde{\boldsymbol a}+\frac12\zeta^{\top}B\zeta$ で、$e^{\nu_r\cdot\zeta}$ を $\zeta$ の2次で打ち切ったものである。1次元では $H=0$ の非自明な解が $\zeta=\log(\mu/\lambda)$、$H_{\mathrm{FP}}=0$ の解が $\zeta=2(\mu-\lambda)/(\mu+\lambda)$ で、命題3.4に一致する。

1次元の出生死滅過程については、参考書『確率的数理生物学』（[[確率的数理生物学_案内]]）が、平均時間の指数がこの離散系の作用で決まることを仮定つきで証明している。絶滅までの時間が定理10.7、2つの安定点の間の切り替わりが定理10.10である。

遷移率を知るには、(1) 正しい作用（離散系なら $H$、拡散近似の $H_{\mathrm{FP}}$ ではない）、(2) 非勾配系での最適経路、(3) 時間スケールを決める前因子、が必要で、どれも $\Phi=-\log p_{\mathrm{ss}}$ の図からは読み取れない。詳細は別ノート「大偏差原理、フレイドリン・ヴェンツェル理論、準ポテンシャルと遷移率」に委ねる。

### 6.5 地形から言えること・言えないこと

| 問い | $\Phi=-\log p_{\mathrm{ss}}$ から言えるか |
|---|---|
| 定常状態で細胞がどの領域にどれだけいるか | 言える（領域の確率は座標によらない） |
| 井戸の位置・個数・深さ | 座標と基準測度を固定したときだけ意味をもつ |
| 決定論的な固定点の位置 | 一般には言えない（状態依存ノイズ、離散性） |
| 遷移の速さ・順序・経路 | 言えない（時間スケールと確率流が必要） |
| 遷移率の指数 | 弱ノイズ極限の $V$ なら言える。有限ノイズの $\Phi$ では近似 |

## 7. 細胞集団レベルの記述

### 7.1 Population balance 方程式

内部状態 $x$ をもつ細胞の数密度を $n(x,t)$ とする。細胞内の力学の前進作用素を $L^{*}$（CME では命題1.3の $L^{*}$、拡散ではフォッカープランク作用素）、分裂率を $\gamma(x)$、死亡率を $d(x)$、母細胞の状態 $x'$ から娘細胞の状態 $x$ への分配核を $K(x\mid x')$ とすると

$$
\frac{\partial n(x,t)}{\partial t}=L^{*}n-\bigl(\gamma(x)+d(x)\bigr)n+2\int K(x\mid x')\,\gamma(x')\,n(x',t)\,dx' .
$$

【引用】適切な条件（正値性とコンパクト性。クレイン・ルトマン型の定理。正確な条件は要確認）のもとで $n(x,t)\sim Ce^{\Lambda t}\varphi(x)$ となる。$\Lambda$ は集団の増殖率、$\varphi$ は**スナップショット分布**（ある時刻に集団から無作為に選んだ細胞の状態の分布）である。

### 7.2 系譜統計とスナップショット統計

1個の細胞を追い、分裂のたびに娘の一方を等確率で選んで追い続けるものを**前向き系譜**と呼ぶ。その状態の分布は $\partial_tp=L^{*}p-\gamma p+\int K\gamma p$ に従い、確率が保存される。

**命題7.1** $\gamma$ が定数で $d=0$ とする。スナップショット分布 $\varphi$ は、「分裂率を $2\gamma$ に置き換えた前向き系譜」の定常分布に一致する。

【証明】全細胞数 $N=\int n\,dx$ は $\dot N=-\gamma N+2\gamma N=\gamma N$ を満たす（$\int L^{*}n=0$、$\int K(x\mid x')dx=1$）。$\phi=n/N$ とおくと $\partial_t\phi=L^{*}\phi-\gamma\phi+2\gamma\int K\phi-\gamma\phi=L^{*}\phi-2\gamma\phi+2\gamma\int K\phi$。これは分裂率 $2\gamma$ の系譜過程の前進方程式である。$\blacksquare$

分裂率が状態に依存しなくても、スナップショット分布は前向き系譜の分布と一致しない。増殖する集団では分裂直後の若い細胞が多く、無作為に選んだ細胞の祖先をさかのぼると分裂が率 $2\gamma$ で起きているように見えるためである。

**例7.2（平均が2倍違う）** 安定な分子が一定の率 $k$ で合成され、二項分配されるとする。

- 分裂間隔が指数分布（率 $\gamma$）のとき、前向き系譜の平均は $\dot m=k-\gamma m/2$ より $2k/\gamma$。スナップショットの平均は $k/\gamma$。
- 分裂間隔が一定値 $T$ のとき、前向き系譜の時間平均は $1.5\,kT$。スナップショットの平均は $kT/\log2\approx1.443\,kT$（例4.3）。

【証明】スナップショットの平均は分裂の仕組みによらず求まる。全分子数 $M(t)$ は分配で保存されるので $\dot M=kN$、$N\propto e^{\Lambda t}$ より $M/N\to k/\Lambda$。指数分布のとき $\Lambda=\gamma$、一定周期のとき $\Lambda=\log2/T$。前向き系譜は、指数分布の場合は上の平均方程式、一定周期の場合は齢 $a$ での平均 $k(T+a)$ の $[0,T)$ 上の一様平均である。$\blacksquare$

「希釈は増殖率に等しい実効的な分解率として扱える」という慣用的な近似は、**スナップショットの平均**については厳密に正しい（$k/\Lambda$）。しかし系譜に沿った統計や、分散・分布の形については正しくない。

### 7.3 選択がある場合

【証明】（多対一の公式）死亡がないとする。家系図を与えたとき、前向き系譜が時刻 $t$ の特定の細胞 $c$ に到達する確率は $2^{-D_c}$（$D_c$ は $c$ までの分裂回数）である。したがって $E_{\mathrm{fw}}[2^{D_t}\mid\text{家系図}]=\sum_c2^{-D_c}2^{D_c}=N_t$ で、期待値をとると $E[N_t]=E_{\mathrm{fw}}[2^{D_t}]$。$\blacksquare$

イェンセンの不等式より $\Lambda\ge(\log2)\lim_{t}E_{\mathrm{fw}}[D_t]/t$ で、分裂回数にばらつきがあると集団の増殖率は系譜の平均分裂率より大きい。$\gamma$ が状態 $x$ に依存する（発現量が増殖に影響する）と、スナップショット分布は増殖の速い状態に偏る。

逆問題への含意は次のとおり。

- scRNA-seq は細胞を破壊するスナップショットで、齢・増殖率で重みづけられた集団分布 $\varphi$ を見ている。単一細胞の CME（分裂なし）の定常分布をそのまま当てはめるとモデルの誤特定になる。
- マザーマシンなどの系譜追跡は系譜統計を見ている。データの型とモデルの型を一致させる必要がある。
- 増殖・死があるとき、スナップショットの時系列から力学を推定するには増殖項の仮定が必要で、回転的な流れは原理的に決まらない（【引用】Weinreb ほか 2018。6.3節(ii)と同じ事情）。

## 8. 逆問題：データから何が決まり、何が決まらないか

### 8.1 スナップショットのカウントデータの尤度

細胞 $i=1,\dots,n_{\mathrm c}$ の観測カウントを $y_i$ とする。各分子が独立に確率 $q$（捕捉効率）で検出されるとすると $y\mid N\sim\mathrm{Bin}(N,q)$。

**命題8.1（二項間引きでポアソン・ベータ形が保たれる）** $N$ が定理2.3の分布に従うとき、$y\mid\Psi\sim\mathrm{Poisson}(q\rho\Psi)$、$\Psi\sim\mathrm{Beta}(\kappa_{\mathrm{on}},\kappa_{\mathrm{off}})$。また $F_y-1=q(F_N-1)$。

【証明】二項間引きの母関数は $G_y(z)=G_N(1-q+q z)$。定理2.3より $G_y(z)={}_1F_1(\kappa_{\mathrm{on}};\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}};q\rho(z-1))$。ファノ因子は $\mathrm{Var}(y)=q(1-q)E[N]+q^2\mathrm{Var}(N)$ から従う。$\blacksquare$

対数尤度は系2.4の確率関数で $\rho$ を $q\rho$ に置き換えて $\ell(\theta)=\sum_i\log P(y_i;\kappa_{\mathrm{on}},\kappa_{\mathrm{off}},q\rho)$。数値計算では ${}_1F_1$ の評価が不安定になりやすいので、ベータ分布についての数値積分（ガウス・ヤコビ求積）で混合を直接計算する方法も用意しておく。

### 8.2 識別可能性

**命題8.2（構造的識別可能性）**

1. 定常スナップショットの分布は、$(k_{\mathrm{on}},k_{\mathrm{off}},k_{\mathrm{syn}},\delta,q)$ に $(\kappa_{\mathrm{on}},\kappa_{\mathrm{off}},q\rho)$ を通じてのみ依存する。
2. $(\kappa_{\mathrm{on}},\kappa_{\mathrm{off}},q\rho)\in(0,\infty)^3$ は分布から一意に決まる。

【証明】1. 命題8.1。2. 階乗モーメント $m_k=(q\rho)^k(\kappa_{\mathrm{on}})_k/(c)_k$（$c=\kappa_{\mathrm{on}}+\kappa_{\mathrm{off}}$）から $r_1=m_1$、$r_2=m_2/m_1$、$r_3=m_3/m_2$ を作ると $r_k=q\rho\,(\kappa_{\mathrm{on}}+k-1)/(c+k-1)$。$r_k(c+k-1)=q\rho(\kappa_{\mathrm{on}}+k-1)$ の差をとると $r_2(c+1)-r_1c=q\rho=r_3(c+2)-r_2(c+1)$ で、これを解いて

$$
\begin{align*}
q\rho&=\frac{-r_1r_2+2r_1r_3-r_2r_3}{r_1-2r_2+r_3},\qquad
\kappa_{\mathrm{on}}=\frac{2r_1(r_3-r_2)}{r_1r_2-2r_1r_3+r_2r_3},\\
\kappa_{\mathrm{off}}&=\frac{2(r_2-r_1)(r_1-r_3)(r_3-r_2)}{(r_1r_2-2r_1r_3+r_2r_3)(r_1-2r_2+r_3)}.
\end{align*}
$$

$r_k=q\rho\,(1-\kappa_{\mathrm{off}}/(c+k-1))$ より $r_1-2r_2+r_3=-2q\rho\kappa_{\mathrm{off}}/(c(c+1)(c+2))\ne0$ で、もう一方の分母 $r_1r_2-2r_1r_3+r_2r_3$ はその $-q\rho$ 倍だから、分母は $0$ にならない。$\blacksquare$

したがって、**定常スナップショットからは速度定数は分解率 $\delta$ との比でしか決まらず、合成率は捕捉効率との積でしか決まらない**。5個のパラメータのうち決まるのは3個の組合せである。これは6.3節(iii)（地形は時間スケールを持たない）と同じ事実で、絶対的な速度を得るには時間の情報（分解率の別測定、代謝標識、時系列、新生RNA）が、絶対的な分子数を得るには捕捉効率の情報（スパイクイン）が必要になる。

**実用的識別可能性**はさらに悪い。構造的には識別可能でも、次の領域では尤度が平坦な尾根をもつ。

| 領域 | 分布の極限 | データから決まる量 |
|---|---|---|
| $\kappa_{\mathrm{off}}\gg1$、$\kappa_{\mathrm{off}}\gg\kappa_{\mathrm{on}}$（バースト的） | 負の二項分布 | $\kappa_{\mathrm{on}}$ と $q\rho/\kappa_{\mathrm{off}}$ の2つ。$\kappa_{\mathrm{off}}$ と $q\rho$ は別々には決まらない |
| $\kappa_{\mathrm{on}},\kappa_{\mathrm{off}}\gg1$（速い切り替え） | ポアソン分布 | 平均 $q\rho\kappa_{\mathrm{on}}/c$ の1つ |
| $\kappa_{\mathrm{on}}\gg\kappa_{\mathrm{off}}$（ほぼ常時 ON） | ポアソン分布 | $q\rho$ の1つ |
| $q\to0$（低捕捉効率） | $F_y-1=q(F_N-1)\to0$ | 平均と、わずかな過分散 |

$k$ 次の階乗モーメントは $q^k$ で縮むので、捕捉効率が低いほど切り替えの情報はポアソン的な標本誤差に埋もれる。推定では $(\text{平均},\ \bar b,\ \kappa_{\mathrm{on}})$ のような再パラメータ化、プロファイル尤度による尾根の確認、フィッシャー情報行列の固有値の確認を行う。信頼区間が片側で無限に伸びるパラメータは「推定できた」と報告してはならない。

**外因性ノイズとの交絡** ポアソン混合は混合分布について識別可能である（【引用】Teicher 1961）。つまりデータから決まるのはポアソンの平均 $\Lambda=q\rho\Psi$ の分布までで、それが「プロモーターの切り替え」に由来するのか「細胞ごとの捕捉効率・細胞サイズ・速度定数のばらつき」に由来するのかは決まらない。バーストのない恒常発現（$\Psi\equiv1$）でも、細胞ごとの捕捉効率と合成率の積 $q_i\rho_i$ がガンマ分布に従えば、バースト極限と同じ負の二項分布になる（$0<q_i\le1$ なので、$q_i$ 単独が厳密にガンマ分布に従うことはない）。例4.3の齢の混合も同じである。分布の当てはまりのよさは、バーストの証拠にならない。

### 8.3 モーメント法

命題8.2の証明の式は、標本階乗モーメントを代入すればそのままモーメント推定量になる（Peccoud–Ycart 1995 の形）。計算が軽く、最尤法の初期値として有用である。ただし3次モーメントを使うので標本変動が大きく、分母が $0$ に近い（上の表の領域）と推定値が負や発散になる。そのときは「推定失敗」ではなく「その領域ではデータに情報がない」と解釈する。

### 8.4 モデル判別

ポアソン、負の二項分布、ポアソン・ベータは入れ子になっているが、小さいモデルは大きいモデルのパラメータを無限大に飛ばした極限（パラメータ空間の境界）にある。このとき尤度比検定統計量の $\chi^2$ 近似は正則条件が破れるため保証されない。パラメトリック・ブートストラップで帰無分布を作るか、情報量規準を補助的に使う。プロモーターが3状態以上（不応期をもつ）のモデルは、定常スナップショットではテレグラフモデルとほとんど区別できず、時間分解データが必要である。

### 8.5 時系列・動的データ

| データ | 尤度・方法 | 仮定と限界 |
|---|---|---|
| 全発火時刻が見える経路 | 計数過程の尤度（1.5節）。閉形式の最尤推定量 | 現実にはほぼ得られない |
| 時点ごとに別の細胞（破壊的測定） | 各時点の周辺分布 $p(y;t,\theta)$ の積。有限状態射影（FSP）で $p(t)=e^{Q_{\mathcal J}t}p(0)$ を計算 | 状態数が次元とともに爆発。打ち切り誤差は流出確率で評価できる（【引用】Munsky–Khammash 2006） |
| 同じ細胞の追跡（縦断） | 隠れマルコフモデルの前向きアルゴリズム（遷移は FSP、観測モデルを掛ける） | 同上 |
| 多数分子・単峰 | LNA + カルマンフィルタ（【引用】Komorowski ほか 2009） | 少数分子、プロモーター切り替え、多峰性で破綻（3.3節） |
| 一般 | 粒子フィルタによる不偏な尤度推定と擬似周辺 MCMC（粒子 MCMC。【引用】Andrieu–Doucet–Holenstein 2010、Golightly–Wilkinson 2011） | 厳密な事後分布を目標にできるが計算が重い。観測ノイズが小さいと粒子が退化する |

時間の情報が入ると、$\delta$ との比でしか決まらなかった速度定数が分離できる。誘導・阻害後の過渡応答は、定理2.1のように緩和の時定数 $1/\delta$ を直接含む。

### 8.6 潜在過程＋積分観測

多くの測定は、関心のある過程の「時間積分」を見ている。

**(a) レポーター蛍光** タンパク質 $P$ が上流の量 $M(t)$ に比例して合成されるなら

$$
P(t)=k_p\int_{-\infty}^{t}e^{-\delta_p(t-s)}M(s)\,ds\quad(\text{平均の意味で})
$$

で、レポーターは上流の活性を指数核で積分した量である。安定なレポーター（$\delta_p\to0$）なら単純な時間積分になる。蛍光タンパク質の成熟はさらに指数核を畳み込む。周波数領域では $\lvert\hat h(\omega)\rvert^2=k_p^2/(\delta_p^2+\omega^2)$ の低域通過フィルタで、$\delta_p$ より速い上流の変動は減衰する。逆に $M=(\dot P+\delta_pP)/k_p$ と微分で戻す操作は観測ノイズを増幅する不適切問題である。

**命題8.3（積分された OU 過程）** 定常な $d\xi=-\vartheta\xi\,dt+s\,dW$（$\vartheta>0$）について $Z_\Delta=\int_0^\Delta\xi_t\,dt$ とおくと

$$
\mathrm{Var}(Z_\Delta)=\frac{s^2}{\vartheta^3}\bigl(\vartheta\Delta-1+e^{-\vartheta\Delta}\bigr).
$$

【証明】$\mathrm{Cov}(\xi_t,\xi_{t'})=\frac{s^2}{2\vartheta}e^{-\vartheta\lvert t-t'\rvert}$ を $[0,\Delta]^2$ で積分する。$\int_0^\Delta\!\!\int_0^\Delta e^{-\vartheta\lvert t-t'\rvert}dt\,dt'=2\int_0^\Delta(\Delta-u)e^{-\vartheta u}du=\frac{2}{\vartheta^2}(\vartheta\Delta-1+e^{-\vartheta\Delta})$。$\blacksquare$

区間平均 $Z_\Delta/\Delta$ の分散は瞬間値の分散 $s^2/(2\vartheta)$ の $2(\vartheta\Delta-1+e^{-\vartheta\Delta})/(\vartheta\Delta)^2$ 倍で、常に $1$ より小さい。$\vartheta\Delta\gg1$ では $\mathrm{Var}(Z_\Delta)\approx(s^2/\vartheta^2)\Delta$ となり、区間1つの分散だけから決まるのは $s^2/\vartheta^2$ だけで、$s$ と $\vartheta$ は分けられない。隣の区間との共分散も使えば分けられる。間に $k-1$ 個の区間をはさむ（$k$ 個先の）区間積分との共分散は $\frac{s^2}{2\vartheta^3}(1-e^{-\vartheta\Delta})^2e^{-(k-1)\vartheta\Delta}$（$k\ge1$）なので、観測誤差がなければ、$k=2$ と $k=1$ の比 $e^{-\vartheta\Delta}$ から $\vartheta$ が、続いて分散から $s$ が決まる（[[SDEの統計的推測と逆問題_案内|SDEの統計的推測と逆問題]]の命題6.11）。ただし $\vartheta\Delta\gg1$ ではこの共分散が分散に比べて小さいので、推定には長いデータが要る。積分観測を瞬間値の観測として扱うと、ノイズを過小に、相関時間を過大に推定する。

**(b) MS2 などの新生RNAシグナル** 遺伝子上を伸長中のポリメラーゼが蛍光を発する。開始事象の計数過程を $R(t)$（強度 $k_{\mathrm{syn}}g(t)$ の二重確率ポアソン過程）、伸長にかかる時間を $T$、ポリメラーゼ1個の蛍光プロファイルを $\kappa(u)$（$0\le u\le T$ に台）とすると

$$
F(t)=\int_{t-T}^{t}\kappa(t-s)\,dR(s)
$$

で、シグナルは開始事象の**移動窓積分**である。

**命題8.4**【形式的導出】定常状態で $\bar g=k_{\mathrm{on}}/(k_{\mathrm{on}}+k_{\mathrm{off}})$、$C_g(\tau)=\bar g(1-\bar g)e^{-(k_{\mathrm{on}}+k_{\mathrm{off}})\lvert\tau\rvert}$ として

$$
\begin{align*}
E[F]&=k_{\mathrm{syn}}\,\bar g\int_0^T\kappa(u)\,du,\\
\mathrm{Cov}\bigl(F(t),F(t+\tau)\bigr)&=k_{\mathrm{syn}}\,\bar g\int\kappa(u)\kappa(u+\tau)\,du+k_{\mathrm{syn}}^2\iint\kappa(u)\kappa(v)\,C_g(\tau+u-v)\,du\,dv .
\end{align*}
$$

強度の経路を与えたときのポアソン過程についてのキャンベルの公式（第1項：ショットノイズ）と、強度の共分散（第2項：プロモーターの切り替え）の和である。箱型の $\kappa$ について数値シミュレーションと一致することを確かめた。

第1項は窓の形（箱型なら幅 $T$ の三角形）、第2項はそれにプロモーターの相関時間 $1/(k_{\mathrm{on}}+k_{\mathrm{off}})$ が畳み込まれた形である。切り替えが窓より速い（$1/(k_{\mathrm{on}}+k_{\mathrm{off}})\ll T$）と、自己相関は窓の形に支配され、切り替え速度の情報は失われる。

**(c) 状態空間モデルとしての定式化** $F(t)$ は過去 $T$ の履歴に依存するので、$(g,F)$ はマルコフでない。マルコフにするには状態を拡張する。

- 時間を $T/w$ 刻みで離散化し、直近 $w$ ステップのプロモーター状態を並べたものを状態とする隠れマルコフモデル（状態数は $2^w$。【引用】Lammers ほか 2020 の compound-state HMM）。
- 区間積分 $y_k=\int_{t_{k-1}}^{t_k}h(X_s)ds+\epsilon_k$ の形の観測では、$Z_t=\int_0^th(X_s)ds$ を状態に加える。$(X,Z)$ はマルコフだが、$dZ=h(X)dt$ にはノイズが入らないので拡散行列が退化する（準楕円型）。オイラー近似の遷移密度は $Z$ 方向の分散が $0$ になって使えない。$Z$ の条件付き分散は $\Delta^3$ の次数（積分されたブラウン運動の $s^2\Delta^3/3$）で現れるので、少なくともこの次数まで含む近似が必要である（【引用】Ditlevsen–Samson 2019）。
- LNA の範囲では $(\xi,Z)$ は線形ガウス系 $d\binom{\xi}{Z}=\begin{pmatrix}A&0\\C&0\end{pmatrix}\binom{\xi}{Z}dt+\binom{\sigma\,dW}{0}$ になり、区間 $\Delta$ の遷移の平均と共分散は行列指数関数で厳密に計算できる。観測のたびに $Z$ を $0$ に戻すカルマンフィルタで尤度が得られる（時間集約データの LNA 推定。Folia–Rattray 2018）。

学習者の研究課題（潜在確率過程と積分観測からの推定）は、この (c) の枠組みに、少数分子・離散状態（3.5節(b)）と識別可能性（8.2節）の問題が重なったものと位置づけられる。

### 8.7 推定上の限界のまとめ

1. **時間スケール**：定常データからは速度の比しか決まらない。
2. **絶対量**：捕捉効率・蛍光強度の較正なしには合成率は決まらない。
3. **交絡**：過分散の原因（バースト、外因性ノイズ、細胞周期、技術的ノイズ）は1つの周辺分布からは分離できない。
4. **積分による情報の損失**：観測の積分時間より速い過程は見えない。
5. **モデルの誤特定**：スナップショットと系譜の混同（7節）、座標と基準測度の不明示（6節）は、推定値そのものを無意味にする。
6. **対処**：実験計画（時間分解、二重レポーター、摂動）で情報を足す。細胞ごとのパラメータを変量効果とする階層モデル（医療統計の非線形混合効果モデルと同じ構造）で外因性ノイズを明示的にモデル化する。推定の前に、合成データで識別可能性を必ず確認する。

## 9. 検証状況

検算は Python（numpy / scipy / mpmath）で行った。スクリプトは作業用の一時フォルダに置いたのでリポジトリには残っていない。後続モデルは SIM 教材の一部として再実装すること（10.3節）。

### 9.1 数値で確かめた主張

| 主張 | 方法 | 結果 |
|---|---|---|
| 定理2.3・系2.4（ポアソン・ベータ、確率関数） | 打ち切った CME の零ベクトル（$n\le120$）と比較 | 最大誤差 $4\times10^{-16}$ |
| 系2.4（平均・ファノ因子） | ギレスピー法（$3\times10^6$ 事象、$k_{\mathrm{on}}=0.5$、$k_{\mathrm{off}}=1.5$、$k_{\mathrm{syn}}=20$、$\delta=1$） | 理論値 平均 $5$、$F=6$ に対し $5.02$、$5.99$。全変動距離 $0.002$ |
| 定理2.3（母関数が ${}_1F_1$） | $z=0.3$ で CME の解から計算した母関数と比較 | 15桁一致 |
| $\Psi$ の定常密度がベータ分布 | 定常方程式の残差（差分） | $10^{-8}$ 以下 |
| 例2.6（二峰） | 確率関数の極大を数える | $n=0$ と $n=27$ |
| 命題2.5（負の二項極限） | $\kappa_{\mathrm{off}}=10,100,1000$ での差 | $2\times10^{-3}$、$2\times10^{-4}$、$2\times10^{-5}$ |
| 命題2.7（2段階モデル）、例3.3 | リヤプノフ方程式の数値解 | 一致 |
| 定理2.8（フィードバックつき連続モデル） | 流れ $0$ の積分方程式の残差。負のフィードバックは PDMP のシミュレーション（間引き法）とも比較 | 残差 $10^{-15}$。平均 $32.76$／$32.75$、分散 $74.9$／$75.1$、分位点も一致 |
| 命題2.9（離散版） | 打ち切った CME の零ベクトル | 最大誤差 $10^{-15}$ |
| 命題3.4・3.5節の表 | 数値積分と、出生死滅連鎖の平均初到達時刻の厳密公式 | 表のとおり |
| 命題5.1（$\alpha_c$） | 固定点の個数（$n_{\mathrm H}=1,2,3$） | $\alpha_c$ の前後で $1$ 個から $3$ 個へ |
| 例6.4、例6.5、例6.8 | 数値的な極大点、リヤプノフ方程式、オイラー・丸山法のヒストグラム | 一致（例6.8のヒストグラムとの $L^1$ 距離 $0.026$） |
| 例4.3、例7.2 | 数値積分、分枝過程のシミュレーション（約 $2.9\times10^4$ 細胞） | スナップショット平均 $20.02$（理論 $20$）、前向き系譜 $39.86$（理論 $40$） |
| 命題8.1、命題8.2の逆変換式 | 直接計算 | 一致（$(0.5,1.5,20)$ を復元） |
| 命題8.3 | 二重数値積分 | 一致 |
| 命題8.4（箱型の $\kappa$） | 時間離散化したシミュレーション | 自己共分散が標本誤差の範囲で一致（$\tau=0$ で $11.59$／$11.68$） |

### 9.2 手計算の別経路で確かめた主張

- ファノ因子の式：ポアソン・ベータ混合の全分散の法則（系2.4）とリヤプノフ方程式（例3.3）の2経路。
- 定理2.3：クンマー方程式による導出と、潜在変数 $\Psi$ の定常密度による導出の2経路。
- 例7.2 のスナップショット平均：命題7.1 と全分子数の保存則の2経路。

### 9.3 未検証・要確認の主張

- 仮定1.2（非爆発）の十分条件、カーツの大数の法則・中心極限定理（3.3節）、クレイン・ルトマン型の定理（7.1節）は引用であり、仮定の正確な形を原典で確認していない。
- 命題5.1の補足（$n_{\mathrm H}>1$ で固定点がちょうど3つ）は、第三者検証で証明を加えた。$n_{\mathrm H}=1.1$〜$8$ の7通りで固定点を数え、$\alpha_c$ の前後で $1$ 個から $3$ 個に変わることも確かめた。
- 5.2節(b)（協同性のないトグルの二峰）、(e)（Keizer のパラドックス）は文献の結論の引用である。独立査読の数値計算では、どちらも主張に合う例が得られた（`査読_E4_遺伝子発現と生存時間.md` 2.3節）。
- 命題2.9の式と文献の表式との照合は未実施。
- 命題8.4 は一般の $\kappa$ については形式的導出のみ（箱型だけ数値確認）。
- 6.2節の弱ノイズでの直交分解、6.4節の WKB は形式的導出である。
- 8.4節（境界での尤度比検定）、8.6節(c)（準楕円型での $\Delta^3$ の近似の必要性）は一般的な原理として述べた。具体的な定理の形は原典で確認すること。
- 8.6節(a) の「相関時間を過大に推定する」は、隣接ブロックの相関 $(1-e^{-\vartheta\Delta})^2/\bigl(2(\vartheta\Delta-1+e^{-\vartheta\Delta})\bigr)>e^{-\vartheta\Delta}$ による。手計算に加え、独立査読が $\vartheta\Delta=0.1,1,5,20$ で数値的に確かめた。
- 「要確認」と付していた3件（Kumar–Platini–Kulkarni、Lammers ほか、Folia–Rattray）は、Crossref の書誌情報と著者・題名・誌名・巻が一致した。本文の主張と論文の内容の照合はしていない。

## 10. 後続モデルへの指示

### 10.1 参考書の章構成案

> [!note] 実際の章構成
> 下は、このノートを書いた時点の古い案である。その後の設計で、MB2 は全10章、MB3 と MB6 は全8章になり、章の番号も変わった。MB2 の書き終わった章の一覧は [[確率的数理生物学_案内]] にある。

このノートは3冊に分けて展開する。

**MB2 確率的数理生物学**（想定280〜320ページ、12章）

1. 反応ネットワークと CME（1.1〜1.3節）
2. ランダム時間変更・計数過程・経路尤度（1.4〜1.5節。SV2 と相互参照）
3. 確率シミュレーション（ギレスピー直接法、next reaction 法、τ-leaping とその誤差）
4. 母関数法と線形ネットワーク（2.1、2.4節）
5. テレグラフモデルとバースト（2.2〜2.3節）
6. 連続近似・PDMP・フィードバック（2.5節）
7. クラマース・モヤル展開、パウラの定理、$\Omega$ 展開、LNA（3.1〜3.3節）
8. CLE と拡散近似の限界（3.4〜3.5節）
9. ノイズの分解と伝播（4.1〜4.3節）
10. 細胞周期・分裂・細胞集団（4.4節、7節）
11. 多安定性と準安定性（5節。MB3 への橋渡し）
12. 補遺：合流型超幾何関数、ベータ・ガンマ分布、リヤプノフ方程式

**MB3 細胞運命・GRN・地形**（想定220〜260ページ、9章）

1. GRN の決定論的モデルと分岐（5.1節を一般化。M5 と相互参照）
2. 確率的 GRN と二峰性（5.2節）
3. 地形の定義と勾配・回転分解（6.1〜6.2節）
4. 地形の落とし穴（6.3節。1章を割く）
5. 準ポテンシャルと大偏差（別ノートを展開。PR5 と相互参照）
6. 遷移率と遷移経路（クラマース、WKB、最小作用経路の数値計算）
7. 準安定性とスペクトル（5.3節。マルコフ状態モデル）
8. データからの地形推定とその限界（scRNA-seq、RNA velocity、最適輸送）
9. 増殖する細胞集団と地形（7節）

**MB6 逆問題**（想定250〜300ページ、10章）

1. 逆問題の型と識別可能性（構造的・実用的。8.2節）
2. スナップショット尤度と混合分布（8.1節）
3. モーメント法とモデル判別（8.3〜8.4節）
4. 経路尤度と計数過程（1.5節）
5. 有限状態射影と隠れマルコフモデル
6. LNA とカルマンフィルタ
7. 粒子フィルタ・粒子 MCMC・近似ベイズ計算
8. 積分観測・時間集約・準楕円性（8.6節。PR9 と相互参照）
9. 階層モデル・外因性ノイズ・実験計画
10. 事例研究（テレグラフモデルの scRNA-seq への当てはめ、MS2、レポーター時系列）

### 10.2 追加すべき演習

- 易：定理2.1から平均と分散の時間発展を求める。命題4.2を示す。ポアソン分布が二項間引きで保存されることを母関数で示す。
- 中：テレグラフモデルの母関数の方程式を自分で導きクンマー方程式に帰着させる。オイラーの積分表示を項別積分で示す。命題2.7のリヤプノフ方程式を解く。命題6.7を使って CLE の峰の位置を求める。例6.8を伊藤型で解き直す。
- 難：命題2.9を自分で導く。mRNA–タンパク質モデルにプロモーター切り替えを加えた3段階モデルの $\mathrm{CV}^2$ をリヤプノフ方程式で求める。シュレーグルモデルで $S_{\mathrm{CME}}$ と $S_{\mathrm{FP}}$ の障壁を数値比較する。テレグラフモデルのフィッシャー情報行列を数値計算し、8.2節の表の各領域で最小固有値を調べる。
- 反例づくり：決定論的に単安定で定常分布が二峰になるパラメータ、双安定で実質単峰になるパラメータを自分で探す。

### 10.3 追加すべき数値実験（SIM 教材と連携）

1. ギレスピー法でテレグラフモデルを実装し、ポアソン・ベータ分布と重ねる（9.1節の再現）。$\kappa_{\mathrm{on}},\kappa_{\mathrm{off}}$ を動かして単峰・二峰・負の二項極限を図示する。
2. CME（FSP）、CLE、LNA の定常分布を、分子数を変えながら比較する。CLE が負値で破綻する様子を記録する。
3. 双安定な出生死滅モデルで、平均遷移時間の $\Omega$ 依存性を厳密公式・ギレスピー法・拡散近似で比較する。
4. 合成データからの推定：捕捉効率 $q$ と細胞数を変えてテレグラフモデルを最尤推定し、プロファイル尤度の尾根を図示する。ガンマ分布の外因性ノイズを加えたデータに当てはめ、バーストと誤認することを確かめる。
5. 積分観測：OU 過程の区間積分データに対し、「瞬間値として扱う推定」と「状態拡張したカルマンフィルタ」を比較する。
6. 例6.5の回転系で、定常分布が同じで自己相関が異なることを図示する。対数変換で地形の井戸が動く様子（例6.4）を図示する。
7. 分枝過程のシミュレーションで、スナップショット統計と系譜統計の違い（例7.2）を再現する。

### 10.4 注意点

- **記号**：ドリフト $b(\cdot)$ と平均バーストサイズ $\bar b$、ヒル係数 $n_{\mathrm H}$ と分子数 $n$、捕捉効率 $q$ とノイズ（$\mathrm{CV}^2$ と書く）を混同しない。用語 YAML に登録する。
- **バースト頻度**の2つの意味（0.3節）を必ず区別する。
- **負の二項分布のパラメータ化**：scipy の `nbinom(n, p)` では $n=\kappa_{\mathrm{on}}$、$p=1/(1+\bar b)$。
- **${}_1F_1$ の数値評価**：負の大きな引数で桁落ちする。検算では mpmath を使った。実用コードではベータ分布についての求積を使う。
- 【証明】と【形式的導出】のラベルを展開時にも保つ。形式的導出を証明に格上げするときは、仮定を明記して原典を確認する。
- 乗法的ノイズが出てくる箇所では伊藤型かストラトノビッチ型かを必ず書く。
- 「定常分布が存在する」ことを前提にした式（定理2.8、命題6.7）は、正規化できない場合に機械的に使わない。
- 生物学的な事実（典型的な速度定数、捕捉効率の値、実験手法の詳細）はこのノートでは扱っていない。参考書に書くときは原著論文で確認する。

## 11. 参考文献

書誌は著者・題名・誌名（または出版社）・年を示す。ページ番号は誤記を避けるため省いた。

**教科書・総説**

- N. G. van Kampen, *Stochastic Processes in Physics and Chemistry*, 3rd ed., Elsevier, 2007.
- C. W. Gardiner, *Stochastic Methods: A Handbook for the Natural and Social Sciences*, 4th ed., Springer, 2009.
- H. Risken, *The Fokker–Planck Equation: Methods of Solution and Applications*, 2nd ed., Springer, 1989.
- S. N. Ethier, T. G. Kurtz, *Markov Processes: Characterization and Convergence*, Wiley, 1986.
- D. F. Anderson, T. G. Kurtz, *Stochastic Analysis of Biochemical Systems*, Springer, 2015.
- D. J. Wilkinson, *Stochastic Modelling for Systems Biology*, 3rd ed., CRC Press, 2018.
- P. C. Bressloff, *Stochastic Processes in Cell Biology*, Springer, 2014.
- W. Horsthemke, R. Lefever, *Noise-Induced Transitions*, Springer, 1984.
- M. I. Freidlin, A. D. Wentzell, *Random Perturbations of Dynamical Systems*, 3rd ed., Springer, 2012.
- P. K. Andersen, Ø. Borgan, R. D. Gill, N. Keiding, *Statistical Models Based on Counting Processes*, Springer, 1993.
- O. O. Aalen, Ø. Borgan, H. K. Gjessing, *Survival and Event History Analysis: A Process Point of View*, Springer, 2008.
- D. Schnoerr, G. Sanguinetti, R. Grima, "Approximation and inference methods for stochastic biochemical kinetics—a tutorial review", *Journal of Physics A* 50, 2017.

**CME・近似・厳密解**

- D. T. Gillespie, "Exact stochastic simulation of coupled chemical reactions", *Journal of Physical Chemistry* 81, 1977.
- D. T. Gillespie, "The chemical Langevin equation", *Journal of Chemical Physics* 113, 2000.
- T. G. Kurtz, "The relationship between stochastic and deterministic models for chemical reactions", *Journal of Chemical Physics* 57, 1972.
- R. F. Pawula, "Approximation of the linear Boltzmann equation by the Fokker–Planck equation", *Physical Review* 162, 1967.
- J. Peccoud, B. Ycart, "Markovian modeling of gene-product synthesis", *Theoretical Population Biology* 48, 1995.
- A. Raj, C. S. Peskin, D. Tranchina, D. Y. Vargas, S. Tyagi, "Stochastic mRNA synthesis in mammalian cells", *PLoS Biology* 4, 2006.
- N. Friedman, L. Cai, X. S. Xie, "Linking stochastic dynamics to population distribution: an analytical framework of gene expression", *Physical Review Letters* 97, 2006.
- V. Shahrezaei, P. S. Swain, "Analytical distributions for stochastic gene expression", *PNAS* 105, 2008.
- N. Kumar, T. Platini, R. V. Kulkarni, "Exact distributions for stochastic gene expression models with bursting and feedback", *Physical Review Letters* 113, 2014.
- D. Schnoerr, G. Sanguinetti, R. Grima, "The complex chemical Langevin equation", *Journal of Chemical Physics* 141, 2014.
- P. Hänggi, H. Grabert, P. Talkner, H. Thomas, "Bistable systems: master equation versus Fokker–Planck modeling", *Physical Review A* 29, 1984.
- C. R. Doering, K. V. Sargsyan, L. M. Sander, "Extinction times for birth-death processes: exact results, continuum asymptotics, and the failure of the Fokker–Planck approximation", *Multiscale Modeling & Simulation* 3, 2005.

**ノイズ・細胞周期・集団**

- M. Thattai, A. van Oudenaarden, "Intrinsic noise in gene regulatory networks", *PNAS* 98, 2001.
- M. B. Elowitz, A. J. Levine, E. D. Siggia, P. S. Swain, "Stochastic gene expression in a single cell", *Science* 297, 2002.
- P. S. Swain, M. B. Elowitz, E. D. Siggia, "Intrinsic and extrinsic contributions to stochasticity in gene expression", *PNAS* 99, 2002.
- J. Paulsson, "Summing up the noise in gene networks", *Nature* 427, 2004.
- A. Hilfinger, J. Paulsson, "Separating intrinsic from extrinsic fluctuations in dynamic biological systems", *PNAS* 108, 2011.
- D. Huh, J. Paulsson, "Non-genetic heterogeneity from stochastic partitioning at cell division", *Nature Genetics* 43, 2011.
- C. Weinreb, S. Wolock, B. K. Tusi, M. Socolovsky, A. M. Klein, "Fundamental limits on dynamic inference from single-cell snapshots", *PNAS* 115, 2018.

**多安定性・地形**

- T. S. Gardner, C. R. Cantor, J. J. Collins, "Construction of a genetic toggle switch in *Escherichia coli*", *Nature* 403, 2000.
- A. Lipshtat, A. Loinger, N. Q. Balaban, O. Biham, "Genetic toggle switch without cooperative binding", *Physical Review Letters* 96, 2006.
- J. Wang, L. Xu, E. Wang, "Potential landscape and flux framework of nonequilibrium networks: robustness, dissipation, and coherence of biochemical oscillations", *PNAS* 105, 2008.
- J. X. Zhou, M. D. S. Aliyu, E. Aurell, S. Huang, "Quasi-potential landscape in complex multi-stable systems", *Journal of the Royal Society Interface* 9, 2012.

**推定**

- H. Teicher, "Identifiability of mixtures", *Annals of Mathematical Statistics* 32, 1961.
- B. Munsky, M. Khammash, "The finite state projection algorithm for the solution of the chemical master equation", *Journal of Chemical Physics* 124, 2006.
- M. Komorowski, B. Finkenstädt, C. V. Harper, D. A. Rand, "Bayesian inference of biochemical kinetic parameters using the linear noise approximation", *BMC Bioinformatics* 10, 2009.
- C. Andrieu, A. Doucet, R. Holenstein, "Particle Markov chain Monte Carlo methods", *Journal of the Royal Statistical Society: Series B* 72, 2010.
- A. Golightly, D. J. Wilkinson, "Bayesian parameter inference for stochastic biochemical network models using particle Markov chain Monte Carlo", *Interface Focus* 1, 2011.
- J. K. Kim, J. C. Marioni, "Inferring the kinetics of stochastic gene expression from single-cell RNA-sequencing data", *Genome Biology* 14, 2013.
- S. Ditlevsen, A. Samson, "Hypoelliptic diffusions: filtering and inference from complete and partial observations", *Journal of the Royal Statistical Society: Series B* 81, 2019.
- N. C. Lammers ほか, "Multimodal transcriptional control of pattern formation in embryonic development", *PNAS* 117, 2020.
- M. M. Folia, M. Rattray, "Trajectory inference and parameter estimation in stochastic models with temporally aggregated data", *Statistics and Computing* 28, 2018.
