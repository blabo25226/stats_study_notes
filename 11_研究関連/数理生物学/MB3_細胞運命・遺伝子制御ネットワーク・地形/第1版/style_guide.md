# 執筆スタイルガイド（細胞運命・遺伝子制御ネットワーク・地形、MB3）

正本は `parts/*.tex`。`細胞運命・遺伝子制御ネットワーク・地形.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox`、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox`。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。目安の時間と使う道具を書く。
- 解答は `chNN_ans.tex` に書き、その章の直後に読み込む。先頭で `\clearpage` する。演習のラベルは `enshu:02-A1` の形にする。
- ラベル：`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。名前は章番号で始める（例 `thm:02-comp`）。参照は `\cref`。
- 各章の先頭は `\setcounter{chapter}{NN-1}`、`\chapter{題}\label{ch:NN}`。
- 章を足すときは `build.py` の `CHAPTERS` に番号を加え、文献は `parts/99_bib.tex` に足す。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。
- 確率は `\Prob`、期待値は `\E`。

## この冊の記号

- 雑音の規約：$dX=b\,dt+\sqrt\varepsilon\,\sigma\,dW$、$a=\sigma\sigma^\top$。勾配系（$\sigma$ 単位行列）の定常密度は $e^{-2U/\varepsilon}$。PR6 の $a$ はこの冊の $\varepsilon a$、PH7 の $D$ は $\varepsilon a/2$。
- 「地形」は、どの定義か（勾配系のポテンシャル $U$、$\phi_\varepsilon=-\varepsilon\log p_{\mathrm{ss}}$、$\Phi=-\log p_{\mathrm{ss}}$、準ポテンシャル $V$、比喩のワディントン地形）を必ず添える。
- 分解速度は $\delta$（mRNA は $\delta_m$、タンパク質は $\delta_p$）。$\gamma$ は摩擦係数だけに使う。
- 第2章の回路の無次元の変数は $u=x_1/S$、$v=x_2/S$、時間 $\tau=kt$。$a=\alpha/(kS)$、$b=\beta/(kS)$（この章の $a$ は拡散行列ではない）。
- 第3章：遺伝子の状態 $G$、発現量 $Y$、切り替え率 $\lambda_0,\lambda_1$（定数なら $\alpha,\beta$、$\nu=\alpha+\beta$、$p=\alpha/\nu$）。
- 第5章：率$k_{AB}$（平均到達時間の逆数）、障壁$\Delta_A=2\{U(x_S)-U(x_A)\}$、切り替えの速さ$\kappa$と指数$V$（第3章と同じ。準ポテンシャル$V_A$とは別）、コミッター$q_\varepsilon$、有限連鎖の遷移率$q_{ij}$。
- 第4章：地形は (i) $U$、(ii) $\phi_\varepsilon$、(iii) $V_A$ を分ける。定常密度 $p_{\mathrm{ss}}$（または $p$。第3章の $p=\alpha/\nu$ とは別）と定常分布を区別する。雑音の行列 $a$ は第2章の母数 $a$ とは別。
- 第1章：合成の速さ$k_i$（第2章の$k$は分解の率なので別）、分解速度$\delta_i$、切り替え率$\kappa\ell_g$、分子数の尺度$K$、濃度$Z^K=N/K$、ブーリアンの状態$b$、更新の規則$f$。
- 第7章：分裂の率$\beta$、死の率$d$、正味の増え方$g=\beta-d$（$b$はドリフト）。成長率$\lambda$、1系譜の分布$\pi$、集団の分布$\rho$、左固有ベクトル$h$、先祖の分布$a^\ast=\rho h$。齢$a$、分裂時間$\tau$（密度$f$、生存関数$S$）。
