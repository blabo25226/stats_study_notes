# 執筆スタイルガイド（高度数理統計学I 有限標本の最適性、ST1）

正本は `parts/*.tex`。`高度数理統計学I_有限標本の最適性.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。`tcolorbox` に包まれるのは定義・定理・命題・例題だけである。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。
- 解答：各章の演習の解答は `chNN_ans.tex` に書き、その章の直後に読み込む。演習のラベルは `enshu:01-A1` のように章番号を入れる。
- ラベル：`ch:NN`、`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 和字を含む条件の番号は、行の途中で切れないように `\jno{前2}` と書く（第2章から）。
- 数値実験の図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。
- 確率は `\Prob`、期待値は `\E` で書く。どちらも斜体の $P$、$E$ になる。
- 別行立ての数式に文を入れるときは、文全体を1つの `\text{...}` に入れ、中の数式を `$...$` で書く（和文と数式の間に空きが入る）。
- 測度の条件は (測1)・(測2)、「可算」は有限の場合も含む、ルベーグ測度は $\lambda_d$、拡張実数は $\overline\R$、像測度は $\mu\circ T^{-1}$ と書く。どれも測度論・ルベーグ積分（PR1）と同じである。
- 書けた章だけを収める。先に書かれていない章があるときは、`chNN.tex` の先頭で `\setcounter{chapter}{NN-1}` とし、章番号が設計書と合うようにする。

## この冊の記号（章の記号表とそろえる）

- 標本空間 $(\mathcal X,\mathcal A)$、モデル $\mathcal P=\{P_\theta\}$、支配測度 $\mu$（2つ目は $\kappa$）、密度 $p_\theta$、可算混合 $\lambda$ と $r_\theta=dP_\theta/d\lambda$。指数分布の率に $\lambda$ を使わない。
- スコア $S_\theta$、フィッシャー情報量 $I(\theta)$。尤度比検定は $\Lambda\le1$ で $-2\log\Lambda$。
- ヘリンガー距離は $H^2=\int(\sqrt p-\sqrt q)^2d\mu$（$1/2$ を付けない）、$\rho=\int\sqrt{pq}\,d\mu$、全変動は $\mathrm{TV}=\sup_A|P(A)-Q(A)|$、カルバック・ライブラー情報量は $K(P,Q)$。
- 打ち切りデータは $(Y,\Delta)$。像測度は $P_T=P\circ T^{-1}$。
