# 執筆スタイルガイド（高度数理統計学 II 漸近理論、ST1 第9〜17章）

正本は `parts/*.tex`。`高度数理統計学II_漸近理論.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。解答は `chNN_ans.tex`。演習のラベルは `enshu:09-A1` の形。
- ラベル：`ch:NN`、`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 第9〜17章の9章すべてが検証済み（2026-12-31）。状態は案内ノートの表に示す。
- 章番号は全3巻の通し番号（この冊は09から）。先頭の章番号は `01_front.tex` の `\setcounter{chapter}{8}` で決まる。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 確率は `\Prob`、期待値は `\E`。1観測の分布 $P$ についての積分は $Pf=\int f\,\dd P$、経験平均は $\mathbb P_nf$。確率（事象）と積分（関数）は、かっこの中身で区別する。
- 可測とは限らない事象の確率は外確率 $\Prob^*$（第9章の約束）。
- 人名は漢字・カタカナ。文献一覧の著者名だけ原綴。
- 離散と連続は、支配測度 $\mu$ で1回で証明する。
