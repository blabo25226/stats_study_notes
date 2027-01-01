# 執筆スタイルガイド（空間数理生物学、MB4）

正本は `parts/*.tex`。`空間数理生物学.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox`、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox`。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。目安の時間と使う道具を書く。
- 解答は `chNN_ans.tex` に書き、その章の直後に読み込む。先頭で `\clearpage` し、節の見出しだけが頁の下に残らないようにする。演習のラベルは `enshu:05-A1` の形にする。
- ラベル：`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 数値実験の図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。
- モデルごとに、仮定、無次元化、何が小さい量か、結論が成り立つ範囲、データとの関係を書く。
- 第1章を収録し、第2〜8章は予定。章を足すときは `build.py` の `CHAPTERS` に番号を加え、各章の先頭の `\setcounter{chapter}{NN-1}` で章番号を設計書に合わせる。

## この冊の記号

密度は $、流束は $、拡散係数は =a/2$、空間次元は $。格子幅は $、時間刻みは $\tau$。