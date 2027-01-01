---
name: study-benchmark
description: "同等タスクでトークン利用量と品質をA/B測定する。"
disable-model-invocation: true
---

# トークン効率比較
- 代表的な教材/検証タスクを選ぶ。元commit・入力・モデル・Effort・Ultracodeを揃え、A=従来、B=新Skill/検索等。外部導入は別承認。
- cache・セッション条件を記録。/usageの入出力/キャッシュ、Maxバー開始/終了（他セッションが混ざれば比較不能）、経過時間、再調査回数。
- 同じ受入基準/自動検査/第三者レビューで両方を評価。成功成果あたり消費と品質を比較。品質差があれば節約成功としない。
- .claude/templates/benchmark.yml を利用。単発測定は参考値。実測を捏造せず不明はnull。改善しなければ導入見送り。
