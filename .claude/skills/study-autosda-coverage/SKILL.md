---
name: study-autosda-coverage
description: "AutoSDA採用手法の網羅台帳・教材の対応確認（他Repoは読み取り専用）。"
disable-model-invocation: true
---

# AutoSDA手法のカバレッジ
1. blabo25226/AutoSDAの対象ブランチとcommitを記録。レジストリ、設定、モード、knowledge/docs、テスト、採用済Issue/PRを確認。記憶でリスト化しない。
2. 一手法一ID。 .claude/templates/autosda-method.yml の項目を用い、実装済・採用決定未実装・候補/不採用・不明を区別。
3. 既存教材にリンクし、仮定・理論・式/導出・前処理/評価・実装・例・検証・限界の不足のみ補う。対応状況、実装根拠を記録。
4. 採用済両区分を分母、全対応済みを分子とする。アクセス不能/未確認は別に数え、100%と断定しない。
5. AutoSDAのコードに疑義を発見してもここで修正・pushしない。一般理論/一次文献と照合し、発見事項として別記。
