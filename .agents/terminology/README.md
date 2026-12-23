# 用語・記号辞書

教材の用語・略語・記号の表記の唯一の基準。使い方のルールは `../rules/terminology.md`、設計理由と登録手順は
`00_学習管理/総合強化計画/設計書/設計書_R8_用語・記号の統一（YAML辞書）.md`。

## ファイル

| ファイル | 内容 |
|---|---|
| `_schema.yaml` | キー・型・値域の定義。検査スクリプトが読む |
| `mathematics.yaml` ほか分野別6ファイル（`probability` `statistics` `medical-statistics` `machine-learning` `physics` `mathematical-biology`） | 用語 |
| `abbreviations.yaml` | 略語 |
| `names.yaml` | 人名の日本語表記（個人・連名・派生語）。表記が定まらないものは「原綴のまま」 |
| `notation.yaml` | 記法の規約、衝突する記号、分布の母数 |

## 用語の項目

```yaml
- id: stat.power          # 変えない
  en: power
  ja: 検出力              # 採用表記
  context: 検定           # en と context の組で一意
  status: 確定            # 確定 / 暫定 / 候補 / 英語
  basis: [既存教材]       # 根拠の種類
  cue: [検定, 対立仮説]   # 同じ en が他にもあるとき必須。文脈の見分け方
  allow: [...]            # 冊の中で統一するなら使ってよい別名
  forbid:
    - {form: 検定力, level: 常に, why: 表記統一}
  see: [math.power]
  note: 補足
```

| 値 | 意味 |
|---|---|
| `確定` | 共通記法・既存教材・確認済みの教科書に根拠がある |
| `暫定` | そのまま使ってよい。専門書・用語集での確認が残っている |
| `候補` | 訳が割れている。初出で英語を併記する |
| `英語` | 訳さない |

`basis` の `先行ノート` は、総合強化計画でAIが書いた未査読の文書を指す。人が確かめた根拠ではないので、これだけでは `確定` にできない。

## 書くときの注意

- LaTeXを含む値に二重引用符を使わない（`\b` や `\t` が制御文字になる）。`{}` の中に書くときは単引用符で囲む。
- 値のないキーは書かない。
- 編集後に `python .agents/tools/check_terminology.py` を実行する。

環境によっては、pytestが無関係なプラグインの読み込みで失敗する。その場合は環境変数 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` を付けて実行する。
