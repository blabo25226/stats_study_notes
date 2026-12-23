"""check_text_terminology.py のテスト。辞書は実物を使う。

実行: python -m pytest .agents/tools/test_check_text_terminology.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_text_terminology as tt  # noqa: E402

NEW, OLD = "13_確率解析/a.md", "08_数理統計学/a.md"


@pytest.fixture(scope="module")
def dic():
    return tt.Dictionary()


@pytest.fixture
def check(dic):
    def _check(text, rule=None, path=NEW):
        found = tt.check_text(text, dic, path, tuple(tt.RULES))
        return [f for f in found if rule is None or f.rule == rule]
    return _check


# ---- 検出する例 ----------------------------------------------------------------

DETECT = [
    ("T1", "この検定の検定力を求める。", "検定力", "stat.power"),
    ("T1", "停止時間 $\\tau$ をとる。", "停止時間", "prob.stopping-time"),
    ("T1", "各パラメーターを推定する。", "パラメーター", "stat.parameter"),
    ("T1", "Euler–丸山法で解く。", "Euler–丸山", "prob.euler-maruyama"),
    ("T2", "SDEに跳躍を加える。", "跳躍", "prob.jump"),
    ("T2", "予測確率の校正を調べる。", "校正", "ml.calibration"),
    ("T2", "発現の分布は双峰になる。", "双峰", "bio.bimodality"),
    ("T2", "ハザードに掛かる脆弱性を考える。", "脆弱性", "med.frailty"),
    ("T2", "緊密な上界を与える。", "緊密", "prob.tight-bound"),
    ("T2", "右側の切断（censoring）を扱う。", "切断", "med.censoring"),
    ("T2", "確率流（stochastic flow）は微分同相写像の族である。", "確率流", "prob.stochastic-flow"),
    ("T3", "分布収束を示す。次に法則収束を使う。", "法則収束", "prob.convergence-in-distribution"),
    ("T4", "測度の族は緊密である。Prokhorovの定理を使う。", "緊密", "prob.tight-measures"),
    ("T5", "SPDEを解く。", "SPDE", "abbr.spde"),
    ("T5", "FPの式を解く。", "FP", "abbr.fp-fokker-planck"),
    ("T6", "余次元（codimension）を数える。", "余次元", None),
    ("T7", "$F=-k_BT\\ln Z$ である。", "\\ln", "nota.conv.log"),
    ("T7", "$a=\\sigma\\sigma^T$ とおく。", "\\sigma^T", "nota.conv.transpose"),
    ("T7", "$dX=b\\,dt+\\sqrt{2\\varepsilon}\\,dW$ とする。", "\\sqrt{2\\varepsilon}\\,dW", "nota.conv.small-noise"),
    ("T7", "標本から $S^2$ を計算する。", "S^2", "nota.conv.variance-estimator"),
    ("T7", "$X\\sim\\mathrm{Ga}(2,4)$ とする。", "\\mathrm{Ga}", "nota.dist.gamma-rate"),
    ("T8", "マルコフ連鎖を考える。", "マルコフ", None),
]


@pytest.mark.parametrize("rule, text, form, tid", DETECT)
def test_detected(check, rule, text, form, tid):
    assert any(f.form == form and (tid is None or tid in f.ids) for f in check(text, rule)), check(text)


# ---- 検出してはならない例 --------------------------------------------------------

IGNORE = [
    # 設計書R8 §10.2 の受入基準
    ("T2", "左切断のある打ち切りデータの生存時間を扱う。"),
    ("T2", "回帰的Banach空間では有界列が弱収束する部分列をもつ。Markov過程は使わない。"),
    ("T2", "有意水準（危険率）を5%とする。"),
    ("T2", "予測可能な変動要因を挙げる。"),
    ("T2", "フレイルティモデルのハザードを書く。"),
    ("T7", "標本分散を $S^2=\\frac1n\\sum(X_i-\\bar X)^2$ とする。"),
    # 文脈で正しい語（横断レビュー §9）
    ("T2", "右切断と左打ち切りの尤度は、生存時間の観察の仕方で決まる。"),
    ("T2", "固有振動数の近くで跳躍現象が起きる。SDEは使わない。"),
    ("T2", "原稿を校正する。"),
    ("T2", "確率流 $J$ は定常状態で発散が0になる。"),
    ("T2", "対称作用素と自己共役作用素は、定義域が違う。"),
    ("T2", "傾向スコアで重みを付ける。"),
    ("T2", "信頼区間と信用区間は解釈が違う。"),
    ("T3", "揺動散逸関係から、応答の揺動散逸定理が従う。"),
    ("T3", "ホワイトノイズを加える。抵抗の熱雑音とJohnson雑音も同じ形である。"),
    ("T3", "脱出時刻 $\\tau$ の平均脱出時間を求める。"),
    ("T3", "フィルトレーション（情報増大系）を固定する。"),
    ("T3", "一致性を調べるべきである。指数と級数の冪を使う。"),
    ("T4", "細胞の状態の遷移率を求める。"),
    ("T4", "族は緊密（tight）である。Prokhorovの定理を使う。"),
    ("T5", "確率偏微分方程式（stochastic partial differential equation; SPDE）を解く。"),
    ("T5", "シリーズのPH7とPR3を見る。ODEは既習とする。"),
    ("T5", "PHの冊に従う。"),
    ("T7", "$\\int_0^T f(t)\\,dt$ と $\\int_A^T g$、$\\hat S^2$ を計算する。検定に使う。"),
    ("T7", "$dX=b\\,dt+\\sqrt{2D}\\,dW$ とする。"),
    ("T7", "ガンマ分布 $\\mathrm{Ga}(\\alpha,\\beta)$ の $\\beta$ は率である。"),
    ("T1", "道路使用の許可料を払う。"),
]


@pytest.mark.parametrize("rule, text", IGNORE)
def test_not_detected(check, rule, text):
    assert check(text, rule) == []


def test_katakana_names_are_allowed_in_old_notes(check):
    text = "ブラウン運動は拡散過程である。Brown運動とマルコフ連鎖を比べる。"
    assert check(text, "T8", NEW)
    assert check(text, "T8", OLD) == check(text, "T2", OLD) == []


def test_longest_match(check, dic):
    def words(text):
        return [w for _, _, w in tt.scan(text, dic.index)]
    assert words("可予測二次変分") == ["可予測二次変分"]
    assert words("非情報的打ち切り") == ["非情報的打ち切り"]
    assert words("フレイル") == ["フレイル"] and words("フレイルティ") == ["フレイルティ"]
    assert words("ミニパラメータセット") == []
    assert [f.form for f in check("予測可能変動とは書かない。", "T1")] == ["予測可能変動"]


# ---- 検査しない範囲 --------------------------------------------------------------

MASKED = {
    "frontmatter": "---\ntags:\n  - 検定力\n---\n本文\n",
    "コードブロック": "```python\n# 検定力\n```\n",
    "引用の中のコード": "> ```text\n> 検定力\n> ```\n",
    "閉じていないコード": "~~~\n検定力\n",
    "インラインコード": "`検定力` を使わない。",
    "インライン数式": "$\\text{検定力}=1-\\beta$ とする。",
    "ディスプレイ数式": "$$\n\\text{検定力}\n$$\n",
    "リンク先": "[[検定力の計算]] と [[検定力|検出力]] を見る。",
    "表の中のリンク": "| [[検定力\\|検出力]] | 1 |",
    "Markdownのリンク先": "[検出力](https://example.com/検定力) と ![図](検定力.png)",
    "埋め込み": "![[検定力.png]]",
    "書名と引用": "『検定力の本』は「検定力」と書く。",
    "参考文献": "## 9. 参考文献\n\n- 検定力の論文\n\n### 論文\n\n検定力\n",
    "答案": "## 答案\n\n検定力は0.8\n",
    "コメント": "<!-- 検定力 -->",
}


@pytest.mark.parametrize("name", MASKED)
def test_masked(check, name):
    assert check(MASKED[name], "T1") == []


def test_text_after_masked_section_is_checked(check):
    text = MASKED["参考文献"] + "\n## 10. 補足\n\n検定力を求める。\n"
    assert [f.line for f in check(text, "T1")] == [text.count("\n")]


def test_display_name_of_link_is_checked(check):
    found = check("[[検出力|検定力]] を見る。", "T1")
    assert [(f.line, f.col) for f in found] == [(1, 7)]


def test_position_is_kept(check):
    text = "---\ntags: [a]\n---\n\n$$\nx\n$$\n\n式 $x$ の検定力。\n"
    assert [(f.line, f.col) for f in check(text, "T1")] == [(9, 8)]


def test_tex(check):
    text = ("% 検定力\n\\chapter{A}\n\\label{検定力}\n\\begin{align}\\text{検定力}\\end{align}\n"
            "\\[ \\text{検定力} \\]\n検定力を求める。\n")
    assert [f.line for f in check(text, "T1", "a.tex")] == [6]


def test_term_ok_needs_the_id(check):
    line = "SDEの跳躍と停止時間を書く。"
    assert {f.rule for f in check(line) if f.rule in ("T1", "T2")} == {"T1", "T2"}
    left = check(f"{line} <!-- term-ok: prob.jump -->")
    assert [f.rule for f in left if f.rule in ("T0", "T1", "T2")] == ["T1"]
    assert [f.form for f in check("本文 <!-- term-ok: prob.jmp -->", "T0")] == ["prob.jmp"]


def test_same_word_with_two_meanings(check):
    text = "Sobolev空間とテスト関数で弱解を定める。\n\nBrown運動も選ぶ弱解を考える。\n"
    found = check(text, "T4")
    assert [f.form for f in found] == ["弱解"] and len(found[0].ids) == 2
    assert check(text + "\nここではweak solutionの2つの意味を区別する。\n", "T4") == []


def test_constants_refer_to_the_dictionary(dic):
    assert tt.USED_TOGETHER <= set(dic.terms)
    assert set(tt.SERIES_IDS) | tt.KNOWN_ABBREVIATIONS <= set(dic.abbreviations)


# ---- 実行 ----------------------------------------------------------------------

def test_reports_without_changing_files(tmp_path, capsys):
    note = tmp_path / "a.md"
    note.write_text("検定力を求める。\n", encoding="utf-8")
    (tmp_path / "93_scratch").mkdir()
    (tmp_path / "93_scratch" / "b.md").write_text("検定力\n", encoding="utf-8")
    before = note.read_bytes()
    assert tt.main([str(tmp_path)]) == 0
    assert "a.md:1:1 [T1 警告] stat.power 「検定力」 → 検出力" in capsys.readouterr().out
    assert tt.main(["--strict", "--summary", str(tmp_path)]) == 1
    assert "T1 1" in capsys.readouterr().out
    assert tt.main(["--strict", "--rules", "T3", str(tmp_path)]) == 0
    capsys.readouterr()
    assert tt.main(["--format", "json", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["files"] == 1 and report["counts"] == {"T1": 1}
    assert note.read_bytes() == before


def test_usage_errors(tmp_path):
    assert tt.main([str(tmp_path / "none.md")]) == 2
    assert tt.main(["--rules", "T99", str(tmp_path)]) == 2
    assert tt.main(["--changed", str(tmp_path)]) == 2
    assert tt.main(["--terms", str(tmp_path), str(tmp_path)]) == 2


def test_changed_lines_only(tmp_path, monkeypatch, capsys):
    (tmp_path / "13 解析").mkdir()
    (tmp_path / "13 解析" / "a.md").write_text("検定力\n\n検定力\n", encoding="utf-8")
    (tmp_path / "new.md").write_text("停止時間\n", encoding="utf-8")
    (tmp_path / "x.py").write_text("# 検定力\n", encoding="utf-8")
    diff = ("diff --git a/13 解析/a.md b/13 解析/a.md\n--- a/13 解析/a.md\t\n+++ b/13 解析/a.md\t\n"
            "@@ -2,0 +3 @@\n+検定力\n--- a/gone.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n")
    monkeypatch.setattr(tt, "ROOT", tmp_path)
    monkeypatch.setattr(tt, "_git", lambda root, *args: diff if args[0] == "diff" else "new.md\0x.py\0")
    assert tt.main([]) == 0
    out = capsys.readouterr().out
    assert "13 解析/a.md:3:1" in out and "13 解析/a.md:1:1" not in out
    assert "new.md:1:1" in out and "検査したファイル 2" in out
