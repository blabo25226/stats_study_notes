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
    ("T1", "山田–渡辺の定理を使う。", "山田–渡辺", "prob.yamada-watanabe"),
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
    ("T8", "Markov連鎖を考える。", "Markov", "name.markov"),
    ("T8", "Itô 積分を定める。", "Itô", "name.ito"),
    ("T8", "Gauss–Markovの定理を使う。", "Gauss–Markov", "name.gauss-markov"),
    ("T8", "Gauss-Markovの定理を使う。", "Gauss-Markov", "name.gauss-markov"),
    ("T8", "Lévy–Khintchineの公式を示す。", "Lévy–Khintchine", "name.levy-khinchin"),
    ("T8", "Euler–丸山法で解く。", "Euler–丸山", "name.euler-maruyama"),
    ("T8", "条件はLipschitz、Hölderの順に弱い。", "Lipschitz", "name.lipschitz"),
    ("T8", "van der Pol振動子を扱う。", "van der Pol", "name.van-der-pol"),
    ("T8", "von Neumannの安定性解析を行う。", "von Neumann", "name.von-neumann"),
    ("T8", "Monte Carlo法で確かめる。", "Monte Carlo", "name.monte-carlo"),
    ("T8", "Jacobian行列の固有値を求める。", "Jacobian行列", "name.jacobian-matrix"),
    ("T8", "Gamma分布の平均を求める。", "Gamma", "name.gamma"),
    ("T8", "「Markov性」が必要になる。", "Markov", "name.markov"),
    ("T8", "[[マルコフ過程|Markov過程]] を見る。", "Markov", "name.markov"),
    ("T8", "1990年代からのCox回帰を使う。", "Cox", "name.cox"),
    ("T8", "Euler–Markovの方法を使う。", "Euler–Markov", None),
    ("T8", "de la Vallée-Poussinの判定条件を使う。", "de la Vallée-Poussin", "name.de-la-vallee-poussin"),
    ("T8", "Studentize（標準誤差で割る操作）を行う。", "Studentize", "name.studentize"),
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
    # 人名: 文献の引用、英語の併記、コードや数式、読みが定着していない研究者
    ("T8", "部分尤度は Cox 1975 と Cox（1972）で導入された。"),
    ("T8", "Skorokhod (1961) と Kunita, 1990 を見る。"),
    ("T8", "Feynman and Kac 1951、Andersen & Gill (1982) に従う。"),
    ("T8", "Tsiatis ら、Cox ほか、Kunita et al. の結果である。"),
    ("T8", "Coxの原論文と Cox『生存時間解析』を参照する。"),
    ("T8", "Freidlin–Wentzell 第4章の証明に従う。"),
    ("T8", "D. R. Cox, J. Doob, P. Lévy が扱った。"),
    ("T8", "存在と一意性が従う【引用：Khasminskii】。"),
    ("T8", "- **推奨文献**：Feller、Doob、Karlin–Taylor。"),
    ("T8", "フォッカープランク方程式（Fokker–Planck equation）を解く。"),
    ("T8", "マルコフ連鎖モンテカルロ法（Markov chain Monte Carlo; MCMC）を使う。"),
    ("T8", "伊藤（Itô）の公式を使う。"),
    ("T8", "ブラウン運動は geometric Brownian motion と Brown's motion に分ける。"),
    ("T8", "`Cox` クラスと $\\text{Cox}$、$\\mathrm{Gamma}(2)$ を使う。"),
    ("T8", "[[SDE・Fokker–Planck方程式]] と https://example.com/Markov を見る。"),
    ("T8", "[式](notes/Markov.md) と ![図](Gauss.png) を見る。"),
    ("T8", "『Markov過程』と “Markov” と「Markov chain」を引く。"),
    ("T8", "Krylov–Röckner の定理と Dalang の条件を使う。"),
    ("T8", "MarkdownとPythonとObsidianとAutoSDAとNumPyを使う。"),
    ("T8", "関数名は Gamma, Beta。"),
    ("T8", "Bicoid–Hunchbackの制御を扱う。"),
    ("T8", "## 9. 参考文献\n\n- Markovの本\n"),
    ("T8", "## 書誌の確認\n\n- Markovの本\n"),
    ("T8", "| [[a\\|マルコフ]] | ガウス・マルコフの定理 |"),
]


@pytest.mark.parametrize("rule, text", IGNORE)
def test_not_detected(check, rule, text):
    assert check(text, rule) == []


def test_names_are_written_in_japanese_everywhere(check):
    """新教材と既存ノートで、人名の規則は同じ。"""
    text = "ブラウン運動は拡散過程である。Brown運動とマルコフ連鎖を比べる。"
    for path in (NEW, OLD):
        assert [f.form for f in check(text, "T8", path)] == ["Brown"]
        assert check(text, "T1", path) == check(text, "T2", path) == []


def test_name_can_be_kept_with_term_ok(check):
    assert check("Markov連鎖を考える。 <!-- term-ok: name.markov -->", "T8") == []
    assert check("Markov連鎖を考える。 <!-- term-ok: name.markov -->", "T0") == []


def test_names_are_grouped_by_spelling(check):
    found = check("Cox回帰とCoxモデルを、Kaplan–Meier推定量と比べる。", "T8")
    assert [(f.form, f.message) for f in found] == [
        ("Cox", "→ コックス（2か所）"), ("Kaplan–Meier", "→ カプラン・マイヤー（1か所）")]


def test_cue_works_with_both_spellings(check):
    """手がかりの人名は、原綴でも日本語でも働く。"""
    for name in ("Prokhorov", "プロホロフ"):
        assert check(f"測度の族は緊密である。{name}の定理を使う。", "T4")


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


def test_tex_compound_names(check):
    """TeXの連名は -- でつなぐ。"""
    found = check("Mann--Whitney検定とEuler--Markovの方法を使う。\n", "T8", "10_医療統計学/a.tex")
    assert [(f.form, f.ids) for f in found] == [("Mann--Whitney", ["name.mann-whitney"]), ("Euler--Markov", [])]
