"""Markdown/TeX本文の用語検査。辞書（.agents/terminology/*.yaml）と照合し、疑わしい箇所を報告する。

使い方:
    python .agents/tools/check_text_terminology.py                 # Gitで変更した行だけ（既定）
    python .agents/tools/check_text_terminology.py <ファイル・フォルダ> ...
    python .agents/tools/check_text_terminology.py --summary <フォルダ>     # 件数だけ
    python .agents/tools/check_text_terminology.py --rules T1,T2,T6 <ファイル>

報告だけを行い、ファイルは書き換えない。指摘があっても終了コードは0。
--strict を付けると、T1（常に使わない表記）があるときに1を返す。検査を始められなければ2。
正しい用法なのに報告される行には <!-- term-ok: ID --> を付ける（TeXでは % term-ok: ID）。
仕様は設計書R8 §10.2。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_terminology import DEFAULT_DIR, load_yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

RULES = {
    "T0": ("注意", "term-ok のIDの誤り"),
    "T1": ("警告", "常に使わない表記"),
    "T2": ("注意", "文脈によって誤りになる表記"),
    "T3": ("注意", "1文書の中での表記の混在"),
    "T4": ("注意", "訳が割れる語・多義語の英語併記もれ"),
    "T5": ("注意", "略語の展開もれ・衝突"),
    "T6": ("情報", "辞書にない語"),
    "T7": ("注意", "記号の規約"),
    "T8": ("注意", "原綴の人名"),
}
# T6 は語の登録作業のときだけ使う一覧で、既定では出さない。
DEFAULT_RULES = ("T0", "T1", "T2", "T3", "T4", "T5", "T7", "T8")

# フォルダを指定したときと --changed のときに読まない場所。ファイルを直接指定すれば読む。
EXCLUDED_DIRS = re.compile(r"^(\..*|9[0-4]_.*|node_modules|__pycache__|build.*)$")

# 辞書の語を含むが別の意味の複合語。この範囲は検査しない。
PROTECTED = (
    "許可料", "認可料", "跳躍現象", "跳躍点", "熱雑音", "Johnson雑音", "ショット雑音",
    "予測可能性", "校正曲線", "校正刷り",
)
# allow が言い換えではなく使い分ける語であるか、日常語を含む項目。混在（T3）を報告しない。
USED_TOGETHER = {
    "phys.fluctuation-dissipation", "phys.underdamped", "phys.current", "phys.flux",
    "prob.brownian-motion", "prob.almost-surely", "prob.modification", "med.counting-process",
    "med.estimand", "med.sample-size", "math.regularity", "math.attractor", "phys.operator",
    "stat.robust", "prob.transient",
}
# 1つの文書で2つの意味に使うと、日本語だけでは区別できない語（設計書R8 §5.3）。
SAME_WORDS = {"弱解", "弱収束", "一致性", "スコア", "状態方程式", "打ち切り", "埋め込み", "平衡", "温度",
              "エントロピー", "分岐", "量子化"}
# 学習者が既に使っているので、展開を求めない略語。
KNOWN_ABBREVIATIONS = {"ODE", "PDE", "MLE"}
# シリーズIDと同じ略語。右の語が文書にあるときだけ、略語とみなす。
SERIES_IDS = {"PH": "ハザード"}

JP = r"\u3040-\u30ff\u3400-\u9fff々"
KATA = r"\u30a1-\u30fa\u30fc"
JAPANESE = re.compile(f"[{JP}]")
TERM_OK = re.compile(r"(?:<!--|%)\s*term-ok:\s*([\w.,\- ]+?)\s*(?:-->|$)", re.M)
# 語を取り違えの例として挙げている言い方（「AはBとは別」など）。
CONTRAST = re.compile(r"^[^。\n]{0,16}?(とは別|と別の|とは異な|とは違|と混同|と区別|ではな|とは書かな|は使わな|"
                      r"と呼ばな|とは呼ばな|と訳さな)")
REFERENCES = re.compile(r"参考文献|^文献|References|Bibliography")

# ---- 人名の綴り。文献の著者としての言及と、英語の併記を見分ける。
_PARTICLE = r"(?:van der |van den |van |von |de |Da |El |Le |Van |Abi |San |[dD]['’])?"
_NAME = _PARTICLE + r"[A-ZÀ-Þ][a-zà-ž]*(?:(?:['’](?=[A-Za-z]))?[A-ZÀ-Þa-zà-ž]+)*"
LATIN_NAME = re.compile(rf"(?<![A-Za-zÀ-ž0-9_\\@.–#-]){_NAME}(?:(?:–|--?){_NAME})*(?![A-Za-zÀ-ž0-9_@–-])")
UNKNOWN_PAIR = re.compile(rf"{_PARTICLE}[A-ZÀ-Þ][A-Za-zÀ-ž'’]*[a-zà-ž]{{2}}(?:–{_PARTICLE}[A-ZÀ-Þ][A-Za-zÀ-ž'’]*[a-zà-ž]{{2}})+")
# 直後にあれば文献の引用: 年、「ら・ほか」、書名、章・頁、「の論文」など。
CITED_AFTER = re.compile(
    r"(?:(?:,| and| &|;) ?[A-ZÀ-Þ][\w'’À-ž–.-]*(?: [A-Z]\.)*){0,4}(?:\s*(?:ら|ほか|et al\.?)の?)?[,、の]?\s*[（(]?(?:1[6-9]|20)\d\d(?!\d|\s*[個回人件次歩])"
    r"|\s*(?:ら(?![しれなべ])|ほか|他[、。）]|et al\b)|\s*(?:『|“|\*[A-Z])"
    r"|,? ?(?:[A-ZÀ-Þ]\. ?)+[,、&]|,? ?(?:§|pp?\.|Ch\.|Thm|第\d+(?:\.\d+)?[章節版巻])"
    r"|\s*の?(?:教科書|原論文|論文|原著|著書|講義録|講義ノート|書誌|プレプリント|総説|文献)")
CITED_BEFORE = re.compile(r"(?:^|[^A-Za-z])(?:[A-Z]\. ?)+$|(?:[A-Za-zÀ-ž-]*[a-zà-ž]|&) $")
ENGLISH_AFTER = re.compile(r" (?:[a-zà-ž]|[A-ZÀ-Þ]-?[a-zà-ž])[A-Za-zÀ-ž-]*|['’]s\b")
CITED_LINE = re.compile(r"(?:推奨文献|参考文献|文献|書誌|出典|原典|原著論文)\**\s*[:：]")
CITATION_TAG = re.compile(r"【引用[^】\n]*】")


@dataclass
class Finding:
    path: str
    line: int
    col: int
    rule: str
    ids: list
    form: str
    message: str

    def text(self):
        ids = "・".join(self.ids)
        return (f"{self.path}:{self.line}:{self.col} [{self.rule} {RULES[self.rule][0]}] "
                f"{ids + ' ' if ids else ''}「{self.form}」 {self.message}")


# ---- 前処理 ------------------------------------------------------------------

def _blank(text, start, end):
    """範囲を空白に替える。改行は残すので、行番号と桁が変わらない。"""
    return text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]


def _mask(text, pattern, group=0):
    pos, out = 0, []
    for m in pattern.finditer(text):
        start, end = m.span(group)
        if start < pos or start == -1:
            continue
        out += [text[pos:start], re.sub(r"[^\n]", " ", text[start:end])]
        pos = end
    return "".join(out) + text[pos:]


def _mask_sections(text, headings, is_target):
    """見出しが条件に合う節を、同じか上位の次の見出しまで消す。headings は (位置, 深さ, 題)。"""
    for i, (start, level, title) in enumerate(headings):
        if is_target(title):
            end = next((s for s, lv, _ in headings[i + 1:] if lv <= level), len(text))
            text = _blank(text, start, end)
    return text


FRONTMATTER = re.compile(r"\A---\n.*?\n---[ \t]*(?:\n|\Z)", re.S)
FENCE = re.compile(r"^[ \t>]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t>]*\1[`~]*[ \t]*$|\Z)", re.S | re.M)
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
COMMENT = re.compile(r"<!--.*?-->|%%.*?%%", re.S)
DISPLAY_MATH = re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$", re.S)
INLINE_MATH = re.compile(r"(?<![\\$])\$(?![\s$])(?:\\.|[^$\\\n])*?(?<!\s)\$(?!\$)")
TEX_MATH = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)|\\begin\{((?:equation|align|gather|multline|eqnarray|"
                      r"math|displaymath|alignat|flalign)\*?)\}.*?\\end\{\1\}", re.S)
TEX_CODE = re.compile(r"\\begin\{(verbatim\*?|lstlisting|minted|tikzpicture|thebibliography)\}"
                      r".*?\\end\{\1\}|\\verb\*?(\W).*?\2", re.S)
TEX_COMMENT = re.compile(r"(?<!\\)%[^\n]*")
TEX_KEYS = re.compile(r"\\(?:label|ref|eqref|pageref|autoref|cref|Cref|cite\w*|url|input|include|"
                      r"includegraphics|bibliography|href)\*?(?:\[[^\]]*\])?\{[^{}]*\}")
EMBED = re.compile(r"!\[\[[^\]\n]*\]\]|!\[[^\]\n]*\]\([^)\n]*\)")
# かぎ括弧は残す（直後の『 で、書名の前の著者名だと分かる）。
QUOTED_ENGLISH = re.compile(r"(?<=『)[^』\n]*(?=』)|「[^」\n぀-ヿ一-鿿]*」|(?<=“)[^”\n]*(?=”)")
WIKILINK = re.compile(r"\[\[(?:[^\]|\n\\]|\\(?!\|))*(?:\\?\|)?")
LINK_TARGET = re.compile(r"\]\((?:[^()\n]|\([^()\n]*\))*\)")
URL = re.compile(r"https?://[^\s)）」>]+")
QUOTED = re.compile(r"『[^』\n]*』|「[^」\n]*」|“[^”\n]*”")
MD_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*)$", re.M)
TEX_HEADING = re.compile(r"^\\(chapter|section|subsection|subsubsection)\*?\{(.*?)\}", re.M)


def _headings(text, tex):
    if tex:
        levels = {"chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4}
        return [(m.start(), levels[m[1]], m[2]) for m in TEX_HEADING.finditer(text)]
    return [(m.start(), len(m[1]), re.sub(r"^[\d.§\s]+", "", m[2])) for m in MD_HEADING.finditer(text)]


class Document:
    """1ファイルの本文を、用途ごとに隠し分けて持つ。どの文字列も長さと改行の位置は元と同じ。

    prose: 検査する本文。数式・コード・リンク先・引用・参考文献・答案を除いたもの
    gloss: 英語の併記や略語の展開を探す本文。引用と数式は残す
    math:  数式だけ
    names: 人名を探す本文。prose に、日本語を含む「」の中を加え、文献・書誌の節を除いたもの
    """

    def __init__(self, text, path="", tex=False):
        self.path, self.tex = path, tex
        self.lines = [0] + [m.end() for m in re.finditer("\n", text)]
        self.ok = defaultdict(set)
        for m in TERM_OK.finditer(text):
            self.ok[self.where(m.start())[0]] |= {i for i in re.split(r"[,\s]+", m[1]) if i}

        if tex:
            code = _mask(_mask(text, TEX_CODE), TEX_COMMENT)
            code = _mask(code, TEX_KEYS)
        else:
            code = _mask(text, FRONTMATTER)
            for pattern in (FENCE, INLINE_CODE, COMMENT):
                code = _mask(code, pattern)
        without_math = code
        for pattern in (DISPLAY_MATH, TEX_MATH, INLINE_MATH):
            without_math = _mask(without_math, pattern)
        headings = _headings(without_math, tex)

        def is_quoted(title):  # 書き起こしと文献は検査しない
            return REFERENCES.search(title) or title.strip() == "答案"

        math = "".join(c if c == "\n" or c != w else " " for c, w in zip(code, without_math))
        self.math = _mask_sections(math, headings, is_quoted)
        links = without_math
        for pattern in (EMBED, WIKILINK, LINK_TARGET, URL):
            links = _mask(links, pattern)
        self.gloss = code
        body = _mask_sections(links, headings, is_quoted)
        self.prose = _mask(body, QUOTED)
        # 人名は、日本語を含む「」の中も見る。書名と英語の引用は見ない。
        self.names = _mask(_mask_sections(body, headings, lambda t: re.search("文献|書誌", t)), QUOTED_ENGLISH)
        # 併記と略語の単位。Markdownは1ファイル、TeXは \chapter ごと。
        starts = [s for s, lv, _ in headings if tex and lv == 1]
        self.chapters = list(zip([0, *starts], [*starts, len(text)]))

    def where(self, pos):
        lo, hi = 0, len(self.lines)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if self.lines[mid] <= pos else (lo, mid)
        return lo + 1, pos - self.lines[lo] + 1

    def context(self, start, end, sentences=2):
        """前後2文。段落・表の行・箇条書きの項目を越えない。"""
        text = self.prose
        left = text.rfind("\n", 0, start) + 1
        right = text.find("\n", end)
        right = len(text) if right == -1 else right
        for _ in range(sentences + 1):
            cut = text.rfind("。", left, start if _ == 0 else begin)
            begin = cut if cut != -1 else left
            if cut == -1:
                break
        stop = end
        for _ in range(sentences + 1):
            cut = text.find("。", stop, right)
            stop = cut + 1 if cut != -1 else right
            if cut == -1:
                break
        return text[begin:stop]


# ---- 辞書 --------------------------------------------------------------------

KATA_CHAR, LATIN_CHAR = re.compile(f"[{KATA}]"), re.compile("[A-Za-zÀ-ž]")


def _is_word(text, start, end):
    """片仮名の語は、前後が片仮名なら別の語の一部とみなす。英字の語も同じ。漢字の語には境界がない。"""
    for kind in (KATA_CHAR, LATIN_CHAR):
        if start and kind.match(text[start]) and kind.match(text[start - 1]):
            return False
        if end < len(text) and kind.match(text[end - 1]) and kind.match(text[end]):
            return False
    # 助動詞の「べき」（調べるべき、書くべき）を冪と数えない。
    return not (text.startswith("べき", start) and start and text[start - 1] in "うくぐすつぬぶむる")


def scan(text, index):
    """左から、長い語を優先して照合する。index は {先頭2文字: 長い順の語}。(開始, 終了, 語) を返す。"""
    pos = 0
    while pos < len(text) - 1:
        for form in index.get(text[pos:pos + 2], ()):
            if text.startswith(form, pos) and _is_word(text, pos, pos + len(form)):
                yield pos, pos + len(form), form
                pos += len(form)
                break
        else:
            pos += 1


def make_index(forms):
    index = defaultdict(list)
    for form in sorted(forms, key=lambda f: (-len(f), f)):
        index[form[:2]].append(form)
    return dict(index)


class Names:
    """人名表（names.yaml）。原綴で書かれた人名のうち、日本語で書くものを見つける。"""

    def __init__(self, items=()):
        self.items = {}
        for item in items:
            for form in [item["en"], *item.get("aliases", [])]:
                self.items[form] = item
        # 「Euler–丸山」のような、原綴と日本語が混じった綴りと、「Monte Carlo」のような2語の綴り。
        self.mixed = [f for f in self.items if JAPANESE.search(f)
                      or (re.search(r"\S [A-ZÀ-Þ]", f) and not LATIN_NAME.fullmatch(f))]
        self.readings = {}
        for item in items:
            if item["status"] != "原綴のまま":
                self.readings.setdefault(item["ja"], item["en"])

    def get(self, form):
        """綴りから項目を引く。連名は、半角ハイフン、TeXの --、個人の綴りのゆれ（Khintchineなど）も許す。"""
        if form in self.items:
            return self.items[form]
        for pair in (form, form.replace("--", "–"), form.replace("-", "–")):
            parts = [self.items[p]["en"] if p in self.items else p for p in pair.split("–")]
            if "–".join(parts) in self.items:
                return self.items["–".join(parts)]
        return None

    def _candidates(self, text):
        for m in LATIN_NAME.finditer(text):
            start, form = m.start(), m[0]
            while form not in self.items and self.get(form) is None:
                particle = re.match(r"(?:van der|van den|van|von|de|Da|El|Le|Van|Abi|San) ", form)
                if not particle:
                    break
                start, form = start + particle.end(), form[particle.end():]
            yield start, start + len(form), form
        for form in self.mixed:
            for m in re.finditer(re.escape(form), text):
                yield m.start(), m.end(), form

    def _is_citation(self, text, start, end, item):
        line = text.rfind("\n", 0, start) + 1
        before, after = text[max(line, start - 60):start], text[end:end + 80].split("\n")[0]
        if CITED_AFTER.match(after) or CITED_BEFORE.search(before) or ENGLISH_AFTER.match(after):
            return True
        # 伊藤積分（Itô）のような、日本語表記の直後の併記。
        gloss = re.search(r"([^（(\s]+) ?[（(]$", before)
        if gloss and re.match("[）);；,、]", after) and any(
                r in gloss[1] for r in [item["ja"], *item.get("allow", [])]):
            return True
        used = re.match(f" ?[{JP}]", after)
        if CITED_LINE.search(text[line:start]) and not re.match(f" ?[の{KATA}\u4e00-\u9fff]", after):
            return True
        stop = text.find("\n", end)
        tags = CITATION_TAG.finditer(text, line, len(text) if stop == -1 else stop)
        return not used and any(t.start() < start < t.end() for t in tags)

    def find(self, text):
        """(開始, 終了, 綴り, 項目) を位置の順に返す。項目が None なら、表にない連名。重なる綴りは長い方だけを見る。"""
        found, last = [], 0
        for start, end, form in sorted(self._candidates(text), key=lambda c: (c[0], -c[1])):
            if start < last:
                continue
            last = end
            item = self.get(form)
            follows = re.match(f" ?[{JP}]", text[end:end + 2])
            if item is None:
                pair = form.replace("--", "–")
                known = any(p in self.items for p in pair.split("–"))
                if known and UNKNOWN_PAIR.fullmatch(pair) and follows and not self._is_citation(text, start, end, {"ja": form}):
                    found.append((start, end, form, None))
                continue
            if item["status"] == "原綴のまま" or (item.get("needs_ja") and not follows):
                continue
            if not self._is_citation(text, start, end, item):
                found.append((start, end, form, item))
        return sorted(found, key=lambda f: f[:2])


class Dictionary:
    def __init__(self, directory=DEFAULT_DIR):
        self.terms, self.abbreviations = {}, defaultdict(list)
        names = []
        for path in sorted(Path(directory).glob("*.yaml")):
            if path.name == "_schema.yaml":
                continue
            data = load_yaml(path)
            if data["kind"] == "terms":
                self.terms.update({t["id"]: t for t in data["entries"]})
            elif data["kind"] == "abbreviations":
                for item in data["entries"]:
                    self.abbreviations[item["abbr"]].append(item)
            elif data["kind"] == "names":
                names += [item for section in ("persons", "compounds", "derived") for item in data[section]]
        self.names = Names(names)
        self._cues = {tid: self._both_spellings(term["cue"]) for tid, term in self.terms.items() if term.get("cue")}
        self.accepted, self.forbidden = defaultdict(list), defaultdict(list)
        for tid, term in self.terms.items():
            for form in dict.fromkeys(self.forms(term)):
                self.accepted[form].append(tid)
            for item in term.get("forbid", []):
                self.forbidden[item["form"]].append((tid, item))
        forms = {f for f in [*self.accepted, *self.forbidden, *PROTECTED] if len(f) > 1 and "$" not in f}
        self.index = make_index(forms)  # 1文字の語（核、体、場など）は検査しない
        self.english = {t["en"].casefold() for t in self.terms.values()}
        self.english |= {a["en"].casefold() for items in self.abbreviations.values() for a in items}

    @staticmethod
    def forms(term):
        return [term["ja"], *term.get("allow", [])]

    def hints(self, term, why):
        """誤りと判断する手がかり。混同・誤訳では、採用表記が近くにあるのは普通の対比なので数えない。"""
        own = self.forms(term) if why == "表記統一" else []
        return [*self.cues(term), *own, term["en"]]

    def cues(self, term):
        """手がかり。人名は、原綴で書かれた本文でも見つかるように両方の綴りを使う。"""
        return self._cues.get(term["id"], [])

    def _both_spellings(self, cues):
        """手がかりに含まれる人名（一番長いもの）を原綴に替えた形を加える。"""
        both = list(cues)
        for cue in cues:
            inside = [ja for ja in self.names.readings if ja in cue]
            if inside:
                name = max(inside, key=len)
                both.append(cue.replace(name, self.names.readings[name]))
        return both


# ---- 検査 --------------------------------------------------------------------

def _near(hints, context, form):
    """文脈の中にある手がかり。検査中の語そのものと、1文字の手がかりは数えない。"""
    rest = context.replace(form, " " * len(form))
    low = rest.casefold()
    return [h for h in dict.fromkeys(hints) if len(h) > 1 and h != form and h.casefold() in low]


def _adjacent(term, prose, start, end):
    """語の直前・直後にある手がかり（緊密な上界、効果の測度、切断（censoring））。

    右切断・左打ち切りのような正しい語があるので、1文字の手がかりは使わない。
    """
    before, after = prose[max(0, start - 24):start], prose[end:end + 40]
    found = [c for c in term.get("cue", []) if len(c) > 1
             and (before.endswith((c, c + "の")) or re.match(f"(?:な|的な)?{re.escape(c)}", after))]
    gloss = re.match(r"（([^）]*)）", after)
    if gloss and term["en"].casefold() in gloss[1].casefold():
        found.append(term["en"])
    return found


def check_forms(doc, dic):
    """T1・T2・T3・T4。"""
    findings, uses = [], defaultdict(list)

    def add(rule, pos, ids, form, message):
        findings.append(Finding(doc.path, *doc.where(pos), rule, ids, form, message))

    for start, end, form in scan(doc.prose, dic.index):
        if form in dic.accepted:
            uses[form].append(start)
        hits = []
        for tid, item in dic.forbidden.get(form, []):
            term = dic.terms[tid]
            if any(dic.names.get(m[0]) for m in LATIN_NAME.finditer(form)) or form in dic.names.mixed:
                continue  # 原綴の人名は、引用と英語の併記を見分ける T8 が扱う
            if item["level"] == "常に":
                add("T1", start, [tid], form, f"→ {term['ja']}（{item['why']}）")
                continue
            if form in dic.accepted:
                clues = _adjacent(term, doc.prose, start, end)  # 別の意味では正しい語
            elif CONTRAST.match(doc.prose[end:end + 24]):
                clues = []
            else:
                clues = _near(dic.hints(term, item["why"]), doc.context(start, end), form)
            if clues:
                hits.append((tid, term, item, clues))
        if hits:
            choice = " / ".join(f"{t['ja']}（{i['why']}）" for _, t, i, _ in hits)
            clues = ", ".join(dict.fromkeys(c for h in hits for c in h[3][:3]))
            ask = "どれか1つを選ぶ" if len(hits) > 1 else "意味を確かめる"
            add("T2", start, [h[0] for h in hits], form, f"→ {choice}？ {ask}。手がかり: {clues}")

    for tid, term in dic.terms.items():
        found = {f: uses[f] for f in dic.forms(term) if f in uses}
        if tid not in USED_TOGETHER:
            _check_mixed(doc, dic, tid, term, found, add)
        if term["status"] == "候補":
            _check_gloss(doc, dic, tid, term, found, add)
    _check_same_word(doc, dic, uses, add)
    return findings


def _check_mixed(doc, dic, tid, term, found, add):
    """T3。別の項目の語、英字だけの別名、期待値を表す「平均…」、括弧の中の言い換え1回は除く。

    手がかりのある項目では、手がかりが近くにある出現だけを数える（連立の整合性などを除く）。
    """
    own = {}
    for form, positions in found.items():
        if term.get("cue"):
            positions = [p for p in positions if _near(dic.cues(term), doc.context(p, p + len(form)), form)]
        if len(dic.accepted[form]) > 1 or not JAPANESE.search(form) or form.startswith("平均"):
            continue
        in_brackets = [p for p in positions if re.search(r"[（(][^（）()\n]{0,20}$", doc.prose[max(0, p - 21):p])]
        if len(positions) > len(in_brackets) or len(positions) > 1:
            own[form] = positions
    own = {f: p for f, p in own.items() if not any(f != g and f in g for g in own)}
    if len(own) > 1:
        counts = "、".join(f"{f} {len(p)}" for f, p in own.items())
        rare = min((f for f in own if f != term["ja"]), key=lambda f: (len(own[f]), f))
        add("T3", own[rare][0], [tid], rare, f"表記が混在（{counts}）。採用は {term['ja']}")


def _check_gloss(doc, dic, tid, term, found, add):
    """T4。候補の語の、章の初出での英語併記。"""
    for begin, stop in doc.chapters:
        first = None
        for form, positions in found.items():
            for pos in positions:
                if not begin <= pos < stop or (first and first[0] <= pos):
                    continue
                if len(dic.accepted[form]) > 1:
                    continue  # 別の項目では確立した語（遷移など）
                if term.get("cue") and not _near(dic.cues(term), doc.context(pos, pos + len(form)), form):
                    continue
                first = (pos, form)
        if first and term["en"].casefold() not in doc.gloss[begin:first[0] + 80].casefold():
            add("T4", first[0], [tid], first[1], f"訳が割れている語。初出で（{term['en']}）を併記する")


def _check_same_word(doc, dic, uses, add):
    """T4。日本語が同じで概念が違う語（弱解、一致性など）が、1文書で2つの意味に使われている場合。"""
    for form, positions in uses.items():
        owners = [dic.terms[t] for t in dic.accepted[form] if dic.terms[t]["ja"] == form]
        if len(owners) < 2 or form not in SAME_WORDS:
            continue
        seen = {}
        for pos in positions:
            context = doc.context(pos, pos + len(form), 0)
            matched = [t for t in owners if _near(dic.cues(t), context, form)]
            if len(matched) == 1:
                seen.setdefault(matched[0]["id"], pos)
        low = doc.gloss.casefold()
        if len(seen) > 1 and not any(dic.terms[t]["en"].casefold() in low for t in seen):
            english = "、".join(dic.terms[t]["context"] for t in seen)
            add("T4", max(seen.values()), sorted(seen), form, f"2つの意味で使われている（{english}）。英語を併記して区別する")


def check_abbreviations(doc, dic):
    """T5。章の初出での展開と、意味が複数ある略語。"""
    findings = []
    for abbr, items in dic.abbreviations.items():
        if not re.search("[A-Z].*[A-Z]", abbr) or abbr in KNOWN_ABBREVIATIONS or abbr not in doc.prose:
            continue  # a.s. なども除く
        if abbr in SERIES_IDS and SERIES_IDS[abbr] not in doc.prose:
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9_\-–/]){re.escape(abbr)}(?![A-Za-z0-9_\-–/])")
        for begin, stop in doc.chapters:
            m = pattern.search(doc.prose, begin, stop)
            if not m:
                continue
            seen = doc.gloss[begin:m.end() + 80].casefold()
            names = [[n for n in (a["en"], a["ja"]) if n != abbr] for a in items]
            expanded = [a for a, ns in zip(items, names) if any(n.casefold() in seen for n in ns)]
            if len(expanded) == 1 or (expanded and len(items) == 1):
                continue
            meanings = " / ".join(a["ja"] if a["ja"] != abbr else a["en"] for a in items)
            what = "意味が複数ある略語。どれかを書く" if len(items) > 1 else "初出で展開する"
            findings.append(Finding(doc.path, *doc.where(m.start()), "T5", [a["id"] for a in items],
                                    abbr, f"{what}: {meanings}"))
    return findings


def check_unregistered(doc, dic):
    """T6。日本語（英語）の形で、英語が辞書にないもの。4文字以上の片仮名語。"""
    findings = []
    known = "\n".join(dic.accepted) + "\n" + "\n".join(dic.forbidden)
    for m in re.finditer(rf"([{JP}A-Za-zÀ-ž–]*[{JP}])（([A-Za-zÀ-ž][A-Za-zÀ-ž0-9 –'’\-]{{2,60}})[）;；]", doc.prose):
        if m[2].casefold() not in dic.english and m[2] not in dic.abbreviations:
            findings.append(Finding(doc.path, *doc.where(m.start()), "T6", [], m[1][-16:], f"英語: {m[2]}"))
    counts = Counter(m[0] for m in re.finditer(f"[{KATA}]{{4,}}", doc.prose))
    for word, n in counts.items():
        if word not in known and n > 1:
            pos = re.search(f"(?<![{KATA}]){word}(?![{KATA}])", doc.prose).start()
            findings.append(Finding(doc.path, *doc.where(pos), "T6", [], word, f"片仮名語 {n}回"))
    return findings


UPPER_T = re.compile(r"(?:(?<![_^A-Za-z\\])[A-Z]|\\(?:sigma|Sigma|beta|theta|Phi|nu)|"
                     r"\\(?:mathbf|boldsymbol|bm)\s*(?:\{[^{}]+\}|\\?\w+))\s*\^(?:T(?![\w,])|\{T\})")


def check_notation(doc, in_medical):
    """T7。数式の中の記号。1文書1種類につき1件にまとめる。"""
    math, raw = doc.math, doc.gloss
    rules = [
        (re.compile(r"\\ln(?![A-Za-z])"), "nota.conv.log", r"自然対数は \log", True),
        (UPPER_T, "nota.conv.transpose", r"転置なら \top（積分の上端・冪なら問題ない）", True),
        (re.compile(r"\\sqrt\s*\{\s*2\s*\\(?:var)?epsilon[^{}]*\}[^$\n]{0,30}?d\s*W"), "nota.conv.small-noise",
         r"小ノイズは \sqrt\varepsilon\,\sigma\,dW。2倍つきなら文字を D にする", True),
        (re.compile(r"\\mathbb\s*\{?[EP]\}?(?![A-Za-z])"), "nota.conv.probability-operators",
         "確率と期待値は $P$、$E$", not in_medical),
        (re.compile(r"d\s*B_t"), "nota.sym.w", "標準ブラウン運動は $W$", not re.search(r"d\s*W", math)),
        (re.compile(r"(?<!hat )(?<!hat\{)(?<!tilde )(?<!tilde\{)(?<![A-Za-z\\])S\^\{?2\}?"), "nota.conv.variance-estimator", "標本分散の除数を書く",
         re.search("標本|検定|推定", raw) and not re.search(r"除数|不偏|n\s*-\s*1|\\frac\{?1\}?\{?n", raw)),
        (re.compile(r"\\(?:mathrm|operatorname)\{(?:Ga|Gamma)\}"), "nota.dist.gamma-rate",
         "ガンマ分布の第2母数が率か尺度かを書く", not re.search("尺度|率(?!論)", re.sub("確率|効率|比率", "", raw))),
    ]
    findings = []
    for pattern, nid, message, active in rules:
        found = list(pattern.finditer(math)) if active else []
        if found:
            findings.append(Finding(doc.path, *doc.where(found[0].start()), "T7", [nid],
                                    found[0][0].strip(), f"{message}（{len(found)}か所）"))
    return findings


def check_names(doc, dic):
    """T8。日本語で書く人名の原綴。綴りごとに1件にまとめる。"""
    found = defaultdict(list)
    for start, _, form, item in dic.names.find(doc.names):
        found[form].append((start, item))
    findings = []
    for form, hits in found.items():
        start, item = hits[0]
        message = f"→ {item['ja']}" if item else "人名表（names.yaml）にない連名。登録するか、文献の引用か確かめる"
        findings.append(Finding(doc.path, *doc.where(start), "T8", [item["id"]] if item else [], form,
                                f"{message}（{len(hits)}か所）"))
    return findings


def check_text(text, dic, path="", rules=DEFAULT_RULES):
    """1ファイル分の本文を検査し、Finding のリストを位置の順に返す。"""
    parts = Path(path).parts
    doc = Document(text, path, tex=path.endswith(".tex"))
    findings = check_forms(doc, dic)
    if "T5" in rules:
        findings += check_abbreviations(doc, dic)
    if "T6" in rules:
        findings += check_unregistered(doc, dic)
    if "T7" in rules:
        findings += check_notation(doc, any(p.startswith("10_") for p in parts))
    if "T8" in rules:
        findings += check_names(doc, dic)
    findings = [f for f in findings if f.rule in rules and not set(f.ids) & doc.ok.get(f.line, set())]
    if "T0" in rules:
        known = {n["id"] for n in dic.names.items.values()} | set(dic.terms) | {a["id"] for items in dic.abbreviations.values() for a in items}
        for line, ids in doc.ok.items():
            for bad in sorted(i for i in ids if i not in known and not i.startswith("nota.")):
                findings.append(Finding(path, line, 1, "T0", [], bad, "term-ok のIDが辞書にない"))
    return sorted(findings, key=lambda f: (f.line, f.col, f.rule))


# ---- 入出力 ------------------------------------------------------------------

def _git(root, *args):
    result = subprocess.run(["git", "--no-optional-locks", "-c", "core.quotepath=false", *args], cwd=root,
                            capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "gitを実行できない")
    return result.stdout


def _is_target(relative):
    return relative.suffix in (".md", ".tex") and not any(EXCLUDED_DIRS.match(p) for p in relative.parts[:-1])


def changed_lines(root):
    """HEADから追加・変更された行。{相対パス: 行番号の集合、新規ファイルは None}"""
    changed, current = {}, None
    for line in _git(root, "diff", "--no-color", "--no-ext-diff", "-U0", "HEAD").splitlines():
        if line.startswith("+++ "):
            name = line[4:].rstrip("\t")
            current = Path(name[2:]) if name.startswith("b/") else None
        elif line.startswith("@@") and current:
            start, count = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line).groups()
            changed.setdefault(current, set()).update(range(int(start), int(start) + int(count or 1)))
    for name in _git(root, "ls-files", "--others", "--exclude-standard", "-z").split("\0"):
        if name:
            changed[Path(name)] = None
    return {p: lines for p, lines in changed.items() if _is_target(p) and (root / p).is_file()}


def collect(paths):
    files = {}
    for path in paths:
        if path.is_file():
            files[path] = None
        elif path.is_dir():
            files.update({p: None for p in sorted(path.rglob("*")) if p.is_file() and _is_target(p.relative_to(path))})
        else:
            raise FileNotFoundError(f"見つからない: {path}")
    return files


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="本文の用語検査（報告だけで、書き換えない）")
    parser.add_argument("paths", nargs="*", type=Path, help="ファイルかフォルダ。省略するとGitの変更行")
    parser.add_argument("--changed", action="store_true", help="Gitで変更した行だけを検査する（既定）")
    parser.add_argument("--rules", help="検査する番号。例: T1,T2,T6")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    parser.add_argument("--summary", action="store_true", help="ファイルごとの件数だけを出す")
    parser.add_argument("--strict", action="store_true", help="T1があれば終了コード1を返す")
    parser.add_argument("--terms", type=Path, default=DEFAULT_DIR, help="辞書のフォルダ")
    args = parser.parse_args(argv)

    rules = tuple(r.strip().upper() for r in args.rules.split(",")) if args.rules else DEFAULT_RULES
    if unknown := set(rules) - set(RULES):
        print(f"知らない検査番号: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    if args.changed and args.paths:
        print("--changed とファイルの指定は同時に使えない", file=sys.stderr)
        return 2
    try:
        dic = Dictionary(args.terms)
        if not dic.terms:
            raise FileNotFoundError(f"用語辞書がない: {args.terms}")
        files = collect(args.paths) if args.paths else \
            {ROOT / p: lines for p, lines in changed_lines(ROOT).items()}
    except (OSError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"検査を始められない: {exc}", file=sys.stderr)
        return 2

    findings = []
    for path, lines in files.items():
        full = path.resolve()
        name = full.relative_to(ROOT).as_posix() if full.is_relative_to(ROOT) else path.as_posix()
        found = check_text(path.read_text(encoding="utf-8-sig", errors="replace"), dic, name, rules)
        findings += [f for f in found if lines is None or f.line in lines]

    counts = Counter(f.rule for f in findings)
    if args.format == "json":
        print(json.dumps({"files": len(files), "counts": dict(sorted(counts.items())),
                          "findings": [asdict(f) for f in findings]}, ensure_ascii=False, indent=2))
    else:
        if args.summary:
            by_file = defaultdict(Counter)
            for f in findings:
                by_file[f.path][f.rule] += 1
            for name, c in by_file.items():
                print(f"{name}: " + "、".join(f"{r} {n}" for r, n in sorted(c.items())))
        else:
            for f in findings:
                print(f.text())
        total = "、".join(f"{r}（{RULES[r][1]}） {n}" for r, n in sorted(counts.items())) or "指摘なし"
        print(f"検査したファイル {len(files)}。{total}")
    return 1 if args.strict and counts["T1"] else 0


if __name__ == "__main__":
    sys.exit(main())
