# 全体カリキュラム統合設計 §4.4 の読む順番が、依存表に反しないことを確かめる。
# 「*」は主張だけを読む章(必須の前提を待たない)。土台の章(BASE)は §4.4 の表で省いたので数えない。
# 「引用」が後ろにあるのは、主張だけを先に受け取る箇所で、違反ではない(一覧だけ出す)。
# 「必須」が後ろにあるか、表にない必須の前提があれば、終了コードを1にする。
import os, sys
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from integ_dependency_table import load

BASE = {'PR3-1', 'PR3-2', 'PR3-3', 'PR3-13', 'M1-10', 'M3-6'}
is_base = lambda x: x in BASE or x.startswith(('PR1-', 'PR2-', 'M7-'))
READ = {
    '生存時間解析から': ('SV1-2 SV1-3 SV1-8 | PR3-6 SV2-1 SV2-2 | PR3-8 PR3-11 PR3-12 PR3-9 PR4-1 PR4-2 PR4-3 PR4-5 PR4-6* PR4-7 PR4-8 | PR5-5* PR5-6 | '
        'PR5-4 PR6-1 PR6-4 PR6-5 PR6-6 PR6-10 PR6-15 PR6-8 | SV4-0 SV4-2 SV3-5 SV4-6 SV4-4 SV4-5 | SV3-1 PR6-16 SV4-3 SV4-9 | '
        'PR9-7 MS1-1 MS1-3 SV3-7 SV3-8 SV4-8'),
    '確率微分方程式から': ('PR3-6 PR3-8 PR3-11 PR3-12 PR3-9 PR4-1 PR4-2 PR4-3 PR4-5 PR4-6 PR4-7 PR4-8 PR4-9 PR6-1 PR6-3 PR5-4 '
        'PR6-4 PR6-5 PR6-6 PR6-10 PR6-15 PR5-5* PR5-6 PR6-8 | PR6-16 | SV4-2 SV4-4 SV4-5 SV3-5 SV4-6 | SV1-2 SV1-3 SV2-1 SV2-2 SV1-8 SV3-1 | '
        'PR4-4 PR5-1 PR9-1 PR9-7 PR9-8 SV4-8 SV4-9'),
}
bad = 0
for name, text in READ.items():
    items = [x for x in text.split() if x != '|']
    claim = {x[:-1] for x in items if x.endswith('*')}
    pos = {x.rstrip('*'): i for i, x in enumerate(items)}
    assert len(pos) == len(items), '同じ章が2回ある'
    print(name, len(pos), '章')
    for a, c, k, what in load():
        if c not in pos or is_base(a):
            continue
        if a in pos and pos[a] > pos[c]:
            if k == '必須' and c not in claim:
                bad += 1; print('  違反: 前提が後ろにある', a, '->', c)
            elif k in ('必須', '引用'):
                print('  主張だけ先に使う', a, '->', c, what)
        elif a not in pos and k == '必須' and c not in claim:
            bad += 1; print('  違反: 必須の前提が表にない', a, '->', c)
print('違反', bad)
sys.exit(1 if bad else 0)
