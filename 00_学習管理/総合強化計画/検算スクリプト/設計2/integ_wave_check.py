# 全体カリキュラム統合設計の集計と検査。乱数は使わない。
#  - 章ごとの頁(設計書の章見出し)と波の割り当てから、分野別・波別の章数・頁・演習を足す
#  - 全章がちょうど1回割り当てられること、前提が後の波に来ないこと、循環がないことを調べる
#  - 保留章、第1の到達点、数値実験(SIM)の波ごとの件数を数える
# 記号: PR7a=PR7-I、PR7b=PR7-II(0は序、1は欠番)、PR8AP=PR8の付録、M7EX=M7の問題集
# 引数を1つ付けると、波・冊ごとの内訳も表示する。違反があれば非0で終了する。
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def u(total, n):                      # 章別の頁が設計書にない冊は均等割り
    return [total / n] * n

# 冊: (先頭の章番号, 章ごとの頁, §2の想定頁, 演習数)
B = {
 'M1': (1, u(132,10), 132, 111), 'M2': (1, u(45,6), 45, 63), 'M3': (1, u(140,10), 140, 108),
 'M4': (1, u(65,6), 65, 58), 'M5': (1, u(145,12), 145, 124), 'M6': (1, u(165,13), 165, 133),
 'M7': (0, [10,24,22,24,20,22,24,24,26,24, 28,22,26,28,26, 24,32,26,16,22,22,20,18, 20,30,20,28,22,30], 680, 501),
 'M7EX': (1, [180], 180, 0),
 'PR1': (0, [6,12,16,16,12,20,16,16,16,18,16,10], 175, 146),
 'PR2': (1, [14,18,24,14,20,20,18,22,14,14,14,12], 205, 165),
 'PR3': (1, [16,18,20,18,22,22,22,20,22,16,20,28,20,14], 278, 230),
 'PR4': (1, [12,27,25,28,16,28,24,10,26,34,24], 266, 108),
 'PR5': (1, [26,26,24,32,28,26,18,32,28,16,21,28], 316, 116),
 'PR6': (1, [22,24,20,22,22,22,18,26,22,26,18,24,24,14,28], 340, 146),
 'PR7a': (1, [18,30,32,32,20,30,25,25,30,25,7], 274, 0),
 'PR7b': (0, [10,0,30,16,14,20,34,18,34,31,33,22,24,18,12,10,6], 332, 0),
 'PR8': (0, [8,14,20,26,38,14,30,28,26,28,22,18,32,28], 332, 163), 'PR8AP': (1, [8], 8, 0),
 'PR9': (0, [8,20,22,26,24,22,28,30,20,26,24,24,24,16], 310, 112),
 'PH1': (1, [18,16,16,18,16,10,18,20,18,20,18,16], 215, 154),
 'PH2': (1, [14,14,20,14,12,16,14,14,14,12,14,18,12,12,18], 230, 164),
 'PH3': (1, u(120,9), 120, 90), 'PH4': (1, [12,16,12,16,10,16,14,14,16,16,18,20,16,12,12,14,14,16], 290, 234),
 'PH5': (1, u(215,12), 215, 156), 'PH6': (1, u(205,12), 205, 156), 'PH7': (1, u(195,12), 195, 156),
 'PH8': (1, [10,18,18,16,20,18,18,16,18,16,12,12,14,16,14,16], 300, 208),
 'PH9': (1, [14,14,14,16,14,12,14,18,14,18,14,16,10,12], 230, 182),
 'PH10': (1, [12,10,14,14,6,12,14,12,12,14,8,10], 160, 60),
 'PH11': (1, [14,16,14,16,18,14,16,14,18,18,12], 200, 143), 'PH12': (1, u(185,12), 185, 156),
 'MB1': (1, [14,18,24,26,22,26,24,18,18,20], 220, 110), 'MB2': (1, [16,26,22,28,28,24,16,30,24,26], 250, 110),
 'MB3': (1, [20,24,26,30,26,22,24,28], 210, 88), 'MB4': (1, [20,26,26,22,22,20,18,26], 190, 88),
 'MB5': (1, [20,22,24,22,22,24,24,22], 190, 88), 'MB6': (1, [18,26,24,24,26,26,26,24], 205, 88),
 'SV1': (1, [12,16,18,18,14,18,14,16,18,12,12,14], 190, 115), 'SV2': (1, [16,22,22,18,22,20,26,20,22,16], 210, 93),
 'SV3': (1, [20,20,24,16,22,16,24,26,22,26,14,14,26], 270, 136), 'SV4': (1, [12,18,16,22,16,20,14,22], 140, 50),
 'ST1': (1, [14,18,16,20,22,24,12,24, 20,20,24,20,20,26,20,16,18, 20,28,22,16,22,30,24], 496, 320),
 'TPC': (1, [130/3]*3, 130, 0),
 'MS1': (1, [16,24,24,22,24,18,20,20,28,24,22,16,22,20,20,18,20,15], 373, 198),
 'ML1': (1, [14,18,20,18,20,20,20,12,22,16,18,18,20,12,16], 260, 152),
 'ML2': (1, [16,14,22,14,18,16,18,16,16,22,24,22,20], 240, 121),
 'ML3': (1, [14,14,24,16,22,16,19,14,14,18,14], 185, 90), 'ML4': (1, [10,16,18,14,14,18,20,16,14,10], 150, 70),
 'EX': (0, [150,100,105,30,30,60], 475, 150),
}
R = lambda a, b: list(range(a, b + 1))
W = {
 1: {'M1':[10],'M3':[6,8],'M5':[6,7,8,10],'M6':[3,6,10],'M7':R(0,4),
     'PR1':R(0,9),'PR2':R(1,9),'PR3':[1,2,3,6,7,8,11,12],
     'PH1':[1,3,4,8,9],'PH4':[8]+R(1,4)+[9,10,11],'SV1':R(1,5)+[8]},
 2: {'M1':[2,5,9],'M3':[7,9,10],'M5':[4,5,11],'M4':[6],'M6':[8,11,13],'M2':[2,4,6],
     'M7':R(5,8)+[10,11,13],'PR1':[10,11],'PR2':[10,11,12],'PR3':[4,5,9,13,10,14],
     'PR4':R(1,3)+R(5,9),'PR5':[4],'PR6':[1]+R(3,7)+[10,15],
     'PH1':[2,10,11,12],'PH3':[1,2,3,4,8],'PH4':[12,16],'PH5':R(1,5),'PH7':[1,2,3,4,6],
     'MB1':[5,6,7],'MB2':[1]+R(4,8),'SV1':[6,7,9,10,11,12],'SV2':R(1,4),
     'ST1':[2,3,5,9,10],'TPC':[1],'ML1':[1,2,4,6,7]},
 3: {'M7':[9,12,14,16,17,24,25,28],'PR4':[4,10,11],'PR5':[1,2,3,5,6,8,11,12],'PR6':[2,8,9,11],
     'PR9':[0,1,3,6,7,8,9,11,12,13],'PH2':[1,3,8,15],'PH4':[18],'PH6':R(1,7),'PH7':[5,9,10],'PH12':[1,2,3,8,12],
     'MB2':[9,10],'MB3':[2,3,4,5,8],'MB6':[2,3,7],
     'SV2':[5,6,7],'SV3':[1,2,5,7,8,9],'SV4':[1,2,4,5,6,8],
     'ST1':[1,4,8,11,12,13,14,17],'TPC':[2],'MS1':[1,2,3,5,6,7,8,9,10]},
 4: {'M1':[1,3,4,6,7,8],'M2':[1,3,5],'M3':R(1,5),'M4':R(1,5),'M5':[1,2,3,9,12],'M6':[1,2,4,5,7,9,12],
     'M7':[15,18,19,26],'PR5':[7,9,10],'PR6':[12,13,14],'PR9':[2,4,5,10],
     'PR7a':[1,2,3,4,8,9],'PR7b':R(0,8),
     'PH1':[5,6,7],'PH2':[2,4,5,6,7,9,10,11,12],'PH3':[5,6,7,9],'PH4':[6,13,17],'PH5':R(8,12),
     'PH6':R(8,12),'PH7':[7,8,11,12],'PH8':[2,3,4,5,6,9,10,14,16],'PH9':[1,2,3,4,7,8,10,12],
     'PH11':[1,5,6,8],'PH12':[4,5,6,7,9,10,11],
     'MB1':[1,2,3,4,8,9,10],'MB2':[2,3],'MB3':[1,6,7],'MB4':R(1,3),'MB6':[1,4,5,6,8],
     'SV2':[8,9,10],'SV3':[3,4,6,10,11,12,13],'SV4':[3,7],
     'ST1':[6,7,15,16,18,19,20,23],'MS1':[4,13,16,17,18],
     'ML1':[3,5,11,12],'ML2':[1,2,3,6,7,10,11,13],'ML4':[1,2,6,8]},
 5: {'M7':[20,21,22,23,27],'M7EX':[1],'PR7a':[5,6,7,10,11],'PR7b':R(9,16),'PR8':R(0,13),'PR8AP':[1],
     'PH2':[13,14],'PH4':[5,7,14,15],'PH5':[6,7],'PH8':[1,7,8,11,12,13,15],'PH9':[5,6,9,11,13,14],
     'PH10':R(1,12),'PH11':[2,3,4,7,9,10,11],'MB4':R(4,8),'MB5':R(1,8),
     'ST1':[21,22,24],'TPC':[3],'MS1':[11,12,14,15],
     'ML1':[8,9,10,13,14,15],'ML2':[4,5,8,9,12],'ML3':R(1,11),'ML4':[3,4,5,7,9,10],'EX':R(0,5)},
}
F = {'M':'数学','P':'','S':''}
def field(b):
    if b.startswith('PR'): return '確率解析'
    if b.startswith('PH'): return '物理'
    if b.startswith('MB'): return '数理生物'
    if b.startswith('SV') or b=='MS1': return '生存・医療統計'
    if b in('ST1','TPC'): return '数理統計'
    if b.startswith('ML'): return '機械学習'
    if b=='EX': return '院試'
    return '数学'
seen = {b: {} for b in B}
for w, d in W.items():
    for b, cs in d.items():
        for c in cs:
            assert c not in seen[b], (b, c, 'dup')
            seen[b][c] = w
for b, (s, p, t, e) in B.items():
    miss = [c for c in range(s, s + len(p)) if c not in seen[b]]
    extra = [c for c in seen[b] if not s <= c < s + len(p)]
    assert not miss and not extra, (b, miss, extra)
fields = ['数学','確率解析','物理','数理生物','生存・医療統計','数理統計','機械学習','院試']
tot = {}
for b, (s, p, t, e) in B.items():
    for i, x in enumerate(p):
        w = seen[b][s + i]
        r = tot.setdefault((w, field(b)), [0, 0, 0])
        r[0] += 1 if b not in ('TPC','M7EX','EX','PR8AP') and x > 0 else 0
        r[1] += t * x / sum(p)                 # §2の想定頁を章の頁で按分
        r[2] += e * x / sum(p)
tot[(4,'確率解析')][2]+=164; tot[(5,'確率解析')][2]+=106
print('全体', round(sum(t for _,_,t,_ in B.values())), '頁', sum(e for *_,e in B.values()) + 270, '問')  # 270はPR7の演習(波4に164、波5に106)
for w in range(1, 6):
    a = [tot.get((w, f), [0,0,0]) for f in fields]
    print('波', w, '| 章', sum(x[0] for x in a), '| 頁', round(sum(x[1] for x in a)), '| 演習', round(sum(x[2] for x in a)), '|',
          ' '.join(f'{f}{x[0]}章{round(x[1])}' for f, x in zip(fields, a) if x[1]))
for f in fields:
    print(f, round(sum(tot.get((w,f),[0,0,0])[1] for w in range(1,6))), round(sum(tot.get((w,f),[0,0,0])[2] for w in range(1,6))))

# 前提の検査: (前提, 後続)。前提の波 <= 後続の波
E = '''M7-1>M1-3 M7-1>M5-3 M7-1>M2-6 PR3-13>PR6-5 PR3-14>PR6-5 PR3-13>PR6-1 PR3-11>PR3-9
PR4-3>PR7a-1 PR4-6>PR7a-1 PR4-8>PR7a-1 PR5-3>PR7a-1 PR3-6>PR7a-2 PR3-7>PR7a-2 PR3-12>PR7a-2 PR4-2>PR7a-2 PR4-3>PR7a-2 PR7a-2>PR7a-3 PR4-6>PR7a-3 PR7a-3>PR7a-4 PR3-13>PR7a-4 PR4-6>PR7a-4
PR7a-2>PR7a-5 M3-10>PR7a-5 PR3-12>PR7a-6 PR4-2>PR7a-6 PR7a-6>PR7a-7 PR5-10>PR7a-7 PR4-7>PR7a-8 PR6-12>PR7a-8 PR4-6>PR7a-9 PR4-7>PR7a-9 M5-4>PR7a-9 PR5-1>PR7a-10 PR5-7>PR7a-10
PR7a-1>PR7b-0 PR5-4>PR7b-2 PR7b-2>PR7b-3 PR6-10>PR7b-3 PR4-7>PR7b-4 M7-25>PR7b-5 PR5-8>PR7b-5 PR4-4>PR7b-6 PR5-6>PR7b-7 PR5-5>PR7b-7 PR4-6>PR7b-8 PR7b-5>PR7b-9 PR7b-6>PR7b-9 M6-11>PR7b-9
PR4-4>PR7b-10 PR5-5>PR7b-10 PR5-6>PR7b-10 PR4-5>PR7b-11 PR4-10>PR7b-11 M4-6>PR7b-12 PR4-5>PR7b-12 PR5-1>PR7b-13 M7-16>PR7b-13 PR4-3>PR7b-14 PR4-6>PR7b-14 M5-10>PR7b-15 PR4-6>PR7b-15
M7-8>PR8-1 M7-13>PR8-1 M7-14>PR8-1 M7-16>PR8-1 M7-18>PR8-1 PR8-1>PR8-2 PR8-2>PR8-3 PR3-8>PR8-3 PR3-11>PR8-3 PR8-3>PR8-4 PR4-7>PR8-4 PR4-9>PR8-4 PR4-10>PR8-12 PR8-4>PR8-12 PR5-1>PR8-5 PR8-4>PR8-5 PR5-4>PR8-6 PR8-5>PR8-6 PR8-5>PR8-8
PR8-6>PR8-9 PR5-12>PR8-9 PR8-8>PR8-10 PR8-6>PR8-7 PR8-6>PR8-11 PR8-4>PR8-13 PR8-12>PR8-13 PR9-1>PR8-13 PR9-8>PR8-13 MB2-8>PR8-13 PR8-4>MB4-8 PR8-12>MB4-8 PR8-13>MB4-8
PR3-4>SV2-3 PR3-4>PR5-5 PR3-5>PH6-2 PR3-9>PR6-10 PR3-9>PH7-1 PR3-9>PR9-1 PR3-13>MB2-1 PR3-13>PR5-1 PR2-7>PR3-12 PR2-8>PR3-4 PR3-8>PR3-9 PR3-12>PR4-3 M7-13>PR3-13 PR3-7>PR3-13 PR3-14>PH7-2 PR3-5>PR5-8 PR3-12>PR9-3 PR3-12>PR9-2 PR3-12>M7-25
PH4-9>PH4-12 PH4-11>PH4-12 PH4-8>PH4-18 PR5-11>PH4-18 MB2-10>PH4-18 M5-11>PR6-12
 M7-3>PR1-9 PR1-8>M7-5 PR1-9>M7-6 M7-3>PR2-3 PR2-3>PR3-2 PR1-7>PR3-3 PR3-8>PR4-1 PR3-12>PR4-2 PR2-3>PR4-2 PR4-3>PR4-6 PR4-8>PR6-1
M6-3>PR6-1 PR5-4>PR6-4 PR4-8>PR5-4 PR3-13>PR5-3 M7-13>PR5-3 PR5-1>PR5-2 PR3-10>PR5-2 PR4-4>PR5-5 PR1-9>PR5-5 PR5-5>PR5-6 PR2-11>PR5-11 PR5-11>PR5-12 PR5-6>PR6-8
PR5-8>PR6-9 M7-16>PR6-2 M7-24>PR6-8 M7-12>PR6-8 M3-6>PR6-10 M7-24>PR6-9 PR5-12>PR6-14 PR5-9>PR6-12 M7-14>M7-24 M7-17>M7-24 M7-24>M7-25 M7-25>PR5-8
PR5-5>PR9-1 ST1-11>PR9-2 ST1-9>PR9-3 PR4-10>PR9-3 PR4-11>PR9-5 PR6-5>PR9-9 PR6-10>PR9-9 MB2-6>PR9-11 M7-28>PR9-12 M1-9>PR9-12 PR9-6>PR9-7 PR9-8>PR9-9 PR9-9>PR9-13
PR3-7>MB2-1 PR3-6>MB2-4 PR2-10>MB2-5 PR3-10>MB2-8 MB1-5>MB2-8 MB2-4>MB2-9 PR2-11>MB2-10 MB1-6>MB3-2 MB1-7>MB3-2 MB2-5>MB3-3 PR5-12>MB3-4 PR6-7>MB3-4 PR6-10>MB3-5 MB3-4>MB3-6 MB3-3>MB3-8 MB1-10>MB3-7
MB2-5>MB6-2 PR9-8>MB6-2 PR9-6>MB6-7 PR9-11>MB6-5 PR9-7>MB6-6 PR9-9>MB6-7 M6-8>MB4-3 PR8-10>MB4-8 MB2-3>MB5-2 MB2-2>MB5-2 MB1-10>MB5-7 SV3-7>MB5-8
PR3-6>SV2-2 PR3-12>SV2-3 PR3-4>SV2-3 SV1-4>SV2-4 SV2-3>SV2-4 SV1-2>SV2-5 SV2-3>SV2-7 SV1-8>SV2-7 ST1-23>SV2-8 ST1-19>SV2-10 SV2-2>SV3-1 SV3-1>SV3-3 PR3-7>SV3-3 MS1-3>SV3-7 MS1-7>SV3-9 MS1-10>SV3-10 ML1-7>SV3-13
PR6-10>SV4-2 PR6-8>SV4-5 PR6-10>SV4-4 PR5-6>SV4-6 SV3-5>SV4-6 PR9-7>SV4-8 SV4-2>SV4-3 SV4-6>SV3-8
PR1-5>ST1-4 PR2-2>ST1-3 PR2-3>ST1-2 PR1-9>ST1-1 PR1-9>ST1-8 PR2-8>ST1-10 ST1-10>ST1-11 ST1-11>ST1-12 ST1-11>ST1-13 ST1-13>ST1-14 PR3-4>ST1-17 SV2-2>ST1-17 PR3-10>ST1-19 ST1-19>ST1-20 ST1-19>ST1-23 M7-3>ST1-23 ST1-12>ST1-23 PR2-11>ST1-24
ST1-9>MS1-1 MS1-1>MS1-2 MS1-5>MS1-6 MS1-6>MS1-9 MS1-7>MS1-8 MS1-8>MS1-9 MS1-9>MS1-10 MS1-7>MS1-11 MS1-8>MS1-12 PR3-9>MS1-13 MS1-13>MS1-14 MS1-13>MS1-15
M5-7>PH4-9 PH1-4>PH4-2 PH4-8>PH4-9 M6-11>PH4-12 M6-10>PH4-16 PH3-4>PH5-3 PH4-10>PH5-1 PH4-8>PH3-4 PH5-3>PH7-1 PR4-5>PH7-3 PR6-5>PH7-4 PR6-10>PH7-6 PH5-3>PH6-1 PR3-7>PH6-2 PH7-4>PH6-6 PH6-7>PH7-5 PH6-4>PH7-9 PH7-9>PH7-10 PH4-10>PH6-8 PH7-4>PH6-11
PH1-1>PH2-1 PH2-3>PH2-15 PH2-15>PH12-6 PH7-6>PH12-3 PH2-12>PH2-14 PH2-14>PH10-1 PH4-17>PH10-5 PH4-15>PH11-4 PH5-8>PH11-9 PH4-11>PH8-2 PH4-12>PH8-10 M7-12>PH8-3 PH8-3>M7-27 PR6-8>PH8-16 PH1-1>PH9-1 M4-6>PH9-3 PH9-8>MB4-1 M6-13>PH8-6 PH11-8>PH8-16 PH4-12>PH4-18 PR2-11>PH4-18
PR5-12>PH4-18 PR6-4>PR7b-2 PR5-9>PR7b-4 PR5-10>PR7b-5 PR5-5>PR7b-6 PR6-6>PR7b-7 PR6-13>PR7b-8 PR7b-8>PR7b-10 PR7b-9>PR7b-10 PH4-15>PR7b-11 M7-19>PR8-8 M7-26>PR8-2 PR5-8>PR8-9 PR7b-8>PR8-10 PR7b-6>PR8-10 PR2-10>PR7a-2 PR3-14>PR7a-6
ML1-1>ML2-3 PR6-6>ML2-11 PR4-9>ML2-11 PR6-13>ML2-8 ML2-6>ML3-3 ML2-3>ML3-4 ST1-6>ML4-2 ML1-7>ML4-6 ML2-13>ML4-6 M7-28>ML1-9
M1-10>PR4-7 M1-10>MB2-8 M5-6>M6-6 M6-6>PR6-8 M5-8>MB1-7 M5-10>MB1-7 M5-11>MB1-5 M5-11>MB2-8 M1-2>M2-2 M4-6>PR6-1 M3-8>PR2-6 M1-5>M4-3 PR3-14>PH6-7 PR3-5>MB2-1 '''.split()
bad = 0
for e in E:
    a, c = e.split('>')
    ba, ca = a.split('-'); bc, cc = c.split('-')
    wa, wc = seen[ba][int(ca)], seen[bc][int(cc)]
    if wa > wc:
        bad += 1; print('前提が後の波:', a, wa, '->', c, wc)
E=sorted(set(E))
print('辺', len(E), '違反', bad)
# 循環の検査
from collections import defaultdict
g = defaultdict(list); nodes = set()
for e in E:
    a, c = e.split('>'); g[a].append(c); nodes |= {a, c}
state = {}; cyc = []
def dfs(v, path):
    state[v] = 1
    for x in g[v]:
        if state.get(x) == 1: print('循環', path + [v, x]); cyc.append(v)
        elif x not in state: dfs(x, path + [v])
    state[v] = 2
for v in sorted(nodes):
    if v not in state: dfs(v, [])
print('節点', len(nodes))
if len(sys.argv) > 1:
    for w in range(1, 6):
        for b, cs in W[w].items():
            s, p, t, e = B[b]
            print(w, b, sorted(cs), round(sum(t * p[c - s] / sum(p) for c in cs)))

H = {'M7':[20,21,22,23,27],'PR7a':[5,6,7,10,11],'PR7b':R(9,16),'PR8':[6,7,8,9,10,11,13],
     'PH2':[13],'PH4':[5,7,14,15],'PH5':[6,7],'PH8':[1,7,8,11,12,13,15],'PH9':[5,6,9,11,13,14],'PH10':R(5,12),
     'PH11':[7,11],'MB4':R(4,8)}
h = 0
for b, cs in H.items():
    s, p, t, e = B[b]; x = sum(t*p[c-s]/sum(p) for c in cs); h += x
    assert all(seen[b][c] >= 4 for c in cs)
    print('保留', b, cs, round(x))
print('保留計', round(h), '章', sum(map(len, H.values())))
A = {'PR9':[0,1,3,6,7,8,9],'MB1':[6],'MB2':[4,5,8,9,10],'MB3':[3,4,5,8],'MB6':[2,3,7],'SV1':[2,3,4,5,8],'SV2':[1,2,3,4,5,7],'SV4':[2,6],
     'M1':[10],'M3':[6],'M5':[6,7,8,10],'M6':[3,6],'PH1':[1,4,8,9],'ST1':[9,10]}
a = 0
for b, cs in A.items():
    s, p, t, e = B[b]; x = sum(p[c-s] for c in cs); a += x; print('A', b, cs, round(x))
print('A計(章指定分)', round(a), '高速ルート込み', round(a + 290+485+290+350+370))
dm = sum(B[b][2]*B[b][1][c-B[b][0]]/sum(B[b][1]) for b in ('M1','M2','M3','M4','M5','M6') for c in W[4].get(b,[]))
print('M1-6 波4', round(dm))

NAMES=[('基礎数学',['M1','M2','M3','M4','M5','M6']),('M7',['M7','M7EX']),('PR',[b for b in B if b.startswith('PR')]),('PH',[b for b in B if b.startswith('PH')]),('MB',[b for b in B if b.startswith('MB')]),('SV',[b for b in B if b.startswith('SV')]),('MS1',['MS1']),('ST1TPC',['ST1','TPC']),('ML',[b for b in B if b.startswith('ML')]),('EX',['EX'])]
for n,bs in NAMES: print(n, round(sum(B[b][2] for b in bs)), sum(B[b][3] for b in bs))
print('五分野', round(sum(B[b][2] for n,bs in NAMES if n in('M7','PR','PH','MB','SV') for b in bs)))
# 重複する頁の圧縮: 波ごとの保留頁
for w in (4,5):
    print('波',w,'保留頁', round(sum(B[b][2]*B[b][1][c-B[b][0]]/sum(B[b][1]) for b,cs in H.items() for c in cs if seen[b][c]==w)), '章', sum(1 for b,cs in H.items() for c in cs if seen[b][c]==w))
SIM={}
def sim(w,ids):
    for i in ids.split(): SIM.setdefault(i,w)
C=lambda b,c: seen[b][c]
fixed1='S01 D03 D04 D07 D08'
sim(1,fixed1)
for i,b,c in [l.split() for l in """M01 M1 3
M02 M3 7
M03 M3 7
M04 PH11 3
M05 M6 3
S02 ST1 5
S03 ST1 14
S04 ST1 14
S05 ST1 14
S06 ST1 21
S07 PR2 8
S08 ST1 20
S09 ST1 12
S10 ST1 6
S11 MS1 2
S12 PR3 5
S13 PR3 5
S14 PR3 5
S15 MS1 13
S16 MS1 5
S17 ST1 10
D01 PR3 8
D02 PR4 5
D05 PR4 10
D06 PR4 7
D09 PR4 11
D10 PR5 6
D11 PR5 5
D12 PR9 6
D13 PR9 1
D14 PR5 5
D15 PR8 4
D16 PR2 11
D17 PR5 4
D18 PR7a 6
D19 PR7a 9
D20 PR7a 3
D21 PR7a 4
D22 PR7b 8
D23 PR7b 10
D24 PR7b 2
D25 PR7b 6
P01 PH11 4
P02 PH5 8
P03 PH7 1
P04 PH7 9
P05 PH7 5
P06 PH7 9
P07 PH8 5
P08 PH7 12
B01 MB2 6
B02 MB2 5
B03 MB2 8
B04 MB2 5
B05 MB2 10
B06 MB2 6
B07 MB4 3
B08 MB2 3
B09 MB3 4
V01 SV2 4
V02 SV2 7
V03 SV1 9
V04 SV1 8
V05 SV3 1
V06 SV4 2
V07 SV1 9
L01 ML1 6
L02 ML1 14
L03 ML1 7
L04 ML1 5
L05 ML2 11
L06 ML1 6""".splitlines()]:
    sim(C(b,int(c)),i)
print('SIM',len(SIM),{w:sorted(i for i in SIM if SIM[i]==w) for w in range(1,6)},[sum(v==w for v in SIM.values()) for w in range(1,6)])
hs={(b,c) for b,cs in H.items() for c in cs}
print('保留章を前提にする非保留章:',[e for e in E if (lambda a,c:(a[0],int(a[1])) in hs and (c[0],int(c[1])) not in hs)(*[x.split('-') for x in e.split('>')])])

sys.exit(1 if bad or cyc else 0)
