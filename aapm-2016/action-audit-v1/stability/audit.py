"""Re-score locked synthetic outputs under the prespecified replay reward (+1 correct, -1 other alarms, 0 quiet)."""
import csv
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ARMS = ('random', 'feedback', 'first', 'best', 'sham', 'fixed', 'raw')
RATES = (85, 90, 95)

def read(path):
    with path.open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))

def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def cutoff(scores, percentile):
    return sorted(scores)[math.ceil(len(scores) * percentile / 100) - 1]

def main():
    all_rows = read(ROOT / 'feedback-study-v2/topology/all-pair-locations.csv')
    replay = read(ROOT / 'feedback-evidence-v1/policy/成对动作回放.csv')
    by_key = {(v['case'], v['site'], v['scenario'], v['strategy']): v for v in all_rows}
    patients = sorted({v['case'] for v in all_rows})
    signals = []
    metrics = []
    foldwise = []
    selected = {}
    for mode in ('共用标准阈值', '各臂分别校准'):
        for pct in RATES:
            group = []
            for i, patient in enumerate(patients):
                others = [p for j, p in enumerate(patients) if p != patient and i % 2 == j % 2]
                thresholds = {}
                for arm in ARMS:
                    calibrate = 'random' if mode == '共用标准阈值' else arm
                    scores = [float(v['score']) for v in all_rows if v['case'] in others and
                              v['scenario']=='uninserted' and v['strategy']==calibrate]
                    assert len(scores) == 96
                    thresholds[arm] = cutoff(scores, pct)
                part = []
                for v in replay:
                    if v['病例'] != patient:
                        continue
                    scenario, site = v['条件'], v['位置']
                    item = {'规则': mode, '百分位': pct, '病例': patient, '位置': site, '情形': scenario}
                    for arm, threshold in thresholds.items():
                        r = by_key[patient, site, scenario, arm]
                        fire = float(r['score']) > threshold
                        good = fire and scenario == 'two' and r['found'] == '1'
                        item[arm+'_报警'] = int(fire)
                        item[arm+'_两点几何对准'] = int(r['found'])
                        item[arm+'_收益'] = int(good) * 2 - int(fire)
                    if mode == '共用标准阈值' and pct == 90:
                        assert thresholds['random'] == float(v['共同阈值'])
                        assert (item['feedback_收益'], item['random_收益']) == (float(v['定向收益']), float(v['标准收益']))
                    part.append(item)
                group.extend(part)
                foldwise.append({'规则':mode,'百分位':pct,'病例':patient,
                                 '获益':sum(z['feedback_收益']>z['random_收益'] for z in part),
                                 '找回':sum(z['feedback_收益']==1 and z['random_收益']!=1 for z in part),
                                 '损失命中':sum(z['feedback_收益']!=1 and z['random_收益']==1 for z in part),
                                 '受损':sum(z['feedback_收益']<z['random_收益'] for z in part)})
            assert len(group)==1200
            signals.extend(group)
            benefit = [v for v in group if v['feedback_收益']>v['random_收益']]
            rescue = [v for v in group if v['feedback_收益']==1 and v['random_收益']!=1]
            selected[mode,pct] = {v['位置'] for v in rescue}
            out = {'规则':mode, '百分位':pct, '获益':len(benefit), '找回':len(rescue), '找回分布患者数':len({v['病例'] for v in rescue}),
                   '受损':sum(v['feedback_收益']<v['random_收益'] for v in group),
                   '原有命中丢失':sum(v['feedback_收益']!=1 and v['random_收益']==1 for v in group),
                   '其他三个生成对照任一同样命中':sum(any(v[a+'_收益']==1 for a in ('first','best','sham')) for v in rescue),
                   '首版择优和错位都未命中':sum(all(v[a+'_收益']!=1 for a in ('first','best','sham')) for v in rescue),
                   '包含固定和原图其他所有对照都未命中':sum(all(v[a+'_收益']!=1 for a in ('first','best','sham','fixed','raw')) for v in rescue)}
            for a in ARMS:
                out[a+'_在找回位置命中'] = sum(v[a+'_收益']==1 for v in rescue)
                out[a+'_空背景报警'] = sum(v[a+'_报警'] for v in group if v['情形']=='uninserted')
                out[a+'_双灶正确'] = sum(v[a+'_收益']==1 for v in group)
                out[a+'_暗Y同位误拆'] = sum(v[a+'_报警']*v[a+'_两点几何对准'] for v in group if v['情形']=='y_dark')
            metrics.append(out)
    overlaps=[]
    for mode in ('共用标准阈值','各臂分别校准'):
        for subset in [*combinations(RATES,2),RATES]:
            paths = [selected[mode,p] for p in subset]
            both, either = set.intersection(*paths),set.union(*paths)
            overlaps.append({'规则':mode,'百分位集合':'+'.join(map(str,subset)),'交集数':len(both),'并集数':len(either),
                             '杰卡德比':round(len(both)/len(either),3) if either else '', '交集位置':'|'.join(sorted(both))})
    save('阈值与替代动作.csv', metrics); save('找回位置重叠.csv', overlaps)
    save('分患者稳定性.csv', foldwise); save('逐位置阈值与动作核对.csv',signals)
    for v in metrics:
        print(*[v[k] for k in ['规则','百分位','获益','找回','找回分布患者数','受损','原有命中丢失','其他三个生成对照任一同样命中','包含固定和原图其他所有对照都未命中','sham_在找回位置命中','random_空背景报警','feedback_空背景报警','random_双灶正确','feedback_双灶正确','random_暗Y同位误拆','feedback_暗Y同位误拆']])
    print([(r['规则'],r['百分位集合'],r['交集数'],r['并集数']) for r in overlaps])
    print([v for v in foldwise if v['百分位']==90 and v['规则']=='共用标准阈值'])
if __name__ == '__main__':
    main()
