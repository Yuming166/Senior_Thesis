"""Recheck attainable operating points by case-wise enumeration, then summarize lesion changes."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent
DOSES = ('raw','routine')
ARMS = (DATA/'atlasnet-ld-blind-v1/candidates', OUT.parent/'candidates')
REF = DATA/'blind-astra-v1/results/reference.csv'
NAMES = {'raw':'低剂量','routine':'常规剂量'}
LABEL = {'Cancer (metastasis)':'肝转移灶', 'Benign cyst':'囊肿', 'Hemangioma':'血管瘤',
         'Focal fat/focal fatty sparing':'局灶性脂肪改变', 'Vascular - Perfusion defect':'血管性灌注异常',
         'Post op/Post RFA defect':'术后或消融区'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def inspect_dose(folder, refs):
    frozen = json.loads((folder/'frozen.json').read_text())
    path = folder/'primary.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen['files']['primary.csv']
    rows = read(path)
    assert {r['pid'] for r in rows} == set(frozen['cohort'])
    geom = {}
    for c in rows:
        c['score'] = float(c['score'])
        possible = {}
        for g in refs:
            if c['pid'] != g['case']:
                continue
            dx = float(c['x'])-float(g['x'])
            dy = float(c['y'])-float(g['y'])
            dz = abs(float(c['slice_z_mm'])-float(g['z_mm']))
            radius = float(g['radius'])
            axial = min(8.,max(3.,radius*float(g['sx'])))
            rel_xy = math.hypot(dx,dy)/radius
            if rel_xy <= 1 and dz <= axial:
                possible[g['lesion']] = math.hypot(rel_xy,dz/axial)
        geom[c['candidate_id']] = possible
    scores = [math.inf] + sorted({c['score'] for c in rows},reverse=True)
    curve = []
    for threshold in scores:
        selected = [p for p in rows if p['score'] >= threshold]
        total_true = 0
        cost = 0.
        for pid in frozen['cohort']:
            pool = [p['candidate_id'] for p in selected if p['pid']==pid]
            best = (0,0.)
            for assignment in itertools.product(*(tuple(geom[c])+ (None,) for c in pool)):
                hits = [g for g in assignment if g]
                if len(hits) == len(set(hits)):
                    best = min(best,(-len(hits),sum(geom[c][g] for c,g in zip(pool,assignment) if g)))
            total_true -= best[0]
            cost += best[1]
        curve.append((len(selected)-total_true,total_true,threshold,cost))
    return rows, geom, curve


def join(ids):
    return '、'.join(ids) or '无'


def main():
    summary = json.loads((OUT/'summary.json').read_text())
    refs = read(REF)
    pairs = read(OUT/'per_lesion.csv')
    assert {r['lesion'] for r in refs} == {r['lesion'] for r in pairs}
    cases = set(summary['patients'])
    results = dict(zip(DOSES,[inspect_dose(folder,refs) for folder in ARMS]))
    fps = set.intersection(*({point[0] for point in results[arm][2]} for arm in DOSES))
    target = max(x for x in fps if x<=len(cases))
    assert target == summary['common_total_fp']
    hitids = {}
    causes = {}
    for arm in DOSES:
        rows,geom,curve = results[arm]
        decision = summary['by_arm'][arm]
        best = max((s for s in curve if s[0]==target),key=lambda s:s[1])
        assert best[1:3] == (decision['tp'],decision['threshold'])
        mapping = {g[arm+'_candidate']:g['lesion'] for g in pairs if g[arm+'_candidate']}
        hitids[arm] = set(mapping.values())
        assert set(decision['hits'].split('|'))-{''} == hitids[arm]
        chosen = {c['candidate_id'] for c in rows if c['score'] >= decision['threshold']}
        assert len(chosen)-len(mapping) == target and set(mapping) <= chosen
        assert math.isclose(sum(geom[c][g] for c,g in mapping.items()),best[3],abs_tol=1e-8)
        for g in refs:
            gid = g['lesion']
            eligible = {c for c, near in geom.items() if gid in near}
            if gid in hitids[arm]:
                why = '检出'
            elif not eligible:
                why = '前五候选均在容差外'
            elif not (eligible & chosen):
                why = '容差内候选未达阈值'
            else:
                assert all(c in mapping for c in eligible & chosen)
                why = '报警已匹配至'+join(sorted({mapping[c] for c in eligible & chosen}))
            causes[gid,arm]=why

    current = summary['by_arm']
    raw,full= [hitids[x] for x in DOSES]
    seven=read(OUT/'原有7处逐灶对照.csv')
    assert len(seven)==7
    lines=['冻结 AtlasNet 在同一批十例肝脏 CT 上的逐灶剂量对照','',
           f'共同的实际工作点为平均每例 {target/len(cases):.1f} 个未匹配报警，每组共 {target} 个。',
           f"共31处参考。低剂量检出 {len(raw)} 处，常规剂量检出 {len(full)} 处。",
           f"常规剂量新增 {len(full-raw)} 处，{join(sorted(full-raw))}。",
           f"常规剂量丢失 {len(raw-full)} 处，{join(sorted(raw-full))}。",
           f"两种剂量均检出 {len(raw&full)} 处，{join(sorted(raw&full))}。两个剂量均漏 {31-len(raw|full)} 处。",'',
           '按标注类型（低剂量与常规剂量）']
    for dx in LABEL:
        sub={g['lesion'] for g in refs if g['diagnosis']==dx}
        lines.append(f"{LABEL[dx]}　{len(raw&sub)}/{len(sub)}　/　{len(full&sub)}/{len(sub)}")
    lines.extend(['','此前七处由其他三种检测器的低剂量漏检、常规剂量检出结果选定。','病灶编号　标注类型　低剂量结果　常规剂量结果'])
    for row in seven:
        gid = row['病灶编号']
        lines.append(f"{gid}　{LABEL[row['标注类型']]}　{causes[gid,'raw']}　{causes[gid,'routine']}")
    new = full-raw
    outside = sorted(g for g in new if causes[g,'raw']=='前五候选均在容差外')
    below = sorted(g for g in new if causes[g,'raw']=='容差内候选未达阈值')
    lines.extend(['',f"新增病灶中，有 {len(outside)} 处在低剂量前五候选中没有对应位置（{join(outside)}）。有 {len(below)} 处在低剂量已有候选但分数未达阈值（{join(below)}）。",
                  "常规剂量下，L291_1 为“"+causes['L291_1','routine']+"”，L291_3 为“"+causes['L291_3','routine']+"”。"])
    lines.extend(['', '十例均使用相同冻结权重，每例每种剂量独立从整卷提取五个候选，未输入病灶坐标。',
                  '两组各用各自阈值对齐观察到的平均误报，并列分数整体保留。未匹配指与现有31处参考逐例一对一匹配后剩余的报警。',
                  f"低剂量阈值 {current['raw']['threshold']:.7f}，常规剂量阈值 {current['routine']['threshold']:.7f}。",
                  '按病例留一，仅用其他九例选择分数阈值后再合并留出病例，得到如下结果。'])
    for arm in DOSES:
        s=summary['nine_other_patient_cutoff']['arms'][arm]
        lines.append(f"{NAMES[arm]}　检出 {s['tp']}/31，平均每例 {s['fp_per_scan']:.1f} 个未匹配报警。")
    lines.append('完整的逐灶、重点七处和逐病例结果见 evaluation/31处逐灶对照.csv、evaluation/原有7处逐灶对照.csv、evaluation/per_case.csv。')
    dest=OUT.parent/'十例双剂量AtlasNet逐灶结果.txt'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(dest)
    print('\n'.join(lines))


if __name__=='__main__':
    main()
