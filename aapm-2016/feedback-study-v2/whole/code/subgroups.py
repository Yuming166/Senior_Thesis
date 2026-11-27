"""Summarize independent single-model matches using the original raw-dose three-detector cohorts."""
import csv
from pathlib import Path

whole=Path(__file__).resolve().parents[1]
base=whole.parents[1]
out=whole/'results'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def summarize():
    orig=read(base/'detectors-full-v1/results/逐病灶_两种剂量.csv')
    old={r['病灶']:r for r in read(base/'three-slice-study-v1/results/整例检测逐病灶.csv')}
    tables={r['病灶']:r for r in read(out/'逐病灶对照.csv')}
    assert len(orig)==len(old)==len(tables)==31
    groups=['低剂量已检出','仅常规剂量检出','两种剂量均漏'];bygroup={g:[] for g in groups}
    for q in orig:
        i=q['病灶编号']
        ld=any(int(q[f'{label}_低剂量']) for label in ['CLIP通用模型','肝病灶专用','肝血管与肿瘤'])
        rd=any(int(q[f'{label}_常规剂量']) for label in ['CLIP通用模型','肝病灶专用','肝血管与肿瘤'])
        assert not(ld and not rd)
        g=groups[0] if ld else groups[1] if rd else groups[2]
        assert g==old[i]['前期分组']==tables[i]['原始三模型分组']
        assert tables[i]['raw_全收']==q['肝病灶专用_低剂量']==old[i]['低剂量原图']
        assert tables[i]['routine_全收']==q['肝病灶专用_常规剂量']==old[i]['常规剂量参考']
        bygroup[g].append(i)
    assert [len(bygroup[g]) for g in groups]==[14,7,10]
    rows=[];ex=next(iter(tables.values()));cols=[k for k in ex if k.rsplit('_',1)[-1] in ['全收','留一校准1']]
    assert cols
    for col in cols:
        arm,rule=col.rsplit('_',1)
        for g,ids in bygroup.items():
            members=sorted(ids); met=[i for i in members if tables[i]['官方诊断']=='Cancer (metastasis)']
            hits=[i for i in members if tables[i][col]=='1'];mh=[i for i in hits if i in met]
            rows.append({'实验输入':arm,'候选规则':rule,'前期三模型分组':g,'分组病灶数':len(members),'分组转移灶数':len(met),'命中病灶数':len(hits),'命中转移灶数':len(mh),'命中病灶ID':'|'.join(hits),'命中转移灶ID':'|'.join(mh),'分组全部ID':'|'.join(members)})
    with (out/'按原始剂量可检出性分组.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows
if __name__=='__main__':
    rows=summarize()
    print([(r['实验输入'],r['前期三模型分组'],r['命中病灶数'],r['命中病灶ID']) for r in rows if r['前期三模型分组']!='低剂量已检出' and r['候选规则']=='全收'])
