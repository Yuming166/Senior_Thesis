"""Compare locked, full-cohort matches, then select the prespecified five-reader miss set."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
prev = root.parent / 'detectors-v1'
results = root / 'results'
models = {'clip_universal':'CLIP通用模型', 'liver_lesions':'肝病灶专用', 'liver_vessels':'肝血管与肿瘤'}
diagnoses = {'Cancer (metastasis)':'肝转移灶','Benign cyst':'良性囊肿','Focal fat/focal fatty sparing':'局灶性脂肪沉积或脂肪豁免',
             'Hemangioma':'血管瘤','Post op/Post RFA defect':'术后或射频消融后缺损','Vascular - Perfusion defect':'血管性灌注缺损'}
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(file,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def main():
    protocol=json.loads((root/'protocol.json').read_text())
    refpath=root.parent/'blind-astra-v1/results/reference.csv'
    lowpath=prev/'results/paired_lesions.csv'
    assert sha(refpath)==protocol['primary_reference_hash'] and sha(lowpath)==protocol['source_hash']
    refs={r['lesion']:r for r in read(refpath)}
    low_all={r['lesion']:r for r in read(lowpath)}
    targets=set(protocol['quarter_miss_ids'])
    assert len(refs)==31 and set(refs)==set(low_all)
    for model in models:
        for folder in (prev,root):
            path=folder/'runs'/model/'candidates.csv'
            assert sha(path)==path.with_suffix('.sha256').read_text().strip()
            if folder==prev: assert sha(path)==protocol['low_candidates'][model]
    by_dose=[]
    counts=[]
    for folder in (prev,root):
        measured=read(folder/'results/per_lesion.csv')
        indexed={(r['model'],r['lesion']):r for r in measured}
        assert len(indexed)==len(measured)==len(refs)*len(models)
        by_dose.append(indexed)
        counts.append({r['model']:r for r in read(folder/'results/summary.csv')})
    low,full=by_dose
    assigned = {
        (m,c['candidate']):c['matched_lesion']
        for m in models for c in read(root/'runs'/m/'scored.csv')
    }
    paired=[]
    transition=Counter()
    member_models={}
    for lesion,r in sorted(refs.items()):
        lrow=low_all[lesion]
        is_target=all(int(lrow[m])==0 for m in [*models,'astra','sol'])
        assert is_target==(lesion in targets)
        row={'病例':r['case'],'病灶编号':lesion,'官方标注类型':diagnoses[r['diagnosis']],
             '属于17处低剂量全漏':int(is_target),'官方中心x像素':r['x'],'官方中心y像素':r['y'],
             '标圈半径像素':r['radius'],'DICOM层号_InstanceNumber':r['instance'],'层位置z_mm':r['z_mm']}
        low_models,full_models=[],[]
        for m,label in models.items():
            l,h=low[m,lesion],full[m,lesion]
            assert (l['case'],l['diagnosis'])==(r['case'],r['diagnosis'])==(h['case'],h['diagnosis'])
            a,b=int(l['detected']),int(h['detected'])
            assert a==int(lrow[m])
            row[label+'_低剂量']=a
            row[label+'_常规剂量']=b
            if a: low_models.append(m)
            if b: full_models.append(m)
            transition[m,a,b]+=1
        row['Astra_低剂量']=int(lrow['astra'])
        row['Sol_低剂量']=int(lrow['sol'])
        row['常规剂量命中模型数']=len(full_models)
        row['常规剂量命中模型']='、'.join(models[m] for m in full_models) or '无'
        row['低剂量掩膜覆盖官方中心的模型']='、'.join(label for m,label in models.items() if int(low[m,lesion]['mask_covers_reference_center'])) or '无'
        row['常规剂量掩膜覆盖官方中心的模型']='、'.join(label for m,label in models.items() if int(full[m,lesion]['mask_covers_reference_center'])) or '无'
        shared=[]
        for m,label in models.items():
            component=int(full[m,lesion]['cover_component'])
            if component:
                other=assigned[m,f"{r['case']}-{component}"]
                if other and other!=lesion:
                    shared.append(f"{label}→{other}")
        row['覆盖常规剂量中心但已匹配其他病灶的候选']= '、'.join(shared)
        paired.append(row)
        transition['any',bool(low_models),bool(full_models)]+=1
        member_models[lesion]=full_models
    focus=[r for r in paired if r['属于17处低剂量全漏']]
    assert len(focus)==17
    write(results/'逐病灶_两种剂量.csv',paired)
    write(results/'17处低剂量全漏_常规剂量复测.csv', sorted(focus,key=lambda r:(-r['常规剂量命中模型数'],r['病灶编号'])))
    summary=[]
    for m in [*models,'any']:
        kept,gain,loss,miss=[transition[m,a,b] for a,b in [(1,1),(0,1),(1,0),(0,0)]]
        assert kept+gain+loss+miss==31
        if m!='any':
            assert int(counts[0][m]['tp'])==kept+loss and int(counts[1][m]['tp'])==kept+gain
        tested={i for i in targets if (bool(member_models[i]) if m=='any' else m in member_models[i])}
        summary.append({'model':m,'quarter_tp':kept+loss,'routine_tp':kept+gain,
                        'both':kept,'routine_only':gain,'quarter_only':loss,'neither':miss,
                        'quarter_fp':counts[0][m]['fp'] if m!='any' else '',
                        'routine_fp':counts[1][m]['fp'] if m!='any' else '',
                        'target17_routine_detected':len(tested),'target9_metastases_routine_detected':sum(refs[i]['diagnosis']=='Cancer (metastasis)' for i in tested)})
    write(results/'dose_summary.csv',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=1))
    print('Target17 recovered',[(r['病灶编号'],r['官方标注类型'],r['常规剂量命中模型']) for r in focus if r['常规剂量命中模型数']])

if __name__=='__main__':main()
