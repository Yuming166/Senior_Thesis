"""Key-plane audit after all masks and blinded preference decisions have been saved."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parents[1]
OUT=P/'evaluation'
ARMS=('raw','baseline','single','multi_strong','multi_review')
def read(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def save(name,rows,cols=None):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]))
        w.writeheader();w.writerows(rows)
def match(items,marks):
    if not items or not marks:return {}
    dd=np.array([[np.hypot(float(c['x'])-float(g['x']),float(c['y'])-float(g['y'])) for g in marks] for c in items])
    allowed=dd<=np.array([float(g['radius']) for g in marks])
    i,j=linear_sum_assignment(np.where(allowed,dd,1e6))
    return {int(a):int(b) for a,b in zip(i,j) if allowed[a,b]}
def contrast(im,mark):
    x,y,r=(float(mark[k]) for k in ('x','y','radius'))
    yy,xx=np.ogrid[:512,:512]; rr=(xx-x)**2+(yy-y)**2
    core=rr<=max(2,round(.55*r))**2
    ring=(rr>=np.ceil(1.3*r)**2)&(rr<=round(2.05*r)**2)
    assert core.any() and ring.any()
    return float(im[ring].mean()-im[core].mean())
def within(c,x,y,sx,sy):
    return np.hypot((float(c['x'])-x)*sx,(float(c['y'])-y)*sy)<=float(c['radius_mm'])
def main():
    freeze=json.loads((P/'locked/freeze.json').read_text())
    for name,h in freeze.items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==h
    prefs=json.loads((P/'reviewed/preference.json').read_text())
    key=json.loads((P/'reviewed/order-key.json').read_text())
    assert {r['panel'] for r in prefs}=={r['panel'] for r in key}
    ctrl=json.loads((P/'locked/control.json').read_text())['cases']
    labels=read(P/'admin/labels.csv')
    init=[json.loads((P/'records'/f'{t}.json').read_text())['cases'] for t in ('anatomy','discovery')]
    ldata=[]; coverage=[]; counts=[]; anchors=[]; prefdata=[]
    for alias,arms in ctrl.items():
        marks=[r for r in labels if r['alias']==alias and r['status']=='verified_center' and float(r['z_offset_mm'])==0]
        is_negative=any(r['status']=='reference_normal' and r['alias']==alias for r in labels)
        assert is_negative or marks
        with np.load(P/'model_input'/f'{alias}.npz') as f:
            sx,sy=f['spacing_xy'];raw=f['low'][3]
        arms_with_raw={'raw':[],'baseline':[],**arms}
        cad=json.loads((P/'cad'/f'{alias}-audit.json').read_text())
        assert set(ARMS)==set(cad)
        raw_set=set(match(cad['raw']['components'],marks).values())
        baseline_set=set(match(cad['baseline']['components'],marks).values())
        mimics=[m for r in init for m in r[alias] if m['kind']=='mimic' and 0 in m['planes'] and
                any(s in (m['evidence']+' '+m['alternative']).lower() for s in ['血管','vessel','vascular','静脉','动脉'])]
        for arm in ARMS:
            requests=arms_with_raw[arm];active=[c for c in requests if 0 in c['planes']]
            loc=match(active,marks)
            obs=cad[arm]['components'];det=match(obs,marks);detected=set(det.values())
            im=raw if arm=='raw' else np.load(P/'render'/f'{alias}-{arm}.npy',mmap_mode='r')[2]
            cc=[contrast(im,g) for g in marks]
            for j,m in enumerate(marks):
                cover=[c['action'] for c in active if within(c,float(m['x']),float(m['y']),sx,sy)]
                ldata.append(dict(alias=alias,lesion=m['lesion'],diagnosis=m['diagnosis'],arm=arm,central_HU=round(cc[j],3),
                           request_center_one_to_one=int(j in loc.values()),actions_over_center='|'.join(cover),
                           CAD_correct=int(j in detected),CAD_new_vs_raw=int(j in detected-raw_set),
                           CAD_lost_vs_raw=int(j in raw_set-detected)))
            nvas=sum(any(within(c,o['x'],o['y'],sx,sy) for c in mimics) for o in obs)
            counts.append(dict(alias=alias,arm=arm,negative=int(is_negative),marks=len(marks),matched=len(det),unmatched=len(obs)-len(det),
                               predictions=len(obs),gained_vs_raw=len(detected-raw_set),lost_vs_raw=len(raw_set-detected),
                               gained_vs_baseline=len(detected-baseline_set),lost_vs_baseline=len(baseline_set-detected),
                               CAD_near_prespecified_vessel_like=nvas))
            coverage.append(dict(alias=alias,arm=arm,instructions=len(requests),center_instructions=len(active),
                                 marks=len(marks),matched_to_mark=len(loc),unmatched_center_instructions=len(active)-len(loc),
                                 marked_centers_in_footprint=sum(any(within(c,float(m['x']),float(m['y']),sx,sy) for c in active) for m in marks)))
            if arm=='multi_review':
                for i,c in enumerate(requests):
                    hit=next((marks[v]['lesion'] for k,v in loc.items() if active[k] is c),'')
                    anchors.append(dict(alias=alias,action=c['action'],x=c['x'],y=c['y'],planes='|'.join(map(str,c['planes'])),center_match=hit))
        for q in [a for a in key if a['alias']==alias]:
            pref=next(r for r in prefs if r['panel']==q['panel'])
            choice=pref['choice']
            picks=[m['lesion'] for m in marks if 0 in q['planes'] and np.hypot(float(m['x'])-q['x'],float(m['y'])-q['y'])<=float(m['radius'])]
            prefdata.append(dict(panel=q['panel'],alias=alias,preferred=q.get(choice,choice),official_center_match='|'.join(picks),reason=pref['reason']))
    save('病例级独立检测.csv',counts);save('逐标注信号与检出.csv',ldata);save('控制范围覆盖.csv',coverage)
    if anchors:save('会诊指令逐项对照.csv',anchors)
    if prefdata:save('弱线索盲选对照.csv',prefdata)
    summary=[]
    for arm in ARMS:
        rs=[r for r in counts if r['arm']==arm]
        cr=[r for r in coverage if r['arm']==arm]
        summary.append(dict(arm=arm,**{k:sum(r[k] for r in rs) for k in ['marks','matched','unmatched','predictions','gained_vs_raw','lost_vs_raw','CAD_near_prespecified_vessel_like']},
           negative_predictions=sum(r['predictions'] for r in rs if r['negative']),requests=sum(r['instructions'] for r in cr),
           matched_requests=sum(r['matched_to_mark'] for r in cr),marks_in_support=sum(r['marked_centers_in_footprint'] for r in cr)))
    save('对照主表.csv',summary)
if __name__=='__main__':main()
