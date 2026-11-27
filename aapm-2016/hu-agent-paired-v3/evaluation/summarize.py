"""Independent paired evaluation after the inputs and full-volume CAD output are frozen."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import nibabel as nib
import numpy as np

p=Path(__file__).resolve().parents[1]
d=p.parent
out=p/'evaluation'
sys.path.insert(0,str(d/'blind-astra-v1/code'))
from score import match

def read(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def matched_controls(markers, ledger, zpos, case, subset):
    items=[]
    for c in ledger:
        if c['case']==case and subset(c):
            items.append(dict(alias=markers[0]['alias'],candidate=c['id'], x=c['x'],y=c['y'],z_mm=zpos[c['z']]))
    return {v:k for k,v in match(items,markers,None).items()}

def run():
    for f,digest in json.loads((p/'roles/freeze.json').read_text()).items():
        assert hashlib.sha256((p/f).read_bytes()).hexdigest()==digest
    refs=read(d/'blind-astra-v1/results/reference.csv')
    ledger=json.loads((p/'roles/ledger.json').read_text())
    tt=p/'cad/results'
    arms=['low','baseline','guided','routine']
    location={'low':d/'detectors-v1/results','routine':d/'detectors-full-v1/results',
              'baseline':tt,'guided':tt}
    detections={}
    patients=[]
    models=['clip_universal','liver_lesions','liver_vessels']
    for arm in arms:
        loc=location[arm]
        subset=lambda rows: [r for r in rows if r.get('arm',arm)==arm]
        records=subset(read(loc/'per_lesion.csv'))
        assert len(records)==len(refs)*3, (arm,len(records))
        detections[arm]={g['lesion']:{r['model'] for r in records if r['lesion']==g['lesion'] and int(r['detected'])} for g in refs}
        case_rows=subset(read(loc/'per_patient.csv'))
        assert len(case_rows)==30
        for r in case_rows:
            patients.append(dict(arm=arm,case=r['case'],model=r['model'],reference=r['reference'],tp=r['tp'],fn=r['fn'],unmatched=r['fp']))
    save('逐例逐模型报警.csv',patients)
    summary=[]
    for arm in arms:
        for model in [*models,'any']:
            hit=lambda armkey,mark: bool(detections[armkey][mark]) if model=='any' else model in detections[armkey][mark]
            marks=[r['lesion'] for r in refs]
            lowmiss=[m for m in marks if not detections['low'][m]]
            rec=[m for m in lowmiss if detections['routine'][m]]
            success=[m for m in marks if hit(arm,m)]
            negatives=[r for r in patients if r['arm']==arm and r['model']==model and int(r['reference'])==0]
            summary.append(dict(arm=arm,model=model,detected=len(success),total=len(marks),
                acquired_in_17=sum(m in lowmiss for m in success),acquired_in_7=sum(m in rec for m in success),
                acquired_in_other_10=sum(m in lowmiss and m not in rec for m in success),
                lost_previously_detected=sum(hit('low',m) and m not in success for m in marks),
                gains_vs_unguided='|'.join(m for m in success if not hit('baseline',m)),
                losses_vs_unguided='|'.join(m for m in marks if hit('baseline',m) and m not in success),
                unmatched_all=sum(int(r['unmatched']) for r in patients if r['arm']==arm and r['model']==model) if model!='any' else '',
                unmatched_two_negative_cases=sum(int(r['unmatched']) for r in negatives) if model!='any' else ''))
    save('四臂主表.csv',summary)
    by_patient=defaultdict(list)
    for g in refs:by_patient[g['case']].append(g)
    details=[]; profiles=[]
    for case,marks in sorted(by_patient.items()):
        files={'low':d/'detectors-v1/ct'/f'{case}.nii',
               'routine':d/'detectors-full-v1/ct'/f'{case}.nii',
               'baseline':p/'generator'/f'{case}-baseline.nii.gz',
               'guided':p/'generator'/f'{case}-guided.nii.gz',
               'liver':d/'feedback-study-v2/whole/organ'/f'{case}.nii.gz'}
        imgs={k:nib.load(f) for k,f in files.items()}
        orig=imgs['low'];sx,sy,sz=orig.header.get_zooms()[:3]
        assert all(i.shape==orig.shape and np.allclose(i.affine,orig.affine,atol=.001) for i in imgs.values())
        vols={k:np.asanyarray(i.dataobj) for k,i in imgs.items()}
        zs=np.array(json.loads((d/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm'])
        yy,xx=np.ogrid[:orig.shape[1],:orig.shape[0]]
        nominated=matched_controls(marks,ledger,zs,case,lambda c:True)
        protected=matched_controls(marks,ledger,zs,case,lambda c:c['action']!='none')
        for g in marks:
            lesion=g['lesion'];x,y,r=map(float,(g['x'],g['y'],g['radius']));k=int(np.argmin(abs(zs-float(g['z_mm']))))
            assert abs(zs[k]-float(g['z_mm'])) < .1
            rr=(xx-x)**2+(yy-y)**2
            core=rr<=max(2,round(.55*r))**2
            ring=(rr>=np.ceil(1.3*r)**2)&(rr<=round(2.05*r)**2)
            touch=[c for c in ledger if c['case']==case and c['action']!='none' and k-c['z'] in c['planes']
                   and np.hypot((c['x']-x)*sx,(c['y']-y)*sy)<c['radius_mm']]
            row=dict(case=case,lesion=lesion,diagnosis=g['diagnosis'],proposed=nominated.get(lesion,''),
                     authorized=protected.get(lesion,''),actions_on_center='|'.join(c['action'] for c in touch),
                     unenhanced_low_miss=int(not detections['low'][lesion]),
                     routine_recoverable=int(not detections['low'][lesion] and bool(detections['routine'][lesion])))
            for a in arms:
                row[a]='|'.join(sorted(detections[a][lesion]))
            for off in range(-2,3):
                kk=k+off
                if not 0<=kk<orig.shape[2]:continue
                hepatic=ring & (vols['liver'][:,:,kk].T>0)
                frac=hepatic.sum()/ring.sum()
                metrics=dict(case=case,lesion=lesion,offset=off,offset_mm=round(float(zs[kk]-zs[k]),2),
                             ring_fraction=round(float(frac),3),ring_pixels=int(hepatic.sum()),core_pixels=int(core.sum()))
                for a in arms:
                    plane=vols[a][:,:,kk].T
                    core_h=float(plane[core].mean())
                    back=float(plane[hepatic].mean()) if hepatic.any() else np.nan
                    metrics[a+'_ring_minus_core_HU']=round(back-core_h,3)
                metrics['guided_changed_core_voxels']=int(np.count_nonzero((vols['guided'][:,:,kk].T!=vols['baseline'][:,:,kk].T)&core))
                profiles.append(metrics)
                if off==0:
                    row.update({key:value for key,value in metrics.items() if key.endswith('_HU') or key in ('ring_fraction','guided_changed_core_voxels')})
            details.append(row)
        del vols
    save('逐病灶归因.csv',details)
    save('逐病灶五层配对HU.csv',profiles)

if __name__=='__main__':
    run()
