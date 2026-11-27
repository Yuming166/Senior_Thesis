"""Compare the sealed post-generation review with the locked pre-review and fixed choices."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math

import nibabel as nib
import numpy as np
from scipy import ndimage

study=Path(__file__).resolve().parents[1]
out=study/'evaluation'
data=study.parent
prev=data/'hu-contour-seven-v2'
rawgen=data/'hu-agent-paired-v3'
arms=('baseline','old','uniform','adaptive','review','attainable')
models=('clip_universal','liver_lesions','liver_vessels')
channels=(1,1,2)
cases={c:s for c,s in json.loads((data/'hu-oracle-seven-v1/sites/sites.json').read_text())['cases'].items() if s}
seven={s['id'] for ss in cases.values() for s in ss}
oldfour={'L067_5','L291_3','L291_5','L291_8'}
extra='L291_1'
labels={'baseline':'无引导','old':'旧保护','uniform':'统一新动作','adaptive':'复核前','review':'复核后','attainable':'已知结果组合参照'}

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(name,rows):
    path=out/name
    temp=path.with_suffix('.part')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def load_tables(name):
    base=[r for r in read(rawgen/'cad/results'/name) if r['arm']=='baseline']
    prior=read(prev/'cad/results'/name)
    new=read(study/'cad/results'/name)
    assert {r['arm'] for r in new}=={'review'}
    choice=[dict(r,arm='attainable') for r in prior if r['arm']==('uniform' if r['case']=='L067' else 'old')]
    return base+prior+new+choice

def masks(case,arm,model):
    actual=('uniform' if case=='L067' else 'old') if arm=='attainable' else arm
    d=study if actual=='review' else (rawgen if actual=='baseline' else prev)
    return d/'cad/runs'/actual/model/f'{case}.nii.gz'

def results():
    hits=load_tables('per_lesion.csv')
    patients=load_tables('per_patient.csv')
    candidates=load_tables('scored_candidates.csv')
    ref={g['lesion']:g for g in read(data/'blind-astra-v1/results/reference.csv')}
    assert len(hits)==31*3*len(arms) and len(patients)==10*3*len(arms)
    by_cand={(r['case'],r['arm'],r['model'],r['candidate']):r for r in candidates}
    found=defaultdict(set); points={}; detail=[]
    for r in hits:
        lid,arm,m=r['lesion'],r['arm'],r['model']
        if r['detected']=='1':
            found[arm,m].add(lid);found[arm,'any'].add(lid)
        if lid not in seven|{extra}:continue
        g=ref[lid]
        line=dict(case=r['case'],lesion=lid,diagnosis=g['diagnosis'],arm=arm,model=m,hit=int(r['detected']),candidate=r['candidate'],
                  covers_center=int(r['mask_covers_reference_center']),xy_mm='',z_mm='',dist3d_mm='',volume_mm3='')
        if line['hit']:
            c=by_cand[r['case'],arm,m,r['candidate']]
            assert c['matched_lesion']==lid
            xy=math.hypot((float(c['x'])-float(g['x']))*float(g['sx']),(float(c['y'])-float(g['y']))*float(g['sy']))
            dz=abs(float(c['z_mm'])-float(g['z_mm']))
            line.update(xy_mm=round(xy,3),z_mm=round(dz,3),dist3d_mm=round(math.hypot(xy,dz),3),volume_mm3=c['volume_mm3'])
        points[arm,lid,m]=line
        detail.append(line)
    write('八处逐病灶逐模型定位.csv',detail)
    patient_rows=[]
    for p in patients:
        patient_rows.append(dict(arm=p['arm'],case=p['case'],model=p['model'],matched=p['tp'],unmatched=p['fp']))
    write('十例整卷报警.csv',patient_rows)
    summaries=[]
    for a in arms:
        f=found[a,'any']
        first=points[a,extra,'liver_lesions'];second=points[a,'L291_3','liver_lesions']
        double=bool(first['hit'] and second['hit'] and first['candidate']!=second['candidate'])
        t=points[a,'L291_5','clip_universal']
        baseline=points['adaptive','L291_5','clip_universal']
        scores=dict(arm=a,cyst_hit=int('L067_4' in f),cyst_hit_models='|'.join(m for m in models if 'L067_4' in found[a,m]),separate_pair=int(double),
              l291_5_xy=t['xy_mm'],l291_5_z=t['z_mm'],l291_5_3d=t['dist3d_mm'],three_d_gain_vs_pre_mm=round(baseline['dist3d_mm']-t['dist3d_mm'],3) if t['hit'] else '',
              old_four_kept=len(f&oldfour),target_hits=len(f&seven),total_hits=len(f),gained_vs_pre='|'.join(sorted(f-found['adaptive','any'])),
              lost_vs_pre='|'.join(sorted(found['adaptive','any']-f)))
        for m in models:
            scores[m+'_unmatched']=sum(int(p['fp']) for p in patients if p['model']==m and p['arm']==a)
        summaries.append(scores)
    write('复核主终点与参照.csv',summaries)
    return summaries

def component_analysis():
    groups=defaultdict(dict)
    for r in load_tables('scored_candidates.csv'):groups[r['case'],r['arm'],r['model']][int(r['component'])]=r
    references={r['lesion']:r for r in read(data/'blind-astra-v1/results/reference.csv')}
    bg=[]; changes=[]
    for case,marks in cases.items():
        for m,channel in zip(models,channels):
            # Label a common bounding box, avoiding full-size arrays of integer labels.
            arrays={a:np.asanyarray(nib.load(masks(case,a,m)).dataobj)==channel for a in ('adaptive','review')}
            common=arrays['adaptive']|arrays['review']
            box=[]
            for axes in ((1,2),(0,2),(0,1)):
                used=np.flatnonzero(common.any(axis=axes))
                box.append(slice(used[0],used[-1]+1) if len(used) else slice(0,1))
            lab={a:ndimage.label(v[tuple(box)],np.ones((3,3,3),np.uint8)) for a,v in arrays.items()}
            b,nb=lab['adaptive'];n,nn=lab['review']
            origin=groups[case,'adaptive',m];current=groups[case,'review',m]
            assert set(origin)==set(range(1,nb+1)) and set(current)==set(range(1,nn+1))
            both=(b>0)&(n>0);fwd=defaultdict(set);back=defaultdict(set)
            for code in np.unique(b[both].astype(np.int64)*(nn+1)+n[both]):
                i,j=divmod(int(code),nn+1);fwd[i].add(j);back[j].add(i)
            new=[j for j,r in current.items() if not r['matched_lesion'] and not back[j]]
            gone=[i for i,r in origin.items() if not r['matched_lesion'] and not fwd[i]]
            reclass=[j for j,r in current.items() if not r['matched_lesion'] and back[j] and any(origin[i]['matched_lesion'] for i in back[j])]
            changes.append(dict(case=case,model=m,new_disjoint_unmatched=len(new),gone_disjoint_unmatched=len(gone),
                completely_new_candidate_ids='|'.join(map(str,new)),lost_candidate_ids='|'.join(map(str,gone)),
                new_unmatched_overlapping_old_match='|'.join(map(str,reclass)),split=sum(len(v)>1 for v in fwd.values()),merged=sum(len(v)>1 for v in back.values())))
            for s in marks:
                g=references[s['id']];cx,cy,z=s['sham_x'],s['sham_y'],int(s['z'])
                sx,sy=map(float,(g['sx'],g['sy']));radius=float(s['radius_mm'])
                dx=math.ceil(radius/sx);dy=math.ceil(radius/sy)
                x,y=np.mgrid[cx-dx:cx+dx+1,cy-dy:cy+dy+1]
                inside=((x-cx)*sx)**2+((y-cy)*sy)**2<=radius**2
                small={a:np.concatenate([masks_v[x[inside],y[inside],z+dz] for dz in s['planes']]) for a,masks_v in arrays.items()}
                for a in arms:
                    alerts=[];wide=[]
                    g_z=float(g['z_mm'])
                    z_locations=json.loads((data/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm']
                    plane_z={float(z_locations[z+dz]) for dz in s['planes']}
                    for j,p in groups[case,a,m].items():
                        if p['matched_lesion']:continue
                        if math.hypot((float(p['x'])-cx)*sx,(float(p['y'])-cy)*sy)>radius:continue
                        pred_z=float(p['z_mm'])
                        if any(abs(pred_z-sz)<1.e-3 for sz in plane_z):alerts.append(j)
                        if abs(pred_z-g_z)<=max(3,min(8,radius)):wide.append(j)
                    bg.append(dict(case=case,site=s['id'],model=m,arm=a,five_layer_alarms=len(alerts),wide_tol_alarms=len(wide),
                           positive_voxels=int(small[a].sum()) if a in small else '',
                           new_mask_voxels_vs_pre=int((small[a]&~small['adaptive']).sum()) if a in small else '',
                           lost_mask_voxels_vs_pre=int((small['adaptive']&~small[a]).sum()) if a in small else ''))
    write('七个背景位置的报警.csv',bg)
    write('整卷新发消失成分.csv',changes)

if __name__=='__main__':
    results()
    component_analysis()
