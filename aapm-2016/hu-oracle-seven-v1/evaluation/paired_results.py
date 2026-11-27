"""Paired lesion, patient and local-background endpoints for the position control."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import numpy as np
import nibabel as nib

root=Path(__file__).resolve().parents[1]
data=root.parent
prior=data/'hu-agent-paired-v3'
out=root/'evaluation'
arms=('baseline','target_strong','target_weak','sham_strong','sham_weak')
models=('clip_universal','liver_lesions','liver_vessels')

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def tables(name):
    old=[r for r in read(prior/'cad/results'/name) if r['arm']=='baseline']
    new=[r for r in read(root/'cad/results'/name) if r['arm'] in arms[1:]]
    return old+new

def study_sites():
    sites=json.loads((root/'sites/sites.json').read_text())['cases']
    clean={c:s for c,s in sites.items() if s}
    ids={s['id'] for ss in clean.values() for s in ss}
    previous={g['lesion'] for g in read(prior/'evaluation/逐病灶归因.csv') if g['routine_recoverable']=='1'}
    assert len(clean)==4 and len(ids)==7 and ids==previous
    return clean

def results():
    stages=tables('per_lesion.csv')
    counts=tables('per_patient.csv')
    assert len(stages)==31*3*5 and len(counts)==10*3*5
    sites=study_sites()
    targets={s['id'] for ss in sites.values() for s in ss}
    h=defaultdict(set)
    for row in stages:
        if int(row['detected']):
            h[(row['arm'],row['model'])].add(row['lesion'])
            h[(row['arm'],'any')].add(row['lesion'])
    output=[]
    for arm in arms:
        for model in (*models,'any'):
            old=h['baseline',model]; new=h[arm,model]
            pat=[r for r in counts if r['arm']==arm and r['model']==model]
            output.append(dict(arm=arm,model=model,target_hits=len(new&targets),total_hits=len(new),
                        target_gains='|'.join(sorted((new-old)&targets)),target_losses='|'.join(sorted((old-new)&targets)),
                        other_gains='|'.join(sorted(new-old-targets)),other_losses='|'.join(sorted(old-new-targets)),
                        unmatched_4=sum(int(r['fp']) for r in pat if r['case'] in sites) if pat else '',
                        unmatched_10=sum(int(r['fp']) for r in pat) if pat else ''))
    write('五组检出与报警.csv',output)
    write('逐例逐模型报警.csv',[dict(arm=r['arm'],case=r['case'],model=r['model'],matches=r['tp'],unmatched=r['fp']) for r in counts])
    refs=read(data/'blind-astra-v1/results/reference.csv')
    original={r['lesion']:r for r in read(prior/'evaluation/逐病灶归因.csv')}
    detail=[]
    for g in sorted((r for r in refs if r['lesion'] in targets),key=lambda r:r['lesion']):
        native=original[g['lesion']]
        assert not native['low'] and native['routine']
        row=dict(case=g['case'],lesion=g['lesion'],diagnosis=g['diagnosis'],raw_low=native['low'],paired_routine=native['routine'])
        for a in arms:row[a]='|'.join(m for m in models if g['lesion'] in h[a,m])
        detail.append(row)
    write('七处逐病灶命中.csv',detail)

def hu():
    refs={r['lesion']:r for r in read(data/'blind-astra-v1/results/reference.csv')}
    rows=[]
    for case,sites in study_sites().items():
        files={'low':data/'detectors-v1/ct'/f'{case}.nii','routine':data/'detectors-full-v1/ct'/f'{case}.nii',
               'baseline':prior/'generator'/f'{case}-baseline.nii.gz',
               **{a:root/'generator'/f'{case}-{a}.nii.gz' for a in arms[1:]},
               'mask':data/'feedback-study-v2/whole/organ'/f'{case}.nii.gz'}
        images={k:nib.load(f) for k,f in files.items()}
        old=images['low'];assert all(v.shape==old.shape and np.allclose(v.affine,old.affine,atol=.001) for v in images.values())
        vs={k:np.asarray(img.dataobj) for k,img in images.items()}
        xx,yy=np.ogrid[:old.shape[0],:old.shape[1]]
        for s in sites:
            r=float(refs[s['id']]['radius'])
            for place in ('target','sham'):
                x,y=(s['x'],s['y']) if place=='target' else (s['sham_x'],s['sham_y'])
                dr2=(xx-x)**2+(yy-y)**2
                core=dr2<=max(2,round(.55*r))**2
                ring=(dr2>=np.ceil(1.3*r)**2)&(dr2<=round(2.05*r)**2)
                for dz in s['planes']:
                    z=int(s['z'])+dz
                    bg=ring & (vs['mask'][:,:,z]>0)
                    row=dict(case=case,lesion=s['id'],place=place,offset=dz,ring_fraction=round(float(bg.sum()/ring.sum()),3))
                    for arm,volume in vs.items():
                        if arm=='mask':continue
                        a=volume[:,:,z]
                        row[arm+'_ring_minus_core_hu']=round(float(a[bg].mean()-a[core].mean()),3) if bg.any() else ''
                        if arm in arms[1:]:row[arm+'_changed_core']=int(np.count_nonzero(a[core]!=vs['baseline'][:,:,z][core]))
                    rows.append(row)
        del vs
    write('配对五层HU.csv',rows)

if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['hu']:hu()
    else:results()
