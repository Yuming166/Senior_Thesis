"""Independent patientwise pairing, coordinates and local mask audit."""
from pathlib import Path
import csv,json,math,itertools,sys
import numpy as np
import nibabel as nib
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import label, find_objects

S=Path('/mnt/data/ymgao/aapm-2016/hu-contour-seven-v2')
D=S.parent
old=D/'hu-agent-paired-v3'
oracle=D/'hu-oracle-seven-v1'
O=S/'audit'
models=['clip_universal','liver_lesions','liver_vessels']
arms=['baseline','old','uniform','adaptive']
sites={k:v for k,v in json.loads((oracle/'sites/sites.json').read_text())['cases'].items() if v}
targets={p['id'] for li in sites.values() for p in li}
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    if not rows:return
    with (O/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def mp(arm,mod):return (old if arm=='baseline' else S)/'cad'/'runs'/arm/mod
def gpath(arm,case):return (old if arm=='baseline' else S)/'generator'/f'{case}-{arm}.nii.gz'
gold=read(D/'blind-astra-v1/results/reference.csv')
refs={s['lesion']:s for s in gold}
def error(row,x,y,z,sx,sy):
    u=(float(row['x'])-float(x))*float(sx)
    v=(float(row['y'])-float(y))*float(sy)
    w=abs(float(row['z_mm'])-float(z))
    return math.hypot(u,v),w

def calc(arm,mod):
    path=mp(arm,mod)/'candidates.csv'
    if not path.is_file():return None
    candidates=read(path)
    result={}
    for case in sorted(set(r['case'] for r in gold)):
        patients=[r for r in candidates if r['case']==case]
        gt=[r for r in gold if r['case']==case]
        costs=np.full((len(gt),len(patients)),1e6)
        for i,g in enumerate(gt):
            radius=float(g['radius'])*float(g['sx']);ax=min(8.,max(3.,radius))
            for j,p in enumerate(patients):
                xy,dz=error(p,g['x'],g['y'],g['z_mm'],g['sx'],g['sy'])
                if xy<=radius and dz<=ax:costs[i,j]=math.hypot(xy/radius,dz/ax)
        for i,j in zip(*linear_sum_assignment(costs)):
            if costs[i,j]<1e5:result[candidates.index(patients[j])]=gt[i]['lesion']
    hits=set(result.values())
    seen={v:candidates[k] for k,v in result.items()}
    loc=[]
    for k,r in enumerate(candidates):
        labelname=result.get(k,'')
        if labelname:
            g=refs[labelname];xy,dz=error(r,g['x'],g['y'],g['z_mm'],g['sx'],g['sy'])
            loc.append(dict(arm=arm,model=mod,lesion=labelname,id=r['candidate'],xy=xy,z=dz,d=math.hypot(xy,dz)))
    FP=[r for k,r in enumerate(candidates) if k not in result]
    bg=[]
    for case,marks in sites.items():
        for s in marks:
            lid=s['id'];g=refs[lid]
            para=min(max(float(s['radius_mm']),3.),8.)
            for c in FP:
                if c['case']!=case:continue
                xy,dz=error(c,s['sham_x'],s['sham_y'],g['z_mm'],g['sx'],g['sy'])
                if xy<=s['radius_mm']+1e-6 and dz<=max(4.,para):
                    bg.append(dict(arm=arm,model=mod,pair=lid,candidate=c['candidate'],xy=xy,z=dz,layer5=(dz<=4.00001),matchwide=(dz<=para)))
    recorded_file=(old if arm=='baseline' else S)/'cad/results/scored_candidates.csv'
    if recorded_file.is_file():
        original={r['candidate']:r['matched_lesion'] for r in read(recorded_file) if r['model']==mod and r['arm']==arm}
        actual={c['candidate']:result.get(k,'') for k,c in enumerate(candidates)}
        assert actual==original
    return dict(hits=hits,fp=len(FP),loc=loc,bg=bg,
                candidates={r['candidate']:result.get(k,'') for k,r in enumerate(candidates)})
def tables():
    info={}
    loc=[];bg=[]
    for arm,mod in itertools.product(arms,models):
        v=calc(arm,mod)
        if v:
            info[arm,mod]=v;loc.extend(v['loc']);bg.extend(v['bg'])
            print(arm,mod,len(v['hits']),v['fp'],sorted(v['hits']&targets),
                  [(r['pair'],r['layer5'],r['matchwide']) for r in v['bg']])
    for arm in arms:
        if len([m for m in models if (arm,m) in info])==3:
            h=set.union(*(info[arm,m]['hits'] for m in models))
            print(arm,'union',len(h),sorted(h&targets))
            l=[r for r in info[arm,'clip_universal']['loc'] if r['lesion'] in targets]
            print(arm,'CLIP',[(r['lesion'],round(r['xy'],3),r['z'],round(r['d'],3)) for r in l], 'median',np.median([r['d'] for r in l]))
    save('independent_localizations.csv',loc)
    save('independent_background_candidates.csv',bg)
    return info

def context():
    dec=json.loads((S/'blind/decoded_actions.json').read_text())['cases']
    vals=[]
    for case,marks in sites.items():
        arms_vol={a:np.asarray(nib.load(gpath(a,case)).dataobj) for a in arms}
        x,y=np.ogrid[:arms_vol['old'].shape[0],:arms_vol['old'].shape[1]]
        actions={(r['id'],r['place']):r['action'] for r in dec[case]}
        for s in marks:
            g=refs[s['id']];sx,sy=map(float,(g['sx'],g['sy']))
            for place in ('target','sham'):
                cx,cy=(s['x'],s['y']) if place=='target' else (s['sham_x'],s['sham_y'])
                circle=(sx*(x-cx))**2+(sy*(y-cy))**2<=s['radius_mm']**2
                px,py=np.nonzero(circle)
                roi={a:np.concatenate([v[px,py,s['z']+off] for off in s['planes']]) for a,v in arms_vol.items()}
                target={'base':'baseline','old':'old','new':'uniform'}[actions[s['id'],place]]
                vals.append(dict(case=case,lesion=s['id'],place=place,choice=target,n_vox=roi['adaptive'].size,
                                 n_local_difference_same_choice=int(np.sum(roi['adaptive']!=roi[target])),
                                 max_difference=int(np.abs(roi['adaptive'].astype(int)-roi[target]).max()),
                                 n_uniform_difference_baseline=int(np.sum(roi['uniform']!=roi['baseline']))))
        del arms_vol
    save('context_mixed_vs_same_policy.csv',vals)
    print('adaptive_vs_same_action',vals)

if __name__=='__main__':
    tables()
    if 'context' in sys.argv:context()
