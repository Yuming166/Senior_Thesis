"""Post-lock spatial audit against original volumes and frozen lesion location tolerances."""
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

OUT=Path(__file__).resolve().parent
STUDY=OUT.parent
DATA=STUDY.parent
PREV=DATA/'hu-toporeview-seven-v2'
refs_path=DATA/'blind-astra-v1/results/reference.csv'

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(name,rows):
    rows=list(rows)
    if not rows:
        return
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def load(p):
    return json.loads(p.read_text())

def coords(case,lid):
    r=next(r for r in read(refs_path) if r['lesion']==lid and r['case']==case)
    zs=load(DATA/'detectors-v1/ct'/f'{case}.json')['z_mm']
    return np.array([int(r['x']),int(r['y']),zs.index(float(r['z_mm']))],int)

def parse_tuple(s):
    if isinstance(s,list):
        return np.array(s,int)
    return np.array([int(x) for x in s.strip().split(',')],int)

def hypotheses(seed1,seed2,scale):
    lids=['L291_3','L291_1']
    notes=[]
    cost=np.full((2,2),1e4)
    refs={r['lesion']:r for r in read(refs_path)}
    for i,s in enumerate((seed1,seed2)):
        for j,lid in enumerate(lids):
            d=(s-coords('L291',lid))*scale
            xy=float(np.linalg.norm(d[:2]))
            axial=abs(float(d[2]))
            lim=float(refs[lid]['radius'])*scale[0]
            zlim=float(np.clip(lim,3,8))
            ok=xy<=lim and axial<=zlim
            if ok:
                cost[i,j]=float(np.hypot(xy/lim,axial/zlim))
            notes.append(dict(seed=['P','Q'][i],official=lid,xy_mm=round(xy,3),axial_mm=round(axial,3),
                              dist3_mm=round(float(np.linalg.norm(d)),3),within=int(ok),accept_xy_mm=round(lim,3),accept_z_mm=round(zlim,3)))
    ii,jj=linear_sum_assignment(cost)
    match={int(i):lids[int(j)] for i,j in zip(ii,jj) if cost[i,j]<100}
    for d in notes:
        d['assigned_to']=match.get(['P','Q'].index(d['seed']),'')
        d['both_within']=int(len(match)==2)
    return notes

def locked():
    assert (STUDY/'blind/decision_lock.json').is_file() and (STUDY/'blind/decoded_actions.json').is_file()
    b=STUDY/'blind'
    record=load(b/'decision_lock.json')
    for name,key in [('locked_decisions.json','decision_sha256'),('locked_observations.json','observations_sha256'),('admin/materials.json','materials_sha256'),('admin/map.json','map_sha256')]:
        assert hashlib.sha256((b/name).read_bytes()).hexdigest()==record[key]
    assert load(b/'decoded_actions.json')['decision_sha256']==record['decision_sha256']
    manifest=load(b/'admin/materials.json')
    assert hashlib.sha256((b/'admin/source_hashes.json').read_bytes()).hexdigest()==manifest['source_hashes_sha256']
    expected=load(b/'admin/source_hashes.json')['admin_coordinates']
    assert hashlib.sha256((b/'admin/coordinates.json').read_bytes()).hexdigest()==expected

class Vessels:
    def __init__(self,case):
        aux=STUDY/'aux_model'
        m=nib.load(aux/f'{case}-vessel.nii.gz')
        p=nib.load(aux/f'{case}-prob.nii.gz')
        ref=nib.load(DATA/'detectors-v1/ct'/f'{case}.nii')
        assert m.shape==p.shape==ref.shape
        assert np.allclose(m.affine,ref.affine) and np.allclose(p.affine,ref.affine)
        self.spacing=np.array(ref.header.get_zooms()[:3],float)
        self.mask=np.asanyarray(m.dataobj)>0
        self.prob=np.asanyarray(p.dataobj)
        inds=np.column_stack(np.where(self.mask))
        self.tree=cKDTree(inds*self.spacing) if len(inds) else None
        organ=nib.load(DATA/'feedback-study-v2/whole/organ'/f'{case}.nii.gz')
        assert organ.shape==ref.shape and np.allclose(organ.affine,ref.affine)
        self.liver=np.asanyarray(organ.dataobj)>0
        self.case=case

    def sample(self,x):
        p=tuple(x)
        pred=self.mask[p]
        radius=3.0
        span=np.ceil(radius/self.spacing).astype(int)
        n=np.mgrid[tuple(slice(-k,k+1) for k in span)].reshape(3,-1).T
        n=n[np.linalg.norm(n*self.spacing,axis=1)<=radius]+x
        ind=tuple(n.T)
        prob=np.asarray(self.prob[ind],float)
        assert prob.min()>=-1e-6 and prob.max()<=1.00001
        near=float(self.tree.query(x*self.spacing)[0]) if self.tree else float('inf')
        local_dist=self.tree.query(n*self.spacing)[0] if self.tree else np.full(len(n),np.inf)
        band=~self.mask[ind]&((prob>=.2)|(local_dist<=1.5))
        center_band=bool(not pred and (self.prob[p]>=.2 or near<=1.5))
        eligible=self.liver[ind]&~self.mask[ind]&~band
        return dict(hard_at_point=int(pred),uncertain_band_at_point=int(center_band),
                    tissue_domain_at_point=int(self.liver[p] and not pred and not center_band),
                    n_liver_sphere3=int(self.liver[ind].sum()),n_uncertain_sphere3=int(band.sum()),
                    n_liver_nonvessel_sphere3=int(eligible.sum()),vessel_probability=round(float(self.prob[p]),5),
                    dist_to_nearest_mask_voxel_mm=round(float(self.tree.query(x*self.spacing)[0]),3) if self.tree else None,
                    n_sphere3=len(n),mask_n_sphere3=int(self.mask[ind].sum()),
                    mask_fraction_sphere3=round(float(self.mask[ind].mean()),4),
                    prob_mean_sphere3=round(float(prob.mean()),4),prob_max_sphere3=round(float(prob.max()),4))

def official_masks():
    locked()
    rr=[]
    for case,items in [('L067',['L067_4']),('L291',['L291_3','L291_1','L291_5'])]:
        v=Vessels(case)
        for lid in items:
            center=coords(case,lid)
            rr.append(dict(case=case,reference=lid,x=center[0],y=center[1],z=center[2],**v.sample(center)))
    write('官方中心及三毫米邻域的血管覆盖.csv',rr)
    return rr

def old():
    locked()
    case='L291'
    center=coords(case,'L291_3')
    old_rows=read(PREV/'pair_audit/双灶假设种子与标注几何距离.csv')
    v=Vessels(case)
    rows=[]; seen=set()
    for r in old_rows:
        k=(r['pair'],r['seed'])
        if k in seen:continue
        seen.add(k)
        offset=parse_tuple(r['relative_zyx'])
        absolute=center+offset[::-1]
        rows.append(dict(pair=k[0],seed=k[1],old_primary=int(k[0]=='high_nearz'),relative_zyx=r['relative_zyx'],**v.sample(absolute)))
    write('上轮盲读种子与本轮血管覆盖.csv',rows)
    return rows
