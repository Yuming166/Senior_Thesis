from pathlib import Path
import argparse, hashlib, json
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

from verify import ROOT, OUT, INPUT, MASKS

CFG=json.loads((OUT/'proposal_config.json').read_text())
DIGEST=hashlib.sha256((OUT/'proposal_config.json').read_bytes()).hexdigest()
if DIGEST != (OUT/'proposal_config.sha256').read_text().split()[0]: raise RuntimeError('configuration changed')
PROFILES=('low','high','mixed')

def num(x):
    return round(float(x),3) if np.isfinite(x) else None

def atomic_json(data,path):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)

def grid(ct,mask,spacing):
    stride=np.array([max(1,round(CFG['nomination_spacing_xy_target_mm']/s)) for s in spacing[:2]]+[1])
    bbox=np.array([np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j!=i)))[[0,-1]] for i in range(3)])
    start=np.maximum(0,bbox[:,0]-4*stride)
    stop=np.minimum(ct.shape,bbox[:,1]+4*stride+1)
    extent=tuple(slice(a,b,c) for a,b,c in zip(start,stop,stride))
    small_mask=mask[extent].astype(np.float32)
    # Average only in-liver HU in small x/y neighborhoods before coarsening.
    local=tuple(slice(a,b) for a,b in zip(start,stop))
    crop_mask=mask[local].astype(np.float32)
    native=np.clip(ct[local],*CFG['winsor_for_nomination_only_hu']).astype(np.float32)
    sig=np.r_[np.maximum((stride[:2]-1)*0.5,0),0]
    integr=ndi.gaussian_filter(native*crop_mask,sig,mode='constant')
    weight=ndi.gaussian_filter(crop_mask,sig,mode='constant')
    take=tuple(slice(None,None,c) for c in stride)
    hu=(integr[take]/np.maximum(weight[take],1.e-5)).astype(np.float32)
    return hu,small_mask,start,stride,bbox

def smooth(a,mm,step):
    return ndi.gaussian_filter(a,np.maximum(mm/step,0.28),mode='constant',truncate=3)

def coarse_peaks(score,mask,step,radius):
    local=ndi.maximum_filter(score,size=tuple(int(max(1,round(0.6*radius/s)))*2+1 for s in step),mode='constant',cval=-1000)
    idx=np.array(np.where(mask & (score==local) & (score>0.01))).T
    if len(idx)==0: return []
    values=score[tuple(idx.T)]
    ordered=np.argsort(-values,kind='stable')
    seen=set(ordered[:CFG['global_peaks']].tolist())
    counts={}
    for j in ordered:
        cell=tuple(np.minimum([5,5,3],np.floor(idx[j]/np.array(score.shape)*[6,6,4]).astype(int)))
        if counts.get(cell,0)<CFG['coarse_cell_peaks']:
            seen.add(int(j));counts[cell]=counts.get(cell,0)+1
    # Preserve high global scores and add peaks from distinct cells even at low contrast.
    keep=list(ordered[:30])
    taken={tuple(np.minimum([5,5,3],np.floor(idx[j]/np.array(score.shape)*[6,6,4]).astype(int))) for j in keep}
    for j in ordered:
        if j not in seen:continue
        cell=tuple(np.minimum([5,5,3],np.floor(idx[j]/np.array(score.shape)*[6,6,4]).astype(int)))
        if cell not in taken:
            taken.add(cell);keep.append(j)
        if len(keep)>=CFG['refine_top_per_class_scale']:break
    return [(idx[j],float(values[j])) for j in keep]

def coarse_pool(hu,mask,step):
    pool=[]
    weighted=hu*mask
    base_weight=smooth(mask,1.8,step)
    base=smooth(weighted,1.8,step)/np.maximum(base_weight,1.e-5)
    residual=(hu-base)**2*mask
    noise=np.sqrt(np.maximum(smooth(residual,7,step)/np.maximum(smooth(mask,7,step),0.001),0))
    denom=np.sqrt(noise**2+CFG['noise_denominator_floor_hu']**2)
    for radius in CFG['scales_mm']:
        s1=CFG['center_kernel_sigma_radius']*radius
        s2=CFG['background_kernel_sigma_radius']*radius
        wc=smooth(mask,s1,step)
        wo=smooth(mask,s2,step)
        hc=smooth(weighted,s1,step)
        ho=smooth(weighted,s2,step)
        ratio=(s1/s2)**3
        wr=wo-ratio*wc
        ring=(ho-ratio*hc)/np.maximum(wr,0.001)
        center=hc/np.maximum(wc,0.001)
        delta=center-ring
        quality=(.25+.75*np.minimum(1,wc))*(.4+.6*np.minimum(1,wr/(1-ratio)))
        inside=mask.astype(bool)
        width=tuple(2*max(1,round(.64*radius/s))+1 for s in step)
        low=ndi.minimum_filter(np.where(inside,base,400.0).astype(np.float32),size=width)
        high=ndi.maximum_filter(np.where(inside,base,-400.0).astype(np.float32),size=width)
        spread=np.minimum(np.maximum(ring-low,0),np.maximum(high-ring,0))
        for profile,response in zip(PROFILES,[-delta,delta,spread]):
            score=(response/denom)*quality
            score[~inside]=-1000
            pool.extend((p,radius,profile,v) for p,v in coarse_peaks(score,inside,step,radius))
    return pool,base

def disk(x,y,r,spacing,shape):
    sx,sy=spacing[:2]
    xx=np.arange(max(0,x-int(np.ceil(2.36*r/sx))),min(shape[0],x+int(np.ceil(2.36*r/sx))+1))
    yy=np.arange(max(0,y-int(np.ceil(2.36*r/sy))),min(shape[1],y+int(np.ceil(2.36*r/sy))+1))
    dx=(xx[:,None]-x)*sx
    dy=(yy[None,:]-y)*sy
    rr=dx**2+dy**2
    core=rr<=r*r
    ring=(rr>=(r*1.45)**2)&(rr<=(r*2.35)**2)
    return (slice(xx[0],xx[-1]+1),slice(yy[0],yy[-1]+1)),core,ring

def layer_evidence(ct,mask,xyz,r,spacing):
    x,y,z=map(int,xyz)
    area=float(spacing[0]*spacing[1])
    crop,core,ring=disk(x,y,r,spacing,ct.shape)
    rows=[]
    for offset in CFG['layers']:
        iz=z+offset
        row=dict(offset=offset,z=iz,separation_mm=num(offset*spacing[2]))
        if iz<0 or iz>=ct.shape[2]:
            row.update(available=False,weight=0,reason='outside volume',core_mean_hu=None,ring_mean_hu=None,difference_hu=None,noise_hu=None,ring_area_mm2=0)
            rows.append(row);continue
        vol=ct[crop+(iz,)]
        inside=mask[crop+(iz,)]
        a=vol[core&inside];b=vol[ring&inside]
        cf=len(a)/core.sum();rf=len(b)/ring.sum()
        available=len(a)>=4 and len(b)>=4
        # Sample coverage and HU heterogeneity are separate; never convert these into lesion categories.
        row.update(available=bool(available),core_pixels=len(a),ring_pixels=len(b),core_fraction=num(cf),ring_fraction=num(rf),core_area_mm2=num(len(a)*area),ring_area_mm2=num(len(b)*area),weight=num(np.sqrt(cf*rf)) if available else 0,
                   thin_or_partial_ring=bool(rf<.55 or len(b)<15),partial_core=bool(cf<.65))
        if available:
            cm=a.mean();bm=b.mean();delta=cm-bm
            aq=np.percentile(a,[15,50,85]);bmed=np.median(b)
            mad=1.4826*np.median(np.abs(b.astype(np.float32)-bmed))
            row.update(core_mean_hu=num(cm),ring_mean_hu=num(bm),difference_hu=num(delta),direction='lower' if delta<0 else ('higher' if delta>0 else 'equal'),noise_hu=num(mad),ring_sd_hu=num(b.std()),core_q15_hu=num(aq[0]),core_median_hu=num(aq[1]),core_q85_hu=num(aq[2]),ring_median_hu=num(bmed))
        else:
            row.update(core_mean_hu=None,ring_mean_hu=None,difference_hu=None,noise_hu=None,direction=None,reason='insufficient in-liver sample')
        rows.append(row)
    return rows

def morphology(base,mask,point,r,step,profile,center_row):
    span=np.ceil(2.45*r/step).astype(int)
    lo=np.maximum(0,point-span); hi=np.minimum(base.shape,point+span+1)
    crop=tuple(slice(i,j) for i,j in zip(lo,hi))
    organ=mask[crop].astype(bool)
    a=base[crop]
    center=point-lo
    dxyz=np.ogrid[tuple(slice(int(lo[i]-point[i]),int(hi[i]-point[i])) for i in range(3))]
    rd=np.sqrt(sum((d*s)**2 for d,s in zip(dxyz,step)))
    within=(rd<r)&organ
    if not within.any():return dict(shape_available=False)
    background=center_row['ring_median_hu']
    sign=-1 if profile=='low' else 1
    if profile=='mixed':
        neg=background-np.percentile(a[within],15);pos=np.percentile(a[within],85)-background
        sign=-1 if neg>pos else 1
    contrast=sign*(a-background)
    reference=max(2,float(np.percentile(contrast[within],70)))
    active=(contrast>.48*reference)&organ&(rd<=2.35*r)
    labels,_=ndi.label(active,structure=ndi.generate_binary_structure(3,2))
    overlap=labels[within & active]
    if len(overlap)<4:return dict(shape_available=False)
    idx=np.argmax(np.bincount(overlap)[1:])+1
    idx_xyz=np.array(np.where(labels==idx)).T
    if len(idx_xyz)<4:return dict(shape_available=False)
    q=(idx_xyz-center)*step
    ev=np.linalg.eigvalsh(np.cov(q.T))
    elong=np.sqrt((ev[-1]+np.min(step)**2/12)/(max(0,ev[1])+np.min(step)**2/12))
    far=(np.linalg.norm(q,axis=1)>1.68*r)
    extension=float(far.mean())
    return dict(shape_available=True,elongation_long_to_middle=num(elong),fraction_component_beyond_1p68r=num(extension),component_volume_mm3=num(len(idx_xyz)*np.prod(step)),shape_polarity='low' if sign<0 else 'high')

def refine(case,ct,mask,spacing,base,smallmask,origin,stride,bbox,dist,point,rad,profile,coarse):
    xyz=point*stride+origin
    layers=layer_evidence(ct,mask,xyz,rad,spacing)
    center=layers[2]
    if not center['available']:return None
    good=[p for p in layers if p['available']]
    d=np.array([p['difference_hu'] for p in good]);w=np.array([p['weight'] for p in good])
    n=np.array([p['noise_hu'] for p in good])
    signal=(-1 if profile=='low' else 1)*d
    if profile=='mixed':
        # Both tails must extend beyond local background. Subtract part of the background noise so noisy parenchyma does not dominate.
        signal=np.array([min(p['ring_median_hu']-p['core_q15_hu'],p['core_q85_hu']-p['ring_median_hu'])-.65*p['noise_hu'] for p in good])
    scaled=signal/np.sqrt(6*6+n*n)
    strength=np.average(scaled,weights=w)
    support=np.average(np.clip(scaled,-1,1),weights=w)
    shape=morphology(base,smallmask,point,rad,spacing*stride,profile,center)
    elong=shape.get('elongation_long_to_middle',1.4)
    extension=shape.get('fraction_component_beyond_1p68r',.2)
    penalty=1/(1+.42*max(elong-1.4,0)+1.5*extension)
    coverage=(.35+.65*np.mean(w))
    signal_score=(.40*np.log1p(max(0,coarse))+.60*np.log1p(max(0,strength)))*(.65+.35*np.clip(support,0,1))*penalty*coverage
    # A single high score can be caused by contiguous hilum or a cap of adjacent anatomy. It remains eligible with an explicit geometry flag.
    pos=(xyz-bbox[:,0])/np.maximum(1,bbox[:,1]-bbox[:,0])
    boundary=float(dist[tuple(point)])
    ctx=dict(liver_surface_distance_approx_mm=num(boundary),near_liver_surface=bool(boundary<1.45*rad),normalized_bbox_R_to_L=num(pos[0]),normalized_bbox_A_to_P=num(pos[1]),normalized_bbox_I_to_S=num(pos[2]), **shape)
    ctx['possible_elongated_structure']=bool(elong>1.9 or extension>.52)
    ctx['partial_ring_any_plane']=any(p.get('thin_or_partial_ring',True) for p in layers)
    ctx['partial_core_any_plane']=any(p.get('partial_core',True) for p in layers)
    return dict(patient=case,xyz=xyz.tolist(),native_xyz=xyz.tolist(),radius_mm=rad,proposal_profile=profile,proposal_rank_score=num(signal_score),
        coarse_rank_score=num(coarse),mean_contrast_to_noise=num(strength),available_layers=len(good),layers_same_sign_as_center=int(np.sum(np.sign(d)==np.sign(center['difference_hu']))),
        layers=layers,context=ctx)

def select(rows):
    rows.sort(key=lambda r:-r['proposal_rank_score'])
    chosen=[]
    def suppress(row,other,spacing):
        return np.linalg.norm((np.asarray(row['xyz'])-other['xyz'])*spacing)<max(10,1.02*(row['radius_mm']+other['radius_mm']))
    return rows

def pick(rows,spacing):
    available=select(rows)
    chosen=[]
    for wanted in CFG['selection_slots']:
        pool=[r for r in available if wanted=='any' or r['proposal_profile']==wanted] or available
        if not pool:break
        def value(row):
            d=[np.linalg.norm((np.array(row['xyz'])-c['xyz'])*spacing) for c in chosen]
            n=sum(max(0,1-v/45) for v in d)
            scales=sum(c['radius_mm']==row['radius_mm'] for c in chosen)
            return row['proposal_rank_score']/(1+.7*n+.07*scales)
        winner=max(pool,key=value)
        chosen.append(winner)
        available=[r for r in available if np.linalg.norm((np.array(r['xyz'])-winner['xyz'])*spacing)>=max(10,1.02*(r['radius_mm']+winner['radius_mm']))]
    for j,row in enumerate(chosen,1):
        row['candidate_id']=f"{row['patient']}-C{j:02d}"
    return chosen

def work(pat):
    from render import render
    inp=INPUT/(pat+'.nii')
    img=nib.load(inp);ct=np.asanyarray(img.dataobj)
    mask=np.asanyarray(nib.load(MASKS/(pat+'.nii.gz')).dataobj).astype(bool)
    spacing=np.array(img.header.get_zooms(),dtype=float)
    hu,smallmask,origin,stride,bbox=grid(ct,mask,spacing)
    pool,base=coarse_pool(hu,smallmask,spacing*stride)
    dist=ndi.distance_transform_edt(smallmask,sampling=spacing*stride)
    rows=[]
    for point,rad,profile,score in pool:
        row=refine(pat,ct,mask,spacing,base,smallmask,origin,stride,bbox,dist,point,rad,profile,score)
        if row is not None:rows.append(row)
    chosen=pick(rows,spacing)
    reference=num(np.median(ct[mask]))
    for row in chosen:row['context']['whole_liver_median_hu']=reference
    record=dict(patient=pat,config_sha256=DIGEST,native_shape=list(img.shape),spacing_mm=spacing.tolist(),native_grid='0-based x=DICOM column, y=DICOM row, z=increasing superior; x and y increase toward patient left and posterior',refined_proposals=len(rows),candidates=chosen,images=[f'montages/{pat}_p{n}.jpg' for n in (1,2,3)])
    render(record,ct,mask)
    atomic_json(record,OUT/'cases'/(pat+'.json'))
    print(pat,len(chosen),len(rows),flush=True)
    return pat

def aggregate():
    records=[json.loads(p.read_text()) for p in sorted((OUT/'cases').glob('L*.json'))]
    assert len(records)==10 and all(len(rec['candidates'])==18 for rec in records)
    atomic_json(dict(version=CFG['version'],config_sha256=DIGEST,reference='raw quarter-dose HU; candidate proposals for blind research reading',cases=records),OUT/'evidence.json')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=5);parser.add_argument('--patient',action='append');args=parser.parse_args()
    verified=json.loads((OUT/'input_verification.json').read_text())
    pats=args.patient or [r['patient'] for r in verified]
    with ProcessPoolExecutor(args.jobs) as ex:
        futures=[ex.submit(work,p) for p in pats if not (OUT/'cases'/(p+'.json')).exists()]
        for f in as_completed(futures):f.result()
    if not args.patient:aggregate()
