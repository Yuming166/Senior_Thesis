from pathlib import Path
import csv,json,itertools
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt

out=Path(__file__).resolve().parent
root=out.parents[1]
ct_dir=root/'detectors-v1/ct'
old_dir=root/'feedback-pilot-v1'
org_dir=root/'feedback-study-v2/whole/organ'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fp: return list(csv.DictReader(fp))
def write(p,records):
    with p.open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
def render(sx,sy,rng):
    xy=np.stack(np.meshgrid(np.arange(65)-32,np.arange(65)-32,indexing='ij'),axis=-1)*[sx,sy]
    gap=rng.uniform(5.8,11.2);theta=rng.uniform(-np.pi,np.pi)
    e=np.array([np.cos(theta),np.sin(theta)]);v=np.array([-e[1],e[0]])
    mid=rng.uniform(-2,2,size=2);mu=mid+np.array([-1,1])[:,None]*gap*e/2
    rad=rng.uniform(1.55,2.55,2)
    ratio=rng.uniform(.72,1.22,2)
    axes=rng.uniform(-np.pi,np.pi,2)
    amp0=rng.uniform(15,34);amp=amp0*rng.uniform(.78,1.16,2)
    rz=rng.uniform(2.35,4.6,2);z0=rng.uniform(-.65,.65,2)
    drift=rng.uniform(-.20,.20,(2,2))
    junction=rng.uniform(2.45,3.4);branch=rng.choice([-1,1])
    tangent=rng.uniform(-.8,.8)*e+rng.uniform(-.85,.85)*v
    splay=rng.uniform(.15,.55)
    def frame(z):
        centers=mu+drift*z
        amp_z=amp*np.exp(-.5*((z-z0)/rz)**2)
        def profile(cc,spread):
            parts=[]
            for h in range(2):
                dx,dy=np.moveaxis(xy-cc[h],-1,0)
                a,b=np.cos(axes[h]),np.sin(axes[h])
                parts.append(amp_z[h]*np.exp(-.5*(((a*dx+b*dy)/(rad[h]*spread))**2+((-b*dx+a*dy)/(rad[h]*ratio[h]*spread))**2)))
            return np.maximum(*parts)
        nodule=profile(centers,1)
        # Equal anatomy throughout the central acquired slab, not only z=0.
        if abs(z)<=1.5:return nodule,nodule
        depth=abs(z)-1.5
        if branch*z>0:
            u=min(1.,depth/(junction-1.5));u=u*u*(3.-2*u)
            anchor=mid+tangent*depth
            cc=(1-u)*centers+u*anchor
            spread=np.sqrt(1+u)
        else:
            cc=centers+tangent*.4*depth+np.array([-1,1])[:,None]*splay*depth*e
            spread=1
        vessel=profile(cc,spread)
        # Contrast mass matched per thin plane. Global darkening cannot indicate class.
        vessel*=nodule.sum()/vessel.sum()
        return nodule,vessel
    sig=np.zeros((2,3,65,65))
    for j,zc in enumerate([-2,0,2]):
        for d in np.arange(-1.375,1.5,.25):
            n,y=frame(zc+d)
            sig[0,j]-=n/12;sig[1,j]-=y/12
    assert np.array_equal(sig[0,1],sig[1,1])
    assert np.allclose(sig[0].sum((1,2)),sig[1].sum((1,2)),rtol=1e-8)
    return sig.astype('float32'),(32+mu/np.array([sx,sy])).astype('float32'),dict(中心距mm=round(gap,3),基础对比HU=round(amp0,3),分叉方向=int(branch),合流距中心层mm=round(junction,3),第一轴长mm=round(rad[0],3),第二轴长mm=round(rad[1],3))
def separation(g,other,spacing):
    if not len(other):return 1e4
    d=abs(np.array(other)-g)
    low=np.maximum(0,d*np.array(spacing)-np.array([65*spacing[0],65*spacing[1],7]))
    return np.linalg.norm(low,axis=1).min()
def main():
    old=read(old_dir/'sites.csv')
    clinical=read(root/'blind-astra-v1/results/reference.csv')
    cases=sorted({v['case'] for v in old});assert len(cases)==10
    allvol=[];truth=[];meta=[];rng_shape=np.random.default_rng(557121)
    for ci,c in enumerate(cases):
        rng=np.random.default_rng(102729+ci)
        im=nib.load(ct_dir/(c+'.nii'));mk=nib.load(org_dir/(c+'.nii.gz'))
        assert np.allclose(mk.affine,im.affine,atol=.001)
        mask=np.asarray(mk.dataobj)!=0
        ct=np.asanyarray(im.dataobj)
        sx,sy,dz=map(float,im.header.get_zooms()[:3]);assert abs(dz-2)<1e-3
        zs=np.asarray(json.loads((ct_dir/(c+'.json')).read_text())['z_mm'])
        prev=np.array([[int(r[k]) for k in ('x','y','k')] for r in old if r['case']==c])
        marks=[r for r in clinical if r['case']==c]
        cg=np.arange(65)-32
        disk=np.hypot(cg[:,None]*sx,cg[None,:]*sy)<=13
        plans=[[] for _ in range(4)]
        layer_ids=np.flatnonzero(mask.any(axis=(0,1)))
        for k in layer_ids:
            if k==0 or k==len(zs)-1:continue
            block=mask[:,:,k-1:k+2]; core=block.all(axis=2)
            if not core.any():continue
            # Use only the occupied bounding box, with a margin of 1 voxel for EDT.
            xs,ys=np.where(core);x0=max(0,min(xs)-1);y0=max(0,min(ys)-1)
            tissue=np.zeros_like(core)
            slices=np.s_[x0:min(core.shape[0],max(xs)+2),y0:min(core.shape[1],max(ys)+2)]
            tissue[slices]=distance_transform_edt(core[slices],sampling=(sx,sy))>13
            xy=np.argwhere(tissue[::4,::4])*4
            if not len(xy):continue
            x,y=xy.T
            ii=np.pad(block.sum(axis=2,dtype='int32').cumsum(axis=0).cumsum(axis=1),((1,0),(1,0)))
            keep=(x>=32)&(x+33<=ct.shape[0])&(y>=32)&(y+33<=ct.shape[1])
            xy=xy[keep];x,y=xy.T
            if not len(xy):continue
            frac=(ii[x+33,y+33]-ii[x-32,y+33]-ii[x+33,y-32]+ii[x-32,y-32])/(65*65*3)
            keep=frac>=.6
            for xx,yy,kk in prev:
                if abs(k-kk)*dz>7.5:continue
                dx=np.maximum(0,(abs(x-xx)-65)*sx)
                dy=np.maximum(0,(abs(y-yy)-65)*sy)
                keep&=np.hypot(dx,dy)>=.5
            for r in marks:
                if abs(float(r['z_mm'])-zs[k])>=max(12,float(r['radius'])*sx+4):continue
                dx=np.maximum(0,abs(x-float(r['x']))-32)*sx;dy=np.maximum(0,abs(y-float(r['y']))-32)*sy
                keep&=np.hypot(dx,dy)>=float(r['radius'])*sx+3
            xy=xy[keep]
            if not len(xy):continue
            # Optimize xy placement separately on physically disjoint z slabs.
            # Trying deterministic sweeps and a random order reduces wasted slivers.
            best=[]
            for order in [np.argsort(xy@direction,kind='stable') for direction in [[1,.03],[-1,.03],[.03,1],[.03,-1],[1,.6],[-1,.6],[.6,-1]]]+[rng.permutation(len(xy))]:
                queue=xy[order];taken=[]
                while len(queue):
                    pick=queue[0];taken.append([*pick,k])
                    dx=np.maximum(0,(abs(queue[:,0]-pick[0])-65)*sx)
                    dy=np.maximum(0,(abs(queue[:,1]-pick[1])-65)*sy)
                    queue=queue[np.hypot(dx,dy)>=.5]
                if len(taken)>len(best):best=taken
            plans[k%4].extend(best)
        # Only one z offset is used per patient. Simulated shapes and outcomes
        # are generated after the geometric packing is frozen.
        candidates=max(plans,key=len)
        acquired=[]; rows=[]
        for j in rng.permutation(len(candidates)):
            g=np.array(candidates[j]);x,y,k=g
            d_old=separation(g,prev,(sx,sy,dz))
            sl=np.s_[x-32:x+33,y-32:y+33,k-1:k+2]
            m=mask[sl];frac=m.mean(); assert frac>=.60 and m[disk,:].all() and d_old>=.5
            a=ct[sl].transpose(2,0,1).astype('float32')
            med=np.median(a[:,16:49,16:49])
            if not 25<=med<=215:continue
            site=c+'-new'+str(len(acquired)+1).zfill(2)
            sig,pts,shape=render(sx,sy,rng_shape)
            allvol.append(np.stack([a,a+sig[0],a+sig[1]]));truth.append(pts)
            acquired.append(g.copy());rows.append(dict(case=c,site=site,x=int(x),y=int(y),k=int(k),z_mm=zs[k],sx=sx,sy=sy,肝内比例=round(frac,5),低剂量局部中位HU=float(med),最近旧图块外缘距离mm=round(float(d_old),3),**shape))
            if len(acquired)==24:break
        assert len(acquired)==24,(c,len(acquired))
        for j,row in enumerate(rows):
            row['最近本轮其他图块外缘距离mm']=round(float(separation(acquired[j],np.delete(np.array(acquired),j,axis=0),(sx,sy,dz))),3)
        meta.extend(rows);print(c,len(acquired),flush=True)
    x=np.array(allvol,dtype='float32')
    kwargs={k:np.array([r[k] for r in meta]) for k in ['case','site','sx','sy','x','y','k']}
    kwargs['sx']=kwargs['sx'].astype('float32');kwargs['sy']=kwargs['sy'].astype('float32')
    assert x.shape==(240,3,3,65,65)
    assert np.array_equal(x[:,1,1],x[:,2,1])
    assert np.isfinite(x).all()
    write(out/'位置与形态.csv',meta)
    dest=out/'scenes.partial.npz'
    np.savez_compressed(dest,vols=x,xy_truth=np.array(truth),conditions=np.array(['empty','nodules','vessel']),**kwargs)
    dest.replace(out/'scenes.npz')
    print(x.shape,x.nbytes,flush=True)
if __name__=='__main__':main()
