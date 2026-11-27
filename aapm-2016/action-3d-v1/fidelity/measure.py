from pathlib import Path
import csv
import numpy as np
import nibabel as nib

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
DATA=BASE.parent
PREV=DATA/'action-evidence-v2'
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_anchors():
    with np.load(PREV/'data/scenes.npz') as f:
        d={k:f[k] for k in ('case','site','x','y','k','sx','sy','vols','xy_truth','conditions')}
    clean=[]
    for case in np.unique(d['case']):
        idx=np.flatnonzero(d['case']==case)
        hi=nib.load(DATA/f'detectors-full-v1/ct/{case}.nii')
        low=nib.load(DATA/f'detectors-v1/ct/{case}.nii')
        assert hi.shape==low.shape and np.allclose(hi.affine,low.affine,atol=.001)
        for i in idx:
            x,y,k=map(int,[d['x'][i],d['y'][i],d['k'][i]])
            roi=(slice(x-32,x+33),slice(y-32,y+33),k)
            assert np.array_equal(d['vols'][i,0,1],np.asarray(low.dataobj[roi]))
            clean.append((i,np.asarray(hi.dataobj[roi],dtype=np.float32)))
    hi=np.stack([img for i,img in sorted(clean,key=lambda t:t[0])])
    targets=hi[:,None]+(d['vols'][:,:,1]-d['vols'][:,:1,1])
    assert np.array_equal(targets[:,1],targets[:,2])
    return d,targets
def run():
    d,targets=load_anchors()
    old=np.load(PREV/'render/images.npy',mmap_mode='r')
    imgs={'standard':old[:,:,0],'old':old[:,:,1]}
    for mode in ('matched','wrong','center','twin'):
        p=BASE/f'render/{mode}/images.npy'
        if p.exists():
            z=np.load(p,mmap_mode='r')
            assert z.shape==old.shape,(p,z.shape)
            # Same frozen checkpoint, same random sample and geometry.
            assert np.max(np.abs(z[:,:,0]-old[:,:,0])) < .1
            imgs[mode]=z[:,:,1]
    assert all(a in imgs for a in ('matched','wrong','center'))
    gx,gy=np.mgrid[:65,:65]
    rows=[]
    for i,s in enumerate(d['site']):
        sx,sy=d['sx'][i],d['sy'][i]
        mask=np.hypot(sx*(gx-32),sy*(gy-32))<=12
        p,q=d['xy_truth'][i]
        distance=lambda p:np.hypot((gx-p[0])*sx,(gy-p[1])*sy)
        ds=[distance(p),distance(q)]
        cores=[rd<=2 for rd in ds]
        rings=[(rd>=4)&(rd<=6)&(ds[1-j]>3) for j,rd in enumerate(ds)]
        def contrast(image):
            return np.array([image[c].mean()-image[r].mean() for c,r in zip(cores,rings)])
        for name,frames in imgs.items():
            seen=frames[i]
            delta=np.abs(seen[1]-seen[2])
            for j,cond in enumerate(d['conditions']):
                diff=(seen[j]-targets[i,j])[mask]
                dec=(np.abs(seen[j]-imgs['standard'][i,j]))[mask]
                rows.append(dict(case=d['case'][i],site=s,mode=name,condition=cond,roi_mae=np.abs(diff).mean(),
                    roi_rmse=np.sqrt((diff**2).mean()),contrast_mae=np.abs(contrast(seen[j])-contrast(targets[i,j])).mean(),
                    edit_abs_mean=dec.mean(),edit_abs_q95=np.quantile(dec,.95),world_diff_abs_mean=delta[mask].mean(),
                    world_diff_q95=np.quantile(delta[mask],.95),world_diff_cores=delta[cores[0]|cores[1]].mean()))
    save('逐位置保真.csv',rows)
    fields=list(rows[0])[4:]
    patients=np.unique(d['case'])
    means={}
    for mode in imgs:
        for cond in d['conditions']:
            means[mode,cond]=np.array([[np.mean([r[k] for r in rows if r['case']==ca and r['mode']==mode and r['condition']==cond]) for k in fields] for ca in patients])
    summary=[]; compare=[]
    draws=np.random.default_rng(7611).integers(0,len(patients),(5000,len(patients)))
    for (mode,cond),arr in means.items():
        summary.append(dict(mode=mode,condition=cond,**dict(zip(fields,np.round(arr.mean(0),5)))))
        if mode=='matched':
            for base in imgs:
                if base==mode:continue
                diff=arr-means[base,cond]
                lo,hi=np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
                for j,k in enumerate(fields):
                    compare.append(dict(comparison=mode+'-'+base,condition=cond,metric=k,difference=round(diff[:,j].mean(),5),low=round(lo[j],5),high=round(hi[j],5)))
    save('汇总HU.csv',summary);save('患者配对差.csv',compare)
    print(*[x for x in summary if x['condition']=='nodules'],sep='\n')
if __name__=='__main__':run()
