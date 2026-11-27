"""Create image-domain challenge sites in manually identified right liver on training cases only."""
from pathlib import Path
import csv,json,os
import numpy as np,nibabel as ni
from scipy.ndimage import gaussian_filter
r=Path(__file__).resolve().parent;b=r.parent
# Native NIfTI x,y,k. Anchor centers placed in right hepatic lobe from 10 routine-dose axial previews without any generations.
anchors={'L067':(138,210,187),'L096':(139,225,185),'L109':(115,230,81),'L143':(132,265,93),'L192':(142,250,194),'L286':(128,245,181),'L291':(112,255,203),'L310':(135,266,175),'L333':(148,270,203),'L506':(145,240,187)}
with (b/'blind-astra-v1/results/reference.csv').open(encoding='utf-8-sig') as f:marks=list(csv.DictReader(f))
def constrained(case,extent=23,minspace=9):
 low=ni.load(b/f'detectors-v1/ct/{case}.nii'); ref=ni.load(b/f'detectors-full-v1/ct/{case}.nii');assert np.allclose(low.affine,ref.affine)
 vx,vy,vz=map(float,low.header.get_zooms()[:3]);u,v,w=anchors[case];rng=np.random.default_rng(72619+int(case[1:]));meta=json.loads((b/f'detectors-full-v1/ct/{case}.json').read_text())
 scan=np.asarray(ref.dataobj);q=np.asarray(low.dataobj)
 vessel=np.asarray(ni.load(b/f'detectors-full-v1/runs/liver_vessels/{case}.nii.gz').dataobj)
 anno=[(float(m['x']),float(m['y']),float(m['z_mm']),float(m['radius'])*vx) for m in marks if m['case']==case]
 pts=[]; crops=[];fx=[]; FWH=9
 for _ in range(8000):
    x=int(u+rng.integers(-round(extent/vx),1+round(extent/vx))); y=int(v+rng.integers(-round(extent/vy),1+round(extent/vy)));z=int(w+rng.integers(-8,9));zmm=meta['z_mm'][z]
    if ((x-u)*vx)**2+((y-v)*vy)**2>extent**2:continue
    if any(np.sqrt(((x-a)*vx)**2+((y-bb)*vy)**2+(zmm-c)**2)<rad+16 for a,bb,c,rad in anno):continue
    if any(np.sqrt(((x-a['x'])*vx)**2+((y-a['y'])*vy)**2+((z-a['k'])*vz)**2)<minspace for a in pts):continue
    sx=slice(x-32,x+33);sy=slice(y-32,y+33);sk=slice(z-1,z+2);crop=scan[sx,sy,sk].transpose(2,0,1).copy()
    axis=np.arange(-32,33);xx,yy=np.meshgrid(axis*vx,axis*vy,indexing='ij');rad=np.hypot(xx,yy)
    if (vessel[sx,sy,sk][rad<=5]!=0).mean()>0.05:continue
    central=crop[:,rad<=FWH]
    # Broad tissue rule to reject edge air/fat/bone and major contrast pools, not a label for normality.
    if np.percentile(central,4)<-12 or np.percentile(central,96)>229 or not 35<=np.median(central)<=180:continue
    # Radius 12 mm in all three slices must have a broadly soft-tissue median and essentially no air/bone.
    outer=crop[:,rad<=12]
    if np.mean((outer< -75)|(outer>265))>.015:continue
    pts.append(dict(case=case,site=f'{case}-{len(pts)+1:02d}',x=x,y=y,k=z,z_mm=zmm,sx=vx,sy=vy,sz=vz,median_fd_hu=float(np.median(central)),mean_fd_hu=float(np.mean(central)),sd_fd_hu=round(float(central.std()),3)))
    crops.append(q[sx,sy,sk].transpose(2,0,1).copy());fx.append(crop)
    if len(pts)==24:break
 if len(pts)!=24:raise ValueError(f'{case}: {len(pts)}')
 return pts,crops,fx
def main():
 pts=[];qc=[];fc=[]
 for c in sorted(anchors):
    rows,crops,fx=constrained(c);pts+=rows;qc+=crops;fc+=fx;print(c,len(rows),flush=True)
 with (r/'sites.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=pts[0]);wr.writeheader();wr.writerows(pts)
 dest=r/'bg.pending.npz'
 np.savez_compressed(dest,q=np.stack(qc).astype('float32'),f=np.stack(fc).astype('float32'),case=np.array([a['case'] for a in pts]),site=np.array([a['site'] for a in pts]),sx=np.array([a['sx'] for a in pts]),sy=np.array([a['sy'] for a in pts]))
 os.replace(dest,r/'bg.npz')
if __name__=='__main__':main()
