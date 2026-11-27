"""Recover reference key slices after the output lock, using the official annotated screenshots."""
from pathlib import Path
import csv,io,json,sys,zipfile
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,maximum_filter
from lock import main as verify_lock,writecsv,R
sys.path.insert(0,str(R.parent/'tools'))
from prepare import parse_table,members,dicom

def main():
    assert (R/'locked/lock.json').is_file(),'Reference cannot be opened before locking'
    verify_lock()
    allmap=json.loads((R/'admin/mapping.json').read_text())
    gt=[];audit=[]
    with (R/'results/localizer-viewer-slices.csv').open() as f:
        viewer={a['screenshot']:int(a['viewer_slice']) for a in csv.DictReader(f)}
    with zipfile.ZipFile(R.parent/'archives/train-labels.zip') as label, zipfile.ZipFile(R.parent/'archives/train-full.zip') as full:
        rows=parse_table(label)
        for alias,m in allmap.items():
            case=m['case'];found=[r for r in rows.values() if r['case']==case]
            if not found:continue
            files=sorted(n for n in label.namelist() if ('/'+case+'_') in n and n.lower().endswith(('.tif','.tiff')))
            y,x=np.mgrid[70:435:5,50:475:5]
            fds=members(full,case);series=[]
            for inst,geo,sp_y,sp_x in m['slices']:
                d=dicom(full,fds[inst]);assert abs(float(d.ImagePositionPatient[2])-geo)<0.01
                sv=d.pixel_array[y,x].astype(float)*float(d.RescaleSlope)+float(d.RescaleIntercept)
                vec=np.clip(sv,-150,250).ravel()
                vec-=vec.mean();series.append(vec/max(np.linalg.norm(vec),1e-7))
            series=np.stack(series)
            refs=[]
            for f in files:
                img=Image.open(io.BytesIO(label.read(f))).convert('RGB')
                assert img.size==(1302,926),(case,img.size)
                a=np.asarray(img,dtype='int16')
                red=maximum_filter((a[:,:,0]>a[:,:,1]+60)&(a[:,:,0]>a[:,:,2]+60),size=7)
                pix=map_coordinates(np.asarray(img.convert('L'),float),[6.45+1.742*y,205.44+1.742*x],order=1).ravel()
                pix-=pix.mean();corr=series@(pix/np.linalg.norm(pix))
                ix=int(np.argmax(corr));scores=np.sort(corr)
                refs.append((f,red,ix,float(scores[-1]),float(scores[-2])))
            angles=np.arange(80)*2*np.pi/80
            for r in found:
                choices=[]
                for f,red,idx,ncc,nextn in refs:
                    if viewer[Path(f).name]!=int(r['official_slice']):continue
                    rad=r['radius']*1.742
                    u=205.44+1.742*r['x'];v=6.45+1.742*r['y']
                    frac=max(np.mean(red[np.rint(v+(rad+delta)*np.sin(angles)).astype(int),np.rint(u+(rad+delta)*np.cos(angles)).astype(int)]) for delta in (-2,0,2))
                    choices.append((float(frac),ncc,idx,f,nextn))
                choices.sort(reverse=True)
                frac,ncc,idx,f,nextn=choices[0]
                plausible=sorted(set(j+1 for frac2,_,j,_,_ in choices if frac2>=max(.60,frac-.06)))
                inst,mm,sy,sx=m['slices'][idx]
                audit.append(dict(lesion=r['lesion'],red_ring_fraction=frac,screenshot=Path(f).name,matched_z=idx+1,plausible_z=','.join(map(str,plausible)),ncc=round(ncc,6),runner_up_ncc=round(nextn,6)))
                gt.append(dict(case=case,alias=alias,lesion=r['lesion'],diagnosis=r['dx'],x=r['x'],y=r['y'],radius=r['radius'],official_viewer_slice=r['official_slice'],z=idx+1,instance=inst,z_mm=mm,sx=sx,sy=sy))
    writecsv(R/'results/registration.csv',audit,list(audit[0]))
    bad=[a for a in audit if a['red_ring_fraction']<0.58 or a['ncc']<0.94 or ',' in a['plausible_z']]
    if bad:
        print('REVIEW',bad)
        writecsv(R/'results/reference_provisional.csv',gt,list(gt[0]))
        raise RuntimeError('Check reference localization before scoring')
    writecsv(R/'results/reference.csv',gt,list(gt[0]))
    print('Registered',len(gt),'findings')
if __name__=='__main__':main()
