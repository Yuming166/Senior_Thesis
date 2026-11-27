"""Post-decision spatial validation of anonymized image-only topology seed pairs."""
from math import hypot
from audit import refs
from scipy.optimize import linear_sum_assignment
import numpy as np
IDS=('L291_3','L291_1')
def seed_errors(offset):
    # Coordinates are signed physical offsets in the native index directions.
    anchor=refs[IDS[0]]
    xx,yy,zz=offset
    rows=[]
    for lid in IDS:
        g=refs[lid]
        dx=xx+(float(anchor['x'])-float(g['x']))*float(g['sx'])
        dy=yy+(float(anchor['y'])-float(g['y']))*float(g['sy'])
        dz=zz+float(anchor['z_mm'])-float(g['z_mm'])
        xy=hypot(dx,dy)
        r=float(g['radius'])*float(g['sx'])
        ztol=max(3,min(8,r))
        rows.append(dict(lesion=lid,xy_error_mm=round(xy,3),z_error_mm=round(abs(dz),3),dist3d_mm=round(hypot(xy,dz),3),xy_radius_mm=round(r,3),z_tol_mm=ztol,within=int(xy<=r and abs(dz)<=ztol)))
    return rows

def assignments(seed1,seed2):
    # A pair is represented only if two distinct seeds can pair one-to-one within tolerance.
    rows=[seed_errors(seed1),seed_errors(seed2)]
    costs=np.array([[hypot(r['xy_error_mm']/r['xy_radius_mm'],r['z_error_mm']/r['z_tol_mm']) if r['within'] else 1e4 for r in rr] for rr in rows])
    i,j=linear_sum_assignment(costs)
    return {k:IDS[l] for k,l in zip(i,j) if costs[k,l]<100}

def run():
    from pathlib import Path
    from audit import OUT,read,write,z_positions,DATA
    import json
    import nibabel as nib
    import hashlib
    blind=OUT.parent/'blind'
    assert (blind/'decision_lock.json').is_file() and (blind/'decoded_actions.json').is_file()
    decisions=read(blind/'解盲后逐位置决策.csv')
    chosen=next(r for r in decisions if r['位置编号']==IDS[0] and r['位置类别']=='target')
    aid=chosen['匿名编号']
    mats=json.loads((blind/'admin/materials.json').read_text())
    site=Path(mats['packet'])/aid
    for fn in ('pair_index.csv','extrema.csv','native.npz'):
        assert hashlib.sha256((site/fn).read_bytes()).hexdigest()==mats['files'][aid+'/'+fn]
    with np.load(site/'native.npz') as q:
        sx,sy,sz=q['spacing_xyz_mm']
        assert int(q['offsets'][8])==0
        from nibabel import load
        admin=json.loads((blind/'admin/coordinates.json').read_text())[aid]
        x,y,z=admin['native_center_xyz']
        assert (x,y)==(int(refs[IDS[0]]['x']),int(refs[IDS[0]]['y']))
        assert z_positions('L291')[z]==float(refs[IDS[0]]['z_mm'])
        starts=admin['native_crop_start_xyz']
        iz,iy,ix=q['LD'].shape
        assert np.array_equal(q['LD'],np.asarray(load(DATA/'detectors-v1/ct/L291.nii').dataobj[starts[0]:starts[0]+ix,starts[1]:starts[1]+iy,starts[2]:starts[2]+iz]).T)
    def mm(s):
        z,y,x=map(float,s.split(','))
        return (x*sx,y*sy,z*sz)
    output=[];summary=[]
    for pair in read(site/'pair_index.csv'):
        one,two=[mm(pair[t+'_relative_zyx']) for t in ('p','q')]
        assn=assignments(one,two)
        summary.append((pair['pair'],assn))
        for i,c in enumerate((one,two)):
            for r in seed_errors(c):
                output.append(dict(pair=pair['pair'],seed=('p','q')[i],relative_zyx=pair[('p','q')[i]+'_relative_zyx'],**r,matched_in_pair=assn.get(i,''),is_two_lesion_hypothesis=int(len(assn)==2)))
    write('双灶假设种子与标注几何距离.csv',output)
    ext=[]
    for e in read(site/'extrema.csv'):
        for r in seed_errors(mm(e['relative_zyx'])):
            ext.append(dict(polarity=e['polarity'],relative_zyx=e['relative_zyx'],center_anchor=e['center_anchor'],**r))
    write('全部初筛极值与两标注的距离.csv',ext)
    print('primary target',aid,summary)
    for r in output:
        print(r['pair'],r['seed'],r['lesion'],r['xy_error_mm'],r['z_error_mm'],r['dist3d_mm'],r['within'])
    for lid in IDS:
        for pol in ('high','low'):
            rr=[r for r in ext if r['lesion']==lid and r['polarity']==pol]
            inside=[r for r in rr if r['within']]
            best=min(rr,key=lambda r:r['dist3d_mm']) if rr else None
            print(lid,pol,len(rr),len(inside),'nearest',best)
if __name__=='__main__':run()
