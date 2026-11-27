"""Use sparse native voxel indices as an independent comparator for component and background changes."""
from independent import *
channels={'clip_universal':1,'liver_lesions':1,'liver_vessels':2}

def sparse(a,model,c):
    source=np.asanyarray(nib.load(mp(a,model)/f'{c}.nii.gz').dataobj)
    shape=source.shape
    # Match candidate numbering at extraction by C-order component scanning.
    mask=source==channels[model]
    coords=np.where(mask)
    if not len(coords[0]):
        return shape,np.empty(0,dtype=int),np.empty(0,dtype=int)
    minima=[p.min() for p in coords]
    box=tuple(slice(m,p.max()+1) for m,p in zip(minima,coords))
    lab,n=label(mask[box],structure=np.ones((3,3,3)))
    flat=np.ravel_multi_index(coords,shape)
    ids=lab[tuple(p-lo for p,lo in zip(coords,minima))]
    # np.where traverses C contiguous indices, allowing assume_unique.
    assert np.all(flat[:-1]<flat[1:]) and np.unique(ids).size==n
    return shape,flat,ids

def main():
    info=tables()
    local=[];whole=[]
    for case,marks in sites.items():
        for model in models:
            ms={a:sparse(a,model,case) for a in arms}
            for a in arms:
                shape,cur,ids=ms[a]
                for s in marks:
                    g=refs[s['id']];sx,sy=float(g['sx']),float(g['sy'])
                    cx,cy=s['sham_x'],s['sham_y']
                    dx=math.ceil(s['radius_mm']/sx);dy=math.ceil(s['radius_mm']/sy)
                    xyz=[(x,y,s['z']+z) for x in range(cx-dx,cx+dx+1) for y in range(cy-dy,cy+dy+1)
                         if math.hypot((x-cx)*sx,(y-cy)*sy)<=s['radius_mm'] for z in s['planes']]
                    site=np.ravel_multi_index(np.asarray(xyz).T,shape)
                    seen=np.intersect1d(site,cur)
                    base=np.intersect1d(site,ms['baseline'][1]);oldx=np.intersect1d(site,ms['old'][1])
                    local.append(dict(case=case,model=model,arm=a,pair=s['id'],n=len(seen),
                                     newbase=len(np.setdiff1d(seen,base)),
                                     newold=len(np.setdiff1d(seen,oldx))))
                pinfo=info[a,model]['candidates']
                for reference in ('baseline','old'):
                    _,ref,refids=ms[reference]
                    rinfo=info[reference,model]['candidates']
                    overlap,ri,ai=np.intersect1d(ref,cur,assume_unique=True,return_indices=True)
                    edges=set(zip(refids[ri].tolist(),ids[ai].tolist()))
                    refset=set(refids[ri]);curset=set(ids[ai])
                    for j in set(ids):
                        known=pinfo[f'{case}-{j}']
                        partners=[k for k,p in edges if p==j]
                        previous=[rinfo[f'{case}-{k}'] for k in partners]
                        if not previous or set(previous)!={known}:
                            whole.append(dict(case=case,model=model,reference=reference,arm=a,component=j,
                                  previous_ids='|'.join(map(str,sorted(partners))),had_matched='|'.join(previous),
                                  now_matches=known,born_unmatched=int(not previous and not known),vanished_unmatched=0))
                    for k in set(refids)-refset:
                        if not rinfo[f'{case}-{k}']:
                            whole.append(dict(case=case,model=model,reference=reference,arm=a,component='',
                                  previous_ids=k,had_matched='',now_matches='',born_unmatched=0,vanished_unmatched=1))
    save('independent_background_mask.csv',local);save('independent_component_events.csv',whole)
    for r in whole:
        if r['born_unmatched'] or r['vanished_unmatched'] or (r['previous_ids'] and not r['now_matches']):
            print('whole',r)

if __name__=='__main__':
    main()
