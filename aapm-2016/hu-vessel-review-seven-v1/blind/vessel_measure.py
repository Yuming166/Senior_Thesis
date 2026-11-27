"""Local LD-only nomination and matched 3D vessel-aware comparisons."""
from collections import defaultdict
import json
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from base_measure import (ARMS,SC,BG,SMALL,gray,show_text,overview,points,planes,
                          widest,midpath,writecsv,val,rel,pairboard)

FRACTIONS=(.35,.50,.65,.80,.90)

def vessel_board(out,raw,prob,core,band):
    w=112
    im=Image.new('RGB',(47+9*(w+3),2*(2*(w+3)+23)+23),BG)
    draw=ImageDraw.Draw(im)
    show_text(draw,(5,2),'LD vessel overlay | red = shared vessel core; amber = uncertain margin | lower row: vessel probability [0,1]',SMALL)
    for z in range(17):
        col=z%9;block=z//9;x=43+col*(w+3);top=22+block*(2*(w+3)+23)
        show_text(draw,(x,top),f'z {z-8:+d}',SMALL)
        y=top+17
        native=np.asarray(gray(raw['LD'][z])).astype(float)
        for take,color in [(band[z],(255,178,30)),(core[z],(255,25,46))]:
            native[take]=.38*native[take]+.62*np.array(color)
        layer=Image.fromarray(native.astype('uint8'))
        im.paste(layer.resize((w,w),Image.Resampling.NEAREST),(x,y))
        heat=Image.fromarray(np.uint8(np.rint(255*prob[z]))).convert('RGB')
        im.paste(heat.resize((w,w),Image.Resampling.NEAREST),(x,y+w+3))
    im.save(out/'vessel_views.png')

def point_support(p,sign,raw,base,eligible,ds,xygrids,ctr,noise0):
    yy,xx=xygrids
    disk=((yy-p[1])*ds[1])**2+((xx-p[2])*ds[2])**2<=2.25**2
    rows=[]
    for z in range(raw['LD'].shape[0]):
        pick=disk&eligible[z]
        rec=dict(z=int(z-ctr[0]),n_tissue=int(pick.sum()))
        for k in ARMS:
            rec[k+'_HU']=val(np.median(raw[k][z][pick])) if pick.any() else ''
            rec[k+'_signed_HU']=val(sign*(np.median(raw[k][z][pick])-base[z])) if pick.any() else ''
        rows.append(rec)
    # Count only immediately contiguous, same-xy, LD native patch support around the seed.
    good=np.array([r['n_tissue']>=3 and r['LD_signed_HU']>=max(2,.5*noise0) for r in rows])
    labels,_=nd.label(good)
    idx=labels[p[0]]
    layers=np.flatnonzero(labels==idx)-ctr[0] if idx else []
    return rows,[int(z) for z in layers]

def sample_profiles(name,coords_by_line,raw,sm,sign,prob,ds,ctr):
    out=[]
    for label,coords in coords_by_line.items():
        cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(coords,axis=0)*ds,axis=1))]
        pvalue=nd.map_coordinates(prob,coords.T,order=1,mode='nearest')
        intens={k:nd.map_coordinates(raw[k].astype('f'),coords.T,order=1,mode='nearest') for k in ARMS}
        filtered={(k,s):nd.map_coordinates(sign*sm[k,s],coords.T,order=1,mode='nearest') for k in ARMS for s in SC}
        for i,pos in enumerate(coords):
            row=dict(pair=name,line=label,distance_mm=val(cum[i]),z=val(pos[0]-ctr[0]),y=val(pos[1]-ctr[1]),x=val(pos[2]-ctr[2]),vessel_prob=val(pvalue[i]))
            for k in ARMS:
                row[k+'_raw_HU']=val(intens[k][i])
                for s in SC:row[f'{k}_signed_{s}']=val(filtered[k,s][i])
            out.append(row)
    return out

def tube_geometry(p,q,ds,grid):
    start=np.array(p)*ds
    delta=(np.array(q)-p)*ds
    length=np.linalg.norm(delta)
    pos=grid-start[:,None,None,None]
    proj=np.sum(pos*delta[:,None,None,None],axis=0)/length
    radial_sq=np.maximum(0,np.sum(pos*pos,axis=0)-proj*proj)
    tube=(radial_sq<=4**2)&(proj>=-1.5)&(proj<=length+1.5)
    return tube,proj,length

def cross_sections(name,tube,proj,length,domains,sm,sign):
    # Actual 3D voxel slabs along the straight P-Q orientation. Candidate intensities never select slabs.
    out=[]
    for i,center in enumerate(np.linspace(0,length,9)):
        base=tube&(np.abs(proj-center)<=1.5)
        for mode in ('open','core_mask','core_and_margin'):
            pick=base&domains[mode]
            rec=dict(pair=name,fraction=i/8,n=int(pick.sum()),mode=mode)
            for s in SC:
                for k in ARMS:
                    rec[f'{k}_{s}_q75_HU']=val(np.quantile(sign*sm[k,s][pick],.75)) if pick.sum()>=5 else ''
            out.append(rec)
    return out

def evidence(out,raw,liver,edge,prob,hard,dist_core,spacing):
    ds=np.asarray(spacing)[::-1]
    shape=raw['LD'].shape;ctr=np.array(shape)//2
    grid=np.indices(shape,dtype='f')*ds[:,None,None,None]
    yy,xx=np.indices(shape[1:])
    xy=np.hypot((yy-ctr[1])*ds[1],(xx-ctr[2])*ds[2])
    core=hard|(prob>=.65)
    band=((prob>=.20)|(dist_core<=1.5))&~core
    all_domain=liver&(xy<=26)
    domains={'open':all_domain,'core_mask':all_domain&~core,'core_and_margin':all_domain&~core&~band}
    nonvessel=~core&~band
    overview(out,raw)
    vessel_board(out,raw,prob,core,band)
    np.savez_compressed(out/'native.npz',**raw,spacing_xyz_mm=spacing,offsets=np.arange(-8,9),liver_anatomy=liver,
                        vessel_hard=hard,vessel_probability=prob,vessel_core=core,vessel_uncertain=band)
    sm,base,refs,noise,noise0,modes,counts=planes(raw,{'liver':liver,'edge':edge},ds,xy,ctr)
    writecsv(out/'background.csv',[dict(z=z-ctr[0],LD_reference_HU=val(base[z]),n=counts[z],reference=modes[z]) for z in range(shape[0])])
    with (out/'settings.json').open('w') as f:
        json.dump({'LD_native_dispersion_HU':noise0,'LD_scale_dispersion_HU':noise,'core_voxels':int((core&liver).sum()),
                   'margin_voxels':int((band&liver).sum()),'liver_voxels':int(liver.sum()),'vessel_probability_range':[float(prob.min()),float(prob.max())]},f)
    indices=[];extrema=[];slices=[];levels=[];measures=[];sections=[];section_summary=[];profiles=[];actual_paths=[]
    report=[f'LD native noise {noise0:.1f} HU; LD scale noise {noise[SC[0]]:.1f}/{noise[SC[1]]:.1f} HU',
            'S/J/X/D = separate/joined/lost/mask-disconnected. 35,50,65,80,90% of weaker LD endpoint. Coordinates relative z,y,x.']
    for sign in (1,-1):
        pol='high' if sign==1 else 'low'
        eligibility=liver&(edge>=2)&(xy<=24)
        hits,_,_=points(sign*sm['LD',SC[0]],sign*sm['LD',SC[1]],noise,eligibility,ds,ctr)
        seedable=eligibility&nonvessel
        hits2,ranks,anchors=points(sign*sm['LD',SC[0]],sign*sm['LD',SC[1]],noise,seedable,ds,ctr)
        for p in sorted(set(hits)|set(hits2)):
            extrema.append(dict(polarity=pol,relative_zyx=rel(p,ctr),eligible_before=p in hits,eligible_after=p in hits2,
                                core=bool(core[p]),margin=bool(band[p]),vessel_prob=val(prob[p]),distance_core_mm=val(dist_core[p]),anchor=p in anchors))
        support={p:point_support(p,sign,raw,base,liver&nonvessel,ds,(yy,xx),ctr,noise0) for p in hits2}
        # Endpoints must have one or more adjacent normal-tissue native layers to prioritize them.
        # A weak or single-layer endpoint remains visible but can never compel a switch.
        by_dir={}
        for p in anchors:
            for q in hits2:
                delta=(np.array(q)-p)*ds
                dist=np.linalg.norm(delta)
                if not 5<=dist<=24:continue
                direction='zminus' if delta[0]<=-4 else ('zplus' if delta[0]>=4 else 'nearz')
                minrun=min(len(support[p][1]),len(support[q][1]))
                key=(int(minrun>=2),min(minrun,3),min(ranks[p],ranks[q]),-dist)
                if direction not in by_dir or key>by_dir[direction][0]:
                    by_dir[direction]=(key,p,q)
        if not by_dir:report.append(f'{pol}: no eligible LD nonvessel center-neighbor pair.')
        for direction in ('zminus','nearz','zplus'):
            if direction not in by_dir:continue
            _,p,q=by_dir[direction];name=f'{pol}_{direction}'
            tube,proj,length=tube_geometry(p,q,ds,grid)
            compar={**domains,'tube_open':domains['open']&tube,'tube_core_mask':domains['core_mask']&tube}
            idx=dict(pair=name,p=rel(p,ctr),q=rel(q,ctr),straight_mm=val(length),p_z_native_support=support[p][1],q_z_native_support=support[q][1],
                     p_probability=val(prob[p]),q_probability=val(prob[q]),p_core_distance_mm=val(dist_core[p]),q_core_distance_mm=val(dist_core[q]),
                     p_liver_edge_mm=val(edge[p]),q_liver_edge_mm=val(edge[q]),touches_crop_end=bool(p[0] in (0,16) or q[0] in (0,16)))
            indices.append(idx)
            report+=['',f'{name}: {rel(p,ctr)} -> {rel(q,ctr)} | {length:.1f}mm | LD native z supports {idx["p_z_native_support"]}/{idx["q_z_native_support"]} | liver edge {edge[p]:.1f}/{edge[q]:.1f}mm']
            for label,coord in (('p',p),('q',q)):
                slices.extend(dict(pair=name,endpoint=label,**r) for r in support[coord][0])
            new_sections=cross_sections(name,tube,proj,length,domains,sm,sign)
            sections.extend(new_sections)
            for mode in ('open','core_mask','core_and_margin'):
                rows=[r for r in new_sections if r['mode']==mode]
                for s in SC:
                    line=f'section {s:.2f} {mode} endpoint-low/mid-q75min/dip(HU)'
                    for k in ARMS:
                        series=[r[f'{k}_{s}_q75_HU'] for r in rows]
                        covered=all(v!='' for v in (series[0],*series[2:7],series[-1]))
                        weak=min(series[0],series[-1]) if covered else ''
                        trough=min(series[2:7]) if covered else ''
                        delta=val(weak-trough) if covered else ''
                        loc=(series[2:7].index(trough)+2)/8 if covered else ''
                        section_summary.append(dict(pair=name,mode=mode,sigma_mm=s,arm=k,complete=covered,q75_weaker_end_HU=weak,q75_mid_min_HU=trough,q75_dip_HU=delta,mid_min_fraction=loc))
                        line+=f' | {k}:{weak}/{trough}/{delta}' if covered else f' | {k}:NA'
                    report.append(line)
            paths={}
            display=[]
            for s in SC:
                fixed_cut=min(sign*sm['LD',s][p],sign*sm['LD',s][q])
                for mode,domain in compar.items():
                    line=f'{s:.2f} {mode}'
                    for k in ARMS:
                        a=np.ascontiguousarray(np.where(domain,sign*sm[k,s],-np.inf),dtype='f')
                        top=min(float(a[p]),float(a[q]))
                        score=widest(a,p);saddle=float(score[q]);reachable=np.isfinite(saddle)
                        statuses=[]
                        for frac in FRACTIONS:
                            cut=fixed_cut*frac
                            state='X' if top<cut else ('D' if not reachable else ('J' if saddle>=cut else 'S'))
                            statuses.append(state)
                            levels.append(dict(pair=name,sigma_mm=s,mode=mode,arm=k,LD_fraction=frac,threshold_HU=val(cut),state=state))
                        path=midpath(a,p,q,saddle) if reachable else None
                        sel=tuple(path.T) if reachable else None
                        dip=val(top-saddle) if reachable else ''
                        row=dict(pair=name,sigma_mm=s,mode=mode,arm=k,signed_p_HU=val(a[p]),signed_q_HU=val(a[q]),saddle_HU=val(saddle) if reachable else '',
                                 dip_HU=dip,states=''.join(statuses),path_mm=val(np.linalg.norm(np.diff(path,axis=0)*ds,axis=1).sum()) if reachable else '',
                                 path_frac_core=val(core[sel].mean()) if reachable else '',path_frac_margin=val(band[sel].mean()) if reachable else '',
                                 path_max_vessel_prob=val(prob[sel].max()) if reachable else '',path_min_liver_edge_mm=val(edge[sel].min()) if reachable else '')
                        measures.append(row)
                        if reachable:
                            actual_paths.append(dict(pair=name,sigma_mm=s,mode=mode,arm=k,relative_path_zyx=(path-ctr).tolist()))
                            if k=='LD' and s==SC[0] and mode in ('open','core_mask'):paths[mode]=path
                        line+=f' | {k}:{dip}/{row["states"]}'
                    report.append(line)
                    if mode=='open':display.append(line)
            coords={'straight':np.linspace(p,q,max(2,int(np.ceil(length/.5))+1)),}
            if 'open' in paths:coords['fixed_LD_path']=paths['open']
            if 'core_mask' in paths:coords['fixed_masked_LD_path']=paths['core_mask']
            profile=sample_profiles(name,coords,raw,sm,sign,prob,ds,ctr)
            profiles.extend(profile)
            if 'open' not in paths:
                report.append('Anatomy disconnects the endpoints even with vessels retained. Independent separation unavailable.')
                continue
            # Generic previous plotting layout expects saddle/d wording in legend. Provide both values.
            for i,s in enumerate(SC):
                values=[r for r in measures if r['pair']==name and r['sigma_mm']==s and r['mode']=='open']
                display[i]=f'{s:.2f}mm'+''.join(f' | {r["arm"]} {r["saddle_HU"]:.1f}/d{r["dip_HU"]:.1f} {r["states"]}' for r in values)
            pairboard(out,name,raw,p,q,ds,display,paths['open'],profile,ctr)
    writecsv(out/'extrema.csv',extrema,('polarity','relative_zyx','eligible_before','eligible_after'))
    writecsv(out/'pairs.csv',indices,('pair','p','q'))
    writecsv(out/'support_layers.csv',slices,('pair','endpoint','z'))
    writecsv(out/'saddles.csv',measures,('pair','mode','sigma_mm','arm'))
    writecsv(out/'thresholds.csv',levels,('pair','mode','sigma_mm','arm'))
    writecsv(out/'cross_sections.csv',sections,('pair','fraction','mode','n'))
    writecsv(out/'cross_section_summary.csv',section_summary,('pair','mode','sigma_mm','arm'))
    writecsv(out/'profiles.csv',profiles,('pair','line','distance_mm'))
    (out/'paths.json').write_text(json.dumps(actual_paths,separators=(',',':')))
    (out/'readout.txt').write_text('\n'.join(report)+'\n')
    return indices
