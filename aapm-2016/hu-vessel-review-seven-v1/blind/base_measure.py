"""Frozen measurement on one anonymous local volume, without action, case or site labels."""
import csv
import ctypes as ct
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
LIB=ct.CDLL(str(ROOT/'admin/flood.so'))
I=ct.c_int
F=ct.c_float
FP=ct.POINTER(F)
IP=ct.POINTER(I)
LIB.widest.argtypes=[FP,I,I,I,I,FP]
LIB.path_at.argtypes=[FP,I,I,I,I,I,F,IP]
ARMS=('LD','A','B','C')
SC=(1.25,2.25)
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
SMALL=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
white='#f2f2f2'
BG='#15181a'

def writecsv(path,data,default=()):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]) if data else default)
        writer.writeheader()
        writer.writerows(data)

def med(x): return float(np.median(x))
def mad(x): return 1.4826*med(np.abs(x-np.median(x)))
def val(x): return round(float(x),3)
def gray(a,l=75,w=115):
    return Image.fromarray(np.uint8(np.clip((a-l)/w+.5,0,1)*255)).convert('RGB')
def show_text(draw,xy,s,font=FONT,fill=white): draw.text(xy,str(s),font=font,fill=fill)
def rel(p,c): return ','.join(str(int(a)) for a in np.array(p)-c)

def widest(a,p):
    scores=np.empty_like(a)
    LIB.widest(a.ctypes.data_as(FP),*map(int,a.shape),int(np.ravel_multi_index(p,a.shape)),scores.ctypes.data_as(FP))
    return scores

def midpath(a,p,q,level):
    start,end=[int(np.ravel_multi_index(t,a.shape)) for t in (p,q)]
    pred=np.empty(a.shape,np.int32)
    LIB.path_at(a.ctypes.data_as(FP),*map(int,a.shape),start,end,level,pred.ctypes.data_as(IP))
    pflat=pred.ravel()
    if pflat[end]<0: raise ValueError('Path inconsistent with exact saddle')
    path=[end]
    while path[-1]!=start: path.append(int(pflat[path[-1]]))
    return np.array(np.unravel_index(path[::-1],a.shape)).T

def planes(raw,mask,ds,xy,ctr):
    # Full-axis liver distance is supplied from the original volume; crop does not truncate its z extent.
    distance=mask['edge']
    liver=mask['liver']
    ring=(xy>=16)&(xy<=28)
    refs=[]; modes=[]; counts=[]
    for z in range(raw['LD'].shape[0]):
        use=ring&(distance[z]>=3)&liver[z]; mode='eroded_ring'
        if use.sum()<50:
            use=ring&liver[z];mode='ring'
        if use.sum()<50:
            use=(xy<=28)&liver[z];mode='disk'
        if not use.any(): mode='no_liver_nearest_native_z'
        refs.append(use);modes.append(mode);counts.append(int(use.sum()))
    available=np.flatnonzero(np.asarray(counts)>0)
    if not len(available):raise ValueError('No liver reference in the local volume')
    donor=[int(available[np.argmin(abs(z-available))]) for z in range(len(refs))]
    for z,j in enumerate(donor):
        if z!=j:modes[z]+=f'_{j-len(refs)//2:+d}'
    ref_native={k:np.array([med(a[j][refs[j]]) for j in donor]) for k,a in raw.items()}
    base=nd.median_filter(ref_native['LD'],size=3,mode='nearest').astype('f')
    noise0=max(1.,med([mad(raw['LD'][z][r]) for z,r in enumerate(refs) if r.any()]))
    smo={};noise={}
    for s in SC:
        sig=s/ds
        den=nd.gaussian_filter(liver.astype('f'),sig,mode='nearest')
        for k in ARMS:
            weighted=np.where(liver,raw[k],0).astype('f')
            sm=nd.gaussian_filter(weighted,sig,mode='nearest')/np.maximum(den,1e-5)
            smo[k,s]=np.asarray(sm-base[:,None,None],dtype='f')
        noise[s]=max(1.,med([mad(smo['LD',s][z][r]) for z,r in enumerate(refs) if r.any()]))
    return smo,base,ref_native,noise,noise0,modes,counts

def points(fine,coarse,noise,eligible,ds,ctr):
    maxima=(fine==nd.maximum_filter(fine,size=3,mode='nearest'))&eligible
    maxima&=(fine>=max(2,1.5*noise[SC[0]]))&(coarse>=max(2,1.5*noise[SC[1]]))
    support=fine>=max(2,noise[SC[0]])
    adj=np.zeros_like(support);adj[1:]|=support[:-1];adj[:-1]|=support[1:]
    maxima&=adj
    labs,n=nd.label(maxima,np.ones((3,3,3),int))
    hits=[tuple(int(t) for t in p) for p in nd.maximum_position(fine,labels=labs,index=np.arange(1,n+1))] if n else []
    rank={p:min(float(fine[p])/noise[SC[0]],float(coarse[p])/noise[SC[1]]) for p in hits}
    d={p:float(np.linalg.norm((np.array(p)-ctr)*ds)) for p in hits}
    center=[p for p in hits if d[p]<=10]
    anchors=[]
    if center:
        first=min(center,key=lambda p:(d[p]+4/(fine[p]/noise[SC[0]]),p))
        anchors.append(first)
        rem=[p for p in center if np.linalg.norm((np.array(p)-first)*ds)>=5]
        if rem: anchors.append(max(rem,key=lambda p:(rank[p],p)))
    return hits,rank,anchors

def evidence(out,raw,organ,edge,spacing):
    ds=np.asarray(spacing)[::-1]
    shape=raw['LD'].shape;ctr=np.array(shape)//2
    yy,xx=np.indices(shape[1:])
    xy=np.hypot((yy-ctr[1])*ds[1],(xx-ctr[2])*ds[2])
    domain=organ&(xy<=26)
    sm,base,ref,noise,noise0,modes,counts=planes(raw,dict(liver=organ,edge=edge),ds,xy,ctr)
    bg=[]
    for z in range(shape[0]):
        row=dict(z=z-ctr[0],support=modes[z],n=counts[z],LD_ref_used=val(base[z]),native_MAD_sigma=val(noise0))
        row.update({k+'_ring_median':val(ref[k][z]) for k in ARMS})
        bg.append(row)
    writecsv(out/'background.csv',bg)
    overview(out,raw)
    forder=[];evidence_table=[];profiles=[];paths=[];levels=[];slices=[];extrema=[]
    native_con={k:raw[k]-base[:,None,None] for k in ARMS}
    header=[f'local coordinates relative to volume center in native [z,y,x] | spacing z,y,x mm = {ds.round(3)}',
            f'LD ring dispersion (HU): raw {noise0:.2f}, sigma1.25 {noise[1.25]:.2f}, sigma2.25 {noise[2.25]:.2f}',
            'S=separate; J=joined; X=endpoint below threshold. Five states in order 35,50,65,80,90% of weaker LD endpoint.',
            'd = signed endpoint minimum minus exact maximum bottleneck in HU; requires checking both endpoints, path and anatomy.','']
    for sign in (1,-1):
        pol='high' if sign==1 else 'low'
        sfield={(k,s):np.ascontiguousarray(np.where(domain,sign*sm[k,s],-np.inf),dtype='f') for k in ARMS for s in SC}
        hits,rank,anchors=points(sign*sm['LD',SC[0]],sign*sm['LD',SC[1]],noise,organ&(edge>=2)&(xy<=24),ds,ctr)
        for p in hits:
            extrema.append(dict(polarity=pol,relative_zyx=rel(p,ctr),center_anchor=p in anchors,
              signed_1p25_HU=val(sfield['LD',SC[0]][p]),signed_2p25_HU=val(sfield['LD',SC[1]][p]),
              edge_mm=val(edge[p]),z_crop_end=p[0] in (0,16)))
        winners={}
        work={}
        for p in anchors:
            for s in SC: work[p,s]=widest(sfield['LD',s],p)
            buckets=defaultdict(list)
            for q in hits:
                delta=(np.array(q)-p)*ds
                length=float(np.linalg.norm(delta))
                if not 5<=length<=24: continue
                branch='zminus' if delta[0]<=-4 else ('zplus' if delta[0]>=4 else 'nearz')
                buckets[branch].append(q)
            for branch,opts in buckets.items():
                for q in sorted(opts,key=lambda q:(-rank[q],q))[:6]:
                    bott=[float(work[p,s][q]) for s in SC]
                    if not all(np.isfinite(bott)): continue
                    weak=[float(min(sfield['LD',s][p],sfield['LD',s][q])) for s in SC]
                    dips=np.array(weak)-bott
                    valid=all(d>=max(2,.75*noise[s]) for d,s in zip(dips,SC))
                    priority=(int(valid),min(d/noise[s] for d,s in zip(dips,SC)),min(weak[i]/noise[s] for i,s in enumerate(SC)))
                    if branch not in winners or priority>winners[branch][0]: winners[branch]=(priority,p,q)
        if not winners:
            header.append(f'{pol}: no eligible same-polarity pair. Independent second structure indeterminate.');continue
        for branch in ('zminus','nearz','zplus'):
            if branch not in winners: continue
            priority,p,q=winners[branch]
            name=pol+'_'+branch
            d=np.linalg.norm((np.array(p)-q)*ds)
            row=dict(pair=name,LD_screen='dual_scale_saddle' if priority[0] else 'weak',p_relative_zyx=rel(p,ctr),
                    q_relative_zyx=rel(q,ctr),separation_mm=val(d),p_liver_edge_mm=val(edge[p]),q_liver_edge_mm=val(edge[q]),
                    z_edge=p[0] in (0,16) or q[0] in (0,16))
            forder.append(row)
            header+=['',f'{name} ({row["LD_screen"]})  {rel(p,ctr)} -> {rel(q,ctr)} ; {d:.1f} mm ; liver edges {edge[p]:.1f}/{edge[q]:.1f} mm']
            primary_path=None
            display=[]
            for s in SC:
                ld_min=min(sfield['LD',s][p],sfield['LD',s][q]); ld_sad=work[p,s][q]
                cuts=[(str(v),float(ld_min*v)) for v in (.35,.50,.65,.80,.90)]
                cuts.extend([('saddle-0.5sigma',float(ld_sad-.5*noise[s])),('saddle+0.5sigma',float(ld_sad+.5*noise[s]))])
                sigline=f'{s:.2f}mm'
                for k in ARMS:
                    a=sfield[k,s]
                    score=work[p,s] if k=='LD' else widest(a,p)
                    saddle=float(score[q]);top=min(float(a[p]),float(a[q])); dip=top-saddle
                    path=midpath(a,p,q,saddle)
                    if k=='LD' and s==SC[0]: primary_path=path
                    path_length=np.sum(np.linalg.norm(np.diff(path,axis=0)*ds,axis=1))
                    status=[]
                    for label,cut in cuts:
                        state='lost' if top<cut else ('join' if saddle>=cut else 'sep')
                        status.append({'lost':'X','join':'J','sep':'S'}[state])
                        levels.append(dict(pair=name,sigma_mm=s,arm=k,threshold_label=label,threshold_HU=val(cut),state=state))
                    sigline+=f' | {k} {saddle:.1f}/d{dip:.1f} '+''.join(status[:5])
                    evidence_table.append(dict(pair=name,sigma_mm=s,arm=k,signed_p_HU=val(a[p]),signed_q_HU=val(a[q]),saddle_HU=val(saddle),weak_peak_minus_saddle_HU=val(dip),
                        path_mm=val(path_length),path_over_straight=val(path_length/d),path_nearest_edge_mm=val(edge[tuple(path.T)].min()),path_z_min=int(path[:,0].min()-ctr[0]),path_z_max=int(path[:,0].max()-ctr[0]),fraction_states=''.join(status[:5]),saddle_noise_states=''.join(status[5:])))
                    for step,v in enumerate(path):
                        paths.append(dict(pair=name,arm=k,sigma_mm=s,step=step,relative_zyx=rel(v,ctr),signed_HU=val(a[tuple(v)])))
                header.append(sigline);display.append(sigline)
            grid=np.linspace(p,q,max(2,int(np.ceil(d/.5))+1))
            for lab,coords in [('straight',grid),('fixed_LD_path',primary_path)]:
                cumulative=np.r_[0,np.cumsum(np.linalg.norm(np.diff(coords,axis=0)*ds,axis=1))]
                arrs={k:nd.map_coordinates(raw[k].astype('f'),coords.T,order=1,mode='nearest') for k in ARMS}
                contrasts={(k,s):nd.map_coordinates((sign*sm[k,s]),coords.T,order=1,mode='nearest') for k in ARMS for s in SC}
                ref_profile=nd.map_coordinates(base,coords[:,0][None,:],order=1,mode='nearest')
                for i,point in enumerate(coords):
                    rec=dict(pair=name,line=lab,distance_mm=val(cumulative[i]),z=val(point[0]-ctr[0]),y=val(point[1]-ctr[1]),x=val(point[2]-ctr[2]))
                    for k in ARMS:
                        rec[k+'_raw_HU']=val(arrs[k][i]);rec[k+'_signed_native']=val(sign*(arrs[k][i]-ref_profile[i]))
                        for s in SC:rec[f'{k}_signed_{s}']=val(contrasts[k,s][i])
                    profiles.append(rec)
            for z in range(shape[0]):
                for k in ARMS:
                    info=dict(pair=name,z=int(z-ctr[0]),arm=k,background_HU=val(base[z]))
                    for key,v in [('p',p),('q',q)]:
                        pos=(z,v[1],v[2]);info[key+'_raw_HU']=val(raw[k][pos]);info[key+'_signed_native']=val(sign*native_con[k][pos])
                        for s in SC:info[f'{key}_signed_{s}']=val(sign*sm[k,s][pos])
                    slices.append(info)
            pairboard(out,name,raw,p,q,ds,display,primary_path,profiles,ctr)
    writecsv(out/'extrema.csv',extrema,('polarity','relative_zyx','center_anchor'))
    writecsv(out/'pair_index.csv',forder,('pair','LD_screen','p_relative_zyx','q_relative_zyx'))
    writecsv(out/'measurements.csv',evidence_table,('pair','sigma_mm','arm','saddle_HU'))
    writecsv(out/'thresholds.csv',levels,('pair','sigma_mm','arm','state'))
    writecsv(out/'profiles.csv',profiles,('pair','line','distance_mm'))
    writecsv(out/'slices.csv',slices,('pair','z','arm'))
    writecsv(out/'paths.csv',paths,('pair','arm','step'))
    (out/'readout.txt').write_text('\n'.join(header)+'\n')
    return forder

def overview(out,raw):
    width=104;gap=3;left=35;row_h=width+3
    im=Image.new('RGB',(left+9*(width+gap),2*(4*row_h+31)+24),BG);draw=ImageDraw.Draw(im)
    show_text(draw,(4,1),'Original contiguous axial slices, L75 W115 | center tick marks at image edges only')
    for block,zz in enumerate((range(0,9),range(9,17))):
        y0=26+block*(4*row_h+31)
        for i,z in enumerate(zz):
            x=left+i*(width+gap);show_text(draw,(x,y0),f'z {z-8:+}',SMALL)
            for j,k in enumerate(ARMS):
                y=y0+19+j*row_h
                if i==0:show_text(draw,(1,y+40),k)
                im.paste(gray(raw[k][z]).resize((width,width),Image.Resampling.NEAREST),(x,y))
                draw.line((x+width//2,y,x+width//2,y+2),fill='#ffd166')
                draw.line((x,y+width//2,x+2,y+width//2),fill='#ffd166')
    im.save(out/'overview.png')

def mark(draw,x,y,color):
    draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)

def pairboard(out,name,raw,p,q,ds,display,path,profiles,ctr):
    im=Image.new('RGB',(1030,760),BG);d=ImageDraw.Draw(im)
    show_text(d,(8,5),f'{name} | axial P plane (amber), Q plane (cyan), oblique vertical reformat | z is downward')
    show_text(d,(8,29),f'P=({rel(p,ctr)})   Q=({rel(q,ctr)})   coordinates native z,y,x;  fixed window L75 W115')
    q0=np.array(q);p0=np.array(p);dv=(q0[1:]-p0[1:])*ds[1:]
    norm=np.linalg.norm(dv);unit=dv/norm if norm>.001 else np.array([0.,1.])
    along=np.linspace(-10,norm+10,142)
    lateral=(p0[1:]+along[:,None]*unit/ds[1:])
    layers=np.linspace(0,16,110)
    coords=np.stack(np.broadcast_arrays(layers[:,None],lateral[None,:,0],lateral[None,:,1]))
    colors={'LD':'#ffffff','A':'#fcb43c','B':'#51d9cc','C':'#b494fe'}
    for j,k in enumerate(ARMS):
        top=78+j*122
        show_text(d,(4,top+42),k)
        for idx,v in enumerate([p,q]):
            left=44+idx*121
            native=raw[k][v[0]];h,w=native.shape
            im.paste(gray(native).resize((115,115),Image.Resampling.NEAREST),(left,top))
            for pos,color in [(p,'#ffd166'),(q,'#00ffff')]:
                if v[0]==pos[0]:mark(d,left+(pos[2]+.5)*115/w,top+(pos[1]+.5)*115/h,color)
        arr=nd.map_coordinates(raw[k].astype('f'),coords,order=1,mode='nearest')
        left=285;im.paste(gray(arr).resize((190,115)),(left,top))
        for pos,dist,color in [(p,0,'#ffd166'),(q,norm,'#00ffff')]:
            mark(d,left+190*(dist+10)/(norm+20),top+114*pos[0]/16,color)
    for x,t in [(43,f'z {p[0]-8:+}'),(164,f'z {q[0]-8:+}'),(285,'plane through P and Q')]:show_text(d,(x,56),t,SMALL)
    for idx,typ in enumerate(['straight','fixed_LD_path']):
        rows=[r for r in profiles if r['pair']==name and r['line']==typ]
        for si,s in enumerate(SC):
            left=525;top=85+(idx*2+si)*114;w=460;h=66
            vals=np.array([[r[f'{k}_signed_{s}'] for r in rows] for k in ARMS])
            lo=np.floor(vals.min()/5)*5;hi=max(lo+5,np.ceil(vals.max()/5)*5)
            show_text(d,(left,top-20),f'{typ} | {s}mm | signed HU [{lo:g},{hi:g}] | length {rows[-1]["distance_mm"]:.1f}mm',SMALL)
            d.rectangle((left,top,left+w,top+h),outline='#727b80')
            xx=np.array([r['distance_mm'] for r in rows]);xx=left+xx*w/max(xx[-1],1e-6)
            for a,k in enumerate(ARMS):
                yy=top+h-(vals[a]-lo)*h/(hi-lo)
                d.line(list(zip(xx.tolist(),yy.tolist())),fill=colors[k],width=1 if k!='LD' else 2)
    for j,k in enumerate(ARMS):show_text(d,(525+j*78,548),k,fill=colors[k])
    show_text(d,(10,592),'Exact 26-neighbor saddle (HU) / d=lower endpoint minus saddle (HU); LD-fixed threshold fractions .35,.50,.65,.80,.90.',SMALL)
    for j,line in enumerate(display):show_text(d,(10,618+23*j),line,SMALL)
    show_text(d,(10,677),'J=joined; S=separate; X=endpoint below threshold. Threshold numbers and both endpoints are in thresholds.csv/measurements.csv.',SMALL)
    show_text(d,(10,704),'Matched curves can overlap. Check native axial images, relative coordinates and z continuity in slices.csv.',SMALL)
    im.crop((0,0,1030,736)).save(out/f'pair_{name}.png')
