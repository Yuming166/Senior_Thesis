"""Publish only HU images, relative acquisition geometry, and a native anonymous NIfTI."""
from prepare import *
import torch
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
smallfont=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
def staged_npz(path, **values):
    temporary=path.with_name('.'+path.name+'.staging.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)

def preview(alias,low,offsets):
    W,H=565,579
    screen=Image.new('RGB',(W*3,H*2),'#171a1b')
    draw=ImageDraw.Draw(screen)
    for i,(z,frame) in enumerate(zip(offsets,low,strict=True)):
        x0=i%3*W+36; y0=i//3*H+57
        image=Image.fromarray(np.uint8(np.clip(np.rint((frame.astype(float)+20)*255/180),0,255)))
        screen.paste(image,(x0,y0))
        draw.text((x0,y0-54),f'{alias}     z {z:+g} mm',fill='white',font=font)
        for v in list(range(0,500,64))+[511]:
            draw.line((x0+v,y0-6,x0+v,y0-1),fill='white')
            draw.text((x0+v,y0-15),str(v),anchor='ms',fill='white',font=smallfont)
            draw.line((x0-6,y0+v,x0-1,y0+v),fill='white')
            draw.text((x0-8,y0+v),str(v),anchor='rm',fill='white',font=smallfont)
    path=ROOT/'blind'/(alias+'.png')
    temporary=path.with_name('.'+path.name+'.staging.png')
    screen.save(temporary)
    temporary.replace(path)
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def csvfile(file,keys,rows):
    with file.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def main():
    recs=workbook()
    positives=[]
    normals=[]
    for patient in sorted({r['case'] for r in recs}):
        its=[r for r in recs if r['case']==patient]
        if all(r['diagnosis']=='Normal' for r in its):
            normals.append(patient)
            continue
        if len(positives)>=3:
            continue
        evidence=ADMIN/(patient+'-registration.json')
        if not evidence.is_file():
            raise ValueError('Missing prospective alignment of '+patient)
        regs=json.loads(evidence.read_text())
        if any(g['ncc']>=0.88 and g['margin']>0.001 and max(g['support'].values(),default=0.0)>=0.5 for g in regs):
            positives.append(patient)
    if len(positives)!=3 or not normals:
        raise ValueError('Insufficient verified subjects')
    cases=positives+[normals[0]]
    aliases={c:f'U{i+1}' for i,c in enumerate(sorted(cases,key=lambda c:hashlib.sha256(('2026-11-21-v2|'+c).encode()).digest()))}
    checkpoint=ROOT.parent/'feedback-study-v2/model/strong_fold0.pt'
    tr=list(torch.load(checkpoint,map_location='cpu',weights_only=True)['train'])
    assert not set(tr).intersection(cases)
    (ADMIN/'training-overlap.json').write_text(json.dumps({'checkpoint_sha256':sha(checkpoint),'checkpoint_train':tr,'selected_cases':cases,'intersection':sorted(set(tr)&set(cases))},indent=2))
    labels=[];info=[];links=[]
    for case in cases:
        vol,orig,inst,sp,aff,th=load_volume(case);alias=aliases[case]
        assert np.all(np.diff(orig[:,2])>0)
        ref=[r for r in recs if r['case']==case]
        if all(r['diagnosis']=='Normal' for r in ref):
            k=round(.60*(len(vol)-1))
            labels.append(dict(alias=alias,status='reference_normal',diagnosis='Normal',z_offset_mm=0))
        else:
            regs=json.loads((ADMIN/(case+'-registration.json')).read_text())
            matched=[]
            for r in ref:
                props=[reg for reg in regs if reg['ncc']>=0.88 and reg['margin']>.001 and reg['support'].get(r['lesion'],0)>=.5]
                assert len(props)==1,(case,r['lesion'])
                matched.append((r,props[0]))
            k=matched[0][1]['index']
            for r,reg in matched:
                z=orig[reg['index'],2]-orig[k,2]
                assert r['shape']=='circle' or z!=0
                x,y=reg['dx']+reg['s']*r['x'],reg['dy']+reg['s']*r['y']
                rad=reg['s']*r['radius']
                if z==0:
                    labels.append(dict(alias=alias,lesion=r['lesion'],x=round(x,4),y=round(y,4),radius=round(rad,4),diagnosis=r['diagnosis'],status='verified_center',z_offset_mm=0,shape=r['shape']))
                links.append(dict(alias=alias,case=case,lesion=r['lesion'],tif=reg['tif'],index=reg['index'],z_offset_mm=float(z),screen_x=r['x'],screen_y=r['y'],ncc=reg['ncc'],runner=reg['runner'],runner_index=reg['runner_index'],circle_or_polygon_red_support=reg['support'][r['lesion']],grid_dx=reg['dx'],grid_dy=reg['dy'],grid_scale=reg['s'],dicom_x=x,dicom_y=y))
        assert 3<=k<len(vol)-3
        low=vol[k-3:k+4]; off=orig[k-3:k+4,2]-orig[k,2]
        assert low.shape==(7,512,512) and np.allclose(np.diff(off),off[4])
        staged_npz(ROOT/'blind'/(alias+'.npz'),low=low[1:-1].astype('float32'),spacing_xy=sp,z_offsets_mm=off[1:-1])
        staged_npz(ROOT/'model_input'/(alias+'.npz'),low=low.astype('float32'),spacing_xy=sp,z_offsets_mm=off,spacing_z_mm=off[4],center_index=k)
        preview(alias,low[1:-1],off[1:-1])
        nifti=nib.Nifti1Image(vol.transpose(2,1,0),aff)
        nifti.header.set_xyzt_units('mm');nifti.set_qform(aff,code=1);nifti.set_sform(aff,code=1)
        path=ROOT/'model_input'/(alias+'-full.nii.gz')
        temporary=path.with_name('.'+alias+'-staging.nii.gz')
        nib.save(nifti,temporary)
        check=nib.load(temporary)
        assert np.allclose(check.affine,aff,atol=2e-4) and np.array_equal(check.dataobj[:,:,k-3:k+4],low.transpose(2,1,0)) and check.header.get_xyzt_units()[0]=='mm'
        assert all(np.allclose(check.affine@np.array([0,0,j,1]),np.r_[-o[0],-o[1],o[2],1],atol=.001) for j,o in enumerate(orig))
        temporary.replace(path)
        a=np.load(ROOT/'blind'/(alias+'.npz'));b=np.load(ROOT/'model_input'/(alias+'.npz'))
        assert set(a.files)=={'low','spacing_xy','z_offsets_mm'} and set(b.files)=={'low','spacing_xy','z_offsets_mm','spacing_z_mm','center_index'}
        assert np.array_equal(a['low'],b['low'][1:-1]) and np.array_equal(a['z_offsets_mm'],b['z_offsets_mm'][1:-1]) and len(check.header.extensions)==0 and not bytes(check.header['descrip']).strip(b'\0')
        info.append(dict(alias=alias,case=case,center_index=k,instance=int(inst[k]),center_z=float(orig[k,2]),total_planes=len(vol),sx=float(sp[0]),sy=float(sp[1]),thickness_mm=th,step_mm=float(off[4]),origins_lps=orig[k-3:k+4].tolist(),affine_ras=aff.tolist(),instances_low_to_high=inst[k-3:k+4].tolist()))
    csvfile(ADMIN/'labels.csv',['alias','lesion','x','y','radius','diagnosis','status','z_offset_mm','shape'],sorted(labels,key=lambda r:r['alias']))
    (ADMIN/'roi-registration.json').write_text(json.dumps(links,indent=2))
    (ADMIN/'case-geometry.json').write_text(json.dumps(info,indent=2))
    outputs=sorted(list((ROOT/'model_input').glob('U*'))+list((ROOT/'blind').glob('U*')))
    (ADMIN/'export-sha256.txt').write_text(''.join(sha(f)+'  '+str(f.relative_to(ROOT))+'\n' for f in outputs))
if __name__=='__main__':main()
