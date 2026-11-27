from prepare import *
def main():
    info=json.loads((ADMIN/'case-geometry.json').read_text()); links=json.loads((ADMIN/'roi-registration.json').read_text())
    tests=[]
    montage=Image.new('RGB',(640,len(info)*344),'white')
    draw=ImageDraw.Draw(montage)
    for i,caseinfo in enumerate(info):
        c=caseinfo['case']; alias=caseinfo['alias']; k=caseinfo['center_index']
        vol,*_=load_volume(c)
        row=next((r for r in links if r['case']==c and r['z_offset_mm']==0),None)
        frame=np.uint8(np.clip((vol[k].astype(float)+80)*255/290,0,255))
        montage.paste(Image.fromarray(frame).resize((320,320)),(320,344*i+24))
        draw.text((8,344*i+6),f'{alias}  workbook screenshot mapped to DICOM',fill='black')
        if row is None:
            draw.text((15,344*i+90),'Official worksheet: Normal',fill='black');continue
        reg=next(r for r in json.loads((ADMIN/(c+'-registration.json')).read_text()) if r['tif']==row['tif'])
        im=Image.open(io.BytesIO(labelzip.read(reg['tif'])))
        rgb=np.asarray(im.convert('RGB'),np.int16); red=(rgb[:,:,0]>rgb[:,:,1]+60)&(rgb[:,:,0]>rgb[:,:,2]+60)
        yy,xx=np.mgrid[0:512,0:512];qu=reg['ox']+reg['scale']*(xx-reg['dx'])/reg['s'];qv=reg['oy']+reg['scale']*(yy-reg['dy'])/reg['s']
        mapped=map_coordinates(np.asarray(im.convert('L')),[qv,qu],order=1)
        border=(qu<150)|(qu>1150)|(qv<80)|(qv>830)
        redm=map_coordinates(red.astype(float),[qv,qu],order=1)>0
        # Different sampling lattice and restricted perihepatic field, no overlay pixels.
        yt,xt=np.ogrid[:512,:512]; sel=(xt>=65)&(xt<=300)&(yt>=90)&(yt<=370)&~border&~redm&(mapped>12)&(mapped<247)&((xt%3)==1)&((yt%3)==2)
        tar=mapped[sel].astype(float);score=[]
        for v in vol:
            val=np.clip(gaussian_filter(v.astype('float32'),1.0)[sel],*reg['window'])
            score.append(float(np.corrcoef(tar,val)[0,1]))
        best=int(np.argmax(score)); tests.append(dict(case=c,alias=alias,central_index=k,regional_best=best,regional_peak=score[best],regional_central_ncc=score[k],regional_neighbors=[score[k-1],score[k+1]],regional_samples=int(sel.sum())))
        draw.text((335,344*i+6),f'LDCT  k {k}',fill='black')
        col=np.stack([mapped,mapped,mapped],axis=2)
        col[redm]=[229,50,42]
        montage.paste(Image.fromarray(col).resize((320,320)),(0,344*i+24))
    montage.save(ADMIN/'visual-verification.png')
    (ADMIN/'local-verification.json').write_text(json.dumps(tests,indent=2))
if __name__=='__main__':main()
