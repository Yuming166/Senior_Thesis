from prepare import *
from scipy import ndimage as ndi
def body(frame,cut):
    small=frame[::4,::4]>cut
    small[:7,:]=False
    mask=ndi.binary_closing(small,iterations=2)
    labs,count=ndi.label(mask)
    chosen=labs==np.bincount(labs.ravel())[1:].argmax()+1
    chosen=ndi.binary_fill_holes(chosen)
    yy,xx=np.where(chosen)
    return xx.mean()*4,yy.mean()*4,np.sqrt(np.mean((xx-xx.mean())**2))*4,np.sqrt(np.mean((yy-yy.mean())**2))*4
def align(im,vol,details=False):
    rgb=np.asarray(im.convert('RGB'),dtype=np.int16)
    gray=np.asarray(im.convert('L'),dtype=np.float32)
    red=(rgb[:,:,0]>rgb[:,:,1]+60)&(rgb[:,:,0]>rgb[:,:,2]+60)
    yy,xx=np.mgrid[0:512,0:512]
    oy,ox,ss=6.45,205.44,1.742
    target=map_coordinates(gray,[oy+ss*yy,ox+ss*xx],order=1)
    mask_red=map_coordinates(red.astype(float),[oy+ss*yy,ox+ss*xx],order=1)>0.0
    region=np.s_[55:450:4,30:480:4]
    # Tissue and body edges are both retained. Omit colored marks and text without using lesion information.
    mask=~ndi.maximum_filter(mask_red,size=5)[region] & (target[region]>4) & (target[region]<251)
    ys=yy[region][mask];xs=xx[region][mask]; g=target[region][mask]
    g=g-g.mean(); g=g/np.linalg.norm(g)
    tx,ty,tw,th=body(target,5)
    smoothed=np.stack([gaussian_filter(v.astype(np.float32),1.0) for v in vol])
    def corr(v,p):
        cx,cy,sc,lo,hi=p
        vals=map_coordinates(v,[cy+sc*(ys-ty),cx+sc*(xs-tx)],order=1)
        vals=np.clip(vals,lo,hi);vals-=vals.mean()
        return float(np.dot(vals,g)/max(0.00001,np.linalg.norm(vals)))
    starts=[];coa=[]
    for k,slice_ in enumerate(smoothed):
        x,y,w,h=body(slice_,-315)
        p=[x,y,(w/tw+h/th)/2,-90,150]
        starts.append(p);coa.append(corr(slice_,p))
    best=np.argsort(coa)[-6:]
    results=[]
    for k in best:
        cx,cy,sc,*_=starts[k]
        fit=minimize(lambda p:-corr(smoothed[k],p),starts[k],method='Powell',bounds=[(cx-24,cx+24),(cy-24,cy+24),(sc*.88,sc*1.12),(-250,0),(100,400)],options={'xtol':0.003,'ftol':0.000001,'maxiter':12})
        results.append((fit.fun,k,fit.x))
    _,k,p=min(results,key=lambda a:a[0])
    scores=[corr(v,p) for v in smoothed];ix=np.argsort(scores)[::-1]
    k=int(ix[0]);cx,cy,sc,lo,hi=p
    # DICOM grid x = dx + s * workbook x, likewise y.
    reg=dict(index=k,ncc=float(scores[k]),runner_index=int(ix[1]),runner=float(scores[ix[1]]),margin=float(scores[k]-scores[ix[1]]),ox=ox,oy=oy,scale=ss,dx=float(cx-sc*tx),dy=float(cy-sc*ty),s=float(sc),window=[float(lo),float(hi)],red=red)
    if details:print('seed',tx,ty,tw,th,'coarse',[(round(coa[i],3),i) for i in best],flush=True)
    return reg
