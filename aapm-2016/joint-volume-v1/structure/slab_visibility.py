import numpy as np
from scipy.ndimage import label
from structure import setup,OUT,BASE,LEVELS,write
def state(y,m,d,cut,mid):
    components,_=label((y>=cut)&m[None],np.ones((3,3,3),np.uint8))
    ids=[set(np.unique(components[mid][q]).tolist())-{0} for q in d]
    if min(len(x) for x in ids)==0:return 'missing'
    return 'connected' if ids[0]&ids[1] else 'separate'
def run():
    _,_,_,sites,_,_,samples=setup()
    with np.load(BASE/'data/reference.npz') as f: sig=-f['signal']
    rows=[]
    for depth,planes,mid in [('3原始连续层',[1,2,3],1),('5原始连续层',[0,1,2,3,4],2)]:
        for lv in LEVELS:
            arr=[]
            for i,(xy,m,disks,scale,gt) in enumerate(samples):
                flags=[state(sig[i,j,planes,xy[0],xy[1]],m,disks,lv*scale,mid) for j in (1,2)]
                arr.append(flags)
            rows.append(dict(数据=depth,阈值=lv,真实双灶分开=sum(a=='separate' for a,b in arr),真实分叉相连=sum(b=='connected' for a,b in arr),两种同时可分=sum(a=='separate' and b=='connected' for a,b in arr)))
    write('无噪声跨层窗口可辨性.csv',rows)
    print(rows)
if __name__=='__main__':run()
