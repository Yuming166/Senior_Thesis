"""Data provenance, physical support and fixed threshold template audit (no model scores)."""
from pathlib import Path
import csv
from itertools import combinations
import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def overlap(x, y, sx, sy, span):
    d=np.abs(x-y)
    return bool(d[0]*sx<65*sx and d[1]*sy<65*sy and d[2]*2.<span)

def group_tags(mask,points):
    ids=label(mask,structure=np.ones((3,3,3),dtype='uint8'))[0]
    track=ids[mask.shape[0]//2,np.rint(points[:,0]).astype(int),np.rint(points[:,1]).astype(int)]
    if np.any(track==0):return '未同时入支持区'
    return '连通' if track[0]==track[1] else '分离'

def main():
    with np.load(OUT/'input.npz') as f:
        v=f['vols'];cs=f['case'];sites=f['site'];sx=f['sx'];sy=f['sy']
    with np.load(OUT/'reference.npz') as f:
        signal=f['signal'];ref=f['reference'];tr=f['tracks'];side=f['branch_side'];junction=f['junction_z_mm'];point=f['xy_truth'];voxel=f['voxel_ijk'];sub=f['thin_offset_mm'];z=f['z_offset_mm']
    with np.load(ROOT/'action-evidence-v2/data/scenes.npz') as f:
        assert np.array_equal(v[:,:,1:4], f['vols']) and np.array_equal(f['xy_truth'],point)
    assert np.array_equal(ref[:,1,1],ref[:,2,1])
    assert np.isnan(tr[:,0]).all()
    ix=np.arange(len(sites));near=np.where(side>0,3,1);outside=np.where(side>0,4,0)
    d=np.linalg.norm((tr[:,:,:,0,:]-tr[:,:,:,1,:])*np.c_[sx,sy][:,None,None,:],axis=-1)
    assert np.max(d[ix,2,outside])<1e-6 and np.min(d[ix,1,outside])>0
    nsub=((z[near,None]+sub[None,:])*side[:,None]>=abs(junction)[:,None]).sum(1)
    templ=[]; audits=[]
    for i,p in enumerate(sites):
        audits.append({'site':p,'case':cs[i],'branch_side':side[i],'junction_offset_mm':junction[i],
                       'joined_native_centres_inside_three':int(d[i,2,near[i]]<1e-6),
                       'joined_subplanes_in_nearest_output':nsub[i],'near_vessel_separation_mm':d[i,2,near[i]],
                       'near_nodule_separation_mm':d[i,1,near[i]],'centre_separation_mm':d[i,1,2],
                       'outer_is_joined':int(d[i,2,outside[i]]<1e-6)})
        for j,name in ((1,'双灶'),(2,'分叉')):
            for span,vol in ((3,-signal[i,j,1:4]),(5,-signal[i,j])):
                for frac in (.25,.5,.7):
                    state=group_tags(vol>=vol.max()*frac,point[i])
                    templ.append({'site':p,'形态':name,'层数':span,'相对峰值阈值':frac,'中心双点连接状态':state})
    save('切片内合流逐位置.csv',audits);save('无噪模板连通性逐位置.csv',templ)
    totals=[]
    for j in ['双灶','分叉']:
        for span in (3,5):
            for frac in (.25,.5,.7):
                states=[x['中心双点连接状态'] for x in templ if x['形态']==j and x['层数']==span and x['相对峰值阈值']==frac]
                totals.append({'形态':j,'层数':span,'相对峰值阈值':frac,**{st:states.count(st) for st in ['连通','分离','未同时入支持区']}})
    save('无噪模板连通性汇总.csv',totals)
    overlap3=[];overlap5=[]
    for pat in np.unique(cs):
        for ia,ib in combinations(np.flatnonzero(cs==pat),2):
            if overlap(voxel[ia],voxel[ib],sx[ia],sy[ia],7.):overlap3.append((ia,ib))
            if overlap(voxel[ia],voxel[ib],sx[ia],sy[ia],11.):overlap5.append((ia,ib))
    assert len(overlap3)==0
    helper=lambda a: ' / '.join(str(round(float(x),3)) for x in [np.min(a),np.median(a),np.max(a)])
    a=int(np.sum(nsub>0));b=int(np.sum(nsub==0))
    rw=[['数据',f'原AAPM 10名开发患者、每人24个局部位置。三个同址世界分别为无插入、两个弱暗结节、连续暗分叉，重复位置和不同剂量不是独立患者。五层均来自原生低剂量CT相邻切片，无填充、复制或图像插值。采集间距2 mm，标称厚3 mm，相邻层所采组织部分重叠。'],
        ['重放',f'保留上轮采样器的随机种子557121、调用顺序和图像域部分容积积分运算。中央3层的2160幅图在全部像素上与旧NPZ精确相同；240对中央切面轨迹点逐点一致。低剂量与常规剂量网格及真实切片坐标经逐例核对。'],
        ['接口',f'input.npz存vols[240,3,5,65,65]，z偏移−4/−2/0/+2/+4 mm，末维按原NIfTI的x、y排序；仅中央三帧为输出，外两帧只用于提供相同范围的原始上下文。病例、位置、像素间距及条件名称用于索引，不应将条件名称喂给模型。'],
        ['评分',f'reference.npz仅供事后评价。signal为三种条件下五层无噪图像域插入（HU）；reference为原始常规剂量同格中央三层加同一信号，带有真实噪声、不是无噪声临床金标准。tracks是标称切面几何中心；分叉合并时两个点重合；empty轨迹为NaN。thin_tracks重复记录了每张3mm层厚内12个0.25 mm间隔薄切面的位置；投影在宽层上的合流信号可与标称面轨迹不同。'],
        ['几何可辨性',f'按绝对值三维合流距中央层最小/中位/最大为 {helper(abs(junction))} mm。3个输出中心切面内真正抵达几何合流为0/240。最近的输出厚层中，含全合流薄采样 {a}/240、没有完全合流薄采样 {b}/240；每侧层的12个薄采样中全合流个数最小/中位/最大 {helper(nsub)}。第五/第一原生输入层中心落在汇合后主干的有240/240，但未将这两层作为输出评分。'],
        ['轨迹间距',f'在朝向合流的输出标称切面（距中央层2mm），分叉的两支间距最小/中位/最大 {helper(d[ix,2,near])} mm；双灶为 {helper(d[ix,1,near])} mm。三帧适合评估分支收拢、桥增暗、强度和定位，不宜把三帧内必须看到完整Y形当硬终点。'],
        ['图块交叠',f'在每患者24处中两两检查物理包围盒，原3张输出覆盖7 mm，同患者不同输出图块交叠 {len(overlap3)} 对。外延到5个输入层（物理厚度11mm）时有 {len(overlap5)} 对图块上下文的物理包围盒交叠，涉及 {len({i for a in overlap5 for i in a})} 个位置；不把图块当独立患者，患者内整组评估。'],
        ['拓扑模板审计','以每个无噪3层或5层场景自身最大暗响应的25/50/70%固定二值化，在26邻接下检验中心层两个模拟中心的取整像素能否连接。响应较弱的端点可能不在支持区。该检查揭示层厚、阈值及距离对“连通”的影响；不应拿某一阈值的分割结果重新定义解剖真值。查看无噪模板连通性汇总.csv。'],
        ['边界','连续血管为受控暗色分叉图像域模拟，两个结节也是有限参数形态，同址局部断面对照用于实验机制；未使用独立测试集或新临床标注。']]
    (OUT/'数据与切片可见性.txt').write_text('\n\n'.join(f'{a}\n{b}' for a,b in rw)+'\n',encoding='utf-8')
    print('\n'.join(b for _,b in rw[4:7]),totals)
    # First site in the established order (independent of all results).
    i=0
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    fig,ax=plt.subplots(2,5,figsize=(11,4.7))
    for row,ty in enumerate([1,2]):
        for h,zz in enumerate(z):
            aa=ax[row,h];lim=abs(signal[i]).max()
            aa.imshow((-signal[i,ty,h]).T,origin='lower',cmap='magma',vmin=0,vmax=lim,interpolation='nearest')
            for pt in tr[i,ty,h]:aa.scatter(*pt,s=20,facecolors='none',edgecolors='cyan',lw=.8)
            aa.set_xlim(32-12/sx[i],32+12/sx[i]);aa.set_ylim(32-12/sy[i],32+12/sy[i]);aa.set_xticks([]);aa.set_yticks([])
            if row==0:aa.set_title(f'{int(zz):+} mm'+('（输入）' if h in (0,4) else '（输出）'),fontsize=10)
            if h==0:aa.set_ylabel(['模拟双灶','模拟分叉'][row])
    fig.suptitle('同一中心层，五层采样中的分叉汇合与双灶延续',fontsize=15)
    fig.text(.5,.055,f'位置 {sites[i]}。颜色表示与背景相比的模拟衰减强度，青色圆圈为标称切面上的几何轨迹点。\n中央三张输出的切面间距2 mm、层厚3 mm。此处完全合流位于z={junction[i]:+.2f} mm。',ha='center',fontsize=10)
    fig.subplots_adjust(top=.86,bottom=.18,left=.06,right=.99,wspace=.06,hspace=.06)
    fig.savefig(OUT/'五层无噪声结构示意.png',dpi=160)
if __name__=='__main__':main()
