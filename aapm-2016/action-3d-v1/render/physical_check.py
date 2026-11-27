"""Measure locality and evidence sensitivity. Does not read simulated target coordinates or disease labels."""
from pathlib import Path
import csv
import numpy as np
from guide import GRID
OUT=Path(__file__).resolve().parent
OLD=OUT.parents[1]/'action-evidence-v2/render'
MODES=['matched','wrong','center','twin']

def rd(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run():
    summary=[];perturb=[]
    for seed,sel in [('首轮',''),('重复','seed2')]:
        z=np.load(OUT/'matched'/sel/'outcomes.npz')
        p=z['proposal'];sp=np.c_[z['sx'],z['sy']]
        imgs={name:np.load(OUT/name/sel/'images.npy',mmap_mode='r') for name in MODES}
        per={name:[] for name in MODES}
        contrast=[]
        for i in range(len(p)):
            ni=1;vi=2
            base=imgs['matched'][i,:,0]
            standard_indices=np.array_equal(imgs['matched'][i,:,0],imgs['wrong'][i,:,0])
            assert standard_indices and np.array_equal(imgs['matched'][i,0],imgs['twin'][i,0])
            for k in range(3):
                for j in (ni,vi):
                    endpoints=p[i,j,k]
                    dist=np.linalg.norm((GRID[None]-endpoints[:,:,None,None])*sp[i,None,:,None,None],axis=1).min(axis=0)
                    mask=dist<=3.5
                    for mode in MODES:
                        change=imgs[mode][i,j,k+1]-base[j]
                        d=imgs[mode][i,j,k+1]-imgs['matched'][i,j,k+1]
                        per[mode].append((np.abs(change[mask]).mean(),np.abs(d[mask]).mean(),np.abs(change).max(),np.abs(change[dist>12]).max()))
                mask=np.linalg.norm((GRID[None]-p[i,ni,k,:, :, None,None])*sp[i,None,:,None,None],axis=1).min(axis=0)<=3.5
                contrast.append([np.abs(base[ni]-base[vi])[mask].mean()]+[np.abs(imgs[m][i,ni,k+1]-imgs[m][i,vi,k+1])[mask].mean() for m in MODES])
        delta=np.array(contrast)
        for idx,mode in enumerate(['standard',*MODES]):
            perturb.append(dict(种子=seed,动作模式=mode,双灶和分叉同址端点3点5mm内平均绝对输出差_跨候选中位HU=float(np.median(delta[:,idx]))))
        for mode,rr in per.items():
            a=np.array(rr);q=rd(OUT/mode/sel/'physics.csv');br=np.array([float(v['bridge_credibility']) for v in q])
            summary.append(dict(种子=seed,动作模式=mode,端点3点5mm内绝对动作效应均值的中位HU=round(float(np.median(a[:,0])),5),
                                对比正确邻层的对应差中位HU=round(float(np.median(a[:,1])),5),
                                所有三类场景最大单像素效应HU=round(max(float(v['max_change_hu']) for v in q),5),
                                所有三类场景端点12mm外最大单像素效应HU=round(max(float(v['max_change_beyond_12mm']) for v in q),5),
                                平均有符号图块偏移绝对值最大HU=round(max(abs(float(v['mean_change_hu'])) for v in q),5),
                                桥可信度非零比例=round(float((br>0).mean()),4),桥可信度超零点二五比例=round(float((br>.25).mean()),4)))
    save(OUT/'空间与证据敏感性.csv',summary);save(OUT/'同中心输出差.csv',perturb)
    for v in summary:print(v)
if __name__=='__main__':run()
