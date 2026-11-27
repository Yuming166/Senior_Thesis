from itertools import combinations
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.ndimage import maximum_filter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'feedback-study-v2/topology'))
from topology import bg, types, synthsignals, filt, extract_pairs, ix, iy

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def blind_pairs(response, spacing):
    sx, sy = spacing
    mask = np.hypot(ix*sx, iy*sy) <= 12
    primary, p, q = extract_pairs(response[None], mask, sx, sy)
    if primary[0] <= -99:
        return []
    rx, ry = np.ceil(1.65 / spacing).astype(int)
    footprint = np.hypot(ix*sx, iy*sy)[32-rx:33+rx,32-ry:33+ry] <= 1.65
    peaks = np.argwhere(mask & (response >= maximum_filter(response, footprint=footprint, mode='nearest') - 1e-6))
    h = response[peaks[:,0],peaks[:,1]]
    peak_ids = np.argsort(-h)[:22]
    candidates = []
    for i,j in combinations(peak_ids,2):
        a,b=peaks[i],peaks[j]
        if not 3.4 <= np.linalg.norm((a-b)*spacing) <= 16:
            continue
        if np.array_equal([a,b],[p[0],q[0]]) or np.array_equal([b,a],[p[0],q[0]]):
            continue
        candidates.append((min(h[i],h[j]), max(h[i],h[j]), a,b))
    ordered=sorted(candidates,key=lambda item:(-item[0],-item[1]))
    return [(p[0],q[0])] + [(x[2],x[3]) for x in ordered[:4]]

def paired_error(pair, truth, spacing):
    d = np.linalg.norm((np.array(pair)[:,None] - truth[None]) * spacing,axis=2)
    return min(max(d[0,0],d[1,1]),max(d[0,1],d[1,0]))

def main():
    prior=ROOT/'feedback-evidence-v1/policy/成对动作回放.csv'
    actions={x['位置']: x for x in read(prior) if x['条件']=='two'}
    reference=ROOT/'feedback-study-v2/topology/all-pair-locations.csv'
    refs={(x['site'],x['scenario']):x for x in read(reference) if x['strategy']=='raw'}
    rows=[]
    case_ids, sites, sizes_x, sizes_y, raw = (bg[k] for k in ['case','site','sx','sy','q'])
    for i,case in enumerate(case_ids):
        site = str(sites[i]);case=str(case)
        spacing = np.array([sizes_x[i],sizes_y[i]],dtype=float)
        index=int(np.sum(case_ids[:i]==case))
        sig,truth,gap,contrast=synthsignals(site,*spacing,index)
        a=actions[site]
        benefit=float(a['定向收益'])>float(a['标准收益'])
        if benefit:
            assert float(a['定向收益'])==1
        for name in ['two','y_dark','uninserted']:
            center=raw[i,1][None] + sig[types.index(name),1][None]
            dog=(filt(center,3.6,*spacing)-filt(center,1.15,*spacing))[0]
            proposals=blind_pairs(dog,spacing)
            # The no-insert rows use the same two target coordinates solely to score chance coverage.
            errors=[paired_error(pair,truth,spacing) for pair in proposals]
            ref=refs[site,name]
            hp=[(int(ref['p1x']),int(ref['p1y'])),(int(ref['p2x']),int(ref['p2y']))]
            he=paired_error(hp,truth,spacing)
            assert abs(he-float(ref['assign_error_mm']))<1e-4
            row={'病例':case,'场景':name,'位置':site,'同址双灶动作获益':int(benefit),'间距mm':gap,'模拟对比HU':contrast,'Hessian第一对覆盖':int(ref['found']),'Hessian第一对最差定位误差mm':round(he,4),'实际候选对数至多5':len(proposals)}
            for k in [1,3,5]:
                minerr=min(errors[:k],default=float('inf'))
                row[f'DoG前{k}对覆盖']=int(minerr<=3.5)
                row[f'DoG前{k}对最小误差mm']=round(minerr,4)
            rows.append(row)
    save('盲候选覆盖逐点.csv',rows)
    summ=[]
    for typ in ['two','y_dark','uninserted']:
        for sub in ['全部','同址双灶获益','同址双灶未获益']:
            part=[r for r in rows if r['场景']==typ and (sub=='全部' or r['同址双灶动作获益']==int(sub=='同址双灶获益'))]
            summ.append({'场景':typ,'分层':sub,'合计':len(part),
                **{k:sum(v[k] for v in part) for k in ['Hessian第一对覆盖','DoG前1对覆盖','DoG前3对覆盖','DoG前5对覆盖']},
                '足5对的区域数':sum(v['实际候选对数至多5']==5 for v in part)})
    save('盲候选覆盖汇总.csv',summ)
    print(*summ,sep='\n')
if __name__=='__main__':
    main()
