import csv,json,hashlib,sys,importlib.util
from pathlib import Path
import numpy as np,nibabel as nib
from scipy import ndimage as nd
root=Path(__file__).resolve().parents[1];base=root.parent;out=root/'results'
sys.path.insert(0,str(base/'blind-astra-v1/code'))
spec=importlib.util.spec_from_file_location('original_match',base/'blind-astra-v1/code/score.py');sm=importlib.util.module_from_spec(spec);spec.loader.exec_module(sm)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cases=sorted(p.stem for p in (base/'detectors-v1/ct').glob('*.nii'))
maps={d['case']:a for a,d in json.loads((base/'blind-astra-v1/admin/mapping.json').read_text()).items()}
def candidates(dir,case):
    im=nib.load(dir/f'{case}.nii.gz');ct=nib.load(base/'detectors-v1/ct'/f'{case}.nii')
    assert im.shape==ct.shape and np.allclose(im.affine,ct.affine,atol=.001)
    aff=np.prod(ct.header.get_zooms()[:3]);z=json.loads((base/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm']
    ids,n=nd.label(np.asarray(im.dataobj)==1,np.ones((3,3,3),np.uint8));rows=[]
    for ix,s in enumerate(nd.find_objects(ids),1):
        mask=ids[s]==ix;area=mask.sum((0,1));kk=np.flatnonzero(area==area.max());k=int(kk[(len(kk)-1)//2]);xs,ys=np.nonzero(mask[:,:,k])
        rows.append(dict(case=case,alias=maps[case],candidate=f'{case}-{ix}',volume_mm3=round(float(mask.sum()*aff),2),x=float(xs.mean()+s[0].start),y=float(ys.mean()+s[1].start),z_mm=z[k+s[2].start]))
    return rows
def main():
    dirs={'低剂量原图':base/'detectors-v1','固定三层融合':root,'仅中心生成A':root/'genA','真实邻层生成B':root/'genB','常规剂量参考':base/'detectors-full-v1'}
    preds={}
    for arm,d in dirs.items():
        p=d/'runs/liver_lesions'
        assert all((p/f'{c}.nii.gz').is_file() for c in cases),arm
        if d in [base/'detectors-v1',base/'detectors-full-v1']:
            cand=read(p/'candidates.csv');assert hashlib.sha256((p/'candidates.csv').read_bytes()).hexdigest()==(p/'candidates.sha256').read_text().strip()
        else:
            cand=sum([candidates(p,c) for c in cases],[])
            target=p/'locked_candidates.csv';write(target,cand)
            target.with_suffix('.sha256').write_text(hashlib.sha256(target.read_bytes()).hexdigest())
        preds[arm]=cand
    refs=read(base/'blind-astra-v1/results/reference.csv')
    groups={q['病灶']:q for q in read(out/'逐病灶三层信号.csv')}
    rawarm='低剂量原图'
    found={arm:sm.match(cs,refs,None) for arm,cs in preds.items()}
    rawhits=set(found[rawarm].values())
    focus={k for k,g in groups.items() if g['分组']=='仅常规剂量检出'}
    pts=[];rows=[];summary=[];sweep=[]
    for arm,cs in preds.items():
        hits=set(found[arm].values())
        targets=sum(g['lesion'] in hits for g in refs if g['diagnosis']=='Cancer (metastasis)')
        summary.append({'输入':arm,'病例数':10,'标注总数':31,'检出':len(hits),'漏检':31-len(hits),'未匹配候选':len(cs)-len(hits),'每例未匹配':(len(cs)-len(hits))/10,'相对原图新增':len(hits-rawhits),'相对原图丢失':len(rawhits-hits),'七处重点中检出':len(hits&focus),'转移灶检出':targets})
        for case in cases:
            gt={g['lesion'] for g in refs if g['case']==case};nc=sum(c['case']==case for c in cs)
            pts.append({'输入':arm,'病例':case,'标注数':len(gt),'检出':len(gt&hits),'未匹配候选':nc-len(gt&hits)})
        pool=sorted({float(c['volume_mm3']) for c in cs},reverse=True);opts=[(0,0,float('inf'))]
        for threshold in pool:
            sub=[c for c in cs if float(c['volume_mm3'])>=threshold];nt=len(sm.match(sub,refs,None))
            opts.append((nt,len(sub)-nt,threshold))
        for budget in [.5,1.,2.]:
            nt,fp,th=max([x for x in opts if x[1]<=budget*len(cases)],key=lambda x:(x[0],-x[1],x[2]))
            sweep.append({'输入':arm,'每例未匹配上限':budget,'实际每例未匹配':fp/10,'检出':nt,'标注总数':31,'体积阈值mm3':th})
    for g in refs:
        k=g['lesion'];row={'病例':g['case'],'病灶':k,'类型':groups[k]['类型'],'前期分组':groups[k]['分组']}
        for arm in dirs:row[arm]=int(k in set(found[arm].values()))
        rows.append(row)
    assert len(rows)==31 and len(rawhits)==9 and len(focus)==7
    write(out/'整例检测汇总.csv',summary);write(out/'整例检测逐病灶.csv',rows);write(out/'整例检测逐患者.csv',pts);write(out/'按候选体积_误报上限对照.csv',sweep)
    print(summary)
if __name__=='__main__':main()
