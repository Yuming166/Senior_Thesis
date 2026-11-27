"""One-to-one matching, patient-level counts, detection and unmatched candidate tables."""
from collections import Counter
import csv,json,math
import numpy as np
from scipy.optimize import linear_sum_assignment
from lock import R,writecsv,main as verify_lock

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def match(cs,gs,ztol):
    if not cs or not gs:return {}
    cost=np.full((len(cs),len(gs)),10000,dtype=float)
    for i,c in enumerate(cs):
        for j,g in enumerate(gs):
            if c['alias']!=g['alias']:continue
            dr=math.hypot(float(c['x'])-float(g['x']),float(c['y'])-float(g['y']))/float(g['radius'])
            limit=ztol or max(3,min(8,float(g['radius'])*float(g['sx'])))
            dz=abs(float(c['z_mm'])-float(g['z_mm']))/limit
            if dr<=1 and dz<=1:cost[i,j]=math.hypot(dr,dz)
    rr,cc=linear_sum_assignment(cost)
    return {cs[i]['candidate']:gs[j]['lesion'] for i,j in zip(rr,cc) if cost[i,j]<100}
def main():
    verify_lock();out=R/'results'
    cs=rows(R/'locked/candidates.csv');gs=rows(out/'reference.csv')
    maps=json.loads((R/'admin/mapping.json').read_text())
    pairs=match(cs,gs,None);inverse={v:k for k,v in pairs.items()}
    assert len(inverse)==len(pairs)
    cds={c['candidate']:c for c in cs}
    gtout=[]
    for g in gs:
        pred=inverse.get(g['lesion'],'');c=cds.get(pred)
        gtout.append(dict(**g,detected=int(bool(pred)),candidate=pred,xy_error_mm=round(math.hypot((float(c['x'])-float(g['x']))*float(g['sx']),(float(c['y'])-float(g['y']))*float(g['sy'])),2) if c else '',z_error_mm=round(abs(float(c['z_mm'])-float(g['z_mm'])),2) if c else ''))
    for g in gtout:
        same=[c for c in cs if c['alias']==g['alias']]
        def error(c):
            xy=math.hypot((float(g['x'])-float(c['x']))*float(g['sx']),(float(g['y'])-float(c['y']))*float(g['sy']))
            dz=abs(float(g['z_mm'])-float(c['z_mm']))
            return math.hypot(xy,dz),xy,dz
        c=min(same,key=error) if same else None
        g['nearest_candidate']=c['candidate'] if c else ''
        g['nearest_xy_mm']=round(error(c)[1],2) if c else ''
        g['nearest_z_mm']=round(error(c)[2],2) if c else ''
    writecsv(out/'findings.csv',gtout,list(gtout[0]))
    preds=[dict(**c,case=maps[c['alias']]['case'],official_match=pairs.get(c['candidate'],''),unmatched=int(c['candidate'] not in pairs)) for c in cs]
    writecsv(out/'predictions_scored.csv',preds,list(preds[0]) if preds else ['candidate','case','official_match','unmatched'])
    pt=[]
    for alias,m in sorted(maps.items(),key=lambda kv:kv[1]['case']):
        found=[g for g in gtout if g['alias']==alias];tp=sum(g['detected'] for g in found);pred=[c for c in preds if c['alias']==alias]
        pt.append(dict(case=m['case'],alias=alias,slices=len(m['slices']),reference=len(found),predicted=len(pred),tp=tp,fn=len(found)-tp,fp=len(pred)-tp,
                       misses=' '.join(g['lesion'] for g in found if not g['detected'])))
    writecsv(out/'per_patient.csv',pt,list(pt[0]))
    stat=[]
    for conf in (1,2,3):
        for label,tol in [('primary',None),('z3mm',3.),('z10mm',10.)]:
            sub=[c for c in cs if int(c['confidence'])>=conf]
            p=match(sub,gs,tol);tp=len(p);fp=len(sub)-tp
            stat.append(dict(confidence_min=conf,z_rule=label,tp=tp,fn=len(gs)-tp,fp=fp,recall=tp/len(gs),fp_per_case=fp/len(maps),precision=tp/len(sub) if sub else ''))
    writecsv(out/'sensitivity.csv',stat,list(stat[0]))
    print(pt,stat[0])
if __name__=='__main__':main()
