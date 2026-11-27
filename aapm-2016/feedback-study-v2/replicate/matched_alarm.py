"""Exploratory development-set empirical operating point after main leave-one-patient-out analysis."""
import numpy as np,csv
from pathlib import Path
root=Path(__file__).resolve().parent; rng=np.random.default_rng(12162); sample=rng.integers(0,10,(3000,10))
def compute(casearr,samp):
    # Equal-count patient cluster, pooled null 90th percentile, include if > order statistic; ties conservative.
    ncase=samp.shape[1]; ans=[]
    for start in range(0,len(samp),250):
        x=casearr[samp[start:start+250]]
        y=x[:,:,0,:,0].reshape(len(x),-1);ti=int(np.ceil(.9*y.shape[1]))-1;th=np.partition(y,ti,axis=1)[:,ti]
        over=x[...,0]>th[:,None,None,None]
        ans.extend(np.stack([over[:,:,0,:].mean((1,2)),(over[:,:,1:,:]&(x[:,:,1:,:,1]>0)).mean((1,3))[:,0],(over[:,:,1:,:]&(x[:,:,1:,:,1]>0)).mean((1,3))[:,1]],axis=1))
    return np.asarray(ans)
def main():
    allrows=[];deltas=[];arms=['raw','first','random','best','feedback','sham','gated']
    for name,folder in [('v1',root.parents[1]/'feedback-pilot-v1'),('v2',root)]:
        with (folder/'candidate_scores.csv').open() as f:data=list(csv.DictReader(f))
        patients=sorted(set(x['case'] for x in data)); vals={}
        for st in arms:
            idx={(r['case'],r['site'],int(r['amp'])):[float(r['judge']),int(r['at_target'])] for r in data if r['strategy']==st and r['k']=='4'}
            arr=np.asarray([[[idx[c,s,a] for s in sorted({k[1] for k in idx if k[0]==c})] for a in [0,6,12]] for c in patients])
            true=compute(arr,np.arange(10)[None])[0]; boots=compute(arr,sample);vals[st]=(true,boots)
            allrows.append({'模型':name,'策略':st,'预算':4,'未插入报警数':round(true[0]*240),'6HU正确定位数':round(true[1]*240),'12HU正确定位数':round(true[2]*240),'各条件图块':240})
        for other in ['random','sham','raw']:
            ch=vals['feedback'][0]-vals[other][0];cc=vals['feedback'][1]-vals[other][1]
            for i,a in [(1,6),(2,12)]:
                q=np.percentile(cc[:,i]*100,[2.5,97.5])
                deltas.append(dict(模型=name,比较='feedback - '+other,HU=a,配对差百分点=round(ch[i]*100,3),百分位2_5=round(q[0],3),百分位97_5=round(q[1],3)))
    for f,rs in [('完全相同实验内报警数_对照.csv',allrows),('完全相同实验内报警数_患者重采样.csv',deltas)]:
        with (root/f).open('w',encoding='utf-8-sig',newline='') as w:
            writer=csv.DictWriter(w,fieldnames=list(rs[0]));writer.writeheader();writer.writerows(rs)
    print('Pooled empirical threshold from development data, not a locked test threshold:',[p for p in allrows if p['模型']=='v2'])
if __name__=='__main__':main()
