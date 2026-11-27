from evaluate import *
from scipy.ndimage import map_coordinates,gaussian_filter
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
def getfeature(x,sc,sx,sy,p,q):
    mid=(p+q)/2;u=(p-q)*[sx,sy]/2;dist=np.linalg.norm(u);u=u/max(1,dist)
    vec=u/np.array([sx,sy]);orth=np.array([-u[1],u[0]])/np.array([sx,sy])
    # Points along and beside the candidate topology, including inward daughter displacement predicted by bifurcation.
    pt=np.array([mid+t*dist*vec+l*orth for t,l in [(1,0),(-1,0),(.55,0),(-.55,0),(0,0),(0,3),(0,-3),(.55,3),(.55,-3),(-.55,3),(-.55,-3)]])
    vals=np.stack([map_coordinates(xx,pt.T,order=1,mode='nearest',prefilter=False) for xx in sc])
    ep=vals[:,0:2].mean(1);inner=vals[:,2:4].mean(1);bridge=vals[:,4]-vals[:,5:7].mean(1);inner-=vals[:,7:11].mean(1)
    # view orientation unknown; take sorted inward migration responses to be direction-invariant.
    return np.array([dist,ep[1]-.5*(ep[0]+ep[2]),np.mean(ep),np.min(ep),*sorted([inner[0]-ep[0],inner[2]-ep[2]]),
                     bridge[1],max(bridge[0],bridge[2]),abs(bridge[0]-bridge[2]),abs(inner[0]-inner[2]),inner[1],np.max(inner),
                     abs(vals[:,0].mean()-vals[:,1].mean())])
def main():
 data=read(r/'all-pair-locations.csv');lookup={(x['site'],x['scenario'],x['strategy']):x for x in data};records=[]
 for i in range(240):
    site=str(bg['site'][i]);sx,sy=[float(bg[k][i]) for k in ['sx','sy']]
    S,pts,gap,amp=synthsignals(site,sx,sy,i%24);V=bg['q'][i][None]+S
    for j,t in enumerate(types):
      x=V[j];sc=filt(x,4.1,sx,sy)-filt(x,1.35,sx,sy)
      for mode in ['oracle',*arms]:
        z=lookup[site,t,'raw' if mode=='oracle' else mode];found=int(z['found']);score=float(z['score'])
        if mode=='oracle':p,q=pts;found=1
        else:p=np.array([int(z['p1x']),int(z['p1y'])]);q=np.array([int(z['p2x']),int(z['p2y'])])
        records.append(dict(case=str(bg['case'][i]),site=site,t=t,arm=mode,feat=getfeature(x,sc,sx,sy,p,q),found=found,score=score))
 for ca in sorted(set(bg['case'])):
    sel=[z for z in records if z['arm']=='raw' and z['case']!=ca and z['t'] in ['two','y_dark']]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.35,max_iter=500))
    model.fit(np.stack([z['feat'] for z in sel]),[int(z['t']=='two') for z in sel]);a=[z for z in records if z['case']==ca]
    # separate oracle AUC is trained on other patients oracle targets only and never gates candidate detections.
    oq=[z for z in records if z['arm']=='oracle' and z['case']!=ca and z['t'] in ['two','y_dark']]
    om=make_pipeline(StandardScaler(),LogisticRegression(C=.35,max_iter=500)).fit(np.stack([z['feat'] for z in oq]),[int(z['t']=='two') for z in oq])
    for isoracle in [False,True]:
     vs=[z for z in a if (z['arm']=='oracle')==isoracle]; prob=(om if isoracle else model).predict_proba(np.stack([z['feat'] for z in vs]))[:,1]
     for z,p in zip(vs,prob):z['prob']=float(p)
 # intensity threshold after verifier gating. Separate score cutoff for fair false pair burden among all controls.
 results=[]
 cases=sorted(set(bg['case']))
 for arm in ['oracle',*arms]:
   for ca in cases:
     v=[z for z in records if z['arm']==arm and z['case']==ca];neg=[z for z in records if z['arm']==arm and z['case']!=ca and z['t']=='uninserted']
     # Map rejected candidates below any admissible score. Model for these other cases never used the patients being scored as validation; reused calibration from cross-fit scores, exploratory.
     cutoff=q90([z['score'] if z['prob']>.5 else -1e5 for z in neg])
     stats=dict(方法=arm,病例=ca,原始三层信息区分双灶与暗分叉AUC=auc([z['prob'] for z in v if z['t']=='two'],[z['prob'] for z in v if z['t']=='y_dark']))
     for t in types:
       vs=[z for z in v if z['t']==t];vs=[z for z in vs if z['score']>cutoff and z['prob']>.5]
       stats[t+'_任何双峰']=len(vs);stats[t+'_各自匹配两坐标']=sum(z['found'] for z in vs)
     results.append(stats)
 dump(r/'三层佐证评分逐患者.csv',[z for z in results if z['方法']!='oracle'])
 summary=[]
 for a in ['oracle',*arms]:
    vv=[z for z in results if z['方法']==a]
    s=dict(方法=a,患者等权双灶对暗分叉AUC=round(float(np.mean([z['原始三层信息区分双灶与暗分叉AUC'] for z in vv])),4))
    for k in results[0]:
        if '_' in k:s[k]=sum(z[k] for z in vv) if a!='oracle' else ''
    summary.append(s)
 dump(r/'三层佐证评分汇总.csv',summary);print([(s['方法'],s['患者等权双灶对暗分叉AUC'],s['two_各自匹配两坐标'],s['y_dark_各自匹配两坐标'],s['uninserted_任何双峰']) for s in summary])
if __name__=='__main__':main()
