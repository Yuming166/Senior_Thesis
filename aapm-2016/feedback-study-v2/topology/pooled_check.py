from evaluate import *
def main():
 data=read(r/'all-pair-locations.csv');res=[]
 for arm in arms:
  sub=[v for v in data if v['strategy']==arm]
  null=sorted([float(v['score']) for v in sub if v['scenario']=='uninserted'],reverse=True);target=24
  thr=null[target] # > cut yields <=24. Calibration deliberately retrospective on all nulls.
  row={'策略':arm,'事后合并阈值':thr}
  for typ in types:
   z=[v for v in sub if v['scenario']==typ];a=[v for v in z if float(v['score'])>thr]
   row[typ+'_任意双峰']=len(a);row[typ+'_双峰均匹配']=sum(int(v['found']) for v in a)
  res.append(row)
 dump(r/'事后每策略固定24次背景报警.csv',res)
 print([(v['策略'],v['uninserted_任意双峰'],v['two_双峰均匹配'],v['y_dark_双峰均匹配'],v['y_bright_双峰均匹配']) for v in res])
 # Clean test: generated latents do not encode hidden coords: only image input & local peak prompts.
 # Matched-coordinate pair feasibility sanity check using finite Gaussian blur, labeled best-case noise-free input.
 sanity=[]
 for i in range(0,240):
  site=str(bg['site'][i]);sx,sy=map(float,[bg['sx'][i],bg['sy'][i]])
  S,pts,gap,amp=synthsignals(site,sx,sy,i%24); mask=np.hypot(ix*sx,iy*sy)<=12
  js,p,q=judge(S[:,1],sx,sy,mask)
  for j,t in enumerate(types):
   ps=np.stack([p[j],q[j]])
   dist=np.linalg.norm((ps[:,None,:]-pts[None,:,:])*[sx,sy],axis=-1)
   loc=js[j]>0 and min(max(dist[0,0],dist[1,1]),max(dist[0,1],dist[1,0]))<=3.5
   sanity.append(dict(site=site,条件=t,间距mm=gap,洁净模板匹配=int(loc),峰值=round(float(js[j]),3)))
 dump(r/'无噪声模板评分上限检查.csv',sanity)
 print([(t,gap,sum(v['洁净模板匹配'] for v in sanity if v['条件']==t and v['间距mm']==gap)) for t in ['two','y_dark','one'] for gap in (6,9,12)])
if __name__=='__main__':main()
