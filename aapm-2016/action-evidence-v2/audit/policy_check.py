from pathlib import Path
import csv
import numpy as np
from check_geometry import BASE, OUT, read, save

def main():
    s,r,vols,geo,prop=read()
    with (BASE/'policy/decisions.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    by={(row['policy'],row['site'],row['condition']):row for row in rows}
    names=['standard','first_edit','center','matched','wrong','matched_model_wrong']
    n=len(s['site'])
    assert set(names)<=set(x['policy'] for x in rows)
    actions={}
    for name in names:
        a=np.array([[int(by[name,str(site),str(t)]['action']) for t in s['conditions']] for site in s['site']])
        assert np.all((a>=0)&(a<=3))
        actions[name]=a
        if name in ['center','wrong','matched_model_wrong']:
            assert np.array_equal(a[:,1],a[:,2]),name
    fixed=geo[:,:,0]
    def res(name):
        return np.take_along_axis(geo,actions[name][:,:,None],axis=2)[:,:,0]
    results={p:res(p) for p in names}
    summary=[]
    for p in names:
        g=results[p]
        a=actions[p]
        switches=a[:,1]!=a[:,2]
        summary.append({'方法':p,'双灶纠正':int((g[:,1]&~fixed[:,1]).sum()),'双灶移错':int((fixed[:,1]&~g[:,1]).sum()),
                        '几何净纠正':int(g[:,1].sum()-fixed[:,1].sum()),'对同中心两种解剖选择不同动作':int(switches.sum()),
                        '只在双灶编辑_血管保留标准':int(((a[:,1]>0)&(a[:,2]==0)).sum()),'只在血管编辑_双灶保留标准':int(((a[:,2]>0)&(a[:,1]==0)).sum()),
                        '双灶及血管均编辑但位置不同':int((switches&(a[:,1]>0)&(a[:,2]>0)).sum())})
    save('相同中心不同解剖的决策.csv',summary)
    # Swap only the selected action across worlds; both outcomes already generated under each actual anatomy.
    # Enables isolated tests of the value of choosing a different action conditional on adjacent anatomy.
    a=actions['matched']
    ix=np.arange(n)
    cross_n=geo[ix,1,a[:,2]]
    cross_v=geo[ix,2,a[:,1]]
    paired=[]
    for c in [*np.unique(s['case']),'全部']:
        m=np.ones(n,dtype=bool) if c=='全部' else s['case']==c
        paired.append({'病例':c,'双灶用本情形动作几何命中':int(results['matched'][m,1].sum()),
                       '双灶用相同中心的血管动作几何命中':int(cross_n[m].sum()),
                       '血管用本情形动作两支几何重合':int(results['matched'][m,2].sum()),
                       '血管用相同中心的双灶动作两支几何重合':int(cross_v[m].sum())})
    save('固定生成结果仅交换动作的核对.csv',paired)
    print(summary);print(paired[-1])
if __name__=='__main__':main()
