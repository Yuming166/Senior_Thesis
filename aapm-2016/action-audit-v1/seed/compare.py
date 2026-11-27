from pathlib import Path
import csv
from collections import Counter
import numpy as np
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with (OUT/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pack(rows):
    return {(r['case'],r['site'],r['scenario'],r['strategy']):(float(r['score']),int(r['found'])) for r in rows if r['strategy'] in ['feedback','random']}
def main():
    old = pack(read(ROOT/'feedback-study-v2/topology/all-pair-locations.csv'))
    new = pack(read(OUT/'第二种子原始评分.csv'))
    assert old.keys()==new.keys() and len(old)==2400
    cases=sorted({k[0] for k in old})
    units=sorted(set(k[:3] for k in old))
    def evaluate(results,cal_source, separate):
        output={}
        for idx,case in enumerate(cases):
            train=cases[idx%2::2];assert len(train)==5
            def threshold(arm):
                a=[v[0] for k,v in cal_source.items() if k[2]=='uninserted' and k[3]==arm and k[0] in train and k[0]!=case]
                assert len(a)==96
                return np.quantile(a,.9,method='inverted_cdf')
            tr,tf=threshold('random'),threshold('feedback' if separate else 'random')
            for c,s,t in (u for u in units if u[0]==case):
                rec={'标准阈值':tr,'定向阈值':tf}
                for label,arm,thr in [('标准','random',tr),('定向','feedback',tf)]:
                    val,hit=results[c,s,t,arm]
                    flag=int(val>thr);match=int(flag and hit)
                    rec[label+'报警']=flag;rec[label+'定位两靶']=match
                    rec[label+'收益']=(1 if match and t=='two' else -1)*flag
                rec['获益']=int(rec['定向收益']>rec['标准收益'])
                rec['受损']=int(rec['定向收益']<rec['标准收益'])
                rec['新增命中']=int(t=='two' and rec['定向定位两靶']>rec['标准定位两靶'])
                rec['丢失命中']=int(t=='two' and rec['定向定位两靶']<rec['标准定位两靶'])
                output[c,s,t]=rec
        return output
    summary=[];patient=[]; detail=[]
    for mode,separate in [('共同阈值',False),('各动作单独标阈',True)]:
        base=evaluate(old,old,separate)
        for cal,source in [('新种子其余病例标阈',new),('冻结原种子阈值',old)]:
            rerun=evaluate(new,source,separate)
            for c in ['全部',*cases]:
                eligible=[u for u in units if c=='全部' or c==u[0]]
                rec={'设定':mode,'标阈':cal,'病例':c,'背景数':len(eligible)//5}
                for end in ['获益','受损','新增命中','丢失命中']:
                    old_s={u for u in eligible if base[u][end]}; new_s={u for u in eligible if rerun[u][end]}
                    rec['原'+end]=len(old_s);rec['新'+end]=len(new_s)
                    rec['重现'+end]=len(old_s&new_s);rec['新出现'+end]=len(new_s-old_s)
                for rnd,stem in [(base,'原'),(rerun,'新')]:
                    for name in ['标准','定向']:
                        for typ,desc,field in [('uninserted','空背景报警','报警'),('y_dark','暗Y错拆','定位两靶'),('two','两灶同中','定位两靶')]:
                            rec[stem+name+desc]=sum(rnd[u][name+field] for u in eligible if u[2]==typ)
                (summary if c=='全部' else patient).append(rec)
            for u in units:
                detail.append({'设定':mode,'标阈':cal,'病例':u[0],'位置':u[1],'条件':u[2],**{'原'+k:v for k,v in base[u].items()},**{'新'+k:v for k,v in rerun[u].items()}})
    assert summary[0]['原获益']==26 and summary[2]['原新增命中']==5
    write('跨种子复查汇总.csv',summary);write('各病例复查.csv',patient);write('逐位置配对.csv',detail)
    for r in summary: print(r,flush=True)
if __name__=='__main__':main()
