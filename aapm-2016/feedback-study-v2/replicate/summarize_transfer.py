import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def read(n):
    with (root/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
    with (root/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    data=read('paired_transfer.csv');div=read('seed_diversity.csv');cases=sorted({x['case'] for x in data})
    assert len(div)==240 and len(cases)==10
    out=[]
    for s in ['raw','first','random','best','gated','feedback','sham']:
        for k in [1,2,4]:
            for amp in [6,12]:
                batch=[q for q in data if q['strategy']==s and int(q['k'])==k and int(q['amp'])==amp]
                assert len(batch)==len(div)
                gain=np.array([float(q['gain']) for q in batch])
                if s=='raw':assert np.allclose(gain,1,atol=1e-6)
                spill=np.array([float(q['outer_rms_hu']) for q in batch])
                out.append({'策略':s,'次数':k,'插入幅度HU':amp,'已知信号幅度传递均值_理想值1':round(gain.mean(),5),'传递中位数':round(np.median(gain),5),'模板三倍标准差外额外变化RMS_HU_位置均值':round(spill.mean(),5)})
    write('已知信号保留情况.csv',out)
    print('seed SD median-of-site-medians, range',np.round(np.percentile([float(q['seed_sd_HU']) for q in div],[50,10,90]),3))
    for q in out:
        if q['次数']==4 and q['插入幅度HU']==12:print(q)
if __name__=='__main__':main()
