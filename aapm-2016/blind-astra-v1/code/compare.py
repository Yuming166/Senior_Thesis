"""Compare two independently locked visual reads at the same localization protocol."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,shutil
import numpy as np
from lock import R,writecsv,main as verify
from score import rows,main as score
SOL=R.parent/'blind-sol-v1'
def index_stats(base):
    return {(int(r['confidence_min']),r['z_rule']):r for r in rows(base/'results/sensitivity.csv')}
def bootstrap(pt):
    rng=np.random.default_rng(87013)
    ix=rng.integers(len(pt),size=(50000,len(pt)))
    gt=np.array([p['references'] for p in pt])[ix].sum(axis=1)
    delta=np.array([p['astra_tp']-p['sol_tp'] for p in pt])[ix].sum(axis=1)
    return tuple(np.quantile(delta[gt>0]/gt[gt>0],[.025,.975]))
def main():
    assert (R/'locked/lock.json').is_file()
    verify()
    reference=SOL/'results/reference.csv'
    shutil.copyfile(reference,R/'results/reference.csv')
    assert all((R/f).read_bytes()==(SOL/f).read_bytes() for f in ('admin/plan.json','admin/mapping.json','code/prompt.txt','code/schema.json','code/score.py'))
    score()
    sol=index_stats(SOL);astra=index_stats(R)
    solg={r['lesion']:r for r in rows(SOL/'results/findings.csv')}
    ag={r['lesion']:r for r in rows(R/'results/findings.csv')};assert set(solg)==set(ag) and len(ag)==31
    paired=[]
    for k in sorted(ag):
        s,a=solg[k],ag[k]; assert all(s[f]==a[f] for f in ('case','lesion','diagnosis','x','y','z','z_mm','radius'))
        sh,ah=int(s['detected']),int(a['detected'])
        paired.append(dict(case=a['case'],lesion=k,diagnosis=a['diagnosis'],sol=sh,astra=ah,pattern=('both' if sh and ah else 'astra_only' if ah else 'sol_only' if sh else 'neither'),sol_candidate=s['candidate'],astra_candidate=a['candidate'],astra_nearest_xy_mm=a['nearest_xy_mm'],astra_nearest_z_mm=a['nearest_z_mm']))
    writecsv(R/'results/paired-lesions.csv',paired,list(paired[0]))
    sp={r['case']:r for r in rows(SOL/'results/per_patient.csv')}
    pt=[]
    for a in rows(R/'results/per_patient.csv'):
        s=sp[a['case']]
        pt.append(dict(case=a['case'],references=int(a['reference']),sol_tp=int(s['tp']),astra_tp=int(a['tp']),sol_fp=int(s['fp']),astra_fp=int(a['fp']),astra_misses=a['misses']))
    writecsv(R/'results/paired-patients.csv',pt,list(pt[0]))
    op=[]
    for th in (1,2,3):
        for z_rule in ('primary','z3mm','z10mm'):
            x,y=sol[th,z_rule],astra[th,z_rule]
            op.append(dict(min_confidence=th,z_rule=z_rule,sol_tp=x['tp'],astra_tp=y['tp'],sol_fp=x['fp'],astra_fp=y['fp'],sol_precision=x['precision'],astra_precision=y['precision']))
    writecsv(R/'results/paired-operating-points.csv',op,list(op[0]))
    bydx={}
    for dx in sorted({p['diagnosis'] for p in paired}):
        sel=[p for p in paired if p['diagnosis']==dx]
        bydx[dx]=dict(total=len(sel),sol=sum(p['sol'] for p in sel),astra=sum(p['astra'] for p in sel))
    ci=bootstrap(pt)
    summary=dict(packets=76,slices=2378,patients=10,source_reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                 raw_candidates={s:json.loads((d/'locked/lock.json').read_text())['raw'] for s,d in [('sol',SOL),('astra',R)]},
                 patterns=dict(Counter(p['pattern'] for p in paired)),by_diagnosis=bydx,delta_sensitivity_patient_bootstrap95=list(ci),
                 astra_only=[p['lesion'] for p in paired if p['pattern']=='astra_only'],sol_only=[p['lesion'] for p in paired if p['pattern']=='sol_only'])
    (R/'results/comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    primary=[r for r in op if r['z_rule']=='primary']
    labels={'Cancer (metastasis)':'肝转移灶','Hemangioma':'血管瘤','Benign cyst':'良性囊肿','Focal fat/focal fatty sparing':'局灶脂肪改变','Post op/Post RFA defect':'术后或消融改变','Vascular - Perfusion defect':'灌注异常'}
    report=['GPT-6.2-Astra 与 GPT-6.2-Sol 配对盲读：AAPM–Mayo 肝病灶定位',
            '10 位训练患者，2,378 张四分之一剂量切片，同一组 76 个批次。两组均仅查看按层排序的匿名图像，使用完全相同的 512 像素九宫格、固定窗位 70 / 窗宽 180、提示词、medium 推理设置与计分程序。本次未接入知识库。候选锁定后才与同一套已配准的官方关键层和圆形定位标注匹配；误报指未匹配的候选，未经临床再裁定。','',
            '最低置信度 | Sol 命中/31 | Astra 命中/31 | Sol 误报/例 | Astra 误报/例']
    for a in primary:
        report.append(f"{a['min_confidence']} | {a['sol_tp']} | {a['astra_tp']} | {int(a['sol_fp'])/10:.1f} | {int(a['astra_fp'])/10:.1f}")
    report+=['','按患者聚类重采样的灵敏度配对差值（Astra 减 Sol）95% 百分位区间：'+f'{ci[0]:+.1%} 到 {ci[1]:+.1%}，50,000 次。仅 10 位患者且每个模型只做一次完整盲读。','',
             '按官方诊断分层（符合位置即算命中，未单独评价类型判断准确率）']
    for dx,c in bydx.items():
        report.append(f"{labels.get(dx,dx)}：Sol {c['sol']}/{c['total']}，Astra {c['astra']}/{c['total']}")
    report+=['','Astra 单独命中：'+('、'.join(summary['astra_only']) or '无'),'Sol 单独命中：'+('、'.join(summary['sol_only']) or '无'),'','病例 | 参考病灶 | Sol 命中 | Astra 命中 | Sol 误报 | Astra 误报']
    for x in pt:report.append(' | '.join(str(x[k]) for k in ('case','references','sol_tp','astra_tp','sol_fp','astra_fp')))
    (R/'results/盲测对比.txt').write_text('\n'.join(report)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
