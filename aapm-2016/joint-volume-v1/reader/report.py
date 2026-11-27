from pathlib import Path
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    tab=read('盲读汇总.csv'); d=read('逐场景盲搜.csv')
    info={(r['seed'],r['mode'],r['reader'],r['rule']):r for r in tab}
    labels={'raw':'原始低剂量','linear':'固定三层1:2:1','standard':'逐层标准生成','uncoupled':'逐层独立增强','joint':'三层联合生成','twin':'同址结节/分叉互换','wrong':'同患者异址错配','template':'无噪模板'}
    stats=read('患者配对比较.csv')
    out=['三层盲读报告','10位重复使用的开发病例，240个局部背景，每个背景3种模拟。患者外标阈，每患者仅24个校准负例/条件，实际报警可高于或低于目标数。定位几何要求一一匹配两个中心且最差平面误差不超过3.5mm。三层读者在三张输出图的LoG响应融合图上独立搜索，然后读取该对峰的三层局部形态与轨迹。逻辑回归在其余同权重3人的标准首种子上只拟合一次；标签为正确定位的双灶，三层读者的1次报警代表判为有一对结节，并不等于识别良恶性。2D基线另由中心图盲搜和预测。第二种子冻结首轮逐方法阈值，模型/阈值不在测试病例更新。以下纠正、移错均相对于【逐层独立增强】。AUC是每患者同位模拟双灶场景vs连续分叉场景的排序质量，包含未定位正确场景，不能替代定位并报警。','']
    simple=[]
    for seed in ('primary','repeat'):
        for rd in ('volume','center'):
            out.append(('首种子' if seed=='primary' else '复验种子')+('  三层盲搜' if rd=='volume' else '  单中心盲搜'))
            out.append('方法 | 几何命中 | 相对逐层增强纠正/移错 | 正确定位且报警 | 空背景任意报警 | 暗Y任意报警 | 暗Y两支同位误拆 | 场景AUROC')
            for mode,name in labels.items():
                if mode=='template':continue
                r=info[seed,mode,rd,'own']
                out.append(f"{name} | {r['geom']} | {r['gains']}/{r['losses']} | {r['hits']} | {r['empty_alarm']} | {r['vessel_alarm']} | {r['vessel_split']} | {float(r['auc']):.3f}")
                simple.append(dict(种子=seed,读者=rd,方法=name,纯几何命中=r['geom'],相对逐层增强纠正=r['gains'],相对逐层增强移错=r['losses'],定位且报警=r['hits'],空报警=r['empty_alarm'],血管报警=r['vessel_alarm'],两支同位误拆=r['vessel_split'],AUROC=r['auc']))
            out+=['']
    vals=[q for q in stats if q['reader']=='volume' and q['rule']=='own' and q['joint_vs']=='uncoupled' and q['col']=='hits']
    for q in vals:
        out.append(f"联合比逐层独立增强，{q['seed']}正确定位且报警总差{q['total_diff']}，每患者差{q['diff_per_patient']}，配对患者重采样95%区间[{q['low']}, {q['high']}]。两次绘制的患者相同。")
    out+=['','无噪声模板检查']
    for rd in ('center','volume'):
        r=info['primary','template',rd,'own']
        out.append(f"{rd}读者，几何命中{r['geom']}/240，空报警{r['empty_alarm']}，双灶定位且报警{r['hits']}，血管任意报警{r['vessel_alarm']}，血管两支同位误拆{r['vessel_split']}，双灶/分叉AUROC={float(r['auc']):.3f}。报警阈值仍取真实背景上开发集另一患者的标准生成图阈值，模板没有真实组织背景，阈值计数受分布偏移限制。纯几何对两类模板都能找到两支，不能自动鉴别血管。")
    idx={(x['seed'],x['mode'],x['reader'],x['site']):x for x in d if x['scenario']=='nodules'}
    sites=sorted(set(x['site'] for x in d)); repeats=[]
    for rd in ('volume','center'):
        for metric in ('localized','correct_and_reported'):
            signs={}
            for seed in ('primary','repeat'):
                a=np.array([int(idx[seed,'joint',rd,s][metric]) for s in sites])
                b=np.array([int(idx[seed,'uncoupled',rd,s][metric]) for s in sites])
                signs[seed]=a-b
            for value,name in ((1,'纠正'),(-1,'丢失')):
                p=(signs['primary']==value);q=(signs['repeat']==value)
                repeats.append(dict(读者=rd,终点=metric,变化=name,首轮=int(p.sum()),复验=int(q.sum()),重现=int((p&q).sum()),重现位置='|'.join(np.array(sites)[p&q])))
    save('中文主表.csv',simple);save('联合相对独立的双种子位置核对.csv',repeats)
    (HERE/'三层盲读报告.txt').write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()
