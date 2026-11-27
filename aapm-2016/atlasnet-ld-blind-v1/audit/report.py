"""Publish the paired quantitative results only after all cases have been locked and scored."""
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/'evaluation'

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def report():
    s=json.loads((out/'summary.json').read_text())
    assert s['provenance']['manifest_sha256']==hashlib.sha256((root/'candidates/frozen.json').read_bytes()).hexdigest()
    pt=[r for r in read(out/'per_case.csv') if r['arm']=='primary_top5']
    mask=s['arms']['hard_all'];main=s['arms']['primary_top5']
    pair=s['L291_pair']['primary_top5']
    site=s['primary_cysts']
    pair_grid=read(out/'L291_pair_top5_distances.csv')
    shared_ids=set.intersection(*({r['candidate'] for r in pair_grid if r['lesion']==lid and r['eligible']=='1'} for lid in ('L291_1','L291_3')))
    cap=sum(min(int(r['references']),int(r['candidates'])) for r in pt)
    fpd=main['unmatched_per_case']
    line1=f"固定每例5个候选，10例共50个。按既有一对一位置标准覆盖 {main['matched']}/31 处（{100*main['recall']:.1f}%），漏 {main['missed']} 处，未匹配候选 {main['unmatched']} 个，平均每例 {fpd:.1f} 个。"
    lines=['AtlasNet-Tumors 在 AAPM 十例原始低剂量 CT 的盲态病灶提名', '', line1,
           f"配额下按各例实际标注数计算，理论最多命中 {cap}/31 处，至少 {31-cap} 处不能分到单独的名额。该上限假定每个可用名额的位置都理想。",
           f"囊肿覆盖 {site['matched']}/{site['references']}。命中：{'、'.join(site['hits']) or '无'}。漏掉：{'、'.join(site['misses']) or '无'}。",
           f"L291_1 对应 {pair['L291_1'] or '无匹配候选'}，L291_3 对应 {pair['L291_3'] or '无匹配候选'}。是否由两个候选分别命中：{'是' if pair['both_distinct'] else '否'}。",'',
           '逐病例。一对一指同一候选最多计入一处病灶。未匹配按本研究计作误报。',
           '病例    标注   候选   命中   漏检   未匹配   其中概率补位（命中）']
    for r in pt:lines.append(f"{r['case']:5}    {r['references']:>2}     {r['candidates']:>2}     {r['matched']:>2}      {r['missed']:>2}      {r['unmatched']:>2}       {r['peak_slots']}（{r['matched_peaks']}）")
    lines+=['','按官方诊断逐类汇总']
    for r in s['primary_diagnoses']:
        lines.append(f"{r['diagnosis']}：{r['matched']}/{r['reference']}，漏掉 {'、'.join(r['missed_lesions'].split('|')) or '无'}。")
    aa=s['primary_composition']
    lo=aa['residual_peak'];ha=aa['hard_component']
    lines+=['','候选来源和模型原始输出',
            f"Top 5 中，三维硬分割给出 {ha['candidates']} 个候选，匹配 {ha['matched']} 个。概率峰补位 {lo['candidates']} 个，匹配 {lo['matched']} 个。",
            f"另用同一批已封存的完整硬分割成分评分，共 {mask['candidates']} 个，命中 {mask['matched']}/31 处，未匹配 {mask['unmatched']} 个。这里各例候选数可不同。",
            '完整硬分割中 L291 双灶分别对应 '+str(s['L291_pair']['hard_all']['L291_1'] or '无匹配候选')+'、'+str(s['L291_pair']['hard_all']['L291_3'] or '无匹配候选')+'。','',
            'L291 解盲后在原始网格核对。局部概率为模型输出；圆柱范围沿用平面标注半径和层向容差。']
    for r in read(root/'audit/L291两处标注的原生输出核验.csv'):
        lines.append(f"{r['病灶']}：标注中心的模型概率 {float(r['中心病灶概率']):.4f}，整个位置容差圆柱内最高 {float(r['容差圆柱内最大概率']):.4f}，圆柱内硬分割 {r['容差圆柱硬阳性体素']} 个体素，涉及的三维成分编号 {r['容差圆柱相交成分'] or '无'}。中心或圆柱碰到分割与代表点命中是不同的观察。")
    for candidate in sorted(shared_ids):
        links=[r for r in pair_grid if r['candidate']==candidate]
        offsets='；'.join(f"{r['lesion']} 面内偏差 {float(r['xy_error_mm']):.2f} mm、层向偏差 {float(r['z_error_mm']):.2f} mm" for r in links)
        lines.append(f"候选 {candidate} 同时落入两个标注的容差范围。{offsets}。一对一匹配将它分给 {links[0]['officially_matched_lesion']}。")
    no_evidence=s['primary_miss_reasons'].get('no hard mask voxel in tolerance region and no eligible Top5 representative',0)
    lines.append(f"全部 {main['missed']} 处漏检中，{no_evidence} 处在位置容差内既没有硬分割体素，也没有合格的前五候选中心。")
    lines+=['','盲测条件',
            '原始四分之一剂量腹部 CT 整卷推理。模型权重为 AtlasNet-Tumors fold_all/checkpoint_final.pth。模型、推理和候选提取均不接受当前患者的病灶位置或常规剂量 CT。',
            '候选先用三维26邻接提取模型给出的全部肝病灶成分，以每个成分内最高肝病灶概率降序排列。代表点位于该成分最大横截面积的层，平面坐标取该层成分的平均位置。缺额从模型肝区的剩余概率峰补足，采用10 mm间隔。每例恰好5个，低分补位也计入误报分母。',
            '十例候选及其来源统一锁定并校验，之后才读取参考表。按同例一对一匹配，要求面内落入官方参考圆，层向容差为参考半径的毫米值，最低3 mm、最高8 mm。',
            '这里的覆盖指候选位置匹配官方标记，不表示逐体素分割合格或病理定性正确。记录的误报为尚未匹配到这31处参考的候选。本轮仅测低剂量原图。']
    (root/'十例低剂量CT盲测报告.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    report()
