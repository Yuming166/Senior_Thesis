from pathlib import Path
import csv,json,collections,statistics
from lock import R
from score import rows

def main():
    tab=rows(R/'results/per_patient.csv');gt=rows(R/'results/findings.csv')
    pred=rows(R/'results/predictions_scored.csv');sens=rows(R/'results/sensitivity.csv')
    lock=json.loads((R/'locked/lock.json').read_text())
    tp=sum(int(r['tp']) for r in tab);fp=sum(int(r['fp']) for r in tab)
    txt=['GPT-6.2-Sol 肝病灶盲读 | AAPM–Mayo 2016 训练集','',
         f"候选锁定于 UTC {lock['frozen_utc']}。10 例，2,378 张四分之一剂量切片，共 {lock['packets']} 个独立读片批次。每批 34 张待判切片（末批可少于 34），边界额外提供可用的相邻一层。固定窗位 70、窗宽 180，以九宫格 JPEG 提供 512 × 512 轴位切片。模型没有病例编号、病灶位置、常规剂量图或前次试验对话。模型给出的首次有效、无工具调用的答案用于计分。未使用完整三维阅片器，也未要求所有病灶做病理分类。",'',
         f"原始候选 {lock['raw']}，预设三维去重后 {lock['unique']}。匹配官方 {len(gt)} 处标注中的 {tp} 处，漏检 {len(gt)-tp} 处；未匹配候选 {fp} 个，即每例 {fp/10:.2f} 个。灵敏度 {tp/len(gt):.1%}，候选阳性预测值 {tp/max(len(pred),1):.1%}。",'',
         '病例 | 官方病灶 | 命中 | 漏检 | 未匹配候选 | 漏检编号']
    for r in tab:txt.append(' | '.join(r[k] or '无' for k in ('case','reference','tp','fn','fp','misses')))
    txt+=['','官方诊断分层']
    for dx,n in collections.Counter(g['diagnosis'] for g in gt).items():
        k=sum(int(g['detected']) for g in gt if g['diagnosis']==dx);txt.append(f'{dx}: {k}/{n}')
    txt+=['','灵敏度检查：置信度最低值 / z 匹配规则 / 命中 / 误报每例']
    for s in sens:txt.append(f"{s['confidence_min']} / {s['z_rule']} / {s['tp']} / {float(s['fp_per_case']):.2f}")
    txt+=['','匹配以官方二维定位圈及其关键层为参考。每个候选、每处标注最多匹配一次。主规则要求中心落入官方圆，纵向距离不超过官方半径的毫米值（最小 3 mm、最大 8 mm）。官方单层标记不能定义病灶全部纵向范围；未匹配候选是相对该标注的操作性误报，未经放射科医生重新裁定。不同批次间的模型状态独立；另列固定 z 容差与高置信阈值的结果。']
    # Separate post-hoc border check. Keep the original longitudinal tolerance.
    g=next(g for g in gt if g['lesion']=='L192_4')
    txt+=['','边界案例：L192_4 最近候选的平面距离为 '+g['nearest_xy_mm']+' mm，官方圆半径为 '+f"{float(g['radius'])*float(g['sx']):.2f}"+' mm，层面差 '+g['nearest_z_mm']+' mm。该候选按主规则为未命中。事后仅将所有横向圆半径放宽一个像素、保留原纵向阈值，一对一匹配增加 L192_4 一处，总命中为 7/31。']
    (R/'results/报告.txt').write_text('\n'.join(txt)+'\n')
if __name__=='__main__':main()
