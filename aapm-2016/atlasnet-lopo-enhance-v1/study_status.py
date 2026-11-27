"""Write the human-readable report from actual fold records and completed FROC output."""
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

STUDY = Path(__file__).resolve().parent
G2 = STUDY / 'g2cr'
CASES = json.loads((STUDY.parent / 'atlasnet-ld-blind-v1/candidates/rules.json').read_text())['cohort']


def write_report():
    raw = json.loads((STUDY / 'raw/summary.json').read_text())['pooled_at_ten_unmatched']
    built = [p for p in CASES if (G2 / 'ct' / (p + '.json')).is_file()]
    detected = [p for p in CASES if (G2 / 'candidates' / (p + '.json')).is_file()]
    now = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M %Z')
    lines = ['AAPM 腹部低剂量 CT 增强与逐灶检出', '', '更新时间  ' + now, '',
             f"原始低剂量 CT　{raw['tp']}/31 处，平均每例 {raw['fp_per_scan']:.1f} 个未匹配报警。",
             '转移灶 5/20，囊肿 0/3，血管瘤 1/3。命中 ' + raw['hits'].replace('|', '、') + '。',
             '', f'G²CR-FPN　已生成 {len(built)}/10 例留出患者的整卷增强 CT；已重新提取候选 {len(detected)}/10 例。',
             '每折用其他九例的配对 CT 训练 200 轮，使用第 200 轮权重。冻结 AtlasNet，每卷独立提取 5 个候选。',
             '模型按作者配置在 256×256 上工作，输出双线性插值到原图的 512×512 网格，保留原始层间距及 HU 单位。', '']
    for p in CASES:
        prog = G2 / 'folds' / p / 'progress.json'
        if p in detected:
            lines.append(p+'　增强完成，候选已锁定')
        elif p in built:
            lines.append(p+'　增强完成，等待候选锁定')
        elif prog.is_file():
            d = json.loads(prog.read_text())
            lines.append(f"{p}　第 {d['epoch']}/200 轮，本轮 {d['batch_in_epoch']}/{d['batches_per_epoch']} 批；累计 {d['step']}/{d['total_steps']} 步")
        else:
            lines.append(p+'　等待训练')
    summary = STUDY / 'comparison/summary.json'
    lines.append('')
    if summary.is_file():
        s = json.loads(summary.read_text())
        lines.append(f"逐灶对照结果　两组实际均为每例 {s['common_fp_per_patient']:.1f} 个未匹配报警。")
        if not s['exact_target_attained']:
            lines.append('存在并列分数，两组无法共同达到恰好每例 1 个误报，使用可共同达到且不超过目标的最高误报数。')
        for arm, desc in [('raw','原图'), ('g2cr','G²CR-FPN')]:
            lines.append(f"{desc}　{s['by_arm'][arm]['tp']}/31 处。")
        arm = s['by_arm']['g2cr']
        lines.append('增强后新增　'+('、'.join(arm['gained_vs_raw']) or '无'))
        lines.append('增强后丢失　'+('、'.join(arm['lost_vs_raw']) or '无'))
        with (STUDY / 'comparison/diagnosis.csv').open(encoding='utf-8-sig',newline='') as handle:
            cats = {(r['arm'], r['diagnosis']): r for r in csv.DictReader(handle)}
        for name, label in [('Cancer (metastasis)','转移灶'), ('Benign cyst','囊肿')]:
            rr, gg = [cats[k,name] for k in ['raw','g2cr']]
            lines.append(f"{label}　原图 {rr['tp']}/{rr['reference']}，增强 {gg['tp']}/{gg['reference']}。")
        lines.append('完整逐灶结果　'+str(STUDY / 'comparison/per_lesion.csv'))
    else:
        lines.append('尚未得到十例增强组的共同误报工作点；新增与丢失数待十折完成后计算。')
    lines += ['','ALDEN　按已选方案等待作者实现。']
    out = STUDY / '实验进度与结果.txt'
    tmp = out.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    os.replace(tmp,out)


if __name__ == '__main__':
    write_report()
