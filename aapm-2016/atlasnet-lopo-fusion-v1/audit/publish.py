"""Publish the equal-burden result and the separate train-only operating-threshold result."""
import csv
import json
from pathlib import Path


root=Path(__file__).resolve().parents[1]


def names(items):
    return '、'.join(sorted(items)) or '无'


def main():
    audit=json.loads((root/'audit/三处病灶核验.json').read_text())
    primary=audit['primary']
    fixed=audit['train_selected_thresholds']
    minimum=audit['minimum_fp_counts']
    b,h,f=(primary[k] for k in ('baseline','head','fusion'))
    truth=set(b['matches'])
    picked=set(f['matches'])
    targets=('L067_1','L192_4','L291_1','L291_3')
    rows=['十例 AAPM 低剂量 CT：固定候选位置下融合 AtlasNet 与轻量判别头','',
          f"主要比较：每例平均 {audit['actual_fp']/10:.1f} 个未匹配报警，原模型 {b['tp']}/31，单独判别头 {h['tp']}/31，融合 {f['tp']}/31。",
          '融合比原模型新增 '+names(picked-truth)+'；丢失 '+names(truth-picked)+'；保住 '+names(truth & picked)+'。',
          '每一处参考最多匹配一个候选，未匹配报警按官方标注计算。','',
          '重点病灶（原模型／判别头／融合）']
    for target in targets:
        calls=['命中' if target in primary[k]['matches'] else '漏检' for k in ('baseline','head','fusion')]
        rows.append(f"{target}　"+'／'.join(calls))
    with (root/'fusion/oof.csv').open(encoding='utf-8-sig') as handle:
        scores={r['candidate_id']:r for r in csv.DictReader(handle)}
    for lesion in targets[:3]:
        row=scores[b['matches'].get(lesion) or {'L192_4':'L192-P0001','L291_1':'L291-P0003'}[lesion]]
        rows.append(f"{lesion}：本折判别头权重 {float(row['w_head']):.2f}，原始分数 {float(row['baseline_score']):.4f}，判别头 {float(row['head_score']):.4f}，融合 {float(row['fusion_score']):.4f}。")
    rows+=['','冻结预测随阈值变化的最小报警负担。以下为同一开发集上的描述，阈值未经独立患者验证。']
    for key,val in minimum.items():
        rows.append(f"{key}：原模型 {val['baseline']/10:.1f}，单独判别头 {val['head']/10:.1f}，融合 {val['fusion']/10:.1f} 个未匹配/例。")
    rows.extend(['','仅用训练患者选择阈值，直接用于对应留出患者'])
    for k,title in [('baseline','原模型'),('fusion','融合')]:
        r=fixed[k]
        rows.append(f"{title}：检出 {r['tp']}/31，产生 {r['fp']} 个未匹配报警（每例 {r['fp']/10:.1f} 个）。其中重点病灶命中：{names(set(targets[:3]) & set(r['matches']))}。")
    rows+=['','训练设置',
           '每例的 5 个候选坐标固定，共 50 个。两项输入为原始 AtlasNet 分数和冻结编码器、轻量头的连续切片分数。按融合分数 = (1−w) × AtlasNet 分数 + w × 判别头分数计算单个候选的连续分数。',
           '每折留出 1 人；另 9 人内部再留 1 人、用 8 人重训判别头得到内层预测。每 0.05 检验一个 w，0 至 1 均包括。主要择优指标为 9 名训练患者合计最多 9 个未匹配报警时的逐灶命中；若并列，比较 5 和 18 个报警预算下的命中数之和；再次并列取较小的 w。权重按患者折确定，未按病灶类别或指定病灶作优化。',
           '预测留出患者只用基于其他 9 人训练的旧头和本折选定的 w。主要结果在全部 50 个折外分数中取相同实测误报数。训练折的阈值单独用于评估实际可达的报警水平。患者已经参与此前研究开发，本实验不能替代外部验证。',
           '各折留出患者及判别头权重：'+ '，'.join(f'{pid} {w:.2f}' for pid,w in audit['weights'].items())+'。',
           '每折都有多个权重在两个训练判据上并列；最终按预设取其中最小的判别头权重。十折中七折选到 0。这组数据难以区分多个表现相近的权重。',
           '三处囊肿 L067_4、L067_5、L143_2 的参考范围内都没有封存候选。各方法均为 0/3。']
    (root/'十例嵌套留一融合报告.txt').write_text('\n'.join(rows)+'\n')
    with (root/'每例一个误报_31处逐灶对照.csv').open(encoding='utf-8-sig') as handle:
        assert len(list(csv.DictReader(handle)))==31


if __name__=='__main__':
    main()
