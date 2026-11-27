"""Report both attempted and selected policies separately from the previous locked tables."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
import csv
import json

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/'results'
SEL = BASE/'selection'/'choices.json'
DET = BASE/'detection'


def read(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    selected=read(SEL)
    stamps=read(DET/'scoring_complete.json')
    assert stamps['selection_sha256']==sha256(SEL.read_bytes()).hexdigest()
    assert all(sha256((DET/key).read_bytes()).hexdigest()==v for key,v in stamps['tables_sha256'].items())
    det={row['arm']:row for row in read(DET/'all.json')['arms']}
    targets={row['arm']:row for row in read_csv(DET/'all_lesions.csv') if row['lesion']=='L143_3'}
    stats, picks=selected['metrics'],selected['choices']
    groups={'定量首轮':['quant1','quant2'],
            '无反馈重抽（所有尝试）':['repeat1','repeat2'],
            '反馈重试（所有尝试）':['fb1','fb2'],
            '无反馈重抽后按规则选定':[picks[n]['chosen'] for n in ('repeat1','repeat2')],
            '反馈重试后按规则选定':[picks[n]['chosen'] for n in ('fb1','fb2')]}
    report=['对定量低剂量 CT 增强加入一次测量反馈重试','',
            '复用既往 AAPM 病例 L143 的两个定量增强初稿和同一组四层低剂量图（128–131）。Astra 的盲读中心位于 (181,240)。每个初稿接受两种独立的一次重试。一种只重复原定量提示，另一种完整保留原提示并追加该初稿中心、周围环、灰度差的逐层带方向误差。每次均从低剂量原图生成，常规剂量与病灶标注只供评分。四个新输出全数保留，初稿不计为新生成。',
            '中心取半径 5 mm，周围环取半径 14–19 mm。灰度差 Δ 为环中位数减去中心中位数。原图四层在固定肝窗内的显示差为 64、56、51、32 灰阶。按初稿分别触发重试。重试通过空间质控，四层平均 Δ 绝对误差严格变小，且中心和环的绝对误差均不增加，环区高频幅度不超过原图的 90% 时，采用整份重试图。其他情况回到同组初稿。高频幅度混合了噪声和组织纹理，其 90% 上限为本实验预设。生成后的体积未做有针对性的灰度补偿。',
            '原图的四层 Δ、中心和周围各有目标范围。完整达标指该层 Δ 落在 90%–110%，且中心和周围各自距原灰度不超过 5 阶。生成图指标用配准后的 8 位灰阶，窗内回写的 HU 等效误差单列。','']
    group_rows=[]
    for label, names in groups.items():
        valid=[n for n in names if stats[n]['geometry_pass']]
        rec={'策略':label,'比较版本':'、'.join(names),'有效输出数':len(valid),'空间质控失败数':len(names)-len(valid)}
        for key, title in [('delta_mae','灰度差平均绝对误差'),('center_mae','中心平均绝对误差'),('ring_mae','周围平均绝对误差'),('retention','平均灰度差保留率（%）'),('hu_delta_mae','回写 HU 等效差平均绝对误差'),('hf_ratio','周围高频幅度与原图比')]:
            rec[title]=round(mean(stats[a][key] for a in valid),3) if valid else ''
        rec.update({'灰度差达标层次':sum(stats[a]['delta_in_range'] for a in valid),'三项同时达标层次':sum(stats[a]['all_in_range'] for a in valid),
                    '总测量层次':4*len(valid),'目标进前五的输出数':sum(bool(targets[a]['in_tolerance_top5']) for a in valid),
                    '检出目标的输出数':sum(det[a]['target_hit'] for a in valid),
                    '逐输出命中数':'、'.join(str(det[a]['tp']) for a in valid),'逐输出误报':'、'.join(str(det[a]['fp']) for a in valid)})
        group_rows.append(rec)
    save_csv(OUT/'反馈与无反馈重试汇总.csv',group_rows)
    for r in group_rows:
        report.append(f"{r['策略']}（{r['比较版本']}，{r['有效输出数']}/2 份通过几何质控）：灰度差平均绝对误差 {r['灰度差平均绝对误差']} 个灰阶，平均保留率 {r['平均灰度差保留率（%）']}%，灰度差达标 {r['灰度差达标层次']}/{r['总测量层次']} 层次，全部约束同时达标 {r['三项同时达标层次']}/{r['总测量层次']}。")
    report+=['','四次重试的取舍（选择在新检测输出评分前固化）']
    labels={'geometry_pass':'空间质控','delta_closer':'灰度差误差变小','center_no_worse':'中心误差不增加','ring_no_worse':'周围误差不增加','hf_below_ceiling':'环区高频幅度低于预设上限或刚好等于上限'}
    for n in ['fb1','fb2','repeat1','repeat2']:
        p=picks[n]
        failed='、'.join(labels[k] for k,v in p['checks'].items() if not v) or '无'
        report.append(f"{n} 从 {p['initial']} 出发，选定 {p['chosen']}，未通过项为 {failed}。")
    report+=['','冻结 AtlasNet 在整卷的五个盲提候选上采用其他九例低剂量确定的阈值 0.57547，一对一匹配四处参考病灶。误报计未匹配参考的报警。仅编辑本患者 234 层中的四层。','输入｜整卷命中/4｜未匹配报警｜目标进前五｜目标命中｜命中病灶']
    for n in ['raw','quant1','fb1','repeat1','quant2','fb2','repeat2','routine']:
        if n not in det:
            report.append(f'{n}｜未通过空间质控，未送检')
            continue
        r=det[n]
        in5=targets[n]['max_top5_score_in_tolerance']
        report.append(f"{n}｜{r['tp']}/4｜{r['fp']}｜{float(in5):.4f}｜{r['target_hit']}｜{r['hit_ids']}" if in5 else f"{n}｜{r['tp']}/4｜{r['fp']}｜无｜{r['target_hit']}｜{r['hit_ids']}")
    report+=['','当前为一个按既往漏检状态选定的病例、一个目标和两个生成初稿。两个分支共享相同起点，同一患者的多个切片与重复生成不可计作独立病例。生成工具未提供配对随机种子。评估对象只包括此处局部灰度和指定检测器结果，临床检出增益及正常区域假病灶风险仍需单独验证。',
             '原始提示和反馈位于 protocol/ ，生成原图位于 outputs/ ，逐层资料位于 reconstruction/ ，选版理由位于 selection/choices.json ，逐灶和候选资料位于 detection/ 。']
    (OUT/'定量提示反馈重试报告.txt').write_text('\n'.join(report)+'\n')


if __name__=='__main__':
    main()
