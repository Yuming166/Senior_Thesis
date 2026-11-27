"""Make a Chinese main-endpoint table and the study report from the sealed predictions."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


root = Path(__file__).resolve().parents[1]
evaluation = root / 'evaluation'
diagnoses = {
    'Benign cyst': '良性囊肿',
    'Cancer (metastasis)': '转移灶',
    'Focal fat/focal fatty sparing': '局灶性脂肪改变',
    'Hemangioma': '血管瘤',
    'Post op/Post RFA defect': '术后或消融缺损',
    'Vascular - Perfusion defect': '血管灌注缺损',
}
changes = {'gained': '新增命中', 'lost': '丢失原命中', 'retained': '两者命中', 'neither': '两者均漏'}


def rows(name):
    with (evaluation/name).open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def idlist(value):
    return '、'.join(value.split('|')) if value else '无'


def plot(points, primary):
    font = font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, ax = plt.subplots(figsize=(7.2, 4.1), constrained_layout=True)
    for name, label, color in [('baseline','AtlasNet 原分数','#515d68'),('head','冻结编码器＋判别头','#006c75')]:
        samples = [r for r in points if r['model']==name]
        byx = {}
        for r in samples:
            fp, hit = float(r['fp_per_scan']), int(r['tp'])
            byx[fp] = max(byx.get(fp, 0), hit)
        xs = sorted(byx)
        ax.step(xs,[byx[x] for x in xs],where='post',linewidth=2.3,label=label,color=color)
        a = primary[name]
        ax.scatter([a['fp_per_scan']], [a['tp']], s=50, color=color, zorder=3)
    ax.axvline(1, linestyle=':', color='#697989', zorder=0)
    ax.set_xlim(-.04,4.3)
    ax.set_ylim(-.15,8.5)
    ax.set_yticks(range(9))
    ax.grid(axis='y',alpha=.16)
    ax.set_xlabel('平均每例未匹配报警数',fontproperties=font)
    ax.set_ylabel('命中病灶数（共 31 处）',fontproperties=font)
    ax.set_title('10 名患者留一验证 · 同一批 50 个低剂量候选',fontproperties=font,fontsize=15)
    ax.legend(prop=font,frameon=False,loc='lower right')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(root/'留一验证误报与检出.png',dpi=180,facecolor='white')
    plt.close(fig)


def main():
    result = json.loads((evaluation/'summary.json').read_text())
    assert result['oof_sha256'] == hashlib.sha256((root/'heads/oof.csv').read_bytes()).hexdigest()
    comps = {r['comparison']:r for r in result['comparisons']}
    primary = comps['pooled_matched_1.0']
    calibrated = comps['training_calibrated_1.0']
    per_lesion = [r for r in rows('per_lesion.csv') if r['comparison']==primary['comparison']]
    assert len(per_lesion)==31 and len({r['lesion'] for r in per_lesion})==31
    with (root/'每例一个误报_31处逐灶对照.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['病例','病灶','官方类别','原模型命中','判别头命中','变化','原模型匹配点','判别头匹配点','容差内全部候选'])
        for r in per_lesion:
            writer.writerow([r['pid'],r['lesion'],diagnoses[r['diagnosis']],r['baseline_hit'],r['head_hit'],
                             changes[r['change']],r['baseline_candidate'],r['head_candidate'],r['eligible_candidates']])
    geometry = result['geometry']
    assert geometry['references']==31 and geometry['candidates']==50 and geometry['patients']==10
    cysts = [r for r in per_lesion if r['diagnosis']=='Benign cyst']
    assert len(cysts)==3 and all(not r['eligible_candidates'] for r in cysts)
    lines=['冻结 AtlasNet 编码器的连续切片判别头 · AAPM 10 例低剂量 CT 留一患者验证','',
           '预先指定的主要比较为每例平均 1 个未匹配报警。原模型与新判别头均仅在每位留出患者原有的 5 个位置打分。一处报警最多匹配一处官方标注。',
           f"原模型命中 {primary['baseline']['tp']}/31，新判别头命中 {primary['head']['tp']}/31。两者均有 {primary['baseline']['fp']} 个未匹配报警。",
           f"新增：{idlist(primary['gained'])}。丢失：{idlist(primary['lost'])}。两者均命中：{idlist(primary['retained'])}。",'',
           '相同实测报警水平下的逐灶对照（在汇总的留出预测上选取比较点）',
           '平均每例未匹配　原模型命中　判别头命中　新增　丢失']
    for key in ('pooled_matched_0.5','pooled_matched_1.0','pooled_matched_2.0','pooled_matched_4.2'):
        r=comps[key]
        assert r['baseline']['fp'] == r['head']['fp']
        lines.append(f"{r['baseline']['fp_per_scan']:.1f}　　　　　　{r['baseline']['tp']}/31　　　　{r['head']['tp']}/31　　　{idlist(r['gained'])}　　　{idlist(r['lost'])}")
    lines.extend(['','每折仅用九名训练患者的候选选择阈值，再原样应用于留出患者',
                  f"原模型：{calibrated['baseline']['tp']}/31，实测 {calibrated['baseline']['fp_per_scan']:.1f} 个未匹配/例。新头：{calibrated['head']['tp']}/31，实测 {calibrated['head']['fp_per_scan']:.1f} 个未匹配/例。阈值来自训练折的样本内分数，须另行检验其校准。",
                  f"在这些训练折阈值下，新增：{idlist(calibrated['gained'])}。丢失：{idlist(calibrated['lost'])}。",'',
                  '囊肿　L067_4、L067_5、L143_2 均无候选中心落入原始容差。两模型在全部阈值下都为 0/3。适用于这一固定候选流程，不能单独衡量正确给定位置时的囊肿辨别能力。',
                  '双灶　L291_1 与 L291_3 共用一个合格候选点，无法在一对一规则下分别检出。固定 50 个候选的全队列最高覆盖为 8/31。','',
                  '训练与解释',
                  '十折按患者留一。每折使用其他九人的 45 个原候选和这些患者的全部官方病灶中心局部图块。附加的标注中心仅用于训练。输入为原始低剂量 CT，冻结的 AtlasNet 三维编码器前三个阶段产生三层区域的 672 维特征。所有标准化和八维主成分降维都在本折训练图块上拟合，仅训练带 L2 正则化的逻辑回归判别头。原始模型分数仅用于独立对照。',
                  '已知标注附近可容许的训练候选计为阳性；其余作为参考不匹配样本。每个留出患者的评分输入只有原先封存的五个候选。原模型与新头使用完全相同的一对一几何判据。未匹配报警仅表示没有对应到这批参考标注。',
                  '每折除 45 个原候选外，还有 23 至 31 个训练患者标注中心；正负样本采用类别平衡权重。三维局部图块在模型的 1 mm 网格上取 48×64×64，中央三层区域约相隔 2 mm。四个候选的图块上缘超出扫描范围，按预设在外缘补零。L067_1 所匹配候选无边界补零。',
                  '十例均曾用于方案开发。这项交叉验证评价当前读数方式在固定候选上的作用，没有评估重新定位病灶或图像增强效果。'])
    (root/'十例患者留一判别头报告.txt').write_text('\n'.join(lines)+'\n')
    plot(rows('all_score_thresholds.csv'), primary)


if __name__ == '__main__':
    main()
