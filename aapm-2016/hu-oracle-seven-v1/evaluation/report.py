"""Write a concise stand-alone study report from the locked paired measurements."""
from collections import defaultdict,Counter
import json
from paired_results import root,prior,out,read,arms,models,study_sites

label={'baseline':'无引导全肝扩散','target_strong':'病灶位置强保护','target_weak':'病灶位置弱备选','sham_strong':'肝组织对照强保护','sham_weak':'肝组织对照弱备选'}
short={'clip_universal':'CLIP 通用模型','liver_lesions':'肝病灶专用模型','liver_vessels':'肝血管任务的肿瘤标签'}

def format_list(items):
    return '、'.join(sorted(items)) or '无'

def generate():
    summary=read(out/'五组检出与报警.csv')
    local=read(out/'匹配区域报警.csv')
    changes=read(out/'全卷新发消失未匹配成分.csv')
    lesions=read(out/'七处逐病灶命中.csv')
    metrics=read(out/'配对五层HU.csv')
    sites=study_sites()
    old_hits={r['lesion'] for r in lesions if r['baseline']}
    rest={r['lesion'] for r in lesions}-old_hits
    target_rows=[x for x in summary if x['arm'] in ('target_strong','target_weak') and x['model']=='any']
    assert len(target_rows)==2 and all(x['target_hits']=='4' and not x['target_gains'] and not x['target_losses'] for x in target_rows)
    lines=['AAPM 2016 配对低剂量 CT · 七处已知位置保护对照','2026 年 11 月 21 日','',
           '已知位置的两种保护都保住了无引导已经找回的四处，另外三处仍漏检。七个肝组织对照区直接接受相同动作后，没有新增局部报警。十例整卷上，保护真病灶时 CLIP 模型的未匹配报警从 139 增至 140，增加发生在 L291。','','主要结果','']
    header='版本 ｜ 七处命中 ｜ 相对无引导新增 ｜ 相对无引导丢失 ｜ 全31处命中 ｜ CLIP / 肝病灶 / 肝血管的全队列未匹配报警'
    lines.append(header)
    for arm in arms:
        counts={s['model']:s for s in summary if s['arm']==arm}
        a=counts['any']
        lines.append(' ｜ '.join([label[arm],a['target_hits']+'/7',a['target_gains'] or '无',a['target_losses'] or '无',a['total_hits']+'/31',' / '.join(counts[m]['unmatched_10'] for m in models)]))
    lines+=['','L067_5 囊肿在无引导时由 CLIP 和肝病灶专用模型同时检出。两种靶点保护后，专用模型原有的 1 体素候选消失，CLIP 仍然命中。三模型并集保留了这一处。','','样本、生成和评分','',
            '七个目标分布在 L067、L096、L143、L291 四名患者。三种开源检测模型在原始四分之一剂量下全部漏掉，在配对常规剂量下至少一个模型命中。无引导全肝扩散已经命中 '+format_list(old_hits)+'；待新增的三处是 '+format_list(rest)+'。以同一既有无引导版本为基线，正靶和背景位置分别测试两种动作，未按结局逐灶挑选版本。',
            '真位置来自官方标圈，输入生成器的是位置和半径。背景取相同患者、同层、相同物理半径的影像上正常肝实质，排除已知灶和明显血管。两类位置均用中心层及其上下各两层。每个患者的多个正靶共同生成为一个版本，对照位置另外生成。这是已知正确位置的条件试验，没有让盲态智能体重新找病灶。背景区域未经病理确认。',
            '生成器为与既有实验相同的、未用对应患者训练的残差扩散模型，重放相同噪声种子。强保护向实测低剂量灰度回拉最多35%、每体素上限8 HU；弱备选保留更多实测信号，最多50%、每体素上限12 HU。局部动作不接收常规剂量像素。',
            '沿用相同三个模型和阈值，在整卷上提取全部三维连通成分；先与全训练队列31处官方位置逐模型一对一匹配，再在七处上取三模型并集。其余六人完全沿用冻结无引导结果。未匹配报警按模型分别计数，一处可被不同模型重复报警；未匹配不能单独证明病理假阳性。',
            '','七个肝组织对照区','',
            '局部报警采用与原评分一致的候选点坐标，即未匹配成分最大横截面的重心，判断其是否落入五层圆柱。另对比掩膜是否出现新阳性体素。以下各项按对照位置去重，单位均为处。']
    for arm in arms:
        rr=[r for r in local if r['arm']==arm and r['place']=='sham']
        present={r['location'] for r in rr if int(r['unmatched_centers'])}
        added={r['location'] for r in rr if int(r['entirely_new_unmatched_centers'])}
        vox={r['location'] for r in rr if int(r['newly_positive_voxels'])}
        lines.append(f"{label[arm]}：在 {len(present)}/7 处出现未匹配重心，其中 {len(added)}/7 处有与基线肿瘤掩膜完全无重叠的新未匹配成分，{len(vox)}/7 处至少有一个体素新被标为阳性。")
    lines+=['','按与病灶匹配相同的层向容差补充复核：五组均只有 L291_8 对照附近有一个既有未匹配报警，其最大截面中心离中心层 6 mm，位于五层主评价区之外。各组均没有新增报警位置。在七个对照区直接施加动作，两种动作均未增加圈内阳性分割体素。','','全卷报警的位置变化','',
            '同病例同模型逐体素对照分割。完全新发指新未匹配成分与任何基线成分都没有空间重叠；完全消失定义相反。分裂、融合、重心移动也可能改变报警数，明细表单独给出。以下数允许不同模型重复。']
    for arm in arms[1:]:
        aa=[x for x in changes if x['arm']==arm]
        born=sum(int(x['entirely_new_unmatched']) for x in aa)
        gone=sum(int(x['completely_lost_unmatched']) for x in aa)
        lines.append(f"{label[arm]}：全卷完全新发 {born} 个未匹配成分，完全消失 {gone} 个。")
    lines+=['','CLIP 多出的那一次未匹配报警来自已被无引导找回的转移灶 L291_5。两种靶点保护后都在标注中心附近新增了一个独立的小成分（强保护 4.41 mm³、弱备选 8.81 mm³）；一对一评分选中了这个更近的候选。相对官方中心，匹配点的平面误差从 12.1 mm 降至 1.2 mm，层向误差从 4 mm 降至 0 mm。之前命中的那个外围成分仍在，因而计为未匹配报警。这个病例提示同一个病灶的定位可以变准，而固定的病灶数和未匹配数会分别记作持平和增加。']
    lines+=['','已知位置是否实际改变 HU','',
            '在同一官方位置的固定核心和低剂量肝掩膜内环带上计算差值（环带均值减核心均值，单位 HU）。三处重点病例的中央层结果如下。','病灶 ｜ 原始低剂量 ｜ 无引导 ｜ 靶点强保护 ｜ 靶点弱备选 ｜ 常规剂量 ｜ 环带肝内比例']
    for r in metrics:
        if r['place']=='target' and r['offset']=='0' and r['lesion'] in rest:
            lines.append(' ｜ '.join([r['lesion'],*[f"{float(r[a+'_ring_minus_core_hu']):.2f}" for a in ('low','baseline','target_strong','target_weak','routine')],r['ring_fraction']]))
    lines+=['','结果的适用范围','',
            '常规剂量能检出按既定位置匹配来判断。L067_4 的两个命中模型均覆盖官方中心；L096_3 的 CLIP 候选和 L143_4 的肝病灶模型候选都位于标圈附近，平面中心偏差分别为 1.2 和 2.1 mm，层向偏差为 0 和 2 mm，但肿瘤掩膜未覆盖官方中心点。该指标衡量定位，不评价病灶边缘勾画质量。',
            '回拉动作保留低剂量图中已有的灰度差异，在体素层面限制了恢复幅度。上述 HU 是局部平均，不能单独说明形态或跨层结构已恢复。负值表示核心比肝内环带更亮。L096_3 和 L143_4 靠近肝缘，中央层环带在肝内的比例分别为 64.0% 和 59.5%。',
            '四名患者均来自既有开发队列。七个对照区与七个病灶的背景环中位数相差 1–4 HU；三对靠近肝缘的位置，对照中心比病灶深 8.5–13.9 mm。L291 的三个对照在预先分档的强度和梯度筛选中使用了较宽阈值，个别层面有小血管接近圈缘。七个对照的结果不足以估计总体假阳性率。',
            '全七处的逐层 HU、每模型逐病灶命中、每例每模型报警及成分位置变化在 evaluation/ 下，配对坐标及原图复核位于 sites/。']
    (root/'七处已知位置保护对照报告.txt').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':generate()
