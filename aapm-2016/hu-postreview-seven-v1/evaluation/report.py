from collections import Counter
import json
from score import study,prev,read,write,out,arms,models,labels,seven

def generate():
    summary={r['arm']:r for r in read(out/'复核主终点与参照.csv')}
    positions=read(out/'八处逐病灶逐模型定位.csv')
    controls=read(out/'七个背景位置的报警.csv')
    components=read(out/'整卷新发消失成分.csv')
    get=lambda p:{(r['id'],r['place']):r for rows in json.loads(p.read_text())['cases'].values() for r in rows}
    before=get(prev/'blind/decoded_actions.json')
    after=get(study/'blind/decoded_actions.json')
    assert set(before)==set(after) and len(before)==14
    changes=[]
    for lid,place in sorted(before):
        b=before[lid,place]['action'];a=after[lid,place]['action']
        assert after[lid,place]['previous_action']==b
        assert after[lid,place]['retained']==(a==b)
        changes.append(dict(位置编号=lid,位置类别=place,复核前=b,复核后=a,是否更改=int(a!=b),匿名编号=after[lid,place]['anon_id']))
    write('十四处复核前后选择.csv',changes)
    sumroi=lambda a,k:{r['site'] for r in controls if r['arm']==a and int(r[k])}
    h=summary['review']; prior=summary['adaptive']
    arms_main=('baseline','old','uniform','adaptive','review')
    lines=['AAPM 2016 | 七对已知位置的生成后复核','','主要结果','',
       f"复核后囊肿 L067_4 命中模型：{h['cyst_hit_models'] or '无'}。肝病灶专用模型能否将 L291_1、L291_3 分成两个独立命中：{'是' if h['separate_pair']=='1' else '否'}。L291_5 的 CLIP 三维定位误差从 {float(prior['l291_5_3d']):.2f} mm 变为 {float(h['l291_5_3d']):.2f} mm。" if h['l291_5_3d'] else '复核后 CLIP 未命中 L291_5，定位误差不可计算。',
       f"七个目标检出 {h['target_hits']}/7，原有四处保留 {h['old_four_kept']}/4。全31处从 {prior['total_hits']} 到 {h['total_hits']}。相对复核前新增 {h['gained_vs_pre'] or '无'}，丢失 {h['lost_vs_pre'] or '无'}。",
       '', '各版本的整卷结果','版本 | 囊肿 | 两灶独立命中 | L291_5 误差（平面/层向/三维，mm） | 七灶/全部 | 未匹配报警（CLIP / 肝病灶 / 血管肿瘤） | 背景报警（五层/宽容差）']
    def line(a):
        r=summary[a]
        e='/'.join(f"{float(r[k]):.2f}" for k in ('l291_5_xy','l291_5_z','l291_5_3d')) if r['l291_5_3d'] else '未命中'
        return ' | '.join((labels[a],('命中' if r['cyst_hit']=='1' else '未中'),('是' if r['separate_pair']=='1' else '否'),e,f"{r['target_hits']}/7，{r['total_hits']}/31",' / '.join(r[m+'_unmatched'] for m in models),
                f"{len(sumroi(a,'five_layer_alarms'))}/7，{len(sumroi(a,'wide_tol_alarms'))}/7"))
    lines.extend(line(a) for a in arms_main)
    lines+=['','三个预设终点的逐项证据']
    for lid,ms in [('L067_4',models[:2]),('L291_1',('liver_lesions',)),('L291_3',('liver_lesions',)),('L291_5',('clip_universal',))]:
        for m in ms:
            for a in ('adaptive','review'):
                r=next(r for r in positions if r['arm']==a and r['lesion']==lid and r['model']==m)
                if int(r['hit']):
                    lines.append(f"{lid} · {m} · {labels[a]}：候选 {r['candidate']}，平面 {float(r['xy_mm']):.2f} mm，层向 {float(r['z_mm']):.2f} mm，成分体积 {float(r['volume_mm3']):.2f} mm³，官方中心{'覆盖' if r['covers_center']=='1' else '未覆盖'}。")
                else:
                    lines.append(f"{lid} · {m} · {labels[a]}：无匹配候选。")
    trace=out/'既有连接层九个分割体素的图像HU.csv'
    if trace.is_file():
        bridge=read(trace)
        differences=[abs(int(r['review'])-int(r['adaptive'])) for r in bridge]
        differences_old=[abs(int(r['old'])-int(r['adaptive'])) for r in bridge]
        lines+=['','事后局部影像核对。在复核前检测器把两个成分连接起来的中间层（z = −304 mm），取该成分的9个分割体素逐点检查CT灰度。'
                f'复核后相对复核前最大变化 {max(differences)} HU。复核前与能分开两个成分的旧保护相比，这9点的灰度最多相差 {max(differences_old)} HU。这里只取一层检测掩膜定义的体素，不能由此解释检测器整卷决策的全部原因。']
    lines+=['','背景和整卷报警']
    for k,title in (('five_layer_alarms','五层主指标'),('wide_tol_alarms','与病灶定位相同的宽容差')):
        pre=sumroi('adaptive',k);post=sumroi('review',k)
        lines.append(f"{title}：复核前 {len(pre)}/7，复核后 {len(post)}/7。新增报警位置 {len(post-pre)}/7，消失 {len(pre-post)}/7。")
    for m in models:
        cr=[r for r in components if r['model']==m]
        new=sum(int(r['new_disjoint_unmatched']) for r in cr)
        gone=sum(int(r['gone_disjoint_unmatched']) for r in cr)
        wasmatch=sum(len(r['new_unmatched_overlapping_old_match'].split('|')) for r in cr if r['new_unmatched_overlapping_old_match'])
        lines.append(f'{m}：相对复核前，全卷无旧分割重叠的新未匹配成分 {new} 个，完全消失未匹配成分 {gone} 个，现为未匹配且与既有已命中成分重叠 {wasmatch} 个。')
    masknew=sumroi('review','new_mask_voxels_vs_pre')
    lines.append('较复核前出现新增阳性分割体素的背景圆柱：'+('、'.join(sorted(masknew)) or '无')+'。候选中心新增与已存在分割边缘移动分别统计。')
    if h['clip_universal_unmatched']=='140' and prior['clip_universal_unmatched']=='139':
        lines.append('L291_5 附近，复核前由外围的 48.47 mm³ 成分匹配该灶。复核后，中心附近新出现的 17.63 mm³ 成分获得匹配；原外围成分仍在，现为 52.88 mm³，被一对一评分列为未匹配。它解释了 CLIP 全卷计数增加的1次。')
    action_labels={'base':'无引导','old':'旧保护','new':'新动作'}
    lines+=['','解盲后的动作变更']
    for place,name in (('target','七个病灶'),('sham','七个配对背景')):
        rr=[r for r in changes if r['位置类别']==place]
        lines.append(f'{name}有 {sum(r["是否更改"] for r in rr)}/7 处更换版本。')
        for r in rr:lines.append(f"{r['位置编号']}：{action_labels[r['复核前']]} → {action_labels[r['复核后']]}。")
    lines+=['','复核者对三个重点位置的原始记录（候选字母在各位置独立随机化）']
    for r in read(study/'blind/解盲后逐位置决策.csv'):
        if r['位置类别']=='target' and r['位置编号'] in ('L067_4','L291_3','L291_5'):
            lines.append(f"{r['位置编号']}：{r['低剂量过渡及层间变化']} {r['理由']}")
    lines+=['','候选库的可达性（使用前轮已知结果的病例组合，不计入盲态成绩）',
            '复核前预设用 L067 的统一新动作与其余患者的旧保护作为参照，每个患者均是以往实际完成整卷检测的版本，未逐灶相加。',line('attainable'),'',
            '方法和适用范围',
            '本轮在既有生成输出上增加一次复核：原低剂量与三个候选采用相同视野和窗宽窗位，按位置独立打乱三候选名称，显示中央五层及扩展至上下各8层的轴位和正交切面。独立读者先记录影像支持与反证，锁定后才看到待复核版本的匿名代号。不能可靠区分时保留待复核版本。读者未接触患者号、位置真伪、邻灶坐标、常规剂量、检测器分割或评分。干预仍局限于原五层圆柱。每个候选与其被选入的整卷对应区域逐体素相等。',
            '三套冻结模型在十例整卷上执行或逐一复用相同输入。用全部31个参考位置一对一匹配。报告的连通关系来自模型分割；模型将两个标记灶分开不代表病理边界被证实。七对位置来自四名反复研究的开发患者，正常肝组织为影像背景对照。成绩只反映已知位置的后处理决策，不能估计全肝盲搜性能及临床诊断效果。']
    (study/'七对位置的生成后复核报告.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':generate()
