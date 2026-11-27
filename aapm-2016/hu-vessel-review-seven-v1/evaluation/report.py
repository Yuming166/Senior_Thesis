"""Summarize the once-locked vessel-assisted trial against its immediately preceding review."""
from pathlib import Path
import json
from score import study,prior,metrics,read,write

out=study/'evaluation'
actions={'old':'原有保护','new':'轮廓与灰度差保护','base':'无引导'}
def decisions(d):
    items=json.loads((d/'blind/decoded_actions.json').read_text())['cases']
    return {(r['id'],r['place']): r for ss in items.values() for r in ss}

def report():
    a,b=decisions(prior),decisions(study)
    assert len(a)==len(b)==14 and a.keys()==b.keys()
    choices=[dict(位置=lid,类别=place,无血管辅助=actions[a[lid,place]['action']],
                  本轮选择=actions[b[lid,place]['action']],本轮匿名编号=b[lid,place]['anon_id'],
                  更换=int(a[lid,place]['action']!=b[lid,place]['action'])) for lid,place in sorted(a)]
    write('七对位置选版变更.csv',choices)
    results={r['arm']:r for r in read(out/'复核主终点与参照.csv')}
    source=results['adaptive'];current=results['review']
    checks=read(out/'八处逐病灶逐模型定位.csv')
    bg=read(out/'七个背景位置的报警.csv')
    changes=read(out/'整卷新发消失成分.csv')
    def pos(arm,k):
        return {r['site'] for r in bg if r['arm']==arm and int(r[k])>0}
    sep=current['separate_pair']=='1'
    cyst=all(int(next(r for r in checks if r['arm']=='review' and r['model']==m and r['lesion']=='L067_4')['covers_center']) for m in ('clip_universal','liver_lesions'))
    loc=current['l291_5_3d']
    accuracy= bool(loc) and float(loc)<=float(source['l291_5_3d'])+.01 and float(current['l291_5_z'])==float(source['l291_5_z'])
    lines=['AAPM：独立肝血管分割辅助七对已知位置的生成选版','',
           '肝病灶模型对 L291_1 与 L291_3 的独立匹配：'+('成功。' if sep else '未同时匹配。'),
           'L067_4 囊肿：'+('CLIP及肝病灶模型的分割均覆盖中心。' if cyst else '请见下表逐模型中心覆盖。'),
           'L291_5 的 CLIP 三维误差：'+(f"{float(source['l291_5_3d']):.2f} → {float(loc):.2f} mm。" if loc else '本轮未匹配。'),
           f"七处目标中命中 {current['target_hits']}，全队列命中 {current['total_hits']}/31。相较上轮新增 {current['gained_vs_pre'] or '无'}，丢失 {current['lost_vs_pre'] or '无'}。",'',
           '固定候选与两次盲审的复核结果',
           '版本｜两处分别命中｜囊肿命中模型｜L291_5 三维误差(mm)｜原四灶保留｜七个目标/全31处｜对照报警（五层/宽容差）｜整卷未匹配（CLIP / 肝病灶 / 血管模型肿瘤通道）']
    for arm in ('old','uniform','adaptive','review'):
        r=results[arm]
        lines.append('｜'.join([r['version'],'是' if r['separate_pair']=='1' else '否',r['cyst_hit_models'] or '无',f"{float(r['l291_5_3d']):.2f}" if r['l291_5_3d'] else '未中',
                           r['old_four_kept']+'/4',r['target_hits']+'/7，'+r['total_hits']+'/31',
                           f"{len(pos(arm,'five_layer_alarms'))}/7，{len(pos(arm,'wide_tol_alarms'))}/7",
                           ' / '.join(r[m+'_unmatched'] for m in metrics.models)]))
    lines+=['','定位和背景核查']
    for lid,m in [('L291_1','liver_lesions'),('L291_3','liver_lesions'),('L067_4','liver_lesions'),('L067_4','clip_universal'),('L291_5','clip_universal')]:
        for arm in ('adaptive','review'):
            r=next(r for r in checks if (r['lesion'],r['model'],r['arm'])==(lid,m,arm))
            lines.append(f"{r['version']} · {lid} · {m}："+(f"候选 {r['candidate']}，体积 {r['volume_mm3']} mm³，面内/层向/三维误差 {r['xy_mm']}/{r['z_mm']}/{r['dist3d_mm']} mm，分割覆盖中心为 {r['covers_center']}。" if int(r['hit']) else '无匹配。'))
    for key,text in (('five_layer_alarms','中央五层'),('wide_tol_alarms','与阳性标记同容差')):
        base,now=pos('adaptive',key),pos('review',key)
        lines.append(f"{text}：新报警位置 {len(now-base)}/7（{'、'.join(sorted(now-base)) or '无'}），消失位置 {len(base-now)}/7。")
    for m in metrics.models:
        sub=[r for r in changes if r['model']==m]
        lines.append(f"{m}：十例整卷无旧分割空间重叠的新未匹配成分 {sum(int(r['new_disjoint_unmatched']) for r in sub)}，完全消失未匹配成分 {sum(int(r['gone_disjoint_unmatched']) for r in sub)}。")
    n=sum(r['更换'] for r in choices)
    lines+=['','匿名读片及解盲后的动作',
            f'14处共改选 {n} 处，{14-n} 处保留既有版本。']
    materials=json.loads((study/'blind/admin/materials.json').read_text())
    packet=Path(materials['packet'])
    pool=[]
    for row in choices:
        path=packet/row['本轮匿名编号']
        extrema=read(path/'extrema.csv')
        pairs=read(path/'pairs.csv')
        before={ (r['polarity'],r['relative_zyx']) for r in extrema if r['eligible_before']=='True'}
        after={ (r['polarity'],r['relative_zyx']) for r in extrema if r['eligible_after']=='True'}
        pool.append(dict(位置=row['位置'],类别=row['类别'],原始极值数=len(before),筛后极值数=len(after),
                         原极值被排除数=len(before-after),新出现极值数=len(after-before),成对假设数=len(pairs)))
    write('逐位置血管筛选与成对假设.csv',pool)
    for site_class,label in [('target','7个标记区'),('sham','7个配对背景')]:
        subset=[r for r in pool if r['类别']==site_class]
        assert len(subset)==7
        lines.append(f"{label}：{sum(r['成对假设数']>0 for r in subset)}/7 处可提名点对，共 {sum(r['成对假设数'] for r in subset)} 对。初筛极值总数 {sum(r['原始极值数'] for r in subset)}，经血管筛选后 {sum(r['筛后极值数'] for r in subset)}。同一位置可有多组假设，不能折算为病灶数。")
    for r in choices:lines.append(f"{r['位置']} · {'标记区' if r['类别']=='target' else '肝背景'}：{r['无血管辅助']} → {r['本轮选择']}。")
    evidence=study/'blind/解盲后逐位置决策.csv'
    if evidence.exists():
        rows=read(evidence)
        for r in rows:
            if r.get('位置编号')=='L291_3' and r.get('位置类别')=='target':
                lines+=['','L291_3 附近的盲态原始依据',r.get('低剂量过渡及层间变化',''),r.get('三候选比较',''),r.get('理由','')]
    lines+=['','方法、资料和适用范围',
        '对同样4个开发患者的7对位置，读者只看匿名低剂量原图、低剂量生成候选、低剂量血管预测及同一空间内的HU与连通性测量。已经给定一个中心，另一端必须从低剂量独立提出。位置及三个候选字母独立随机化。读者先锁定支持集合，再得到前轮选中的随机字母。分割模型不参与最后评分，最后的三模型掩膜与官方标签只用于解盲后核对。',
        '血管预测来自SINTEF公布的 livermask 肝内血管网络（Oslo-CoMet训练），本次没有肝血管真值用于定量评价，在影像上排除血管和漏掉真实灶的风险都应考虑。使用的血管图属于原始低剂量，三个候选共用同一组血管空间提示。研究不在既有位置之外估计盲搜能力。',
        '十例整卷按原31处标注一对一评分。L291_1是七个目标之外的已知相邻灶，两处分开必须在同一肝病灶检测器中对应两个不同的26邻接成分。宽容差报警补充中央五层指标。阴性肝背景为影像对照，未匹配报警并非病理确诊的假阳性。']
    prov=json.loads((study/'cad/results/verified.json').read_text())
    lines.append(f"已核验 {prov['evaluated_case_model_arms']} 项病例-模型组合，新推理 {prov['new_network_inferences']} 项、相同输入复用 {prov['previous_or_identical_input_reuses']} 项。")
    gap=read(study/'pair_audit/旧保护两灶之间断层的肿瘤掩膜体素.csv')
    old_gap,previous_gap,new_gap=[next(r for r in gap if r['arm']==arm) for arm in ('old','previous','review')]
    previous_seeds=[r for r in read(study/'spatial_audit/上轮盲读种子与本轮血管覆盖.csv') if r['old_primary']=='1']
    assert len(previous_seeds)==2
    intens=next(r for r in read(out/'同位置实测间隔层HU.csv') if r['区域']=='上轮检测器间隔层阳性体素' and r['版本']=='本轮')
    lines[7:7]=['解盲后追踪 L291 的双灶',
           '上轮两个亮峰的血管软分数分别为 '+'、'.join(r['vessel_probability'] for r in previous_seeds)+'，两点都被本轮血管模型圈入排除区。两个病灶官方中心各自半径 3 mm 的范围全部保留。',
           'L291_3 区域由 33 个极值筛至 21 个。留存亮峰距中心最近 10.20 mm，暗峰最近 17.41 mm。预设中心端点须在 10 mm 内，因此该区域无双端点提名，三种候选之间也无可比较的成对通路记录。仅在已知答案后，两处标记较宽的位置容差内各能找到亮峰。',
           f"原生间隔层 {new_gap['z_mm']} mm，旧保护、上轮、本轮的肝病灶检测器分别填入 {old_gap['tumor_voxels_in_reference_gap']}、{previous_gap['tumor_voxels_in_reference_gap']}、{new_gap['tumor_voxels_in_reference_gap']} 个前景体素。旧保护曾在同一检测器上将两灶分别命中。本轮按盲态规则保留原选版。",
           f"事后取间隔层上轮分割内相同的 {intens['体素数']} 个体素，将本轮图像与旧保护逐点比较，{intens['相对旧保护变化体素']} 个体素强度不同，平均绝对差 {intens['相对旧保护平均绝对差HU']} HU。这是相同位置的输入灰度差，不能单独解释非线性检测器的响应。",'']
    lines+=['','血管提示怎样进入选版',
            '以既有 TotalSegmentator 全器官任务的肝轮廓限定器官范围。血管任务采用独立训练的 Oslo-CoMet 三维网络，终末肝血管模型的肿瘤输出没有进入选版。四个患者各在整卷低剂量上预测一次。四例预测血管占肝体积0.54%至1.77%，部分高密度线状结构勾画断续。',
            '本地网络与作者 Chainer 实现在随机块和未使用标注选取的肝中心 CT 块上均给出相同逐体素类别。另在一个完整的64³低剂量CT块上逐一核对262,144个体素的实际 GPU 结果，与原实现的分类完全相同，最大概率绝对差约 0.000003。整卷适配包括对所有含肝图块运行，连续插值概率回到原始 CT 网格再以 0.5 划定核心。核心之外，概率 ≥0.20 或至核心距离 ≤1.5 mm 的组织列为不确定边缘。',
            '在血管核心和边缘以外，从17层原图提出暗点对与亮点对。固定两端，在三个版本上比较两种尺度的同点HU、五个强度阈值的三维连通性以及两端间的九个组织截面，同时核查未遮血管与遮蔽后的表现。三种候选沿用已有的无引导增强、原强度保护、轮廓与灰度差保护，本轮只决定哪种版本交给终末评分。',
            '官方权重与训练资料：https://github.com/andreped/livermask/releases/tag/trained-models-v1 ， https://github.com/andreped/livermask#segmentation-performance-metrics']
    (study/'独立血管分割辅助双灶复核报告.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()
