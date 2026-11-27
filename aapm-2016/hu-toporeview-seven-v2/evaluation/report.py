"""Write a standalone research report for the once-locked boundary review."""
import json
from collections import Counter
from score import study,prior,read,write,metrics

out=study/'evaluation'
def selection(path):
    rows=json.loads(path.read_text())['cases']
    return {(r['id'],r['place']):r['action'] for v in rows.values() for r in v}

def report():
    before=selection(prior/'blind/decoded_actions.json')
    after=selection(study/'blind/decoded_actions.json')
    assert set(before)==set(after) and len(before)==14
    act={'base':'无引导','old':'旧保护','new':'轮廓与灰度差保护'}
    choices=[dict(病灶编号=lid,位置=place,以往选择=act[before[lid,place]],本轮选择=act[after[lid,place]],
                  更换=int(before[lid,place]!=after[lid,place])) for lid,place in sorted(before)]
    write('解盲后逐点选择对照.csv',choices)
    rs={r['arm']:r for r in read(out/'复核主终点与参照.csv')}
    bg=read(out/'七个背景位置的报警.csv')
    change=read(out/'整卷新发消失成分.csv')
    pos=read(out/'八处逐病灶逐模型定位.csv')
    previous,current=rs['adaptive'],rs['review']
    def where(a,field):
        return {r['site'] for r in bg if r['arm']==a and int(r[field])}
    def flags(a):
        return [len(where(a,f)) for f in ('five_layer_alarms','wide_tol_alarms')]
    def fmt(r,key):
        return f"{float(r[key]):.2f}" if r[key] else '未命中'
    def precision(r):
        return all(r[k]!='' for k in ('l291_5_3d','l291_5_z')) and float(r['l291_5_z'])==float(previous['l291_5_z']) and float(r['l291_5_3d'])<=float(previous['l291_5_3d'])+.01
    cyst_primary=current['cyst_hit']=='1'
    double=current['separate_pair']=='1'
    accurate=precision(current)
    status='同时实现' if cyst_primary and double and accurate else '未全部实现'
    lines=['AAPM 配对低剂量CT：加入逐层 HU 与三维连通性的双灶分界复核','',
           f"三项病灶目标{status}。L291_1 与 L291_3 独立命中：{'是' if double else '否'}；L067_4 囊肿保留：{'是' if cyst_primary else '否'}；L291_5 维持前次定位精度：{'是' if accurate else '否'}。",'',
           '版本｜L291_1和L291_3由两个成分分别命中｜囊肿命中模型｜L291_5三维误差(mm)｜原四处保留｜目标七处/全部31处｜七对照报警（五层/宽容差）｜整卷未匹配报警（CLIP/肝病灶/血管模型肿瘤通道）']
    for a in ('old','uniform','adaptive','review'):
        r=rs[a];b=flags(a)
        lines.append('｜'.join((metrics.labels[a],'是' if r['separate_pair']=='1' else '否',r['cyst_hit_models'] or '无',
                fmt(r,'l291_5_3d'),r['old_four_kept']+'/4',r['target_hits']+'/7，'+r['total_hits']+'/31',
                f'{b[0]}/7，{b[1]}/7',' / '.join(r[m+'_unmatched'] for m in metrics.models))))
    lines+=['','相对上一轮的逐病灶变化',
        f"本轮三模型并集新增 {current['gained_vs_pre'] or '无'}，丢失 {current['lost_vs_pre'] or '无'}。"]
    for lid,model in [('L291_1','liver_lesions'),('L291_3','liver_lesions'),('L067_4','clip_universal'),('L067_4','liver_lesions'),('L291_5','clip_universal')]:
        for a in ('adaptive','review'):
            r=next(r for r in pos if (r['arm'],r['lesion'],r['model'])==(a,lid,model))
            lines.append(f"{lid} · {model} · {metrics.labels[a]}："+
                         (f"候选 {r['candidate']}，面内/层向/三维误差 {fmt(r,'xy_mm')}/{fmt(r,'z_mm')}/{fmt(r,'dist3d_mm')} mm，中心覆盖 {r['covers_center']}。" if int(r['hit']) else '无匹配成分。'))
    lines+=['','背景对照与全卷候选',
        f"五层对照区新出现报警位置 {len(where('review','five_layer_alarms')-where('adaptive','five_layer_alarms'))}/7；采用与病灶相同的层向容差，新出现位置 {len(where('review','wide_tol_alarms')-where('adaptive','wide_tol_alarms'))}/7。复核后新增阳性分割体素涉及 {len(where('review','new_mask_voxels_vs_pre'))}/7 个对照区。"]
    for m in metrics.models:
        c=[r for r in change if r['model']==m]
        lines.append(f"{m}：相较前次，新出现且与任何旧成分无空间重叠的未匹配成分 {sum(int(r['new_disjoint_unmatched']) for r in c)}，完全消失的未匹配成分 {sum(int(r['gone_disjoint_unmatched']) for r in c)}。")
    lines+=['','复核选择',
        f"14处保留原版本 {sum(not r['更换'] for r in choices)}，更换 {sum(r['更换'] for r in choices)}。已知病灶 {sum(r['更换'] for r in choices if r['位置']=='target')}/7 处改选，对照 {sum(r['更换'] for r in choices if r['位置']=='sham')}/7 处改选。"]
    for r in choices:
        lines.append(f"{r['病灶编号']} · {'标记位置' if r['位置']=='target' else '配对肝组织'}：{r['以往选择']} → {r['本轮选择']}。")
    decision=next(r for r in read(study/'blind/解盲后逐位置决策.csv') if r['位置编号']=='L291_3' and r['位置类别']=='target')
    seeds=read(study/'pair_audit/双灶假设种子与标注几何距离.csv')
    main=next(r for r in seeds if r['pair']=='high_nearz' and r['seed']=='q' and r['lesion']=='L291_1')
    other=next(r for r in seeds if r['pair']=='high_zplus' and r['seed']=='q' and r['lesion']=='L291_1')
    assert main['within']=='0' and other['within']=='1'
    lines+=['','L291_3 附近的分界检查与事后种子核对',
        decision['低剂量过渡及层间变化'],decision['三候选比较'],
        '肝病灶模型在上轮与本轮均输出一个161.95 mm³成分，只匹配L291_3。原始中间层（−304 mm）的分割体素前后均为9个，旧保护为0个并分别检出两灶。这一核查描述检测掩膜，未宣称原始病灶在解剖上融合。',
        f"解盲后，主查的近同层亮峰P/Q位于L291_3中心下方6 mm的同一层，Q离第二个标记 L291_1 的中心 {float(main['dist3d_mm']):.2f} mm。另一组向上跨层的亮峰，其Q与L291_1同层且距中心 {float(other['dist3d_mm']):.2f} mm，几何上可对应两位置。该组在5个低剂量设定的比例阈值下，三个版本的状态同为细尺度 JJSXX、粗尺度 JJJSX（J=相连、S=两端存在且分开、X=至少一端未保留），未指示哪一个版本有助终末检测分别命中。种子与标记几何接近无法确认组织性质。",
        '本位置的33个初筛极值中有19个亮峰、14个暗峰。每个标记的既定几何容差内均有3个亮峰、0个暗峰。以上核对在选版锁定后执行。10/10个本轮整卷的文件摘要与上一轮完全相同，因此30项模型读数复用了核实过的相同输入；原生分割的连通关系及匹配由独立程序重算。']
    lines+=['','实验设计与范围',
        '在同一四位开发患者的七个标记位置和七个同层同大小肝实质背景上，对既有的无引导、旧保护和新动作候选加一道批量复核。对全部14处采用同一种证据计算。阅片视野由中心上下各八个层面组成，原生层间距2 mm；修改图像的范围依然限于中央五层。只给一个匿名既知位置，第二结构须从原始低剂量中提出。对原始图和三个候选使用相同坐标，核对带符号的HU变化和三维26邻域的强度连通情况。决策先在隐藏动作与上轮选择的情况下记录支持集合，再打开各点上轮选择的随机字母，有同等支持时维持。锁定后才解码与评估。',
        '定量检查分别寻找局部高密度与低密度极值，在1.25与2.25 mm两种平滑尺度、17层肝内可行区域内计算三维26邻接通路。把每条通路上最弱的信号取出来，在不同通路中选择其中最高者，得到两端之间可维持的最强连接（鞍部）。在数个从原始低剂量确定的阈值上分别报告两端仍存在且分开、已相连、或至少一端已消失，供盲态读者与原图逐层对照。强度极值也可能来自血管或噪声。',
        '14个位置共产生51种极值配对假设，24对在低剂量原图的两个尺度上都达到预设的峰间落差，27对达不到；1个位置没有合格配对。238个层面中2层缺少肝内参照，统一取该位置最近可测层的背景，未计入背景离散度。所有层按相同规则处理，未依终末检测调整。',
        '三套检测器和阈值与上轮一致，在10例整卷上先对齐全部31个官方位置。结果相同的完整输入允许核对后复用。三维分割成分对应情况由另一套流程重算；HU计算的三维连接与检测器分割的三维连接是两个不同的观测。未匹配候选不能单凭本数据等同于病理假阳性。L291_1 为七个干预病灶以外的已知相邻灶。开发者知道既往失败模式；研究反映给定位置的选版能力，不能估计临床全肝盲搜的效果。']
    (study/'七对位置的双灶分界复核报告.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()
