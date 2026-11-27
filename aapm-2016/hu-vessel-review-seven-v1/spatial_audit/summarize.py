import argparse
from common import OUT,read,write,load,locked
def summarize(primary=None):
    locked()
    masks=read(OUT/'官方中心及三毫米邻域的血管覆盖.csv')
    old=[r for r in read(OUT/'上轮盲读种子与本轮血管覆盖.csv') if r['old_primary']=='1']
    hypotheses=read(OUT/'本轮全部固定种子与双灶几何容差.csv') if (OUT/'本轮全部固定种子与双灶几何容差.csv').exists() else []
    summary=read(OUT/'各假设按空间域和尺度的分界对照.csv') if (OUT/'各假设按空间域和尺度的分界对照.csv').exists() else []
    pathdata=read(OUT/'各候选固定端点与屏蔽前后三维通路.csv') if (OUT/'各候选固定端点与屏蔽前后三维通路.csv').exists() else []
    secdata=read(OUT/'同一组织截面强度鞍谷对照.csv') if (OUT/'同一组织截面强度鞍谷对照.csv').exists() else []
    arms=load(OUT/'印证空间分析的匿名臂映射.json')
    table=[]
    words=[ '本轮选版及匿名观察已锁定。核对原生 CT、血管掩膜和概率图与本轮匿名图块逐体素一致，然后在相同物理网格上叠加官方位置。以下为事后空间归因。', '',
        '上一轮 high_nearz 主查亮峰与本次辅助模型：' ]
    for r in old:
        r['current_fixed_pairs']=r['current_fixed_pairs'] or '无'
        r['current_unmasked_extremum']='入选' if r['current_unmasked_extremum']=='True' else '未入选'
        r['current_screened_extremum']='入选' if r['current_screened_extremum']=='True' else '未入选'
        words.append('  {seed} 预测血管概率 {vessel_probability}，硬掩膜 {hard_at_point}，不确定带 {uncertain_band_at_point}，距最近阳性体素中心 {dist_to_nearest_mask_voxel_mm} mm。半径 3 mm 内，硬掩膜占 {mask_n_sphere3}/{n_sphere3}，不确定带占 {n_uncertain_sphere3}/{n_sphere3}，仍可参与非血管取样的实质占 {n_liver_nonvessel_sphere3}/{n_sphere3}。两次初筛归属（未屏蔽 / 屏蔽后） {current_unmasked_extremum}/{current_screened_extremum}，使用该端点的本轮假设为{current_fixed_pairs}。'.format(**r))
    names=list(dict.fromkeys(r['pair'] for r in hypotheses))
    selected=primary or []
    unknown=set(selected)-set(names)
    if unknown:raise ValueError(f'Unknown primary pair(s): {unknown}')
    words+=['',f'本轮在 L291_3 局部预提名 {len(names)} 对。']
    if not names:
        ex=read(OUT/'屏蔽前后极值与官方标记.csv')
        total=[r for r in ex if r['official']=='L291_3']
        words.append('两极性均缺合格中心端点，冻结提名总数为零。三种候选在该处均无开放、屏蔽、局部走廊或同组织截面双端点记录；屏蔽通路本身造成分离的事件也无法评估。')
        words.append(f"原始极值 {sum(r['eligible_before']=='True' for r in total)} 个，屏蔽后 {sum(r['eligible_after']=='True' for r in total)} 个。")
        for lid in ['L291_3','L291_1']:
            subset=[r for r in ex if r['official']==lid and r['eligible_after']=='True']
            lines=[]
            for pol,label in [('high','亮'),('low','暗')]:
                r=min((r for r in subset if r['polarity']==pol),key=lambda t:float(t['d3_mm']))
                inside=sum(t['polarity']==pol and t['within']=='1' for t in subset)
                lines.append(f"最近{label}峰距离 {r['d3_mm']} mm，{label}峰宽容差内 {inside} 个")
            words.append(lid+'：'+'；'.join(lines)+'。')
        words.append('中心端点要求距提示点在 10 mm 内。最近保留极值是 (2,−4,−12)，距中心 10.205 mm，未入选。中心点三候选原生强度 A/B/C 为 52/50/47 HU，原始 LD 36 HU；一次中心点强度差不能说明两灶的分界。')
    if not names:
        words.append('解盲后，距两标记最近的两个剩余亮峰可分别进入宽容差。距 L291_3 最近的亮峰同时位于两个宽容差内，位置关系有歧义。也没有冻结的版本间双点比较支持用这两个亮峰代表两处病灶。')
    if selected:words+=['读者查验的假设：'+', '.join(selected)+'。']
    for name in names:
        sub=[r for r in hypotheses if r['pair']==name]
        assert len(sub)==4
        desc=[]
        for r in sub:
            desc.append(f"{r['seed']}→{r['official']}={r['dist3_mm']} mm（面内 {r['xy_mm']}，层向 {r['axial_mm']}；宽容差 {r['within']}）")
        words.append(f"{name}，{'亮峰' if name.startswith('high') else '暗峰'}。"+'；'.join(desc)+f"。不同端点一对一匹配：宽容差 {sub[0]['both_within']}，中心五层 {sub[0]['both_within_five_layers_xy_radius']}，三维距中心≤3 mm {sub[0]['both_near3_mm']}。")
        table.append(dict(假设=name,读者明示=int(name in selected),极性='亮' if name.startswith('high') else '暗',
                     P到3毫米=sub[0]['dist3_mm'],P到1毫米=sub[1]['dist3_mm'],Q到3毫米=sub[2]['dist3_mm'],Q到1毫米=sub[3]['dist3_mm'],
                     两端均入宽容差=sub[0]['both_within'],两端均入五层容差=sub[0]['both_within_five_layers_xy_radius'],两端均距中心三毫米内=sub[0]['both_near3_mm']))
        if name not in selected and sub[0]['both_within']!='1':continue
        for row in [s for s in summary if s['pair']==name]:
            m=[r for r in pathdata if r['pair']==name and r['sigma_mm']==row['sigma_mm'] and r['mode']==row['domain']]
            by={r['arm']:r for r in m}
            def triple(field):return '/'.join(str(by[a][field]) for a in 'ABC')
            text=(f"  {row['sigma_mm']} mm / {row['domain']}。LD {row['LD']}；A/B/C {row['A']}/{row['B']}/{row['C']}。三臂同点 P {triple('signed_p_HU')}、Q {triple('signed_q_HU')}、鞍部 {triple('saddle_HU')}、弱端减鞍 {triple('dip_HU')} HU。")
            sec=[r for r in secdata if r['pair']==name and r['sigma_mm']==row['sigma_mm'] and r['mode']==row['domain'] and r['arm'] in list('ABC')]
            if len(sec)==3:
                sec_by={r['arm']:r for r in sec}
                text+=' 同组织截面弱端减中间谷 '+ '/'.join(str(sec_by[a]['q75_dip_HU']) for a in 'ABC') +' HU。'
            words.append(text)
    if len(names):
        wide=sum(int(next(r for r in hypotheses if r['pair']==n)['both_within']) for n in names)
        words.append(f'{wide}/{len(names)} 个预设假设满足宽容差双匹配。低剂量两个几何点可匹配，仅说明空间关系，不能确认极值即病灶。')
    words+=['',f'候选字母解码 {arms}。J=连通，S=两端仍在且分开，X=至少一端消失，D=限定的空间自身不通。阈值均为 LD 较弱端点的 0.35/0.50/0.65/0.80/0.90 倍。开放/屏蔽后的通路形态只用于此处归因。','',
           '官方中心受到辅助模型约束的情况（下列比例以官方中心 3 mm 球内全部体素为分母）：']
    for r in masks:
        words.append('  {reference} 中心概率 {vessel_probability}，硬掩膜 {hard_at_point}，不确定带 {uncertain_band_at_point}，距硬掩膜 {dist_to_nearest_mask_voxel_mm} mm。球内硬掩膜 {mask_n_sphere3}/{n_sphere3}，不确定带 {n_uncertain_sphere3}/{n_sphere3}，仍可取样的肝实质 {n_liver_nonvessel_sphere3}/{n_sphere3}。'.format(**r))
    words+=['','宽容差将面内官方半径与轴向 3–8 mm 容差同时应用；五层指标要求加上相对标记中心 ±2 层。本处 3 mm 欧氏距离只描述取样点是不是靠近中心。血管概率来自域外训练的辅助模型，缺少这些 AAPM 位置的人工血管标签。']
    (OUT/'双灶提名与血管空间核验.txt').write_text('\n'.join(words)+'\n')
    write('L291固定双端点的几何简表.csv',table)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',nargs='*')
    summarize(p.parse_args().pairs)
