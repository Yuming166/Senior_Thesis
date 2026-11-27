"""Generate the human-readable report and co-registered panels from the locked results."""
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
from measure import data,study,prior,out,sites,ids,refs,retained,missed,arms,models,vol_path,read
import json
import numpy as np
import nibabel as nib

labels={'baseline':'无引导','old':'原有保护','uniform':'统一新动作','adaptive':'智能体选择'}
action_label={'base':'无额外保护','old':'原有保护','new':'新动作'}
targets=json.loads((study/'blind/decoded_actions.json').read_text())['cases']
choices={(r['id'],r['place']):r['action'] for rows in targets.values() for r in rows}
hu=read(out/'十四位置五层HU.csv')
central={(r['lesion'],r['place'],r['arm']):float(r['ring_minus_core_HU']) for r in hu if r['offset']=='0'}
loc=read(out/'七灶逐模型定位毫米.csv')
loc_lookup={(r['lesion'],r['arm'],r['model']):r for r in loc}
table=read(out/'三组与无引导的检出报警.csv')
arm_lookup={(r['arm'],r['model']):r for r in table}
local=read(out/'配对背景区报警.csv')
global_change=read(out/'全卷成分相对无引导及旧保护的变化.csv')
simple={r['lesion']:r for r in read(out/'七灶检出配对.csv')}

def figure():
    jp='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    pic=Image.new('RGB',(1220,735),'white')
    draw=ImageDraw.Draw(pic)
    def text(x,y,t,size,color='#22373e'):
        draw.text((x,y),t,font=ImageFont.truetype(jp,size,index=2),fill=color)
    text(20,8,'无引导仍漏检的三个病灶',32)
    text(20,56,'中心层；相同肝窗（窗位 70 / 窗宽 180 HU）。每图下方为肝内环带减核心的 HU 差，及三模型的定位结果。',17)
    columns=[('low','低剂量'),('baseline','无引导'),('old','原有保护'),('uniform','统一新动作'),('adaptive','智能体选择'),('routine','常规剂量')]
    for j,(k,title) in enumerate(columns):text(173+174*j,104,title,19)
    diag={'L067_4':'囊肿','L096_3':'血管瘤','L143_4':'转移灶'}
    for i,lid in enumerate(sorted(missed)):
        case=lid.split('_')[0];s=next(s for s in sites[case] if s['id']==lid)
        cy=144+i*190
        text(15,cy+30,lid,20);text(15,cy+59,diag[lid],19)
        text(15,cy+91,action_label[choices[lid,'target']],15,'#53626a')
        x,y,z=map(round,(s['x'],s['y'],s['z']))
        for j,(k,title) in enumerate(columns):
            img=nib.load(vol_path(case,k));sx=img.header.get_zooms()[0]
            half=max(16,int(np.ceil(2.6*s['radius_mm']/sx)))
            a=np.asarray(img.dataobj[x-half:x+half+1,y-half:y+half+1,z],dtype=np.float32).T
            tile=Image.fromarray(np.rint(np.clip((a+20)*255/180,0,255)).astype('uint8')).resize((142,142),Image.Resampling.NEAREST).convert('RGB')
            pen=ImageDraw.Draw(tile);q=int(round(142*s['radius_mm']/sx/(2*half+1)))+3
            for sign in (-1,1):
                pen.line((71+sign*q,71,71+sign*(q+5),71),fill='#ffcc73')
                pen.line((71,71+sign*q,71,71+sign*(q+5)),fill='#ffcc73')
            px=164+174*j;pic.paste(tile,(px,cy))
            hit=k=='routine' or (k in arms and simple[lid][k])
            text(px,cy+146,f"{central[lid,'target',k]:.1f} HU · "+('命中' if hit else '漏检'),16,'#00685d' if hit else '#54626b')
    pic.save(out/'三处病灶同层对照.png')


def report():
    lines=['AAPM 2016 七对已知位置的三组生成比较','',
         '14 个位置在匿名状态下接受相同的动作选择。七处标注来自四名患者，无引导已命中四处。三组同时处理同一患者的标注区和配对背景区，另保留无引导参照。全部检测在整卷执行。','',
         '主要结果（假阳性代理为全队列未匹配报警；同一报警可以被多个模型发现）',
         '处理｜剩余三处新增｜原四处保留｜目标总计｜全31处｜整卷报警（CLIP / 肝病灶 / 肝血管肿瘤）｜背景新增报警位置/7']
    for a in arms:
        h=arm_lookup[a,'any']
        localpos={r['pair'] for r in local if r['arm']==a and int(r['centers_5'])}
        baselocal={r['pair'] for r in local if r['arm']=='baseline' and int(r['centers_5'])}
        new=h['added_from_three'].split('|') if h['added_from_three'] else []
        kept=h['retained_from_four'].split('|') if h['retained_from_four'] else []
        lines.append('｜'.join((labels[a],f'{len(new)}/3',f'{len(kept)}/4',h['hit_7']+'/7',h['all_31']+'/31',' / '.join(arm_lookup[a,m]['unmatched_10'] for m in models),f'{len(localpos-baselocal)}/7')))
    assert [arm_lookup[a,'any']['hit_7'] for a in arms]==['4','4','5','5']
    assert all(arm_lookup[a,'any']['other_losses']=='L291_1' for a in ('uniform','adaptive'))
    lines+=['','逐灶复核',
        '两种使用新动作的策略均新增囊肿 L067_4。CLIP 和肝病灶模型的候选都覆盖官方中心，层向误差均为0 mm，平面误差分别为0.66和0.47 mm。仍未新增的两处为 L096_3 血管瘤与 L143_4 转移灶。',
        '全31处总数维持18。新动作和智能体组的肝病灶模型把 L291_1 和 L291_3 的两个分割成分并成一个，该成分与旧保护下的两个成分分别重叠20和73个体素。最大截面中心距离第1灶轴向10 mm，超过容差，距第3灶仅2 mm，因此只匹配第3灶。这里丢失的是相邻病灶的单独检出。',
        '智能体在 L291_5 没有追加处理，因为更换参照区时灰度差不稳定，五层没有独立可追踪边缘。两种固定保护都在已检出的 L291_5 中心附近增加一个更准的 CLIP 候选，原来的外围候选还在、一对一评分下计为未匹配。智能体组的 CLIP 计数因此少1，其定位也回到接近无引导的水平。',
        '','解盲后的动作与病灶命中']
    for place,title in (('target','七个病灶位置'),('sham','七个配对背景位置')):
        count=Counter(choices[lid,place] for lid in ids)
        lines.append(f"{title}：新动作 {count['new']}，旧保护 {count['old']}，不额外处理 {count['base']}。")
    lines+=['病灶｜病灶区选项｜背景区选项｜无引导 / 旧 / 新 / 智能体的命中模型']
    for lid in ids:
        lines.append('｜'.join((lid,action_label[choices[lid,'target']],action_label[choices[lid,'sham']], ' / '.join(simple[lid][a] or '无' for a in arms))))
    lines+=['','CLIP 在原先四灶的定位误差（每个单元为平面/层向/三维毫米，缺失意为该模型未命中）','病灶｜无引导｜旧｜新｜智能体']
    for lid in sorted(retained):
        values=[]
        for a in arms:
            r=loc_lookup[lid,a,'clip_universal']
            values.append('/'.join(f"{float(r[x]):.2f}" for x in ('xy_mm','z_mm','dist3d_mm')) if int(r['detected']) else '缺失')
        lines.append('｜'.join([lid,*values]))
    lines+=['','四处共同命中的 CLIP 结果。该模型由预设指定，三模型的全部定位或漏检记录另表提供。']
    comparable=[lid for lid in sorted(retained) if all(int(loc_lookup[lid,a,'clip_universal']['detected']) for a in arms)]
    if comparable:
        lines.append(f'{len(comparable)} 处共同命中，各组3D误差中位数依次为 '+' / '.join(f"{np.median([float(loc_lookup[lid,a,'clip_universal']['dist3d_mm']) for lid in comparable]):.2f}" for a in arms)+' mm。')
    lines+=['','背景区域与整卷变化','局部主指标判断未匹配成分的最大截面中心是否落入同大小圆及中央五层；宽容差与对阳性病灶执行的层向匹配一致。体素变化还会反映已有成分边界的轻微移动。']
    for a in arms:
        selection=[r for r in local if r['arm']==a]
        sets=[{r['pair'] for r in selection if int(r[c])>0} for c in ('centers_5','centers_match_tolerance','new_voxels_vs_baseline')]
        line=f'{labels[a]}：五层内报警 {len(sets[0])}/7；较宽容差报警 {len(sets[1])}/7；出现新阳性分割体素 {len(sets[2])}/7。'
        for compare in ('baseline','old'):
            subset=[r for r in global_change if r['arm']==a and r['reference']==compare]
            line+=f" 相对{labels[compare]}，全卷全新未匹配成分 {sum(int(r['new_disjoint_unmatched']) for r in subset)}，完全消失未匹配成分 {sum(int(r['gone_disjoint_unmatched']) for r in subset)}（逐模型合计，未跨模型去重）。"
        lines.append(line)
    lines+=['','三处剩余目标的中心层肝内环带均值减核心均值（HU）','病灶｜原始低剂量｜无引导｜旧｜新｜智能体｜常规剂量']
    for lid in sorted(missed):
        lines.append('｜'.join([lid,*[f"{central[lid,'target',a]:.1f}" for a in ('low',*arms,'routine')]]))
    lines+=['','盲法与生成',
        '单个隔离读片智能体仅接触随机匿名的五层低剂量局部原图、正交重建、低剂量肝掩膜和统一的HU测量。每处同时记录可支持的层、边界、替代解剖解释，独立在无额外处理、固定旧保护和固定新动作间选择。读者未接触配对关系、阳性身份、常规剂量、输出图和检测结果。读片答卷先锁定再解码。材料制作人及事后评分人知道映射。位置与半径是干预程序故意接受的几何提示，各臂都使用相同范围。',
        '原保护按旧定义向低剂量原像素回拉，最多35%和8 HU。新动作对五层原图在两个物理尺度估计有符号的肝实质对比与边缘细节，检查邻层同号证据及局部噪声，只恢复被无引导削弱的分量；末两步扩散施加约束，单体素总修正上限20 HU。新动作比较的是整套动作；强度上限亦有改变，不能把差异单独归于边缘约束。自适应组逐点选择同一套完整动作，未据评分调整选择。十例整卷均按冻结的三检测器与31处位置一对一匹配，六例图像原封不动。',
        '七对出自四名开发患者，归属为同一患者的灶并不独立。七个阴性位置为影像上正常肝组织，三个肝缘病灶对应的对照较深。这个比较检验给定位置后的生成决策；不能用来估计全肝盲搜召回、临床诊断准确率或总体假阳性率。']
    (study/'七对已知位置三组生成对照报告.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    figure()
    report()
