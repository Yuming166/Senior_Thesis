import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from PIL import Image
import numpy as np
r=Path(__file__).resolve().parents[1];root=r.parent
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def md(cols,rows):
 return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]+['| '+' | '.join(str(q) for q in row)+' |' for row in rows])
def write():
 sm=read(r/'results/整例复验汇总.csv');info={(v['输入'],v['规则']):v for v in sm};pair=read(r/'results/L291相邻病例定位核对.csv');loc=read(r/'results/逐病灶对照.csv')
 labels={'raw':'原始低剂量','fusion':'固定三层融合','first':'强生成首版','random':'4 次随机一版','best':'4 次择优','feedback':'单峰定向反馈','sham':'单峰错位反馈','topo_best':'双峰择优','topo_fb':'双峰/桥定向反馈','topo_sham':'双峰/桥错位反馈','routine':'原始常规剂量'}
 tab=[];vis=[]
 for arm,name in labels.items():
  a,b=[info[arm,rule] for rule in ['全收','留一校准1']];tab.append([name,a['命中'],a['转移灶命中_总20'],a['每例未匹配'],b['命中'],b['每例未匹配']]);vis.append([name,int(a['命中']),float(a['每例未匹配']),int(b['命中']),float(b['每例未匹配'])])
 font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font);plt.rcParams['font.family']=FontProperties(fname=font).get_name()
 f,axes=plt.subplots(1,2,figsize=(10.5,4.6))
 for ax,n,c in zip(axes,[1,3],['#185c71','#623c72']):
  vv=[v for v in vis if v[0] in (labels['raw'],labels['random'],labels['feedback'],labels['sham'],labels['topo_fb'],labels['topo_sham'],labels['routine'])]
  ys=np.arange(len(vv));bars=ax.barh(ys,[v[n] for v in vv],color=c,alpha=.86);ax.set_xlim(0,max(17,max(v[n] for v in vv)+5));ax.set_yticks(ys,[v[0] for v in vv]);ax.invert_yaxis()
  for y,v in zip(ys,vv): ax.text(v[n]+.2,y,f'{v[n]} / {v[n+1]:.1f}',va='center',fontsize=9)
  ax.set_title('固定检测器默认输出' if n==1 else '每例外其余九例标定阈值');ax.set_xlabel('命中数 / 每例未匹配候选')
 f.tight_layout();f.savefig(root/'整例盲搜对照.png',dpi=160);plt.close(f)
 def gains(arm,bas,rule):
  aa=arm+'_'+rule;bb=bas+'_'+rule
  return ('、'.join(q['病灶'] for q in loc if q[aa]=='1' and q[bb]=='0') or '无','、'.join(q['病灶'] for q in loc if q[aa]=='0' and q[bb]=='1') or '无')
 adv=[]
 for arm,bas in [('feedback','random'),('feedback','sham'),('topo_fb','random'),('topo_fb','topo_sham')]:
  g,l=gains(arm,bas,'全收');adv.append(f'- {labels[arm]}相对{labels[bas]}：新增 {g}；丢失 {l}。')
 loca={q['输入']:q for q in pair};pp=md(['处理','L291_1 独立匹配','L291_3 独立匹配','同一连通成分接触两圈'],[[labels[k],loca[k]['L291_1_正式一对一匹配'],loca[k]['L291_3_正式一对一匹配'],loca[k]['一个预测成分同时碰到两处官方圈']] for k in ['raw','random','feedback','topo_fb','topo_sham','routine']])
 summary='''AAPM 第二轮复验：反馈位置是否有用
本轮复验重新训练一个 86,810 参数、保留 CT HU 的多尺度条件扩散网络；先前为 8,341 参数。患者互斥两折，每次只用另外五例训练，两个阶段均只用十个研究开发病例，独立测试资料未使用。五种插入条件共享背景、形态参数和生成随机数，重复图块与仿真条件不构成独立患者。

模型检查：640 个软组织图块，按患者等权的 HU MAE 从旧版 15.01 降至 13.49，10/10 人有改善；31 处病灶已知位置的小圆与环带差值误差中位数却从 3.74 上升到 6.65 HU。因此这不是已验证更擅长辨认病灶的基础模型，而是去噪更强的受控基线。普通四次抽样的像素间标准差典型值只有 0.28 HU，此处结果不能代表所有生成器。

实验一：弱单靶。240 组真实右肝背景，分别无插入、−6、−12 HU 插入，盲点距离 4 mm 内且超过阈值算命中。选图者与评估者为不同的数学观察者。以首版阈值评分，K4 定向、镜像假反馈、随机的 −12 HU 命中为 27、16、12；未插入报警为 39、33、30。每患者以其他9人校准：三组 −12 HU 为 14、16、12，对应未插入报警 30、29、30。事后在整个开发样本将未插入报警严格锁在24/240时，定向/假反馈/随机/低剂量原图分别命中 15/15/11/15（−12 HU）；在−6 HU则为 9/9/6/7。没有稳定的定向位置优势。这里“无插入”不等于医生证实背景正常。

实验二：合成拓扑。真双灶中心距 6、9、12 mm，名义对比 24、36 HU，3D分支跨层且连通；暗分叉是方向与双灶相同的困难对照，另有亮分叉和单灶对照。评分要求两个独立峰分别落在两个位置各3.5 mm内。统一阈值下随机→定向，真双灶 7→18，同时暗分叉两子支误认 11→25，未插入双峰报警 26→63。各自用他人无插入校准后，随机/定向/镜像分别有7/8/8组真双灶及11/10/14组暗分叉误拆。定向−随机的双灶定位率差 +0.42 个百分点，10名患者簇重采样区间 −1.67 至 +2.92；确切相同报警24/240时对应5/6/10组真双灶。本实验的“拓扑观察者”首先以中心层的二维形态找峰；单看中心层无法可靠判断两点是否为同一条血管。追加结合原始三层的观察者分析也不能证明定向反馈稳定占优，见 topology 目录。

实际无坐标整例。完整输入体积保留，增强作用于从原始低剂量自动分割的肝及其边缘，其他部位沿用原 HU。每组选图只输出每名患者的一套CT，再用独立冻结的 TotalSegmentator liver_lesions 搜索整卷。单峰反馈以最可疑热点为锚；双峰反馈沿用局部跨层连接线索，决定在较弱候选或两点之间弱化生成并保留原始信号；镜像反馈沿用同类动作、相同次数、不同位置。无真位置、病种、常规剂量、或独立检测分数输入规划器。预算按生成次数匹配；模型分割包含肝定位和肝病灶两个阶段。真实数据没有致密血管/结节拓扑标注，本组主要检验是否产生额外独立匹配，不能当临床诊断。31 个标注包含 20 处转移灶。'''
 summary+='\n\n'+md(['组','默认命中/31','其中转移灶/20','默认未匹配/例','其他9人校准命中/31','校准后未匹配/例'],tab)
 summary+='\n\n以上校准的预定训练预算为每例最多1个未匹配候选。检测器给的是二值掩膜，以其他9人的候选体积及位置匹配来定阈，留一人可能偏离1，所以每组公布实际负担。另提供整队列观察后选择阈值的描述结果（不能称前瞻性能），以及共用原图阈值版本。\n'+'\n'.join(adv)
 summary+='\n\n真实相邻标圈是稀疏关键层注释。以下为同一个冻结检测器的物体分离审计；某个成分碰到两个圈并不自动意味着两处病灶有明确轮廓。\n'+pp
 summary+='\n\n复现材料：model/模型与验证.txt、replicate/两代生成模型_单靶复验说明.txt、topology/拓扑实验报告.txt、whole/protocol.txt 及其 results 下逐病灶、逐患者、各阈值、成对差、原始图像质控和 L291 相邻病例表。所有去噪指标、局部合成定位和整卷真实标注分别报告。\n'
 sections=[]
 for arm in ['raw','fusion','random','feedback','sham','topo_fb','topo_sham','routine']:
  targets=[]
  for group in ['仅常规剂量检出','两种剂量均漏']:
   identified=[q['病灶'] for q in loc if q['原始三模型分组']==group and q[arm+'_全收']=='1']
   targets.append(f"{len(identified)}（{'、'.join(identified) or '无'}）")
  sections.append([labels[arm],*targets])
 summary+='\n此前三套模型的联合结果把17处低剂量全漏分成7处常规能找回与10处常规也全漏。本表在同一两组上列出本轮单个三维检测器的默认结果。\n'+md(['输入','仅常规剂量检出组，分母7','两种剂量均漏组，分母10'],sections)+'\n'
 summary+='\n在留一校准后，随机选版、单峰定向、双峰定向和双峰错位检出的9处身份完全相同，每例均有0.6个未匹配候选。四组在17处原低剂量三模型全漏的病灶中均为0。原始常规剂量同一检测器仍检出其中2处。未匹配候选均未经临床裁定。\n'
 summary+='\nL291为位置核对个例。在双峰定向反馈下，L291_3预测与官方标圈位于同层；L291_1所匹配的候选代表层距其官方层6 mm，官方层圈内预测像素为0。事后将层间容限从该灶预设的8 mm收紧至3 mm，L291_1失去匹配。固定三层融合也在相同的6 mm偏移处命中。详见 whole/results/L291配对定位误差.csv、整例层间容限核对.csv、L291双灶整卷对照.png。\n'
 (root/'两项试验及整例复验报告.txt').write_text(summary,encoding='utf-8')
if __name__=='__main__':write()
