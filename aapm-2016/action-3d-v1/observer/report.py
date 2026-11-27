from pathlib import Path
import csv
from log_reader import HERE
def rows(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def main():
    groups={'standard':'标准生成','old':'原局部保留','matched':'新动作/真邻层','wrong':'新动作/错位邻层','center':'新动作/重复中心层','twin':'新动作/同址另一形态邻层'}
    text=['双尺度暗斑观察者复核',
          '该读者只获得生成中心图，在半径12mm搜索区域寻找两个暗峰。通过固定1.3和2.4mm的各向同性尺度归一化LoG取最大响应，用较弱峰作为双峰评分。全程未使用生成动作坐标。观察规则在新动作生成前锁定。对240个无噪声双灶，全部定位正确；零图均无正峰。因分叉与双灶的中心图被实验设定为相同，模板上分叉的两个子支也全部被报为双峰。参考算法为冻结的Hessian曲率加环带对比，两者都依赖局部强度与曲率，不等同于两名独立医生。',
          '固定编辑第1候选。每种条件240个新图块，来自同一10个开发患者。几何终点要求两峰分别在插入中心3.5mm内。表内阈值由每例的另一患者按空背景和连续血管两类报警目标约10%分别标定；各动作阈值不同，实际负担一并报告。第二种子沿用第一种子的阈值。']
    for seed in ['primary','repeat']:
        text.append('\n'+('首种子' if seed=='primary' else '第二种子'))
        text.append('生成动作                 几何正确  纠正  移错  净纠正  正确且报警  空背景报警  血管任意报警  两支同位误拆')
        for row in rows(f'双尺度观察者汇总_{seed}.csv'):
            if row['阈值']=='各动作患者外双负校准':
                text.append(groups[row['动作']]+'  '+'  '.join(row[k] for k in ('几何正确','几何纠正','几何移错','净纠正','定位并报警','空背景报警','分叉任意报警','分叉同位误拆')))
    text.append('\n同一模拟图块跨读者和跨种子的一致定位转变')
    for r in rows('几何转变跨观察者与种子复核.csv'):
        if r['动作']=='matched':
            text.append(r['种子']+' '+r['转变']+'，LoG / Hessian / 双读者同位置 '+ '/'.join(r[k] for k in ['LoG','Hessian','两观察者同一位置均同意']))
    text.append('这些位置重复来自同一批患者和固定模拟形态，无独立临床外推。完整配对信号与观察者评分秩相关、区间、患者结果请见本目录各CSV。')
    (HERE/'第二观察者复核.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
if __name__=='__main__':main()
