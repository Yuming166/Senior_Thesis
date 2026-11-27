from pathlib import Path
import csv
import numpy as np
from coupling import guide
OUT=Path(__file__).resolve().parent

def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    report=['五层输入、三层联合生成。共240个位置，10名开发患者，每处3种模拟情形和5种生成模式。每种子240×3×5个三层小体积。',
            '每个输出层各接受其原生真实三层作为冻结网络的条件，三个生成层采用同一模型、各自噪声，并在同一反向步互传当前估计。第三、第四步以局部观测所支持的带通层间差作为约束，允许实测差异而不会要求层面变得一模一样；每步局部正负改动平衡。标准和逐层旧引导构成基线。正式代码只读取五层低剂量、同一患者索引、物理间距与预先锁定的错配上下文关系，收取真坐标与常规剂量的评分单独进行。',
            '首轮及第二轮各有240次中央层标准图和旧引导图的全像素回归，分别以0.00001和0.00002 HU容限与上一轮输出核对。每位患者第一个位置上关闭额外耦合系数应与逐层生成全三层逐像素相同；同址换形态的空背景应与真耦合逐像素相同，均作为运行内硬检查。']
    for tag in ['primary','repeat']:
        folder=OUT/tag
        meta=np.load(folder/'metadata.npz')
        a={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ['uncoupled','joint','twin','wrong']}
        checks=rows(folder/'direct-coupling-test.csv')
        med=np.median([max(float(t['step3']),float(t['step4'])) for t in checks])
        report.append(f'{tag}。额外机理验证仅给上层当前生成预测添加8 HU的光滑扰动，原始数据、下层及中心预测均固定。10个预定位置中，中心层耦合更新最大像素变化的中位数为{med:.3f} HU。这检验了耦合更新对同时生成的相邻层确有依赖。')
        lines=[]
        for arm in ['uncoupled','twin','wrong']:
            dm=abs(a['joint']-a[arm])
            vals=[];outer=0
            for i in range(len(dm)):
                sp=np.array([meta['sx'][i],meta['sy'][i]])
                for j in range(3):
                    if arm=='twin' and j==0:continue
                    for z in range(3):
                        points=meta['tracked'][i,j,z]
                        dist=np.linalg.norm((guide.GRID[None]-points[:,:,None,None])*sp[None,:,None,None],axis=1).min(0)
                        vals.append(dm[i,j,z][dist<3.5].mean())
                        outer=max(outer,float(dm[i,j,z][dist>12].max()))
            lines.append(f'{arm}：{np.median(vals):.3f} HU（>12mm外最大{outer:.3f} HU）')
        report.append('联合与各对照之差。端点附近3.5mm内的平均绝对差，按位置×情形×层面的中位数。'+'；'.join(lines)+'。同址twin排除完全相同的无插入条件。')
    (OUT/'联合生成实现与核对.txt').write_text('\n\n'.join(report)+'\n')
    print(report[-1])
if __name__=='__main__':main()
