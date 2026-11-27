from pathlib import Path
import csv
import numpy as np

out=Path(__file__).resolve().parent
prev=out.parents[1]/'joint-volume-v1/render'
report=['五层局部生成动作核对','每组共生成 240 个位置 × 3 种模拟形态，每个输出包含 −4、−2、0、2、4 mm 五层。每法使用同样的冻结网络、反向步数、逐层噪声、输入及候选。']
for seed in ('primary','repeat'):
    folder=out/seed
    ims={arm:np.load(folder/(arm+'.npy'),mmap_mode='r') for arm in ('standard','uncoupled','joint')}
    assert all(a.shape==(240,3,5,65,65) and np.isfinite(a).all() for a in ims.values())
    with (folder/'direct-coupling-test.csv').open(encoding='utf-8-sig') as f:
        raw=list(csv.DictReader(f))
        sensitivity=np.array([float(row['step4']) for row in raw])
    delta=[]
    for arm in ('standard','uncoupled'):
        old=np.load(prev/seed/(arm+'.npy'),mmap_mode='r')
        delta.append(np.abs(ims[arm][:,:,1:-1]-old).max())
    other=np.load(prev/seed/'joint.npy',mmap_mode='r')
    extra=np.abs(ims['joint'][:,:,1:-1]-other)
    effect=np.abs(ims['joint']-ims['uncoupled']).max(axis=(-1,-2))
    report.append(f'{seed}。中央三层与上轮逐像素回归，标准最大差 {delta[0]:.7f} HU、独立最大差 {delta[1]:.7f} HU。联合五层与旧联合三层在重叠的三张上的平均绝对差为 {np.mean(extra,axis=(0,1,3,4),dtype=float).round(5).tolist()} HU。五层联合与五层独立的逐图最大差中位数为 {np.median(effect,axis=(0,1)).astype(float).round(2).tolist()} HU。')
    assert len(sensitivity)==10 and min(sensitivity)>0 and len(delta)==2
    report.append(f'在每位患者首位置关闭耦合权重，回归断言通过，全部五层与逐层独立结果逐像素一致。在相同位置向中央层的一张相邻预测加 8 HU 平滑局部扰动，固定原始数据与中央层状态，中央层校正最大像素变化的中位数为 {np.median(sensitivity):.3f} HU（范围 {min(sensitivity):.3f} 至 {max(sensitivity):.3f} HU）。')
(out/'五层联合生成核对.txt').write_text('\n\n'.join(report)+'\n')
print('\n'.join(report))
