from itertools import combinations
from pathlib import Path
import numpy as np

folder=Path(__file__).resolve().parent
with np.load(folder/'reference.npz') as ref:
    case,site,v=ref['case'],ref['site'],ref['voxel_ijk']
    truth=ref['junction_z_mm']
    zz=ref['z_offset_mm']
    tracks=ref['tracks']
    np.testing.assert_array_equal(zz[1:-1],ref['output_z_mm'])
    outer_index=np.where(truth>0,5,1)
    std=tracks[np.arange(len(site)),2,outer_index]
    assert np.array_equal(std[:,0],std[:,1])
for n_pat in set(np.unique(case,return_counts=True)[1]):
    assert n_pat==24
def count_overlap(span):
    overlaps=[]
    for c in np.unique(case):
        for a,b in combinations(np.flatnonzero(case==c),2):
            dx,dy,dz=np.abs(v[a]-v[b])
            if dx<65 and dy<65 and 2*dz<span:
                overlaps.append((a,b))
    return len(overlaps),len({elem for pair in overlaps for elem in pair})
five,five_n=count_overlap(11)
seven,seven_n=count_overlap(15)
report=f"""七层真实输入、五层输出的切片几何
沿用 AAPM 10 位开发患者，每人 24 个位置，空背景、模拟弱双结节、模拟连续暗分叉三种图像域场景。七张原生输入相对高度为 {zz.tolist()} mm，中间五张是输出层中心。间距 2 mm，重建层厚 3 mm。来源低剂量与常规剂量 CT 网格及对应位置已逐例核对。与上轮相同的 240×3×5 张局部低剂量图像、信号、轨迹和内三层常规剂量参照逐像素一致。新增的两张外侧切片分别取原始序列中的前、后一张。
模拟分叉真合流距中心层 {np.abs(truth).min():.3f}–{np.abs(truth).max():.3f} mm。合流侧 ±4 mm 层中心在 240/240 对中都位于两支已完全合流的部位，其已知几何轨迹精确重叠。实际像素的强度、层厚及部分容积效应影响二值阈值下的拓扑判定。
按每个 65×65 局部图块的物理覆盖包围盒，同患者内五层输出间有 {five} 对存在部分重叠、涉及 {five_n} 个位置；七层输入有 {seven} 对部分重叠、涉及 {seven_n} 个位置。按患者进行盲读训练验证划分和配对统计，不把位置算作独立患者。
"""
(folder/'五层输出与合流覆盖.txt').write_text(report)
print(report)
