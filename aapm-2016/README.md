# AAPM 低剂量 CT 研究归档

本目录保存研究脚本、实验方案与提示词、报告、评价表、配置及部分结果图。原始工作目录为 `/mnt/data/ymgao/aapm-2016`，按原有实验目录保留相对路径。

## 阅读入口

- [已有研究摘要](../results/aapm-2016/README.md)
- [早期实验运行说明](RUN.txt)
- [多患者恢复与保留实验](atlasnet-founddiff-aligned-feedback-v1/shared/multi/results/多患者恢复与保留实验报告.md)
- [选择性校正实验](atlasnet-founddiff-aligned-feedback-v1/shared/selective/results/选择性校正实验报告.md)
- [候选归因与共同三维观察器](atlasnet-founddiff-aligned-feedback-v1/shared/common3d/results/候选归因与共同观察器报告.md)
- [共享校正器实验](atlasnet-founddiff-aligned-feedback-v1/shared/results/共享校正器实验报告.txt)
- [组会汇报 PDF](组会汇报/低剂量肝脏CT生成式增强_组会汇报.pdf) · [PowerPoint](组会汇报/低剂量肝脏CT生成式增强_组会汇报.pptx)

`tools/` 包含数据准备与早期评价脚本；其余目录按实验版本组织。各实验的 `results/`、`evaluation/` 等目录保留原始结果表，报告中的开发集、留出集和封存测试范围以各实验说明为准。

## 文件范围与运行依赖

本次归档包含 3,878 个源文件，约 114 MiB。逐文件路径、字节数和 SHA-256 见 [EXPORT_MANIFEST.csv](EXPORT_MANIFEST.csv)。清单对应从原工作目录复制的文件，不包含本说明和清单本身。

原始 DICOM、NIfTI 体积、数组缓存、模型权重、数据压缩包、虚拟环境、第三方源码副本及运行日志未纳入本次上传。部分脚本保留原工作目录的绝对路径，并依赖这些外部数据、权重和 Python 包；运行前需按对应实验说明准备资源并调整路径。这是现有研究材料的归档，未在本次上传过程中重新执行训练、生成或临床评价。
