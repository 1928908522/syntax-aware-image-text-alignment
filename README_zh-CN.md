# 面向结构语义模糊性的句法感知细粒度图文对齐方法

中文 | [English](README.md)

本仓库是面向高可靠图文检索的句法感知细粒度跨模态对齐方法官方实现。该方法关注一类
容易被常规评测掩盖的困难场景：负文本与正文本具有高度相似的句法结构，但关键语义已经
发生变化，模型仍可能将其映射到正确图像附近并产生检索错排。

## 研究动机

本文将上述现象定义为**结构语义模糊性（Structural Semantic Ambiguity，SSA）**。
现有双塔视觉语言模型主要依赖全局语义或 token 级上下文表示，难以显式编码主谓关系、
否定关系和修饰关系等依存句法约束。因此，即使文本的关键含义已经改变，句法结构相近的
困难负样本仍可能聚集在正样本邻域，造成表征混淆和局部判别边界模糊。

本项目在冻结的视觉语言预训练编码器之上训练图像侧和文本侧投影网络，通过显式句法
结构建模、图像局部区域关联以及困难负样本优化，使最终表示对细粒度结构语义差异更加
敏感。

## 核心贡献

- **问题定义与针对性评测。** 定量分析句法结构相似性与跨模态表征混淆之间的关系，
  定义 SSA 问题，并在 Flickr30k、CC3M 和 Visual Genome 上构建结构扰动测试子集。
  五类扰动文本通过句法结构相似性与检索匹配冲突联合筛选。
- **结构感知细粒度对齐（SFA）。** 将依存句法解析结果表示为图结构，使用关系感知图
  注意力编码句法约束；随后通过视觉定位和双向多粒度交叉注意力，建立句法节点与图像
  局部区域之间的细粒度关联。
- **结构增强表示空间优化（SRR）。** 从批次中选取 Top-K 高混淆困难负样本，在对比
  损失中赋予更高权重，并使用语义间隔约束显式扩大正样本与困难负样本的表征距离。
- **可插拔双编码器设计。** 冻结原始视觉语言骨干，仅优化投影网络和结构感知模块，
  可集成到 CLIP、SmartCLIP 和 LongCLIP，并与 MetaCLIP、OpenCLIP、BGE-VL 和
  VISTA 等模型进行统一评测。
- **稳定的实验提升。** 论文报告在全部结构扰动测试子集上，R@1 和 NDCG@1 平均提升
  24.9 个百分点；表征分析同时显示正负样本重叠减少、局部判别边界更加清晰。

## 方法概览

完整方法采用递进式三阶段优化：

1. **粗粒度对齐：** 使用标准全局对比学习训练图像侧和文本侧投影编码器；
2. **SFA：** 编码依存句法结构，定位句法节点对应的视觉区域，并进行双向细粒度图文交互；
3. **SRR：** 使用困难负样本加权对比损失和语义间隔约束优化结构增强表示空间。

最终推理只需要一对轻量的图像与文本投影编码器。数据集、预训练骨干和中间特征均作为
外部输入，不直接存放在本仓库中。

## 实验结果

以下分析图展示了句法感知对齐对图像-文本表示空间的影响。所有图片均可通过
`scripts/evaluate/generate_figures.py` 复现，具体命令参见
[评估文档](docs/zh-CN/evaluation.md)。

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/assets/results/syntax_interference_correlation.png" alt="句法结构与干扰相关性"><br><b>句法结构与干扰相关性</b></td>
    <td align="center" width="50%"><img src="docs/assets/results/similarity_margin_distribution.png" alt="相似度间隔分布"><br><b>正负文本相似度间隔</b></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/assets/results/anchor_relative_pca.png" alt="锚点相对 PCA 分布"><br><b>相对锚点的 PCA 分布</b></td>
    <td align="center" width="50%"><img src="docs/assets/results/structure_pca.png" alt="表示结构 PCA"><br><b>聚类结构与半径</b></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/assets/results/triplet_distance_comparison.png" alt="三元组距离对比"><br><b>正样本与随机负样本距离</b></td>
    <td align="center" width="50%"><img src="docs/assets/results/distribution_overlap_ratio.png" alt="分布重叠率"><br><b>分布重叠率</b></td>
  </tr>
</table>

## 论文流程

| 论文阶段 | 功能 | 主要入口 |
| --- | --- | --- |
| 数据准备 | 构建全局、目标区域、描述和依存句法图特征 | `scripts/data/build_alignment_features.py` |
| Stage 1A：粗粒度对齐 | 使用全局对比学习训练图像与文本投影网络 | `scripts/train/train_global_alignment.py` |
| Stage 1B：SFA 结构编码 | 使用图注意力编码文本依存句法关系 | `scripts/train/train_syntax_alignment.py` |
| 视觉定位 | 训练 RCCF 并定位句法节点相关的视觉区域 | `scripts/train/train_visual_grounding.py` |
| Stage 2：SFA 跨模态融合 | 使用局部视觉特征增强句法节点并进行双向细粒度对齐 | `scripts/train/train_grounded_alignment.py` |
| Stage 3：SRR | 使用困难负样本加权对比损失和间隔损失优化表示空间 | `scripts/train/train_hard_negative_alignment.py` |
| 评估 | 在标准与扰动候选池下计算检索和排序指标 | `scripts/evaluate/evaluate_retrieval.py` |

## 快速开始

```bash
conda create -n saita python=3.10 -y
conda activate saita
pip install -e .
pip install -e ".[clip,evaluation,figures]"
python -m spacy download en_core_web_lg
```

数据集、预训练模型、生成特征和训练权重均通过命令行参数指定，不直接存放在仓库中。
完整复现时，只需复制 `configs/paths.example.json` 为 `configs/paths.local.json`，
并集中修改其中的路径。

## 最终编码器

论文最终模型由两个映射网络权重组成：

- [`image_encoder.pt`](https://github.com/1928908522/syntax-aware-image-text-alignment/releases/download/v0.1.0/image_encoder.pt)：图像侧投影编码器；
- [`text_encoder.pt`](https://github.com/1928908522/syntax-aware-image-text-alignment/releases/download/v0.1.0/text_encoder.pt)：文本侧投影编码器。

历史文件 `mappingI/stage3-better.pt` 和 `mappingT/stage3-better.pt` 分别对应
上述两个组件。

可从 [v0.1.0 预训练模型发布页](https://github.com/1928908522/syntax-aware-image-text-alignment/releases/tag/v0.1.0)
下载两个权重。发布附件还包括 `model_config.json` 和 `SHA256SUMS.txt`。
两个编码器均采用 `MappingNetwork`：输入和输出维度为 768，隐藏维度为 1024，
包含 10 个残差层，dropout 为 0.2；其输入为 CLIP ViT-L/14 提取的特征。

使用前可通过以下 SHA-256 值校验下载文件：

```text
409030f7b31e730cb7f84a64c23330ef37b4110fe4943ff54fdcaec62cf71d4a  image_encoder.pt
119e18fcd4e3d3bc120393af70d20079c26c7d184cb8083a4ab387d7e167404c  text_encoder.pt
```

权重以 GitHub Release 附件形式发布，不写入 Git 历史，因此普通克隆不会下载这些大文件。

## 文档

- [安装与依赖](docs/zh-CN/installation.md)
- [统一路径配置](docs/zh-CN/path-configuration.md)
- [数据准备](docs/zh-CN/data-preparation.md)
- [完整训练流程](docs/zh-CN/training.md)
- [评估与结果图](docs/zh-CN/evaluation.md)
- [目录结构与命名](docs/zh-CN/repository-structure.md)
- [英文文档](docs/en/README.md)

## 测试

```bash
python -m unittest discover -s tests -v
```

轻量测试不依赖论文数据集。所有脚本均可使用 `--help` 查看完整参数。

## 引用与许可

论文正式书目信息和代码发布条款确定后，应补充引用文件与开源许可证。在许可证
发布前，源代码版权归作者所有。
