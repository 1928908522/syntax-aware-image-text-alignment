# 句法感知的图像-文本对齐

中文 | [English](README.md)

本仓库是句法感知图像-文本特征对齐方法的官方实现。该方法在冻结的视觉语言模型
预编码特征之上训练图像投影编码器和文本投影编码器，使投影后的表示能够更准确地
区分正文本与句法结构高度相似的困难负文本。

## 方法特点

- 使用 CLIP 风格的全局对比学习完成基础图文对齐；
- 使用依赖句法图注意力聚合文本结构信息；
- 通过视觉定位将部分句法节点替换为图像局部特征；
- 使用困难负样本对比损失和间隔损失进行最终优化；
- 支持 CLIP、SmartCLIP、LongCLIP、BGE-VL、MetaCLIP、OpenCLIP 和 VISTA；
- 提供统一的离线特征评估、数据集统计和实验结果图复现流程。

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
| 数据准备 | 构建全局、目标、描述和句法图特征 | `scripts/data/build_alignment_features.py` |
| Stage 1A | 训练图像侧和文本侧全局投影编码器 | `scripts/train/train_global_alignment.py` |
| Stage 1B | 加入依赖图注意力和跨模态注意力 | `scripts/train/train_syntax_alignment.py` |
| 视觉定位 | 训练 RCCF 并定位文本表达对应区域 | `scripts/train/train_visual_grounding.py` |
| Stage 2 | 使用图像局部特征替换句法节点 | `scripts/train/train_grounded_alignment.py` |
| Stage 3 | 使用困难负样本目标进行微调 | `scripts/train/train_hard_negative_alignment.py` |
| 评估 | 计算正常和扰动情况下的检索指标 | `scripts/evaluate/evaluate_retrieval.py` |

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
