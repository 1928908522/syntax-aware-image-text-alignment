# 目录结构与命名

```text
syntax-aware-image-text-alignment/
|-- configs/
|   `-- paths.example.json     # 统一路径配置模板
|-- docs/
|   |-- en/                     # 英文复现文档
|   `-- zh-CN/                  # 中文复现文档
|-- scripts/
|   |-- data/                   # 数据集和特征构建入口
|   |-- train/                  # 模型训练入口
|   |-- evaluate/               # 特征提取、指标和结果图
|   `-- inference/              # 独立推理工具
|-- src/saita/
|   |-- data/                   # 数据解析和句法特征构建
|   |-- models/                 # 投影、图注意力和对齐模型
|   |-- training/               # 训练器、损失、数据集和权重管理
|   |-- visual_grounding/       # RCCF 训练与推理
|   `-- evaluation/             # 离线评估实现
|-- tests/                      # 不依赖论文数据集的测试
|-- pyproject.toml
|-- README.md
`-- README_zh-CN.md
```

文件名按照实际功能命名，不再使用临时实验顺序。例如，原来的
`train_stage1_1.py` 改为 `train_global_alignment.py`，含义不明确的
`train_stage3.py` 改为 `train_hard_negative_alignment.py`。Stage 1 至
Stage 3 的名称仍保留在文档中，用于对应论文方法流程。

## 生成文件

原始数据、`.pt` 特征、模型权重和结果图片不应提交到 Git 仓库。建议在仓库外建立：

```text
workspace/
|-- datasets/
|-- features/
|-- checkpoints/
`-- results/
```

所有命令都显式接收路径，`.gitignore` 也会排除常见的生成内容。

## Python 包

使用 `pip install -e .` 安装后，可从 `saita` 导入可复用组件。`scripts` 中的文件
只负责解析命令行参数，具体实现位于 `src/saita` 中，便于测试和二次使用。
