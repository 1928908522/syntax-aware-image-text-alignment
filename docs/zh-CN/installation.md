# 安装与依赖

## 基础要求

- Python 3.8 及以上版本，建议使用 Python 3.10；
- PyTorch 2.0 及以上版本；
- 测试不强制要求 CUDA，但特征提取和训练建议使用 GPU。

创建独立环境并安装本项目：

```bash
conda create -n saita python=3.10 -y
conda activate saita
pip install -e .
```

基础依赖包括 PyTorch、torchvision、NumPy、Pillow、scikit-learn、spaCy 和 tqdm。

## 可选依赖

根据实际任务安装：

```bash
# OpenAI CLIP
pip install -e ".[clip]"

# OpenCLIP 和 MetaCLIP
pip install -e ".[openclip]"

# BGE-VL 及 Transformers 模型
pip install -e ".[transformers]"

# 数据集统计与句法相关性分析
pip install -e ".[evaluation]"

# 实验结果图
pip install -e ".[figures]"
```

句法分析还需要单独安装英文 spaCy 模型：

```bash
python -m spacy download en_core_web_lg
```

SmartCLIP、LongCLIP 和 VISTA 属于外部研究项目。本仓库不复制其源码和模型，
运行时通过命令行参数提供源码目录和权重路径。

## 设备设置

各命令默认在 CUDA 可用时使用 GPU，否则使用 CPU。可通过 `--device cpu`、
`--device cuda` 或 `--device cuda:0` 手动指定。NLI 测试使用 `--nli-device`，
其中 `-1` 表示 CPU。

## 安装检查

```bash
python -c "import saita; print(saita.__version__)"
python -m unittest discover -s tests -v
python scripts/train/train_global_alignment.py --help
```

测试使用合成张量和临时文件，不需要下载论文数据集。通过测试说明包导入、数据拼接、
模型前向传播、损失函数、权重保存、评估指标和视觉定位输出尺寸均正常。

## 复现注意事项

- 特征提取、训练和评估使用的骨干模型与特征维度必须一致；
- 发布配置中的 CLIP ViT-L/14 特征维度为 `768`；
- 训练和绘图命令应设置 `--seed`；
- 对每个对比模型记录外部源码提交版本和具体权重；
- 数据集与模型资源默认不会由本仓库自动下载，后端库明确提供的下载行为除外。
