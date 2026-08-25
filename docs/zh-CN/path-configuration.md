# 统一路径配置

源码中没有写死作者电脑上的绝对路径，所有命令仍然可以直接接收普通的绝对路径或
相对路径。为了方便复现包含多个阶段的完整实验，所有命令同时支持通过
`--path-config` 读取一份共享的 JSON 路径配置。

## 创建本地配置

复制仓库中的模板，只修改本地副本：

```bash
cp configs/paths.example.json configs/paths.local.json
```

Windows PowerShell：

```powershell
Copy-Item configs/paths.example.json configs/paths.local.json
```

`configs/paths.local.json` 已加入 Git 忽略规则。Windows JSON 路径建议使用正斜杠，
避免对反斜杠进行转义：

```json
{
  "datasets": {
    "flickr30k_images": "D:/datasets/flickr30k/images",
    "flickr30k_annotations": "D:/datasets/flickr30k/annotations"
  },
  "models": {
    "semantic_encoder": "D:/models/all-mpnet-base-v2"
  },
  "artifacts": {
    "evaluation_features": "D:/experiments/saita/features",
    "results": "D:/experiments/saita/results"
  },
  "final_model": {
    "image_encoder": "D:/models/saita/image_encoder.pt",
    "text_encoder": "D:/models/saita/text_encoder.pt"
  }
}
```

复现完整流程时建议保留模板中的全部字段。字段值可以是绝对路径、相对于配置文件的
路径，也可以包含环境变量。

## 使用路径别名

使用 `@` 加 JSON 点分键名引用配置值：

```bash
python scripts/evaluate/prepare_evaluation_data.py \
  --path-config configs/paths.local.json \
  extract-method \
  --annotations @datasets.flickr30k_annotations/build1.json \
  --image-root @datasets.flickr30k_images \
  --image-checkpoint @final_model.image_encoder \
  --text-checkpoint @final_model.text_encoder \
  --output @artifacts.evaluation_features/method-build1.pt \
  --base-model clip --model-name ViT-L/14
```

别名后的斜杠表示在配置目录后继续拼接文件或子目录。对于带子命令的脚本，
`--path-config` 应放在子命令之前。

训练示例：

```bash
python scripts/train/train_global_alignment.py \
  --path-config configs/paths.local.json \
  --data @artifacts.alignment_features/train-00.pt \
         @artifacts.alignment_features/train-01.pt \
  --output-dir @artifacts.checkpoints/global-alignment
```

合并特征使用的 `标签=路径` 参数也支持别名：

```bash
python scripts/evaluate/prepare_evaluation_data.py \
  --path-config configs/paths.local.json \
  merge \
  --feature build1=@artifacts.evaluation_features/build1.pt \
  --feature build2=@artifacts.evaluation_features/build2.pt \
  --output @artifacts.evaluation_features/all.pt
```

## 仍可直接提供路径

`--path-config` 是可选参数，原有直接传递路径的命令完全不受影响：

```bash
python scripts/evaluate/evaluate_retrieval.py \
  --features /path/to/features/all.pt \
  --protocol both
```

这样既保留了单个命令的可移植性，也让完整论文复现只需要维护一份路径文件。
