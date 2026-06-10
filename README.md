# 软件实践 5_1：TensorFlow 花卉模型生成

本项目完成实验 5_1 的 TensorFlow 模型生成要求：使用 TensorFlow/Keras 训练花卉分类模型，并通过 TensorFlow Lite Converter 导出可供 Android/LiteRT 使用的 `.tflite` 模型。

## 环境隔离

项目使用当前目录下的 `.venv` 虚拟环境，依赖只安装在本项目中，不影响本机 Python 或其他项目。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 运行训练与导出

```bash
source .venv/bin/activate
python src/train_flower_model.py --epochs 5
```

脚本会自动下载 TensorFlow 官方花卉数据集，完成训练后生成：

- `models/flower_classifier.keras`：Keras 模型
- `models/flower_classifier.tflite`：LiteRT/TensorFlow Lite 模型
- `models/labels.txt`：类别标签
- `models/training_summary.json`：训练与评估摘要

## Notebook

实验 Notebook 位于：

```text
notebooks/flower_model_generation.ipynb
```

可用以下命令启动 Jupyter：

```bash
source .venv/bin/activate
jupyter notebook notebooks/flower_model_generation.ipynb
```

## Android 验证

将 `models/flower_classifier.tflite` 和 `models/labels.txt` 复制到实验四 Android 应用的 assets 目录，即可用于 LiteRT/TensorFlow Lite 推理验证。

## 本次已生成结果

已在 `.venv` 虚拟环境中完成 3 个 epoch 的训练和导出，验证集准确率约为 `0.6185`。TFLite 推理验证已通过，样本图片预测结果为 `daisy`。

生成文件：

- `models/flower_classifier.keras`
- `models/flower_classifier.tflite`
- `models/labels.txt`
- `models/training_summary.json`

## 运行图片
![](./image.jpg)