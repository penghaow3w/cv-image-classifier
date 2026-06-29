# CIFAR-100 Image Classifier

> **PyTorch** | **ResNet-18 / ViT** | **Transfer Learning** | **Grad-CAM**

A transfer learning based image classifier for CIFAR-100 using PyTorch. Supports both **ResNet-18** and **Vision Transformer (ViT-B/16)** architectures, with pre-trained ImageNet weights fine-tuned for 100-class classification. Includes **Grad-CAM** visualization to highlight regions the model focuses on.

一个基于迁移学习的 CIFAR-100 图像分类器。支持 **ResNet-18** 和 **Vision Transformer (ViT-B/16)** 两种架构，使用 ImageNet 预训练权重微调，并实现 **Grad-CAM** 可视化标注模型关注区域。

---

## Features / 功能

- **Two architectures** – ResNet-18 (CNN) and ViT-B/16 (Transformer)
- **Transfer learning** – Pre-trained ImageNet weights → CIFAR-100 fine-tuning
- **CPU-friendly training** – Two-phase strategy: freeze backbone + extract features, then fine-tune
- **Grad-CAM visualization** – Highlights regions the model focuses on for each prediction
- **Full pipeline** – Training, evaluation, visualization in separate scripts
- **75%+ accuracy** – ResNet-18 achieves **76.04%** on CIFAR-100 test set

- **两种架构** – ResNet-18（CNN）和 ViT-B/16（Transformer）
- **迁移学习** – 使用 ImageNet 预训练权重，在 CIFAR-100 上微调
- **CPU 友好训练** – 两阶段策略：冻结骨干网络提取特征 → 微调全模型
- **Grad-CAM 可视化** – 标注模型关注的图像区域
- **完整流程** – 训练、评估、可视化脚本分离
- **75%+ 准确率** – ResNet-18 在 CIFAR-100 测试集达到 **76.04%**

---

## Project Structure / 项目结构

```
cv-image-classifier/
├── train.py          # Training script / 训练脚本
├── eval.py           # Evaluation + Grad-CAM / 评估与 Grad-CAM 可视化
├── visualize.py      # Training curves & charts / 训练曲线与对比图
├── data/             # CIFAR-100 dataset (auto-download) / 数据集（自动下载）
├── outputs/          # Model weights, logs, visualizations / 输出文件
└── .gitignore
```

---

## Requirements / 环境要求

- Python 3.10+
- PyTorch 2.0+
- torchvision
- matplotlib, numpy, tqdm
- scikit-learn, seaborn (for confusion matrix)

```bash
pip install torch torchvision matplotlib numpy tqdm scikit-learn seaborn
```

---

## Usage / 使用方法

### Train / 训练

```bash
# Train ResNet-18 (default) / 训练 ResNet-18（默认）
python train.py --model resnet18 --epochs_cls 10 --epochs_finetune 8 --input_size 128 --device cpu

# Train ViT / 训练 ViT
python train.py --model vit --epochs_cls 10 --epochs_finetune 0 --input_size 128 --batch_size 1 --device cpu
```

**Key arguments / 关键参数:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `resnet18` | Model: `resnet18` or `vit` |
| `--epochs_cls` | `10` | Classifier-only training epochs / 分类头训练轮数 |
| `--epochs_finetune` | `5` | Full fine-tuning epochs (0=skip) / 全模型微调轮数 |
| `--input_size` | `128` | Input image size / 输入图像尺寸 |
| `--device` | `cpu` | `cpu` or `cuda` |

> **Note for ViT**: ViT requires more memory. Use `--batch_size 1` and `--num_workers 0` on low-memory environments.
>
> **ViT 说明**：ViT 内存需求较高，低内存环境请使用 `--batch_size 1 --num_workers 0`。

### Evaluate + Grad-CAM / 评估与可视化

```bash
# Evaluate ResNet-18 / 评估 ResNet-18
python eval.py --model resnet18 --checkpoint outputs/resnet18_*/best_model.pth --input_size 128 --device cpu

# Evaluate ViT / 评估 ViT
python eval.py --model vit --checkpoint outputs/vit_*/best_model.pth --input_size 128 --device cpu
```

Outputs / 输出:
- Test accuracy & loss / 测试准确率与损失
- Grad-CAM heatmap overlay images / Grad-CAM 热力图叠加图
- Confusion matrix (top-20 error classes) / 混淆矩阵（前20个易错类）

### Visualize Training Curves / 可视化训练曲线

```bash
python visualize.py --output_dir outputs
```

Generates / 生成:
- Per-model loss & accuracy curves / 各模型的 Loss 和准确率曲线
- Model comparison chart / 模型对比图
- Accuracy bar chart with 75% target line / 准确率柱状图（含 75% 目标线）

---

## Optimization Strategy / 优化策略

Training on CPU can be very slow if you train all layers from scratch. This project uses a **two-phase approach**:

如果直接在 CPU 上全模型训练会非常慢。本项目的**两阶段策略**：

### Phase 1: Feature Extraction + Classifier Training / 特征提取 + 分类头训练

| Step | What | Why |
|------|------|-----|
| 1 | Freeze backbone / 冻结骨干网络 | No gradients needed → only forward pass |
| 2 | Run all images through backbone once / 一次性提取全部特征 | Pre-compute feature vectors |
| 3 | Train only the linear classifier / 只训练线性分类头 | Super fast (seconds per epoch) |

### Phase 2: Full Fine-Tuning / 全模型微调

Unfreeze all layers and train the full model with a small learning rate.
解冻全部层，用小学习率微调整个模型。

> **Result**: On CPU, Phase 1 (~1 hour) + Phase 2 (~2 hours) vs. full training from scratch (~10+ hours).
>
> **效果**：阶段1（约1小时）+ 阶段2（约2小时），对比从头训练全部层（10小时+）。

---

## Results / 训练结果

| Model | Test Accuracy | Training Time | Notes |
|-------|--------------|---------------|-------|
| **ResNet-18** | **76.04%** ✅ | ~2.8 hours | Full fine-tune / 全模型微调 |
| **ViT-B/16** | **72.19%** | ~1.2 hours | Frozen backbone only (OOM constraint) / 仅分类头 |

---

## Grad-CAM Examples / Grad-CAM 示例

Grad-CAM highlights the image regions that most influence the model's prediction. The output includes:

Grad-CAM 高亮显示对模型预测影响最大的图像区域。输出包含：

- **Original image** / 原图
- **Heatmap** / 热力图
- **Overlay** / 叠加图

These are saved to `outputs/<model>_<timestamp>/eval_results/gradcam_visualization.png`.
结果保存在 `outputs/<model>_<timestamp>/eval_results/` 目录下。

---

## License / 许可

MIT