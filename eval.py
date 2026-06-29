"""
模型评估与 Grad-CAM 可视化脚本
加载训练好的模型，在测试集上评估，并生成 Grad-CAM 热力图与混淆矩阵
"""

import os
import json
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, vit_b_16
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CIFAR100_CLASSES = torchvision.datasets.CIFAR100(
    root="./data", train=True, download=True
).classes


def get_test_dataset(input_size=128):
    test_transform = transforms.Compose([
        transforms.Resize(input_size + 32),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return torchvision.datasets.CIFAR100(
        root="./data", train=False, download=True, transform=test_transform
    )


def get_test_loader(batch_size=128, num_workers=4, input_size=128):
    ds = get_test_dataset(input_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True), ds


def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean


# ========== 模型加载 ==========
def adapt_vit_input_size(vit, input_size):
    patch_size = vit.patch_size
    num_patches = (input_size // patch_size) ** 2
    old_pos = vit.encoder.pos_embedding
    old_num_patches = old_pos.shape[1] - 1
    if old_num_patches == num_patches:
        vit.image_size = input_size
        return vit
    cls_pos = old_pos[:, 0:1, :]
    patch_pos = old_pos[:, 1:, :]
    old_grid = int(old_num_patches ** 0.5)
    new_grid = int(num_patches ** 0.5)
    patch_pos = patch_pos.reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, size=(new_grid, new_grid),
                              mode="bicubic", align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, num_patches, -1)
    vit.encoder.pos_embedding = nn.Parameter(torch.cat([cls_pos, patch_pos], dim=1))
    vit.image_size = input_size
    return vit


def build_model(model_type="resnet18", num_classes=100, input_size=128):
    if model_type == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_type == "vit":
        model = vit_b_16(weights=None)
        model = adapt_vit_input_size(model, input_size)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def load_checkpoint(model, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, ckpt


# ========== Grad-CAM ==========
class GradCAM:
    def __init__(self, model, model_type="resnet18", device="cpu", input_size=224):
        self.model = model
        self.model_type = model_type
        self.device = device
        self.input_size = input_size
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        if self.model_type == "resnet18":
            target_layer = self.model.layer4[-1]
        elif self.model_type == "vit":
            target_layer = self.model.encoder.layers[-1]
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_image, target_class=None):
        self.model.zero_grad()
        output = self.model(input_image)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=False)

        acts, grads = self.activations, self.gradients

        if self.model_type == "resnet18":
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * acts).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=(self.input_size, self.input_size),
                                mode="bilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()
        elif self.model_type == "vit":
            patch_acts = acts[:, 1:, :]
            patch_grads = grads[:, 1:, :]
            weights = patch_grads.mean(dim=2, keepdim=True)
            cam = (weights * patch_acts).sum(dim=2)
            cam = F.relu(cam)
            n_patches = patch_acts.shape[1]
            grid = int(n_patches ** 0.5)
            cam = cam.view(1, grid, grid)
            cam = F.interpolate(cam.unsqueeze(0), size=(self.input_size, self.input_size),
                                mode="bilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_cam_on_image(image_tensor, cam, alpha=0.5):
    image = denormalize(image_tensor.cpu()).permute(1, 2, 0).numpy()
    image = np.clip(image, 0, 1)
    cam_colored = plt.cm.jet(cam)[:, :, :3]
    overlay = image * (1 - alpha) + cam_colored * alpha
    return np.clip(overlay, 0, 1)


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="评估中"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return running_loss / len(loader), 100. * correct / total, all_preds, all_labels


def generate_gradcam_visualizations(model, model_type, dataset, device,
                                     output_dir, num_samples=10):
    print(f"\n正在生成 Grad-CAM 可视化（{num_samples} 张）...")
    input_size = dataset[0][0].shape[-1]
    grad_cam = GradCAM(model, model_type, device, input_size=input_size)
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx, sample_idx in enumerate(indices):
        image, true_label = dataset[sample_idx]
        input_image = image.unsqueeze(0).to(device)
        with torch.no_grad():
            pred_label = model(input_image).argmax(dim=1).item()
        cam = grad_cam.generate(input_image, target_class=pred_label)
        overlay = overlay_cam_on_image(image, cam)
        orig_img = np.clip(denormalize(image.cpu()).permute(1, 2, 0).numpy(), 0, 1)

        axes[idx, 0].imshow(orig_img)
        axes[idx, 0].set_title(f"原图 | 真实: {CIFAR100_CLASSES[true_label]}", fontsize=10)
        axes[idx, 0].axis("off")
        axes[idx, 1].imshow(cam, cmap="jet")
        axes[idx, 1].set_title(f"Grad-CAM | 预测: {CIFAR100_CLASSES[pred_label]}", fontsize=10)
        axes[idx, 1].axis("off")
        axes[idx, 2].imshow(overlay)
        status = "✓" if pred_label == true_label else "✗"
        axes[idx, 2].set_title(f"叠加 {status}", fontsize=10)
        axes[idx, 2].axis("off")

    plt.tight_layout()
    path = os.path.join(output_dir, "gradcam_visualization.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Grad-CAM 已保存至: {path}")


def generate_confusion_matrix_subset(all_preds, all_labels, output_dir, top_k=20):
    try:
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
    except ImportError:
        print("跳过混淆矩阵（需要 sklearn/seaborn）")
        return
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    class_errors = {}
    for cls in range(100):
        mask = all_labels == cls
        if mask.sum() > 0:
            class_errors[cls] = (all_preds[mask] != cls).sum()
    top_classes = sorted(sorted(class_errors, key=class_errors.get, reverse=True)[:top_k])
    mask = np.isin(all_labels, top_classes) & np.isin(all_preds, top_classes)
    filtered_labels, filtered_preds = all_labels[mask], all_preds[mask]
    if len(filtered_labels) == 0:
        return
    class_to_idx = {c: i for i, c in enumerate(top_classes)}
    cm = confusion_matrix(
        np.array([class_to_idx[l] for l in filtered_labels]),
        np.array([class_to_idx[p] for p in filtered_preds])
    )
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
                xticklabels=[CIFAR100_CLASSES[c] for c in top_classes],
                yticklabels=[CIFAR100_CLASSES[c] for c in top_classes],
                cbar_kws={"shrink": 0.8})
    plt.xlabel("Predicted"), plt.ylabel("True")
    plt.title(f"CIFAR-100 Confusion Matrix (top {top_k} error classes)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存至: {path}")


def main():
    parser = argparse.ArgumentParser(description="CIFAR-100 模型评估与 Grad-CAM")
    parser.add_argument("--checkpoint", type=str, required=True, help="checkpoint 路径")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "vit"])
    parser.add_argument("--input_size", type=int, default=128, help="输入尺寸")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_gradcam", type=int, default=10)
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    eval_dir = os.path.join(os.path.dirname(args.checkpoint), "eval_results")
    os.makedirs(eval_dir, exist_ok=True)
    print(f"结果输出: {eval_dir}")

    print("加载 CIFAR-100 测试集...")
    test_loader, test_dataset = get_test_loader(args.batch_size, args.num_workers, args.input_size)

    print(f"加载 {args.model} 模型...")
    model = build_model(args.model, num_classes=100, input_size=args.input_size)
    model, checkpoint = load_checkpoint(model, args.checkpoint, device)
    print(f"Checkpoint: Epoch {checkpoint.get('epoch', 'N/A')}, Best Acc {checkpoint.get('best_acc', 'N/A')}%")

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, all_preds, all_labels = evaluate_model(model, test_loader, criterion, device)
    print(f"\n{'='*50}")
    print(f"测试集: Loss {test_loss:.4f} | Accuracy {test_acc:.2f}%")
    print(f"{'='*50}")

    eval_results = {
        "test_loss": test_loss, "test_accuracy": test_acc,
        "checkpoint_best_acc": checkpoint.get("best_acc"),
    }
    with open(os.path.join(eval_dir, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)

    generate_gradcam_visualizations(model, args.model, test_dataset, device, eval_dir, args.num_gradcam)
    generate_confusion_matrix_subset(all_preds, all_labels, eval_dir)

    print(f"\n评估完成！结果保存至: {eval_dir}")
    return test_acc


if __name__ == "__main__":
    main()