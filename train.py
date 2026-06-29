"""
图像分类器训练脚本
支持 ResNet-18 和 ViT (Vision Transformer) 两种架构，使用迁移学习在 CIFAR-100 上训练。

优化策略（适用于 CPU 环境）：
  阶段1：冻结骨干网络 → 预提取特征 → 只训练分类头（极快）
  阶段2：解冻全部层 → 全模型微调（可选）
"""

import os
import json
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models import vit_b_16, ViT_B_16_Weights
from tqdm import tqdm


def get_args():
    parser = argparse.ArgumentParser(description="CIFAR-100 图像分类器训练")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["resnet18", "vit"], help="模型架构")
    parser.add_argument("--epochs_cls", type=int, default=10,
                        help="分类头训练轮数")
    parser.add_argument("--epochs_finetune", type=int, default=5,
                        help="全模型微调轮数（设为0跳过）")
    parser.add_argument("--batch_size", type=int, default=256, help="批次大小")
    parser.add_argument("--lr_cls", type=float, default=1e-3, help="分类头学习率")
    parser.add_argument("--lr_finetune", type=float, default=5e-5, help="微调学习率")
    parser.add_argument("--num_workers", type=int, default=2, help="数据加载线程数")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="输出目录")
    parser.add_argument("--device", type=str, default="cpu", help="训练设备")
    parser.add_argument("--input_size", type=int, default=128, help="输入图像尺寸")
    return parser.parse_args()


def get_transforms(input_size=128):
    """获取数据增强和预处理转换"""
    train_transform = transforms.Compose([
        transforms.Resize(input_size + 32),
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(input_size + 32),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, test_transform


def get_datasets(input_size=128):
    """加载 CIFAR-100 数据集"""
    train_transform, test_transform = get_transforms(input_size)
    train_dataset = torchvision.datasets.CIFAR100(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root="./data", train=False, download=True, transform=test_transform
    )
    return train_dataset, test_dataset


def adapt_vit_input_size(vit, input_size):
    """调整 ViT 位置编码以适配不同输入尺寸（双线性插值）"""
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


def build_model(model_type="resnet18", num_classes=100, freeze_backbone=True, input_size=128):
    """构建预训练模型，可选择冻结骨干网络"""
    if model_type == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if freeze_backbone:
            for name, param in model.named_parameters():
                if "fc" not in name:
                    param.requires_grad = False
    elif model_type == "vit":
        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        model = adapt_vit_input_size(model, input_size)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        if freeze_backbone:
            for name, param in model.named_parameters():
                if "heads" not in name:
                    param.requires_grad = False
    return model


def get_feature_extractor(model, model_type="resnet18"):
    """返回去掉分类头的骨干网络，用于特征提取"""
    if model_type == "resnet18":
        backbone = nn.Sequential(*list(model.children())[:-1])
        backbone.eval()
    elif model_type == "vit":
        backbone = model
        backbone.eval()
    return backbone


@torch.inference_mode()
def extract_features(backbone, dataset, batch_size, num_workers, device):
    """将整个数据集通过骨干网络，预提取特征向量"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=False)
    backbone = backbone.to(device)
    backbone.eval()

    # 先取一个样本确定特征维度
    sample_img, _ = dataset[0]
    sample_feat = backbone(sample_img.unsqueeze(0).to(device))
    feature_dim = sample_feat.view(-1).shape[0]

    # 预分配 tensor
    total = len(dataset)
    all_features = torch.empty(total, feature_dim, dtype=torch.float32)
    all_labels = torch.empty(total, dtype=torch.long)

    start_idx = 0
    for images, labels in tqdm(loader, desc="提取特征"):
        images = images.to(device)
        features = backbone(images)
        features = features.view(features.size(0), -1)
        bs = features.size(0)
        all_features[start_idx:start_idx + bs] = features.cpu()
        all_labels[start_idx:start_idx + bs] = labels
        start_idx += bs
        del images, features, labels

    return all_features, all_labels


def train_epoch(model, loader, criterion, optimizer, device, desc="Train"):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc=desc)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix({"loss": f"{running_loss/(pbar.n+1):.4f}",
                          "acc": f"{100.*correct/total:.2f}%"})
    return running_loss / len(loader), 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """评估模型"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in tqdm(loader, desc="评估"):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return running_loss / len(loader), 100. * correct / total


def main():
    args = get_args()
    device = torch.device(args.device)
    print(f"使用设备: {device}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.output_dir, f"{args.model}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"输出目录: {save_dir}")

    print("\n加载 CIFAR-100 数据集...")
    train_dataset, test_dataset = get_datasets(args.input_size)
    print(f"训练集: {len(train_dataset)}, 测试集: {len(test_dataset)}")

    # ========== 阶段1: 特征预提取 + 分类头训练 ==========
    print(f"\n{'='*60}")
    print("阶段1: 冻结骨干网络，预提取特征，训练分类头")
    print("="*60)

    model = build_model(args.model, num_classes=100, freeze_backbone=True,
                        input_size=args.input_size)

    if args.model == "resnet18":
        feature_dim = model.fc.in_features
        classifier = model.fc
    else:
        feature_dim = model.heads.head.in_features
        classifier = nn.Linear(feature_dim, 100)
        model.heads.head = nn.Identity()

    backbone = get_feature_extractor(model, args.model)
    print(f"特征维度: {feature_dim}")

    print("正在提取训练集特征...")
    train_features, train_labels = extract_features(
        backbone, train_dataset, args.batch_size, args.num_workers, device
    )
    print(f"训练集特征: {train_features.shape}")

    print("正在提取测试集特征...")
    test_features, test_labels = extract_features(
        backbone, test_dataset, args.batch_size, args.num_workers, device
    )
    print(f"测试集特征: {test_features.shape}")

    train_feat_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=512, shuffle=True, num_workers=0
    )
    test_feat_loader = DataLoader(
        TensorDataset(test_features, test_labels),
        batch_size=512, shuffle=False, num_workers=0
    )

    criterion = nn.CrossEntropyLoss()
    optimizer_cls = optim.AdamW(classifier.parameters(), lr=args.lr_cls, weight_decay=1e-4)
    scheduler_cls = optim.lr_scheduler.CosineAnnealingLR(optimizer_cls, T_max=args.epochs_cls)

    history = {
        "model": args.model, "train_loss": [], "train_acc": [],
        "test_loss": [], "test_acc": [], "best_acc": 0.0, "best_epoch": 0,
    }
    best_acc = 0.0

    print(f"\n开始训练分类头，共 {args.epochs_cls} 轮...")
    start_time = time.time()
    for epoch in range(1, args.epochs_cls + 1):
        train_loss, train_acc = train_epoch(
            classifier, train_feat_loader, criterion, optimizer_cls, device,
            desc=f"Epoch {epoch} [分类头训练]"
        )
        test_loss, test_acc = evaluate(classifier, test_feat_loader, criterion, device)
        scheduler_cls.step()
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        print(f"Epoch {epoch:3d}/{args.epochs_cls} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
        if test_acc > best_acc:
            best_acc = test_acc
            history["best_acc"] = best_acc
            history["best_epoch"] = epoch

    phase1_time = time.time() - start_time
    print(f"\n阶段1完成！用时: {phase1_time:.1f}s | 最佳 Acc: {best_acc:.2f}%")

    # 装回分类头
    if args.model == "resnet18":
        model.fc = classifier
    else:
        model.heads.head = classifier

    # ========== 阶段2: 全模型微调 ==========
    if args.epochs_finetune > 0:
        print(f"\n{'='*60}")
        print(f"阶段2: 解冻全部层，全模型微调 {args.epochs_finetune} 轮")
        print("="*60)
        for param in model.parameters():
            param.requires_grad = True
        model = model.to(device)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.num_workers)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.num_workers)

        optimizer_ft = optim.AdamW(model.parameters(), lr=args.lr_finetune, weight_decay=1e-4)
        scheduler_ft = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=args.epochs_finetune)

        start_time = time.time()
        for epoch in range(1, args.epochs_finetune + 1):
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer_ft, device,
                desc=f"Epoch {epoch} [全模型微调]"
            )
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)
            scheduler_ft.step()
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["test_loss"].append(test_loss)
            history["test_acc"].append(test_acc)
            print(f"Epoch {epoch:3d}/{args.epochs_finetune} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
            if test_acc > best_acc:
                best_acc = test_acc
                history["best_acc"] = best_acc
                history["best_epoch"] = args.epochs_cls + epoch
                torch.save({
                    "epoch": args.epochs_cls + epoch,
                    "model_state_dict": model.state_dict(),
                    "best_acc": best_acc, "history": history, "arch": args.model,
                }, os.path.join(save_dir, "best_model.pth"))
                print(f"  >>> 保存最佳模型，Acc: {best_acc:.2f}%")
        phase2_time = time.time() - start_time
    else:
        phase2_time = 0
        torch.save({
            "epoch": history["best_epoch"],
            "model_state_dict": model.state_dict(),
            "best_acc": best_acc, "history": history, "arch": args.model,
        }, os.path.join(save_dir, "best_model.pth"))

    # 保存最终结果
    torch.save({
        "epoch": args.epochs_cls + args.epochs_finetune,
        "model_state_dict": model.state_dict(),
        "best_acc": best_acc, "history": history, "arch": args.model,
    }, os.path.join(save_dir, "final_model.pth"))

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    config = {
        "model": args.model, "input_size": args.input_size, "num_classes": 100,
        "epochs_cls": args.epochs_cls, "epochs_finetune": args.epochs_finetune,
        "best_accuracy": best_acc, "best_epoch": history["best_epoch"],
    }
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    total_time = phase1_time + phase2_time
    print(f"\n{'='*60}")
    print(f"训练完成！总用时: {total_time:.1f}s ({total_time/60:.1f} 分钟)")
    print(f"最终测试准确率: {best_acc:.2f}%")
    print(f"所有输出已保存至: {save_dir}")


if __name__ == "__main__":
    main()