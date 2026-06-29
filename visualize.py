"""
训练日志与结果可视化脚本
读取 history.json 和 eval_results.json，生成训练曲线、模型对比图和准确率柱状图
"""

import os
import json
import argparse
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(history, output_dir, model_name="model"):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], "b-", label="Train Loss", lw=1.5)
    axes[0].plot(epochs, history["test_loss"], "r-", label="Test Loss", lw=1.5)
    axes[0].set_xlabel("Epoch"), axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name.upper()} - Loss"), axes[0].legend(), axes[0].grid(alpha=0.3)
    best_epoch = history.get("best_epoch")
    if best_epoch and best_epoch <= len(epochs):
        axes[0].axvline(x=best_epoch, color="green", linestyle="--", alpha=0.5, label=f"Best Epoch ({best_epoch})")

    axes[1].plot(epochs, history["train_acc"], "b-", label="Train Acc", lw=1.5)
    axes[1].plot(epochs, history["test_acc"], "r-", label="Test Acc", lw=1.5)
    axes[1].set_xlabel("Epoch"), axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"{model_name.upper()} - Accuracy"), axes[1].legend(), axes[1].grid(alpha=0.3)
    best_acc = history.get("best_acc", 0)
    if best_acc:
        axes[1].axhline(y=best_acc, color="green", linestyle="--", alpha=0.5, label=f"Best ({best_acc:.2f}%)")
        axes[1].legend()

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_name}_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"训练曲线已保存: {path}")


def plot_model_comparison(histories, output_dir):
    if len(histories) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"resnet18": "#2196F3", "vit": "#FF5722"}
    for name, h in histories.items():
        epochs = range(1, len(h["train_loss"]) + 1)
        c = colors.get(name, "gray")
        axes[0].plot(epochs, h["test_loss"], color=c, label=f"{name}", lw=2)
        axes[1].plot(epochs, h["test_acc"], color=c, label=f"{name}", lw=2)
    axes[0].set_xlabel("Epoch"), axes[0].set_ylabel("Loss")
    axes[0].set_title("Model Comparison - Loss"), axes[0].legend(), axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch"), axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Model Comparison - Accuracy"), axes[1].legend(), axes[1].grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"模型对比图已保存: {path}")


def plot_eval_bar_chart(eval_results, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    models = list(eval_results.keys())
    accs = [eval_results[m]["test_accuracy"] for m in models]
    colors = ["#2196F3", "#FF5722"][:len(models)]
    bars = ax.bar(models, accs, color=colors, edgecolor="white", lw=1.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.axhline(y=75, color="red", linestyle="--", lw=1.5, alpha=0.7, label="Target (75%)")
    ax.set_ylim(0, max(accs) + 10)
    ax.set_ylabel("Accuracy (%)"), ax.set_title("CIFAR-100 Test Accuracy")
    ax.legend(), ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    path = os.path.join(output_dir, "eval_accuracy_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"柱状图已保存: {path}")


def main():
    parser = argparse.ArgumentParser(description="训练日志可视化")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--history_file", type=str, default=None)
    parser.add_argument("--eval_file", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    histories = {}

    if args.history_file:
        with open(args.history_file) as f:
            h = json.load(f)
        histories[h.get("model", "model")] = h
        plot_training_curves(h, args.output_dir, h.get("model", "model"))
    else:
        for hf in glob.glob(os.path.join(args.output_dir, "**", "history.json"), recursive=True):
            with open(hf) as f:
                h = json.load(f)
            name = h.get("model", os.path.basename(os.path.dirname(hf)))
            histories[name] = h
            plot_training_curves(h, os.path.dirname(hf), name)
        if len(histories) >= 2:
            plot_model_comparison(histories, args.output_dir)

    eval_results = {}
    if args.eval_file:
        with open(args.eval_file) as f:
            eval_results["model"] = json.load(f)
    else:
        for ef in glob.glob(os.path.join(args.output_dir, "**", "eval_results.json"), recursive=True):
            with open(ef) as f:
                er = json.load(f)
            name = os.path.basename(os.path.dirname(os.path.dirname(ef))) or "model"
            eval_results[name] = er

    if eval_results:
        plot_eval_bar_chart(eval_results, args.output_dir)

    if not histories and not eval_results:
        print(f"未找到 history.json 或 eval_results.json（搜索: {args.output_dir}）")
    else:
        print(f"可视化完成！处理 {len(histories)} 个训练历史, {len(eval_results)} 个评估结果")


if __name__ == "__main__":
    main()