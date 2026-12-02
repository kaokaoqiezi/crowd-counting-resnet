# -*- coding: utf-8 -*-
"""
人流密度检测 / 人数统计实验
数据：
- 训练图片目录：D:\大数据实验操作\机器学习期末\train
- 测试图片目录：D:\大数据实验操作\机器学习期末\test\test
- 训练标注：D:\大数据实验操作\机器学习期末\train.json

运行方式：
1. 安装依赖：
   pip install torch torchvision pandas pillow matplotlib scikit-learn tqdm
2. 进入本文件所在目录，运行：
   python crowd_counting_experiment.py
3. 输出：
   output/train_label_summary.csv
   output/training_curve.png
   output/test_predictions.csv
   output/experiment_summary.txt
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms


# =========================
# 1. 路径配置
# =========================
TRAIN_DIR = r"D:\大数据实验操作\机器学习期末\train"
TEST_DIR = r"D:\大数据实验操作\机器学习期末\test\test"
JSON_PATH = r"D:\大数据实验操作\机器学习期末\train.json"
OUTPUT_DIR = "output"

# 电脑性能一般就用 5；想要效果更好可以改为 10 或 20
EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
IMAGE_SIZE = 224
VAL_RATIO = 0.2
SEED = 42


# =========================
# 2. 固定随机种子
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# 3. 读取标注文件
# =========================
def load_annotations(json_path: str) -> pd.DataFrame:
    """读取 train.json，提取图片名、人数、标注类型。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data["annotations"]:
        rows.append({
            "name": item["name"],
            "filename": os.path.basename(item["name"]),
            "count": int(item["num"]),
            "type": item.get("type", ""),
            "ann_num": len(item.get("annotation", [])),
        })

    df = pd.DataFrame(rows)
    return df


def build_image_index(root_dir: str) -> Dict[str, str]:
    """
    建立图片索引。
    这样无论图片在 train 根目录，还是 train/stage1/train 子目录，都能通过文件名找到。
    """
    root = Path(root_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in exts:
            image_paths[p.name] = str(p)
    return image_paths


def attach_paths(df: pd.DataFrame, train_dir: str) -> pd.DataFrame:
    image_index = build_image_index(train_dir)
    df = df.copy()
    df["path"] = df["filename"].map(image_index)
    missing = df["path"].isna().sum()
    print(f"训练标注数量：{len(df)}")
    print(f"成功匹配图片：{len(df) - missing}")
    print(f"未匹配图片：{missing}")
    if missing > 0:
        print("未匹配样例：")
        print(df[df["path"].isna()][["name", "filename"]].head())
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    return df


# =========================
# 4. 数据集类
# =========================
class CrowdCountDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)

        # 人数回归：标签为 count
        y = torch.tensor([float(row["count"])], dtype=torch.float32)
        return img, y


class TestImageDataset(Dataset):
    def __init__(self, test_dir: str, transform=None):
        self.transform = transform
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.paths = sorted([p for p in Path(test_dir).rglob("*") if p.suffix.lower() in exts])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, path.name


# =========================
# 5. 模型：ResNet18 迁移学习回归模型
# =========================
def build_model() -> nn.Module:
    """
    使用 ResNet18 作为特征提取器，将最后一层改为输出 1 个数，即预测人数。
    """
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model


# =========================
# 6. 评价指标
# =========================
def mae(pred, target):
    return torch.mean(torch.abs(pred - target)).item()


def rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


# =========================
# 7. 训练与验证
# =========================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_mae, n = 0.0, 0.0, 0

    for images, labels in tqdm(loader, desc="训练", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        preds = model(images)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_mae += mae(preds.detach(), labels) * bs
        n += bs

    return total_loss / n, total_mae / n


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_mae, total_rmse, n = 0.0, 0.0, 0.0, 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="验证", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            preds = model(images)
            loss = criterion(preds, labels)

            bs = images.size(0)
            total_loss += loss.item() * bs
            total_mae += mae(preds, labels) * bs
            total_rmse += rmse(preds, labels) * bs
            n += bs

    return total_loss / n, total_mae / n, total_rmse / n


# =========================
# 8. 绘制训练曲线
# =========================
def plot_curve(history: List[dict], output_path: str):
    epochs = [h["epoch"] for h in history]
    train_mae = [h["train_mae"] for h in history]
    val_mae = [h["val_mae"] for h in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_mae, marker="o", label="Train MAE")
    plt.plot(epochs, val_mae, marker="o", label="Val MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title("Training Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


# =========================
# 9. 测试集预测
# =========================
def predict_test(model, test_dir: str, transform, device, output_csv: str):
    test_dataset = TestImageDataset(test_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    results = []
    model.eval()
    with torch.no_grad():
        for images, names in tqdm(test_loader, desc="测试集预测"):
            images = images.to(device)
            preds = model(images).cpu().numpy().reshape(-1)

            # 人数不能为负，四舍五入为整数
            preds = np.maximum(preds, 0)
            preds_int = np.rint(preds).astype(int)

            for name, pred in zip(names, preds_int):
                results.append({"filename": name, "pred_count": int(pred)})

    pd.DataFrame(results).to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"测试集预测结果已保存：{output_csv}")


# =========================
# 10. 主程序
# =========================
def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备：", device)

    # 读取与分析数据
    df = load_annotations(JSON_PATH)
    df = attach_paths(df, TRAIN_DIR)

    summary = {
        "样本数": len(df),
        "最小人数": int(df["count"].min()),
        "最大人数": int(df["count"].max()),
        "平均人数": float(df["count"].mean()),
        "中位数人数": float(df["count"].median()),
        "bbox标注数量": int((df["type"] == "bbox").sum()),
        "dot标注数量": int((df["type"] == "dot").sum()),
    }
    print("数据统计：", summary)

    df.to_csv(os.path.join(OUTPUT_DIR, "train_label_summary.csv"), index=False, encoding="utf-8-sig")

    # 图像预处理
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = CrowdCountDataset(df, transform=train_transform)

    val_size = int(len(full_dataset) * VAL_RATIO)
    train_size = len(full_dataset) - val_size
    generator = torch.Generator().manual_seed(SEED)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    # 验证集不要使用随机增强
    val_dataset.dataset.transform = val_test_transform

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model().to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_mae = float("inf")
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_mae = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_mae, val_rmse = validate(model, val_loader, criterion, device)

        log = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mae": train_mae,
            "val_loss": val_loss,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
        }
        history.append(log)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f}, train_MAE={train_mae:.4f} | "
            f"val_loss={val_loss:.4f}, val_MAE={val_mae:.4f}, val_RMSE={val_rmse:.4f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
            print("已保存当前最优模型。")

    pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, "training_log.csv"), index=False, encoding="utf-8-sig")
    plot_curve(history, os.path.join(OUTPUT_DIR, "training_curve.png"))

    # 加载最优模型并预测测试集
    best_model_path = os.path.join(OUTPUT_DIR, "best_model.pth")
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    predict_test(
        model=model,
        test_dir=TEST_DIR,
        transform=val_test_transform,
        device=device,
        output_csv=os.path.join(OUTPUT_DIR, "test_predictions.csv")
    )

    # 写出实验总结
    with open(os.path.join(OUTPUT_DIR, "experiment_summary.txt"), "w", encoding="utf-8") as f:
        f.write("人流密度检测实验总结\n")
        f.write("=" * 30 + "\n")
        for k, v in summary.items():
            f.write(f"{k}：{v}\n")
        f.write(f"训练轮数：{EPOCHS}\n")
        f.write(f"最优验证集 MAE：{best_val_mae:.4f}\n")
        f.write("模型方法：ResNet18 迁移学习 + 回归预测人数\n")
        f.write("损失函数：SmoothL1Loss\n")
        f.write("评价指标：MAE、RMSE\n")

    print("全部完成，结果保存在 output 文件夹。")


if __name__ == "__main__":
    main()
