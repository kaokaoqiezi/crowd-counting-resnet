
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ---- 数据增强 ----
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ---- Dataset ----
class CrowdDataset(Dataset):
    def __init__(self, annotations_file, images_dir, transform=None):
        with open(annotations_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)['annotations']
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_info = self.data[idx]
        img_path = os.path.join(self.images_dir, os.path.basename(img_info['name']))
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = float(img_info['num'])
        return image, label, img_path

# ---- 构建模型 ----
def build_model(pretrained=True):
    # 默认使用预训练权重
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model

# ---- 可视化预测结果 ----
def visualize_prediction(image_path, pred_count, save_dir="visualization"):
    os.makedirs(save_dir, exist_ok=True)
    img = Image.open(image_path).convert('RGB')
    plt.imshow(img)
    plt.title(f"Predicted Count: {pred_count:.1f}")
    plt.axis('off')
    base_name = os.path.basename(image_path)
    plt.savefig(os.path.join(save_dir, base_name))
    plt.close()

# ---- 训练、验证和测试逻辑 ----
# 以下逻辑保持原始文件结构，只需在测试阶段调用 visualize_prediction
if __name__ == "__main__":
    main()