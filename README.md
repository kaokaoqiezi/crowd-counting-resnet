# 人流密度检测（人数统计）

基于深度学习的人流密度检测实验：使用 **ResNet 迁移学习**对图像中的人数进行回归预测。

## 项目简介

给定人群场景图片，预测图中的人数。采用 ResNet18 作为特征提取器，将最后的全连接层替换为单神经元回归输出，直接回归人数。训练时使用 SmoothL1Loss，评价指标为 MAE 与 RMSE。

数据集共分训练集（含标注）、测试集两部分：
- 训练集 2000 张图片（`train.zip`），标注文件 `train.json`
- 测试集 1000 张图片（`test.zip`）

## 文件结构

```
.
├── crowd_counting_experiment.py                     # 主实验脚本（ResNet18 回归）
├── crowd_counting_experiment_with_exploration.py    # 带数据探索的版本
├── crowd_counting_experiment_with_exploration_full.py # 完整探索 + 训练版本
├── 数据说明.txt                                      # 数据集说明
└── README.md
```

## 环境依赖

```bash
pip install torch torchvision pandas pillow matplotlib scikit-learn tqdm
```

## 使用方法

1. 准备数据：将 `train.zip`、`test.zip` 解压，并准备好 `train.json` 标注。
2. 修改脚本开头的路径配置（`TRAIN_DIR`、`TEST_DIR`、`JSON_PATH`）。
3. 运行主脚本：

```bash
python crowd_counting_experiment.py
```

脚本会在 `output/` 目录下生成：
- `train_label_summary.csv` —— 训练标注统计
- `training_curve.png` —— 训练曲线
- `test_predictions.csv` —— 测试集预测结果
- `experiment_summary.txt` —— 实验总结

## 技术要点

- **模型**：ResNet18 迁移学习，最后一层替换为单输出回归头
- **损失函数**：SmoothL1Loss
- **优化器**：Adam（学习率 1e-4）
- **评价指标**：MAE、RMSE
- **数据增强**：随机水平翻转
- **数据划分**：训练集按 8:2 划分训练/验证

## 许可证

本项目仅用于学习与实验目的。
