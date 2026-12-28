import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
import os
from datetime import datetime
from PIL import Image
from sklearn.model_selection import train_test_split


class PatchImageDataset(Dataset):
    """Patch图像数据集"""

    def __init__(self, patch_arrays, labels, transform=None):
        """
        参数:
            patch_arrays: patch图像数组 (n_samples, H, W, C)
            labels: 标签数组 (n_samples,)
            transform: 图像预处理transform
        """
        self.patch_arrays = patch_arrays
        self.labels = torch.LongTensor(labels)
        self.transform = transform

    def __len__(self):
        return len(self.patch_arrays)

    def __getitem__(self, idx):
        patch_array = self.patch_arrays[idx]

        # 将numpy数组转换为PIL图像
        patch_image = Image.fromarray(patch_array.astype('uint8'))

        if self.transform:
            patch_image = self.transform(patch_image)

        label = self.labels[idx]
        return patch_image, label


class PatchClassifierTrainer:
    """Patch分类器训练器（使用ResNet50）"""

    def __init__(self, num_classes, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        self.model = self._init_classifier()
        self.criterion = nn.CrossEntropyLoss()
        self.transform = self._get_transform()

    def _init_classifier(self):
        """初始化分类器模型"""
        model = models.resnet50(pretrained=True)
        # 修改最后的全连接层以适应类别数量
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, self.num_classes)
        model = model.to(self.device)
        return model

    def _get_transform(self):
        """获取图像预处理transform"""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def train(self, train_loader, val_loader=None, num_epochs=50,
              learning_rate=0.001, patience=10):
        """训练分类器"""
        print(f"Training ResNet50 classifier for {self.num_classes} classes...")

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )

        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []

        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(num_epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}')
            for batch_idx, (data, target) in enumerate(train_bar):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = output.max(1)
                train_total += target.size(0)
                train_correct += predicted.eq(target).sum().item()

                # 更新进度条
                train_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100. * train_correct / train_total:.2f}%'
                })

            train_loss /= len(train_loader)
            train_accuracy = 100. * train_correct / train_total
            train_losses.append(train_loss)
            train_accuracies.append(train_accuracy)

            # 验证阶段
            if val_loader is not None:
                val_loss, val_accuracy = self._validate(val_loader)
                val_losses.append(val_loss)
                val_accuracies.append(val_accuracy)

                scheduler.step(val_loss)

                # 早停
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = self.model.state_dict().copy()
                    patience_counter = 0
                    print(f"  Best model updated! Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  Early stopping at epoch {epoch + 1}")
                        break

                print(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Train Acc={train_accuracy:.2f}%, "
                      f"Val Loss={val_loss:.4f}, Val Acc={val_accuracy:.2f}%")
            else:
                print(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Train Acc={train_accuracy:.2f}%")

        # 加载最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        # 可视化训练过程
        self._plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies)

        return self.model

    def _validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)

                val_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()

        val_loss /= len(val_loader)
        val_accuracy = 100. * val_correct / val_total

        return val_loss, val_accuracy

    def _plot_training_curves(self, train_losses, val_losses, train_accuracies, val_accuracies):
        """绘制训练曲线"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # 损失曲线
        axes[0].plot(train_losses, label='Train Loss', linewidth=2)
        if val_losses:
            axes[0].plot(val_losses, label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 准确率曲线
        axes[1].plot(train_accuracies, label='Train Accuracy', linewidth=2)
        if val_accuracies:
            axes[1].plot(val_accuracies, label='Val Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.suptitle(f'ResNet50 Training Progress ({self.num_classes} classes)',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
        plt.show()

    def predict(self, patch_arrays, batch_size=32):
        """预测patch图像"""
        self.model.eval()
        all_predictions = []
        all_probabilities = []

        # 创建临时数据集
        dataset = PatchImageDataset(patch_arrays, np.zeros(len(patch_arrays)), transform=self.transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        with torch.no_grad():
            for data, _ in tqdm(dataloader, desc="Predicting"):
                data = data.to(self.device)
                output = self.model(data)
                probabilities = torch.softmax(output, dim=1)
                _, predictions = output.max(1)

                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        return np.array(all_predictions), np.array(all_probabilities)

    def save_model(self, model_path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'transform': self.transform
        }, model_path)
        print(f"✓ ResNet50 model saved to {model_path}")


def load_complete_data(data_path):
    """
    加载包含所有数据的npy/npz文件

    参数:
        data_path: 数据文件路径

    返回:
        patches: patch图像数组
        labels: 标签数组
        n_clusters: 聚类数量
        metadata: 其他元数据
    """
    print(f"Loading complete data from {data_path}...")

    data = np.load(data_path, allow_pickle=True)

    # 检查文件格式
    if isinstance(data, np.ndarray):
        # 如果是.npy文件
        print("File format: .npy")
        # 假设数据是一个字典或数组
        if data.dtype == object:
            # 如果是字典形式的数组
            data_dict = data.item() if data.ndim == 0 else data[0]
        else:
            data_dict = {'patches': data}
    else:
        # 如果是.npz文件
        print("File format: .npz")
        data_dict = {}
        for key in data.files:
            data_dict[key] = data[key]

    # 提取数据
    patches = None
    labels = None
    n_clusters = None

    # 查找patches
    for key in ['patches', 'patch_arrays', 'images']:
        if key in data_dict:
            patches = data_dict[key]
            print(f"Found patches with key '{key}': {patches.shape}")
            break

    # 查找labels
    for key in ['labels', 'label', 'clusters']:
        if key in data_dict:
            labels = data_dict[key]
            print(f"Found labels with key '{key}': {labels.shape}")
            break

    # 查找n_clusters
    for key in ['n_clusters', 'num_clusters', 'k']:
        if key in data_dict:
            n_clusters = int(data_dict[key])
            print(f"Found n_clusters with key '{key}': {n_clusters}")
            break

    # 如果n_clusters未找到，从labels推断
    if n_clusters is None and labels is not None:
        n_clusters = len(np.unique(labels))
        print(f"Inferred n_clusters from labels: {n_clusters}")

    # 检查数据完整性
    if patches is None:
        raise ValueError("No patches found in the data file")

    if labels is None:
        raise ValueError("No labels found in the data file")

    if n_clusters is None:
        raise ValueError("No n_clusters found in the data file")

    # 确保数据对齐
    if len(patches) != len(labels):
        print(f"Warning: Data mismatch! Patches: {len(patches)}, Labels: {len(labels)}")
        min_len = min(len(patches), len(labels))
        patches = patches[:min_len]
        labels = labels[:min_len]
        print(f"Using first {min_len} aligned samples")

    print(f"✓ Data loaded successfully")
    print(f"  Patches shape: {patches.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Number of clusters: {n_clusters}")

    # 提取其他元数据
    metadata = {}
    for key, value in data_dict.items():
        if key not in ['patches', 'patch_arrays', 'images', 'labels', 'label', 'clusters',
                       'n_clusters', 'num_clusters', 'k']:
            metadata[key] = value

    return patches, labels, n_clusters, metadata


def train_classifier_from_complete_data(data_path, output_dir='./resnet_classifier'):
    """
    从包含所有数据的文件训练ResNet50分类器

    参数:
        data_path: 包含所有数据的文件路径（patches、labels、n_clusters）
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("Training ResNet50 Classifier from Complete Data")
    print("=" * 60)

    # 步骤1: 加载所有数据
    print("\nStep 1: Loading all data from single file...")
    patches, labels, n_clusters, metadata = load_complete_data(data_path)

    # 步骤2: 划分训练集和验证集
    print("\nStep 2: Splitting data into train/validation sets...")

    train_ratio = 0.8
    n_samples = len(patches)

    # 使用分层采样保持类别分布
    train_indices, val_indices = train_test_split(
        np.arange(n_samples),
        test_size=1 - train_ratio,
        stratify=labels,
        random_state=42
    )

    print(f"Training samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")

    # 步骤3: 创建数据集
    print("\nStep 3: Creating datasets...")

    # 初始化训练器获取transform
    trainer = PatchClassifierTrainer(num_classes=n_clusters)

    # 创建完整数据集
    full_dataset = PatchImageDataset(patches, labels, transform=trainer.transform)

    # 创建训练和验证子集
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)

    # 创建数据加载器
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # 步骤4: 训练分类器
    print("\nStep 4: Training ResNet50 classifier...")

    model = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        learning_rate=0.001,
        patience=10
    )

    # 步骤5: 保存模型
    print("\nStep 5: Saving model...")
    model_path = os.path.join(output_dir, f'resnet50_classifier_{timestamp}.pth')
    trainer.save_model(model_path)

    # 步骤6: 评估模型
    print("\nStep 6: Evaluating model...")

    # 在验证集上评估
    val_predictions, val_probabilities = trainer.predict(
        patches[val_indices], batch_size=batch_size
    )

    val_labels = labels[val_indices]
    accuracy = np.mean(val_predictions == val_labels)
    print(f"Validation accuracy: {accuracy:.4f}")

    # 计算每个类别的准确率
    print("\nPer-class accuracy:")
    class_accuracies = {}
    for class_idx in range(n_clusters):
        class_mask = val_labels == class_idx
        if np.sum(class_mask) > 0:
            class_acc = np.mean(val_predictions[class_mask] == class_idx)
            class_accuracies[class_idx] = class_acc
            print(f"  Class {class_idx}: {class_acc:.4f} ({np.sum(class_mask)} samples)")

    # 步骤7: 保存完整的分类器系统
    print("\nStep 7: Saving classifier system...")

    classifier_system = {
        'classifier_type': 'resnet50',
        'model_state_dict': trainer.model.state_dict(),
        'num_classes': n_clusters,
        'transform': trainer.transform,
        'validation_accuracy': accuracy,
        'class_accuracies': class_accuracies,
        'n_training_samples': len(train_indices),
        'n_validation_samples': len(val_indices),
        'labels_distribution': np.bincount(labels).tolist(),
        'timestamp': timestamp,
        'data_path': data_path,
        'model_architecture': 'resnet50',
        'metadata': metadata  # 保存原始元数据
    }

    system_path = os.path.join(output_dir, f'classifier_system_{timestamp}.pkl')
    with open(system_path, 'wb') as f:
        pickle.dump(classifier_system, f)

    print(f"✓ Classifier system saved to {system_path}")

    # 步骤8: 可视化一些预测结果
    print("\nStep 8: Visualizing predictions...")
    visualize_sample_predictions(
        patches[val_indices[:20]],
        val_labels[:20],
        val_predictions[:20],
        val_probabilities[:20],
        output_path=os.path.join(output_dir, f'sample_predictions_{timestamp}.png')
    )

    # 步骤9: 保存训练配置
    print("\nStep 9: Saving training configuration...")
    config = {
        'data_path': data_path,
        'output_dir': output_dir,
        'train_ratio': train_ratio,
        'batch_size': batch_size,
        'num_epochs': 50,
        'learning_rate': 0.001,
        'patience': 10,
        'timestamp': timestamp,
        'results': {
            'model_path': model_path,
            'system_path': system_path,
            'accuracy': accuracy,
            'n_clusters': n_clusters
        }
    }

    config_path = os.path.join(output_dir, f'training_config_{timestamp}.json')
    import json
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"✓ Training configuration saved to {config_path}")

    print("\n" + "=" * 60)
    print("Classifier Training Completed Successfully!")
    print("=" * 60)
    print(f"Model saved: {model_path}")
    print(f"System saved: {system_path}")
    print(f"Configuration saved: {config_path}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Number of clusters: {n_clusters}")

    return {
        'trainer': trainer,
        'model': model,
        'model_path': model_path,
        'system_path': system_path,
        'config_path': config_path,
        'accuracy': accuracy,
        'n_clusters': n_clusters
    }


def visualize_sample_predictions(patch_arrays, true_labels, predictions, probabilities,
                                 output_path='sample_predictions.png', n_samples=16):
    """可视化样本预测结果"""
    n_samples = min(n_samples, len(patch_arrays))

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.flatten()

    for i in range(n_samples):
        ax = axes[i]
        patch = patch_arrays[i]
        true_label = true_labels[i]
        pred_label = predictions[i]
        prob = probabilities[i][pred_label]

        ax.imshow(patch)

        # 设置标题颜色（正确为绿色，错误为红色）
        color = 'green' if true_label == pred_label else 'red'

        ax.set_title(f'True: {true_label}, Pred: {pred_label}\nConf: {prob:.3f}',
                     color=color, fontsize=10)
        ax.axis('off')

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Sample predictions saved to {output_path}")


def test_classifier_from_complete_data(data_path, model_path, test_ratio=0.2):
    """
    使用完整数据文件测试分类器

    参数:
        data_path: 数据文件路径
        model_path: 模型文件路径
        test_ratio: 测试集比例
    """
    print("=" * 60)
    print("Testing Classifier with Complete Data")
    print("=" * 60)

    # 步骤1: 加载数据
    print("\nStep 1: Loading data...")
    patches, labels, n_clusters, metadata = load_complete_data(data_path)

    # 步骤2: 加载模型
    print(f"\nStep 2: Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')

    # 初始化训练器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainer = PatchClassifierTrainer(num_classes=n_clusters, device=device)
    trainer.model.load_state_dict(checkpoint['model_state_dict'])

    # 步骤3: 划分测试集
    print(f"\nStep 3: Splitting data (test ratio: {test_ratio})...")
    _, test_indices = train_test_split(
        np.arange(len(patches)),
        test_size=test_ratio,
        stratify=labels,
        random_state=42
    )

    test_patches = patches[test_indices]
    test_labels = labels[test_indices]

    print(f"Test samples: {len(test_patches)}")

    # 步骤4: 预测
    print("\nStep 4: Making predictions...")
    predictions, probabilities = trainer.predict(test_patches, batch_size=32)

    # 步骤5: 计算指标
    print("\nStep 5: Calculating metrics...")
    accuracy = np.mean(predictions == test_labels)
    print(f"Test accuracy: {accuracy:.4f}")

    # 混淆矩阵
    from sklearn.metrics import confusion_matrix, classification_report
    cm = confusion_matrix(test_labels, predictions)

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(classification_report(test_labels, predictions))

    return {
        'predictions': predictions,
        'probabilities': probabilities,
        'test_labels': test_labels,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'trainer': trainer
    }


# 使用示例
