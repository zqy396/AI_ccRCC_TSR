import os
import numpy as np

import openslide
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms, models
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt
import cv2


class SVSPatchDataset(Dataset):
    """SVS Patch数据集类"""

    def __init__(self, patches, labels=None, transform=None):
        self.patches = patches
        self.transform = transform

        # 处理标签
        if labels is not None:
            if isinstance(labels, list):
                self.labels = torch.LongTensor(labels)
            elif isinstance(labels, np.ndarray):
                self.labels = torch.from_numpy(labels).long()
            elif isinstance(labels, torch.Tensor):
                self.labels = labels.long()
        else:
            self.labels = None

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = self.patches[idx]

        if self.transform:
            patch = self.transform(patch)

        if self.labels is not None:
            label = self.labels[idx]
            return patch, label
        return patch


def extract_patches_from_slide(svs_path, patch_size=224, stride=224, level=0, tissue_threshold=0.1):
    """
    从SVS文件中提取所有组织区域的patch

    参数:
        svs_path: SVS文件路径
        patch_size: patch大小
        stride: 滑动步长
        level: 读取层级（0为最高分辨率）
        tissue_threshold: 组织区域阈值

    返回:
        patches_list: patch图像列表
        coordinates: 对应的坐标列表
    """

    try:
        # 1. 打开SVS文件
        slide = openslide.OpenSlide(svs_path)

        # 获取切片信息
        dimensions = slide.dimensions  # 最高分辨率的尺寸
        level_dimensions = slide.level_dimensions  # 各层级的尺寸
        level_downsamples = slide.level_downsamples  # 各层级的缩放比例

        print(f"Slide dimensions: {dimensions}")
        print(f"Level dimensions: {level_dimensions}")
        print(f"Level {level} dimensions: {level_dimensions[level]}")

        # 2. 读取低分辨率图像用于组织检测
        low_res_level = len(level_dimensions) - 1
        low_res_img = slide.read_region((0, 0), low_res_level,
                                        level_dimensions[low_res_level])
        low_res_img = np.array(low_res_img.convert('RGB'))

        # 3. 组织检测（使用HSV颜色空间）
        hsv = cv2.cvtColor(low_res_img, cv2.COLOR_RGB2HSV)

        # 组织掩码：排除白色背景（低饱和度、高明度）和黑色区域（低明度）
        # 调整这些阈值以适应不同的染色
        saturation_threshold = 30  # 饱和度阈值
        value_low_threshold = 20  # 明度低阈值
        value_high_threshold = 240  # 明度高阈值（排除纯白）

        # tissue_mask = (hsv[:, :, 1] > saturation_threshold) & \
        #               (hsv[:, :, 2] > value_low_threshold) & \
        #               (hsv[:, :, 2] < value_high_threshold)

        tissue_mask = hsv[:, :, 2] < 235

        # 可选：形态学操作去除噪声
        kernel = np.ones((3, 3), np.uint8)
        tissue_mask = cv2.morphologyEx(tissue_mask.astype(np.uint8),
                                       cv2.MORPH_CLOSE, kernel)
        tissue_mask = cv2.morphologyEx(tissue_mask.astype(np.uint8),
                                       cv2.MORPH_OPEN, kernel)
        tissue_mask = tissue_mask.astype(bool)

        # 4. 计算缩放比例
        scale_factor = dimensions[0] / level_dimensions[low_res_level][0]

        # 5. 计算网格
        x_steps = (dimensions[0] - patch_size) // stride + 1
        y_steps = (dimensions[1] - patch_size) // stride + 1

        # 6. 创建可视化图像
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 左上：原始低分辨率图像
        axes[0, 0].imshow(low_res_img)
        # axes[0, 0].set_title('Original Low-Resolution Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        # axes[0, 0].text(0.02, 0.98, f'Size: {low_res_img.shape[1]}x{low_res_img.shape[0]}',
        #                 transform=axes[0, 0].transAxes, fontsize=10, color='white',
        #                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 中上：HSV饱和度通道
        axes[0, 1].imshow(hsv[:, :, 1], cmap='hot')
        # axes[0, 1].set_title('HSV Saturation Channel', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        # axes[0, 1].text(0.02, 0.98, f'Threshold: >{saturation_threshold}',
        #                 transform=axes[0, 1].transAxes, fontsize=10, color='white',
        #                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 右上：HSV明度通道
        axes[0, 2].imshow(hsv[:, :, 2], cmap='gray')
        # axes[0, 2].set_title('HSV Value (Brightness) Channel', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        # axes[0, 2].text(0.02, 0.98, f'Threshold: {value_low_threshold}-{value_high_threshold}',
        #                 transform=axes[0, 2].transAxes, fontsize=10, color='white',
        #                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 左下：基础组织掩码
        axes[1, 0].imshow(tissue_mask, cmap='gray')
        # axes[1, 0].set_title('Basic Tissue Mask', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        # axes[1, 0].text(0.02, 0.98, f'Pixels: {np.sum(tissue_mask):,}',
        #                 transform=axes[1, 0].transAxes, fontsize=10, color='white',
        #                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 中下：闭运算后的掩码
        axes[1, 1].imshow(tissue_mask, cmap='gray')
        # axes[1, 1].set_title('After Closing Operation', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        # axes[1, 1].text(0.02, 0.98, 'Fills small holes',
        #                 transform=axes[1, 1].transAxes, fontsize=10, color='white',
        #                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 右下：最终组织掩码（叠加在原始图像上）
        # 创建彩色掩码叠加
        overlay = low_res_img.copy()
        mask_color = np.zeros_like(low_res_img)
        mask_color[tissue_mask] = [255, 0, 0]  # 红色表示组织区域

        # 半透明叠加
        alpha = 0.3
        overlay = cv2.addWeighted(overlay, 1, mask_color, alpha, 0)

        axes[1, 2].imshow(overlay)
        # axes[1, 2].set_title('Final Tissue Mask (Red Overlay)', fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.show()

        # 关闭SVS文件
        # slide.close()

        print(f"Grid size: {x_steps} x {y_steps}")
        print(f"Total potential patches: {x_steps * y_steps}")

        # 6. 提取patch
        patches_list = []
        coordinates = []
        tissue_patch_count = 0
        non_tissue_patch_count = 0

        for i in tqdm(range(x_steps), desc="Extracting patches"):
            for j in range(y_steps):
                x = i * stride
                y = j * stride

                # 检查是否为组织区域
                low_res_x = min(int(x / scale_factor), tissue_mask.shape[1] - 1)
                low_res_y = min(int(y / scale_factor), tissue_mask.shape[0] - 1)

                if tissue_mask[low_res_y, low_res_x]:
                    try:
                        # 读取patch
                        patch = slide.read_region((x, y), level,
                                                  (patch_size, patch_size))
                        patch = patch.convert('RGB')

                        # 可选：检查patch质量
                        patch_array = np.array(patch)
                        patch_mean = patch_array.mean()

                        # 排除全白或全黑的patch
                        if 10 < patch_mean < 250:
                            patches_list.append(patch)
                            coordinates.append((x, y))
                            tissue_patch_count += 1
                        else:
                            non_tissue_patch_count += 1
                    except Exception as e:
                        print(f"Error reading patch at ({x}, {y}): {str(e)}")
                        continue
                else:
                    non_tissue_patch_count += 1

        # 7. 关闭SVS文件
        slide.close()

        # 8. 打印统计信息
        print(f"\nExtraction completed!")
        print(f"Tissue patches extracted: {tissue_patch_count}")
        print(f"Non-tissue patches skipped: {non_tissue_patch_count}")
        print(f"Total patches saved: {len(patches_list)}")

        # 如果提取到的patch太少，警告用户
        if len(patches_list) < 100:
            print(f"Warning: Only {len(patches_list)} patches extracted. You might want to:")
            print("1. Adjust tissue detection thresholds")
            print("2. Use a smaller stride for more patches")
            print("3. Check if the slide contains tissue")

        return patches_list, coordinates

    except Exception as e:
        print(f"Error processing {svs_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return [], []


def load_patch_classifier(model_path, device=None):
    """加载patch分类器模型"""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading model from {model_path}")

    # 1. 加载pickle文件
    with open(model_path, 'rb') as f:
        save_dict = pickle.load(f)

    # 2. 获取模型参数
    num_classes = save_dict['num_classes']

    # 3. 初始化模型
    model = models.resnet50(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    # 4. 加载权重
    model.load_state_dict(save_dict['model_state_dict'])

    model = model.to(device)
    model.eval()

    # 5. 图像预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    print(f"✓ Model loaded successfully!")
    print(f"  Number of classes: {num_classes}")
    print(f"  Device: {device}")

    return model, transform, num_classes


def predict_batch(model, transform, patches, device=None, batch_size=32):
    """
    流式批量预测patch - 避免一次性加载所有数据到内存

    参数:
        model: 模型
        transform: 预处理函数
        patches: patch图像列表
        device: 设备
        batch_size: 批处理大小

    返回:
        predictions: 预测标签数组
        probabilities: 预测概率数组
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if len(patches) == 0:
        return np.array([]), np.array([])

    print(f"Predicting {len(patches)} patches with batch size {batch_size}...")

    all_predictions = []
    all_probabilities = []

    # 使用tqdm显示进度
    from tqdm import tqdm

    for i in tqdm(range(0, len(patches), batch_size), desc="Processing batches"):
        # 获取当前batch的patches
        batch_patches = patches[i:i + batch_size]
        batch_tensors = []

        # 预处理当前batch
        for patch in batch_patches:
            patch_tensor = transform(patch)
            batch_tensors.append(patch_tensor)

        # 堆叠并移动到设备
        batch_tensor = torch.stack(batch_tensors).to(device)

        # 推理
        with torch.no_grad():
            outputs = model(batch_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = outputs.max(1)

            # 立即释放batch内存
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

            # 显式释放GPU内存（如果有的话）
            del batch_tensor, outputs, probabilities, predictions
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"✓ Prediction complete. Processed {len(all_predictions)} patches.")

    return np.array(all_predictions), np.array(all_probabilities)


def visualize_prediction_points_by_class(svs_path, coordinates, predictions,
                                         point_size=5, point_alpha=0.7,
                                         n_classes=15, figsize=(20, 15)):
    """
    为每个类别单独展示分布图，突出显示当前类别，其他类别灰色

    参数:
        svs_path: SVS文件路径
        coordinates: patch坐标列表 [(x1, y1), (x2, y2), ...]
        predictions: 预测的聚类标签 (0-14)
        point_size: 点的大小
        point_alpha: 点的透明度
        n_classes: 总类别数
        figsize: 图像大小
    """
    try:
        # 打开SVS文件
        slide = openslide.OpenSlide(svs_path)
        dimensions = slide.dimensions
        level_dimensions = slide.level_dimensions

        print(f"Slide: {os.path.basename(svs_path)}")
        print(f"Slide dimensions: {dimensions}")
        print(f"Number of points: {len(predictions)}")
        print(f"Unique clusters: {len(np.unique(predictions))}")

        # 获取原始图像
        print("Loading original slide...")
        low_res_level = len(level_dimensions) - 1
        if low_res_level < 0:
            low_res_level = 0

        low_res_img = slide.read_region((0, 0), low_res_level,
                                        level_dimensions[low_res_level])
        low_res_img_array = np.array(low_res_img.convert('RGB'))

        # 归一化坐标
        x_coords = np.array([coord[0] / dimensions[0] for coord in coordinates])
        y_coords = np.array([coord[1] / dimensions[1] for coord in coordinates])

        y_coords = 1 - y_coords  # 这会将坐标原点从左上角移到左下角


        # 调整y坐标以保持纵横比
        y_coords = y_coords * (dimensions[1] / dimensions[0])

        predictions = np.array(predictions)

        # 创建子图网格
        n_cols = 5  # 每行5个子图
        n_rows = (n_classes + 1) // n_cols  # 计算需要的行数

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows > 1 else [axes]

        # 使用tab20颜色映射
        cmap = plt.cm.tab20
        colors = cmap(np.linspace(0, 1, n_classes))

        # 为每个类别创建子图
        for class_idx in range(n_classes):
            ax = axes[class_idx]

            # 创建颜色数组
            point_colors = []
            point_sizes = []

            for i in range(len(predictions)):
                if predictions[i] == class_idx:
                    # 当前类别使用彩色
                    point_colors.append(colors[class_idx])
                    point_sizes.append(point_size * 1.5)  # 当前类别点稍大
                else:
                    # 其他类别使用灰色
                    point_colors.append((0.7, 0.7, 0.7, 0.3))  # 浅灰色，低透明度
                    point_sizes.append(point_size * 0.5)  # 其他类别点稍小

            # 绘制散点图
            scatter = ax.scatter(x_coords, y_coords, c=point_colors, s=point_sizes,
                                 alpha=point_alpha, edgecolors='none', linewidths=0)

            # 计算当前类别的统计信息
            class_mask = predictions == class_idx
            class_count = np.sum(class_mask)
            class_percentage = class_count / len(predictions) * 100

            # 设置标题
            ax.set_title(f'Class {class_idx}\n({class_count} patches, {class_percentage:.1f}%)',
                         fontsize=10, fontweight='bold')
            ax.set_xlabel('Normalized X', fontsize=8)
            ax.set_ylabel('Normalized Y', fontsize=8)
            ax.invert_yaxis()  # 保持图像坐标系
            ax.grid(True, alpha=0.2, linestyle='--')
            ax.set_aspect('equal')

            # 设置坐标轴范围
            ax.set_xlim([0, 1])
            ax.set_ylim([0, dimensions[1] / dimensions[0]])

            # 添加比例尺
            ax.text(0.02, 0.98, f'n={class_count}',
                    transform=ax.transAxes, fontsize=8,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # 隐藏多余的子图
        for i in range(n_classes, len(axes)):
            axes[i].axis('off')

        # 添加总标题
        plt.suptitle(f'Patch Classification by Class - {os.path.basename(svs_path)}\n'
                     f'Total patches: {len(predictions)} | Showing {n_classes} classes',
                     fontsize=14, fontweight='bold', y=1.02)

        plt.tight_layout()
        plt.show()

        # 关闭SVS文件
        slide.close()

        print(f"✓ 生成 {n_classes} 个类别的分布图")

        return fig

    except Exception as e:
        print(f"Error during visualization: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def create_simple_overlay(svs_path, coordinates, predictions, patch_size=224, output_path=None):

    # # 类别定义
    # class_names = [
    #     "Adipose", "Homogeneous_tissue", "Nucleated_cells", "other_3",
    #     "Tumor_subtype_1", "other_5", "other_6", "Stroma",
    #     "Lymphoid_immune", "other_9", "other_10", "other_11",
    #     "other_12", "Tumor_subtype_2", "Red_blood_cells"
    # ]
    #
    # # 主要类别颜色
    # colors = {
    #     4: [255, 0, 0, 150],  # 肿瘤亚型1: 红色
    #     13: [255, 100, 0, 150],  # 肿瘤亚型2: 橙色
    #     7: [0, 255, 0, 150],  # 基质: 绿色
    #     8: [0, 120, 255, 150],  # 免疫细胞: 蓝色
    #     0: [255, 255, 0, 50],  # 脂肪: 黄色
    #     2: [128, 0, 128, 80],  # 有核细胞: 紫色
    #     14: [139, 0, 0, 50],  # 红细胞: 暗红
    #     # 其他类别用浅灰色
    # }

    class_names = [
        "Adipose", "Homogeneous_tissue", "Non-neoplastic_epithelium", "other_3",
        "Tumor", "other_5", "other_6", "Stroma",
        "Lymphoid_immune", "other_9", "other_10", "other_11",
        "other_12", "Tumor", "Red_blood_cells"
    ]

    # 主要类别颜色
    colors = {
        4: [255, 0, 0, 150],  # 肿瘤亚型1: 红色
        13: [255, 0, 0, 150],  # 肿瘤亚型2: 橙色
        7: [0, 255, 0, 150],  # 基质: 绿色
        8: [255, 0, 0, 150],  # 免疫细胞: 蓝色
        0: [255, 255, 0, 50],  # 脂肪: 黄色
        2: [255, 0, 0, 150],  # 非肿瘤上皮: 紫色
        14: [139, 0, 0, 50],  # 红细胞: 暗红
        # 其他类别用浅灰色
    }

    # 主要类别颜色
    colors = {
        4: [255, 0, 0, 150],  # 肿瘤亚型1: 红色
        13: [255, 0, 0, 150],  # 肿瘤亚型2: 红色
        7: [0, 255, 0, 150],  # 基质: 绿色
        8: [0, 120, 255, 150],  # 免疫细胞: 蓝色
        0: [255, 255, 0, 50],  # 脂肪: 黄色
        2: [128, 0, 128, 80],  # 有核细胞: 紫色
        14: [139, 0, 0, 50],  # 红细胞: 暗红
        1: [0, 206, 209, 100],  # ⭐ 无定型胶质: 青蓝色（半透明）

        # 其他类别用浅灰色
    }


    # 默认颜色（其他类别）
    default_color = [150, 150, 150, 30]

    try:
        # 打开SVS文件
        slide = openslide.OpenSlide(svs_path)
        dimensions = slide.dimensions

        # 使用下采样（加快处理速度）
        downsample = 16
        target_width = dimensions[0] // downsample
        target_height = dimensions[1] // downsample

        # 读取基础图像
        if slide.level_count > 1:
            best_level = slide.get_best_level_for_downsample(downsample)
            level_img = slide.read_region((0, 0), best_level,
                                          slide.level_dimensions[best_level])
            base_img = np.array(level_img.convert('RGB'))
            if base_img.shape[1] != target_width:
                base_img = cv2.resize(base_img, (target_width, target_height))
        else:
            level_img = slide.read_region((0, 0), 0, dimensions)
            base_img = np.array(level_img.convert('RGB'))
            base_img = cv2.resize(base_img, (target_width, target_height))

        # 创建叠加层
        overlay = np.zeros((target_height, target_width, 4), dtype=np.uint8)

        # 填充分类结果
        patch_size_down = patch_size // downsample

        for coord, pred in zip(coordinates, predictions):
            pred_int = int(pred)
            color = colors.get(pred_int, default_color)

            x = coord[0] // downsample
            y = coord[1] // downsample

            if 0 <= x < target_width and 0 <= y < target_height:
                x_end = min(x + patch_size_down, target_width)
                y_end = min(y + patch_size_down, target_height)
                overlay[y:y_end, x:x_end] = color

        # 计算关键指标
        tumor_mask = (predictions == 4) | (predictions == 13)
        tumor_count = np.sum(tumor_mask)
        stroma_count = np.sum(predictions == 7)
        immune_count = np.sum(predictions == 8)
        total_count = len(predictions)

        tumor_ratio = tumor_count / total_count * 100
        stroma_ratio = stroma_count / total_count * 100
        immune_ratio = immune_count / total_count * 100
        tumor_stroma_ratio = tumor_count / (stroma_count + 1e-6)

        # 创建图1：组织分类叠加图
        plt.figure(figsize=(15, 6))

        # 子图1：分类叠加结果
        plt.subplot(1, 2, 1)
        plt.imshow(base_img)
        plt.imshow(overlay, alpha=0.6)
        plt.title(f'组织分类结果叠加\n{os.path.basename(svs_path)}', fontsize=12, fontweight='bold')
        plt.axis('off')

        # # 添加图例
        # legend_patches = []
        # for class_id, color in colors.items():
        #     if class_id in [4, 13, 7, 8, 0, 2, 14]:  # 只显示主要类别
        #         count = np.sum(predictions == class_id)
        #         if count > 0:
        #             rgb_color = [c / 255 for c in color[:3]]
        #             patch = mpatches.Patch(color=rgb_color,
        #                                    label=f'{class_names[class_id]}: {count}',
        #                                    alpha=0.7)
        #             legend_patches.append(patch)
        #
        # if legend_patches:
        #     plt.legend(handles=legend_patches, loc='upper right',
        #                fontsize=8, framealpha=0.8)

        # 子图2：定量分析图表
        plt.subplot(1, 2, 2)

        # 创建堆叠柱状图
        categories = ['肿瘤', '基质', '免疫', '其他']
        counts = [tumor_count, stroma_count, immune_count,
                  total_count - tumor_count - stroma_count - immune_count]
        percentages = [c / total_count * 100 for c in counts]

        bars = plt.bar(categories, counts, color=['red', 'green', 'blue', 'gray'], alpha=0.7)

        # 在每个柱子上添加数值
        for bar, count, pct in zip(bars, counts, percentages):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, height + max(counts) * 0.01,
                     f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=9)

        plt.title('组织成分定量分析', fontsize=12, fontweight='bold')
        plt.ylabel('Patch数量')
        plt.grid(True, alpha=0.3, axis='y')

        # 在图表下方添加关键指标
        metrics_text = f"""
关键指标:
• 总Patch数: {total_count}
• 肿瘤比例: {tumor_ratio:.1f}%
• 基质比例: {stroma_ratio:.1f}%
• 免疫比例: {immune_ratio:.1f}%
• 肿瘤-基质比: {tumor_stroma_ratio:.2f}
        """
        plt.figtext(0.5, 0.02, metrics_text, ha='center', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ 结果已保存至: {output_path}")

        plt.show()
        slide.close()

        # 返回结果
        return {
            'total_patches': total_count,
            'tumor_count': tumor_count,
            'stroma_count': stroma_count,
            'immune_count': immune_count,
            'tumor_ratio': tumor_ratio,
            'stroma_ratio': stroma_ratio,
            'immune_ratio': immune_ratio,
            'tumor_stroma_ratio': tumor_stroma_ratio,
            'tumor_subtype_1': np.sum(predictions == 4),
            'tumor_subtype_2': np.sum(predictions == 13)
        }

    except Exception as e:
        print(f"创建可视化失败: {str(e)}")
        return None


def infer_slide(svs_path, model_path, patch_size=224, output_dir='.'):
    """推理新的切片"""
    print(f"\nInferring slide: {os.path.basename(svs_path)}")

    # 1. 提取patches
    patches, coordinates = extract_patches_from_slide(
        svs_path, patch_size=patch_size
    )

    if len(patches) == 0:
        print("No patches extracted!")
        return None

    print(f"Extracted {len(patches)} patches")

    # 2. 加载模型
    model, transform, num_classes = load_patch_classifier(model_path)

    # 3. 预测
    predictions, probabilities = predict_batch(model, transform, patches)

    output_path = os.path.join(output_dir, f"inference_{os.path.basename(svs_path)}.png")

    results = create_simple_overlay(
        svs_path=svs_path,
        coordinates=coordinates,
        predictions=predictions,
        output_path=output_path
    )
