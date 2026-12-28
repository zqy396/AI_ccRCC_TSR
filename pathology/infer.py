import os
import numpy as np
import pandas as pd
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

        tissue_mask = hsv[:, :, 2] < 250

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
        axes[0, 0].set_title('Original Low-Resolution Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        axes[0, 0].text(0.02, 0.98, f'Size: {low_res_img.shape[1]}x{low_res_img.shape[0]}',
                        transform=axes[0, 0].transAxes, fontsize=10, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 中上：HSV饱和度通道
        axes[0, 1].imshow(hsv[:, :, 1], cmap='hot')
        axes[0, 1].set_title('HSV Saturation Channel', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        axes[0, 1].text(0.02, 0.98, f'Threshold: >{saturation_threshold}',
                        transform=axes[0, 1].transAxes, fontsize=10, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 右上：HSV明度通道
        axes[0, 2].imshow(hsv[:, :, 2], cmap='gray')
        axes[0, 2].set_title('HSV Value (Brightness) Channel', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        axes[0, 2].text(0.02, 0.98, f'Threshold: {value_low_threshold}-{value_high_threshold}',
                        transform=axes[0, 2].transAxes, fontsize=10, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 左下：基础组织掩码
        axes[1, 0].imshow(tissue_mask, cmap='gray')
        axes[1, 0].set_title('Basic Tissue Mask', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        axes[1, 0].text(0.02, 0.98, f'Pixels: {np.sum(tissue_mask):,}',
                        transform=axes[1, 0].transAxes, fontsize=10, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 中下：闭运算后的掩码
        axes[1, 1].imshow(tissue_mask, cmap='gray')
        axes[1, 1].set_title('After Closing Operation', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        axes[1, 1].text(0.02, 0.98, 'Fills small holes',
                        transform=axes[1, 1].transAxes, fontsize=10, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

        # 右下：最终组织掩码（叠加在原始图像上）
        # 创建彩色掩码叠加
        overlay = low_res_img.copy()
        mask_color = np.zeros_like(low_res_img)
        mask_color[tissue_mask] = [255, 0, 0]  # 红色表示组织区域

        # 半透明叠加
        alpha = 0.3
        overlay = cv2.addWeighted(overlay, 1, mask_color, alpha, 0)

        axes[1, 2].imshow(overlay)
        axes[1, 2].set_title('Final Tissue Mask (Red Overlay)', fontsize=12, fontweight='bold')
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


# def predict_batch(model, transform, patches, device=None):
#     """批量预测patch"""
#     device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
#     if len(patches) == 0:
#         return np.array([]), np.array([])
#
#     # 预处理所有patch
#     print(f"Preprocessing {len(patches)} patches...")
#     batch_tensors = []
#     for patch in patches:
#         patch_tensor = transform(patch)
#         batch_tensors.append(patch_tensor)
#     print(f"✓ Preprocessing complete.")
#
#     # 分批处理
#     batch_size = 32
#     all_predictions = []
#     all_probabilities = []
#
#     for i in range(0, len(batch_tensors), batch_size):
#         batch = batch_tensors[i:i + batch_size]
#         batch_tensor = torch.stack(batch).to(device)
#
#         with torch.no_grad():
#             outputs = model(batch_tensor)
#             probabilities = torch.softmax(outputs, dim=1)
#             _, predictions = outputs.max(1)
#
#             all_predictions.extend(predictions.cpu().numpy())
#             all_probabilities.extend(probabilities.cpu().numpy())
#
#     return np.array(all_predictions), np.array(all_probabilities)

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


def visualize_prediction_points(svs_path, coordinates, predictions,
                                point_size=20, point_alpha=0.7):
    """
    只展示原始图像和分类的点，点的大小是固定的

    参数:
        svs_path: SVS文件路径
        coordinates: patch坐标列表 [(x1, y1), (x2, y2), ...]
        predictions: 预测的聚类标签
        output_path: 输出图像路径
        point_size: 点的大小（固定值）
        point_alpha: 点的透明度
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

        # 创建1x2布局的图像
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        # 1. 原始低分辨率切片（左）
        print("Loading original slide...")
        low_res_level = len(level_dimensions) - 1
        if low_res_level < 0:
            low_res_level = 0

        low_res_img = slide.read_region((0, 0), low_res_level,
                                        level_dimensions[low_res_level])
        low_res_img_array = np.array(low_res_img.convert('RGB'))

        axes[0].imshow(low_res_img_array)
        axes[0].set_title('Original Slide', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # 2. 分类点图（右）
        print("Creating prediction points plot...")

        # 归一化坐标
        x_coords = [coord[0] / dimensions[0] for coord in coordinates]
        y_coords = [coord[1] / dimensions[1] for coord in coordinates]

        y_coords = np.array(y_coords) * (dimensions[1] / dimensions[0])

        # 获取唯一聚类和颜色
        unique_predictions = np.unique(predictions)
        n_clusters = len(unique_predictions)

        # 使用tab20颜色映射
        cmap = plt.cm.tab20
        colors = cmap(np.linspace(0, 1, n_clusters))
        pred_to_color = {pred: colors[i] for i, pred in enumerate(unique_predictions)}
        pred_colors = [pred_to_color[pred] for pred in predictions]

        # 绘制固定大小的点
        scatter = axes[1].scatter(x_coords, y_coords, c=pred_colors, s=point_size,
                                  alpha=point_alpha, edgecolors='black', linewidths=0.5)

        axes[1].set_title(f'Prediction Points ({len(predictions)} patches)',
                          fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Normalized X coordinate', fontsize=12)
        axes[1].set_ylabel('Normalized Y coordinate', fontsize=12)
        axes[1].invert_yaxis()  # 保持图像坐标系
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].set_aspect('equal')  # 保持纵横比

        # # 添加图例
        # legend_patches = [mpatches.Patch(color=color, label=f'Cluster {pred}')
        #                   for pred, color in pred_to_color.items()]
        # axes[1].legend(handles=legend_patches, loc='upper left', fontsize=10,
        #                bbox_to_anchor=(1.05, 1))
        #
        # # 添加统计信息文本
        # stats_text = f'Total points: {len(predictions)}\n'
        # stats_text += f'Clusters: {n_clusters}\n'
        #
        # # 计算各聚类比例
        # for pred in unique_predictions:
        #     count = np.sum(predictions == pred)
        #     percentage = count / len(predictions) * 100
        #     stats_text += f'Cluster {pred}: {count} ({percentage:.1f}%)\n'
        #
        # # 在图的右下角添加统计信息
        # axes[1].text(0.02, 0.02, stats_text, transform=axes[1].transAxes,
        #              fontsize=9, verticalalignment='bottom',
        #              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        #
        # # 添加总标题
        # slide_name = os.path.basename(svs_path)
        # plt.suptitle(f'Patch Classification Visualization: {slide_name}',
        #              fontsize=16, fontweight='bold', y=1.02)

        plt.tight_layout()
        # plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.show()

        # print(f"✓ Visualization saved to {output_path}")

        # 关闭SVS文件
        slide.close()

        return fig

    except Exception as e:
        print(f"Error during visualization: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# def visualize_inference_results(svs_path, coordinates, predictions, probabilities,
#                                 model_path=None, output_path='inference_results.png',
#                                 patch_size=224, level=0, max_patches_to_show=10000):
#     """
#     可视化推理结果：显示原始切片和预测的聚类分布
#
#     参数:
#         svs_path: SVS文件路径
#         coordinates: patch坐标列表 [(x1, y1), (x2, y2), ...]
#         predictions: 预测的聚类标签
#         probabilities: 预测概率
#         model_path: 模型路径（用于标题显示）
#         output_path: 输出图像路径
#         patch_size: patch大小
#         level: 切片层级
#         max_patches_to_show: 最大显示的patch数量
#     """
#
#     try:
#         # 打开SVS文件
#         slide = openslide.OpenSlide(svs_path)
#         dimensions = slide.dimensions
#         level_dimensions = slide.level_dimensions
#
#         print(f"Slide dimensions: {dimensions}")
#         print(f"Number of predicted patches: {len(predictions)}")
#         print(f"Number of unique predicted clusters: {len(np.unique(predictions))}")
#
#         # 限制显示的patch数量以提升性能
#         if len(coordinates) > max_patches_to_show:
#             indices = np.random.choice(len(coordinates), max_patches_to_show, replace=False)
#             coordinates = [coordinates[i] for i in indices]
#             predictions = predictions[indices]
#             probabilities = probabilities[indices]
#             print(f"Showing {max_patches_to_show} random patches for better performance")
#
#         # 创建图像 - 使用3x2布局
#         fig, axes = plt.subplots(3, 2, figsize=(20, 24))
#         axes = axes.flatten()
#
#         # 获取基本信息
#         slide_name = os.path.basename(svs_path)
#         if model_path:
#             model_name = os.path.basename(model_path)
#
#         # 1. 原始低分辨率切片（左上）
#         print("Creating low-resolution overview...")
#         low_res_level = len(level_dimensions) - 1
#         if low_res_level < 0:
#             low_res_level = 0
#
#         low_res_img = slide.read_region((0, 0), low_res_level,
#                                         level_dimensions[low_res_level])
#         low_res_img_array = np.array(low_res_img.convert('RGB'))
#         axes[0].imshow(low_res_img_array)
#         axes[0].set_title('Original Slide (Low Resolution)', fontsize=14, fontweight='bold')
#         axes[0].axis('off')
#
#         # 2. 聚类预测结果叠加在原始切片上（中上）
#         print("Creating prediction overlay...")
#         # 创建低分辨率版本的预测图
#         scale_factor = dimensions[0] / level_dimensions[low_res_level][0]
#         pred_overlay = np.zeros((low_res_img_array.shape[0], low_res_img_array.shape[1]))
#         pred_count = np.zeros((low_res_img_array.shape[0], low_res_img_array.shape[1]))
#
#         for (x, y), pred in zip(coordinates, predictions):
#             lr_x = min(int(x / scale_factor), low_res_img_array.shape[1] - 1)
#             lr_y = min(int(y / scale_factor), low_res_img_array.shape[0] - 1)
#             pred_overlay[lr_y, lr_x] = pred + 1  # +1避免0值
#             pred_count[lr_y, lr_x] += 1
#
#         # 计算平均值
#         mask = pred_count > 0
#         pred_overlay[mask] = pred_overlay[mask] / pred_count[mask]
#
#         # 叠加显示
#         axes[1].imshow(low_res_img_array, alpha=0.7)
#         pred_im = axes[1].imshow(pred_overlay, cmap='tab20', alpha=0.5, interpolation='nearest')
#         axes[1].set_title('Prediction Overlay on Original Slide', fontsize=14, fontweight='bold')
#         axes[1].axis('off')
#
#         # 3. 预测聚类分布散点图（右上）
#         print("Creating prediction scatter plot...")
#         x_coords = [coord[0] / dimensions[0] for coord in coordinates]
#         y_coords = [coord[1] / dimensions[1] for coord in coordinates]
#
#         unique_predictions = np.unique(predictions)
#         n_clusters = len(unique_predictions)
#
#         # 使用tab20颜色映射
#         cmap = plt.cm.tab20
#         colors = cmap(np.linspace(0, 1, n_clusters))
#         pred_to_color = {pred: colors[i] for i, pred in enumerate(unique_predictions)}
#         pred_colors = [pred_to_color[pred] for pred in predictions]
#
#         # 根据置信度调整点的大小
#         avg_confidences = []
#         for pred in predictions:
#             pred_idx = np.where(predictions == pred)[0]
#             if len(pred_idx) > 0:
#                 avg_conf = np.mean(probabilities[pred_idx, pred])
#                 avg_confidences.append(avg_conf)
#             else:
#                 avg_confidences.append(0)
#
#         # 置信度映射到点的大小
#         min_size, max_size = 10, 50
#         if max(avg_confidences) > min(avg_confidences):
#             sizes = min_size + (max_size - min_size) * (avg_confidences - min(avg_confidences)) / (
#                         max(avg_confidences) - min(avg_confidences))
#         else:
#             sizes = [20] * len(avg_confidences)
#
#         scatter = axes[2].scatter(x_coords, y_coords, c=pred_colors, s=sizes,
#                                   alpha=0.7, edgecolors='black', linewidths=0.5)
#         axes[2].set_title('Predicted Cluster Distribution', fontsize=14, fontweight='bold')
#         axes[2].set_xlabel('Normalized X coordinate', fontsize=12)
#         axes[2].set_ylabel('Normalized Y coordinate', fontsize=12)
#         axes[2].invert_yaxis()
#         axes[2].grid(True, alpha=0.3, linestyle='--')
#
#         # 添加图例
#         legend_patches = [mpatches.Patch(color=color, label=f'Cluster {pred}')
#                           for pred, color in pred_to_color.items()]
#         axes[2].legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
#
#         # 4. 预测置信度热图（左下）
#         print("Creating confidence heatmap...")
#         confidence_overlay = np.zeros((low_res_img_array.shape[0], low_res_img_array.shape[1]))
#         conf_count = np.zeros((low_res_img_array.shape[0], low_res_img_array.shape[1]))
#
#         for (x, y), pred, probs in zip(coordinates, predictions, probabilities):
#             lr_x = min(int(x / scale_factor), low_res_img_array.shape[1] - 1)
#             lr_y = min(int(y / scale_factor), low_res_img_array.shape[0] - 1)
#             confidence_overlay[lr_y, lr_x] += probs[pred]
#             conf_count[lr_y, lr_x] += 1
#
#         mask = conf_count > 0
#         confidence_overlay[mask] = confidence_overlay[mask] / conf_count[mask]
#
#         conf_im = axes[3].imshow(confidence_overlay, cmap='RdYlGn', vmin=0, vmax=1,
#                                  interpolation='nearest')
#         axes[3].set_title('Average Prediction Confidence Heatmap', fontsize=14, fontweight='bold')
#         axes[3].axis('off')
#         plt.colorbar(conf_im, ax=axes[3], label='Confidence Score')
#
#         # 5. 聚类统计分布（中下）
#         print("Creating prediction statistics...")
#         pred_counts = {}
#         pred_confidences = {}
#
#         for pred, prob in zip(predictions, probabilities):
#             pred_counts[pred] = pred_counts.get(pred, 0) + 1
#             if pred not in pred_confidences:
#                 pred_confidences[pred] = []
#             pred_confidences[pred].append(prob[pred])
#
#         # 计算平均置信度
#         avg_confs = {pred: np.mean(confs) for pred, confs in pred_confidences.items()}
#
#         preds_sorted = sorted(pred_counts.items())
#         pred_names = [f'Cluster {pred}' for pred, _ in preds_sorted]
#         pred_values = [count for _, count in preds_sorted]
#         pred_colors_bar = [pred_to_color[pred] for pred, _ in preds_sorted]
#
#         # 创建分组柱状图
#         x_pos = np.arange(len(pred_names))
#         width = 0.35
#
#         # 数量柱状图
#         bars1 = axes[4].bar(x_pos - width / 2, pred_values, width,
#                             color=pred_colors_bar, label='Count')
#         axes[4].set_xlabel('Predicted Cluster', fontsize=12)
#         axes[4].set_ylabel('Number of Patches', fontsize=12, color='blue')
#         axes[4].tick_params(axis='x', rotation=45)
#
#         # 置信度柱状图（次坐标轴）
#         ax2 = axes[4].twinx()
#         conf_values = [avg_confs[pred] for pred, _ in preds_sorted]
#         bars2 = ax2.bar(x_pos + width / 2, conf_values, width,
#                         color='red', alpha=0.7, label='Avg Confidence')
#         ax2.set_ylabel('Average Confidence', fontsize=12, color='red')
#         ax2.set_ylim([0, 1])
#
#         axes[4].set_title('Prediction Statistics: Count and Confidence', fontsize=14, fontweight='bold')
#         axes[4].set_xticks(x_pos)
#         axes[4].set_xticklabels(pred_names)
#
#         # 添加数值标签
#         for bar in bars1:
#             height = bar.get_height()
#             axes[4].text(bar.get_x() + bar.get_width() / 2., height,
#                          f'{int(height)}', ha='center', va='bottom', fontsize=10)
#
#         # 6. 高置信度示例patch（右下）
#         print("Creating high-confidence examples...")
#         max_examples = 9
#         examples_grid = []
#
#         # 按置信度排序
#         conf_scores = probabilities[np.arange(len(predictions)), predictions]
#         sorted_indices = np.argsort(-conf_scores)  # 降序排序
#
#         # 选择每个聚类的前几个高置信度样本
#         selected_indices = []
#         for pred in unique_predictions:
#             pred_indices = sorted_indices[predictions[sorted_indices] == pred]
#             selected_indices.extend(pred_indices[:3])  # 每个聚类选3个
#
#         # 确保不超过最大示例数
#         selected_indices = selected_indices[:max_examples]
#
#         for idx in selected_indices:
#             x, y = coordinates[idx]
#             pred = predictions[idx]
#             conf = conf_scores[idx]
#
#             try:
#                 patch = slide.read_region((x, y), level, (patch_size, patch_size))
#                 patch = np.array(patch.convert('RGB'))
#                 examples_grid.append((patch, pred, conf))
#             except:
#                 pass
#
#         # 显示示例patch网格
#         if examples_grid:
#             # 计算网格布局
#             n_examples = len(examples_grid)
#             n_cols = 3
#             n_rows = (n_examples + n_cols - 1) // n_cols
#
#             # 清空第六个子图
#             axes[5].clear()
#
#             # 创建子图网格
#             gs = axes[5].get_gridspec()
#             axes[5].remove()
#             axs = fig.add_subplot(gs[2, 1], frame_on=False)
#
#             for i, (patch, pred, conf) in enumerate(examples_grid):
#                 row = i // n_cols
#                 col = i % n_cols
#
#                 # 计算位置
#                 left = col * (1.0 / n_cols)
#                 bottom = 1.0 - (row + 1) * (1.0 / n_rows)
#                 width = 0.9 / n_cols
#                 height = 0.9 / n_rows
#
#                 # 添加子图
#                 ax = fig.add_axes([left, bottom, width, height])
#                 ax.imshow(patch)
#                 ax.set_title(f'Cluster {pred}\nConf: {conf:.3f}', fontsize=9)
#                 ax.axis('off')
#
#             # 添加标题
#             fig.text(0.75, 0.15, f'High-Confidence Examples\n({n_examples} patches)',
#                      ha='center', va='center', fontsize=12, fontweight='bold')
#
#         # 添加总标题
#         if model_path:
#             plt.suptitle(f'Inference Results: {slide_name}\n'
#                          f'Model: {model_name}\n'
#                          f'Patches: {len(predictions)} | Predicted Clusters: {n_clusters}',
#                          fontsize=18, fontweight='bold', y=1.0)
#         else:
#             plt.suptitle(f'Inference Results: {slide_name}\n'
#                          f'Patches: {len(predictions)} | Predicted Clusters: {n_clusters}',
#                          fontsize=18, fontweight='bold', y=1.0)
#
#         plt.tight_layout()
#         plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
#         plt.show()
#
#         print(f"✓ Inference visualization saved to {output_path}")
#
#         # 关闭SVS文件
#         slide.close()
#
#         return fig
#
#     except Exception as e:
#         print(f"Error during inference visualization: {str(e)}")
#         import traceback
#         traceback.print_exc()
#         return None


def create_simple_inference_report(svs_path, coordinates, predictions, probabilities,
                                   output_path='simple_inference_report.png'):
    """
    创建简单的推理报告（2x2布局）
    """
    try:
        slide = openslide.OpenSlide(svs_path)
        dimensions = slide.dimensions

        # 创建2x2布局
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. 原始切片
        low_res_level = len(slide.level_dimensions) - 1
        low_res_img = slide.read_region((0, 0), low_res_level,
                                        slide.level_dimensions[low_res_level])
        axes[0, 0].imshow(low_res_img)
        axes[0, 0].set_title('Original Slide', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        # 2. 预测分布
        x_coords = [coord[0] / dimensions[0] for coord in coordinates]
        y_coords = [coord[1] / dimensions[1] for coord in coordinates]

        unique_preds = np.unique(predictions)
        cmap = plt.cm.tab20
        colors = cmap(np.linspace(0, 1, len(unique_preds)))
        pred_to_color = {pred: colors[i] for i, pred in enumerate(unique_preds)}
        pred_colors = [pred_to_color[pred] for pred in predictions]

        axes[0, 1].scatter(x_coords, y_coords, c=pred_colors, s=10, alpha=0.7)
        axes[0, 1].set_title(f'Predicted Clusters ({len(predictions)} patches)',
                             fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('X (normalized)')
        axes[0, 1].set_ylabel('Y (normalized)')
        axes[0, 1].invert_yaxis()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 统计饼图
        pred_counts = {}
        for pred in predictions:
            pred_counts[pred] = pred_counts.get(pred, 0) + 1

        preds_sorted = sorted(pred_counts.items())
        labels = [f'Cluster {pred}' for pred, _ in preds_sorted]
        sizes = [count for _, count in preds_sorted]
        colors_pie = [pred_to_color[pred] for pred, _ in preds_sorted]

        axes[1, 0].pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%',
                       startangle=90)
        axes[1, 0].set_title('Cluster Proportions', fontsize=12, fontweight='bold')

        # 4. 置信度直方图
        confidences = probabilities[np.arange(len(predictions)), predictions]
        axes[1, 1].hist(confidences, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1, 1].set_title('Prediction Confidence Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Confidence')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)

        # 添加平均置信度文本
        avg_conf = np.mean(confidences)
        axes[1, 1].text(0.05, 0.95, f'Avg Conf: {avg_conf:.3f}',
                        transform=axes[1, 1].transAxes, fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        plt.suptitle(f'Inference Report: {os.path.basename(svs_path)}',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()

        slide.close()
        print(f"✓ Simple inference report saved to {output_path}")

        return fig

    except Exception as e:
        print(f"Error creating simple report: {str(e)}")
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

    # 4. 分析结果
    cluster_distribution = pd.Series(predictions).value_counts().to_dict()

    # 5. 创建详细可视化
    print("\nStep 4: Creating visualizations...")
    # detailed_output = os.path.join(output_dir, f"{slide_name}_detailed_{timestamp}.png")
    # visualize_inference_results(
    #     svs_path=svs_path,
    #     coordinates=coordinates,
    #     predictions=predictions,
    #     probabilities=probabilities,
    #     model_path=model_path,
    #     # output_path=detailed_output,
    #     patch_size=patch_size
    # )
    #
    visualize_prediction_points(
        svs_path=svs_path,
        coordinates=coordinates,
        predictions=predictions,
        # output_path="results.png",
        point_size=5,  # 固定点大小
        point_alpha=0.7  # 点透明度
    )


    print("\nInference Results:")
    total_patches = len(predictions)
    for cluster, count in sorted(cluster_distribution.items()):
        percentage = count / total_patches * 100
        print(f"  Cluster {cluster}: {count} patches ({percentage:.1f}%)")

    # 6. 保存结果
    result = {
        'slide_name': os.path.basename(svs_path),
        'patches': patches,
        'coordinates': coordinates,
        'predictions': predictions,
        'probabilities': probabilities,
        'cluster_distribution': cluster_distribution
    }

    # 保存为CSV
    result_df = pd.DataFrame({
        'patch_idx': range(len(patches)),
        'predicted_cluster': predictions,
        'x_coord': [coord[0] for coord in coordinates],
        'y_coord': [coord[1] for coord in coordinates],
    })

    csv_path = os.path.join(output_dir, f"inference_{os.path.basename(svs_path)}.csv")
    result_df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    return result
