import os
import numpy as np


import torch
import torch.nn as nn


from torchvision import transforms, models


import matplotlib.pyplot as plt
# import seaborn as sns
from tqdm import tqdm

from PIL import Image  # 添加这行
import staintools
from staintools.miscellaneous.exceptions import TissueMaskException
import cv2


from datetime import datetime

normalizer = None


def fit_reference(path):
    """Initialize the original Vahadane transform using a local RGB reference."""
    global normalizer
    normalizer = staintools.StainNormalizer(method="vahadane")
    with Image.open(path) as image:
        reference = np.asarray(image.convert("RGB"), dtype=np.uint8)
    normalizer.fit(reference)
    normalizer.extractor.luminosity_threshold = 0.6

print("初始化染色标准化完成")


# def is_tissue_patch_otsu(patch_array, tissue_ratio_threshold=0.05):
#     """
#     使用 Otsu 阈值判断 patch 是否包含组织
#     Args:
#         patch_array: np.ndarray, RGB, uint8, (H, W, 3)
#         tissue_ratio_threshold: 判定为组织的最小比例
#     Returns:
#         bool: True = 有组织, False = 背景
#     """
#
#     # RGB → Gray
#     gray = cv2.cvtColor(patch_array, cv2.COLOR_RGB2GRAY)
#
#     # Otsu 自动阈值
#     _, tissue_mask = cv2.threshold(
#         gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
#     )
#
#     # 计算组织比例
#     tissue_ratio = np.sum(tissue_mask > 0) / tissue_mask.size
#
#     return tissue_ratio >= tissue_ratio_threshold

class TissuePatchDetector:
    """组织Patch检测器（基于固定阈值）"""

    def __init__(self, tissue_threshold=200, saturation_threshold=30,
                 tissue_ratio_threshold=0.05, method='fixed'):
        """
        初始化检测器

        参数:
            tissue_threshold: 组织灰度阈值 (0-255)
            saturation_threshold: 饱和度阈值 (0-255)
            tissue_ratio_threshold: 组织比例阈值 (0-1)
            method: 检测方法 ('fixed', 'hsv', 'combined')
        """
        self.tissue_threshold = tissue_threshold
        self.saturation_threshold = saturation_threshold
        self.tissue_ratio_threshold = tissue_ratio_threshold
        self.method = method

    def is_tissue_patch_fixed(self, patch_array):
        """
        使用固定阈值判断patch是否包含组织

        参数:
            patch_array: RGB图像, uint8, (H, W, 3)

        返回:
            bool: True=有组织, False=背景
        """
        # RGB -> 灰度
        gray = cv2.cvtColor(patch_array, cv2.COLOR_RGB2GRAY)

        # 使用固定阈值（通常组织区域比背景暗）
        # 病理图像中，组织通常比白色背景暗
        tissue_mask = gray < self.tissue_threshold

        # 计算组织比例
        tissue_ratio = np.sum(tissue_mask) / tissue_mask.size

        return tissue_ratio >= self.tissue_ratio_threshold

    def is_tissue_patch_hsv(self, patch_array):
        """
        使用HSV颜色空间判断组织

        参数:
            patch_array: RGB图像, uint8, (H, W, 3)

        返回:
            bool: True=有组织, False=背景
        """
        # RGB -> HSV
        hsv = cv2.cvtColor(patch_array, cv2.COLOR_RGB2HSV)

        # 组织检测逻辑:
        # 1. 排除白色背景（高亮度、低饱和度）
        # 2. 排除黑色区域（低亮度）
        # 3. 保留中间色调区域（通常为组织）

        # 亮度通道 (Value)
        value = hsv[:, :, 2]

        # 饱和度通道 (Saturation)
        saturation = hsv[:, :, 1]

        # 创建组织掩码
        # 排除太亮（白色背景）和太暗（黑色区域）的部分
        tissue_mask = (value > 30) & (value < 220) & (saturation > self.saturation_threshold)

        # 计算组织比例
        tissue_ratio = np.sum(tissue_mask) / tissue_mask.size

        return tissue_ratio >= self.tissue_ratio_threshold

    def is_tissue_patch_combined(self, patch_array):
        """
        组合方法判断组织

        参数:
            patch_array: RGB图像, uint8, (H, W, 3)

        返回:
            bool: True=有组织, False=背景
        """
        # 方法1: 固定阈值
        gray = cv2.cvtColor(patch_array, cv2.COLOR_RGB2GRAY)
        mask_fixed = gray < self.tissue_threshold

        # 方法2: HSV方法
        hsv = cv2.cvtColor(patch_array, cv2.COLOR_RGB2HSV)
        value = hsv[:, :, 2]
        saturation = hsv[:, :, 1]
        mask_hsv = (value > 30) & (value < 220) & (saturation > self.saturation_threshold)

        # 结合两种方法（逻辑与）
        tissue_mask = mask_fixed & mask_hsv

        # 计算组织比例
        tissue_ratio = np.sum(tissue_mask) / tissue_mask.size

        return tissue_ratio >= self.tissue_ratio_threshold

    def is_tissue_patch_adaptive(self, patch_array):
        """
        自适应阈值方法（适合不均匀光照）

        参数:
            patch_array: RGB图像, uint8, (H, W, 3)

        返回:
            bool: True=有组织, False=背景
        """
        # RGB -> 灰度
        gray = cv2.cvtColor(patch_array, cv2.COLOR_RGB2GRAY)

        # 自适应阈值（适合光照不均匀的情况）
        tissue_mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        tissue_mask = tissue_mask > 0

        # 计算组织比例
        tissue_ratio = np.sum(tissue_mask) / tissue_mask.size

        return tissue_ratio >= self.tissue_ratio_threshold

    def is_tissue_patch(self, patch_array):
        """
        主函数：判断patch是否包含组织

        参数:
            patch_array: RGB图像, uint8, (H, W, 3)

        返回:
            bool: True=有组织, False=背景
        """
        if self.method == 'fixed':
            return self.is_tissue_patch_fixed(patch_array)
        elif self.method == 'hsv':
            return self.is_tissue_patch_hsv(patch_array)
        elif self.method == 'combined':
            return self.is_tissue_patch_combined(patch_array)
        elif self.method == 'adaptive':
            return self.is_tissue_patch_adaptive(patch_array)
        else:
            raise ValueError(f"未知方法: {self.method}")

    def visualize_detection(self, patch_array, save_path=None):
        """
        可视化组织检测过程

        参数:
            patch_array: RGB图像
            save_path: 保存路径（可选）
        """
        # 创建子图
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 原始图像
        axes[0, 0].imshow(patch_array)
        axes[0, 0].set_title('原始Patch')
        axes[0, 0].axis('off')

        # 灰度图像
        gray = cv2.cvtColor(patch_array, cv2.COLOR_RGB2GRAY)
        axes[0, 1].imshow(gray, cmap='gray')
        axes[0, 1].set_title('灰度图像')
        axes[0, 1].axis('off')

        # 固定阈值结果
        tissue_mask_fixed = gray < self.tissue_threshold
        axes[0, 2].imshow(tissue_mask_fixed, cmap='gray')
        axes[0, 2].set_title(f'固定阈值(<{self.tissue_threshold})')
        axes[0, 2].axis('off')

        # HSV检测结果
        hsv = cv2.cvtColor(patch_array, cv2.COLOR_RGB2HSV)
        value = hsv[:, :, 2]
        saturation = hsv[:, :, 1]
        tissue_mask_hsv = (value > 30) & (value < 220) & (saturation > self.saturation_threshold)
        axes[1, 0].imshow(tissue_mask_hsv, cmap='gray')
        axes[1, 0].set_title('HSV检测')
        axes[1, 0].axis('off')

        # 组合方法结果
        tissue_mask_combined = tissue_mask_fixed & tissue_mask_hsv
        axes[1, 1].imshow(tissue_mask_combined, cmap='gray')
        axes[1, 1].set_title('组合方法')
        axes[1, 1].axis('off')

        # 最终判断结果
        is_tissue = self.is_tissue_patch(patch_array)

        # 创建叠加显示
        overlay = patch_array.copy()
        if is_tissue:
            # 组织区域用绿色半透明覆盖
            overlay[tissue_mask_combined] = [0, 255, 0]
            result_text = '组织区域 ✓'
            color = 'green'
        else:
            # 背景区域用红色半透明覆盖
            overlay[~tissue_mask_combined] = [255, 0, 0]
            result_text = '背景区域 ✗'
            color = 'red'

        alpha = 0.3
        overlay_img = cv2.addWeighted(patch_array, 1 - alpha, overlay, alpha, 0)

        axes[1, 2].imshow(overlay_img)
        axes[1, 2].set_title(f'结果: {result_text}', color=color, fontweight='bold')
        axes[1, 2].axis('off')

        # 计算统计信息
        tissue_ratio_fixed = np.sum(tissue_mask_fixed) / tissue_mask_fixed.size
        tissue_ratio_hsv = np.sum(tissue_mask_hsv) / tissue_mask_hsv.size
        tissue_ratio_combined = np.sum(tissue_mask_combined) / tissue_mask_combined.size

        stats_text = f"""
统计信息:
固定阈值比例: {tissue_ratio_fixed:.3f}
HSV方法比例: {tissue_ratio_hsv:.3f}
组合方法比例: {tissue_ratio_combined:.3f}
阈值: {self.tissue_ratio_threshold}
最终判断: {'组织' if is_tissue else '背景'}
        """

        plt.figtext(0.5, 0.01, stats_text, ha='center', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

        plt.suptitle('组织检测分析', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

        return is_tissue, tissue_mask_combined

    def batch_filter_patches(self, patches, coordinates=None, verbose=True):
        """
        批量过滤patch，只保留组织区域

        参数:
            patches: patch列表（PIL图像或numpy数组）
            coordinates: 坐标列表（可选）
            verbose: 是否显示进度

        返回:
            filtered_patches: 过滤后的patch列表
            filtered_coords: 过滤后的坐标列表（如果提供了coordinates）
            tissue_mask_info: 组织掩码信息
        """
        filtered_patches = []
        filtered_coords = [] if coordinates is not None else None
        tissue_mask_info = []

        iterator = enumerate(patches)
        if verbose:
            from tqdm import tqdm
            iterator = tqdm(enumerate(patches), desc="过滤组织patch", total=len(patches))

        tissue_count = 0
        background_count = 0

        for i, patch in iterator:
            # 转换为numpy数组
            if not isinstance(patch, np.ndarray):
                patch_array = np.array(patch)
            else:
                patch_array = patch

            # 判断是否为组织
            is_tissue = self.is_tissue_patch(patch_array)

            if is_tissue:
                filtered_patches.append(patch)
                if coordinates is not None:
                    filtered_coords.append(coordinates[i])
                tissue_count += 1
            else:
                background_count += 1

            # 记录掩码信息
            tissue_mask_info.append({
                'patch_idx': i,
                'is_tissue': is_tissue,
                'method': self.method
            })

        if verbose:
            print(f"\n过滤完成!")
            print(f"组织patch: {tissue_count}")
            print(f"背景patch: {background_count}")
            print(f"保留比例: {tissue_count / (tissue_count + background_count) * 100:.1f}%")

        if coordinates is not None:
            return filtered_patches, filtered_coords, tissue_mask_info
        else:
            return filtered_patches, tissue_mask_info

"""测试组织检测"""
# 创建检测器（使用固定阈值）
detector = TissuePatchDetector(
    tissue_threshold=200,        # 固定阈值
    saturation_threshold=30,     # 饱和度阈值
    tissue_ratio_threshold=0.05, # 组织比例阈值
    method='combined'           # 使用组合方法
)
# # 模拟一个病理patch
# # 创建模拟图像：组织（较暗）和背景（较亮）
# patch_size = 224
# patch = np.ones((patch_size, patch_size, 3), dtype=np.uint8) * 240  # 白色背景
# # 添加一些组织区域（较暗）
# patch[50:150, 50:150] = np.random.randint(50, 150, (100, 100, 3))
# # 检测组织
# is_tissue = detector.is_tissue_patch(patch)
# is_tissue, tissue_mask = detector.visualize_detection(patch)


class PatchFeatureExtractor:
    """Patch特征提取器"""

    def __init__(self, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._init_resnet()
        self.transform = self._get_transform()

    def _init_resnet(self):
        """初始化ResNet50特征提取模型"""
        model = models.resnet50(pretrained=True)
        # 移除最后的全连接层，使用倒数第二层的输出作为特征
        model = nn.Sequential(*list(model.children())[:-1])
        model = model.to(self.device)
        model.eval()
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

    def extract_features_from_arrays(self, patch_arrays, batch_size=32):
        """
        从numpy数组提取特征

        参数:
            patch_arrays: patch图像数组 (n_patches, H, W, C)
            batch_size: 批处理大小

        返回:
            features: 特征向量数组
        """
        if len(patch_arrays) == 0:
            return np.array([])

        print(f"Extracting features from {len(patch_arrays)} patches...")

        features = []

        # 分批处理
        for i in tqdm(range(0, len(patch_arrays), batch_size), desc="Extracting features"):
            batch_arrays = patch_arrays[i:i + batch_size]
            batch_tensors = []

            num = 0

            for patch_array in batch_arrays:
                # is_tissue = detector.is_tissue_patch(patch_array)
                # # 染色标准化
                # patch_raw = patch_array
                # if is_tissue:
                #     try:
                #         patch_array = normalizer.transform(patch_array)
                #         print("是组织区域，染色归一化成功")
                #     except:
                #         patch_array = np.ones_like(patch_array, dtype=np.uint8) * 255
                #         print("不是组织区域，直接设置为白色，staintool")
                #
                # else:
                #     patch_array = np.ones_like(patch_array, dtype=np.uint8) * 255
                #     print("不是组织区域，直接设置为白色，fixed_otus+hsv")
                #
                # fig, axes = plt.subplots(1, 2, figsize=(8, 4))
                # axes[0].imshow(patch_raw.astype('uint8'))
                # axes[0].set_title("Original Patch")
                # axes[0].axis("off")
                # axes[1].imshow(patch_array.astype('uint8'))
                # axes[1].set_title("Stain Normalized")
                # axes[1].axis("off")
                #
                # plt.tight_layout()
                # plt.show()

                num += 1
                try:
                    patch_array = normalizer.transform(patch_array)
                    print(f"{num}/{batch_size} 是组织区域，染色归一化成功")
                except TissueMaskException:
                    patch_array = np.ones_like(patch_array, dtype=np.uint8) * 255
                    print(f"{num}/{batch_size} 不是组织区域，直接设置为白色，staintool")


                patch_image = Image.fromarray(patch_array.astype('uint8'))

                # 预处理
                patch_tensor = self.transform(patch_image)
                batch_tensors.append(patch_tensor)

            # 转换为tensor并移动到设备
            batch_tensor = torch.stack(batch_tensors).to(self.device)

            # 提取特征
            with torch.no_grad():
                batch_features = self.model(batch_tensor)
                batch_features = batch_features.squeeze().cpu().numpy()

                # 处理单个样本的情况
                if len(batch_features.shape) == 1:
                    batch_features = batch_features.reshape(1, -1)

                features.append(batch_features)

                # 释放内存
                del batch_tensor, batch_features
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # 合并所有特征
        if len(features) > 0:
            features = np.vstack(features)
            print(f"✓ Feature extraction complete")
            print(f"  Feature shape: {features.shape}")
            print(f"  Feature dimension: {features.shape[1]}")
            return features
        else:
            print("Warning: No features extracted!")
            return np.array([])

    def extract_features_streaming(self, npz_path, batch_size=32, save_path=None):
        """
        流式提取特征，避免内存溢出

        参数:
            npz_path: npz文件路径
            batch_size: 批处理大小
            save_path: 特征保存路径

        返回:
            features: 特征向量数组
        """
        print(f"Streaming feature extraction from {npz_path}...")

        # 加载npz文件的元数据
        with np.load(npz_path, allow_pickle=True) as data:
            patches = data['patches']
            total_patches = len(patches)

        print(f"Total patches to process: {total_patches}")

        # 分批处理
        all_features = []

        # 计算批次数量
        n_batches = (total_patches + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(n_batches), desc="Processing batches"):
            # 计算当前批次的索引
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, total_patches)

            # 加载当前批次的数据
            batch_arrays = patches[start_idx:end_idx]

            # 提取特征
            batch_features = self.extract_features_from_arrays(batch_arrays, batch_size=batch_size)

            if len(batch_features) > 0:
                all_features.append(batch_features)

            # 释放内存
            del batch_arrays, batch_features
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 合并所有特征
        if len(all_features) > 0:
            features = np.vstack(all_features)

            # 保存特征（修改这里：同时保存patches和features）
            if save_path:
                self.save_patches_and_features(npz_path, features, save_path)

            return features
        else:
            return np.array([])

    def save_patches_and_features(self, source_npz_path, features, output_path):
        """
        同时保存原始patch图像和提取的特征

        参数:
            source_npz_path: 包含原始patch的npz文件路径
            features: 提取的特征数组
            output_path: 输出文件路径
        """
        print(f"Saving patches and features to {output_path}...")

        # 1. 加载原始patch图像
        with np.load(source_npz_path, allow_pickle=True) as data:
            patch_arrays = data['patches']

            # 获取其他可选信息
            save_dict = {'patches': patch_arrays, 'features': features}

            # 添加其他可能存在的字段
            for key in data.files:
                if key not in ['patches', 'features']:
                    save_dict[key] = data[key]

        # 2. 添加特征信息
        save_dict['features'] = features
        save_dict['feature_shape'] = features.shape
        save_dict['feature_dtype'] = str(features.dtype)
        save_dict['patch_shape'] = patch_arrays.shape
        save_dict['patch_dtype'] = str(patch_arrays.dtype)
        save_dict['timestamp'] = str(datetime.now())
        save_dict['n_samples'] = len(patch_arrays)

        # 3. 保存为npz文件
        np.savez_compressed(output_path, **save_dict)

        # 4. 计算并打印信息
        patch_size_gb = patch_arrays.nbytes / (1024 ** 3)
        feature_size_gb = features.nbytes / (1024 ** 3)
        total_size_gb = patch_size_gb + feature_size_gb

        print(f"\n✓ Patches and features saved to {output_path}")
        print(f"  Total samples: {len(patch_arrays)}")
        print(f"  Patch shape: {patch_arrays.shape}")
        print(f"  Feature shape: {features.shape}")
        print(f"  Patch size: {patch_size_gb:.2f} GB")
        print(f"  Feature size: {feature_size_gb:.2f} GB")
        print(f"  Total size: {total_size_gb:.2f} GB")

        return output_path

    def save_features_only(self, features, output_path):
        """
        只保存特征（保持向后兼容）

        参数:
            features: 特征数组
            output_path: 输出文件路径
        """
        print(f"Saving features to {output_path}...")

        # 保存特征
        np.savez_compressed(
            output_path,
            features=features,
            feature_shape=features.shape
        )

        size_gb = features.nbytes / (1024 ** 3)
        print(f"✓ Features saved to {output_path}")
        print(f"  Feature shape: {features.shape}")
        print(f"  Feature size: {size_gb:.2f} GB")

        return output_path


def incremental_feature_extraction(patches_npz_path, output_dir=None, save_both=True, batch_size=1024):
    """
    增量特征提取：从已保存的patches文件中提取特征

    参数:
        patches_npz_path: 已保存的patches文件路径
        output_dir: 输出目录
        save_both: 是否同时保存patches和features
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(patches_npz_path), f"features_{timestamp}")

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Incremental Feature Extraction")
    print("=" * 60)

    # 初始化特征提取器
    extractor = PatchFeatureExtractor()

    # 提取特征
    if save_both:
        # 同时保存patches和features
        combined_path = os.path.join(output_dir, "patches_and_features.npz")
        features = extractor.extract_features_streaming(
            npz_path=patches_npz_path,
            batch_size=batch_size,
            save_path=combined_path
        )

        print(f"\n✓ Feature extraction completed")
        print(f"Patches and features saved to: {combined_path}")
        print(f"Number of features: {len(features)}")
        print(f"Feature dimension: {features.shape[1]}")

        return combined_path
    else:
        # 只保存features
        features_path = os.path.join(output_dir, "patch_features.npz")
        features = extractor.extract_features_streaming(
            npz_path=patches_npz_path,
            batch_size=32,
            save_path=features_path
        )

        print(f"\n✓ Feature extraction completed")
        print(f"Features saved to: {features_path}")
        print(f"Number of features: {len(features)}")
        print(f"Feature dimension: {features.shape[1]}")

        return features_path


def load_patches_and_features(npz_path):
    """
    加载同时包含patches和features的npz文件

    参数:
        npz_path: npz文件路径

    返回:
        patch_arrays: patch图像数组
        features: 特征数组
        metadata: 其他元数据
    """
    print(f"Loading patches and features from {npz_path}...")

    data = np.load(npz_path, allow_pickle=True)

    # 检查是否包含patches和features
    if 'patches' not in data or 'features' not in data:
        print("Warning: File does not contain both patches and features")
        print(f"Available keys: {list(data.files)}")

    # 获取patches和features
    patch_arrays = data['patches'] if 'patches' in data else None
    features = data['features'] if 'features' in data else None

    # 获取其他元数据
    metadata = {}
    for key in data.files:
        if key not in ['patches', 'features']:
            metadata[key] = data[key]

    if patch_arrays is not None:
        print(f"Patch arrays shape: {patch_arrays.shape}")
    if features is not None:
        print(f"Features shape: {features.shape}")

    print(f"✓ Data loaded successfully")

    return patch_arrays, features, metadata


def extract_and_save_single_file(patches_npz_path, output_path=None):
    """
    一站式函数：提取特征并保存到单个文件

    参数:
        patches_npz_path: 原始patches文件路径
        output_path: 输出文件路径（可选）
    """
    if output_path is None:
        # 生成默认输出路径
        base_name = os.path.splitext(patches_npz_path)[0]
        output_path = f"{base_name}_with_features.npz"

    print("=" * 60)
    print("Extracting and Saving Patches with Features")
    print("=" * 60)

    # 1. 加载原始patches
    print("\nStep 1: Loading patches...")
    with np.load(patches_npz_path, allow_pickle=True) as data:
        patch_arrays = data['patches']
        print(f"Loaded {len(patch_arrays)} patches")
        print(f"Patch shape: {patch_arrays.shape}")

    # 2. 提取特征
    print("\nStep 2: Extracting features...")
    extractor = PatchFeatureExtractor()
    features = extractor.extract_features_from_arrays(patch_arrays, batch_size=32)

    if len(features) == 0:
        print("Error: No features extracted!")
        return None

    # 3. 保存数据
    print("\nStep 3: Saving combined data...")
    with np.load(patches_npz_path, allow_pickle=True) as data:
        # 复制所有原始数据
        save_dict = {}
        for key in data.files:
            save_dict[key] = data[key]

        # 添加特征
        save_dict['features'] = features
        save_dict['feature_shape'] = features.shape
        save_dict['extraction_timestamp'] = str(datetime.now())
        save_dict['extractor'] = 'ResNet50'
        save_dict['feature_dim'] = features.shape[1]

        # 保存
        np.savez_compressed(output_path, **save_dict)

    print(f"\n✓ Combined data saved to {output_path}")
    print(f"  Total patches: {len(patch_arrays)}")
    print(f"  Feature dimension: {features.shape[1]}")

    return output_path


# 使用示例
