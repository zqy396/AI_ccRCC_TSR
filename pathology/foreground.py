import numpy as np
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
import os


class TissuePatchFilter:
    """组织Patch过滤器"""

    def __init__(self, tissue_threshold=200, tissue_ratio_threshold=0.05):
        """
        初始化过滤器

        参数:
            tissue_threshold: 组织灰度阈值 (0-255)
            tissue_ratio_threshold: 组织比例阈值 (0-1)
        """
        self.tissue_threshold = tissue_threshold
        self.tissue_ratio_threshold = tissue_ratio_threshold

    def is_tissue_patch(self, patch_array):
        """
        判断patch是否包含组织（使用固定阈值）

        参数:
            patch_array: RGB图像, uint8, (H, W, 3)

        返回:
            bool: True=有组织, False=背景
        """
        # 检查输入
        if patch_array is None:
            return False

        if not isinstance(patch_array, np.ndarray):
            return False

        if len(patch_array.shape) != 3 or patch_array.shape[2] != 3:
            return False

        try:
            # RGB -> 灰度
            gray = cv2.cvtColor(patch_array, cv2.COLOR_RGB2GRAY)

            # 使用固定阈值：组织通常比白色背景暗
            tissue_mask = gray < self.tissue_threshold

            # 计算组织比例
            tissue_ratio = np.sum(tissue_mask) / tissue_mask.size

            return tissue_ratio >= self.tissue_ratio_threshold

        except Exception as e:
            print(f"处理patch时出错: {e}")
            return False

    def filter_patches(self, patches, labels=None, features=None):
        """
        过滤patches，只保留组织区域

        参数:
            patches: patch数组, (N, H, W, 3)
            labels: 标签数组 (可选)
            features: 特征数组 (可选)

        返回:
            filtered_patches: 过滤后的patches
            filtered_labels: 过滤后的标签（如果有）
            filtered_features: 过滤后的特征（如果有）
            tissue_mask: 组织掩码（布尔数组）
        """
        if len(patches) == 0:
            return patches, labels, features, []

        print(f"开始过滤 {len(patches)} 个patches...")

        tissue_mask = []
        tissue_indices = []

        # 逐个检查patch
        for i in tqdm(range(len(patches)), desc="检查组织区域"):
            patch = patches[i]

            # 检查patch是否有效
            if patch is None or not isinstance(patch, np.ndarray):
                tissue_mask.append(False)
                continue

            try:
                # 检查数组形状和类型
                if patch.dtype != np.uint8:
                    # 尝试转换
                    patch = patch.astype(np.uint8)

                is_tissue = self.is_tissue_patch(patch)
                tissue_mask.append(is_tissue)

                if is_tissue:
                    tissue_indices.append(i)

            except Exception as e:
                print(f"处理第 {i} 个patch时出错: {e}")
                tissue_mask.append(False)

        tissue_mask = np.array(tissue_mask)

        print(f"\n过滤完成!")
        print(f"总patch数: {len(patches)}")
        print(f"组织patch数: {np.sum(tissue_mask)}")
        print(f"背景patch数: {len(patches) - np.sum(tissue_mask)}")
        print(f"保留比例: {np.sum(tissue_mask) / len(patches) * 100:.1f}%")

        # 提取组织patch
        filtered_patches = patches[tissue_mask]

        # 提取相应的标签和特征
        filtered_labels = None
        filtered_features = None

        if labels is not None and len(labels) == len(patches):
            filtered_labels = labels[tissue_mask]

        if features is not None and len(features) == len(patches):
            filtered_features = features[tissue_mask]

        return filtered_patches, filtered_labels, filtered_features, tissue_mask

    def visualize_filter_results(self, patches, tissue_mask, n_samples=10):
        """
        可视化过滤结果

        参数:
            patches: 原始patches
            tissue_mask: 组织掩码
            n_samples: 显示样本数
        """
        tissue_indices = np.where(tissue_mask)[0]
        background_indices = np.where(~tissue_mask)[0]

        n_samples = min(n_samples, len(tissue_indices), len(background_indices))

        if n_samples == 0:
            print("没有足够的样本进行可视化")
            return

        # 随机选择样本
        tissue_sample_idx = np.random.choice(tissue_indices, n_samples, replace=False)
        background_sample_idx = np.random.choice(background_indices, n_samples, replace=False)

        # 创建可视化
        fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 3, 6))

        # 显示组织patch
        for i, idx in enumerate(tissue_sample_idx):
            if axes.ndim == 2:
                ax = axes[0, i]
            else:
                ax = axes[0]

            ax.imshow(patches[idx])
            ax.set_title(f'组织\n索引: {idx}')
            ax.axis('off')

        # 显示背景patch
        for i, idx in enumerate(background_sample_idx):
            if axes.ndim == 2:
                ax = axes[1, i]
            else:
                ax = axes[1]

            ax.imshow(patches[idx])
            ax.set_title(f'背景\n索引: {idx}')
            ax.axis('off')

        plt.suptitle(f'组织检测结果 (阈值={self.tissue_threshold}, 比例={self.tissue_ratio_threshold})',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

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


def load_and_filter_npz_file(npz_path, output_path=None):
    """
    加载.npz文件并过滤组织区域

    参数:
        npz_path: 输入的.npz文件路径
        output_path: 输出的.npz文件路径

    返回:
        filtered_data: 过滤后的数据字典
    """
    print(f"加载文件: {npz_path}")

    try:
        # 加载数据
        data = np.load(npz_path, allow_pickle=True)
        # 提取patches
        patches = data['patches']

        print(f"\n原始patch数据:")
        print(f"  形状: {patches.shape}")
        print(f"  数据类型: {patches.dtype}")
        print(f"  值范围: [{patches.min()}, {patches.max()}]")

        tissue_mask = []
        tissue_indices = []

        # 逐个检查patch
        for i in tqdm(range(len(patches)), desc="检查组织区域"):
            patch = patches[i]
            is_tissue = detector.is_tissue_patch(patch)
            tissue_mask.append(is_tissue)

            if is_tissue:
                tissue_indices.append(i)

        tissue_mask = np.array(tissue_mask)

        print(f"\n过滤完成!")
        print(f"总patch数: {len(patches)}")
        print(f"组织patch数: {np.sum(tissue_mask)}")
        print(f"背景patch数: {len(patches) - np.sum(tissue_mask)}")
        print(f"保留比例: {np.sum(tissue_mask) / len(patches) * 100:.1f}%")

        # 提取组织patch
        filtered_patches = patches[tissue_mask]

        # 准备保存的数据
        filtered_data = {
            'patches': filtered_patches
        }

        # 保存到新的.npz文件
        if output_path is None:
            # 自动生成输出文件名
            base_name = os.path.basename(npz_path).replace('.npz', '')
            output_path = f"{base_name}_filtered.npz"

        print(f"\n保存过滤后的数据到: {output_path}")
        # 保存为压缩格式
        np.savez_compressed(output_path, **filtered_data)
        print(f"\n✓ 保存成功")
        return filtered_data

    except Exception as e:
        print(f"处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def analyze_patch_statistics(patches):
    """
    分析patch的统计信息

    参数:
        patches: patch数组
    """
    if len(patches) == 0:
        print("没有patch数据")
        return

    print("\nPatch统计信息:")
    print(f"总patch数: {len(patches)}")
    print(f"Patch形状: {patches[0].shape}")
    print(f"数据类型: {patches.dtype}")


def batch_process_npz_files(npz_dir, output_dir=None):
    """
    批量处理.npz文件

    参数:
        npz_dir: 包含.npz文件的目录
        output_dir: 输出目录
    """
    import glob

    if output_dir is None:
        output_dir = os.path.join(npz_dir, 'filtered')

    os.makedirs(output_dir, exist_ok=True)

    # 查找所有.npz文件
    npz_files = glob.glob(os.path.join(npz_dir, "*.npz"))

    print(f"找到 {len(npz_files)} 个.npz文件")

    results = []

    for npz_file in npz_files:
        print(f"\n{'=' * 60}")
        print(f"处理文件: {os.path.basename(npz_file)}")
        print(f"{'=' * 60}")

        # 生成输出路径
        base_name = os.path.basename(npz_file).replace('.npz', '')
        output_path = os.path.join(output_dir, f"{base_name}_filtered.npz")

        # 处理文件
        filtered_data = load_and_filter_npz_file(npz_file, output_path)

        if filtered_data is not None:
            results.append({
                'file': os.path.basename(npz_file),
                'original_patches': len(npz_file),  # 需要从原始文件获取
                'filtered_patches': len(filtered_data['patches']),
                'output_path': output_path
            })

    # 打印统计信息
    print(f"\n{'=' * 60}")
    print("批量处理完成!")
    print(f"{'=' * 60}")

    for result in results:
        print(f"{result['file']}: {result['filtered_patches']} patches")


# 主程序
