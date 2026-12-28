import os
import numpy as np
import pandas as pd
import openslide
import torch
import torch.nn as nn
from torchvision import transforms, models
from tqdm import tqdm
import pickle
import cv2
from PIL import Image


class FastSlidePatchAnalyzer:
    """快速滑动窗口patch分析器"""

    def __init__(self, model_path, patch_size=224, stride=224, batch_size=32):
        """
        初始化分析器

        参数:
            model_path: 模型文件路径
            patch_size: patch大小
            stride: 滑动步长
            batch_size: 批处理大小
        """
        self.patch_size = patch_size
        self.stride = stride
        self.batch_size = batch_size

        # 加载模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.transform = self._load_model(model_path)

        # 类别名称
        self.class_names = [
            "Adipose", "Homogeneous_tissue", "Nucleated_cells", "other_3",
            "Tumor_subtype_1", "other_5", "other_6", "Stroma",
            "Lymphoid_immune", "other_9", "other_10", "other_11",
            "other_12", "Tumor_subtype_2", "Red_blood_cells"
        ]

        print(f"Model loaded on {self.device}")

    def _load_model(self, model_path):
        """加载模型"""
        print(f"Loading model from {model_path}...")
        with open(model_path, 'rb') as f:
            save_dict = pickle.load(f)

        num_classes = save_dict['num_classes']
        if num_classes != 15:
            raise ValueError('This historical label map requires a matching 15-class checkpoint.')

        # 初始化模型
        model = models.resnet50(pretrained=False)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)

        # 加载权重
        model.load_state_dict(save_dict['model_state_dict'])
        model = model.to(self.device)
        model.eval()

        # 图像预处理
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        return model, transform

    def analyze_slide_fast(self, slide_path):
        """快速分析单个切片"""
        slide_name = os.path.basename(slide_path)
        print(f"Processing: {slide_name}")

        try:
            print("提取patch中")
            # 1. 检测组织区域
            slide = openslide.OpenSlide(slide_path)
            dimensions = slide.dimensions

            # 低分辨率组织掩码
            low_res_level = len(slide.level_dimensions) - 1
            low_res_img = slide.read_region((0, 0), low_res_level,
                                            slide.level_dimensions[low_res_level])
            low_res_img = np.array(low_res_img.convert('RGB'))

            hsv = cv2.cvtColor(low_res_img, cv2.COLOR_RGB2HSV)
            tissue_mask = hsv[:, :, 2] < 240

            kernel = np.ones((3, 3), np.uint8)
            tissue_mask = cv2.morphologyEx(tissue_mask.astype(np.uint8),
                                           cv2.MORPH_CLOSE, kernel)
            tissue_mask = cv2.morphologyEx(tissue_mask.astype(np.uint8),
                                           cv2.MORPH_OPEN, kernel)

            scale_factor = dimensions[0] / slide.level_dimensions[low_res_level][0]

            # 2. 收集组织区域的patch
            patches = []
            patch_coords = []

            x_steps = (dimensions[0] - self.patch_size) // self.stride + 1
            y_steps = (dimensions[1] - self.patch_size) // self.stride + 1

            for i in range(x_steps):
                for j in range(y_steps):
                    x = i * self.stride
                    y = j * self.stride

                    # 检查是否为组织区域
                    low_res_x = min(int(x / scale_factor), tissue_mask.shape[1] - 1)
                    low_res_y = min(int(y / scale_factor), tissue_mask.shape[0] - 1)

                    if tissue_mask[low_res_y, low_res_x]:
                        try:
                            patch = slide.read_region((x, y), 0,
                                                      (self.patch_size, self.patch_size))
                            patch = patch.convert('RGB')
                            patch_array = np.array(patch)

                            if 20 < patch_array.mean() < 240:
                                patches.append(patch_array)
                                patch_coords.append((x, y))
                        except:
                            continue

            slide.close()
            print(f"  Patches: {len(patches)}")

            if not patches:
                print(f"  No tissue patches found")
                return None

            # 3. 批量预测
            print(f"  Predicting classes...")
            predictions = self._batch_predict(patches)
            print(f"  Predictions done")

            if len(predictions) == 0:
                print(f"  Prediction failed")
                return None

            # 4. 统计结果
            total_patches = len(predictions)

            # 创建结果行
            result_row = {'Slide_Name': slide_name, 'Total_Patches': total_patches}

            # 统计每个类别
            for class_id, class_name in enumerate(self.class_names):
                count = np.sum(predictions == class_id)
                percentage = count / total_patches * 100 if total_patches > 0 else 0

                result_row[f"{class_name}_Patches"] = int(count)
                result_row[f"{class_name}_Percentage"] = float(percentage)

            print(f"  Patches: {total_patches}")
            return result_row

        except Exception as e:
            print(f"  Error: {str(e)}")
            return None

    def _batch_predict(self, patches):
        """批量预测"""
        all_predictions = []

        for i in range(0, len(patches), self.batch_size):
            batch_patches = patches[i:i + self.batch_size]
            batch_tensors = []

            for patch in batch_patches:
                patch_pil = Image.fromarray(patch.astype('uint8'))
                patch_tensor = self.transform(patch_pil)
                batch_tensors.append(patch_tensor)

            batch_tensor = torch.stack(batch_tensors).to(self.device)

            with torch.no_grad():
                outputs = self.model(batch_tensor)
                _, predictions = outputs.max(1)
                all_predictions.extend(predictions.cpu().numpy())

                del batch_tensor, outputs, predictions
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return np.array(all_predictions)

    def batch_analyze_directory(self, slides_dir, output_csv):
        """批量分析目录中的所有切片"""
        # 查找SVS文件
        svs_files = []
        for root, dirs, files in os.walk(slides_dir):
            for file in files:
                if file.lower().endswith('.svs'):
                    svs_files.append(os.path.join(root, file))

        print(f"Found {len(svs_files)} SVS files")

        if not svs_files:
            return None

        # 分析每个切片
        results = []

        num = 0
        for svs_path in tqdm(svs_files, desc="Analyzing slides"):


            num += 1
            print(f"\nProcessing({num}/{len(svs_files)}): {svs_path}")
            result = self.analyze_slide_fast(svs_path)
            if result:
                results.append(result)

        if not results:
            print("No valid results")
            return None

        # 创建DataFrame
        df = pd.DataFrame(results)

        # 排序列顺序
        columns = ['Slide_Name', 'Total_Patches']
        for class_name in self.class_names:
            columns.extend([f"{class_name}_Patches", f"{class_name}_Percentage"])

        # 确保所有列都存在
        for col in columns:
            if col not in df.columns:
                df[col] = 0

        df = df[columns]

        # 保存到CSV
        df.to_csv(output_csv, index=False)
        print(f"\nResults saved to: {output_csv}")

        # 打印简单汇总
        self._print_simple_summary(df)

        return df

    def _print_simple_summary(self, df):
        """打印简单汇总"""
        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        print(f"Total slides: {len(df)}")
        print(f"Average patches per slide: {df['Total_Patches'].mean():.0f}")

        # 主要组织类别的平均比例
        main_classes = ["Adipose", "Nucleated_cells", "Tumor_subtype_1",
                        "Stroma", "Lymphoid_immune", "Tumor_subtype_2", "Red_blood_cells"]

        print("\nAverage composition:")
        for class_name in main_classes:
            perc_col = f"{class_name}_Percentage"
            if perc_col in df.columns:
                avg = df[perc_col].mean()
                print(f"  {class_name}: {avg:.1f}%")
