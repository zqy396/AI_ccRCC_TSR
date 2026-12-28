"""Random level-zero patch extraction from SVS slides."""
import glob
import os

import numpy as np
import openslide
import pandas as pd
from tqdm import tqdm


class SlideSampler:
    def __init__(self, svs_dir, output_dir):
        self.svs_dir = svs_dir
        self.output_dir = output_dir
        self.slide_info = []

    def load_svs_files(self, max_files=10, pattern='*.svs'):
        """加载SVS文件"""
        svs_files = sorted(glob.glob(os.path.join(self.svs_dir, pattern)))
        svs_files = svs_files[:max_files]

        print(f"Found {len(svs_files)} SVS files")
        for i, svs_file in enumerate(svs_files):
            print(f"  {i + 1}. {os.path.basename(svs_file)}")

        return svs_files

    def extract_patches_from_slide(self, svs_path, n_patches=100, patch_size=224, level=0):
        """从单张切片提取patch"""
        try:
            slide = openslide.OpenSlide(svs_path)
            dimensions = slide.dimensions

            patches = []
            coordinates = []

            for _ in range(n_patches):
                # 随机选择位置
                x = np.random.randint(0, dimensions[0] - patch_size)
                y = np.random.randint(0, dimensions[1] - patch_size)

                # 读取patch
                patch = slide.read_region((x, y), level, (patch_size, patch_size))
                patch = patch.convert('RGB')

                patches.append(patch)
                coordinates.append((x, y))

            slide.close()
            return patches, coordinates

        except Exception as e:
            print(f"Error processing {svs_path}: {str(e)}")
            return [], []

    def process_all_slides(self, n_patches_per_slide=100, max_slides=10):
        """处理所有切片"""
        print("=" * 60)
        print("Processing SVS slides...")
        print("=" * 60)

        svs_files = self.load_svs_files(max_files=max_slides)

        all_patches = []
        slide_indices = []

        for slide_idx, svs_file in enumerate(tqdm(svs_files, desc="Processing slides")):
            slide_name = os.path.basename(svs_file)
            print(f"\nProcessing slide {slide_idx + 1}/{len(svs_files)}: {slide_name}")

            patches, coordinates = self.extract_patches_from_slide(
                svs_file, n_patches=n_patches_per_slide
            )

            if len(patches) > 0:
                all_patches.extend(patches)
                slide_indices.extend([len(self.slide_info)] * len(patches))

                self.slide_info.append({
                    'slide_name': slide_name,
                    'slide_path': svs_file,
                    'n_patches': len(patches),
                    'patches_indices': list(range(len(all_patches) - len(patches), len(all_patches)))
                })

        self.all_patches = all_patches
        print(f"\nTotal patches extracted: {len(self.all_patches)}")

        # 保存patch信息
        self._save_patch_info(slide_indices)

        return all_patches

    def _save_patch_info(self, slide_indices):
        """保存patch信息"""
        info_df = pd.DataFrame({
            'patch_idx': range(len(self.all_patches)),
            'slide_idx': slide_indices,
            'slide_name': [self.slide_info[idx]['slide_name'] for idx in slide_indices]
        })
        info_df.to_csv(os.path.join(self.output_dir, 'patch_info.csv'), index=False)
