import os
import numpy as np
import SimpleITK as sitk
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def slic_supervoxel(
    image_path,
    mask_path=None,
    n_clusters=4,
    smooth_sigma=1.0,
    output_path=None,
):
    """
    3D 生境分析：KMeans 超体素分割

    Parameters
    ----------
    image_path : str
        输入 NIfTI 图像路径 (.nii / .nii.gz)
    mask_path : str or None
        ROI 掩码路径（NIfTI）
    n_clusters : int
        生境数量
    smooth_sigma : float
        高斯平滑 sigma
    output_path : str or None
        输出分割结果路径 (.nii.gz)

    Returns
    -------
    segmented_image : np.ndarray
        生境标签图
    """

    # =========================
    # 1️⃣ 读取图像
    # =========================
    image = sitk.ReadImage(image_path)

    if mask_path is not None:
        mask_img = sitk.ReadImage(mask_path)
        mask_array = sitk.GetArrayFromImage(mask_img) > 0
    else:
        mask_array = None

    # =========================
    # 2️⃣ 高斯平滑
    # =========================
    if mask_path is not None:
        if (image.GetDimension() != 3 or image.GetSize() != mask_img.GetSize()
                or not np.allclose(image.GetSpacing(), mask_img.GetSpacing())
                or not np.allclose(image.GetOrigin(), mask_img.GetOrigin())
                or not np.allclose(image.GetDirection(), mask_img.GetDirection())):
            raise ValueError("Image and ROI must occupy the same 3D grid.")
        if np.count_nonzero(mask_array) < n_clusters:
            raise ValueError("The ROI has fewer voxels than requested habitats.")
    smoothed_image = sitk.SmoothingRecursiveGaussian(
        image, sigma=smooth_sigma
    )

    image_array = sitk.GetArrayFromImage(smoothed_image).astype(np.float32)

    # =========================
    # 3️⃣ 构建特征矩阵
    #    (x, y, z, intensity)
    # =========================
    z, y, x = np.indices(image_array.shape)

    spatial_features = np.stack(
        [x.flatten(), y.flatten(), z.flatten()], axis=-1
    )

    intensity_feature = image_array.flatten()[:, np.newaxis]

    features = np.concatenate([spatial_features, intensity_feature], axis=-1)

    # =========================
    # 4️⃣ 只对 ROI 进行聚类
    # =========================
    if mask_array is not None:
        roi_mask_flat = mask_array.flatten()
        features_roi = features[roi_mask_flat]
    else:
        features_roi = features

    # =========================
    # 5️⃣ 特征标准化（非常重要）
    # =========================
    scaler = StandardScaler()
    features_roi = scaler.fit_transform(features_roi)

    # =========================
    # 6️⃣ KMeans 聚类
    # =========================
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init="auto"
    )

    kmeans.fit(features_roi)
    labels = kmeans.labels_

    # =========================
    # 7️⃣ 重建 3D 标签图
    # =========================
    segmented_image = np.zeros(image_array.shape, dtype=np.int32)

    if mask_array is not None:
        segmented_image[mask_array] = labels + 1
    else:
        segmented_image = labels.reshape(image_array.shape) + 1

    # =========================
    # 8️⃣ 保存 NIfTI
    # =========================
    if output_path is not None:
        segmented_itk = sitk.GetImageFromArray(segmented_image)
        segmented_itk.CopyInformation(image)
        sitk.WriteImage(segmented_itk, output_path)

        print(f"✅ Supervoxel segmentation saved to: {output_path}")

    return segmented_image

if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    parser = ArgumentParser(description="Cluster standardized x, y, z and smoothed CT intensity inside a supplied ROI.")
    parser.add_argument("image")
    parser.add_argument("roi")
    parser.add_argument("output", type=Path)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=1.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    slic_supervoxel(args.image, args.roi, args.clusters, args.sigma, str(args.output))
