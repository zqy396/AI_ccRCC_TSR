import nibabel as nib
import numpy as np
import os
from glob import glob


def batch_split_masks(input_dir, output_dir):
    """批量处理多个mask文件"""

    os.makedirs(output_dir, exist_ok=True)

    for mask_file in glob(os.path.join(input_dir, "*.nii*")):
        print(f"\n处理: {os.path.basename(mask_file)}")

        img = nib.load(mask_file)
        data = img.get_fdata()

        base_name = os.path.splitext(os.path.splitext(os.path.basename(mask_file))[0])[0]
        mask_values = np.unique(data[data > 0])
        for val in mask_values:
            mask_dir = os.path.join(output_dir, f"Region_{int(val)}_mask")
            os.makedirs(mask_dir, exist_ok=True)

        for val in mask_values:
            mask_dir = os.path.join(output_dir, f"Region_{int(val)}_mask")
            mask_data = (data == val).astype(np.uint8)
            mask_img = nib.Nifti1Image(mask_data, img.affine, img.header.copy())
            mask_img.set_data_dtype(np.uint8)
            out_file = os.path.join(mask_dir, f"{base_name}_mask_{int(val)}.nii.gz")
            nib.save(mask_img, out_file)

            print(f"  ✓ mask {int(val)}: {np.sum(mask_data)} voxels")


# 使用

if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Split labeled NIfTI volumes into binary habitat masks.")
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    if not glob(os.path.join(args.input_dir, "*.nii*")):
        parser.error("No NIfTI label maps found.")
    batch_split_masks(args.input_dir, args.output_dir)
