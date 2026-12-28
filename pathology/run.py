"""Run one stage at a time from the repository root. See docs/workflows.md."""
import argparse
import os
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sample", "filter", "features", "cluster", "train", "infer", "batch"])
    parser.add_argument("input", type=Path, help="Slide directory, single slide or NPZ archive")
    parser.add_argument("output", type=Path, help="New stage directory")
    parser.add_argument("--patches", type=int, help="Number of attempted patches per slide")
    parser.add_argument("--slides", type=int, default=300)
    parser.add_argument("--reference", type=Path, help="Local RGB stain reference")
    parser.add_argument("--batch-size", type=int, default=32, help="Feature extraction or batch inference")
    parser.add_argument("--clusters", type=int, help="Fixed K, otherwise use silhouette selection")
    parser.add_argument("--checkpoint", type=Path, help="Trusted classifier_system_*.pkl")
    parser.add_argument("--confirm-map", action="store_true", help="Confirm the batch label map for this exact checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stage = args.stage
    src, out = args.input.resolve(), args.output.resolve()
    if not (src.is_dir() if stage in ("sample", "batch") else src.is_file()):
        parser.error("Input is missing or has the wrong type.")
    if stage == "sample" and (not args.patches or args.patches < 1 or args.slides < 1):
        parser.error("Specify positive --patches and --slides.")
    if stage == "features" and (not args.reference or not args.reference.is_file()):
        parser.error("Supply --reference pointing to a local stain reference.")
    if stage in ("batch", "infer") and (not args.checkpoint or not args.checkpoint.is_file()):
        parser.error("Supply --checkpoint from a trusted training run.")
    if stage == "batch" and not args.confirm_map:
        parser.error("Review the class map in batch.py before setting --confirm-map.")
    if args.batch_size < 1 or (args.clusters is not None and args.clusters < 2):
        parser.error("Invalid batch size or cluster count.")
    if out.exists():
        parser.error("Choose a new output directory to avoid overwriting results.")
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else None
    reference = str(args.reference.resolve()) if args.reference else None
    os.environ.setdefault("MPLBACKEND", "Agg")
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    if stage in ("features", "train", "infer", "batch"):
        import torch
        torch.manual_seed(args.seed)
    out.mkdir(parents=True)
    os.chdir(out)
    if stage == "sample":
        from sampling import SlideSampler
        slides = SlideSampler(str(src), str(out))
        patches = slides.process_all_slides(args.patches, args.slides)
        if not patches:
            raise RuntimeError("No patches read from *.svs slides.")
        np.savez_compressed("patches.npz", patches=np.stack([np.asarray(p) for p in patches]))
    elif stage == "filter":
        from foreground import load_and_filter_npz_file
        load_and_filter_npz_file(str(src), "filtered.npz")
        with np.load("filtered.npz", allow_pickle=False) as data:
            if not len(data["patches"]):
                raise ValueError("No tissue patches passed the filter.")
    elif stage == "features":
        import features
        features.fit_reference(reference)
        features.incremental_feature_extraction(str(src), str(out), batch_size=args.batch_size)
        if not Path("patches_and_features.npz").is_file():
            raise RuntimeError("No feature archive produced.")
    elif stage == "cluster":
        import cluster
        with np.load(src, allow_pickle=False) as data:
            if "patches" not in data or len(data["patches"]) != len(data["features"]):
                raise ValueError("Need aligned patches and features.")
        cluster.complete_unsupervised_pipeline(str(src), args.clusters, str(out))
    elif stage == "train":
        import train
        with np.load(src, allow_pickle=False) as data:
            if len(data["patches"]) != len(data["labels"]):
                raise ValueError("Unaligned patches and labels.")
        train.train_classifier_from_complete_data(str(src), str(out))
    elif stage == "infer":
        import infer
        if infer.infer_slide(str(src), checkpoint, output_dir=str(out)) is None:
            raise RuntimeError("No slide predictions.")
    else:
        from batch import FastSlidePatchAnalyzer
        model = FastSlidePatchAnalyzer(checkpoint, patch_size=224, stride=224, batch_size=args.batch_size)
        if model.batch_analyze_directory(str(src), "counts.csv") is None:
            raise RuntimeError("No batch predictions.")


if __name__ == "__main__":
    main()
