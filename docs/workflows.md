# Workflow guide

Run commands from the repository root. In shell examples, `../workspace` is a private directory alongside the repository. Replace filenames with the actual local inputs. Generated filenames can include slide identifiers. Keep inputs and outputs outside Git.

## Stromal fraction

For area measurements, provide `sample_id,tumor_area,stroma_area` as in [the example](../examples/areas.csv). IDs must be unique. For segmentation outputs, install NumPy and select the correct representation.

```bash
python tsr.py areas ../workspace/areas.csv
python tsr.py labels ../workspace/labels.npy --tumor 0 --stroma 1
python tsr.py scores ../workspace/scores.npy --tumor 0 --stroma 1
```

- `labels` accepts a two-dimensional integer array. `scores` accepts a numeric height × width × channels array and selects the largest score along the last axis.
- In the original five-channel example, tumor epithelium is channel 0 and stroma is channel 1. Supply the indices defined by your own model. If a compartment spans several labels, combine the reviewed areas before calling `areas`.
- Input pixels must represent equal tissue areas. Do not treat overlapping patches, unreviewed cluster counts or image background as measured tissue areas.
- Output goes to standard output. Group assignment and survival modeling are separate steps.

## Whole-slide pathology

Use a dedicated Python environment with a compatible PyTorch and torchvision pair. Install the OpenSlide native library and Python binding. Vahadane normalization requires `staintools` and its SPAMS backend. Check that `import openslide, spams, staintools, torch, torchvision` succeeds in that environment. The requirements file is a starting point. Resolve native dependencies for your operating system before running the full workflow. Pretrained ResNet50 initialization can require access to cached weights or a download.

The commands below illustrate a small run. Place de-identified lowercase `.svs` files directly in the slide folder. Supply your own approved stain reference. Each command expects a **new output directory**. Reruns require a new run directory.

```bash
python pathology/run.py sample ../workspace/slides ../workspace/01_sample --slides 3 --patches 100
python pathology/run.py filter ../workspace/01_sample/patches.npz ../workspace/02_filter
python pathology/run.py features ../workspace/02_filter/filtered.npz ../workspace/03_features --reference ../workspace/reference.png --batch-size 32
python pathology/run.py cluster ../workspace/03_features/patches_and_features.npz ../workspace/04_cluster
```

The patch count is the number of random attempts per slide before foreground filtering. The sampler uses level-zero 224 × 224 patches and writes `patch_info.csv` alongside the raw patch archive. This CSV describes the original sampling order. Filtering changes the row order or count available downstream. Do not use the raw CSV as a patient-level split manifest.

The feature archive pairs patch images and embeddings. The default clustering route uses PCA when the feature dimension exceeds 50, followed by t-SNE and K-means. Silhouette selection considers K from 2 to at most 15, subject to the sample count. Use `--clusters K` to specify a fixed count. Archive keys such as `features_umap` retain their historical names even when the embedding is t-SNE. The optional UMAP branch requires `umap-learn`.

Use the actual timestamped files produced by the previous stage in place of `TIMESTAMP`.

```bash
python pathology/run.py train ../workspace/04_cluster/complete_results_TIMESTAMP.npz ../workspace/05_train
python pathology/run.py infer ../workspace/slides/example.svs ../workspace/06_infer --checkpoint ../workspace/05_train/classifier_system_TIMESTAMP.pkl
```

Training produces a PyTorch checkpoint, a classifier pickle, plots and a JSON configuration. Inference reads the classifier pickle and returns a CSV of patch coordinates and cluster assignments. Only load trusted checkpoints and archives. Python pickle can execute code during loading.

**Review the label map before tissue quantification.** Cluster integers have no universal histological meaning. [annotation.py](../pathology/annotation.py) and [visualize.py](../pathology/visualize.py) contain inspection routines. The historical [batch.py](../pathology/batch.py) mapping assumes 15 classes, with tumor subtypes at 4 and 13 and stroma at 7, using zero-based indices. Matching the number of classes alone is insufficient. Use this step only after checking every index for the exact checkpoint. An unreviewed run should stop at cluster inference.

```bash
python pathology/run.py batch ../workspace/slides ../workspace/07_counts --checkpoint ../workspace/05_train/classifier_system_TIMESTAMP.pkl --confirm-map
```

The output `counts.csv` contains patch counts and percentages, not a validated pixel-level mask. Both the image arrays and some intermediate archives can be large. Start with a small run and check available RAM. Reducing the feature batch size reduces GPU memory demand but does not eliminate in-memory arrays.

## CT habitat masks

Install `requirements/ct.txt`. Supply one three-dimensional CT volume and an aligned region-of-interest mask in NIfTI format. Voxels with mask values above zero define the ROI.

```bash
python ct/habitats.py ../workspace/ct.nii.gz ../workspace/roi.nii.gz ../workspace/habitats/demo.nii.gz
python ct/split_masks.py ../workspace/habitats ../workspace/binary
```

The default `--clusters 4 --sigma 1.0` uses Gaussian smoothing, standardization of voxel indices and intensity, then K-means with random state 42. The method uses voxel indices for position. It does not resample the input. The labeled volume retains the CT geometry. Zero is background and positive integers denote habitats. Clustering is fitted independently for each case, so label numbers may not correspond across cases. The splitter writes a subfolder for each positive region. Use a directory containing only labeled masks.

## Transcriptomics and chromatin accessibility

Run `Rscript --vanilla omics/check.R` to parse the R scripts and list missing packages. It does not install software. Use compatible Seurat and Signac releases, including support for Seurat assay layers. Some workflows require Bioconductor annotation packages, CellChat, SpaGene or a JAGS installation for rjags. The check covers explicit library calls only.

Place inputs under `../workspace/inputs/`. The launcher checks filenames before starting the requested stage. Each run writes under `../workspace/results/` and may reuse fixed filenames. Use a separate workspace for each analysis.

| Stage | Required inputs relative to the workspace | Main output or condition |
| --- | --- | --- |
| `kirc_expression` | `inputs/bulk/expression.tsv` and `inputs/bulk/gene_map.tsv` | An identifier column named `Ensembl_ID` followed by numeric samples. The map requires `id` and `gene`. The script keeps the first row per symbol and genes above 1 in at least 10 samples. Output is `results/bulk/sample_by_gene.rds`. |
| `scrna` | `inputs/scrna/SampleA.rds` through `SampleD.rds` | Four Seurat objects. Review QC, resolution 0.5 and cluster annotations for the dataset. The saved marker-based Seurat object is used by the next three analyses. |
| `differential` | Marker-based object from `scrna` | The example design assigns A and B to High, C and D to Low. Verify the group mapping before running. |
| `cellchat` | Marker-based object from `scrna` | Interaction tables, plots and a CellChat object under `results/scrna/CellCommunication/`. |
| `atac` | Marker-based object from `scrna` plus `inputs/atac/` files below | Chromatin accessibility, transferred cell labels, gene activity and coverage plots. |
| `infercnv` | `inputs/scrna/reviewed_annotations.rds` and `inputs/scrna/hg38_gencode_v27.txt` | Requires reviewed `celltype` labels and RNA counts. Inspect reference populations before analysis. |
| `fibroblasts` | `inputs/scrna/reviewed_cnv.rds` | Requires a curated CNV and cell annotation object. Inspect the selected cell population and metadata fields before running. |
| `spatial` | `inputs/spatial/merged_seurat.rds` | Requires spot coordinates and `border_type` metadata containing `Tumor_Border` and `Stroma_Border`. Exports SpaGene results and expression plots. |

For each of `T1`, `T2` and `T3`, the ATAC script expects the suffixes `_filtered_peak_bc_matrix.h5`, `_singlecell.csv`, `_fragments.tsv.gz` and `_fragments.tsv.gz.tbi`. Check genome build, fragment paths and cell barcode alignment. The first metadata row is assumed to be the summary row for unassigned barcodes.

```bash
Rscript --vanilla omics/run.R kirc_expression ../workspace
Rscript --vanilla omics/run.R scrna ../workspace
Rscript --vanilla omics/run.R differential ../workspace
Rscript --vanilla omics/run.R cellchat ../workspace
Rscript --vanilla omics/run.R atac ../workspace
Rscript --vanilla omics/run.R infercnv ../workspace
Rscript --vanilla omics/run.R fibroblasts ../workspace
Rscript --vanilla omics/run.R spatial ../workspace
```

These are individual invocations. Some depend on annotations prepared outside the repository. Stop and review cluster identities, cell-type markers and sample groups before interpreting downstream comparisons.
