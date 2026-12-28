# Reproducibility notes

## What this release contains

This is a curated collection of research scripts and command-line entry points. The original analysis was performed in several separate workspaces. The scripts retain study-specific settings, cell-type names and manual decisions. The launchers and synthetic tests were added for this release.

| Component | What can be checked | What requires further material |
| --- | --- | --- |
| Stromal fraction | Direct calculation from areas, labels or channel-last scores | Original slide predictions, reviewed class mapping and analysis cohort |
| Pathology | Sampling, filtering, feature extraction, clustering and classifier code | Approved stain reference, slide images, fitted weights, training manifest and reviewed labels |
| Bulk and single-cell analyses | Expression preprocessing and selected downstream analyses | Expression matrices, curated Seurat objects and annotation files |
| Spatial and ATAC analyses | SpaGene analysis of previously labeled spots, ATAC processing, label transfer and gene activity | Spot-level boundary annotations, compatible reference data and original barcode mappings |
| CT | K-means habitat generation from a CT volume and ROI, and per-region mask export | Acquisition data, input segmentations and downstream radiomics model artifacts |

The release does not include a complete survival and Cox regression workflow, an nnU-Net training pipeline, a full PyRadiomics/LASSO/XGBoost/SHAP pipeline, or code to recreate every experimental panel. No clinical performance claims can be inferred from the bundled examples.

## Interpretation and provenance

- **TSR definition.** The original pixel summary scripts calculated both a stromal percentage and a tumor-to-stroma quotient. The release utility reports the stromal percentage defined in the study. The illustrative score-channel mapping is separate from the patch classifier.
- **Sampling.** Development scripts used different patch counts. The release makes the count explicit, sorts input filenames and records a seed. The manuscript describes 2,000 patches per slide. The example with 100 patches demonstrates the interface. Exact study sampling requires the original selection manifest.
- **Training and inference.** The included training script uses an 80/20 stratified split of patches and a fixed split seed of 42. This procedure does not enforce patient-level separation. Training labels are cluster assignments. Mapping clusters to tissue categories is a separate, reviewed step. Do not interpret the patch validation score as independent patient-level validation.
- **Single-cell analyses.** Four generic sample names preserve the two-group layout without publishing a patient lookup table. The scripts contain dataset-specific annotation rules. Treat the sample as the biological replicate and review the design before drawing group-level conclusions.
- **Chromatin analysis.** The ATAC module ends with gene activity and coverage. Exploratory motif code with unresolved input and target assignments is excluded. The module cannot reproduce the motif analysis.
- **CT habitats.** The clinical ROI must already exist. The released method uses K-means over standardized position and intensity. The number of clusters and the identities of individual regions are distinct issues when comparing cases.
- **Distribution.** Machine-specific paths, separate disease projects, session histories, local images, external package source code and duplicate development copies were omitted. The scripts do not download private data or install R packages automatically.

## Checking a run

Use the same working directory and record the following for each analysis.

1. Record the commit identifier, software versions, OS, GPU and random seeds.
2. Record input versions and the unit of analysis. Keep slide-to-patient links and annotation keys private.
3. Inspect foreground rejection rates, patch counts, cluster assignments and the correspondence between features and labels. Retain the reviewed map together with its exact checkpoint.
4. Check ATAC barcode alignment, sample groups and spatial coordinate alignment. Verify CT geometry and region counts.
5. Archive pipeline parameters and logs in a private run directory. Training files can contain file paths and metadata.

The original project did not contain a complete version lock. The files under `requirements/` describe dependencies for this release. The light tests use synthetic data. The tested Python environment used Python 3.9.12, NumPy 2.0.2, scikit-learn 1.5.2, SimpleITK 2.4.1 and NiBabel 5.2.1. These versions describe the tests only. The Vahadane stack has separate compatibility requirements. R syntax checks and the synthetic bulk example used R 4.4.1.

The release tests cover area and pixel arithmetic, input validation, foreground filtering, clustering on synthetic feature vectors, CT mask geometry and the bulk preprocessing example. Training on patient slides, feature extraction with a study stain reference, inference with study weights, and the patient-derived R workflows have not been validated end to end in this release.
