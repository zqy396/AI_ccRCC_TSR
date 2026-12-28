# Stromal phenotyping in clear cell renal cell carcinoma

Research code accompanying **Unsupervised computational pathology and multi-omics identify a prognostic stromal phenotype in clear cell renal cell carcinoma**.

This repository contains selected analyses from the study. The pathology modules sample tissue patches, extract features, cluster them and train a classifier. The R scripts examine single-cell, spatial and chromatin data. The CT scripts partition a supplied tumor mask into imaging habitats.

[Workflow guide](docs/workflows.md) · [Reproducibility notes](docs/reproducibility.md) · [Synthetic example](examples/areas.csv)

## Quick start

From the repository root, run the area calculation on three synthetic examples. This command uses only the Python standard library.

```bash
python tsr.py areas examples/areas.csv
```

```text
sample_id,stromal_fraction_percent
demo_a,25.000000
demo_b,60.000000
demo_c,NA
```

The study defines TSR as the stromal fraction of the combined tumor epithelial and stromal area.

$$
\mathrm{TSR}\ (\%) = 100 \times \frac{A_{\mathrm{stroma}}}{A_{\mathrm{tumor\ epithelium}} + A_{\mathrm{stroma}}}
$$

Both areas must use the same units. Other tissue compartments are excluded. A sample with neither compartment receives `NA`. The tumor-to-stroma quotient is a separate measure and is not used by this utility.

## Analysis map

| Study component | Entry point | Scope |
| --- | --- | --- |
| Patch analysis and tissue classification, Fig. 2 | [pathology/run.py](pathology/run.py) | Sampling, foreground filtering, Vahadane normalization, ResNet50 features, dimensionality reduction, clustering and classifier training |
| Stromal fraction, Fig. 3 | [tsr.py](tsr.py) | Area measurements or explicitly mapped pixel labels and scores |
| Bulk expression, Fig. 4 | [omics/kirc_expression.R](omics/kirc_expression.R) | Gene ID mapping and expression filtering |
| Single-cell analyses, Figs. 5–8 | [omics/run.R](omics/run.R) | Seurat processing, annotation, differential analysis, inferCNV, CellChat and fibroblast analyses |
| Spatial and accessibility analyses, Figs. 6–7 | [spatial.R](omics/spatial.R) and [atac.R](omics/atac.R) | SpaGene on annotated border spots, RNA label transfer, gene activity and coverage |
| CT habitats, Fig. 9 | [ct/habitats.py](ct/habitats.py) and [ct/split_masks.py](ct/split_masks.py) | Four-region clustering within a supplied ROI and binary mask export |

The figure numbers indicate where each analysis contributes. The repository does not regenerate every figure or table. See the [scope and validation record](docs/reproducibility.md) before comparing outputs with the manuscript.

## Environments

Use an isolated environment for each workflow. Python 3.9 or later is needed for the release scripts. The pathology and CT environments have different dependencies. For R, run the package check from the repository root.

```bash
# CT environment
python -m pip install -r requirements/ct.txt

# Separate pathology environment, with OpenSlide and SPAMS available
python -m pip install -r requirements/pathology.txt

# R environment
Rscript --vanilla omics/check.R
```

The [workflow guide](docs/workflows.md) lists input layouts, stage commands, expected files, native libraries and annotation requirements. Some comments in the analysis scripts are in Chinese. All text files use UTF-8.

## Data and model access

The study uses TCGA-KIRC, spatial dataset GSE175540 and chromatin accessibility data from Zenodo record 7155336. The manuscript describes cohort selection and access to institutional data. Obtain the relevant inputs through their respective data providers and follow their terms.

No patient records, clinical slides, CT volumes, study-derived expression matrices, stain reference image or trained study checkpoints are distributed here. Use a private workspace outside the checkout. The only example observations in this repository are synthetic.

## Tests

```bash
python -m unittest discover -s tests -v
Rscript --vanilla tests/test_bulk.R
```

Optional Python tests report a skip when their dependencies are absent. The R example uses synthetic counts and base R. Neither test command requires patient data. These tests cover software behavior and cannot establish clinical performance.

## Citation

Please cite the accompanying study by its title above and identify the repository commit used in your analysis. This repository is intended for research use.
