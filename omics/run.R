# Run a selected research script in a private workspace.
args <- commandArgs(trailingOnly = TRUE)
stages <- c("kirc_expression", "scrna", "infercnv", "differential", "cellchat",
            "fibroblasts", "spatial", "atac")
if (length(args) != 2L || !(args[1] %in% stages)) {
  stop("Usage: Rscript --vanilla omics/run.R <stage> <workspace>\nStages: ",
       paste(stages, collapse = ", "), call. = FALSE)
}
stage <- args[1]
script <- normalizePath(file.path("omics", paste0(stage, ".R")), mustWork = TRUE)
root <- normalizePath(args[2], mustWork = TRUE)
project_path <- function(...) file.path(root, ...)
results_dir <- function(path) {
  if (!dir.exists(path)) dir.create(path, recursive = TRUE, showWarnings = FALSE)
  setwd(path)
}
annotation <- "results/scrna/Combined_manu_anno_with_malignant_cell_based_on_mark_genes.rds"
required <- switch(stage,
  kirc_expression = c("inputs/bulk/expression.tsv", "inputs/bulk/gene_map.tsv"),
  scrna = paste0("inputs/scrna/Sample", LETTERS[1:4], ".rds"),
  infercnv = c("inputs/scrna/reviewed_annotations.rds", "inputs/scrna/hg38_gencode_v27.txt"),
  differential = annotation, cellchat = annotation,
  fibroblasts = "inputs/scrna/reviewed_cnv.rds",
  spatial = "inputs/spatial/merged_seurat.rds",
  atac = c(annotation, as.vector(outer(paste0("inputs/atac/T", 1:3),
            c("_filtered_peak_bc_matrix.h5", "_singlecell.csv", "_fragments.tsv.gz",
              "_fragments.tsv.gz.tbi"), paste0))))
missing_files <- required[!file.exists(project_path(required))]
if (length(missing_files)) stop("Missing workspace inputs:\n", paste(missing_files, collapse = "\n"), call. = FALSE)
results_dir(project_path("results", stage))
source(script, encoding = "UTF-8", chdir = FALSE)
