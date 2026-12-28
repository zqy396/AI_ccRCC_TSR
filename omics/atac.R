# Run through Rscript --vanilla omics/run.R atac <workspace> from the repository root.
library(Signac)
library(Seurat)
library(SeuratWrappers)
library(GenomeInfoDb)
library(EnsDb.Hsapiens.v86) #---GRCh38 (hg38)
library(ggplot2)
library(patchwork)
set.seed(101)
library(future)
library(GenomicRanges)
library(ggpubr)
library(harmony)


setwd(project_path("inputs/atac"))

CreateATACObject <- function(sample){

  # 1. peak matrix
  counts <- Read10X_h5(paste0(sample, "_filtered_peak_bc_matrix.h5"))

  # 2. metadata
  meta <- read.csv(paste0(sample, "_singlecell.csv"), row.names = 1)
  meta <- meta[-1, ]  # 去掉 NO_BARCODE

  # 3. fragments
  fragments <- CreateFragmentObject(
    path = paste0(sample, "_fragments.tsv.gz"),
    cells = colnames(counts)
  )

  # 4. Chromatin assay（关键写法🔥）
  assay <- CreateChromatinAssay(
    counts = counts,
    sep = c(":", "-"),
    fragments = fragments
  )

  # 5. Seurat object
  obj <- CreateSeuratObject(
    counts = assay,
    assay = "ATAC",
    meta.data = meta
  )

  obj$dataset <- sample

  return(obj)
}


T1 <- CreateATACObject("T1")
T2 <- CreateATACObject("T2")
T3 <- CreateATACObject("T3")

combined <- merge(
  x = T1,
  y = list(T2, T3),
  add.cell.ids = c("T1", "T2", "T3")
)

# 给 ATAC 对象加基因注释
library(EnsDb.Hsapiens.v86)
library(GenomeInfoDb)

annotations <- GetGRangesFromEnsDb(EnsDb.Hsapiens.v86)
seqlevelsStyle(annotations) <- "UCSC"
genome(annotations) <- "hg38"

Annotation(combined) <- annotations


# QC
combined <- NucleosomeSignal(combined)
combined <- TSSEnrichment(combined)

combined$pct_reads_in_peaks <-
  combined$peak_region_fragments / combined$passed_filters * 100

results_dir(project_path("results/atac"))
# 可视化QC
p <- VlnPlot(
  combined,
  features = c("peak_region_fragments", "pct_reads_in_peaks", "TSS.enrichment", "nucleosome_signal"),
  pt.size = 0.1,
  ncol = 4
)
ggsave("QC.pdf", plot = p, width = 10, height = 10)


# 过滤细胞
combined <- subset(
  combined,
  subset =
    peak_region_fragments > 1000 &
    peak_region_fragments < 20000 &
    pct_reads_in_peaks > 15 &
    # blacklist_ratio < 0.05 &
    nucleosome_signal < 4 &
    TSS.enrichment > 3
)


# ----------------------------------------------------------------
# 降维 + 去批次 + clustering + gene activity
# ----------------------------------------------------------------
# TF-IDF + Feature selection
DefaultAssay(combined) <- "ATAC"
combined <- RunTFIDF(combined)
combined <- FindTopFeatures(
  combined,
  min.cutoff = 'q0'   # 或 q1 / q75（建议 q0 或 q1）
)


# LSI降维
combined <- RunSVD(combined)

# 可视化
combined <- RunUMAP(combined, reduction = "lsi", dims = 2:30)
# combined <- RunTSNE(combined, reduction = "lsi", dims = 2:30)

pdf("UMAP_before_harmony.pdf")
DimPlot(combined, group.by = "dataset", pt.size = 0.1)
DimPlot(combined, group.by = "dataset", reduction = "umap", pt.size = 0.1)
dev.off()

# 检查depth bias（非常重要）
DepthCor(combined)

# Harmony 去批次
scATAC.merge.pro <- RunHarmony(
  object = combined,
  group.by.vars = "dataset",   # 样本来源
  reduction.use = "lsi",        # 改为 reduction.use
  dims.use = 2:30,                # 通常第一维包含深度信息，可以去掉
  assay.use = "ATAC",         # 明确指定为 RNA
  project.dim = FALSE
)

# 3️⃣ UMAP 降维
scATAC.merge.pro <- RunUMAP(
  scATAC.merge.pro,
  reduction = "harmony",
  dims = 2:20
)

p1 <- DimPlot(scATAC.merge.pro, group.by = "dataset", pt.size = 0.1, reduction = "umap") + ggtitle("UMAP by dataset")
ggsave("Harmony.UMAP_TSNE.by.dataset.pdf", plot = p1, width = 10, height = 10)

 # 计算基因活动矩阵
gene.activities <- GeneActivity(scATAC.merge.pro)  # 默认使用当前 ATAC assay

# 2️ 创建新的 Assay 并加入 Seurat 对象
scATAC.merge.pro[['ACTIVITY']] <- CreateAssayObject(counts = gene.activities)

# 3️ 对 gene activity assay 进行标准化
# 使用 LogNormalize 方法，scale.factor 为所有细胞的中位数
scATAC.merge.pro <- NormalizeData(
  object = scATAC.merge.pro,
  assay = 'ACTIVITY',
  normalization.method = 'LogNormalize',
  scale.factor = median(scATAC.merge.pro$nCount_ACTIVITY)
)

saveRDS(scATAC.merge.pro, file = "scATAC.merge.rds")

# 查看 harmony embedding 的维度
dim(Embeddings(scATAC.merge.pro, "harmony"))

scATAC.merge.pro <- FindNeighbors(
  scATAC.merge.pro,
  reduction = "harmony",  # 使用 Harmony 校正后的 embedding
  dims = 2:20             # 第一维通常包含深度信息，可以去掉
)
scATAC.merge.pro <- FindClusters(scATAC.merge.pro, resolution = 0.3)

# UMAP / tSNE 可视化
scATAC.merge.pro <- RunUMAP(scATAC.merge.pro, reduction = "harmony", dims = 2:20)
scATAC.merge.pro <- RunTSNE(scATAC.merge.pro, reduction = "harmony", dims = 2:20)

# 保存图和对象

pdf("UMAP_by_cluster.pdf")
DimPlot(scATAC.merge.pro, reduction = "umap", label = TRUE, pt.size = 0.1) + ggtitle("UMAP by cluster")
dev.off()

cell_markers <- list(
  "T_Cells" = c("CD3D", "CD3E", "CD2", "IL7R"),
  "B_Cells" = c("CD79A", "CD79B", "MS4A1", "CD19"),
  "Myeloid" = c("CD68", "CD14", "CSF1R", "C1QA", "LYZ"),
  "Fibroblasts" = c("ACTA2", "EMILIN1", "COL1A1", "COL1A2"),
  "Endothelial" = c("PECAM1", "VWF", "CD34", "KDR", "ENG"),
  "Mast cells" = c("CPA3", "KIT", "TPSAB1", "TPSB2", "MS4A2"),
  "Neoplastic epi" = c("CA9", "NDUFA4L2", "SLC17A3", "LRP2",  "CUBN", "PAX8"),
  "Non neoplastic epi" = c("EPCAM", "KRT8", "KRT18", "KRT19")
)

dev.new()
FeaturePlot(scATAC.merge.pro, features = "KRT18", reduction = "umap")


##########################
# 5️⃣ scRNA 与 scATAC 整合
##########################
scRNA.merge <- readRDS(project_path("results/scrna/Combined_manu_anno_with_malignant_cell_based_on_mark_genes.rds"))

plan("multisession", workers = 8)

# 生成整合锚点
transfer.anchors <- FindTransferAnchors(
  reference = scRNA.merge,
  query = scATAC.merge.pro,
  features = VariableFeatures(scRNA.merge),
  reference.assay = "RNA",
  query.assay = "ACTIVITY",
  reduction = "cca"
)

# 转移标签
predicted.labels <- TransferData(
  anchorset = transfer.anchors,
  refdata = scRNA.merge$celltype,    # scRNA 注释列，需要先标注
  weight.reduction = scATAC.merge.pro[["harmony"]],
  dims = 2:20                         # 使用 Harmony embedding 的第2到30维
)

# 把预测的 celltype 添加回 scATAC 对象
scATAC.merge.pro <- AddMetaData(scATAC.merge.pro, metadata = predicted.labels)

# 筛选高置信度细胞
scATAC.high <- subset(scATAC.merge.pro, subset = prediction.score.max >= 0.5)

# 使用高置信度细胞
p1 <- DimPlot(scATAC.high, group.by = "predicted.id", reduction = "umap", label = TRUE, repel = TRUE) +
  ggtitle("Predicted cell types (ATAC)")
ggsave("Harmony.UMAP_Predicted cell types (ATAC).pdf", plot = p1, width = 10, height = 10)


p2 <- DimPlot(scATAC.high, group.by = "seurat_clusters", reduction = "umap", label = TRUE, repel = TRUE) +
  ggtitle("ATAC clusters")
print(p1 + p2)

saveRDS(scATAC.high, file = "scATAC.highConfidence.integrated.with_scRNA_RHWU.rds")


##########################
# scATAC 基因活性分析
##########################

# 查看 SPP1/CD44 的基因活性在不同细胞类型中的分布
#  确保使用 ACTIVITY assay
DefaultAssay(scATAC.high) <- "ACTIVITY"  #//其实ACTIVITY是RNA对吧

# FeaturePlot: UMAP 可视化基因活性
p_spp1 <- FeaturePlot(scATAC.high, features = "SPP1", reduction = "umap") + ggtitle("SPP1 gene activity")
p_cd44 <- FeaturePlot(scATAC.high, features = "CD44", reduction = "umap") + ggtitle("CD44 gene activity")
p_spp1 + p_cd44  # patchwork 拼图

ggsave("SPP1 gene activity.pdf", plot = p_spp1, width = 10, height = 10)
ggsave("CD44 gene activity.pdf", plot = p_cd44, width = 10, height = 10)

# 基因活性在细胞类型中的差异
# 按照预测的 cell type 计算平均基因活性
avg_activity <- AverageExpression(scATAC.high, assays = "ACTIVITY", features = c("SPP1", "CD44"), group.by = "predicted.id")
avg_activity <- avg_activity$ACTIVITY

# 查看表格
print(avg_activity)

# 也可以做热图
library(pheatmap)
p <- pheatmap(avg_activity, cluster_rows = FALSE, cluster_cols = FALSE, scale = "row",
         main = "Average gene activity per cell type")
ggsave("SPP1_CD44_heatmap.pdf", plot = p, width = 6, height = 6)


# 开放染色质峰分析
# 查看 SPP1/CD44 上游调控区域的可及性
DefaultAssay(scATAC.high) <- "ATAC"

p <- CoveragePlot(
  object = scATAC.high,
  region = "SPP1",
  extend.upstream = 2000,
  extend.downstream = 2000,
  assay = "ATAC"
)
ggsave("SPP1_coverage_plot.pdf", plot = p, width = 10, height = 5)

p <- CoveragePlot(
  object = scATAC.high,
  region = "CD44",
  extend.upstream = 2000,
  extend.downstream = 2000,
  assay = "ATAC"
)
ggsave("CD44_coverage_plot.pdf", plot = p, width = 10, height = 5)


p <- CoveragePlot(
  object = scATAC.high,
  region = "SPP1",
  extend.upstream = 2000,
  extend.downstream = 2000,
  assay = "ATAC",
  group.by = "predicted.id",
  gene_expression = FALSE
)

# 保存为 PDF（矢量格式，适合论文发表）
ggsave("SPP1_coverage_by_celltype.pdf",
       plot = p,
       width = 10,
       height = 5)

p <- CoveragePlot(
  object = scATAC.high,
  region = "CD44",
  extend.upstream = 2000,
  extend.downstream = 2000,
  assay = "ATAC",
  group.by = "predicted.id",
  gene_expression = FALSE
)

# 保存为 PDF（矢量格式，适合论文发表）
ggsave("CD44_coverage_by_celltype.pdf",
       plot = p,
       width = 10,
       height = 5)
