library(Seurat)
library(dplyr)
library(ggplot2)
library(patchwork)
library(harmony)
library(clustree)

results_dir(project_path("results/scrna"))

#========================== 1. 读取RDS数据 ==========================

# 设置RDS文件路径
rds_dir <- project_path("inputs/scrna")

# 读取三个样本的RDS对象
SampleA <- readRDS(file.path(rds_dir, "SampleA.rds"))  # 假设文件名，请根据实际修改
SampleC <- readRDS(file.path(rds_dir, "SampleC.rds"))
SampleD <- readRDS(file.path(rds_dir, "SampleD.rds"))
SampleB <- readRDS(file.path(rds_dir, "SampleB.rds"))


# 添加样本标签
SampleA$sample <- "SampleA"
SampleA$orig.ident <- "SampleA"
SampleC$sample <- "SampleC"
SampleC$orig.ident <- "SampleC"
SampleD$sample <- "SampleD"
SampleD$orig.ident <- "SampleD"
SampleB$sample <- "SampleB"
SampleB$orig.ident <- "SampleB"

# 查看每个样本的基本信息
cat("SampleA样本:", ncol(SampleA), "个细胞\n")
cat("SampleC样本:", ncol(SampleC), "个细胞\n")
cat("SampleD样本:", ncol(SampleD), "个细胞\n")
cat("SampleB样本:", ncol(SampleB), "个细胞\n")


#========================== 2. 合并三个样本 ==========================

# 合并
combined <- merge(SampleA, y = c(SampleC, SampleD, SampleB),
                  add.cell.ids = c("SampleA", "SampleC", "SampleD", "SampleB"))

cat("\n合并后总细胞数:", ncol(combined), "\n")
cat("各样本细胞分布:\n")
print(table(combined$sample))

#========================== 3. 质控检查 ==========================

# 如果RDS中没有percent.mt，需要重新计算
if(!"percent.mt" %in% colnames(combined@meta.data)) {
  combined[["percent.mt"]] <- PercentageFeatureSet(combined, pattern = "^MT-")  # 人用MT-，小鼠用mt-
}

# 可视化质控指标
qc_plot <- VlnPlot(combined,
                   features = c("nFeature_RNA", "nCount_RNA", "percent.mt"),
                   ncol = 3,
                   group.by = "sample",
                   pt.size = 0.1) +
  plot_annotation(title = "质控指标分布")

ggsave("01_QC_Violin.pdf", qc_plot, width = 10, height = 10)

# 如果需要重新过滤（根据实际情况决定是否执行）
combined <- subset(combined,
                   subset = nFeature_RNA > 200 &
                            nFeature_RNA < 5000 &
                            percent.mt < 20)

#========================== 4. 重新标准化和降维 ==========================

# 归一化（如果RDS中已有，可以跳过）
combined <- NormalizeData(combined)

# 找高变基因
combined <- FindVariableFeatures(combined,
                                 selection.method = "vst",
                                 nfeatures = 3000)

# 缩放数据
combined <- ScaleData(combined,
                      vars.to.regress = c("nCount_RNA", "percent.mt"))

# PCA
combined <- RunPCA(combined,
                   features = VariableFeatures(combined))

# PCA可视化
pca_plot <- DimPlot(combined, reduction = "pca", group.by = "sample")
ggsave("02_PCA_before_harmony.pdf", pca_plot, width = 8, height = 6)

# 肘部图
elbow_plot <- ElbowPlot(combined, ndims = 50)
ggsave("03_Elbow_plot.pdf", elbow_plot, width = 8, height = 6)

#========================== 5. Harmony批次校正 ==========================

# Harmony校正
combined <- RunHarmony(combined,
                       group.by.vars = "sample",
                       reduction = "pca",
                       reduction.save = "harmony")

# UMAP和聚类
combined <- RunUMAP(combined,
                    reduction = "harmony",
                    dims = 1:30,
                    reduction.name = "umap_harmony")

combined <- FindNeighbors(combined, reduction = "harmony", dims = 1:30)

# 尝试不同分辨率
for(res in c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)) {
  combined <- FindClusters(combined, resolution = res)
}


# 方法1：使用clustree树状图（推荐）
p_tree <- clustree(combined, prefix = "RNA_snn_res.") +
  ggtitle("不同分辨率聚类关系树")
ggsave("clustree_resolution.pdf", p_tree, width = 12, height = 10)

combined <- FindClusters(combined, resolution = 0.5)

# 可视化批次校正效果
p1 <- DimPlot(combined, reduction = "umap_harmony", group.by = "sample", label = FALSE)
ggsave("Harmony_sample.pdf", p1, width = 12, height = 10)

p2 <- DimPlot(combined, reduction = "umap_harmony", group.by = "RNA_snn_res.0.5", label = TRUE) +
  ggtitle("Clusters (res=0.5)")

ggsave("umap_cluster.pdf", p2, width = 12, height = 10)


batch_correct_plot <- p1 + p2
ggsave("04_Harmony_UMAP.pdf", batch_correct_plot, width = 14, height = 6)

#========================== 6. 标记基因分析 ==========================

# 选择分辨率
selected_res <- "RNA_snn_res.0.5"
Idents(combined) <- selected_res

# 确保数据格式正确
combined <- JoinLayers(combined)

# 寻找标记基因
if(!file.exists("all_markers.csv")) {
  all_markers <- FindAllMarkers(combined,
                                only.pos = TRUE,
                                min.pct = 0.25,
                                logfc.threshold = 0.25)
  write.csv(all_markers, "05_all_markers.csv")
} else {
  all_markers <- read.csv("05_all_markers.csv", row.names = 1)
}

# Top2标记基因热图
top2 <- all_markers %>%
  group_by(cluster) %>%
  top_n(n = 2, wt = avg_log2FC)

heatmap_plot <- DoHeatmap(combined,
                          features = unique(top2$gene),
                          size = 3) +
  scale_fill_gradientn(colors = c("#2fa1dd", "white", "#f87669"))

ggsave("06_Top2_markers_heatmap.pdf", heatmap_plot, width = 15, height = 12)

#========================== 7. 细胞类型注释 ==========================

# 定义肾癌相关标记基因（精简版）
cell_markers <- list(
  "T_Cells" = c("CD3D", "CD3E", "CD2", "IL7R"),
  "B_Cells" = c("CD79A", "CD79B", "MS4A1", "CD19"),
  "Myeloid (Monocytes / Macrophages)" = c("CD68", "CD14", "CSF1R", "AIF1", "C1QA", "LYZ"),
  "NK Cells" = c("FGFBP2", "FCGR3A", "CX3CR1"),
  "Fibroblasts" = c("ACTA2", "MMP2", "EMILIN1", "SFRP2", "DCN", "LUM", "COL1A1", "COL1A2", "FAP"),
  "Endothelial" = c("PECAM1", "VWF", "CD34", "KDR", "ENG"),
  "Pericytes" = c("RGS5", "CSPG4", "PDGFRB"),
  "Proximal_Tubule" = c("LRP2", "CUBN", "SLC34A1", "MIOX"),
  "Loop_of_Henle" = c("SLC12A1", "UMOD"),
  "Distal_Tubule" = c("SLC12A3", "CALB1"),
  "Collecting_Duct" = c("AQP2", "AQP3"),
  "Podocytes" = c("NPHS1", "NPHS2", "PODXL"),
  "Mast cells" = c("CPA3", "CST3", "KIT", "TPSAB1", "TPSB2", "MS4A2"),
  "Neoplastic epithelium" = c("CA9", "NDUFA4L2", "SLC17A3", "LRP2",  "CUBN"),
  "Non neoplastic epithelium" = c("EPCAM", "KRT8", "KRT18", "KRT19", "PAX8")
)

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


FeaturePlot(combined, features = "ITGA5", reduction = "umap_harmony") # 确保使用相同的 UMAP 坐标


# DotPlot
dotplot <- DotPlot(combined,
                   features = cell_markers,
                   assay = "RNA",
                   scale = TRUE) +
  theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5)) +
  # scale_color_viridis_c(option = "plasma") +
  scale_color_gradient(low = "lightblue", high = "darkblue", name = "Expression Level") +
  ggtitle("Cell Type Marker Gene Expression")

ggsave("07_Marker_DotPlot_blue.pdf", dotplot, width = 18, height = 10)

# ---------------- Cell type annotation ----------------
celltype <- data.frame(
  ClusterID = 0:20,
  celltype = 0:20
)
# celltype[celltype$ClusterID %in% c(1, 2, 7, 9, 10, 20), 2] <- 'Epithelium'
# celltype[celltype$ClusterID %in% c(5, 15), 2] <- 'Endothelial'
# celltype[celltype$ClusterID %in% c(0, 4, 6, 11, 12, 14), 2] <- 'T_Cells'
# celltype[celltype$ClusterID %in% c(16, 18), 2] <- 'B_Cells'
# celltype[celltype$ClusterID %in% c(8), 2] <- 'Fibroblasts'
# celltype[celltype$ClusterID %in% c(17), 2] <- 'Mast cells'
# celltype[celltype$ClusterID %in% c(3, 13, 19), 2] <- 'Myeloid'

# 使用mark基因注释细胞亚群
celltype[celltype$ClusterID %in% c(2, 9, 12), 2] <- 'Neoplastic epi'
celltype[celltype$ClusterID %in% c(1, 7, 10, 20), 2] <- 'Non neoplastic epi'
celltype[celltype$ClusterID %in% c(5, 15), 2] <- 'Endothelial'
celltype[celltype$ClusterID %in% c(0, 4, 6, 11, 14), 2] <- 'T_Cells'
celltype[celltype$ClusterID %in% c(16, 18), 2] <- 'B_Cells'
celltype[celltype$ClusterID %in% c(8), 2] <- 'Fibroblasts'
celltype[celltype$ClusterID %in% c(17), 2] <- 'Mast cells'
celltype[celltype$ClusterID %in% c(3, 13, 19), 2] <- 'Myeloid'


combined$celltype <- "NA"
for(i in 1:nrow(celltype)){
  combined$celltype[combined@meta.data$RNA_snn_res.0.5 == celltype$ClusterID[i]] <- celltype$celltype[i]
}
table(combined$celltype)

# ---------------- Save Seurat object ----------------
saveRDS(combined, file = "Combined_manu_anno_with_malignant_cell_based_on_mark_genes.rds")


Idents(combined) <- "celltype"

# 注释后的UMAP
annotated_umap <- DimPlot(combined,
                          reduction = "umap_harmony",
                          group.by = "celltype",
                          label = TRUE,
                          repel = TRUE) +
  ggtitle("Cell Type Annotation") +
  theme(legend.position = "none")

ggsave("08_Annotated_UMAP_with_malignant_cell_based_on_mark_genes.pdf", annotated_umap, width = 12, height = 10)

#========================== 8. 样本间比较 ==========================

# 细胞类型组成
comp_matrix <- table(combined$celltype, combined$sample)
comp_percent <- prop.table(comp_matrix, margin = 2) * 100

write.csv(comp_matrix, "09_Celltype_count_with_malignant_cell_based_on_mark_genes.csv")
write.csv(comp_percent, "09_Celltype_percent_with_malignant_cell_based_on_mark_genes.csv")

# 可视化
library(reshape2)
comp_df <- melt(comp_percent)
colnames(comp_df) <- c("CellType", "Sample", "Percentage")

comp_plot <- ggplot(comp_df, aes(x = Sample, y = Percentage, fill = CellType)) +
  geom_bar(stat = "identity", position = "stack") +
  theme_minimal() +
  labs(title = "Cell Type Composition by Sample", y = "Percentage (%)") +
  scale_fill_viridis_d()

ggsave("10_Celltype_composition_with_malignant_cell_based_on_mark_genes.pdf", comp_plot, width = 8, height = 6)
