# Run through Rscript --vanilla omics/run.R fibroblasts <workspace> from the repository root.
results_dir(project_path("results/fibroblasts"))
library(Seurat)
library(dplyr)
library(ggplot2)
library(patchwork)
library(harmony)
library(clustree)


# 5.3 保存更新后的对象
combined <- readRDS(project_path("inputs/scrna/reviewed_cnv.rds"))

table(combined$celltype)

p1 <- FeaturePlot(combined, features = "CA9", reduction = "umap_harmony",
                  order = TRUE) +
  scale_color_gradientn(colors = c("lightgrey", "blue", "red")) +
  ggtitle("CA9 Expression")
p1

# 提取两类细胞
malignant <- subset(combined, celltype == c("Neoplastic epi"))
fibroblasts <- subset(combined, celltype == "Fibroblasts")

cat("恶性细胞数量:", ncol(malignant))
cat("成纤维细胞数量:", ncol(fibroblasts))

malignant <- FindVariableFeatures(malignant, nfeatures = 2000)

top_genes <- head(VariableFeatures(malignant), 100)

# 查看这些基因中是否有已知的成纤维细胞激活相关基因
fibro_related_genes <- c("TGFB1", "TGFB2", "TGFB3", "PDGFA", "PDGFB", "FGF2", "FGF7",
                 "CXCL12", "CCL2", "IL6", "VEGFA", "HGF", "CSF1")
# 已知的成纤维细胞激活/CAF相关因子
fibro_related_genes <- c(
  # TGFβ家族
  "TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2",
  # PDGF家族
  "PDGFA", "PDGFB", "PDGFRA", "PDGFRB",
  # FGF家族
  "FGF2", "FGF7", "FGF10", "FGFR1", "FGFR2",
  # 其他生长因子
  "VEGFA", "HGF", "CSF1", "CSF2", "IGF1", "IGFBP3",
  # 趋化因子
  "CXCL1", "CXCL2", "CXCL5", "CXCL8", "CXCL12", "CCL2", "CCL5",
  # ECM/CAF标志
  "FAP", "ACTA2", "COL1A1", "COL1A2", "COL3A1", "FN1", "VIM", "MMP2", "MMP9",
  # 炎症相关
  "IL6", "IL1B", "TNF", "PTGS2"
)

intersect(fibro_related_genes, top_genes)


# ============================================================================
# 成纤维细胞亚群提取与再聚类分析
# ============================================================================
# 第一部分：提取成纤维细胞
# ============================================================================
library(Seurat)
library(dplyr)
library(ggplot2)
library(patchwork)
# 提取成纤维细胞（ClusterID 10）
fibroblast_cells <- subset(combined,
                           subset = celltype == "Fibroblasts")
# 查看提取结果
cat("成纤维细胞数量:", ncol(fibroblast_cells), "\n")
cat("原始细胞类型:", unique(fibroblast_cells$celltype), "\n")

# 保存原始数据
saveRDS(fibroblast_cells, "fibroblast_raw.rds")

# ============================================================================
# 第二部分：成纤维细胞重新降维聚类
# ============================================================================

# 2.1 数据标准化和特征选择
fibroblast_cells <- NormalizeData(fibroblast_cells)
fibroblast_cells <- FindVariableFeatures(fibroblast_cells, nfeatures = 2000)

# 2.2 数据缩放
fibroblast_cells <- ScaleData(fibroblast_cells)

# 2.3 PCA降维
fibroblast_cells <- RunPCA(fibroblast_cells, npcs = 30)

# 2.4 确定PC维度（肘部图）
ElbowPlot(fibroblast_cells, ndims = 30)
ggsave("fibroblast_elbow_plot.pdf", width = 6, height = 4)

# 2.5 基于PCA的聚类（选择前15个PC，可根据肘部图调整）
fibroblast_cells <- FindNeighbors(fibroblast_cells, dims = 1:15)
fibroblast_cells <- FindClusters(fibroblast_cells, resolution = 0.5)  # 可调整分辨率

# 查看聚类结果
cat("\n成纤维细胞亚群数量:", length(unique(fibroblast_cells$seurat_clusters)), "\n")
print(table(fibroblast_cells$seurat_clusters))

# 2.6 UMAP/tSNE降维可视化
fibroblast_cells <- RunUMAP(fibroblast_cells, dims = 1:15)
fibroblast_cells <- RunTSNE(fibroblast_cells, dims = 1:15)

# ============================================================================
# 第三部分：可视化成纤维细胞亚群
# ============================================================================

# 3.1 UMAP图
p_umap <- DimPlot(fibroblast_cells,
                  reduction = "umap",
                  group.by = "seurat_clusters",
                  label = TRUE,
                  pt.size = 0.5) +
  ggtitle("成纤维细胞UMAP聚类") +
  theme(plot.title = element_text(hjust = 0.5))

# 3.2 tSNE图
p_tsne <- DimPlot(fibroblast_cells,
                  reduction = "tsne",
                  group.by = "seurat_clusters",
                  label = TRUE,
                  pt.size = 0.5) +
  ggtitle("成纤维细胞tSNE聚类") +
  theme(plot.title = element_text(hjust = 0.5))

# 合并显示
p_combined <- p_umap | p_tsne
ggsave("fibroblast_clustering.pdf", p_combined, width = 12, height = 5)

# ============================================================================
# 第四部分：识别CAF亚群（基于标记基因）
# ============================================================================

# 4.1 查找各亚群标记基因
fibroblast_markers <- FindAllMarkers(fibroblast_cells,
                                     only.pos = TRUE,
                                     min.pct = 0.25,
                                     logfc.threshold = 0.25)

# 保存标记基因
write.csv(fibroblast_markers, "fibroblast_markers.csv", row.names = FALSE)

# 4.2 CAF相关标记基因
caf_markers <- c(
  # 泛CAF标记
  "ACTA2", "FAP", "PDPN", "VIM", "COL1A1", "COL1A2", "COL3A1",
  # 炎性CAF (iCAF)
  "CXCL1", "CXCL2", "CXCL8", "IL6", "IL1B", "PTGS2", "CXCL10",
  # 肌成纤维细胞CAF (myCAF)
  "ACTA2", "TAGLN", "MYL9", "TPM1", "TPM2", "MYH11", "CALD1",
  # 抗原呈递CAF (apCAF)
  "CD74", "HLA-DRA", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
  # 基质CAF (mCAF)
  "MMP2", "MMP11", "POSTN", "FAP", "THY1"
)

FeaturePlot(fibroblast_cells, features = "CD74", reduction = "umap", pt.size = 0.5)

# 检查标记基因表达
available_genes <- intersect(caf_markers, rownames(fibroblast_cells))
cat("\n可用的CAF标记基因数量:", length(available_genes), "\n")

# 4.3 热图展示各亚群CAF标记基因表达
if(length(available_genes) > 0) {
  p_heatmap <- DoHeatmap(fibroblast_cells,
                         features = available_genes,
                         group.by = "seurat_clusters",
                         size = 3) +
    ggtitle("成纤维细胞亚群CAF标记基因表达") +
    theme(plot.title = element_text(hjust = 0.5))

  ggsave("fibroblast_caf_heatmap.pdf", p_heatmap, width = 12, height = 10)
}

# 4.4 特征图展示关键CAF标记
# 选择几个关键标记基因可视化
key_caf_genes <- intersect(c("ACTA2", "FAP", "PDPN", "COL1A1", "CXCL8", "CD74"),
                           rownames(fibroblast_cells))

if(length(key_caf_genes) > 0) {
  p_feature <- FeaturePlot(fibroblast_cells,
                           features = key_caf_genes,
                           reduction = "umap",
                           ncol = 3,
                           pt.size = 0.5)
  ggsave("fibroblast_caf_features.pdf", p_feature, width = 12, height = 10)
}

# ============================================================================
# 基于基因集评分确定成纤维细胞亚群
# ============================================================================
library(UCell)  # 用于单细胞基因集评分

# 1. 定义各CAF亚型的基因集（基于文献综述）
caf_signatures <- list(
  # myCAF - 肌成纤维细胞CAF
  myCAF = c("ACTA2", "TAGLN", "MYL9", "TPM1", "TPM2", "CALD1", "CNN1",
            "MYH11", "ACTG2", "TAGLN2", "LMOD1", "SYNPO2"),

  # iCAF - 炎性CAF
  iCAF = c("CXCL1", "CXCL2", "CXCL8", "IL6", "IL1B", "PTGS2", "CXCL10",
           "CCL2", "CCL5", "CSF1", "LIF", "CXCL12", "IL33"),

  # apCAF - 抗原呈递CAF
  apCAF = c("CD74", "HLA-DRA", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
            "HLA-DQB1", "CIITA", "CD80", "CD86", "HLA-DRB1"),

  # mCAF - 基质重塑CAF
  mCAF = c("MMP1", "MMP2", "MMP3", "MMP11", "POSTN", "FN1", "SPARC",
           "COL1A1", "COL3A1", "COL6A3", "TIMP1", "TIMP2", "LAMB1"),

  # pCAF - 增殖性CAF
  pCAF = c("MKI67", "TOP2A", "PCNA", "CCNB1", "CDK1", "AURKA",
           "AURKB", "BIRC5", "UBE2C"),

  # 泛成纤维细胞标记（用于确认细胞身份）
  pan_fibroblast = c("VIM", "COL1A1", "FAP", "PDPN", "DCN", "THY1", "PDGFRA")
)

# 2. 使用UCell计算每个细胞的基因集评分
fibroblast_cells <- AddModuleScore_UCell(fibroblast_cells,
                                         features = caf_signatures,
                                         name = "_score")

# 3. 查看评分结果
head(fibroblast_cells@meta.data)

# 4. 基于最高评分进行亚群注释
# 找出每个细胞得分最高的CAF亚型
score_cols <- paste0(names(caf_signatures), "_score")
score_matrix <- fibroblast_cells@meta.data[, score_cols]
max_score_type <- colnames(score_matrix)[apply(score_matrix, 1, which.max)]
fibroblast_cells$caf_subtype <- factor(max_score_type,
                                       levels = names(caf_signatures))

# 5. 可视化各亚型评分分布
library(reshape2)
library(ggplot2)

score_long <- melt(fibroblast_cells@meta.data[, c("seurat_clusters", score_cols)],
                   id.vars = "seurat_clusters",
                   variable.name = "CAF_subtype",
                   value.name = "score")
score_long$CAF_subtype <- gsub("_score", "", score_long$CAF_subtype)

p_score <- ggplot(score_long, aes(x = seurat_clusters, y = score, fill = CAF_subtype)) +
  geom_boxplot() +
  facet_wrap(~CAF_subtype, nrow = 2) +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  ggtitle("各CAF亚型基因集评分分布")

ggsave("caf_subtype_scores.pdf", p_score, width = 12, height = 8)

# ============================================================================
# 第五部分：CAF亚群注释
# ============================================================================

# 5.1 基于标记基因表达进行亚群注释
caf_annotation <- data.frame(
  cluster = sort(unique(fibroblast_cells$seurat_clusters)),
  annotation = NA,
  stringsAsFactors = FALSE
)

# 提取各亚群高表达基因
for(i in 1:nrow(caf_annotation)) {
  cluster_id <- caf_annotation$cluster[i]
  cluster_markers <- fibroblast_markers %>%
    filter(cluster == cluster_id) %>%
    arrange(desc(avg_log2FC)) %>%
    head(10)

  cat(sprintf("\nCluster %s 高表达基因: %s\n",
              cluster_id,
              paste(head(cluster_markers$gene, 5), collapse = ", ")))
}

# 根据标记基因表达模式手动注释（示例，请根据实际表达模式修改）
# 例如：
# caf_annotation$annotation[caf_annotation$cluster == 0] <- "myCAF"
# caf_annotation$annotation[caf_annotation$cluster == 1] <- "iCAF"
# caf_annotation$annotation[caf_annotation$cluster == 2] <- "apCAF"
# caf_annotation$annotation[caf_annotation$cluster == 3] <- "mCAF"

# 将注释添加到Seurat对象
fibroblast_cells$caf_subtype <- factor(
  caf_annotation$annotation[match(fibroblast_cells$seurat_clusters,
                                  caf_annotation$cluster)],
  levels = unique(caf_annotation$annotation)
)

# ============================================================================
# 第六部分：CAF亚群CNV评分分析
# ============================================================================

# 6.1 各CAF亚群CNV评分小提琴图
p_cnv <- VlnPlot(fibroblast_cells,
                 features = "cnv_score",
                 group.by = "caf_subtype",
                 pt.size = 0) +
  geom_hline(yintercept = median(fibroblast_cells$cnv_score, na.rm = TRUE),
             linetype = "dashed", color = "red", linewidth = 0.8) +
  stat_summary(fun = mean, geom = "point", shape = 18, size = 3, color = "blue") +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.2, color = "blue", linewidth = 0.8) +
  ggtitle("CAF亚群CNV评分比较") +
  theme(plot.title = element_text(hjust = 0.5),
        axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("caf_subtype_cnv_score.pdf", p_cnv, width = 8, height = 6)

# 6.2 CAF亚群统计信息
caf_stats <- fibroblast_cells@meta.data %>%
  group_by(caf_subtype) %>%
  summarise(
    n_cells = n(),
    mean_cnv = mean(cnv_score, na.rm = TRUE),
    median_cnv = median(cnv_score, na.rm = TRUE),
    sd_cnv = sd(cnv_score, na.rm = TRUE)
  )

print("CAF亚群CNV评分统计:")
print(caf_stats)

# 保存统计结果
write.csv(caf_stats, "caf_subtype_statistics.csv", row.names = FALSE)

# ============================================================================
# 第七部分：保存结果
# ============================================================================

# 保存完整的成纤维细胞亚群分析结果
saveRDS(fibroblast_cells, "fibroblast_subset_analyzed.rds")

# 保存聚类和注释信息
fibroblast_metadata <- fibroblast_cells@meta.data %>%
  select(orig.ident, seurat_clusters, caf_subtype, cnv_score, nCount_RNA, nFeature_RNA)

write.csv(fibroblast_metadata, "fibroblast_metadata.csv", row.names = TRUE)

cat("\n所有分析完成！结果已保存。\n")
