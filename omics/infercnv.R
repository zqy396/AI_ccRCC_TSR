# Run through Rscript --vanilla omics/run.R infercnv <workspace> from the repository root.
library(Seurat)
combined <- readRDS(project_path("inputs/scrna/reviewed_annotations.rds"))
library(rjags)
library(infercnv)
library(ggplot2)
library(dplyr)
library(tidyverse)

# 读取数据
# combined <- readRDS(project_path("results/scrna/Combined_manu_anno.rds"))

# 设置输出目录
results_dir(project_path("results/scrna"))
infercnv_dir <- "inferCNV_results"
dir.create(infercnv_dir, showWarnings = FALSE)
setwd(infercnv_dir)

#========================== 1. 准备inferCNV输入数据 ==========================

# 1.1 提取原始counts矩阵（inferCNV需要整数counts）
counts_matrix <- GetAssayData(combined, assay = "RNA", layer = "counts")
counts_matrix <- as.matrix(counts_matrix)

# 1.2 创建细胞注释文件
# 我们需要定义哪些细胞是"正常参考细胞"（通常用免疫细胞、基质细胞）
# 以及待检测的细胞（上皮细胞）

# 查看你的细胞类型
print(table(combined$celltype))

# 定义正常参考细胞（选择肯定没有CNV的细胞）
# 通常选择：T细胞、B细胞、髓系细胞、内皮细胞、成纤维细胞等
normal_cells <- c(
  "T_Cells", "B_Cells", "Myeloid", "Endothelial",
  "Fibroblasts", "Mast cells"
)

# 定义待检测的细胞（上皮细胞 - 可能包含恶性细胞）
epithelial_cells <- "Epithelium"

# 创建细胞注释数据框
cell_annotations <- data.frame(
  cell = colnames(combined),
  cell_type = combined$celltype
)

# 标记哪些是正常参考细胞
cell_annotations$infercnv_type <- ifelse(
  cell_annotations$cell_type %in% normal_cells,
  "normal",  # 正常参考细胞
  ifelse(
    cell_annotations$cell_type %in% epithelial_cells,
    "epithelial",  # 上皮细胞（待检测）
    "ignore"  # 其他细胞类型（可以忽略或作为正常参考）
  )
)

# 检查分布
table(cell_annotations$infercnv_type)

# 保存细胞注释文件
write.table(cell_annotations[, c("cell", "infercnv_type")],
            file = "cell_annotations.txt",
            sep = "\t", quote = FALSE, row.names = FALSE, col.names = FALSE)

# 1.3 准备基因位置文件
# 需要从GTF或生物信息数据库获取基因的染色体位置

# 下载基因组注释文件(human)
# https://data.broadinstitute.org/Trinity/CTAT/cnv/hg38_gencode_v27.txt
# 也可以到上级目录去查看
# https://data.broadinstitute.org/Trinity/CTAT/cnv
# gencode <- read_tsv(project_path("results/scrna/inferCNV_results/hg38_gencode_v27.txt"), col_names = c("gene", "chr", "start", "end"))
# # gencode 和单细胞基因取交集
# gencode <- gencode[!duplicated(gencode$gene),]
# common_genes <- intersect(gencode$gene, rownames(counts_matrix))

#========================== 2. 运行inferCNV ==========================
results_dir(project_path("results/scrna/inferCNV_results"))
# 2.1 创建inferCNV对象
infercnv_obj <- CreateInfercnvObject(
  raw_counts_matrix = counts_matrix,
  annotations_file = "cell_annotations.txt",
  gene_order_file = project_path("inputs/scrna/hg38_gencode_v27.txt"),
  ref_group_names = c("Normal")  # 正常参考细胞组
)

# 2.2 运行inferCNV
# 注意：这一步可能很慢，需要几个小时
# infercnv_obj <- infercnv::run(
#   infercnv_obj,
#   cutoff = 0.1,  # 表达阈值（推荐0.1 for 10x数据）
#   out_dir = "infercnv_output",
#   cluster_by_groups = FALSE,  # 不按组聚类
#   denoise = TRUE,  # 去噪
#   HMM = TRUE,  # 使用HMM来预测CNV
#   num_threads = 8,  # 并行线程数
#   no_prelim_plot = TRUE,  # 不生成初步图
#   tumor_subcluster_pval = 0.05  # 肿瘤亚聚类p值
# )
# 运行infercnv - 最简单模式
infercnv_obj <- infercnv::run(
  infercnv_obj,
  cutoff = 0.1,
  out_dir = "infercnv_output",
  cluster_by_groups = FALSE,
  num_threads = 8,
  no_plot = FALSE
)

# 运行infercnv -
infercnv_obj <- infercnv::run(
  infercnv_obj,
  cutoff = 0.1,
  out_dir = "infercnv_output",
  cluster_by_groups = FALSE,
  hclust_method="ward.D2",
  plot_steps=F, HMM =F,
  denoise=T, # 去噪
  num_threads = 8,
  write_expr_matrix =T,
  no_plot = FALSE
)

# 2.3 保存结果
saveRDS(infercnv_obj, file = "infercnv_object.rds")
infercnv_obj <- readRDS(project_path("results/scrna/inferCNV_results/infercnv_object.rds"))

#========================== 3. 结果提取和可视化 ==========================

results_dir(project_path("results/scrna/inferCNV_results"))

# 3.1 提取CNV评分
# 读取inferCNV输出的表达矩阵
cnv_expr <- infercnv_obj@expr.data                    # 表达偏差矩阵（行=基因，列=细胞）

# 计算每个细胞的CNV评分（平均绝对偏差）
cnv_scores <- apply(cnv_expr, 2, function(x) {
  mean(abs(x - median(x)), na.rm = TRUE)
})

# 创建CNV评分数据框
cnv_df <- data.frame(
  cell = names(cnv_scores),
  cnv_score = cnv_scores
)

# 添加到Seurat对象
cnv_df <- cnv_df[cnv_df$cell %in% colnames(combined), ]
combined$cnv_score <- NA
combined$cnv_score[match(cnv_df$cell, colnames(combined))] <- cnv_df$cnv_score

# 3.2 可视化CNV评分
# UMAP上显示CNV评分
p_cnv <- FeaturePlot(combined,
                     features = "cnv_score",
                     reduction = "umap_harmony",
                     order = TRUE) +
  scale_color_viridis_c(option = "plasma") +
  ggtitle("CNV Score Distribution")

p_cnv <- FeaturePlot(combined,
                     features = "cnv_score",
                     reduction = "umap_harmony",
                     order = TRUE) +
  scale_color_viridis_c(option = "plasma", name = "CNV Score") +
  labs(title = "CNV Score Distribution") +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    legend.title = element_text(size = 10, face = "bold")
  )

ggsave("01_CNV_score_UMAP_beautiful.pdf", p_cnv, width = 10, height = 8)

# 小提琴图显示不同细胞类型的CNV评分
p_violin <- VlnPlot(combined,
                    features = "cnv_score",
                    group.by = "celltype",
                    pt.size = 0) +
  geom_hline(yintercept = median(cnv_scores, na.rm = TRUE),
             linetype = "dashed", color = "red") +
  ggtitle("各细胞类型CNV评分")

# 下面这个好看些
p_violin <- VlnPlot(combined,
                    features = "cnv_score",
                    group.by = "celltype",
                    pt.size = 0) +
  geom_hline(yintercept = median(combined$cnv_score, na.rm = TRUE),
             linetype = "dashed", color = "red", linewidth = 0.8) +
  stat_summary(fun = mean, geom = "point", shape = 18, size = 3, color = "blue") +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.2, color = "blue", linewidth = 0.8) +
  ggtitle("各细胞类型CNV评分") +
  theme(plot.title = element_text(hjust = 0.5))

ggsave("02_CNV_score_by_celltype.pdf", p_violin, width = 12, height = 12)

# 3.3 确定阈值区分恶性和正常
# 使用正常细胞（T细胞、B细胞等）的CNV评分分布来确定阈值
normal_cnv_scores <- cnv_df$cnv_score[
  colnames(combined) %in% WhichCells(combined, idents = normal_cells)
]

threshold <- quantile(normal_cnv_scores, 0.99, na.rm = TRUE)  # 99%分位数
cat("CNV评分阈值:", threshold, "\n")

# 标记恶性细胞
combined$malignant <- ifelse(
  combined$cnv_score > threshold &
    combined$celltype %in% epithelial_cells,
  "Malignant",
  ifelse(
    combined$celltype %in% epithelial_cells,
    "Benign_Epithelial",
    as.character(combined$celltype)
  )
)

table(combined$malignant)

# 3.4 可视化恶性细胞
p_malignant <- DimPlot(combined,
                       reduction = "umap_harmony",
                       group.by = "malignant",
                       label = TRUE,
                       repel = TRUE,
                       label.size = 4,
                       label.color = "black") +
  scale_color_manual(
    name = "Cell Type",
    values = c(
      "Malignant" = "#E41A1C",      # Bright red
      "Benign_Epithelial" = "#FF7F00",  # Orange
      "T_Cells" = "#377EB8",        # Blue
      "B_Cells" = "#4DAF4A",        # Green
      "Myeloid" = "#984EA3",        # Purple
      "Endothelial" = "#FFD92F",    # Yellow
      "Fibroblasts" = "#A65628",    # Brown
      "Mast cells" = "#F781BF"      # Pink
    )
  ) +
  labs(
    title = "Identification of Malignant Cells",
    x = "UMAP Dimension 1",
    y = "UMAP Dimension 2"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5, margin = margin(b = 10)),
    legend.title = element_text(size = 11, face = "bold"),
    legend.text = element_text(size = 9),
    legend.position = "right",
    axis.title = element_text(size = 11, face = "bold"),
    axis.text = element_text(size = 9),
    panel.grid.major = element_line(color = "grey90", size = 0.2),
    panel.grid.minor = element_blank(),
    panel.background = element_rect(fill = "white", color = NA)
  )
ggsave("03_Malignant_cells_UMAP_CNV0.95.pdf", p_malignant, width = 12, height = 10)

#========================== 4. 热图可视化CNV模式 ==========================
#
# # 4.1 为热图准备数据
# # 选择上皮细胞（包括恶性和良性）
# epi_cells <- WhichCells(combined,
#                         idents = c("Non neoplastic epithelium",
#                                    "Neoplastic epithelium"))
#
# # 提取这些细胞的CNV表达
# cnv_epi <- cnv_expr[, colnames(cnv_expr) %in% epi_cells]
#
# # 按染色体排序基因
# gene_pos_file <- project_path("results/scrna/inferCNV_results/hg38_gencode_v27.txt")
# gene_order <- read.table(gene_pos_file)
# genes_in_data <- intersect(rownames(cnv_epi), gene_order$V1)
# gene_order <- gene_order[gene_order$V1 %in% genes_in_data, ]
# gene_order <- gene_order[order(gene_order$V2, gene_order$V3), ]
#
# # 重新排序矩阵
# cnv_epi <- cnv_epi[gene_order$V1, ]
#
# # 4.2 创建注释
# cell_anno <- data.frame(
#   cell = colnames(cnv_epi),
#   malignant = combined$malignant[colnames(cnv_epi)]
# )
# rownames(cell_anno) <- cell_anno$cell

# # 4.3 绘制热图
# library(ComplexHeatmap)
# library(circlize)
#
# # 设置颜色
# col_fun <- colorRamp2(c(-0.5, 0, 0.5), c("blue", "white", "red"))
#
# # 创建行注释（染色体）
# chr_anno <- gene_order$V2
# chr_colors <- structure(rainbow(length(unique(chr_anno))),
#                         names = unique(chr_anno))
#
# # 绘制热图
# pdf("04_CNV_heatmap.pdf", width = 15, height = 12)
# Heatmap(
#   as.matrix(cnv_epi),
#   name = "CNV",
#   col = col_fun,
#   show_row_names = FALSE,
#   show_column_names = FALSE,
#   cluster_rows = FALSE,
#   cluster_columns = TRUE,
#   top_annotation = HeatmapAnnotation(
#     Malignant = cell_anno$malignant,
#     col = list(Malignant = c("Malignant" = "red",
#                              "Benign_Epithelial" = "orange"))
#   ),
#   left_annotation = rowAnnotation(
#     Chr = chr_anno,
#     col = list(Chr = chr_colors)
#   ),
#   heatmap_legend_param = list(title = "CNV value")
# )
# dev.off()

#========================== 5. 更新细胞类型注释 ==========================

# 5.1 创建新的细胞类型注释
combined$celltype_final <- combined$malignant

# 重新定义顺序
combined$celltype_final <- factor(
  combined$celltype_final,
  levels = c("Malignant", "Benign_Epithelial",
             "T_Cells", "B_Cells", "Myeloid",
             "Endothelial", "Fibroblasts", "Mast cells")
)

# 5.2 最终UMAP
p_final <- DimPlot(combined,
                   reduction = "umap_harmony",
                   group.by = "celltype_final",
                   label = TRUE,
                   repel = TRUE,
                   label.size = 4.5,
                   label.color = "black",
                   pt.size = 0.3) +
  scale_color_manual(
    name = "Cell Type",
    values = c(
      "Malignant" = "#E31A1C",        # Bright red
      "Benign_Epithelial" = "#FDBF6F", # Warm orange
      "T_Cells" = "#1F78B4",           # Deep blue
      "B_Cells" = "#A6CEE3",           # Light blue
      "Myeloid" = "#33A02C",           # Forest green
      "Endothelial" = "#6A3D9A",       # Purple
      "Fibroblasts" = "#B15928",       # Brown
      "Mast cells" = "#FF7F00"         # Orange
    )
  ) +
  labs(
    title = "Cell Type Annotation with Malignant Cell Identification",
    x = "UMAP Dimension 1",
    y = "UMAP Dimension 2"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5, margin = margin(b = 12)),
    legend.title = element_text(size = 11, face = "bold"),
    legend.text = element_text(size = 9),
    legend.position = "right",
    axis.title = element_text(size = 11, face = "bold"),
    axis.text = element_text(size = 9),
    panel.grid.major = element_line(color = "grey92", size = 0.2),
    panel.grid.minor = element_blank(),
    panel.background = element_rect(fill = "white", color = NA)
  )

print(p_final)

ggsave("05_Final_annotation_with_malignant_CNV0.95.pdf", p_final, width = 12, height = 10)

# 5.3 保存更新后的对象
saveRDS(combined, file = "Combined_manu_anno_with_malignant.rds")
