# Run through Rscript --vanilla omics/run.R spatial <workspace> from the repository root.

library(SpaGene)


library(Seurat)
library(ggplot2)
library(dplyr)
library(patchwork)
library(FNN)
library(reshape2)


results_dir(project_path("results/spatial"))

#=============================================================================
# 1. 加载数据
#=============================================================================
spatial_obj <- readRDS(project_path("inputs/spatial/merged_seurat.rds"))
cat("总spots:", ncol(spatial_obj), "\n")

# 查看border_type列
if(!"border_type" %in% colnames(spatial_obj@meta.data)) {
  stop("border_type 列不存在，请先运行边界识别代码！")
}
cat("border_type 分布:\n")
print(table(spatial_obj$border_type))

#=============================================================================
# 2. 提取边界区域spots
#=============================================================================
border_subset <- subset(
  spatial_obj,
  subset = border_type %in% c("Tumor_Border", "Stroma_Border")
)

table(border_subset$border_type)

# 准备 SpaGene 输入

# SpaGene 只能接受 一个矩阵（gene × spot），所以你需要 7 个 counts layer 合并：
library(Matrix)
# 查看所有 layers
border_subset[["RNA"]]
layers <- c("counts.1","counts.2","counts.3","counts.4","counts.5","counts.6","counts.7")

# 合并 counts
expr_list <- lapply(layers, function(l) {
  GetAssayData(border_subset, layer = l)
})

# 合并成一个矩阵
expr <- do.call(cbind, expr_list)
dim(expr)  # genes × spots

# 坐标
coords <- GetTissueCoordinates(border_subset)

# 提取对应的 spots
coords <- coords[colnames(expr), ]
coords_mat <- as.matrix(coords[, c("x","y")])

# 过滤掉无效 spots
# 找有效行
valid_spots <- apply(coords_mat, 1, function(x) all(is.finite(x)))

# 过滤坐标和表达矩阵
coords_mat <- coords_mat[valid_spots, ]
expr <- expr[, rownames(coords_mat)]

# SpaGene运行
spagene_res <- SpaGene(
  expr = as.matrix(expr),
  location = coords_mat,
  normalize = TRUE,
  topn = floor(0.2 * nrow(coords_mat)), # 默认筛选20% top spots
  knn = 8,
  perm = 500
)

# 查看空间变异基因
head(spagene_res$spagene_res)

# 提取空间变异基因（SVG）
svg <- spagene_res$spagene_res
# 按显著性排序
svg <- svg[order(svg$adjp), ]
# 看前几个
head(svg)

# 筛选“高置信SVG”
svg_sig <- subset(svg, adjp < 0.05)
cat("显著SVG数量:", nrow(svg_sig), "\n")
# 更严格一点
svg_sig_strit <- subset(svg, adjp < 0.01)

write.csv(svg, file = "SpaGene_SVG_all.csv", row.names = TRUE)
write.csv(svg_sig_strit, file = "SpaGene_SVG_sig.csv", row.names = TRUE)

# 选前 10 个 top SVG
top_genes <- head(rownames(svg_sig), 10)
if (!length(top_genes)) stop("No genes met the display threshold. See the exported SpaGene tables.")

# 取表达矩阵
expr_top <- expr[top_genes, , drop=FALSE]

# 转成长格式便于 ggplot
expr_df <- melt(as.matrix(expr_top))
colnames(expr_df) <- c("gene","spot","expression")

# 添加坐标
expr_df$x <- coords_mat[expr_df$spot, 1]
expr_df$y <- coords_mat[expr_df$spot, 2]

# 可视化第一个 top SVG
ggplot(subset(expr_df, gene==top_genes[1]), aes(x=x, y=y, color=expression)) +
  geom_point(size=1.5) +
  scale_color_viridis_c() +
  ggtitle(paste0("Top SVG: ", top_genes[1])) +
  theme_minimal() +
  coord_fixed()

gene <- "SPP1"
p <- SpatialFeaturePlot(
  spatial_obj,
  features = gene
  # cols = c("lightgrey", "red")  # 低表达→高表达颜色
)

print(p)
ggsave("SPP1_spatial.pdf", p,  width = 15, height = 12)


# 要展示的两个基因
genes <- c("SPP1", "CD44")
# 绘制共表达空间图
p <- SpatialFeaturePlot(
  spatial_obj,
  features = genes,
  # blend = TRUE,               # 打开共表达叠加
  # cols = c("red", "green"),   # EGF 用红色，VEGFA 用绿色
  pt.size.factor = 1.5
)
# 输出图
print(p)


gene <- "CD44"
p <- FeaturePlot(spatial_obj, features = gene, reduction = "umap",
                 pt.size = 0.5, order = TRUE) +  # order = TRUE 将高表达点置于上层
  ggtitle(paste("UMAP -", gene)) +
  theme(plot.title = element_text(hjust = 0.5))
print(p)
ggsave("CD44_spatial_UMAP.pdf", p,  width = 6, height = 5)


# 只显示高表达的 spot
# 不创建子集，直接高亮高表达细胞
gene <- "CD44"
spot_expression <- FetchData(spatial_obj, vars = gene)
expr_values <- spot_expression[[gene]]
threshold <- quantile(expr_values[expr_values > 0], 0.9, na.rm = TRUE)
high_cells <- rownames(spot_expression)[which(expr_values > threshold)]

p <- DimPlot(spatial_obj, reduction = "umap",
             cells.highlight = list(High = high_cells),
             cols.highlight = "red", cols = "grey80") +
  ggtitle(paste("UMAP -", gene, "(Top 10% expression highlighted)")) +
  theme(plot.title = element_text(hjust = 0.5))

ggsave(paste0(gene, "_UMAP_highlight.pdf"), p, width = 6, height = 5)
