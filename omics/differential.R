# Run through Rscript --vanilla omics/run.R differential <workspace> from the repository root.

library(Seurat)
library(CellChat)
library(ggplot2)
library(patchwork)
library(dplyr)

# 设置工作目录
results_dir(project_path("results/scrna/differential"))

# 读取数据
combined <- readRDS(project_path("results/scrna/Combined_manu_anno_with_malignant_cell_based_on_mark_genes.rds"))

#=============================================================================
# 第一步：添加分组信息
#=============================================================================

# 定义样本分组
sample_groups <- data.frame(
  sample = c("SampleA", "SampleB", "SampleC", "SampleD"),
  group = c("High", "High", "Low", "Low"),
  stringsAsFactors = FALSE
)

# 添加分组到 combined 对象
combined$group <- NA
for(i in 1:nrow(sample_groups)) {
  s <- sample_groups$sample[i]
  g <- sample_groups$group[i]
  combined$group[combined$sample == s] <- g
}

cat("分组分布:\n")
print(table(combined$sample, combined$group))
cat("\n各分组细胞数:\n")
print(table(combined$group))

#=============================================================================
# 第二步：按分组创建 CellChat 对象
#=============================================================================

# 定义分组
groups <- c("High", "Low")
cellchat_by_group <- list()

for(g in groups) {
  cat("\n========== 创建", g, "组 CellChat 对象 ==========\n")

  # 提取该分组的细胞
  cells_use <- WhichCells(combined, expression = group == g)
  sub_obj <- subset(combined, cells = cells_use)

  cat("  细胞数:", ncol(sub_obj), "\n")

  # 只保留细胞数量足够的细胞类型（至少10个细胞）
  cell_types_keep <- names(table(sub_obj$celltype)[table(sub_obj$celltype) >= 10])
  cat("  保留的细胞类型:", paste(cell_types_keep, collapse = ", "), "\n")

  if(length(cell_types_keep) > 1) {
    sub_obj_filtered <- subset(sub_obj, celltype %in% cell_types_keep)

    # 为细胞条码添加分组前缀，确保唯一性
    new_barcodes <- paste0(g, "_", colnames(sub_obj_filtered))
    sub_obj_filtered <- RenameCells(sub_obj_filtered, new.names = new_barcodes)

    # 创建 CellChat 对象
    data.sub <- GetAssayData(sub_obj_filtered, assay = "RNA", layer = "counts")
    meta.sub <- sub_obj_filtered@meta.data

    cellchat <- createCellChat(object = data.sub,
                               meta = meta.sub,
                               group.by = "celltype")

    # 添加数据库
    CellChatDB <- CellChatDB.human
    cellchat@DB <- CellChatDB

    # 预处理
    cellchat <- subsetData(cellchat)
    cellchat <- identifyOverExpressedGenes(cellchat)
    cellchat <- identifyOverExpressedInteractions(cellchat)

    # 计算通讯
    cellchat <- computeCommunProb(cellchat, raw.use = TRUE)
    cellchat <- filterCommunication(cellchat, min.cells = 5)
    cellchat <- computeCommunProbPathway(cellchat)
    cellchat <- aggregateNet(cellchat)

    cellchat_by_group[[g]] <- cellchat

    cat("  ✅ 创建成功\n")
    cat("  细胞类型数:", length(unique(cellchat@idents)), "\n")
    cat("  通路数:", length(cellchat@netP$pathways), "\n")
    cat("  通讯数量:", sum(cellchat@net$prob > 0, na.rm = TRUE), "\n")

  } else {
    cat("  ❌ 细胞类型不足，跳过\n")
    cellchat_by_group[[g]] <- NULL
  }
}

#=============================================================================
# 第三步：验证两个组都创建成功
#=============================================================================

cat("\n========== 验证结果 ==========\n")

if(!is.null(cellchat_by_group[["High"]]) && !is.null(cellchat_by_group[["Low"]])) {
  cat("✅ High 组创建成功\n")
  cat("  通路数:", length(cellchat_by_group[["High"]]@netP$pathways), "\n")
  cat("  细胞类型:", paste(levels(cellchat_by_group[["High"]]@idents), collapse = ", "), "\n")

  cat("\n✅ Low 组创建成功\n")
  cat("  通路数:", length(cellchat_by_group[["Low"]]@netP$pathways), "\n")
  cat("  细胞类型:", paste(levels(cellchat_by_group[["Low"]]@idents), collapse = ", "), "\n")
} else {
  cat("❌ 创建失败\n")
}

#=============================================================================
# 第四部分：比较分析 - High vs Low
#=============================================================================

# 提取对象
cellchat_high <- cellchat_by_group[["High"]]
cellchat_low <- cellchat_by_group[["Low"]]

# 1. 通路数量
n_path_high <- length(cellchat_high@netP$pathways)
n_path_low <- length(cellchat_low@netP$pathways)
cat("High 组通路数:", n_path_high, "\n")
cat("Low 组通路数:", n_path_low, "\n")

# 2. 通讯数量（非零通讯对的数量）
n_comm_high <- sum(cellchat_high@net$prob > 0, na.rm = TRUE)
n_comm_low <- sum(cellchat_low@net$prob > 0, na.rm = TRUE)
cat("High 组通讯对数:", n_comm_high, "\n")
cat("Low 组通讯对数:", n_comm_low, "\n")

# 3. 平均通讯强度（只考虑非零值）
mean_high <- mean(cellchat_high@net$prob[cellchat_high@net$prob > 0], na.rm = TRUE)
mean_low <- mean(cellchat_low@net$prob[cellchat_low@net$prob > 0], na.rm = TRUE)
cat("High 组平均强度:", mean_high, "\n")
cat("Low 组平均强度:", mean_low, "\n")

# 提取通路强度矩阵（三维数组：发送细胞 × 接收细胞 × 通路）
prob_high <- cellchat_high@netP$prob
prob_low <- cellchat_low@netP$prob

# 计算每个通路的平均强度（对所有细胞对取均值）
# 注意：如果 prob 是三维，取第三维的均值；如果是二维（可能只有一种细胞类型？），取列均值
if(length(dim(prob_high)) == 3) {
  pathway_mean_high <- apply(prob_high, 3, mean, na.rm = TRUE)
} else {
  pathway_mean_high <- colMeans(prob_high, na.rm = TRUE)
}

if(length(dim(prob_low)) == 3) {
  pathway_mean_low <- apply(prob_low, 3, mean, na.rm = TRUE)
} else {
  pathway_mean_low <- colMeans(prob_low, na.rm = TRUE)
}

# 转为数据框
pathway_df <- data.frame(
  pathway = names(pathway_mean_high),
  High = pathway_mean_high,
  Low = pathway_mean_low[names(pathway_mean_high)]
)
# 处理可能缺失的通路（High 有但 Low 无，或反之）
pathway_df$Low[is.na(pathway_df$Low)] <- 0

# 只保留两组都有的通路（也可保留特有通路，但比较时需注意）
common <- intersect(names(pathway_mean_high), names(pathway_mean_low))
pathway_df <- pathway_df[pathway_df$pathway %in% common, ]

# 按总强度排序，取前 20
pathway_df$total <- pathway_df$High + pathway_df$Low
pathway_df <- pathway_df[order(-pathway_df$total), ]
top20 <- head(pathway_df, 20)

# 长格式用于绘图
library(reshape2)
top20_melt <- melt(top20[, c("pathway", "High", "Low")], id.vars = "pathway")

library(ggplot2)
p_bar <- ggplot(top20_melt, aes(x = reorder(pathway, -value), y = value, fill = variable)) +
  geom_bar(stat = "identity", position = "dodge") +
  coord_flip() +
  labs(x = "Pathway", y = "Mean Communication Strength",
       title = "Top 20 Pathways: High vs Low") +
  scale_fill_manual(values = c("High" = "#E41A1C", "Low" = "#377EB8")) +
  theme_minimal() +
  theme(axis.text.y = element_text(size = 8))

ggsave("Pathway_strength_barplot.pdf", p_bar, width = 10, height = 8)

p_bubble <- ggplot(top20_melt, aes(x = variable, y = pathway, size = value, color = value)) +
  geom_point(alpha = 0.8) +
  scale_color_gradient(low = "blue", high = "red") +
  labs(x = "Group", y = "", title = "Top 20 Pathways: High vs Low") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("Pathway_strength_bubble.pdf", p_bubble, width = 8, height = 10)

# 举例：SPP1, COLLAGEN, VEGF, TGFb, Integrin 等
key_pathways <- intersect(common, c("SPP1", "COLLAGEN", "VEGF", "TGFb", "INTEGRIN", "FOCAL ADHESION"))
key_df <- pathway_df[pathway_df$pathway %in% key_pathways, ]

key_melt <- melt(key_df[, c("pathway", "High", "Low")], id.vars = "pathway")
p_key <- ggplot(key_melt, aes(x = pathway, y = value, fill = variable)) +
  geom_bar(stat = "identity", position = "dodge") +
  labs(y = "Mean Strength", title = "Key Pathway Strength") +
  scale_fill_manual(values = c("High" = "#E41A1C", "Low" = "#377EB8")) +
  theme_minimal()
ggsave("Key_pathways.pdf", p_key, width = 6, height = 4)


#=============================================================================
# 第三部分：差异表达基因分析（High组 vs Low组）
#=============================================================================

cat("\n\n========== 差异表达基因分析 ==========\n")

# 3.1 按细胞类型分别比较High组和Low组
cell_types_list <- unique(combined$celltype)
cell_types <- cell_types[!is.na(cell_types)]

degs_by_celltype <- list()

for(ct in cell_types_list) {
  cat("\n分析细胞类型:", ct, "\n")

  # 提取该细胞类型的细胞
  cells_ct <- WhichCells(combined, expression = celltype == ct)
  if(length(cells_ct) < 10) {
    cat("  细胞数量不足，跳过\n")
    next
  }

  sub_obj <- subset(combined, cells = cells_ct)

  # 确保High组和Low组都有足够细胞
  high_cells <- WhichCells(sub_obj, expression = group == "High")
  low_cells <- WhichCells(sub_obj, expression = group == "Low")

  if(length(high_cells) < 5 | length(low_cells) < 5) {
    cat("  细胞数量不足: High=", length(high_cells), ", Low=", length(low_cells), "\n")
    next
  }

  # 设置分组
  sub_obj$group <- factor(sub_obj$group, levels = c("Low", "High"))
  Idents(sub_obj) <- "group"

  # 找差异基因
  degs <- FindMarkers(sub_obj,
                      ident.1 = "High",
                      ident.2 = "Low",
                      logfc.threshold = 0.25,
                      min.pct = 0.1,
                      test.use = "wilcox")

  # 筛选显著差异基因
  degs_sig <- degs %>%
    filter(p_val_adj < 0.05, abs(avg_log2FC) > 0.5) %>%
    arrange(desc(avg_log2FC))

  if(nrow(degs_sig) > 0) {
    degs_by_celltype[[ct]] <- degs_sig
    cat("  找到", nrow(degs_sig), "个显著差异基因\n")
  } else {
    cat("  无显著差异基因\n")
  }
}

# 3.2 保存差异表达基因结果
saveRDS(degs_by_celltype, "DEGs_High_vs_Low_by_celltype.rds")

for (celltype in names(degs_by_celltype)) {
  df <- degs_by_celltype[[celltype]]

  write.csv(
    df,
    file = paste0("DEGs_", celltype, "_High_vs_Low.csv"),
    row.names = TRUE
  )
}

# 3.3 可视化：火山图（以恶性细胞为例）
if("Neoplastic epi" %in% names(degs_by_celltype)) {
  degs_malignant <- degs_by_celltype[["Neoplastic epi"]]

  # 添加显著标记
  degs_malignant$significance <- "Not Significant"
  degs_malignant$significance[degs_malignant$p_val_adj < 0.05 & degs_malignant$avg_log2FC > 0.5] <- "Up in High"
  degs_malignant$significance[degs_malignant$p_val_adj < 0.05 & degs_malignant$avg_log2FC < -0.5] <- "Down in High"

  # 火山图
  p_volcano <- ggplot(degs_malignant, aes(x = avg_log2FC, y = -log10(p_val_adj), color = significance)) +
    geom_point(alpha = 0.6, size = 0.8) +
    scale_color_manual(values = c("Up in High" = "red", "Down in High" = "blue", "Not Significant" = "grey")) +
    geom_vline(xintercept = c(-0.5, 0.5), linetype = "dashed", alpha = 0.5) +
    geom_hline(yintercept = -log10(0.05), linetype = "dashed", alpha = 0.5) +
    labs(x = "Log2 Fold Change (High/Low)",
         y = "-Log10 Adjusted P-value",
         title = "DEGs in Malignant Cells: High vs Low") +
    theme_minimal() +
    theme(legend.position = "bottom")

  ggsave("01_Volcano_plot_Malignant.pdf", p_volcano, width = 8, height = 6)
  print(p_volcano)
}

# 3.4 热图展示Top差异基因
if("Neoplastic epi" %in% names(degs_by_celltype)) {
  top_genes <- head(rownames(degs_by_celltype[["Neoplastic epi"]]), 30)

  # 提取表达矩阵
  malignant_cells <- subset(combined, celltype_final == "Neoplastic epi")
  expr_matrix <- GetAssayData(malignant_cells, slot = "data")[top_genes, ]

  # 按分组排序
  sample_order <- order(malignant_cells$group)
  annotation_col <- data.frame(Group = malignant_cells$group)
  rownames(annotation_col) <- colnames(malignant_cells)

  p_heatmap <- pheatmap(as.matrix(expr_matrix[, sample_order]),
                        show_colnames = FALSE,
                        annotation_col = annotation_col,
                        cluster_rows = TRUE,
                        cluster_cols = FALSE,
                        main = "Top 30 DEGs in Malignant Cells",
                        color = colorRampPalette(c("blue", "white", "red"))(100))

  ggsave("02_Heatmap_Top_DEGs.pdf", p_heatmap, width = 10, height = 8)
}


#=============================================================================
# 从 DEGs 文件进行 GO 和 KEGG 富集分析
#=============================================================================

library(clusterProfiler)
library(org.Hs.eg.db)
library(ggplot2)
library(RColorBrewer)
library(scales)

# 读取数据
# degs_by_celltype <- readRDS("DEGs_High_vs_Low_by_celltype.rds")

# 选择恶性上皮细胞（根据实际名称修改）
# Neoplastic epi
# Fibroblasts
malignant_name <- names(degs_by_celltype)[grepl("Fibroblasts", names(degs_by_celltype))][1]
degs <- degs_by_celltype[[malignant_name]]

# 添加基因名列（从行名提取）
degs$gene <- rownames(degs)

# 提取上下调基因
up_genes <- degs %>% filter(avg_log2FC > 0) %>% pull(gene)
down_genes <- degs %>% filter(avg_log2FC < 0) %>% pull(gene)

cat("上调:", length(up_genes), "下调:", length(down_genes), "\n")

# ID转换
convert <- function(genes) {
  bitr(genes, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db, drop = TRUE)$ENTREZID
}

# GO 富集分析
#=============================================================================
# GO 富集分析：BP + MF + CC 合并绘图
#=============================================================================

run_go_combined <- function(genes, direction) {
  if(length(genes) < 5) {
    cat(direction, "基因不足5个，跳过\n")
    return(NULL)
  }

  # 转换ID
  entrez <- convert(genes)
  if(is.null(entrez) || length(entrez) < 5) {
    cat(direction, "转换后基因不足5个，跳过\n")
    return(NULL)
  }

  # 分别分析 BP、MF、CC
  go_bp <- enrichGO(entrez, OrgDb = org.Hs.eg.db, ont = "BP", pvalueCutoff = 0.05)
  go_mf <- enrichGO(entrez, OrgDb = org.Hs.eg.db, ont = "MF", pvalueCutoff = 0.05)
  go_cc <- enrichGO(entrez, OrgDb = org.Hs.eg.db, ont = "CC", pvalueCutoff = 0.05)

  # 添加分类标签
  add_ontology <- function(go, ont) {
    if(!is.null(go) && nrow(go) > 0) {
      df <- as.data.frame(go)
      df$Ontology <- ont
      return(df)
    }
    return(NULL)
  }

  # 合并三个结果
  combined <- rbind(add_ontology(go_bp, "BP"),
                    add_ontology(go_mf, "MF"),
                    add_ontology(go_cc, "CC"))

  if(is.null(combined) || nrow(combined) == 0) {
    cat(direction, "无显著富集\n")
    return(NULL)
  }

  # 保存完整结果
  write.csv(combined, paste0("GO_", direction, "_Malignant_all.csv"), row.names = FALSE)

  # 每类取前10个条目
  top_combined <- combined %>%
    group_by(Ontology) %>%
    arrange(p.adjust) %>%
    slice_head(n = 10) %>%
    ungroup()

  # 绘制气泡图（三合一）
  p <- ggplot(top_combined, aes(x = Count, y = reorder(Description, Count),
                                size = Count, color = p.adjust)) +
    geom_point(alpha = 0.85, stroke = 0.3) +

    # 颜色渐变（修复后的图例标签）
    scale_color_gradientn(
      colors = c("#E41A1C", "#F39C12", "#2C3E50", "#1F618D"),
      trans = "log10",
      name = bquote(italic(p) ~ ".adjust"),  # 修复：斜体 p 后跟 .adjust
      breaks = c(1e-20, 1e-15, 1e-10, 1e-5),
      labels = c("1e-20", "1e-15", "1e-10", "1e-5")
    ) +

    # 点大小范围
    scale_size_continuous(
      range = c(2, 8),
      name = "Gene Count"
    ) +

    # 分面设置
    facet_grid(Ontology ~ .,
               scales = "free_y",
               space = "free",
               labeller = labeller(Ontology = c(
                 "BP" = "Biological Process",
                 "CC" = "Cellular Component",
                 "MF" = "Molecular Function"
               ))) +

    # 标签设置
    labs(
      x = "Gene Count",
      y = "",
      title = paste("GO Enrichment:", direction, "Genes in High Group"),
      subtitle = "Top 10 terms per ontology",
      caption = "p.adjust: BH corrected p-value"
    ) +

    # 主题美化
    theme_bw() +
    theme(
      strip.text = element_text(face = "bold", size = 12, color = "white"),
      strip.background = element_rect(fill = "#2C3E50", color = NA),
      axis.text.y = element_text(size = 9, color = "black", hjust = 0),
      axis.text.x = element_text(size = 9, color = "black"),
      axis.title.x = element_text(face = "bold", size = 11, margin = margin(t = 10)),
      axis.ticks = element_line(color = "gray70"),
      axis.line = element_line(color = "gray50"),
      plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
      plot.subtitle = element_text(size = 10, hjust = 0.5, color = "gray40"),
      plot.caption = element_text(size = 8, color = "gray50", hjust = 1),
      legend.position = "right",
      legend.title = element_text(face = "bold", size = 9),
      legend.text = element_text(size = 8),
      legend.key.size = unit(0.5, "cm"),
      legend.background = element_rect(fill = "white", color = "gray90"),
      panel.grid.major = element_line(color = "gray90", linewidth = 0.3),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "gray70", fill = NA),
      plot.margin = margin(20, 20, 20, 20)
    )

  # 保存图片
  pdf(paste0("GO_", direction, "_Combined.pdf"), width = 10, height = 12)
  print(p)
  dev.off()

  cat(direction, "完成！BP:", nrow(go_bp), "MF:", nrow(go_mf), "CC:", nrow(go_cc), "\n")

  return(list(BP = go_bp, MF = go_mf, CC = go_cc))
}

# KEGG 富集分析
run_kegg <- function(genes, direction) {
  if(length(genes) < 5) return(NULL)
  entrez <- convert(genes)
  kegg <- enrichKEGG(entrez, organism = "hsa", pvalueCutoff = 0.05)
  if(!is.null(kegg) && nrow(kegg) > 0) {
    write.csv(as.data.frame(kegg), paste0("KEGG_", direction, "_Malignant.csv"), row.names = FALSE)
    pdf(paste0("KEGG_", direction, "_Bubble.pdf"), width = 8, height = 8)
    print(dotplot(kegg, showCategory = 15, title = paste("KEGG:", direction, "in High Group")))
    dev.off()
  }
  return(kegg)
}

# 运行分析
go_results_up <- run_go_combined(up_genes, "Upregulated")
go_results_down <- run_go_combined(down_genes, "Downregulated")


run_kegg(up_genes, "Upregulated")
run_kegg(down_genes, "Downregulated")

cat("完成！\n")
