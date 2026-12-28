# Run through Rscript --vanilla omics/run.R cellchat <workspace> from the repository root.
library(Seurat)
library(dplyr)
library(ggplot2)
library(patchwork)
library(harmony)
library(clustree)

results_dir(project_path("results/scrna"))

combined <- readRDS(project_path("results/scrna/Combined_manu_anno_with_malignant_cell_based_on_mark_genes.rds"))

Idents(combined) <- "celltype"

# 注释后的UMAP
annotated_umap <- DimPlot(combined,
                          reduction = "umap_harmony",
                          group.by = "celltype",
                          label = TRUE,
                          repel = TRUE) +
  ggtitle("Cell Type Annotation") +
  theme(legend.position = "none")

ggsave("08_Annotated_UMAP.pdf", annotated_umap, width = 12, height = 10)


p1 <- FeaturePlot(combined, features = "CD44", reduction = "umap_harmony",
                  order = TRUE) +
  scale_color_gradientn(colors = c("lightgrey", "blue", "red")) +
  ggtitle("CD44 Expression")
p1
ggsave("CD44.pdf", p1, width = 12, height = 10)


#========================== 细胞通讯分析 ==========================
library(tidyverse)
library(CellChat)
library(patchwork)
library(ggalluvial)
library(NMF)
library(ComplexHeatmap)
# 设置输出目录
results_dir(project_path("results/scrna/CellCommunication"))

#========================== 1. CellChat分析 ==========================

# 1.1 准备数据
# 提取counts矩阵和metadata
data.input <- GetAssayData(combined, assay = "RNA", layer = "counts")  # 原始counts
meta <- combined@meta.data

# 1.2 创建CellChat对象
cellchat <- createCellChat(object = data.input,
                           meta = meta,
                           group.by = "celltype")

# 1.3 加载配体-受体数据库
CellChatDB <- CellChatDB.human  # 人类数据库
# CellChatDB <- CellChatDB.mouse # 如果是小鼠数据

# 查看数据库内容
p <- showDatabaseCategory(CellChatDB)
ggsave("Human_配体-受体数据库.pdf", p, width = 8, height = 6)


# 使用全部数据库（包括Secreted Signaling, ECM-Receptor, Cell-Cell Contact）
CellChatDB.use <- CellChatDB  # 默认使用全部
cellchat@DB <- CellChatDB.use

# 1.4 预处理数据
# 识别过表达基因
cellchat <- subsetData(cellchat)  # 为了节省内存，只保留配体-受体相关的基因
# future::plan("multisession", workers = 4)  # 并行计算

# 识别过表达的配体/受体
cellchat <- identifyOverExpressedGenes(cellchat)
cellchat <- identifyOverExpressedInteractions(cellchat)

# 1.5 推断通讯网络
# 将基因投影到蛋白互作网络
# cellchat <- projectData(cellchat, PPI.human)

# 计算通讯概率
cellchat <- computeCommunProb(cellchat,
                              type = "triMean",  # 通讯概率计算方法
                              population.size = TRUE)  # 考虑细胞群大小

# 过滤低质量通讯
cellchat <- filterCommunication(cellchat, min.cells = 10)

# 1.6 提取通讯结果
# 获取所有推断的细胞通讯
df.net <- subsetCommunication(cellchat)
write.csv(df.net, "01_CellChat_all_interactions.csv", row.names = FALSE)

# 获取特定信号通路的通讯
df.pathway <- subsetCommunication(cellchat, slot.name = "netP")
write.csv(df.pathway, "02_CellChat_pathway_interactions.csv", row.names = FALSE)

# ===== 提取所有三个级别的通讯结果 =====
cat("=== Extracting CellChat Communication Results ===\n")
# 配体-受体级别
df_net <- subsetCommunication(cellchat, slot.name = "net")
cat("✓ net (LR pairs):", nrow(df_net), "rows\n")
# 通路级别
df_netP <- subsetCommunication(cellchat, slot.name = "netP")
cat("✓ netP (pathways):", nrow(df_netP), "rows\n")
# 完整级别（配体-受体 + 通路）
df_netPP <- subsetCommunication(cellchat, slot.name = "netPP")
cat("✓ netPP (LR + pathway):", nrow(df_netPP), "rows\n")
# ===== 创建输出目录 =====
output_dir <- "cellchat_results"
if(!dir.exists(output_dir)) {
  dir.create(output_dir)
  cat("✓ Created directory:", output_dir, "\n")
}
# ===== 保存为 CSV 文件 =====
cat("\n=== Saving to CSV files ===\n")
# 保存 net (配体-受体级别)
write.csv(df_net,
          file = file.path(output_dir, "cellchat_net_LR_pairs.csv"),
          row.names = FALSE)
cat("✓ Saved: cellchat_net_LR_pairs.csv\n")
# 保存 netP (通路级别)
write.csv(df_netP,
          file = file.path(output_dir, "cellchat_netP_pathways.csv"),
          row.names = FALSE)
cat("✓ Saved: cellchat_netP_pathways.csv\n")
# 保存 netPP (完整级别)
write.csv(df_netPP,
          file = file.path(output_dir, "cellchat_netPP_full.csv"),
          row.names = FALSE)
cat("✓ Saved: cellchat_netPP_full.csv\n")

# 1.7 计算通路层面的通讯
cellchat <- computeCommunProbPathway(cellchat)

# 1.8 计算聚集通讯网络
cellchat <- aggregateNet(cellchat)
results_dir(project_path("results/scrna/CellCommunication"))
saveRDS(cellchat, file = "cellchat_result.rds")
cellchat <- readRDS(project_path("results/scrna/CellCommunication/cellchat_result.rds"))

# 1.9 可视化通讯网络
# 整体通讯网络图
groupSize <- as.numeric(table(cellchat@idents))
par(mfrow = c(1,2), xpd=TRUE)
netVisual_circle(cellchat@net$count,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge= TRUE,
                 title.name = "Number of interactions")
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge= TRUE,
                 title.name = "Interaction weights")

# 保存网络图
pdf("03_CellChat_overall_network.pdf", width = 12, height = 6)
par(mfrow = c(1,2), xpd=TRUE)
netVisual_circle(cellchat@net$count, vertex.weight = groupSize, weight.scale = TRUE, label.edge= FALSE, title.name = "Number of interactions")
netVisual_circle(cellchat@net$weight, vertex.weight = groupSize, weight.scale = TRUE, label.edge= FALSE, title.name = "Interaction weights")
dev.off()

# 1.10 矩阵热图展示通讯强度
mat <- cellchat@net$weight
par(mfrow = c(1,1))
pdf("04_CellChat_heatmap.pdf", width = 10, height = 8)
netVisual_heatmap(cellchat, measure = "weight", color.heatmap = "Reds")
dev.off()

# 1.11 特定细胞类型的通讯网络
# 定义所有细胞类型
all_celltypes <- c("Neoplastic epi", "Non neoplastic epi", "T_Cells", "B_Cells",
                   "Myeloid", "Endothelial", "Fibroblasts", "Mast cells")

# 定义感兴趣的目标细胞（TME 细胞）
tme_cells <- c("T_Cells", "B_Cells", "Myeloid", "Endothelial", "Fibroblasts", "Mast cells")

# 定义免疫细胞
immune_cells <- c("T_Cells", "B_Cells", "Myeloid", "Mast cells")

# 定义基质细胞
stromal_cells <- c("Endothelial", "Fibroblasts")


# 创建输出目录
if(!dir.exists("CellChat_plots")) dir.create("CellChat_plots")

# ===== 1. Malignant 细胞与 TME 的通讯 =====
# Malignant -> 所有 TME 细胞
pdf("CellChat_plots/01_Malignant_to_all_TME.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Neoplastic epi",
                 targets.use = tme_cells,
                 title.name = "Malignant cell signaling to TME")
dev.off()

# Malignant -> 免疫细胞
pdf("CellChat_plots/02_Malignant_to_immune_cells.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Neoplastic epi",
                 targets.use = immune_cells,
                 title.name = "Malignant cell signaling to immune cells")
dev.off()

# Malignant -> 基质细胞
pdf("CellChat_plots/03_Malignant_to_stromal_cells.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Neoplastic epi",
                 targets.use = stromal_cells,
                 title.name = "Malignant cell signaling to stromal cells")
dev.off()


# ===== 2. TME 细胞 -> Malignant 的通讯 =====
# T细胞 -> Malignant
pdf("CellChat_plots/04_T_Cells_to_Malignant.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "T_Cells",
                 targets.use = "Neoplastic epi",
                 title.name = "T cell signaling to Malignant cells")
dev.off()

# 髓系细胞 -> Malignant
pdf("CellChat_plots/05_Myeloid_to_Malignant.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Myeloid",
                 targets.use = "Neoplastic epi",
                 title.name = "Myeloid cell signaling to Malignant cells")
dev.off()

# 成纤维细胞 -> Malignant
pdf("CellChat_plots/06_Fibroblasts_to_Malignant.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Fibroblasts",
                 targets.use = "Neoplastic epi",
                 title.name = "Fibroblast signaling to Malignant cells")
dev.off()

# 所有 TME 细胞 -> Malignant
pdf("CellChat_plots/07_TME_to_Malignant.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = tme_cells,
                 targets.use = "Neoplastic epi",
                 title.name = "TME cell signaling to Malignant cells")
dev.off()


# ===== 3. 对比恶性细胞和良性上皮细胞的通讯 =====
# 良性上皮细胞 -> TME
pdf("CellChat_plots/08_Benign_to_TME.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Non neoplastic epi",
                 targets.use = tme_cells,
                 title.name = "Benign epithelial signaling to TME")
dev.off()

# 恶性细胞 -> TME (对比用)
pdf("CellChat_plots/09_Malignant_to_TME.pdf", width = 10, height = 8)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Neoplastic epi",
                 targets.use = tme_cells,
                 title.name = "Malignant cell signaling to TME")
dev.off()


# ===== 4. 成纤维细胞-恶性细胞相互作用 =====
# 成纤维细胞 <-> 恶性细胞
pdf("CellChat_plots/10_Fibroblasts_Malignant_communication.pdf", width = 10, height = 8)
par(mfrow = c(1,2), xpd = TRUE)
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Fibroblasts",
                 targets.use = "Neoplastic epi",
                 title.name = "Fibroblasts -> Neoplastic epi")
netVisual_circle(cellchat@net$weight,
                 vertex.weight = groupSize,
                 weight.scale = TRUE,
                 label.edge = FALSE,
                 sources.use = "Neoplastic epi",
                 targets.use = "Fibroblasts",
                 title.name = "Neoplastic epi -> Fibroblasts")
dev.off()


# ===== 气泡图：恶性细胞对 TME 的信号 =====

# 1. 恶性细胞 -> 所有 TME 细胞
pdf("CellChat_plots/11_Bubble_Malignant_to_all_TME.pdf", width = 8, height = 10)
netVisual_bubble(cellchat,
                 sources.use = "Neoplastic epi",
                 targets.use = tme_cells,
                 remove.isolate = FALSE,
                 title.name = "Malignant cell signaling to TME") +
  ggtitle("Malignant Cell Signaling to Tumor Microenvironment")
dev.off()

# 2. 恶性细胞 -> 免疫细胞
pdf("CellChat_plots/12_Bubble_Malignant_to_immune.pdf", width = 8, height = 10)
netVisual_bubble(cellchat,
                 sources.use = "Neoplastic epi",
                 targets.use = immune_cells,
                 remove.isolate = FALSE) +
  ggtitle("Malignant Cell Signaling to Immune Cells")
dev.off()

# 3. 恶性细胞 -> 基质细胞
pdf("CellChat_plots/13_Bubble_Malignant_to_stromal.pdf", width = 8, height = 10)
netVisual_bubble(cellchat,
                 sources.use = "Neoplastic epi",
                 targets.use = stromal_cells,
                 remove.isolate = FALSE) +
  ggtitle("Malignant Cell Signaling to Stromal Cells")
dev.off()

# 4. 对比：恶性细胞 vs 良性上皮细胞 -> T细胞
pdf("CellChat_plots/14_Bubble_Malignant_vs_Benign_to_Tcells.pdf", width = 8, height = 12)
netVisual_bubble(cellchat,
                 sources.use = c("Neoplastic epi", "Non neoplastic epi"),
                 targets.use = "T_Cells",
                 remove.isolate = FALSE,
                 title.name = "Epithelial to T cell signaling") +
  ggtitle("Neoplastic vs Non neoplastic Epithelial Signaling to T Cells")
dev.off()

# 5. 对比：恶性细胞 vs 良性上皮细胞 -> 髓系细胞
pdf("CellChat_plots/15_Bubble_Malignant_vs_Benign_to_Myeloid.pdf", width = 8, height = 12)
netVisual_bubble(cellchat,
                 sources.use = c("Neoplastic epi", "Non neoplastic epi"),
                 targets.use = "Myeloid",
                 remove.isolate = FALSE) +
  ggtitle("Neoplastic vs Non neoplastic Epithelial Signaling to Myeloid Cells")
dev.off()

# 6. 双向通讯：恶性细胞 <-> 成纤维细胞
pdf("CellChat_plots/16_Bubble_Malignant_Fibroblasts_bidirectional.pdf", width = 8, height = 15)
netVisual_bubble(cellchat,
                 sources.use = c("Neoplastic epi", "Fibroblasts"),
                 targets.use = c("Neoplastic epi", "Fibroblasts"),
                 remove.isolate = FALSE) +
  ggtitle("Malignant-Fibroblast Bidirectional Signaling")
dev.off()


# 1.13 信号通路分析
# 计算各信号通路的贡献
cellchat <- netAnalysis_computeCentrality(cellchat, slot.name = "netP")

# 热图展示信号通路
pdf("07_CellChat_pathway_heatmap.pdf", width = 12, height = 15)
netAnalysis_signalingRole_heatmap(cellchat,
                                  pattern = "outgoing",  # 传出信号
                                  width = 10, height = 20)
dev.off()

pdf("08_CellChat_incoming_pathway_heatmap.pdf", width = 12, height = 15)
netAnalysis_signalingRole_heatmap(cellchat,
                                  pattern = "incoming",  # 传入信号
                                  width = 10, height = 20)
dev.off()

# 1.14 信号网络模式识别
# ===== 1.14 信号网络模式识别 =====
# 1. 确定最佳 K 值（发送模式和接收模式）
P1 <- selectK(cellchat, pattern = "outgoing")
P2 <- selectK(cellchat, pattern = "incoming")

ggsave("09_确定最佳 K 值_发送模式.pdf", P1, width = 10, height = 5)
ggsave("09_确定最佳 K 值_接收模式.pdf", P2, width = 10, height = 5)


# 根据碎石图选择最佳K值
# 假设 outgoing 选择 K=5, incoming 选择 K=4
nPatterns_out <- 4   # outgoing 的最佳 K 值
nPatterns_in <- 4    # incoming 的最佳 K 值

# 2. 识别发送模式（Outgoing Patterns）
cellchat <- identifyCommunicationPatterns(cellchat,
                                          pattern = "outgoing",
                                          k = nPatterns_out,
                                          height = 5)

# 3. 识别接收模式（Incoming Patterns）
cellchat <- identifyCommunicationPatterns(cellchat,
                                          pattern = "incoming",
                                          k = nPatterns_in,
                                          height = 5)

# 4. 可视化发送模式（河流图）
pdf("09_CellChat_river_outgoing.pdf", width = 12, height = 10)
netAnalysis_river(cellchat, pattern = "outgoing")
dev.off()

# 5. 可视化接收模式（河流图）
pdf("09_CellChat_river_incoming.pdf", width = 12, height = 10)
netAnalysis_river(cellchat, pattern = "incoming")
dev.off()

P1 <- selectK(cellchat, pattern = "outgoing")
P2 <- selectK(cellchat, pattern = "incoming")

# 根据碎石图选择最佳K值，假设选择K=5
nPatterns <- 5
cellchat <- identifyCommunicationPatterns(cellchat,
                                          pattern = "outgoing",
                                          k = nPatterns,
                                          height = 5)

# 河流图展示模式
pdf("09_CellChat_river_outgoing.pdf", width = 12, height = 10)
netAnalysis_river(cellchat, pattern = "outgoing")
dev.off()


# 1.15 保存CellChat对象
saveRDS(cellchat, file = "cellchat_result.rds")
