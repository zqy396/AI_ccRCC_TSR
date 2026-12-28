# Gene-symbol preprocessing from the KIRC component of the bulk expression script.
# The input expression unit must be recorded by the analyst.
results_dir(project_path("results/bulk"))
counts <- read.delim(project_path("inputs/bulk/expression.tsv"), check.names = FALSE)
mapping <- read.delim(project_path("inputs/bulk/gene_map.tsv"), check.names = FALSE)
stopifnot("Ensembl_ID" %in% names(counts), all(c("id", "gene") %in% names(mapping)))
joined <- merge(mapping[, c("id", "gene")], counts, by.x = "id", by.y = "Ensembl_ID")
joined <- joined[!duplicated(joined$gene), , drop = FALSE]
rownames(joined) <- joined$gene
expression <- as.matrix(joined[, -c(1, 2), drop = FALSE])
stopifnot(nrow(expression) > 0L, ncol(expression) >= 10L, is.numeric(expression),
          all(is.finite(expression)))
keep <- rowSums(expression > 1) >= 10
saveRDS(t(expression[keep, , drop = FALSE]), "sample_by_gene.rds")
