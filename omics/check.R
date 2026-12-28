# This preflight only parses scripts and reports package availability.
files <- list.files("omics", pattern = "[.]R$", full.names = TRUE)
installed <- rownames(installed.packages())
for (file in files) {
  expr <- parse(file, encoding = "UTF-8")
  packages <- character()
  walk <- function(x) {
    if (is.call(x) && identical(x[[1]], as.name("library"))) {
      packages <<- c(packages, as.character(x[[2]]))
    }
    if (is.call(x) || is.expression(x)) {
      for (k in seq_along(x)) walk(x[[k]])
    }
  }
  walk(expr)
  absent <- setdiff(unique(packages), installed)
  cat(basename(file), "parsed.", if (length(absent)) paste("Missing:", paste(absent, collapse = ", ")) else "", "\n")
}
