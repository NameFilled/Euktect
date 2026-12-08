# Render the fixed Extended Data Fig. 4 pathway rows for each cheese contrast.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(2L, 3L)) {
  stop("Usage: Rscript render_supp5.r kegg_plot_points.csv existing_output_directory [plot_receipt.json]")
}
suppressPackageStartupMessages(library(ggplot2))
if (length(args) == 3L) {
  note <- jsonlite::fromJSON(args[3])
  if (!identical(note$output_sha256, digest::digest(file = args[1], algo = "sha256"))) {
    stop("KEGG plot points differ from their preparation receipt")
  }
}

points <- read.csv(args[1], check.names = FALSE)
outputs <- c("CARR-CBRR" = "SupplementaryFig5.pdf")
stopifnot(setequal(unique(points$contrast), c("CARR-CBRR", "CARC-CBRC")),
          all(points$status %in% c("significant", "not_significant", "not_tested", "no_displayable_pathways")),
          !anyDuplicated(points[c("contrast", "pathway_id")]),
          dir.exists(args[2]))
stopifnot(sum(points$contrast == "CARR-CBRR" & points$status == "significant") == 10L,
          !any(points$contrast == "CARC-CBRC" & points$status == "significant"))
paths <- file.path(args[2], outputs)
if (any(file.exists(paths))) stop("Panel output already exists")

for (contrast in names(outputs)) {
  rows <- points[points$contrast == contrast, ]
  rows <- rows[order(rows$display_order), ]
  comparison <- sub("-", " vs ", contrast, fixed = TRUE)
  if (any(rows$status == "no_displayable_pathways")) {
    stopifnot(nrow(rows) == 1L, is.finite(rows$mapped_query_kos), rows$mapped_query_kos >= 0)
    plot <- ggplot() +
      annotate("text", x = 0, y = 0, label = "No pathways to display") +
      labs(title = sprintf("%s (%d mapped query KOs)", comparison, rows$mapped_query_kos)) +
      theme_void()
    ggsave(file.path(args[2], outputs[[contrast]]), plot, device = "pdf", width = 7, height = 5.3)
    next
  }
  significant <- rows[rows$status == "significant", ]
  absent <- rows[rows$status != "significant", ]
  denominator <- unique(rows$mapped_query_kos)
  stopifnot(length(denominator) == 1L, denominator >= 0, !anyDuplicated(rows$display_order),
            all(is.finite(significant$p_adjust)),
            all(significant$p_adjust >= 0 & significant$p_adjust <= 1),
            all(significant$gene_ratio > 0 & significant$gene_ratio <= 1))
  rows$label <- factor(rows$pathway_id, levels = rev(rows$pathway_id))
  significant$label <- factor(significant$pathway_id, levels = levels(rows$label))
  absent$label <- factor(absent$pathway_id, levels = levels(rows$label))
  x_label <- sprintf("%s\n(%d)", comparison, denominator)

  plot <- ggplot(rows, aes(x = x_label, y = label)) +
    geom_blank() +
    geom_point(data = significant, aes(size = gene_ratio, fill = p_adjust),
               shape = 21, stroke = 0.25) +
    geom_text(data = absent, label = "-", color = "grey55", size = 3.5) +
    scale_y_discrete(labels = setNames(rows$pathway, rows$pathway_id)) +
    scale_size_continuous(name = "GeneRatio", range = c(3, 8)) +
    scale_fill_gradient(name = "Adjusted p", low = "#D75B5B", high = "#437CAA") +
    guides(size = guide_legend(override.aes = list(fill = "white"))) +
    labs(title = "Functional enrichment of genes", x = NULL, y = NULL,
         caption = if (nrow(absent)) "-  No significant enrichment shown" else NULL) +
    theme_bw(base_size = 11) +
    theme(plot.title = element_text(hjust = 0.5),
          panel.grid.minor = element_blank(),
          axis.text.y = element_text(colour = "black"))
  ggsave(file.path(args[2], outputs[[contrast]]), plot,
         device = "pdf", width = 7, height = 5.3)
}
