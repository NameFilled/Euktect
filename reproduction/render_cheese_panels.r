# Render Fig. 5g and Fig. 5h from prepare_cheese_panels.py outputs.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_cheese_panels.r VERIFIED_CHEESE_TABLES NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))
abundance <- read.csv(file.path(args[1], "cheese_abundance.csv"))
top <- read.csv(file.path(args[1], "top5_annotation.csv"))
groups <- c("cheese_before_ripening;rind", "cheese_after_ripening;rind",
            "cheese_before_ripening;core", "cheese_after_ripening;core")
labels <- c("Before ripening\nRind", "After ripening\nRind",
            "Before ripening\nCore", "After ripening\nCore")
if (nrow(abundance) != 52L || anyDuplicated(abundance$run_accession) ||
    !setequal(abundance$subtype, groups) || any(!is.finite(abundance$Abundance)) ||
    any(abundance$Abundance < 0 | abundance$Abundance > 1) ||
    any(abundance$Total_Reads <= 0) ||
    any(abs(abundance$Abundance - abundance$Reads_Mapped / abundance$Total_Reads) > 5.00001e-9)) {
  stop("Expected the complete 52-sample cheese abundance table")
}
if (nrow(top) != 5L || anyDuplicated(top$accession) ||
    any(!top$accession %in% abundance$run_accession) ||
    any(top$subtype != abundance$subtype[match(top$accession, abundance$run_accession)]) ||
    any(!is.finite(as.matrix(top[c("annot_seq", "unannot_seq_num", "seq_num")]))) ||
    any(top$annot_seq < 0 | top$unannot_seq_num < 0) ||
    any(top$annot_seq + top$unannot_seq_num != top$seq_num) ||
    !identical(top$seq_num, sort(top$seq_num, decreasing = TRUE))) {
  stop("Expected the ranked, count-conserving top five annotation rows")
}
abundance$subtype <- factor(abundance$subtype, levels = groups, labels = labels)
palette_fill <- setNames(c("#B6FF00", "#FF6D00", "#FFDB00", "#FF0000"), labels)
palette_point <- setNames(c("#7DA900", "#A64700", "#B09700", "#AB0000"), labels)
g <- ggplot(abundance, aes(subtype, Abundance, fill = subtype)) +
  geom_violin(alpha = 0.4, linewidth = 0.2) +
  geom_boxplot(width = 0.16, alpha = 0.8, outlier.shape = NA, linewidth = 0.35) +
  geom_point(aes(colour = subtype), position = position_jitter(width = 0.18, height = 0, seed = 17),
             size = 1.65) +
  scale_fill_manual(values = palette_fill, guide = "none") +
  scale_colour_manual(values = palette_point, guide = "none") +
  labs(x = "Cheese sampling group", y = "Estimated Candida abundance") +
  theme_bw(base_size = 9) + theme(panel.grid.major.x = element_blank())

sequence_types <- c("Kraken2 annotated", "Unclassified")
annotations <- data.frame(accession = factor(rep(top$accession, 2), levels = rev(top$accession)),
                          category = factor(rep(sequence_types, each = 5), levels = sequence_types),
                          count = c(top$annot_seq, top$unannot_seq_num))
h <- ggplot(annotations, aes(count, accession, fill = category)) +
  geom_col(width = 0.7, position = position_stack(reverse = TRUE)) +
  scale_fill_manual(values = setNames(c("#C25757", "#818689"), sequence_types), name = NULL) +
  scale_x_continuous(position = "top", expand = expansion(mult = c(0, 0.035))) +
  labs(x = "Sequence count", y = NULL) +
  theme_bw(base_size = 9) +
  theme(panel.grid.major.y = element_blank(), legend.position = "bottom")

if (!dir.create(args[2])) stop("Could not create the new plot directory")
ggsave(file.path(args[2], "Fig5g.pdf"), g, width = 5.4, height = 4.4)
ggsave(file.path(args[2], "Fig5h.pdf"), h, width = 5.4, height = 3.6)
built <- ggplot_build(h)$data[[1]]
write.csv(built[, c("y", "xmin", "xmax", "fill")],
          file.path(args[2], "Fig5h_stack_geometry.csv"), row.names = FALSE)
