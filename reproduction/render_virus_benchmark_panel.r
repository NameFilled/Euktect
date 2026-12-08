# Render the viral benchmark with its archived plot order and statistical protocol.
args <- commandArgs(trailingOnly = TRUE)
supplementary <- "--supplementary-layout" %in% args
args <- args[args != "--supplementary-layout"]
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_virus_benchmark_panel.r [--supplementary-layout] UPDATED_CSV NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))

tools <- c("Euktect", "ppr", "dvf", "vs2", "vb", "bertax", "sk", "vf", "vs")
labels <- c("Euktect", "PPR-Meta", "DeepVirFinder", "VirSorter2", "VIBRANT",
            "Bertax", "Seeker", "VirFinder", "VirSorter")
colors <- c("#32CD32", "#FF69B4", "#F4E6AA", "#5C5D9E", "#FF6347",
            "#FFAA22", "#4B0082", "#00CED1", "#95AAD3")
scores <- read.csv(args[1])
scores <- scores[scores$tool %in% tools, ]
stopifnot(nrow(scores) == 216L, setequal(scores$tool, tools),
          setequal(scores$biome, c("gut", "seawater", "soil")),
          !anyDuplicated(scores[c("tool", "biome", "pair_id")]),
          all(table(scores$tool, scores$biome) == 8L),
          all(is.finite(scores$f1_score)), all(scores$f1_score >= 0 & scores$f1_score <= 1))
scores$tool_index <- match(scores$tool, tools)
reference <- scores$f1_score[scores$tool == "Euktect"]
tests <- do.call(rbind, lapply(tools[-1], function(tool) {
  comparison <- scores$f1_score[scores$tool == tool]
  test <- wilcox.test(reference, comparison, paired = FALSE, exact = FALSE)
  p_rounded <- round(test$p.value, 4)
  data.frame(compared_tool = tool, p_value = test$p.value, legacy_rounded_p = p_rounded,
             cliffs_delta = unname(2 * test$statistic / (length(reference) * length(comparison)) - 1),
             label = as.character(cut(p_rounded, c(0, .001, .01, .05, Inf),
                                      labels = c("***", "**", "*", "ns"),
                                      right = FALSE, include.lowest = TRUE)))
}))
annotations <- tests[match(c("ppr", "dvf", "vs2"), tests$compared_tool), ]
annotations$left <- 1
annotations$right <- match(annotations$compared_tool, tools)
annotations$y <- c(0.975, 1.04, 1.105)

plot <- ggplot(scores, aes(tool_index, f1_score)) +
  geom_boxplot(aes(group = tool, fill = tool), width = 0.65, alpha = 0.72,
               outlier.shape = NA, linewidth = 0.35) +
  geom_point(aes(colour = biome), position = position_jitter(width = 0.19, height = 0, seed = 17),
             alpha = 0.82, size = 1.5) +
  scale_fill_manual(values = setNames(colors, tools), guide = "none") +
  scale_colour_manual(values = c(gut = "#E41A1C", seawater = "#377EB8", soil = "#AA7A38")) +
  scale_x_continuous(breaks = seq_along(tools), labels = labels, expand = expansion(add = 0.55)) +
  (if (supplementary) {
    scale_y_continuous(limits = c(0, 1.165), breaks = seq(0, 1, 0.25),
                       labels = scales::label_number(accuracy = 0.01), expand = expansion())
  } else {
    scale_y_continuous(breaks = seq(0, 1, 0.25), expand = expansion(mult = c(0.01, 0.04)))
  }) +
  geom_segment(data = annotations, aes(x = left, xend = right, y = y, yend = y),
               inherit.aes = FALSE, linewidth = 0.36) +
  geom_segment(data = annotations, aes(x = left, xend = left, y = y, yend = y - 0.019),
               inherit.aes = FALSE, linewidth = 0.36) +
  geom_segment(data = annotations, aes(x = right, xend = right, y = y, yend = y - 0.019),
               inherit.aes = FALSE, linewidth = 0.36) +
  geom_text(data = annotations, aes(x = (left + right) / 2, y = y, label = label),
            inherit.aes = FALSE, vjust = if (supplementary) -0.23 else -0.15,
            size = if (supplementary) 3.5 else 3,
            fontface = if (supplementary) "bold" else "plain") +
  labs(x = NULL, y = "F1 score", colour = "Biome") +
  theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        axis.text = element_text(colour = "black"),
        axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "bottom")

if (supplementary) {
  plot <- plot +
    guides(colour = guide_legend(nrow = 1, override.aes = list(size = 3, alpha = 1))) +
    theme(
      axis.title.y = element_text(colour = "black", face = "bold", size = 13),
      axis.text = element_text(colour = "black", face = "bold", size = 10.5),
      axis.text.x = element_text(angle = 38, hjust = 1, vjust = 1, margin = margin(t = 5)),
      legend.title = element_text(colour = "black", face = "bold", size = 11),
      legend.text = element_text(colour = "black", face = "bold", size = 10.5),
      legend.key.width = grid::unit(4.5, "mm"),
      legend.spacing.x = grid::unit(2, "mm"),
      legend.margin = margin(t = 6),
      plot.margin = margin(12, 12, 9, 10),
      panel.border = element_rect(colour = "#262626", linewidth = 0.6)
    )
}

if (!dir.create(args[2])) stop("Could not create output directory")
write.csv(tests, file.path(args[2], "wilcox_test_results.csv"), row.names = FALSE)
if (supplementary) {
  ggsave(file.path(args[2], "SupplementaryFig2.pdf"), plot,
         device = grDevices::cairo_pdf, width = 7.2, height = 4.8)
} else {
  ggsave(file.path(args[2], "Fig2h.pdf"), plot, device = "pdf", width = 8.1, height = 4.25)
}
