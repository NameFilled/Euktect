# Render matched Fig. 2g and Fig. 2h benchmark panels from verified group summaries.
args <- commandArgs(trailingOnly = TRUE)
paper_layout <- "--paper-layout" %in% args
if (paper_layout) args <- args[args != "--paper-layout"]
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_testset_panels.r PANEL_SCORES_CSV NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))

methods <- c("Tiara", "EukRep", "Bertax", "Euktect (500 bp)", "Euktect (1000 bp)", "Euktect (1500 bp)")
titles <- c(g = "Test set", h = "Leaveout test set")
palette <- setNames(c("#FF5316", "#548DB7", "#FFAD17", "#A6E58D", "#44CC36", "#23862E"), methods)
scores <- read.csv(args[1])
stopifnot(nrow(scores) == 36L, setequal(scores$panel, names(titles)),
          setequal(scores$fragment_bp, c(500, 1000, 1500)), setequal(scores$method, methods),
          !anyDuplicated(scores[c("panel", "fragment_bp", "method")]),
          all(scores$records == 20000L),
          all(is.finite(scores$group_mean_F1)), all(scores$group_mean_F1 >= 0 & scores$group_mean_F1 <= 1),
          all(is.finite(scores$group_SD_F1)), all(scores$group_SD_F1 >= 0))
scores$method_index <- match(scores$method, methods)
scores$length <- factor(scores$fragment_bp, levels = c(500, 1000, 1500),
                        labels = c("500 bp", "1000 bp", "1500 bp"))
if (!dir.create(args[2])) stop("Could not create output directory")
for (panel in names(titles)) {
  d <- scores[scores$panel == panel, ]
  stopifnot(nrow(d) == 18L, all(d$dataset == titles[[panel]]))
  score_size <- if (paper_layout) 3.6 else 2.7
  p <- ggplot(d, aes(method_index, group_mean_F1, fill = method)) +
    geom_col(width = 0.76, colour = "grey30", linewidth = 0.26) +
    geom_errorbar(aes(ymin = group_mean_F1 - group_SD_F1, ymax = group_mean_F1 + group_SD_F1),
                  width = 0.32, linewidth = 0.36) +
    geom_text(aes(y = group_mean_F1 + group_SD_F1 + 0.026,
                  label = sprintf("%.3f", group_mean_F1)), size = score_size, fontface = "bold") +
    facet_wrap(vars(length), nrow = 1) +
    scale_fill_manual(values = palette, guide = "none") +
    scale_x_continuous(breaks = seq_along(methods), labels = methods, expand = expansion(add = 0.5)) +
    scale_y_continuous(breaks = seq(0.5, 1, 0.1),
                       expand = expansion(mult = c(0, 0.04))) +
    coord_cartesian(ylim = c(0.5, 1)) +
    labs(x = NULL, y = "Eukaryote-vs-rest F1 (mean and SD)", title = titles[[panel]], tag = panel) +
    theme_bw(base_size = 11) +
    theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
          axis.text = element_text(colour = "black", face = "bold"),
          axis.title = element_text(face = "bold"),
          axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
          strip.text = element_text(face = "bold"),
          plot.title = element_text(hjust = 0.5, face = "bold"),
          plot.tag = element_text(face = "bold", size = 14))
  if (paper_layout) {
    p <- p + labs(tag = NULL) +
      theme(axis.text.x = element_text(angle = 47, hjust = 1, size = 10.5),
            axis.text.y = element_text(size = 11),
            axis.title.y = element_text(size = 12),
            strip.text = element_text(size = 11.5),
            plot.title = element_text(size = 13, face = "bold", hjust = 0.5))
  }
  height <- if (paper_layout) 5.25 else 4.25
  stem <- file.path(args[2], paste0("Fig2", panel))
  ggsave(paste0(stem, ".pdf"), p, device = "pdf", width = 8.8, height = height)
  ggsave(paste0(stem, ".png"), p, device = "png", width = 8.8, height = height, dpi = 220)
}
