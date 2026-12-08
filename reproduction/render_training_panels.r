# Render the historical hyperparameter and length panels in the revised manuscript.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_training_panels.r CURVE_TABLES NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))
out <- args[2]
read_input <- function(name) read.csv(file.path(args[1], name))
palette <- c("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33")
metrics <- c(a = "Model depth", b = "Model width", c = "Reverse bottleneck", d = "Training method")
legend_titles <- c(a = "Layer", b = "Model width", c = "Bottleneck", d = "Training method")
base <- theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(hjust = 0.5, face = "bold"),
        axis.text = element_text(colour = "black"))

brackets <- function(plot, data, height) {
  plot +
    geom_segment(data = data, aes(x = left, xend = right, y = y, yend = y),
                 inherit.aes = FALSE, linewidth = 0.36) +
    geom_segment(data = data, aes(x = left, xend = left, y = y, yend = y - height),
                 inherit.aes = FALSE, linewidth = 0.36) +
    geom_segment(data = data, aes(x = right, xend = right, y = y, yend = y - height),
                 inherit.aes = FALSE, linewidth = 0.36) +
    geom_text(data = data, aes(x = (left + right) / 2, y = y, label = label),
              inherit.aes = FALSE, vjust = -0.15, size = 3)
}

select_training_tests <- function(panel, tests) {
  label <- tests$Significance
  if (panel == "a") {
    result <- data.frame(first = tests$Reference_Layer, second = tests$Compared_Layer, label)
  } else if (panel == "b") {
    result <- data.frame(first = tests$Reference, second = tests$Compared, label)
  } else if (panel == "c") {
    result <- data.frame(first = tests$Group1, second = tests$Group2, label)
    result <- result[result$first == "d_inner 512" | result$second == "d_inner 512", ]
  } else {
    result <- data.frame(first = "finetune", second = "from scratch", label)
  }
  result
}

plots <- list()
for (panel in names(metrics)) {
  curves <- read_input(paste0("Fig2", panel, "_curves.csv"))
  groups <- unique(curves$Layer)
  if (panel == "d") groups <- c("finetune", "from scratch")
  stopifnot(all(is.finite(curves$val_loss)), identical(as.numeric(sort(unique(curves$Epoch))), seq(0, 3990, 10)),
            setequal(groups, curves$Layer), !anyDuplicated(curves[c("Layer", "Epoch")]),
            all(table(curves$Layer) == 400L))
  colours <- setNames(head(palette, length(groups)), groups)
  curves$Layer <- factor(curves$Layer, levels = groups)
  plots[[paste0("Fig2", panel)]] <-
    ggplot(curves, aes(Epoch, val_loss, colour = Layer)) + geom_line(linewidth = 0.38) +
    scale_colour_manual(values = colours) +
    scale_x_continuous(breaks = seq(0, 4000, 1000)) +
    labs(title = metrics[[panel]], x = "Epoch", y = "Validation loss", colour = legend_titles[[panel]]) + base

  tests <- read_input(paste0("ExtendedDataFig1", panel, "_rank_sum.csv"))
  tests <- select_training_tests(panel, tests)
  indices <- match(tests$first, groups)
  others <- match(tests$second, groups)
  stopifnot(!anyNA(c(indices, others)), all(tests$label %in% c("***", "**", "*", "ns")))
  tests$left <- pmin(indices, others)
  tests$right <- pmax(indices, others)
  tests <- tests[order(tests$right - tests$left, tests$left), ]
  spacing <- diff(range(curves$val_loss)) * 0.075
  tests$y <- max(curves$val_loss) + spacing * seq_len(nrow(tests))
  curves$group_index <- match(curves$Layer, groups)
  plot <- ggplot(curves, aes(group_index, val_loss, group = Layer, fill = Layer)) +
    geom_boxplot(width = 0.58, linewidth = 0.35, outlier.size = 0.9, alpha = 0.85) +
    scale_x_continuous(breaks = seq_along(groups), labels = groups, expand = expansion(add = 0.55)) +
    scale_y_continuous(expand = expansion(mult = c(0.04, 0.07))) +
    scale_fill_manual(values = colours, guide = "none") +
    labs(title = metrics[[panel]], x = NULL, y = "Validation loss") + base +
    theme(axis.text.x = element_text(angle = if (panel == "d") 0 else 35, hjust = 1),
          panel.grid = element_blank())
  plots[[paste0("ExtendedDataFig1", panel)]] <- brackets(plot, tests, spacing * 0.25)
}

perf <- read_input("Fig2e_ExtendedDataFig1eh_summary.csv")
performance <- c("Fig2e", paste0("ExtendedDataFig1", letters[5:8]))
model_bp <- c(500, 1000, 1500)
length_bp <- c(500, 750, 1000, 1250, 1500, seq(2000, 5000, 500))
stopifnot(setequal(perf$panel, performance), all(perf$n == 10L), all(table(perf$panel) == 36L),
          setequal(perf$model_length, model_bp), setequal(perf$seq_len, length_bp),
          !anyDuplicated(perf[c("panel", "model_length", "seq_len")]),
          all(is.finite(perf$mean) & perf$mean >= 0 & perf$mean <= 1),
          all(is.finite(perf$sample_sd) & perf$sample_sd >= 0))
for (panel in performance) {
  p <- perf[perf$panel == panel, ]
  p$model <- factor(p$model_length, levels = model_bp)
  p$test_length <- factor(p$seq_len, levels = length_bp)
  is_accuracy <- panel == "Fig2e"
  lower <- if (panel == "ExtendedDataFig1h") 0.65 else 0.7
  plots[[panel]] <- ggplot(p, aes(test_length, mean, colour = model, group = model)) +
    geom_line(linewidth = 0.52) + geom_point(size = 1.55) +
    geom_errorbar(aes(ymin = mean - sample_sd, ymax = mean + sample_sd), width = 0.18, linewidth = 0.38) +
    coord_cartesian(ylim = c(lower, 1)) +
    scale_colour_manual(values = palette[1:3]) +
    labs(title = if (is_accuracy) "Accuracy by model input length" else unique(p$class),
         x = "Test sequence length (bp)", y = if (is_accuracy) "Accuracy (mean and SD)" else "F1 (mean and SD)",
         colour = "Model input (bp)") + base +
    theme(axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "bottom")
}

if (!dir.create(out)) stop("Could not create output directory")
for (panel in names(plots)) {
  filename <- sub("^ExtendedDataFig1", "SupplementaryFig1", panel)
  ggsave(file.path(out, paste0(filename, ".pdf")), plots[[panel]], device = "pdf", width = 6.1, height = 4.25)
}
