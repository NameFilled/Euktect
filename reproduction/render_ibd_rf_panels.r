# Render the plotted values from prepare_ibd_plot_inputs.py.
args <- commandArgs(trailingOnly = TRUE)
paper_layout <- "--paper-layout" %in% args
if (paper_layout) args <- args[args != "--paper-layout"]
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_ibd_rf_panels.r VERIFIED_PLOT_INPUTS NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))
matrix <- read.csv(file.path(args[1], "Fig4f_confusion.csv"))
branches <- c("ge1000", "all")
classes <- c("Control", "UC", "CD")
if (nrow(matrix) != 18L ||
    length(unique(with(matrix, paste(branch, true_label, predicted_label)))) != 18L ||
    !setequal(matrix$branch, branches) || !setequal(matrix$true_label, classes) ||
    !setequal(matrix$predicted_label, classes) || any(matrix$count < 0 | matrix$count != floor(matrix$count))) {
  stop("Expected complete three-class count grids")
}
accuracy <- vapply(branches, function(branch) {
  part <- matrix[matrix$branch == branch, ]
  value <- sum(part$count[part$true_label == part$predicted_label]) / sum(part$count)
  if (any(abs(part$accuracy - value) > 1e-12) || sum(part$count) != 193L) {
    stop("Matrix count total or accuracy disagrees with the supplied summary")
  }
  value
}, numeric(1))
# Use the same diagnosis hues as Fig. 4d.
diagnosis_colours <- c(Control = "#4D759D", UC = "#EAC322", CD = "#D9534F")
count_limit <- max(10, ceiling(max(matrix$count) / 10) * 10)
count_rgb <- function(value, true_class) {
  hue <- t(grDevices::col2rgb(diagnosis_colours[rep_len(true_class, length(value))]))
  250 + (hue - 250) * (value / count_limit)
}
count_fill <- function(value, true_class) {
  grDevices::rgb(count_rgb(value, true_class), maxColorValue = 255)
}
count_text <- function(value, true_class) {
  rgb <- count_rgb(value, true_class) / 255
  linear <- ifelse(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)^2.4)
  luminance <- drop(linear %*% c(0.2126, 0.7152, 0.0722))
  ifelse(luminance > 0.179, "#000000", "#FFFFFF")
}
paper_matrix <- matrix
labels <- sprintf("%s\nAccuracy = %.2f", c("Sequences >= 1000 bp", "All sequences"), accuracy)
matrix$tile_colour <- count_fill(matrix$count, matrix$true_label)
matrix$text_colour <- count_text(matrix$count, matrix$true_label)
matrix$branch <- factor(matrix$branch, levels = branches, labels = labels)
matrix$true_label <- factor(matrix$true_label, levels = rev(classes))
matrix$predicted_label <- factor(matrix$predicted_label, levels = classes)
f <- ggplot(matrix, aes(predicted_label, true_label, fill = tile_colour)) +
  geom_tile(colour = "grey55", linewidth = 0.25) +
  geom_text(aes(label = count, colour = text_colour), size = 3) +
  scale_colour_identity() + scale_fill_identity() +
  facet_wrap(vars(branch), ncol = 1) + coord_equal() +
  labs(x = "Predicted label", y = "True label") +
  theme_minimal(base_size = 10) + theme(panel.grid = element_blank(), strip.text = element_text(face = "bold"))

roc_path <- file.path(args[1], "Fig4e_roc_points.csv")
if (file.exists(roc_path)) {
  curve <- read.csv(roc_path)
  auc_values <- vapply(rev(branches), function(branch) {
    part <- curve[curve$branch == branch, ]
    if (nrow(part) != 100L || length(unique(part$auc)) != 1L) stop("Invalid ROC branch: ", branch)
    part$auc[1]
  }, numeric(1))
  legend_label <- if (paper_layout) "%s\n(AUC=%.2f)" else "%s (AUC %.2f)"
  sequence_names <- if (paper_layout) c("All sequences used", "Sequences ≥1000 bp used") else
    c("All sequences", "Sequences >= 1000 bp")
  curve$branch <- factor(curve$branch, levels = rev(branches),
                        labels = sprintf(legend_label, sequence_names, auc_values))
  e <- ggplot(curve, aes(fpr, tpr, colour = branch)) +
    geom_abline(slope = 1, intercept = 0, linewidth = if (paper_layout) 0.5 else 0.35) +
    geom_line(linewidth = if (paper_layout) 1.0 else 0.75) +
    scale_colour_manual(values = c("#C03830", "#357EBD"), name = NULL) +
    coord_equal() + labs(x = "False positive rate", y = "True positive rate",
                         subtitle = "Positive class: Non-IBD") +
    theme_bw(base_size = 10) + theme(legend.position = "bottom")
  if (paper_layout) {
    e <- e + labs(subtitle = NULL, x = "False positive rate", y = "True positive rate") +
      scale_x_continuous(breaks = seq(0, 1, 0.2), labels = scales::label_number(accuracy = 0.1)) +
      scale_y_continuous(breaks = seq(0, 1, 0.2), labels = scales::label_number(accuracy = 0.1)) +
      theme(axis.text = element_text(colour = "black", face = "bold", size = 13.5),
            axis.title = element_text(face = "bold", size = 14), legend.position = "inside",
            legend.position.inside = c(0.73, 0.20), legend.text = element_text(size = 11, face = "bold"),
            panel.border = element_rect(colour = "#202020", linewidth = 0.65),
            panel.grid.minor = element_blank(), legend.background = element_blank(),
            legend.key.height = grid::unit(8, "mm"))
  }
}

draw_paper_matrices <- function(counts) {
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(xscale = c(0, 435), yscale = c(0, 700)))
  on.exit(grid::popViewport())
  X <- function(x) grid::unit(x, "native")
  Y <- function(y) grid::unit(700-y, "native")
  label <- function(x, y, text, size = 10, just = "centre", rotate = 0, colour = "#000000") {
    grid::grid.text(text, X(x), Y(y), just = just, rot = rotate,
                    gp = grid::gpar(fontfamily = "Helvetica", fontface = "bold", fontsize = size, col = colour))
  }
  for (b in seq_along(branches)) {
    top <- c(51, 397)[b]
    tag <- c("Sequences ≥ 1000 bp used", "All sequences used")[b]
    label(238, top-30, tag, 11)
    label(238, top-12, sprintf("(Accuracy=%.2f)", accuracy[b]), 10.6)
    for (i in seq_along(classes)) {
      for (j in seq_along(classes)) {
        value <- counts$count[counts$branch == branches[b] & counts$true_label == classes[i] &
                              counts$predicted_label == classes[j]]
        x <- 109 + 86*(j-1)
        y <- top + 86*(i-1)
        grid::grid.rect(X(x), Y(y), X(86), X(86), just = c("left","top"),
                        gp = grid::gpar(fill = count_fill(value, classes[i]), col = "#606060", lwd = 0.65))
        label(x+43, y+43, value, 11.3, colour = count_text(value, classes[i]))
      }
      row_centre <- top + 86*(i-0.5)
      column_centre <- 109 + 86*(i-0.5)
      tick_style <- grid::gpar(col = "#606060", lwd = 0.65)
      grid::grid.segments(X(104), Y(row_centre), X(109), Y(row_centre), gp = tick_style)
      grid::grid.segments(X(column_centre), Y(top+258), X(column_centre), Y(top+263), gp = tick_style)
      label(94, row_centre, classes[i], 10.8, "right")
      label(column_centre, top+274, classes[i], 10.8)
    }
    label(25, top+129, "True", 10.8, rotate = 90)
    label(238, top+292, "Prediction", 10.8)
  }
}

if (!dir.create(args[2])) stop("Could not create plot output directory")
if (paper_layout) {
  grDevices::cairo_pdf(file.path(args[2], "Fig4f.pdf"), width = 4, height = 4 * 700/435)
  draw_paper_matrices(paper_matrix)
  invisible(grDevices::dev.off())
} else {
  ggsave(file.path(args[2], "Fig4f.pdf"), f, width = 4, height = 6)
}
if (file.exists(roc_path)) {
  ggsave(file.path(args[2], "Fig4e.pdf"), e, width = 5.5, height = 4.8,
         device = if (paper_layout) grDevices::cairo_pdf else grDevices::pdf)
}
