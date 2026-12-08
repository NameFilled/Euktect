# Render the historical Fig. 5f panel from the verified 30-point summary.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_candida_f1.r HISTORICAL_F1_POINTS.csv NEW_FIGURE.pdf")
}
suppressPackageStartupMessages(library(ggplot2))
points <- read.csv(args[1], stringsAsFactors = FALSE)
steps <- 2:7
lengths_bp <- seq(1000, 5000, by = 1000)
expected <- expand.grid(step = steps, sequence_length_bp = lengths_bp)
labels <- c("Fungi kingdom model", "Ascomycota phylum model", "Pichiomycetes class model",
            "Serinales order model", "Debaryomycetaceae family model", "Candida genus model")
key <- function(data) paste(data$step, data$sequence_length_bp)
metrics <- points[, c("mean_f1_0", "sample_sd_f1_0", "errorbar_low", "errorbar_high")]
if (nrow(points) != 30L || anyDuplicated(key(points)) || !setequal(key(points), key(expected)) ||
    any(points$replicates != 10L) || any(!is.finite(as.matrix(metrics))) ||
    any(points$mean_f1_0 < 0 | points$mean_f1_0 > 1) || any(points$sample_sd_f1_0 < 0) ||
    any(abs(points$mean_f1_0 - points$sample_sd_f1_0 - points$errorbar_low) > 1e-12) ||
    any(abs(points$mean_f1_0 + points$sample_sd_f1_0 - points$errorbar_high) > 1e-12)) {
  stop("Expected the complete archived step, length and uncertainty grid")
}
points$panel <- factor(points$step, levels = steps, labels = labels)
plot <- ggplot(points, aes(x = sequence_length_bp, y = mean_f1_0)) +
  geom_line(colour = "#C03830", linewidth = 0.5) +
  geom_errorbar(aes(ymin = errorbar_low, ymax = errorbar_high), width = 2,
                colour = "#94221F", alpha = 0.6, linewidth = 0.45) +
  geom_point(colour = "#94221F", size = 1.5) +
  facet_wrap(vars(panel), ncol = 2, scales = "free_y") +
  scale_x_continuous(breaks = lengths_bp, minor_breaks = NULL) +
  scale_y_continuous(minor_breaks = NULL) +
  labs(x = "Sequence length (bp)", y = "F1 score") +
  theme_bw(base_size = 9) +
  theme(strip.background = element_blank(), strip.text = element_text(face = "bold"),
        panel.grid.major = element_line(colour = "grey83"),
        panel.border = element_rect(colour = "grey30", fill = NA),
        panel.spacing = grid::unit(0.7, "lines"))
ggsave(args[2], plot, width = 6, height = 7.5, units = "in", device = "pdf")
