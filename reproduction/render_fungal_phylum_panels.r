# Rebuild the archived score panels for Fig. 5a, Fig. 5b and Extended Data Fig. 5.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_fungal_phylum_panels.r FUNGAL_TABLES_DIRECTORY NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))
root <- normalizePath(args[1], mustWork = TRUE)
matrix <- as.matrix(read.csv(file.path(root, "aggregated_cm.csv"),
                             row.names = 1, check.names = FALSE))
classes <- colnames(matrix)
label_ids <- 0:9
lengths_bp <- seq(1000, 5000, 1000)
fields_f1 <- paste0("f1_", label_ids)
read_scores <- function(path, fields) {
  scores <- read.csv(path)
  cells <- paste(scores$seq_len, scores$file_num)
  if (nrow(scores) != 50L || anyDuplicated(cells) || any(scores$model_length != 1000) ||
      any(!scores$file_num %in% 0:9) || !all(table(scores$seq_len) == 10L) ||
      !all(fields %in% names(scores))) stop("Invalid historical fungal evaluation table: ", path)
  values <- as.matrix(scores[, fields])
  if (any(!is.finite(values) | values < 0 | values > 1)) stop("Invalid historical score: ", path)
  scores[order(scores$seq_len, scores$file_num), , drop = FALSE]
}
if (length(classes) != 10L || !identical(classes, rownames(matrix)) ||
    any(matrix < 0 | matrix != floor(matrix)) || any(rowSums(matrix) != 1000)) {
  stop("Expected ten actual classes with 1,000 instances each in the historic confusion matrix")
}
history <- read_scores(file.path(root, "eval_result.csv"), c(fields_f1, paste0("recall_", label_ids)))
current <- read_scores(file.path(root, "eval_result2.csv"), fields_f1)
reference <- read_scores(file.path(root, "reference_eval_result.csv"), fields_f1)
counts <- read.csv(file.path(root, "output.csv"))
published_reference <- read.csv(file.path(root, "final_result.csv"))
if (!identical(sort(unique(current$seq_len)), as.integer(lengths_bp)) ||
    !identical(sort(unique(history$seq_len)), as.integer(lengths_bp)) ||
    !identical(sort(unique(reference$seq_len)), c(1000L, 1500L, 2000L, 2500L, 3000L)) ||
    !identical(counts$name, classes) || any(counts$ref_genome_count <= 0)) {
  stop("Archived figure inputs differ from the expected lengths and taxonomy")
}
ref_f1 <- colMeans(reference[reference$seq_len == 1000, fields_f1])
if (!identical(counts$name, published_reference$name) ||
    !identical(counts$ref_genome_count, published_reference$ref_genome_count) ||
    any(abs(ref_f1 - published_reference$F1score) > 1e-12)) {
  stop("The reference-count scatter data differ from the saved historical summary")
}

points <- do.call(rbind, lapply(lengths_bp, function(width) {
  cell <- current[current$seq_len == width, fields_f1]
  data.frame(sequence_length_bp = width, phylum = factor(classes, levels = classes),
             n = nrow(cell), mean_f1 = unname(colMeans(cell)), sample_sd_f1 = unname(apply(cell, 2, sd)))
}))
colours <- setNames(c("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                     "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"), classes)
confusion <- as.data.frame(as.table(matrix), stringsAsFactors = FALSE)
names(confusion) <- c("actual_phylum", "predicted_phylum", "count")
confusion$recall_rate <- confusion$count / 1000
confusion$actual_phylum <- factor(confusion$actual_phylum, levels = classes)
confusion$predicted_phylum <- factor(confusion$predicted_phylum, levels = classes)

p_a <- ggplot(confusion, aes(predicted_phylum, actual_phylum, fill = recall_rate)) +
  geom_tile(colour = "white", linewidth = 0.25) +
  geom_text(aes(label = sprintf("%.1f%%", 100 * recall_rate), colour = recall_rate >= 0.6),
            size = 2.1, show.legend = FALSE) +
  scale_colour_manual(values = c("FALSE" = "black", "TRUE" = "white")) +
  scale_fill_gradientn(colours = c("#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"),
                       limits = c(0, 1), breaks = c(0, 0.5, 1), labels = c("0%", "50%", "100%"),
                       guide = guide_colourbar(reverse = TRUE), name = "Recall rate") +
  labs(x = "Predicted label", y = "True label") +
  theme_minimal(base_size = 9) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), panel.grid = element_blank(),
        legend.position = "top")
p_b <- ggplot(points, aes(sequence_length_bp, mean_f1, colour = phylum)) +
  geom_line(linewidth = 0.6) + geom_point(size = 1.55) +
  scale_x_continuous(breaks = lengths_bp) +
  scale_colour_manual(values = colours, name = "Fungal phylum") +
  labs(x = "Sequence length (bp)", y = "F1 score") + theme_bw(base_size = 9)
reference_points <- data.frame(phylum = factor(classes, levels = classes),
                               reference_genomes = counts$ref_genome_count, f1 = unname(ref_f1))
p_extended <- ggplot(reference_points, aes(reference_genomes, f1)) +
  geom_smooth(method = "lm", formula = y ~ x, colour = "indianred", linewidth = 0.65, se = TRUE) +
  geom_point(aes(colour = phylum, size = reference_genomes), alpha = 0.8) +
  scale_colour_manual(values = colours, name = "Fungal phylum") +
  scale_size_continuous(transform = "log10", range = c(2, 7), guide = "none") +
  coord_cartesian(ylim = c(0.68, 1.02)) +
  scale_y_continuous(breaks = seq(0.7, 1, 0.05)) +
  labs(x = "Reference genome count", y = "F1 score") + theme_bw(base_size = 9)

if (!dir.create(args[2])) stop("Could not create output directory")
write.csv(confusion, file.path(args[2], "Fig5a_confusion.csv"), row.names = FALSE)
write.csv(points, file.path(args[2], "Fig5b_plot_points.csv"), row.names = FALSE)
write.csv(reference_points, file.path(args[2], "SupplementaryFig6_plot_points.csv"), row.names = FALSE)
ggsave(file.path(args[2], "Fig5a.pdf"), p_a, width = 7, height = 5.5)
ggsave(file.path(args[2], "Fig5b.pdf"), p_b, width = 7, height = 4.7)
ggsave(file.path(args[2], "SupplementaryFig6.pdf"), p_extended, width = 7, height = 4.7)
