# Re-layout the verified Fig. 5c points using the typography of the paper composite.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || file.exists(args[2])) {
  stop("Usage: Rscript render_tnf_paper_layer.r VERIFIED_TNF_DIRECTORY NEW_PDF")
}
suppressPackageStartupMessages(library(ggplot2))
receipt <- jsonlite::fromJSON(file.path(args[1], "receipt.json"))
path <- file.path(args[1], "Fig5c_points.csv")
stopifnot(identical(digest::digest(file = path, algo = "sha256"),
                    receipt$outputs_sha256[["Fig5c_points.csv"]]))
points <- read.csv(path)
stopifnot(nrow(points) == 1000L, nrow(points) == receipt$samples,
          all(is.finite(points$umap1)), all(is.finite(points$umap2)))
points$phylum <- factor(points$true_label, levels = sort(unique(points$true_label)))
colours <- c("#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
             "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF")
stopifnot(nlevels(points$phylum) == length(colours))
metrics <- receipt$metrics_on_same_cohort[["4"]]
p <- ggplot(points, aes(umap1, umap2, fill = phylum)) +
  geom_point(shape = 21, size = 2.25, colour = "white", stroke = 0.16, alpha = 0.72) +
  scale_fill_manual(values = colours, guide = "none") +
  labs(title = "TNF (4-mer)",
       subtitle = sprintf("completeness=%.4f\nARI=%.4f", metrics$completeness, metrics$adjusted_rand_index),
       x = "UMAP1", y = "UMAP2") +
  theme_void(base_size = 10) +
  theme(axis.title = element_text(face = "bold", size = 10),
        axis.title.x = element_text(margin = margin(t = 4)),
        axis.title.y = element_text(angle = 90, margin = margin(r = 4)),
        plot.title = element_text(hjust = 0.5, face = "bold", size = 13),
        plot.subtitle = element_text(hjust = 0.5, face = "bold", size = 11),
        plot.margin = margin(3, 3, 3, 3))
ggsave(args[2], p, width = 3.9, height = 3.66, device = "pdf")
